"""Offline rendering of a validated transition plan."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..audio_io import match_format
from ..config import DEFAULT_CONFIG, DCPConfig
from ..models import (
    MIX_STEM,
    AudioBuffer,
    PlanValidationError,
    RenderError,
    StemSet,
)
from ..transitions.curves import interpolate_gain
from ..transitions.plan import EffectSpec, StemAutomation, TransitionPlan, validate_plan
from .common import (
    RenderResult,
    add_unique_note,
    finalize_output,
    true_peak_envelope,
    true_peak_gain,
)
from .drum_regroove import regroove_drums_half_time
from .dsp_fallback import (
    process_fdn_freeze_numpy,
    process_master_bus_glue_numpy,
    process_sidechain_compressor_numpy,
    process_zdf_svf_sweep_numpy,
    time_stretch_phase_vocoder_numpy,
)
from .effects import apply_lowpass_sweep
from .song_c import (
    generate_noise_riser,
    generate_reverse_crash,
    generate_sub_bass_808,
)
from .vocal_chop import generate_vocal_chops


def _blend_effect_edges(
    dry_segment: np.ndarray,
    wet_segment: np.ndarray,
    sr: int,
    *,
    at_start: bool,
    at_end: bool,
    crossfade_ms: float = 6.0,
) -> np.ndarray:
    """Apply a short raised-cosine edge ramp when an effect starts/ends mid-buffer.

    Eliminates step discontinuities (audible clicks) when filters, sidechains,
    or delays switch on/off inside an active stem.
    """
    if crossfade_ms <= 0.0:
        return wet_segment
    seg_len = wet_segment.shape[-1]
    ramp_len = min(int(round((crossfade_ms * 0.001) * sr)), seg_len // 3)
    if ramp_len < 4:
        return wet_segment

    blended = wet_segment.copy()
    if at_start:
        w = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp_len, dtype=blended.dtype) / ramp_len))
        blended[..., :ramp_len] = (
            dry_segment[..., :ramp_len] * (1.0 - w) + wet_segment[..., :ramp_len] * w
        )
    if at_end:
        w = 0.5 * (1.0 + np.cos(np.pi * np.arange(ramp_len, dtype=blended.dtype) / ramp_len))
        blended[..., -ramp_len:] = (
            wet_segment[..., -ramp_len:] * w + dry_segment[..., -ramp_len:] * (1.0 - w)
        )
    return blended


def _pitch_shift_vocal_semitones(
    audio: np.ndarray,
    sr: int,
    semitones: float,
) -> np.ndarray:
    """Pitch-shift a short vocal window by up to +-2 semitones without changing length.

    Uses the existing phase vocoder to time-stretch by 2^(semitones/12), then
    performs zero-padded FFT sinc resampling back to the exact original length.
    """
    semi = float(np.clip(semitones, -2.0, 2.0))
    n_src = audio.shape[1]
    if abs(semi) < 0.05 or n_src < 256:
        return audio

    from scipy.signal import resample

    pitch_ratio = float(2.0 ** (semi / 12.0))
    n_stretched = max(64, int(round(n_src * pitch_ratio)))
    fft_size = max(64, min(2048, n_src))
    hop = max(32, fft_size // 4)
    n_out_frames = max(2, int(np.ceil(n_stretched / hop)) + 1)
    src_steps = np.linspace(0.0, max(0.0, (n_src - 1) / hop), n_out_frames, dtype=np.float64)

    stretched = time_stretch_phase_vocoder_numpy(
        audio.astype(np.float32, copy=False),
        pitch_ratio,
        n_fft=fft_size,
        hop_length=hop,
        source_time_steps_frames=src_steps,
    )
    if stretched.shape[1] >= n_stretched:
        stretched = stretched[:, :n_stretched]
    else:
        stretched = np.pad(stretched, ((0, 0), (0, n_stretched - stretched.shape[1])))

    # Zero-pad both sides before FFT resampling to avoid wrap-around edge ringing.
    pad_str = min(512, max(64, n_stretched // 8))
    pad_out = int(round(pad_str / pitch_ratio))
    padded_str = np.pad(stretched.astype(np.float64), ((0, 0), (pad_str, pad_str)))
    target_padded_len = max(n_src + 2 * pad_out, int(round(padded_str.shape[1] / pitch_ratio)))
    resampled = resample(padded_str, target_padded_len, axis=1)
    shifted = resampled[:, pad_out : pad_out + n_src]
    if shifted.shape[1] < n_src:
        shifted = np.pad(shifted, ((0, 0), (0, n_src - shifted.shape[1])))
    return shifted.astype(audio.dtype, copy=False)


def _find_loudest_phrase_window(
    audio: np.ndarray,
    start_f: int,
    end_f: int,
    phrase_len: int,
) -> tuple[int, int]:
    """Return [s, e] of the highest-RMS `phrase_len` window inside [start_f, end_f]."""
    n_total = audio.shape[1]
    s = max(0, min(n_total, start_f))
    e = max(s, min(n_total, end_f))
    if e - s <= phrase_len:
        return max(0, e - phrase_len), e

    seg = audio[:, s:e].astype(np.float64, copy=False)
    energy = np.mean(seg * seg, axis=0)
    cs = np.empty(energy.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(energy, out=cs[1:])
    win_energy = cs[phrase_len:] - cs[:-phrase_len]
    best = int(np.argmax(win_energy))
    return s + best, s + best + phrase_len


def _constant_power_air_echo(
    phrase: np.ndarray,
    sr: int,
    bpm: float,
    channels: int,
) -> np.ndarray | None:
    """Create a mono-safe, constant-power high-band (>2.5 kHz) 3-tap stereo air echo."""
    if phrase.shape[1] <= 64:
        return None

    from scipy.signal import butter, sosfiltfilt

    nyq = 0.5 * sr
    hp_cut = min(0.92, 2500.0 / nyq)
    sos_hp = butter(4, hp_cut, btype="highpass", output="sos")
    tail = phrase.astype(np.float64, copy=True)
    # Collapse to mono before constant-power panning so L/R taps sum cleanly on phone speakers.
    mono_tail = np.mean(tail, axis=0, keepdims=True)
    air_mono = sosfiltfilt(sos_hp, mono_tail, axis=1)[0]

    beat_s = 60.0 / max(float(bpm), 40.0)
    tap_delay = max(1, int(round(0.5 * beat_s * sr)))
    phrase_len = air_mono.size
    total_echo = phrase_len + 3 * tap_delay
    echo = np.zeros((channels, total_echo), dtype=np.float64)

    # Constant-power pan angles (cos^2 + sin^2 == 1): Left, Right, Center.
    taps = (
        (0.24, 0.16 * np.pi),
        (0.15, 0.34 * np.pi),
        (0.09, 0.25 * np.pi),
    )
    for tap_idx, (gain_lin, theta) in enumerate(taps):
        pos = tap_idx * tap_delay
        if channels == 2:
            echo[0, pos : pos + phrase_len] += air_mono * (gain_lin * float(np.cos(theta)))
            echo[1, pos : pos + phrase_len] += air_mono * (gain_lin * float(np.sin(theta)))
        else:
            echo[:, pos : pos + phrase_len] += air_mono * gain_lin

    return _declick(echo.astype(np.float32), sr)


def _apply_band_duck(
    target_seg: np.ndarray,
    key_seg: np.ndarray,
    sr: int,
    *,
    lo_hz: float,
    hi_hz: float,
    max_duck_db: float,
    floor_rms: float = 0.02,
    range_rms: float = 0.12,
) -> np.ndarray | None:
    """Dynamically duck a frequency band of `target_seg` driven by `key_seg` RMS envelope."""
    seg_len = target_seg.shape[1]
    if seg_len <= 64 or key_seg.shape[1] <= 64:
        return None

    from scipy.signal import butter, sosfiltfilt

    nyq = 0.5 * sr
    lo = lo_hz / nyq
    hi = min(0.95, hi_hz / nyq)
    if not (0.0 < lo < hi):
        return None

    key_mono = np.mean(key_seg.astype(np.float64, copy=False), axis=0)
    env_win = max(1, int(round(0.045 * sr)))
    key_env = np.sqrt(
        np.convolve(key_mono * key_mono, np.ones(env_win) / env_win, mode="same")
    )
    if key_env.size < seg_len:
        key_env = np.pad(key_env, (0, seg_len - key_env.size))
    else:
        key_env = key_env[:seg_len]

    activity = np.clip((key_env - floor_rms) / max(1e-6, range_rms), 0.0, 1.0)
    if float(np.max(activity)) < 1e-4:
        return None

    duck_depth = 1.0 - 10.0 ** (-abs(max_duck_db) / 20.0)
    cut_env = (duck_depth * activity).astype(np.float64)
    sos = butter(2, [lo, hi], btype="bandpass", output="sos")
    band = sosfiltfilt(sos, target_seg.astype(np.float64, copy=False), axis=1)
    return target_seg - band * cut_env[np.newaxis, :]


def _apply_dj_breath_pocket(
    buf: np.ndarray,
    sr: int,
    start_f: int,
    end_f: int,
    *,
    dip_db: float = 9.0,
    hpf_hz: float = 280.0,
) -> bool:
    """Carve a short pre-drop DJ air pocket (HPF + dip) without creating dead silence."""
    n_total = buf.shape[1]
    s = max(0, min(n_total, start_f))
    e = max(s, min(n_total, end_f))
    seg_len = e - s
    if seg_len <= 64:
        return False

    from scipy.signal import butter, sosfiltfilt

    seg = buf[:, s:e].astype(np.float64, copy=True)
    nyq = 0.5 * sr
    sos_hp = butter(2, min(0.90, hpf_hz / nyq), btype="highpass", output="sos")
    hp_seg = sosfiltfilt(sos_hp, seg, axis=1) * float(10.0 ** (-abs(dip_db) / 20.0))

    # Smooth 12 ms entry into the breath and crisp 8 ms release right onto Beat 1.
    ramp_in = min(int(round(0.012 * sr)), seg_len // 3)
    ramp_out = min(int(round(0.008 * sr)), seg_len // 3)
    wet_w = np.ones(seg_len, dtype=np.float64)
    if ramp_in >= 4:
        wet_w[:ramp_in] = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp_in) / ramp_in))
    if ramp_out >= 4:
        wet_w[-ramp_out:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(ramp_out) / ramp_out))

    buf[:, s:e] = seg * (1.0 - wet_w[np.newaxis, :]) + hp_seg * wet_w[np.newaxis, :]
    return True


def apply_effect_spec_to_stem(
    stem_audio: np.ndarray,
    effect: Any,
    sr: int,
    bpm: float = 126.0,
    sidechain_key_audio: np.ndarray | None = None,
    transition_start_s: float = 0.0,
    transition_duration_s: float | None = None,
    edge_crossfade_ms: float = 6.0,
) -> np.ndarray:
    """
    Slices [start_sample : end_sample] from `stem_audio` and executes the EffectSpec.
    """
    n_total = stem_audio.shape[-1]
    eff_end = transition_duration_s if getattr(effect, "end_s", None) is None else float(effect.end_s)
    s_sec = float(transition_start_s) + float(getattr(effect, "start_s", 0.0))
    e_sec = float(transition_start_s) + eff_end

    s_idx = int(np.clip(round(s_sec * sr), 0, n_total))
    e_idx = int(np.clip(round(e_sec * sr), s_idx, n_total))
    if e_idx <= s_idx:
        return stem_audio

    out = stem_audio.copy()
    segment = out[..., s_idx:e_idx]
    dry_reference = segment.copy()
    at_start = s_idx > 0
    at_end = e_idx < n_total
    kind = getattr(effect, "kind", getattr(effect, "effect_type", "")).lower()
    params = getattr(effect, "params", {}) or {}

    if kind in (
        "hpf_sweep", "lpf_sweep", "bpf_sweep", "zdf_sweep",
        "zdf_highpass_sweep", "zdf_lowpass_sweep", "zdf_bandpass_sweep",
        "zdf_highpass", "zdf_lowpass", "zdf_bandpass",
        "highpass_sweep", "bandpass_sweep",
    ):
        if "highpass" in kind or "hpf" in kind:
            mode = "hpf"
        elif "bandpass" in kind or "bpf" in kind:
            mode = "bpf"
        elif "lowpass" in kind or "lpf" in kind:
            mode = "lpf"
        else:
            mode = params.get("mode", "hpf")

        f_start = float(getattr(effect, "start_hz", params.get("start_hz", 30.0)))
        f_end = float(getattr(effect, "end_hz", params.get("end_hz", 800.0)))
        q_val = float(params.get("resonance", params.get("resonance_q", 1.0)))

        wet_seg = process_zdf_svf_sweep_numpy(
            segment, sr=sr, start_cutoff_hz=f_start, end_cutoff_hz=f_end, resonance_q=q_val, mode=mode
        )
        out[..., s_idx:e_idx] = _blend_effect_edges(
            dry_reference, wet_seg, sr, at_start=at_start, at_end=at_end, crossfade_ms=edge_crossfade_ms
        )

    elif kind in ("reverb_freeze", "fdn_freeze", "spatial_freeze"):
        freeze_on_s = params.get("freeze_engage_s", params.get("freeze_start_s", getattr(effect, "start_s", 0.0)))
        freeze_off_s = params.get("freeze_release_s", params.get("freeze_end_s", eff_end))
        freeze_mode = bool(params.get("freeze_mode", True))

        if freeze_mode and freeze_on_s is not None:
            local_f_start = max(0, int(round((transition_start_s + float(freeze_on_s) - s_sec) * sr)))
        else:
            local_f_start = None

        if freeze_mode and freeze_off_s is not None:
            local_f_end = max(0, int(round((transition_start_s + float(freeze_off_s) - s_sec) * sr)))
        else:
            local_f_end = None

        feedback = float(params.get("feedback", 0.88))
        wet_mix = float(params.get("wet_mix_start", params.get("wet", 0.55)))
        dry_mix = float(params.get("dry", 1.0))

        out[..., s_idx:e_idx] = process_fdn_freeze_numpy(
            segment,
            sr=sr,
            freeze_start_sample=local_f_start,
            freeze_end_sample=local_f_end,
            feedback_gain=feedback,
            wet_mix=wet_mix,
            dry_mix=dry_mix,
        )

    elif kind == "sidechain_duck" and sidechain_key_audio is not None:
        key_total = sidechain_key_audio.shape[-1]
        k_start = min(s_idx, key_total)
        k_end = min(e_idx, key_total)
        if k_end > k_start:
            key_seg = sidechain_key_audio[..., k_start:k_end]
            if key_seg.shape[-1] < segment.shape[-1]:
                pad_len = segment.shape[-1] - key_seg.shape[-1]
                key_seg = np.pad(key_seg, ((0, 0), (0, pad_len)) if key_seg.ndim == 2 else (0, pad_len))

            wet_seg = process_sidechain_compressor_numpy(
                segment,
                key_seg,
                sr=sr,
                bpm=bpm,
                attack_ms=float(params.get("attack_ms", 1.5)),
                release_beat_fraction=float(params.get("release_beats", params.get("release_beat_fraction", 0.25))),
                threshold_db=float(params.get("threshold_db", -18.0)),
                ratio=float(params.get("ratio", 4.0)),
            )
            out[..., s_idx:e_idx] = _blend_effect_edges(
                dry_reference, wet_seg, sr, at_start=at_start, at_end=at_end, crossfade_ms=edge_crossfade_ms
            )

    elif kind == "stereo_width":
        w_start = float(params.get("width_start", 1.0))
        w_end = float(params.get("width_end", 1.8))
        if segment.shape[0] == 2:
            seg_len = segment.shape[1]
            w_traj = np.linspace(w_start, w_end, seg_len, dtype=np.float32)
            mid = 0.5 * (segment[0] + segment[1])
            side = 0.5 * (segment[0] - segment[1])
            wet_seg = np.vstack([mid + side * w_traj, mid - side * w_traj])
            out[:, s_idx:e_idx] = _blend_effect_edges(
                dry_reference, wet_seg, sr, at_start=at_start, at_end=at_end, crossfade_ms=edge_crossfade_ms
            )

    elif kind == "dub_delay_send":
        delay_beats = float(params.get("delay_note", 0.75))
        feedback = float(params.get("feedback", 0.45))
        send_lvl = float(np.power(10.0, float(params.get("send_level", -6.0)) / 20.0))
        delay_sec = delay_beats * (60.0 / max(40.0, bpm))
        delay_samples = int(round(delay_sec * sr))
        seg_len = segment.shape[-1]
        if 0 < delay_samples < seg_len:
            in_scaled = (segment * send_lvl).astype(np.float32)
            delayed = np.zeros_like(in_scaled)
            for pos in range(delay_samples, seg_len, delay_samples):
                chunk_end = min(pos + delay_samples, seg_len)
                chunk_len = chunk_end - pos
                delayed[..., pos:chunk_end] = (
                    in_scaled[..., pos - delay_samples : pos - delay_samples + chunk_len]
                    + feedback * delayed[..., pos - delay_samples : pos - delay_samples + chunk_len]
                )
            wet_seg = np.clip(segment + delayed, -2.0, 2.0)
            out[..., s_idx:e_idx] = _blend_effect_edges(
                dry_reference, wet_seg, sr, at_start=at_start, at_end=at_end, crossfade_ms=edge_crossfade_ms
            )

    return out


def rendered_duration_s(
    song_a: AudioBuffer, song_b: AudioBuffer, plan: TransitionPlan
) -> float:
    """Duration of the output timeline for a plan."""
    cue_s = float(plan.metadata.get("cue_offset_b_s", 0.0) or 0.0)
    remaining_b = max(0.0, song_b.duration_s - max(0.0, cue_s))
    return max(song_a.duration_s, plan.start_time_s + remaining_b)


def _declick(asset: np.ndarray, sample_rate: int, fade_in_s: float = 0.003, fade_out_s: float = 0.03) -> np.ndarray:
    """Raised-cosine edges so an injected sound never starts or stops abruptly."""
    out = np.array(asset, copy=True)
    for seconds, at_end in ((fade_in_s, False), (fade_out_s, True)):
        n = min(out.shape[-1] // 2, int(round(seconds * sample_rate)))
        if n > 1:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / n))
            if at_end:
                out[..., -n:] *= ramp[::-1]
            else:
                out[..., :n] *= ramp
    return out


def render_plan(
    song_a: AudioBuffer,
    song_b: AudioBuffer,
    plan: TransitionPlan,
    *,
    stems_a: StemSet | None = None,
    stems_b: StemSet | None = None,
    config: DCPConfig | None = None,
) -> RenderResult:
    """Render a transition plan from full mixes and/or user-provided stems."""

    cfg = config or DEFAULT_CONFIG
    if isinstance(stems_a, dict):
        stems_a = StemSet(stems=stems_a, source_label="A")
    if isinstance(stems_b, dict):
        stems_b = StemSet(stems=stems_b, source_label="B")

    validate_plan(plan, cfg, sample_rate=song_a.sample_rate)

    tolerance = 1.0 / song_a.sample_rate
    if plan.start_time_s > song_a.duration_s + tolerance:
        raise RenderError(
            f"transition starts at {plan.start_time_s:.3f}s, after Song A ends "
            f"at {song_a.duration_s:.3f}s"
        )
    if plan.end_time_s > song_a.duration_s + tolerance:
        raise RenderError(
            f"transition ends at {plan.end_time_s:.3f}s, after Song A ends at "
            f"{song_a.duration_s:.3f}s; shorten the transition"
        )

    sample_rate = song_a.sample_rate
    cue_offset_b_s = float(plan.metadata.get("cue_offset_b_s", 0.0) or 0.0)
    if cue_offset_b_s < -1e-6:
        raise RenderError(
            f"Song B cue offset ({cue_offset_b_s:.3f}s) cannot be negative"
        )
    cue_start_frames = int(round(max(0.0, cue_offset_b_s) * sample_rate))

    b_max_frames = song_b.frames
    if stems_b is not None:
        b_max_frames = max(b_max_frames, *(buf.frames for buf in stems_b.stems.values()))

    remaining_b_frames = max(0, b_max_frames - cue_start_frames)
    total_frames = max(
        song_a.frames,
        int(round(plan.start_time_s * sample_rate)) + remaining_b_frames,
    )
    output = np.zeros((song_a.channels, total_frames), dtype=np.float64)
    notes: list[str] = []

    win_s = max(0, min(total_frames, int(round(plan.start_time_s * sample_rate))))
    win_e = max(win_s, min(total_frames, int(round((plan.start_time_s + plan.duration_s) * sample_rate))))
    win_len = win_e - win_s

    sources: dict[str, tuple[AudioBuffer, StemSet | None]] = {
        "a": (song_a, stems_a),
        "b": (song_b, stems_b),
    }
    by_source: dict[str, list[StemAutomation]] = {"a": [], "b": []}
    for automation in plan.automations:
        by_source[automation.source].append(automation)

    for source, automations in by_source.items():
        mix, stems = sources[source]
        used_stems = {
            automation.stem
            for automation in automations
            if automation.stem != MIX_STEM
        }
        uses_mix = any(automation.stem == MIX_STEM for automation in automations)
        if used_stems and stems is None:
            raise RenderError(
                f"plan uses stems {sorted(used_stems)} for Song "
                f"{source.upper()}, but no stems were provided"
            )
        if stems is not None and used_stems:
            missing = [name for name in stems.names if name not in used_stems]
            if missing:
                raise RenderError(
                    f"plan does not cover provided stem(s) {missing} for Song "
                    f"{source.upper()}; every provided stem must be automated "
                    "or the plan must use the full mix"
                )
        if stems is not None and uses_mix and not used_stems:
            add_unique_note(
                notes,
                f"Song {source.upper()}: stems were provided but the plan uses "
                "the full mix, so those stems were not rendered.",
            )

    cache: dict[tuple[str, str], tuple[AudioBuffer, tuple[str, ...]]] = {}
    ghost_tails: list[tuple[np.ndarray, int, int]] = []

    dcp_feat = cfg.dcp_features
    meta_feat = plan.metadata.get("dcp_features") if isinstance(plan.metadata.get("dcp_features"), dict) else {}

    def _feat_bool(attr: str, default: bool = True) -> bool:
        if attr in meta_feat:
            return bool(meta_feat[attr])
        return bool(getattr(dcp_feat, attr, default))

    def _feat_float(attr: str, default: float) -> float:
        if attr in meta_feat and meta_feat[attr] is not None:
            return float(meta_feat[attr])
        return float(getattr(dcp_feat, attr, default))

    enable_zdf_sweeps = _feat_bool("enable_zdf_sweeps")
    enable_fdn_freeze = _feat_bool("enable_fdn_freeze")
    enable_sidechain_duck = _feat_bool("enable_sidechain_duck")
    enable_generative_assets = _feat_bool("enable_generative_assets")
    enable_vocal_chops = _feat_bool("enable_vocal_chops")
    enable_drum_regroove = _feat_bool("enable_drum_regroove")
    enable_master_glue = _feat_bool("enable_master_glue")
    enable_tempo_lock = _feat_bool("enable_tempo_lock")
    enable_mashup_mode = _feat_bool("enable_mashup_mode", True)
    edge_xfade_ms = _feat_float("effect_edge_crossfade_ms", 6.0)

    is_dsp_tier = False
    if stems_a and "dsp" in (stems_a.source_label or "").lower():
        is_dsp_tier = True
    if stems_b and "dsp" in (stems_b.source_label or "").lower():
        is_dsp_tier = True
    if is_dsp_tier and not _feat_bool("dcp_force_dsp_features", False):
        enable_vocal_chops = False
        enable_drum_regroove = False

    # Song C Mashup Mode activates when composer sets `mashup_mode=True` and stem isolation is real.
    mashup_requested = bool(plan.metadata.get("mashup_mode", False))
    mashup_active = (
        mashup_requested
        and enable_mashup_mode
        and bool(plan.metadata.get("studio_remix"))
        and not plan.metadata.get("degraded", False)
        and not is_dsp_tier
        and stems_a is not None
        and "vocals" in stems_a
        and stems_b is not None
        and "drums" in stems_b
    )
    mashup_pitch_semitones = float(plan.metadata.get("mashup_pitch_shift_semitones", 0.0) or 0.0)

    bpm_pre = float(
        plan.metadata.get("grid_bpm_pre", plan.metadata.get("master_bpm", plan.metadata.get("tempo_a", 126.0)))
        or 126.0
    )
    bpm_post = float(
        plan.metadata.get("grid_bpm_post", plan.metadata.get("tempo_b", 126.0))
        or 126.0
    )

    t_impact_rel = float(plan.metadata.get("t_impact_s", plan.duration_s * (2.0 / 3.0)))
    t_intro_rel = float(plan.metadata.get("t_intro_s", t_impact_rel * 0.5))
    beat_pre_s = 60.0 / max(bpm_pre, 40.0)
    default_breath_s = max(t_intro_rel, t_impact_rel - min(0.32, 0.5 * beat_pre_s))
    t_breath_rel = float(plan.metadata.get("t_breath_s", default_breath_s))

    def resolve(source: str, stem: str) -> AudioBuffer:
        key = (source, stem)
        if key not in cache:
            mix, stems = sources[source]
            if stem == MIX_STEM:
                base = mix
            else:
                if stems is None:
                    raise RenderError(
                        f"plan references stem {stem!r} for Song {source.upper()}, "
                        "but no stems were provided"
                    )
                if stem not in stems:
                    raise RenderError(
                        f"stem {stem!r} was requested for Song {source.upper()} "
                        f"but only {list(stems.names)} are available"
                    )
                base = stems[stem]
            converted, format_notes = match_format(base, song_a)
            labelled = tuple(
                f"Song {source.upper()}"
                + (f" stem '{stem}'" if stem != MIX_STEM else "")
                + f": {note}."
                for note in format_notes
            )
            cache[key] = (converted, labelled)
        return cache[key][0]

    for automation in plan.automations:
        audio = resolve(automation.source, automation.stem)
        for note in cache[(automation.source, automation.stem)][1]:
            add_unique_note(notes, note)

        if automation.source == "a":
            offset_s = 0.0
            cue_start_s = 0.0
            audio_to_process = audio.samples
        else:
            offset_s = plan.start_time_s
            cue_start_s = cue_offset_b_s
            cue_start_frames = int(round(cue_start_s * sample_rate))
            if cue_start_frames >= audio.frames:
                raise RenderError(
                    f"Song B cue offset ({cue_start_s:.3f}s) is beyond track duration "
                    f"({audio.duration_s:.3f}s) for stem '{automation.stem}'"
                )
            transition_frames = int(round(plan.duration_s * sample_rate))
            remaining_frames = audio.frames - cue_start_frames
            if remaining_frames + 1 < transition_frames:
                remaining_s = remaining_frames / sample_rate
                raise RenderError(
                    f"Song B stem '{automation.stem}' has only {remaining_s:.3f}s remaining "
                    f"after cue offset {cue_start_s:.3f}s, which cannot cover the planned "
                    f"transition duration ({plan.duration_s:.3f}s)"
                )
            audio_to_process = audio.samples[:, cue_start_frames:]
            warp_ratio_b = float(plan.metadata.get("warp_ratio_b", 1.0) or 1.0)
            if enable_tempo_lock and abs(warp_ratio_b - 1.0) > 0.005:
                from ..transitions.warp_map import PiecewiseWarpMap, compute_drums_bass_silence_time_s

                hold_end_s = plan.metadata.get("warp_hold_end_s")
                if hold_end_s is None:
                    hold_end_s = compute_drums_bass_silence_time_s(plan.automations, plan.duration_s)
                warp_map = PiecewiseWarpMap(plan.duration_s, warp_ratio_b, float(hold_end_s))

                b_win_len = min(transition_frames, audio_to_process.shape[1])
                b_src_consumed = max(1, min(audio_to_process.shape[1], warp_map.source_frames_consumed(sample_rate)))
                target_fft = 512 if automation.stem == "drums" else 2048
                fft_size = min(target_fft, b_src_consumed)
                hop = max(32, fft_size // 4)
                n_out_frames = max(2, int(np.ceil(b_win_len / hop)) + 1)
                t_out_s = np.arange(n_out_frames, dtype=np.float64) * hop / sample_rate
                src_steps = warp_map.source_time_s(t_out_s) * sample_rate / hop

                stretched_win = time_stretch_phase_vocoder_numpy(
                    audio_to_process[:, :b_src_consumed],
                    warp_map.warp_ratio,
                    n_fft=fft_size,
                    hop_length=hop,
                    source_time_steps_frames=src_steps,
                )
                if stretched_win.shape[1] >= b_win_len:
                    stretched_win = stretched_win[:, :b_win_len]
                else:
                    pad_w = b_win_len - stretched_win.shape[1]
                    stretched_win = np.pad(stretched_win, ((0, 0), (0, pad_w)))
                micro_len = min(int(round(0.010 * sample_rate)), b_win_len // 4, b_src_consumed)
                if micro_len >= 4:
                    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(micro_len, dtype=np.float64) / max(1, micro_len - 1)))
                    raw_end = audio_to_process[:, b_src_consumed - micro_len : b_src_consumed]
                    stretched_win[:, -micro_len:] = (
                        stretched_win[:, -micro_len:] * (1.0 - w) + raw_end * w
                    )
                audio_to_process = np.concatenate(
                    [stretched_win, audio_to_process[:, b_src_consumed:]], axis=1
                )

        offset_frames = int(round(offset_s * sample_rate))
        transition_start_in_audio_s = plan.start_time_s - offset_s

        # Mashup pitch-lock: retune Song A's vocal window (<= +-2 semitones) to match Song B's key.
        if (
            mashup_active
            and str(automation.source).lower() == "a"
            and str(automation.stem).lower() == "vocals"
            and 0.05 <= abs(mashup_pitch_semitones) <= 2.0
        ):
            try:
                p_start = max(0, int(round((transition_start_in_audio_s + t_intro_rel) * sample_rate)))
                p_end = min(audio_to_process.shape[1], int(round((transition_start_in_audio_s + t_impact_rel) * sample_rate)))
                if p_end - p_start >= 256:
                    audio_to_process = audio_to_process.copy()
                    dry_voc = audio_to_process[:, p_start:p_end]
                    shifted_voc = _pitch_shift_vocal_semitones(dry_voc, sample_rate, mashup_pitch_semitones)
                    audio_to_process[:, p_start:p_end] = _blend_effect_edges(
                        dry_voc,
                        shifted_voc,
                        sample_rate,
                        at_start=(p_start > 0),
                        at_end=(p_end < audio_to_process.shape[1]),
                        crossfade_ms=15.0,
                    )
                    add_unique_note(
                        notes,
                        f"Song C Mashup: pitch-locked Song A vocals by {mashup_pitch_semitones:+.2f} semitones into Song B key.",
                    )
            except Exception:
                pass

        key_audio_samples = None
        has_duck = enable_sidechain_duck and any(
            getattr(e, "kind", "").lower() == "sidechain_duck" for e in automation.effects
        )
        if has_duck and automation.source == "a":
            try:
                b_stems = sources["b"][1]
                if b_stems and "drums" in b_stems:
                    raw_key = resolve("b", "drums")
                else:
                    raw_key = resolve("b", MIX_STEM)
                cue_f = int(round(cue_offset_b_s * sample_rate))
                sliced_key = raw_key.samples[:, cue_f:]
                from scipy import signal
                sos_key = signal.butter(
                    2, min(150.0, sample_rate * 0.45) / (0.5 * sample_rate), btype="lowpass", output="sos"
                )
                sliced_key = signal.sosfilt(sos_key, sliced_key.astype(np.float64), axis=1).astype(np.float32)
                start_pad_frames = int(round(plan.start_time_s * sample_rate))
                key_audio_samples = np.pad(sliced_key, ((0, 0), (start_pad_frames, 0)))
            except Exception:
                key_audio_samples = None

        bpm_val = bpm_pre

        freeze_eff = next(
            (
                e
                for e in automation.effects
                if getattr(e, "kind", "").lower() in ("spatial_freeze", "fdn_freeze", "reverb_freeze")
            ),
            None,
        )
        if freeze_eff is not None and enable_fdn_freeze:
            p_dict = dict(getattr(freeze_eff, "params", {}) or {})
            p_dict["dry"] = 0.0
            wet_freeze_spec = EffectSpec(
                kind=freeze_eff.kind,
                start_hz=freeze_eff.start_hz,
                end_hz=freeze_eff.end_hz,
                start_s=freeze_eff.start_s,
                end_s=freeze_eff.end_s,
                params=p_dict,
            )
            sr_i = sample_rate
            win_start_loc = max(0, int(round(transition_start_in_audio_s * sr_i)))
            win_end_loc = min(audio_to_process.shape[1], win_start_loc + int(round(plan.duration_s * sr_i)))
            tail_len = int(round(2.0 * sr_i))
            padded = np.concatenate(
                [
                    audio_to_process[:, :win_end_loc],
                    np.zeros((audio_to_process.shape[0], tail_len), dtype=audio_to_process.dtype),
                ],
                axis=1,
            )
            p_dict.setdefault("freeze_release_s", plan.duration_s)
            wet_ghost_tail = np.array(
                apply_effect_spec_to_stem(
                    padded,
                    replace(wet_freeze_spec, params=p_dict, end_s=None),
                    sr=sr_i,
                    bpm=bpm_val,
                    sidechain_key_audio=key_audio_samples,
                    transition_start_s=transition_start_in_audio_s,
                    transition_duration_s=plan.duration_s + 2.0,
                    edge_crossfade_ms=edge_xfade_ms,
                ),
                dtype=np.float64,
            )
            wet_ghost_tail[:, :win_start_loc] = 0.0
            wet_ghost_tail[:, -(tail_len // 2) :] *= 0.5 * (
                1.0 + np.cos(np.linspace(0.0, np.pi, tail_len // 2))
            )
            ghost_tails.append(
                (wet_ghost_tail, offset_frames, max(0, total_frames - offset_frames))
            )
            effs_to_run = [e for e in automation.effects if e != freeze_eff]
        elif freeze_eff is not None:
            effs_to_run = [e for e in automation.effects if e != freeze_eff]
        else:
            effs_to_run = list(automation.effects)

        processed = audio_to_process
        for effect in effs_to_run:
            ekind = getattr(effect, "kind", "").lower()
            if ekind == "lowpass_sweep":
                processed = apply_lowpass_sweep(
                    AudioBuffer(processed, audio.sample_rate),
                    effect,
                    transition_start_s=transition_start_in_audio_s,
                    transition_duration_s=plan.duration_s,
                    chunk_samples=cfg.render.effect_chunk_samples,
                ).samples
            else:
                if not enable_zdf_sweeps and any(
                    tag in ekind for tag in ("zdf", "highpass", "lowpass", "bandpass", "hpf", "lpf", "bpf")
                ):
                    continue
                if not enable_sidechain_duck and ekind == "sidechain_duck":
                    continue
                processed = apply_effect_spec_to_stem(
                    processed,
                    effect,
                    sr=sample_rate,
                    bpm=bpm_val,
                    sidechain_key_audio=key_audio_samples,
                    transition_start_s=transition_start_in_audio_s,
                    transition_duration_s=plan.duration_s,
                    edge_crossfade_ms=edge_xfade_ms,
                )

        local_times = np.arange(audio_to_process.shape[1], dtype=np.float64) / sample_rate
        relative_times = local_times - transition_start_in_audio_s
        gains = interpolate_gain(
            automation.points,
            relative_times,
            curve=automation.curve,
            floor_db=cfg.transition.fade_floor_db,
        )

        available = min(audio_to_process.shape[1], total_frames - offset_frames)
        if available <= 0:
            continue
        stem_gain_env = gains[:available]

        # Dynamic vocal presence ducking on Song A's vocal tail against Song B's incoming vocal.
        if (
            plan.metadata.get("studio_remix")
            and str(automation.source).lower() == "a"
            and str(automation.stem).lower() == "vocals"
            and sources["b"][1]
            and "vocals" in sources["b"][1]
        ):
            try:
                b_voc = resolve("b", "vocals").samples
                cue_f_b = int(round(cue_offset_b_s * sample_rate))
                bpm_duck = float(plan.metadata.get("bpm_post") or plan.metadata.get("bpm_pre") or bpm_post)
                duck_tail_s = min(plan.duration_s, max(0.5, 3.0 * (60.0 / max(bpm_duck, 40.0))))
                duck_end_f = min(available, int(round((transition_start_in_audio_s + plan.duration_s) * sample_rate)))
                duck_start_f = max(0, duck_end_f - int(round(duck_tail_s * sample_rate)))
                seg_len = duck_end_f - duck_start_f
                if seg_len > 64:
                    b_seg_s = cue_f_b + max(0, duck_start_f - int(round(transition_start_in_audio_s * sample_rate)))
                    b_seg_e = min(b_voc.shape[1], b_seg_s + seg_len)
                    ducked = _apply_band_duck(
                        processed[:, duck_start_f:duck_end_f],
                        b_voc[:, b_seg_s:b_seg_e],
                        sample_rate,
                        lo_hz=1500.0,
                        hi_hz=3500.0,
                        max_duck_db=2.5,
                    )
                    if ducked is not None:
                        processed = processed.copy()
                        processed[:, duck_start_f:duck_end_f] = ducked
                        add_unique_note(
                            notes,
                            "Applied gentle 2.5 dB presence-band (1.5-3.5 kHz) ducking on Song A vocal tail.",
                        )
            except Exception:
                pass

        # Song C Mashup call-and-response: carve Song B `other` (chords/synths) whenever Song A vocals sing.
        if (
            mashup_active
            and str(automation.source).lower() == "b"
            and str(automation.stem).lower() == "other"
            and sources["a"][1]
            and "vocals" in sources["a"][1]
        ):
            try:
                a_voc = resolve("a", "vocals").samples
                c_start_b = max(0, int(round(t_intro_rel * sample_rate)))
                c_end_b = min(available, int(round(t_impact_rel * sample_rate)))
                seg_len = c_end_b - c_start_b
                if seg_len > 64:
                    a_seg_s = win_s + c_start_b
                    a_seg_e = min(a_voc.shape[1], a_seg_s + seg_len)
                    ducked = _apply_band_duck(
                        processed[:, c_start_b:c_end_b],
                        a_voc[:, a_seg_s:a_seg_e],
                        sample_rate,
                        lo_hz=400.0,
                        hi_hz=4000.0,
                        max_duck_db=3.5,
                        floor_rms=0.015,
                        range_rms=0.10,
                    )
                    if ducked is not None:
                        processed = processed.copy()
                        processed[:, c_start_b:c_end_b] = ducked
                        add_unique_note(
                            notes,
                            "Song C Mashup: carved Song B 'other' midrange (400-4000 Hz) around Song A vocals.",
                        )
            except Exception:
                pass

        if str(automation.source).lower() == "b":
            comp_db = float(plan.metadata.get("loudness_compensation_db", 0.0) or 0.0)
            if abs(comp_db) > 0.01:
                comp_lin = 10.0 ** (comp_db / 20.0)
                comp_env = np.ones(available, dtype=np.float64)
                c_win_len = min(available, int(round(plan.duration_s * sample_rate)))
                if c_win_len > 0:
                    ramp_len = min(max(16, c_win_len // 2), c_win_len)
                    comp_env[:c_win_len] = comp_lin
                    t_ramp = np.arange(ramp_len, dtype=np.float64) / ramp_len
                    fade = 0.5 * (1.0 + np.cos(np.pi * t_ramp))
                    comp_env[c_win_len - ramp_len : c_win_len] = 1.0 + (comp_lin - 1.0) * fade
                stem_gain_env = stem_gain_env * comp_env

        output[
            :, offset_frames : offset_frames + available
        ] += processed[:, :available] * stem_gain_env[np.newaxis, :]

    # Window-scoped extras buffer: avoids copying two full-length float64 tracks in RAM.
    extras_end = min(total_frames, win_e + int(round(8.0 * sample_rate)))
    extras_win = np.zeros((song_a.channels, max(0, extras_end - win_s)), dtype=np.float64)

    def _add_extra(asset: np.ndarray, abs_start_frame: int) -> None:
        if extras_win.shape[1] == 0 or asset.size == 0:
            return
        abs_e = abs_start_frame + asset.shape[1]
        clip_s = max(win_s, abs_start_frame)
        clip_e = min(extras_end, abs_e)
        if clip_e <= clip_s:
            return
        src_s = clip_s - abs_start_frame
        src_e = clip_e - abs_start_frame
        dst_s = clip_s - win_s
        dst_e = clip_e - win_s
        extras_win[:, dst_s:dst_e] += asset[:, src_s:src_e]

    # Inject bespoke synthesized transitional elements for Studio Remix / Song C Mashup.
    if plan.metadata.get("studio_remix") and not plan.metadata.get("degraded", False):
        impact_frame = int(round((plan.start_time_s + t_impact_rel) * sample_rate))
        intro_frame = int(round((plan.start_time_s + t_intro_rel) * sample_rate))
        breath_frame = int(round((plan.start_time_s + t_breath_rel) * sample_rate))

        # True DJ breath air-pocket on the dry stems right before Beat 1 of Song B's drop.
        if mashup_active and impact_frame > breath_frame:
            max_breath_frames = int(round(min(0.45, 0.75 * beat_pre_s) * sample_rate))
            pocket_start = max(win_s, impact_frame - max_breath_frames, breath_frame)
            if _apply_dj_breath_pocket(output, sample_rate, pocket_start, impact_frame, dip_db=9.0, hpf_hz=280.0):
                add_unique_note(
                    notes,
                    "Song C Mashup: carved pre-drop DJ breath pocket (280 Hz HPF, -9 dB) before impact downbeat.",
                )

        if enable_generative_assets:
            # 1. Reverse Crash Cymbal Swell into impact (scaled dynamically to bpm_pre)
            try:
                crash_db = _feat_float("crash_level_db", -6.0)
                bar_dur_pre = (60.0 / bpm_pre) * 4.0
                crash_dur = min(t_impact_rel, max(0.75, bar_dur_pre * 0.5))
                rev_crash = generate_reverse_crash(
                    duration_s=crash_dur, sr=sample_rate, level_db=crash_db
                )
                rev_crash = _declick(rev_crash, sample_rate)
                crash_start = max(win_s, impact_frame - rev_crash.shape[1])
                _add_extra(rev_crash, crash_start)
            except Exception:
                pass

            # 2. Sub-Bass 808 Slam at impact downbeat (or constant-power high-band air echo fallback)
            try:
                b_low_end_free = True
                b_stems_check = sources["b"][1]
                if b_stems_check and "bass" in b_stems_check:
                    b_bass = resolve("b", "bass").samples
                    cue_f_b = int(round(cue_offset_b_s * sample_rate))
                    b_start_f = cue_f_b + int(round(t_impact_rel * sample_rate))
                    b_end_f = min(b_bass.shape[1], b_start_f + int(round(0.5 * sample_rate)))
                    if b_end_f > b_start_f:
                        b_rms = float(np.sqrt(np.mean(b_bass[:, b_start_f:b_end_f] ** 2)))
                        b_low_end_free = b_rms < 0.05  # ~ -26 dBFS

                if b_low_end_free:
                    root_pc = int(plan.metadata.get("bass_root_b", 2))
                    sub_db = _feat_float("sub_808_level_db", -3.0)
                    sub_808 = generate_sub_bass_808(
                        duration_s=1.8, sr=sample_rate, root_pitch_class=root_pc, level_db=sub_db
                    )
                    sub_808 = _declick(sub_808, sample_rate)
                    _add_extra(sub_808, impact_frame)
                else:
                    add_unique_note(notes, "Skipped 808 sub-bass slam: Song B low end is occupied.")

                # Add constant-power air echo throw when 808 is skipped OR always in Mashup Mode to carry the DJ breath.
                if (not b_low_end_free) or mashup_active:
                    try:
                        a_stems_fb = sources["a"][1]
                        if a_stems_fb and "vocals" in a_stems_fb:
                            fb_src = resolve("a", "vocals").samples
                        else:
                            fb_src = resolve("a", MIX_STEM).samples
                        phrase_len = min(
                            fb_src.shape[1],
                            int(round(np.clip(beat_pre_s, 0.25, 0.85) * sample_rate)),
                        )
                        search_start = max(0, intro_frame)
                        search_end = min(fb_src.shape[1], max(search_start + phrase_len, breath_frame))
                        src_s, src_e = _find_loudest_phrase_window(fb_src, search_start, search_end, phrase_len)
                        echo = _constant_power_air_echo(
                            fb_src[:, src_s:src_e], sample_rate, bpm_pre, song_a.channels
                        )
                        if echo is not None:
                            throw_frame = breath_frame if mashup_active else impact_frame
                            # Route through ghost_tails so the echo floats cleanly past the DJ breath & glue.
                            ghost_tails.append(
                                (echo.astype(np.float64), throw_frame, max(0, total_frames - throw_frame))
                            )
                            add_unique_note(
                                notes,
                                "Added constant-power (>2.5 kHz) stereo air echo vocal throw.",
                            )
                    except Exception:
                        pass
            except Exception:
                pass

            # 3. Noise Riser during build-up (keyed to pre-impact grid)
            try:
                riser_dur = max(0.5, t_breath_rel - t_intro_rel)
                riser_db = _feat_float("riser_level_db", -8.0)
                riser = generate_noise_riser(
                    duration_s=riser_dur, sr=sample_rate, level_db=riser_db, sidechain_bpm=bpm_pre
                )
                riser = _declick(riser, sample_rate)
                _add_extra(riser, intro_frame)
            except Exception:
                pass

        # 4. Syncopated Vocal Chops:
        #    - Mashup Mode: play in the second half of the pre-drop bridge [chop_start, breath_frame]
        #      so Song B's drop at impact_frame hits clean and uncrowded.
        #    - Legacy Studio Remix: keep post-impact resolving phrase behavior.
        if enable_vocal_chops:
            try:
                a_stems = sources["a"][1]
                if a_stems and "vocals" in a_stems:
                    raw_voc = resolve("a", "vocals").samples
                    chop_db = _feat_float("vocal_chop_level_db", -6.0)
                    if mashup_active and (t_breath_rel - t_intro_rel) >= 0.75:
                        bridge_mid_s = t_intro_rel + 0.5 * (t_breath_rel - t_intro_rel)
                        chop_start_f = int(round((plan.start_time_s + bridge_mid_s) * sample_rate))
                        chop_dur_s = max(0.5, t_breath_rel - bridge_mid_s)
                        phrase_len = min(raw_voc.shape[1], int(round(max(1.0, 4.0 * beat_pre_s) * sample_rate)))
                        src_s, src_e = _find_loudest_phrase_window(raw_voc, win_s, chop_start_f, phrase_len)
                        vocal_src = raw_voc[:, src_s:src_e]
                        if 0.05 <= abs(mashup_pitch_semitones) <= 2.0 and vocal_src.shape[1] >= 256:
                            vocal_src = _pitch_shift_vocal_semitones(vocal_src, sample_rate, mashup_pitch_semitones)
                        chops = generate_vocal_chops(
                            vocal_src, sr=sample_rate, bpm=bpm_pre, duration_s=chop_dur_s, level_db=chop_db - 2.0
                        )
                        chops = _declick(chops, sample_rate, fade_in_s=0.008, fade_out_s=0.04)
                        max_len = max(0, breath_frame - chop_start_f)
                        _add_extra(chops[:, :max_len], chop_start_f)
                        add_unique_note(
                            notes,
                            "Song C Mashup: injected pre-drop call-and-response vocal chops locked to bridge grid.",
                        )
                    else:
                        vocal_tail_start = max(0, impact_frame - int(0.5 * sample_rate))
                        vocal_tail = raw_voc[:, vocal_tail_start:]
                        res_dur = max(0.5, plan.duration_s - t_impact_rel)
                        chops = generate_vocal_chops(
                            vocal_tail, sr=sample_rate, bpm=bpm_post, duration_s=res_dur, level_db=chop_db
                        )
                        chops = _declick(chops, sample_rate)
                        _add_extra(chops, impact_frame)
            except Exception:
                pass

        # 5. Half-Time Drum Re-grooving pocket:
        #    - Mashup Mode: build the Song C rhythmic pocket BEFORE impact [intro_frame, breath_frame].
        #    - Legacy Studio Remix: keep post-impact pocket behavior.
        if enable_drum_regroove:
            try:
                b_stems = sources["b"][1]
                if b_stems and "drums" in b_stems:
                    raw_drums = resolve("b", "drums").samples
                    cue_f_b = int(round(cue_offset_b_s * sample_rate))
                    drums_from_cue = raw_drums[:, cue_f_b:] if cue_f_b < raw_drums.shape[1] else raw_drums
                    from scipy import signal

                    sos_hp = signal.butter(
                        2, min(100.0, sample_rate * 0.45) / (0.5 * sample_rate), btype="highpass", output="sos"
                    )
                    regroove_gain = _feat_float("regroove_gain", 1.0)
                    if mashup_active and (t_breath_rel - t_intro_rel) >= 1.0:
                        pocket_dur = min(8.0, t_breath_rel - t_intro_rel)
                        regrooved = regroove_drums_half_time(
                            drums_from_cue, sr=sample_rate, bpm=bpm_pre, duration_s=pocket_dur
                        )
                        regrooved = _declick(regrooved, sample_rate, fade_in_s=0.015, fade_out_s=0.04)
                        regrooved = signal.sosfilt(sos_hp, regrooved.astype(np.float64), axis=1).astype(np.float32)
                        max_len = max(0, breath_frame - intro_frame)
                        _add_extra(regrooved[:, :max_len] * (regroove_gain * 0.85), intro_frame)
                        add_unique_note(
                            notes,
                            "Song C Mashup: anchored half-time drum groove inside pre-drop bridge pocket.",
                        )
                    else:
                        pocket_dur = min(8.0, max(1.0, plan.duration_s - t_impact_rel))
                        regrooved = regroove_drums_half_time(
                            raw_drums, sr=sample_rate, bpm=bpm_post, duration_s=pocket_dur
                        )
                        regrooved = _declick(regrooved, sample_rate)
                        regrooved = signal.sosfilt(sos_hp, regrooved.astype(np.float64), axis=1).astype(np.float32)
                        _add_extra(regrooved * regroove_gain, impact_frame)
            except Exception:
                pass

        # Sum in-window synthesized extras into output before Master Bus Glue.
        if win_len > 0:
            output[:, win_s:win_e] += extras_win[:, :win_len]

        # 6. Shared Studio Room Ambience (Mashup Mode) + Master Bus VCA Glue inside transition window
        if enable_master_glue and win_len > 0:
            try:
                dry_win = output[:, win_s:win_e].copy()
                glue_input = dry_win
                if mashup_active and enable_fdn_freeze:
                    try:
                        room_wet = process_fdn_freeze_numpy(
                            dry_win.astype(np.float32),
                            sr=sample_rate,
                            freeze_start_sample=None,
                            freeze_end_sample=None,
                            feedback_gain=0.42,
                            wet_mix=0.08,
                            dry_mix=1.0,
                        )
                        glue_input = room_wet.astype(np.float64)
                    except Exception:
                        glue_input = dry_win

                wet_win = process_master_bus_glue_numpy(
                    glue_input, sr=sample_rate, threshold_db=-12.0, ratio=1.5, ceiling_dbfs=-0.5
                )
                output[:, win_s:win_e] = _blend_effect_edges(
                    dry_win,
                    wet_win,
                    sample_rate,
                    at_start=(win_s > 0),
                    at_end=(win_e < total_frames),
                    crossfade_ms=edge_xfade_ms,
                )
            except Exception:
                pass

    # Post-Glue Ghost Bus: inject wet freeze tails & vocal throws so they survive glue and ring cleanly.
    if enable_fdn_freeze and ghost_tails:
        ghost_gain = _feat_float("ghost_tail_gain", 0.7)
        for wet_tail, offset_f, avail in ghost_tails:
            if avail <= 0:
                continue
            tail_avail = min(wet_tail.shape[1], avail)
            if tail_avail <= 0:
                continue
            abs_s = max(win_s, offset_f)
            abs_e = min(extras_end, offset_f + tail_avail)
            if abs_e <= abs_s:
                continue
            src_s = abs_s - offset_f
            src_e = abs_e - offset_f
            scaled = wet_tail[:, src_s:src_e] * ghost_gain
            extras_win[:, abs_s - win_s : abs_e - win_s] += scaled
            in_win_e = min(abs_e, win_e)
            if in_win_e > abs_s:
                output[:, abs_s:in_win_e] += scaled[:, : in_win_e - abs_s]

    # Seam integrity: copy untouched source A before the transition window and
    # untouched source B after the transition window so audio outside the window
    # nulls sample-exactly against the source mixes (even with imperfect stems).
    warp_ratio_b_meta = float(plan.metadata.get("warp_ratio_b", 1.0) or 1.0)
    b_src_window_frames = win_len
    if enable_tempo_lock and abs(warp_ratio_b_meta - 1.0) > 0.005 and win_len > 0:
        from ..transitions.warp_map import PiecewiseWarpMap, compute_drums_bass_silence_time_s

        hold_end_s = plan.metadata.get("warp_hold_end_s")
        if hold_end_s is None:
            hold_end_s = compute_drums_bass_silence_time_s(plan.automations, plan.duration_s)
        warp_map_tail = PiecewiseWarpMap(plan.duration_s, warp_ratio_b_meta, float(hold_end_s))
        b_src_window_frames = warp_map_tail.source_frames_consumed(sample_rate)
    b_tail_start = int(round(cue_offset_b_s * sample_rate)) + b_src_window_frames

    if win_len > 1:
        res_fade_len = min(int(round(0.25 * sample_rate)), win_len // 2)
        if res_fade_len >= 2:
            a_stem_autos = [au for au in plan.automations if au.source == "a" and au.stem != MIX_STEM]
            if a_stem_autos and all(au.points[0].gain_db >= -3.0 for au in a_stem_autos):
                a_mix_buf = resolve("a", MIX_STEM)
                avail_a = min(res_fade_len, max(0, a_mix_buf.frames - win_s))
                if avail_a > 0:
                    sum_a = np.zeros((output.shape[0], avail_a), dtype=np.float64)
                    for au in a_stem_autos:
                        st = resolve("a", au.stem).samples[:, win_s : win_s + avail_a]
                        sum_a[:, : st.shape[1]] += st
                    res_a = a_mix_buf.samples[:, win_s : win_s + avail_a] - sum_a
                    if float(np.max(np.abs(res_a))) > 1e-9:
                        w_a = 0.5 * (
                            1.0 + np.cos(np.pi * np.arange(avail_a, dtype=np.float64) / max(1, avail_a - 1))
                        )
                        output[:, win_s : win_s + avail_a] += res_a * w_a[np.newaxis, :]

            b_stem_autos = [au for au in plan.automations if au.source == "b" and au.stem != MIX_STEM]
            if b_stem_autos and all(au.points[-1].gain_db >= -3.0 for au in b_stem_autos):
                b_mix_buf = resolve("b", MIX_STEM)
                b_win_end_src = b_tail_start
                b_res_start_src = max(0, b_win_end_src - res_fade_len)
                avail_b = min(b_win_end_src, b_mix_buf.frames) - b_res_start_src
                if avail_b > 0:
                    sum_b = np.zeros((output.shape[0], avail_b), dtype=np.float64)
                    for au in b_stem_autos:
                        st = resolve("b", au.stem).samples[:, b_res_start_src : b_res_start_src + avail_b]
                        sum_b[:, : st.shape[1]] += st
                    res_b = b_mix_buf.samples[:, b_res_start_src : b_res_start_src + avail_b] - sum_b
                    if float(np.max(np.abs(res_b))) > 1e-9:
                        w_b = 0.5 * (
                            1.0 - np.cos(np.pi * np.arange(avail_b, dtype=np.float64) / max(1, avail_b - 1))
                        )
                        out_start = win_e - avail_b
                        output[:, out_start:win_e] += res_b * w_b[np.newaxis, :]

    if win_s > 0:
        a_mix_buf = resolve("a", MIX_STEM)
        copy_a = min(win_s, a_mix_buf.frames)
        if copy_a > 0:
            output[:, :copy_a] = a_mix_buf.samples[:, :copy_a]
    if win_e < total_frames:
        b_mix_buf = resolve("b", MIX_STEM)
        copy_b = min(total_frames - win_e, max(0, b_mix_buf.frames - b_tail_start))
        if copy_b > 0:
            output[:, win_e : win_e + copy_b] = b_mix_buf.samples[:, b_tail_start : b_tail_start + copy_b]

    post_extras = extras_win[:, win_len:]
    if post_extras.shape[1] > 0:
        output[:, win_e : win_e + post_extras.shape[1]] += post_extras

    applied_window_gain_db = 0.0
    tail_idx = np.flatnonzero(np.any(post_extras != 0.0, axis=0))
    region_e = win_e + (int(tail_idx[-1]) + 1 if tail_idx.size else 0)
    if cfg.render.prevent_clipping and win_e > win_s:
        ceiling = min(cfg.render.peak_ceiling, float(10.0 ** (-1.0 / 20.0)))  # -1 dBTP
        region = output[:, win_s:region_e]
        if true_peak_envelope(region).max(initial=0.0) > ceiling:
            gain = true_peak_gain(region, sample_rate, ceiling)
            edge = min(int(round(0.005 * sample_rate)), gain.size // 2)
            if edge > 1:
                ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(edge) / edge))
                gain[:edge] = 1.0 - (1.0 - gain[:edge]) * ramp
                gain[-edge:] = 1.0 - (1.0 - gain[-edge:]) * ramp[::-1]
            region *= gain
            np.clip(region, -ceiling, ceiling, out=region)
            applied_window_gain_db = float(20.0 * np.log10(gain.min()))
            add_unique_note(
                notes,
                f"Peak limiter reduced gain by up to {-applied_window_gain_db:.2f} dB "
                "around transient peaks to prevent clipping.",
            )

    for label, part in (("Song A", output[:, :win_s]), ("Song B", output[:, region_e:])):
        if part.size and np.abs(part).max() > 10.0 ** (-1.0 / 20.0):
            add_unique_note(notes, f"{label} source is already above -1 dBFS; copied unchanged.")

    add_unique_note(
        notes,
        f"Rendered {len(plan.automations)} stem automation(s) with strategy "
        f"'{plan.strategy}'.",
    )
    if any(automation.stem != MIX_STEM for automation in plan.automations):
        add_unique_note(
            notes,
            "Stem-level rendering uses the provided stems; the full mixes are "
            "copied directly outside the transition window.",
        )

    final_cfg = replace(cfg.render, prevent_clipping=False)
    res = finalize_output(
        output,
        sample_rate,
        config=final_cfg,
        notes=notes,
        label="transition output",
    )
    if applied_window_gain_db < 0.0:
        return RenderResult(audio=res.audio, notes=res.notes, master_gain_db=applied_window_gain_db)
    return res
