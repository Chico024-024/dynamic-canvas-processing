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
    generate_harmonic_shimmer_swell,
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


def _apply_cepstral_formant_transfer(
    orig_audio: np.ndarray,
    shifted_audio: np.ndarray,
    sr: int,
    *,
    lifter_ms: float = 1.6,
    max_ratio_db: float = 12.0,
) -> np.ndarray:
    """Transfer the smoothed spectral (formant) envelope of `orig_audio` onto `shifted_audio`.

    Uses real-cepstrum liftering of STFT log-magnitudes so pitch harmonics move while
    the singer's vocal tract formants stay anchored to the original timbre.
    """
    n_src = min(orig_audio.shape[1], shifted_audio.shape[1])
    if n_src < 256:
        return shifted_audio

    from scipy import signal

    n_fft = max(128, min(2048, (n_src // 2) * 2))
    hop = max(32, n_fft // 4)
    win = np.hanning(n_fft).astype(np.float64)

    # Low-quefrency raised-cosine lifter separates formant envelope (<~1.6 ms) from pitch ripples.
    q_keep = max(4, min(n_fft // 6, int(round(lifter_ms * 0.001 * sr))))
    q_end = min(n_fft // 2, max(q_keep + 2, int(round(1.5 * q_keep))))
    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[:q_keep] = 1.0
    taper_len = q_end - q_keep
    if taper_len > 0:
        taper = 0.5 * (1.0 + np.cos(np.pi * np.arange(taper_len, dtype=np.float64) / taper_len))
        lifter[q_keep:q_end] = taper
    for k in range(1, n_fft // 2):
        lifter[n_fft - k] = lifter[k]

    max_lin = float(10.0 ** (abs(max_ratio_db) / 20.0))
    min_lin = 1.0 / max_lin
    out = np.empty_like(shifted_audio, dtype=np.float64)

    for ch in range(shifted_audio.shape[0]):
        orig_ch = orig_audio[ch, :n_src].astype(np.float64, copy=False)
        shift_ch = shifted_audio[ch, :n_src].astype(np.float64, copy=False)
        _, _, Z_orig = signal.stft(orig_ch, nperseg=n_fft, noverlap=n_fft - hop, window=win, boundary="zeros")
        _, _, Z_shift = signal.stft(shift_ch, nperseg=n_fft, noverlap=n_fft - hop, window=win, boundary="zeros")

        n_frames = min(Z_orig.shape[1], Z_shift.shape[1])
        M_orig = np.abs(Z_orig[:, :n_frames])
        M_shift = np.abs(Z_shift[:, :n_frames])
        P_shift = np.angle(Z_shift[:, :n_frames])

        log_orig = np.log(np.maximum(M_orig, 1e-7))
        log_shift = np.log(np.maximum(M_shift, 1e-7))
        ceps_orig = np.fft.irfft(log_orig, n=n_fft, axis=0)
        ceps_shift = np.fft.irfft(log_shift, n=n_fft, axis=0)

        env_orig = np.exp(np.fft.rfft(ceps_orig * lifter[:, np.newaxis], n=n_fft, axis=0).real)
        env_shift = np.exp(np.fft.rfft(ceps_shift * lifter[:, np.newaxis], n=n_fft, axis=0).real)

        raw_ratio = env_orig / np.maximum(env_shift, 1e-6)
        ratio = np.clip(raw_ratio, min_lin, max_lin)
        # Softly relax toward unity on near-silent frames to avoid lifting noise floors.
        active = np.clip((env_shift - 1e-4) / 1e-3, 0.0, 1.0)
        ratio = 1.0 + (ratio - 1.0) * active

        Z_out = Z_shift.copy()
        Z_out[:, :n_frames] = (M_shift * ratio) * np.exp(1j * P_shift)
        _, recon = signal.istft(Z_out, nperseg=n_fft, noverlap=n_fft - hop, window=win, boundary=True)
        if recon.size >= n_src:
            out[ch, :n_src] = recon[:n_src]
        else:
            out[ch, :recon.size] = recon
            out[ch, recon.size:n_src] = 0.0

    if out.shape[1] > n_src:
        out[:, n_src:] = shifted_audio[:, n_src:]
    return out.astype(shifted_audio.dtype, copy=False)


def _pitch_shift_vocal_semitones(
    audio: np.ndarray,
    sr: int,
    semitones: float,
    *,
    preserve_formants: bool = True,
) -> np.ndarray:
    """Pitch-shift a short vocal window by up to +-2 semitones without changing length.

    Uses the existing phase vocoder to time-stretch by 2^(semitones/12), performs
    zero-padded FFT sinc resampling back to the exact original length, and optionally
    applies cepstral spectral-envelope formant transfer to retain natural vocal timbre.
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
    if preserve_formants:
        shifted = _apply_cepstral_formant_transfer(audio, shifted, sr)
    return shifted.astype(audio.dtype, copy=False)


def _pitch_shift_instrumental_hold_and_glide(
    audio: np.ndarray,
    sr: int,
    semitones: float,
    hold_end_idx: int,
    glide_end_idx: int,
) -> np.ndarray:
    """Pitch-shift `audio` by `semitones` up to `hold_end_idx`, then glide to 0 st by `glide_end_idx`.

    Pre-warps the phase-vocoder time axis by the integral of the instantaneous pitch ratio
    curve `r(t) = 2^(semi(t)/12)`, then reads back through 2x FFT-oversampled interpolation
    so pitch returns smoothly to 0 semitones with zero timing drift and zero beating.
    """
    semi = float(np.clip(semitones, -2.0, 2.0))
    n_seg = audio.shape[1]
    if abs(semi) < 0.05 or n_seg < 256:
        return audio

    from scipy.signal import resample

    h_end = max(0, min(n_seg, int(hold_end_idx)))
    g_end = max(h_end, min(n_seg, int(glide_end_idx)))
    semi_curve = np.zeros(n_seg, dtype=np.float64)
    semi_curve[:h_end] = semi
    glide_len = g_end - h_end
    if glide_len > 1:
        u = np.linspace(0.0, 1.0, glide_len, dtype=np.float64)
        semi_curve[h_end:g_end] = semi * 0.5 * (1.0 + np.cos(np.pi * u))

    r_curve = np.power(2.0, semi_curve / 12.0)
    s_grid = np.empty(n_seg, dtype=np.float64)
    s_grid[0] = 0.0
    if n_seg > 1:
        np.cumsum(r_curve[:-1], out=s_grid[1:])
    total_int_len = max(64, int(np.ceil(s_grid[-1])) + 2)

    fft_size = max(128, min(2048, (n_seg // 2) * 2))
    hop = max(32, fft_size // 4)
    n_out_frames = max(2, int(np.ceil(total_int_len / hop)) + 2)
    out_sample_pos = np.arange(n_out_frames, dtype=np.float64) * hop
    src_sample_pos = np.interp(out_sample_pos, s_grid, np.arange(n_seg, dtype=np.float64))
    src_steps = src_sample_pos / hop

    stretched = time_stretch_phase_vocoder_numpy(
        audio.astype(np.float32, copy=False),
        float(np.mean(r_curve)),
        n_fft=fft_size,
        hop_length=hop,
        source_time_steps_frames=src_steps,
    )
    if stretched.shape[1] < total_int_len:
        stretched = np.pad(stretched, ((0, 0), (0, total_int_len - stretched.shape[1])))
    else:
        stretched = stretched[:, :total_int_len]

    # 2x FFT oversampling + linear interpolation avoids aliasing & wrap-around artifacts.
    stretched_2x = resample(stretched.astype(np.float64), total_int_len * 2, axis=1)
    coord_2x = np.clip(s_grid * 2.0, 0.0, float(stretched_2x.shape[1] - 1))
    grid_idx = np.arange(stretched_2x.shape[1], dtype=np.float64)
    out = np.empty((audio.shape[0], n_seg), dtype=np.float64)
    for ch in range(audio.shape[0]):
        out[ch] = np.interp(coord_2x, grid_idx, stretched_2x[ch])
    return out.astype(audio.dtype, copy=False)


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


def _sliding_rms(audio: np.ndarray, win_samples: int) -> np.ndarray:
    """Fast O(N) centered sliding RMS envelope over stereo/mono `audio`."""
    seg = audio.astype(np.float64, copy=False)
    energy = np.mean(seg * seg, axis=0)
    n = energy.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    w = max(1, min(int(win_samples), n))
    half_l = w // 2
    half_r = w - half_l
    padded = np.pad(energy, (half_l, half_r), mode="edge")
    cs = np.empty(padded.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(padded, out=cs[1:])
    mean_sq = (cs[w : w + n] - cs[:n]) / float(w)
    return np.sqrt(np.maximum(mean_sq, 0.0))


def _compute_vocal_rider_env(
    a_voc_seg: np.ndarray,
    b_bed_seg: np.ndarray,
    sr: int,
    *,
    target_margin_db: float = 2.5,
    min_db: float = -4.0,
    max_db: float = 6.0,
    rms_win_s: float = 0.150,
) -> np.ndarray | None:
    """Return bounded linear gain curve riding Song A vocals ~2.5 dB above Song B's bed."""
    seg_len = min(a_voc_seg.shape[1], b_bed_seg.shape[1])
    if seg_len <= 64:
        return None

    win = max(16, int(round(rms_win_s * sr)))
    rms_a = _sliding_rms(a_voc_seg[:, :seg_len], win)
    rms_b = _sliding_rms(b_bed_seg[:, :seg_len], win)
    if float(np.max(rms_a)) < 0.010 or float(np.max(rms_b)) < 0.002:
        return None

    # Only ride active vocal syllables; relax smoothly back to 0 dB during pauses so bleed isn't boosted.
    activity = np.clip((rms_a - 0.010) / 0.030, 0.0, 1.0)
    bed_present = (rms_b > 0.002).astype(np.float64)
    desired_db = 20.0 * np.log10((rms_b + 1e-6) / (rms_a + 1e-6)) + float(target_margin_db)
    raw_db = np.clip(desired_db, float(min_db), float(max_db)) * activity * bed_present

    # Smooth the gain curve over ~150 ms so syllables transition transparently without zipper noise.
    smooth_w = max(8, min(seg_len, int(round(rms_win_s * sr))))
    half_l = smooth_w // 2
    half_r = smooth_w - half_l
    pad_db = np.pad(raw_db, (half_l, half_r), mode="edge")
    cs = np.empty(pad_db.size + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(pad_db, out=cs[1:])
    rider_db = (cs[smooth_w : smooth_w + seg_len] - cs[:seg_len]) / float(smooth_w)

    # Raised-cosine edge taper so entering/exiting the bridge window cannot click.
    edge = min(int(round(0.025 * sr)), seg_len // 3)
    if edge >= 4:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(edge, dtype=np.float64) / edge))
        rider_db[:edge] *= ramp
        rider_db[-edge:] *= ramp[::-1]

    if float(np.max(np.abs(rider_db))) < 0.05:
        return None
    return np.power(10.0, rider_db / 20.0)


def _find_final_vocal_peak_frame(
    voc_audio: np.ndarray,
    search_start_f: int,
    search_end_f: int,
    sr: int,
) -> int | None:
    """Return absolute sample index of the final prominent vocal energy peak in window."""
    n_total = voc_audio.shape[1]
    s = max(0, min(n_total, int(search_start_f)))
    e = max(s, min(n_total, int(search_end_f)))
    if e - s < 64:
        return None

    env_win = max(16, int(round(0.025 * sr)))
    env = _sliding_rms(voc_audio[:, s:e], env_win)
    max_rms = float(np.max(env))
    if max_rms < 0.015:
        return None

    # Downsample to ~10 ms hops to locate the final local energy peak robustly.
    hop = max(1, int(round(0.010 * sr)))
    env_ds = env[::hop]
    threshold = 0.35 * max_rms
    if env_ds.size >= 3:
        peaks = [
            i
            for i in range(1, env_ds.size - 1)
            if env_ds[i] >= threshold and env_ds[i] >= env_ds[i - 1] and env_ds[i] >= env_ds[i + 1]
        ]
        if peaks:
            return s + int(peaks[-1] * hop)
    return s + int(np.argmax(env))


def _generate_last_syllable_tail_catch(
    voc_audio: np.ndarray,
    peak_frame: int,
    sr: int,
    bpm: float,
    channels: int,
    *,
    enable_fdn: bool = True,
) -> tuple[np.ndarray, int] | None:
    """Build a 1.5-beat FDN reverb + band-passed delay throw starting on the final vocal syllable."""
    from scipy.signal import butter, sosfiltfilt

    beat_s = 60.0 / max(float(bpm), 40.0)
    pre_f = int(round(np.clip(0.30 * beat_s, 0.08, 0.30) * sr))
    post_f = int(round(np.clip(0.15 * beat_s, 0.04, 0.15) * sr))
    syl_s = max(0, int(peak_frame) - pre_f)
    syl_e = min(voc_audio.shape[1], int(peak_frame) + post_f)
    if syl_e - syl_s < 64:
        return None

    syllable = _declick(
        voc_audio[:, syl_s:syl_e].astype(np.float32, copy=True),
        sr,
        fade_in_s=0.012,
        fade_out_s=0.030,
    )
    tail_len = max(128, int(round(1.5 * beat_s * sr)))
    total_len = syllable.shape[1] + tail_len
    padded = np.concatenate(
        [syllable, np.zeros((syllable.shape[0], tail_len), dtype=np.float32)],
        axis=1,
    )
    throw = np.zeros((channels, total_len), dtype=np.float64)

    # 1. Lush FDN reverb bloom across 1.5 beats
    if enable_fdn:
        try:
            rev = process_fdn_freeze_numpy(
                padded,
                sr=sr,
                freeze_start_sample=None,
                freeze_end_sample=None,
                feedback_gain=0.80,
                wet_mix=0.50,
                dry_mix=0.0,
            ).astype(np.float64)
            throw += rev[:channels, :total_len]
        except Exception:
            pass

    # 2. Band-passed (400-4000 Hz) constant-power tempo-synced delay throw
    nyq = 0.5 * sr
    lo = 400.0 / nyq
    hi = min(0.95, 4000.0 / nyq)
    if 0.0 < lo < hi:
        mono_syl = np.mean(syllable.astype(np.float64, copy=False), axis=0, keepdims=True)
        sos_bp = butter(2, [lo, hi], btype="bandpass", output="sos")
        bp_mono = sosfiltfilt(sos_bp, mono_syl, axis=1)[0]
        tap_delay = max(1, int(round(0.5 * beat_s * sr)))
        syl_len = bp_mono.size
        taps = (
            (0.32, 0.18 * np.pi),
            (0.20, 0.32 * np.pi),
            (0.11, 0.25 * np.pi),
        )
        for tap_idx, (gain_lin, theta) in enumerate(taps):
            pos = (tap_idx + 1) * tap_delay
            avail = min(syl_len, total_len - pos)
            if avail <= 0:
                break
            if channels == 2:
                throw[0, pos : pos + avail] += bp_mono[:avail] * (gain_lin * float(np.cos(theta)))
                throw[1, pos : pos + avail] += bp_mono[:avail] * (gain_lin * float(np.sin(theta)))
            else:
                throw[:, pos : pos + avail] += bp_mono[:avail] * gain_lin

    # Smooth cosine fade-out across final 25% so the throw melts cleanly across Song B's drop.
    fade_n = min(total_len // 2, max(16, int(round(0.25 * total_len))))
    throw[:, -fade_n:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_n, dtype=np.float64) / fade_n))
    return _declick(throw, sr, fade_in_s=0.008, fade_out_s=0.025), syl_s


def _find_highest_transient_phrase(
    audio: np.ndarray,
    start_f: int,
    end_f: int,
    phrase_len: int,
    sr: int,
) -> tuple[int, int] | None:
    """Return [s, e] of the highest-transient 1-beat phrase inside [start_f, end_f]."""
    n_total = audio.shape[1]
    s = max(0, min(n_total, int(start_f)))
    e = max(s, min(n_total, int(end_f)))
    p_len = max(64, int(phrase_len))
    if e - s <= p_len:
        if e - s < 64:
            return None
        rms = float(np.sqrt(np.mean(audio[:, s:e].astype(np.float64) ** 2)))
        return (s, e) if rms >= 0.010 else None

    hop = max(16, int(round(0.010 * sr)))
    mono = np.mean(audio[:, s:e].astype(np.float64, copy=False), axis=0)
    n_frames = mono.size // hop
    if n_frames < 2:
        return None
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(frames * frames, axis=1))
    flux = np.zeros_like(env)
    flux[1:] = np.maximum(0.0, env[1:] - env[:-1])

    w_frames = max(1, min(n_frames, p_len // hop))
    cs_flux = np.empty(n_frames + 1, dtype=np.float64)
    cs_flux[0] = 0.0
    np.cumsum(flux, out=cs_flux[1:])
    cs_sq = np.empty(n_frames + 1, dtype=np.float64)
    cs_sq[0] = 0.0
    np.cumsum(env * env, out=cs_sq[1:])

    win_flux = (cs_flux[w_frames:] - cs_flux[:-w_frames]) / float(w_frames)
    win_rms = np.sqrt(np.maximum(0.0, (cs_sq[w_frames:] - cs_sq[:-w_frames]) / float(w_frames)))
    scores = win_flux * win_rms
    scores[win_rms < 0.010] = -1.0
    best = int(np.argmax(scores))
    if scores[best] < 0.0:
        return None
    ps = s + best * hop
    pe = min(e, ps + p_len)
    return (ps, pe) if pe - ps >= 64 else None


def _build_hook_tease_calls(
    b_other: np.ndarray | None,
    b_vocals: np.ndarray | None,
    cue_f_b: int,
    search_end_f: int,
    sr: int,
    bpm_pre: float,
    bpm_post: float,
    win_s: int,
    intro_frame: int,
) -> list[tuple[np.ndarray, int]]:
    """Build two subtle off-beat band-passed (450-3500 Hz) Song B hook tease calls (-11 dB, -8 dB)."""
    from scipy.signal import butter, sosfiltfilt

    beat_pre_s = 60.0 / max(float(bpm_pre), 40.0)
    beat_post_s = 60.0 / max(float(bpm_post), 40.0)
    extract_len = max(64, int(round(beat_post_s * sr)))
    max_call_len = max(64, int(round(beat_pre_s * sr)))

    chosen: np.ndarray | None = None
    for candidate in (b_other, b_vocals):
        if candidate is None or candidate.shape[1] < 64:
            continue
        loc = _find_highest_transient_phrase(candidate, cue_f_b, search_end_f, extract_len, sr)
        if loc is not None:
            seg = candidate[:, loc[0] : loc[1]].astype(np.float64, copy=True)
            if seg.shape[1] > max_call_len:
                seg = seg[:, :max_call_len]
            if float(np.sqrt(np.mean(seg * seg))) >= 0.015 or candidate is b_vocals:
                chosen = seg
                break
    if chosen is None or chosen.shape[1] < 64:
        return []

    nyq = 0.5 * sr
    lo = 450.0 / nyq
    hi = min(0.95, 3500.0 / nyq)
    if not (0.0 < lo < hi):
        return []
    sos_bp = butter(3, [lo, hi], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos_bp, chosen, axis=1)

    peak = float(np.max(np.abs(filtered)))
    if peak < 1e-6:
        return []
    # Normalize gently toward 0.7 peak with max +6 dB makeup so quiet riffs stay audible without lifting noise.
    norm_gain = min(2.0, 0.7 / peak)
    phrase = _declick((filtered * norm_gain).astype(np.float32), sr, fade_in_s=0.010, fade_out_s=0.025)
    p_len = phrase.shape[1]

    avail_intro = intro_frame - win_s
    if avail_intro <= p_len + 64:
        return []

    # Two off-beat calls during the 2 bars right before t_intro_s ("&" of beat 2, "&" of beat 3).
    pos_1 = intro_frame - int(round(6.5 * beat_pre_s * sr))
    pos_2 = intro_frame - int(round(2.5 * beat_pre_s * sr))
    max_pos = intro_frame - p_len
    if pos_1 < win_s:
        pos_1 = win_s + int(round(0.25 * (max_pos - win_s)))
    if pos_2 < pos_1 + p_len or pos_2 > max_pos:
        pos_2 = win_s + int(round(0.65 * (max_pos - win_s)))

    calls: list[tuple[np.ndarray, int]] = []
    for db, pos in ((-11.0, pos_1), (-8.0, pos_2)):
        pos_c = max(win_s, min(max_pos, int(pos)))
        calls.append((phrase * float(10.0 ** (db / 20.0)), pos_c))
    return calls


def _compute_shared_kick_duck_env(
    b_drums_seg: np.ndarray,
    sr: int,
    bpm: float,
    *,
    max_duck_db: float = 2.0,
    release_beat_fraction: float = 0.25,
) -> np.ndarray | None:
    """Compute a shared subtle kick-keyed sidechain gain envelope (1.5-2.5 dB dip, <150 Hz key)."""
    seg_len = b_drums_seg.shape[1]
    if seg_len <= 64:
        return None

    from scipy import signal

    nyq = 0.5 * sr
    sos_lp = signal.butter(2, min(150.0, 0.45 * sr) / nyq, btype="lowpass", output="sos")
    kick_key = signal.sosfilt(sos_lp, b_drums_seg.astype(np.float64), axis=1).astype(np.float32)
    if float(np.max(np.abs(kick_key))) < 0.01:
        return None

    probe = np.ones((2, seg_len), dtype=np.float32)
    raw_gain = process_sidechain_compressor_numpy(
        probe,
        kick_key,
        sr=sr,
        bpm=bpm,
        attack_ms=2.0,
        release_beat_fraction=release_beat_fraction,
        threshold_db=-18.0,
        ratio=2.5,
    )[0].astype(np.float64)

    gr_db = 20.0 * np.log10(np.maximum(raw_gain, 1e-6))
    capped_db = np.clip(gr_db, -min(2.5, abs(float(max_duck_db))), 0.0)
    # Taper smoothly at segment boundaries so both tracks enter/exit the glue pulse cleanly.
    edge = min(int(round(0.015 * sr)), seg_len // 3)
    if edge >= 4:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(edge, dtype=np.float64) / edge))
        capped_db[:edge] *= ramp
        capped_db[-edge:] *= ramp[::-1]

    if float(np.min(capped_db)) > -0.05:
        return None
    return np.power(10.0, capped_db / 20.0)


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
    """Duration of the output timeline for a plan (warp-aware for Song B)."""
    cue_s = max(0.0, float(plan.metadata.get("cue_offset_b_s", 0.0) or 0.0))
    warp_ratio_b = float(plan.metadata.get("warp_ratio_b", 1.0) or 1.0)
    if abs(warp_ratio_b - 1.0) > 0.005 and plan.duration_s > 0.0:
        from ..transitions.warp_map import PiecewiseWarpMap, compute_drums_bass_silence_time_s

        hold_end_s = plan.metadata.get("warp_hold_end_s")
        if hold_end_s is None:
            hold_end_s = compute_drums_bass_silence_time_s(plan.automations, plan.duration_s)
        wm = PiecewiseWarpMap(plan.duration_s, warp_ratio_b, float(hold_end_s))
        sr = song_a.sample_rate
        b_src_win_s = wm.source_frames_consumed(sr) / sr
        remaining_tail_s = max(0.0, song_b.duration_s - (cue_s + b_src_win_s))
        return max(song_a.duration_s, plan.start_time_s + plan.duration_s + remaining_tail_s)
    remaining_b = max(0.0, song_b.duration_s - cue_s)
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

    b_src_win_frames = int(round(plan.duration_s * sample_rate))
    warp_ratio_b_init = float(plan.metadata.get("warp_ratio_b", 1.0) or 1.0)
    enable_tempo_lock_init = bool(
        (plan.metadata.get("dcp_features") or {}).get("enable_tempo_lock", getattr(cfg.dcp_features, "enable_tempo_lock", True))
        if isinstance(plan.metadata.get("dcp_features"), dict)
        else getattr(cfg.dcp_features, "enable_tempo_lock", True)
    )
    if enable_tempo_lock_init and abs(warp_ratio_b_init - 1.0) > 0.005 and b_src_win_frames > 0:
        from ..transitions.warp_map import PiecewiseWarpMap, compute_drums_bass_silence_time_s

        hold_end_init = plan.metadata.get("warp_hold_end_s")
        if hold_end_init is None:
            hold_end_init = compute_drums_bass_silence_time_s(plan.automations, plan.duration_s)
        wm_init = PiecewiseWarpMap(plan.duration_s, warp_ratio_b_init, float(hold_end_init))
        b_src_win_frames = wm_init.source_frames_consumed(sample_rate)
    b_tail_start_init = cue_start_frames + b_src_win_frames
    remaining_b_tail = max(0, b_max_frames - b_tail_start_init)
    win_s_init = int(round(plan.start_time_s * sample_rate))
    win_e_init = int(round((plan.start_time_s + plan.duration_s) * sample_rate))
    total_frames = max(song_a.frames, win_e_init + remaining_b_tail)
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
    enable_formant_preservation = _feat_bool("enable_formant_preservation", True)
    enable_vocal_rider = _feat_bool("enable_vocal_rider", True)
    enable_tail_catch = _feat_bool("enable_tail_catch", True)
    enable_hook_tease = _feat_bool("enable_hook_tease", True)
    enable_shared_kick_glue = _feat_bool("enable_shared_kick_glue", True)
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
    if plan.metadata.get("studio_remix") and plan.metadata.get("mashup_reason"):
        add_unique_note(notes, str(plan.metadata["mashup_reason"]))
    bridge_archetype = str(
        plan.metadata.get("bridge_archetype")
        or ("vocal_over_beat" if mashup_active else "standard")
    )
    is_pivot_mode = mashup_active and bridge_archetype == "percussive_harmonic_pivot"
    from ..transitions.harmonic_pivot import calibrate_effect_level_db
    a_ref_win = song_a.samples[:, max(0, win_s - int(round(2.0 * sample_rate))) : win_e]
    b_ref_win = song_b.samples[:, cue_start_frames : min(song_b.frames, cue_start_frames + max(1, win_len))]
    a_ref_rms = float(np.sqrt(np.mean(a_ref_win.astype(np.float64) ** 2))) if a_ref_win.size else 0.12
    b_ref_rms = float(np.sqrt(np.mean(b_ref_win.astype(np.float64) ** 2))) if b_ref_win.size else 0.12
    ref_rms = float(np.clip(0.5 * (a_ref_rms + b_ref_rms), 0.04, 0.35))
    raw_pitch_target = str(plan.metadata.get("mashup_pitch_target", "auto") or "auto").lower()
    if abs(mashup_pitch_semitones) < 0.05:
        mashup_pitch_target = "none"
    elif raw_pitch_target in ("instrumental_b", "vocal_a"):
        mashup_pitch_target = raw_pitch_target
    elif abs(mashup_pitch_semitones) <= 1.05 and stems_b is not None and (
        "other" in stems_b or "bass" in stems_b
    ):
        # Instrumental-first: for +-1 st gaps shift Song B harmonic stems so the vocal stays untouched.
        mashup_pitch_target = "instrumental_b"
    else:
        mashup_pitch_target = "vocal_a"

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
    beat_post_s = 60.0 / max(bpm_post, 40.0)
    default_breath_s = max(t_intro_rel, t_impact_rel - min(0.32, 0.5 * beat_pre_s))
    t_breath_rel = float(plan.metadata.get("t_breath_s", default_breath_s))
    throw_tails: list[tuple[np.ndarray, int]] = []
    mashup_voc_a_processed: np.ndarray | None = None
    shared_kick_env: np.ndarray | None = None
    shared_kick_env_computed = False
    mashup_b_bed: np.ndarray | None = None
    mashup_b_bed_computed = False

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

        # Upgrade 1: Instrumental-first pitch-lock (+-1 st shifts Song B other/bass with 2-beat glide
        # back to 0 st at impact_frame, leaving vocals untouched) + formant-preserving vocal shift.
        if mashup_active and mashup_pitch_target == "vocal_a":
            if (
                str(automation.source).lower() == "a"
                and str(automation.stem).lower() == "vocals"
                and 0.05 <= abs(mashup_pitch_semitones) <= 2.0
            ):
                try:
                    p_start = max(0, int(round((transition_start_in_audio_s + t_intro_rel) * sample_rate)))
                    p_end = min(audio_to_process.shape[1], int(round((transition_start_in_audio_s + t_impact_rel) * sample_rate)))
                    if p_end - p_start >= 256:
                        audio_to_process = audio_to_process.copy()
                        dry_voc = audio_to_process[:, p_start:p_end]
                        shifted_voc = _pitch_shift_vocal_semitones(
                            dry_voc,
                            sample_rate,
                            mashup_pitch_semitones,
                            preserve_formants=enable_formant_preservation,
                        )
                        audio_to_process[:, p_start:p_end] = _blend_effect_edges(
                            dry_voc,
                            shifted_voc,
                            sample_rate,
                            at_start=(p_start > 0),
                            at_end=(p_end < audio_to_process.shape[1]),
                            crossfade_ms=15.0,
                        )
                        fp_tag = "formant-preserving " if enable_formant_preservation else ""
                        add_unique_note(
                            notes,
                            f"Song C Mashup: {fp_tag}pitch-locked Song A vocals by {mashup_pitch_semitones:+.2f} semitones into Song B key.",
                        )
                except Exception:
                    pass
        elif mashup_active and mashup_pitch_target == "instrumental_b":
            if (
                str(automation.source).lower() == "b"
                and str(automation.stem).lower() in ("other", "bass")
                and 0.05 <= abs(mashup_pitch_semitones) <= 2.0
            ):
                try:
                    shift_b = -float(mashup_pitch_semitones)
                    p_start = max(0, int(round(transition_start_in_audio_s * sample_rate)))
                    hold_abs = int(round((transition_start_in_audio_s + t_impact_rel) * sample_rate))
                    glide_abs = int(
                        round((transition_start_in_audio_s + t_impact_rel + 2.0 * beat_post_s) * sample_rate)
                    )
                    max_end = min(audio_to_process.shape[1], int(round((transition_start_in_audio_s + plan.duration_s) * sample_rate)))
                    p_end = min(max_end, max(hold_abs, glide_abs))
                    if p_end - p_start >= 256 and hold_abs > p_start:
                        audio_to_process = audio_to_process.copy()
                        dry_inst = audio_to_process[:, p_start:p_end]
                        shifted_inst = _pitch_shift_instrumental_hold_and_glide(
                            dry_inst,
                            sample_rate,
                            shift_b,
                            hold_end_idx=hold_abs - p_start,
                            glide_end_idx=p_end - p_start,
                        )
                        audio_to_process[:, p_start:p_end] = _blend_effect_edges(
                            dry_inst,
                            shifted_inst,
                            sample_rate,
                            at_start=(p_start > 0),
                            at_end=(p_end < audio_to_process.shape[1]),
                            crossfade_ms=15.0,
                        )
                        add_unique_note(
                            notes,
                            f"Song C Mashup: instrumental-first pitch-lock shifted Song B '{automation.stem}' "
                            f"by {shift_b:+.2f} semitones with 2-beat glide to 0 st at drop (vocals untouched).",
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

        # Upgrade 2: Syllable-by-syllable auto-leveling vocal rider inside [t_intro_rel, t_breath_rel].
        if (
            mashup_active
            and enable_vocal_rider
            and str(automation.source).lower() == "a"
            and str(automation.stem).lower() == "vocals"
            and sources["b"][1]
        ):
            try:
                r_start_a = max(0, int(round((transition_start_in_audio_s + t_intro_rel) * sample_rate)))
                r_end_a = min(available, int(round((transition_start_in_audio_s + t_breath_rel) * sample_rate)))
                r_len = r_end_a - r_start_a
                if r_len > 64:
                    if not mashup_b_bed_computed:
                        mashup_b_bed_computed = True
                        cue_f_b = int(round(cue_offset_b_s * sample_rate))
                        bed_s = cue_f_b + int(round(t_intro_rel * sample_rate))
                        bed_e = bed_s + r_len
                        comp_db_bed = float(plan.metadata.get("loudness_compensation_db", 0.0) or 0.0)
                        comp_lin_bed = float(10.0 ** (comp_db_bed / 20.0)) if abs(comp_db_bed) > 0.01 else 1.0
                        rel_t_bed = np.arange(r_len, dtype=np.float64) / sample_rate + t_intro_rel
                        bed_acc = np.zeros((song_a.channels, r_len), dtype=np.float64)
                        for b_au in by_source["b"]:
                            if b_au.stem in ("drums", "bass", "other"):
                                b_buf = resolve("b", b_au.stem).samples
                                b_avail = min(r_len, max(0, b_buf.shape[1] - bed_s))
                                if b_avail > 0:
                                    b_gains = interpolate_gain(
                                        b_au.points,
                                        rel_t_bed[:b_avail],
                                        curve=b_au.curve,
                                        floor_db=cfg.transition.fade_floor_db,
                                    ) * comp_lin_bed
                                    bed_acc[:, :b_avail] += b_buf[:, bed_s : bed_s + b_avail] * b_gains[np.newaxis, :]
                        mashup_b_bed = bed_acc
                    if mashup_b_bed is not None:
                        rider_env = _compute_vocal_rider_env(
                            processed[:, r_start_a:r_end_a],
                            mashup_b_bed[:, :r_len],
                            sample_rate,
                            target_margin_db=2.5,
                            min_db=-4.0,
                            max_db=6.0,
                            rms_win_s=0.150,
                        )
                        if rider_env is not None:
                            processed = processed.copy()
                            processed[:, r_start_a:r_end_a] = processed[:, r_start_a:r_end_a] * rider_env[np.newaxis, :]
                            add_unique_note(
                                notes,
                                "Song C Mashup: applied auto-leveling vocal rider (-4 to +6 dB, 150 ms RMS) to keep Song A vocal ~2.5 dB above Song B bed.",
                            )
            except Exception:
                pass

        # Upgrade 5: Shared kick-pulse sidechain glue across Song A `vocals` and Song B `other`.
        if (
            mashup_active
            and enable_shared_kick_glue
            and enable_sidechain_duck
            and (
                (str(automation.source).lower() == "a" and str(automation.stem).lower() == "vocals")
                or (str(automation.source).lower() == "b" and str(automation.stem).lower() == "other")
            )
            and sources["b"][1]
            and "drums" in sources["b"][1]
        ):
            try:
                g_start = max(0, int(round((transition_start_in_audio_s + t_intro_rel) * sample_rate)))
                g_end = min(available, int(round((transition_start_in_audio_s + t_breath_rel) * sample_rate)))
                g_len = g_end - g_start
                if g_len > 64:
                    if not shared_kick_env_computed:
                        shared_kick_env_computed = True
                        b_drums = resolve("b", "drums").samples
                        cue_f_b = int(round(cue_offset_b_s * sample_rate))
                        k_start = cue_f_b + int(round(t_intro_rel * sample_rate))
                        k_end = min(b_drums.shape[1], k_start + g_len)
                        if k_end - k_start > 64:
                            shared_kick_env = _compute_shared_kick_duck_env(
                                b_drums[:, k_start:k_end],
                                sample_rate,
                                bpm_pre,
                                max_duck_db=2.0,
                            )
                    if shared_kick_env is not None:
                        apply_len = min(g_len, shared_kick_env.size)
                        processed = processed.copy()
                        processed[:, g_start : g_start + apply_len] *= shared_kick_env[:apply_len][np.newaxis, :]
                        add_unique_note(
                            notes,
                            "Song C Mashup: applied shared <150 Hz kick-pulse sidechain glue (<=2.0 dB) to Song A vocals and Song B 'other'.",
                        )
            except Exception:
                pass

        # Save processed Song A vocal stem (pitch-locked, rider-leveled, kick-glued) for tail catch.
        if (
            mashup_active
            and enable_tail_catch
            and str(automation.source).lower() == "a"
            and str(automation.stem).lower() == "vocals"
        ):
            mashup_voc_a_processed = processed[:, :available].copy()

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
            breath_dip = 7.0 if is_pivot_mode else 9.0
            breath_hpf = 260.0 if is_pivot_mode else 280.0
            if _apply_dj_breath_pocket(output, sample_rate, pocket_start, impact_frame, dip_db=breath_dip, hpf_hz=breath_hpf):
                add_unique_note(
                    notes,
                    f"Song C Mashup: carved pre-drop DJ breath pocket ({int(breath_hpf)} Hz HPF, -{int(breath_dip)} dB) before impact downbeat.",
                )

        # Upgrade 4: Song B Hook Tease — two subtle off-beat calls (-11 dB, -8 dB) before t_intro_s.
        if mashup_active and enable_hook_tease and sources["b"][1]:
            try:
                b_other_arr = resolve("b", "other").samples if "other" in sources["b"][1] else None
                b_voc_arr = resolve("b", "vocals").samples if "vocals" in sources["b"][1] else None
                cue_f_b = int(round(cue_offset_b_s * sample_rate))
                max_ref_len = max(
                    b_other_arr.shape[1] if b_other_arr is not None else 0,
                    b_voc_arr.shape[1] if b_voc_arr is not None else 0,
                )
                search_end_b = min(
                    max_ref_len,
                    cue_f_b + int(round((t_impact_rel + 4.0 * beat_post_s) * sample_rate)),
                )
                tease_calls = _build_hook_tease_calls(
                    b_other_arr,
                    b_voc_arr,
                    cue_f_b,
                    search_end_b,
                    sample_rate,
                    bpm_pre,
                    bpm_post,
                    win_s,
                    intro_frame,
                )
                if tease_calls:
                    for call_audio, call_pos in tease_calls:
                        _add_extra(call_audio, call_pos)
                    add_unique_note(
                        notes,
                        "Song C Mashup: placed two off-beat Song B hook tease calls (450-3500 Hz, -11 dB / -8 dB) before swap.",
                    )
            except Exception:
                pass

        # Upgrade 3: Automatic last-syllable tail catch (1.5-beat FDN reverb + band-passed delay throw).
        if mashup_active and enable_tail_catch:
            try:
                voc_catch_src = (
                    mashup_voc_a_processed
                    if mashup_voc_a_processed is not None
                    else resolve("a", "vocals").samples
                )
                search_s = max(intro_frame, breath_frame - int(round(1.5 * beat_pre_s * sample_rate)))
                peak_f = _find_final_vocal_peak_frame(voc_catch_src, search_s, breath_frame, sample_rate)
                if peak_f is not None:
                    caught = _generate_last_syllable_tail_catch(
                        voc_catch_src,
                        peak_f,
                        sample_rate,
                        bpm_pre,
                        song_a.channels,
                        enable_fdn=enable_fdn_freeze,
                    )
                    if caught is not None:
                        throw_audio, throw_start_f = caught
                        throw_tails.append((throw_audio, throw_start_f))
                        add_unique_note(
                            notes,
                            "Song C Mashup: triggered 1.5-beat last-syllable tail catch (FDN reverb + band-passed delay throw).",
                        )
            except Exception:
                pass

        if enable_generative_assets:
            # 1. Reverse Crash Cymbal Swell into impact (scaled dynamically to bpm_pre)
            try:
                crash_db = calibrate_effect_level_db(ref_rms, -7.0, max_db=-6.0)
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

            # 3. Noise Riser during build-up (keyed to pre-impact grid & Song B root)
            try:
                riser_dur = max(0.5, t_breath_rel - t_intro_rel)
                riser_db = calibrate_effect_level_db(ref_rms, -12.0, max_db=-10.0)
                root_pc_b = int(plan.metadata.get("bass_root_b", 2))
                riser = generate_noise_riser(
                    duration_s=riser_dur,
                    sr=sample_rate,
                    level_db=riser_db,
                    sidechain_bpm=bpm_pre,
                    root_pitch_class=root_pc_b,
                )
                riser = _declick(riser, sample_rate)
                _add_extra(riser, intro_frame)
                if mashup_active and riser_dur >= 0.5:
                    shimmer_db = calibrate_effect_level_db(ref_rms, -14.0, max_db=-12.0)
                    if is_pivot_mode:
                        t_mid_rel = t_intro_rel + 0.50 * max(0.2, t_breath_rel - t_intro_rel)
                        shimmer_start_f = int(round((plan.start_time_s + t_mid_rel) * sample_rate))
                        shimmer_dur = max(0.5, t_impact_rel - t_mid_rel)
                    else:
                        shimmer_start_f = intro_frame
                        shimmer_dur = riser_dur
                    shimmer = generate_harmonic_shimmer_swell(
                        duration_s=shimmer_dur,
                        sr=sample_rate,
                        root_pitch_class=root_pc_b,
                        level_db=shimmer_db,
                    )
                    shimmer = _declick(shimmer, sample_rate, fade_in_s=0.05, fade_out_s=0.05)
                    _add_extra(shimmer, shimmer_start_f)
                    add_unique_note(
                        notes,
                        f"Song C Mashup: layered key-locked harmonic shimmer swell (pc={root_pc_b}, {shimmer_db:.1f} dB).",
                    )
            except Exception:
                pass

        # 4. Syncopated Vocal Chops:
        #    - Mashup Mode: play in the second half of the pre-drop bridge [chop_start, breath_frame]
        #      so Song B's drop at impact_frame hits clean and uncrowded.
        #    - Legacy Studio Remix: keep post-impact resolving phrase behavior.
        if enable_vocal_chops and not is_pivot_mode:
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
                        if (
                            mashup_pitch_target == "vocal_a"
                            and 0.05 <= abs(mashup_pitch_semitones) <= 2.0
                            and vocal_src.shape[1] >= 256
                        ):
                            vocal_src = _pitch_shift_vocal_semitones(
                                vocal_src,
                                sample_rate,
                                mashup_pitch_semitones,
                                preserve_formants=enable_formant_preservation,
                            )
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
        if enable_drum_regroove and not is_pivot_mode:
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

    if throw_tails:
        for throw_audio, offset_f in throw_tails:
            abs_s = max(win_s, int(offset_f))
            abs_e = min(extras_end, int(offset_f) + throw_audio.shape[1])
            if abs_e <= abs_s:
                continue
            src_s = abs_s - int(offset_f)
            src_e = abs_e - int(offset_f)
            seg_throw = throw_audio[:, src_s:src_e]
            extras_win[:, abs_s - win_s : abs_e - win_s] += seg_throw
            in_win_e = min(abs_e, win_e)
            if in_win_e > abs_s:
                output[:, abs_s:in_win_e] += seg_throw[:, : in_win_e - abs_s]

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
            edge = min(int(round(0.18 * sample_rate)), gain.size // 3)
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
