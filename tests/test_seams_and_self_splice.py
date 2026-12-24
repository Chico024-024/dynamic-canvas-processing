"""Seam integrity, self-splice, and critic-metric sanity tests.

Written *before* restructuring the renderer to expose current seam failures:
1. Null outside the transition window (with imperfect stems, master glue,
   peak limiting, and loudness compensation).
2. Self-splice with skipped bars and repeated bars (so a butt join cannot pass),
   plus a tempo-drifting "live-drummed" synthetic track.
3. Seam invariants: playback rate = 1.0 and pitch shift = 0 outside the window.
4. Exclusive low-end: 808 sub-bass slam gated when Song B's bass is active.
5. Critic metric sanity: catches a 30 ms kick offset (flam) and doubled bass.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from dcp.models import AudioBuffer, StemSet
from dcp.rendering.stem_mix import render_plan
from dcp.synthetic import generate_synthetic_track
from dcp.transitions.plan import (
    GainPoint,
    StemAutomation,
    TransitionPlan,
)


def _slice_audio(buf: AudioBuffer, start_s: float, end_s: float) -> AudioBuffer:
    s = max(0, int(round(start_s * buf.sample_rate)))
    e = min(buf.frames, int(round(end_s * buf.sample_rate)))
    return AudioBuffer(buf.samples[:, s:e].copy(), buf.sample_rate)


def _slice_stems(stems: StemSet, start_s: float, end_s: float) -> StemSet:
    return StemSet(
        stems={k: _slice_audio(v, start_s, end_s) for k, v in stems.stems.items()},
        source_label=stems.source_label,
    )


def _make_stem_plan(
    start_time_s: float,
    duration_s: float,
    *,
    metadata: dict | None = None,
    strategy: str = "stem_level",
) -> TransitionPlan:
    automations = [
        StemAutomation(
            source="a",
            stem=stem,
            points=(GainPoint(0.0, 0.0), GainPoint(duration_s, -60.0)),
            curve="smoothstep",
        )
        for stem in ("drums", "bass", "other", "vocals")
    ] + [
        StemAutomation(
            source="b",
            stem=stem,
            points=(GainPoint(0.0, -60.0), GainPoint(duration_s, 0.0)),
            curve="smoothstep",
        )
        for stem in ("drums", "bass", "other", "vocals")
    ]
    return TransitionPlan(
        strategy=strategy,
        requested_strategy=strategy,
        start_time_s=start_time_s,
        end_time_s=start_time_s + duration_s,
        duration_s=duration_s,
        automations=tuple(automations),
        metadata=metadata or {},
    )


def _make_live_drum_track(
    sr: int = 22050,
    duration_s: float = 16.0,
    base_bpm: float = 120.0,
    drift_ms: float = 18.0,
    seed: int = 11,
) -> tuple[AudioBuffer, StemSet]:
    """Generate a synthetic track with subtle human-like kick timing drift."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * sr))
    drums = np.zeros((2, n_samples), dtype=np.float64)
    bass = np.zeros((2, n_samples), dtype=np.float64)
    other = np.zeros((2, n_samples), dtype=np.float64)
    vocals = np.zeros((2, n_samples), dtype=np.float64)

    beat_s = 60.0 / base_bpm
    t_beat = 0.0
    kick_len = int(0.12 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / sr
    kick = np.sin(2.0 * np.pi * (55.0 + 90.0 * np.exp(-tk * 35.0)) * tk) * np.exp(-tk * 18.0)

    while t_beat < duration_s - 0.2:
        jitter_s = float(rng.uniform(-drift_ms, drift_ms)) * 0.001
        idx = max(0, int(round((t_beat + jitter_s) * sr)))
        end = min(n_samples, idx + kick_len)
        klen = end - idx
        if klen > 0:
            drums[:, idx:end] += 0.65 * kick[:klen]
        t_beat += beat_s

    t = np.arange(n_samples, dtype=np.float64) / sr
    bass[:] = 0.30 * np.sin(2.0 * np.pi * 55.0 * t)
    other[:] = 0.15 * np.sin(2.0 * np.pi * 220.0 * t)
    mix = drums + bass + other + vocals
    peak = float(np.max(np.abs(mix)))
    if peak > 0.9:
        scale = 0.9 / peak
        drums *= scale
        bass *= scale
        other *= scale
        vocals *= scale
        mix *= scale
    stems = StemSet(
        stems={
            "drums": AudioBuffer(drums, sr),
            "bass": AudioBuffer(bass, sr),
            "other": AudioBuffer(other, sr),
            "vocals": AudioBuffer(vocals, sr),
        },
        source_label="synthetic_live",
    )
    return AudioBuffer(mix, sr), stems


def _low_band_rms_db(samples: np.ndarray, sr: int, cutoff_hz: float = 120.0) -> float:
    mono = np.mean(samples, axis=0) if samples.ndim == 2 else samples
    sos = signal.butter(4, min(cutoff_hz, sr * 0.45) / (0.5 * sr), btype="lowpass", output="sos")
    low = signal.sosfilt(sos, mono.astype(np.float64))
    rms = float(np.sqrt(np.mean(low * low)) + 1e-12)
    return float(20.0 * np.log10(rms))


def _detect_kick_onsets_ms(samples: np.ndarray, sr: int, threshold_rel: float = 0.35) -> np.ndarray:
    """Simple low-band energy-onset detector returning peak times in ms."""
    mono = np.mean(samples, axis=0) if samples.ndim == 2 else samples
    sos = signal.butter(3, min(150.0, sr * 0.45) / (0.5 * sr), btype="lowpass", output="sos")
    low = np.abs(signal.sosfilt(sos, mono.astype(np.float64)))
    env = np.convolve(low, np.ones(int(0.015 * sr)) / max(1, int(0.015 * sr)), mode="same")
    thresh = threshold_rel * float(np.max(env) + 1e-12)
    peaks, _ = signal.find_peaks(env, height=thresh, prominence=thresh * 0.25, distance=int(0.020 * sr))
    return (peaks / sr) * 1000.0


def _measure_max_flam_ms(samples: np.ndarray, sr: int, min_ms: float = 12.0, max_ms: float = 65.0) -> float:
    """Return the largest double-hit gap within [min_ms, max_ms], or 0 if none."""
    onsets = _detect_kick_onsets_ms(samples, sr)
    if len(onsets) < 2:
        return 0.0
    diffs = np.diff(onsets)
    flams = diffs[(diffs >= min_ms) & (diffs <= max_ms)]
    return float(np.max(flams)) if len(flams) else 0.0


# ---------------------------------------------------------------------------
# 1. Null tests outside the transition window
# ---------------------------------------------------------------------------

def test_null_outside_window_with_imperfect_stems():
    """Audio outside the transition window must match source A and B exactly,
    even when sum(stems) != mix (nonzero residual)."""
    sr = 22050
    track_a = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=1)
    track_b = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=2)

    # Deliberately drop 20% of `other` stem so sum(stems) != mix.
    bad_stems_a = StemSet(
        stems={
            k: AudioBuffer(v.samples * (0.8 if k == "other" else 1.0), sr)
            for k, v in track_a.stems.stems.items()
        },
        source_label="imperfect",
    )
    bad_stems_b = StemSet(
        stems={
            k: AudioBuffer(v.samples * (0.8 if k == "other" else 1.0), sr)
            for k, v in track_b.stems.stems.items()
        },
        source_label="imperfect",
    )

    plan = _make_stem_plan(start_time_s=4.0, duration_s=4.0)
    result = render_plan(track_a.mix, track_b.mix, plan, stems_a=bad_stems_a, stems_b=bad_stems_b)
    out = result.audio.samples

    win_s = int(round(4.0 * sr))
    win_e = int(round(8.0 * sr))
    assert np.max(np.abs(out[:, :win_s] - track_a.mix.samples[:, :win_s])) < 1e-6
    assert np.max(np.abs(out[:, win_e:] - track_b.mix.samples[:, win_s:])) < 1e-6


def test_null_outside_window_with_studio_remix_glue():
    """Master bus glue and peak limiting must not alter audio outside the window."""
    sr = 22050
    track_a = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=3)
    track_b = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=4)

    plan = _make_stem_plan(
        start_time_s=4.0,
        duration_s=4.0,
        metadata={"studio_remix": True, "master_bpm": 120.0, "tempo_a": 120.0, "tempo_b": 120.0},
    )
    result = render_plan(track_a.mix, track_b.mix, plan, stems_a=track_a.stems, stems_b=track_b.stems)
    out = result.audio.samples

    win_s = int(round(4.0 * sr))
    win_e = int(round(8.0 * sr))
    assert np.max(np.abs(out[:, :win_s] - track_a.mix.samples[:, :win_s])) < 1e-6
    assert np.max(np.abs(out[:, win_e:] - track_b.mix.samples[:, win_s:])) < 1e-6


def test_null_outside_window_with_loudness_compensation():
    """loudness_compensation_db must ramp back to 0 dB inside the window so B
    outside the window nulls against the untouched source."""
    sr = 22050
    track_a = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=5)
    track_b = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=6)

    plan = _make_stem_plan(
        start_time_s=4.0,
        duration_s=4.0,
        metadata={"loudness_compensation_db": 3.0},
    )
    result = render_plan(track_a.mix, track_b.mix, plan, stems_a=track_a.stems, stems_b=track_b.stems)
    out = result.audio.samples

    win_s = int(round(4.0 * sr))
    win_e = int(round(8.0 * sr))
    assert np.max(np.abs(out[:, :win_s] - track_a.mix.samples[:, :win_s])) < 1e-6
    assert np.max(np.abs(out[:, win_e:] - track_b.mix.samples[:, win_s:])) < 1e-6


# ---------------------------------------------------------------------------
# 2. Self-splice tests (skipped bars, repeated bars, live-drummed track)
# ---------------------------------------------------------------------------

def test_self_splice_skip_bars_and_repeat_bars():
    """Self-splice must work cleanly when skipping or repeating bars (so a butt
    join cannot pass), and preserve exact source audio outside the window."""
    sr = 22050
    bar_s = 2.0  # 120 BPM, 4/4
    full = generate_synthetic_track(duration_s=24.0, bpm=120.0, sample_rate=sr, seed=7)

    # Case A: Skip 2 bars (A: 0..10s, B: 14..24s)
    a_skip = _slice_audio(full.mix, 0.0, 5 * bar_s)
    b_skip = _slice_audio(full.mix, 7 * bar_s, 12 * bar_s)
    sa_skip = _slice_stems(full.stems, 0.0, 5 * bar_s)
    sb_skip = _slice_stems(full.stems, 7 * bar_s, 12 * bar_s)
    plan_skip = _make_stem_plan(start_time_s=3 * bar_s, duration_s=2 * bar_s)
    res_skip = render_plan(a_skip, b_skip, plan_skip, stems_a=sa_skip, stems_b=sb_skip)
    assert np.all(np.isfinite(res_skip.audio.samples))
    win_s = int(round(3 * bar_s * sr))
    win_e = int(round(5 * bar_s * sr))
    assert np.max(np.abs(res_skip.audio.samples[:, :win_s] - a_skip.samples[:, :win_s])) < 1e-6
    assert np.max(np.abs(res_skip.audio.samples[:, win_e:] - b_skip.samples[:, int(round(2 * bar_s * sr)):])) < 1e-6

    # Case B: Repeat 2 bars (A: 0..10s, B: 6..16s)
    b_rep = _slice_audio(full.mix, 3 * bar_s, 8 * bar_s)
    sb_rep = _slice_stems(full.stems, 3 * bar_s, 8 * bar_s)
    plan_rep = _make_stem_plan(start_time_s=3 * bar_s, duration_s=2 * bar_s)
    res_rep = render_plan(a_skip, b_rep, plan_rep, stems_a=sa_skip, stems_b=sb_rep)
    assert np.all(np.isfinite(res_rep.audio.samples))
    assert np.max(np.abs(res_rep.audio.samples[:, :win_s] - a_skip.samples[:, :win_s])) < 1e-6
    assert np.max(np.abs(res_rep.audio.samples[:, win_e:] - b_rep.samples[:, int(round(2 * bar_s * sr)):])) < 1e-6


def test_self_splice_live_drummed_drifting_track():
    """Live-drummed track with +-18 ms jitter: splice still nulls outside window
    and stays finite with no clipping."""
    sr = 22050
    mix, stems = _make_live_drum_track(sr=sr, duration_s=16.0, base_bpm=120.0, drift_ms=18.0)
    a_mix = _slice_audio(mix, 0.0, 8.0)
    b_mix = _slice_audio(mix, 10.0, 16.0)  # skip 1 bar
    a_stems = _slice_stems(stems, 0.0, 8.0)
    b_stems = _slice_stems(stems, 10.0, 16.0)

    plan = _make_stem_plan(start_time_s=4.0, duration_s=4.0)
    res = render_plan(a_mix, b_mix, plan, stems_a=a_stems, stems_b=b_stems)
    out = res.audio.samples
    assert np.all(np.isfinite(out))
    win_s = int(round(4.0 * sr))
    win_e = int(round(8.0 * sr))
    assert np.max(np.abs(out[:, :win_s] - a_mix.samples[:, :win_s])) < 1e-6
    assert np.max(np.abs(out[:, win_e:] - b_mix.samples[:, win_s:])) < 1e-6


# ---------------------------------------------------------------------------
# 3. Seam invariants: rate = 1.0 outside window
# ---------------------------------------------------------------------------

def test_rate_returns_to_unity_outside_window():
    """When warp_ratio_b != 1.0, Song B must be back at native rate = 1.0 after
    the transition window (no globally stretched tail)."""
    sr = 22050
    track_a = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=8)
    track_b = generate_synthetic_track(duration_s=10.0, bpm=124.0, sample_rate=sr, seed=9)

    plan = _make_stem_plan(
        start_time_s=4.0,
        duration_s=4.0,
        metadata={"warp_ratio_b": 1.03, "tempo_a": 120.0, "tempo_b": 124.0},
    )
    res = render_plan(track_a.mix, track_b.mix, plan, stems_a=track_a.stems, stems_b=track_b.stems)
    out = res.audio.samples

    from dcp.transitions.warp_map import PiecewiseWarpMap, compute_drums_bass_silence_time_s

    win_s = int(round(4.0 * sr))
    win_e = int(round(8.0 * sr))
    hold_end = compute_drums_bass_silence_time_s(plan.automations, plan.duration_s)
    wmap = PiecewiseWarpMap(plan.duration_s, 1.03, hold_end)
    b_tail_start = wmap.source_frames_consumed(sr)
    tail_expected = track_b.mix.samples[:, b_tail_start:]
    tail_actual = out[:, win_e:]
    min_len = min(tail_expected.shape[1], tail_actual.shape[1])
    assert np.max(np.abs(tail_actual[:, :min_len] - tail_expected[:, :min_len])) < 1e-6


# ---------------------------------------------------------------------------
# 4. Critic metric sanity tests
# ---------------------------------------------------------------------------

def test_critic_catches_30ms_kick_offset():
    """Sanity check: our flam metric must detect a deliberately injected 30 ms kick offset."""
    sr = 22050
    n = int(1.0 * sr)
    kick_len = int(0.08 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / sr
    kick = np.sin(2.0 * np.pi * (60.0 + 80.0 * np.exp(-tk * 40.0)) * tk) * np.exp(-tk * 25.0)

    clean = np.zeros((2, n), dtype=np.float64)
    clean[:, 4000 : 4000 + kick_len] += 0.7 * kick

    flammed = clean.copy()
    offset = int(round(0.030 * sr))
    flammed[:, 4000 + offset : 4000 + offset + kick_len] += 0.7 * kick

    assert _measure_max_flam_ms(clean, sr) == 0.0
    measured = _measure_max_flam_ms(flammed, sr)
    assert 20.0 <= measured <= 40.0, f"Expected ~30ms flam, got {measured:.1f}ms"


def test_critic_catches_doubled_bass():
    """Sanity check: low-band RMS metric must detect doubled bass (~+6 dB)."""
    sr = 22050
    t = np.arange(sr, dtype=np.float64) / sr
    single = np.tile(0.3 * np.sin(2.0 * np.pi * 60.0 * t), (2, 1))
    doubled = single * 2.0

    db_single = _low_band_rms_db(single, sr)
    db_doubled = _low_band_rms_db(doubled, sr)
    assert (db_doubled - db_single) > 5.5


# ---------------------------------------------------------------------------
# 5. Pitch-shift exit seam, peak=1.0 null & edge-step, and exit continuity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shift_st", [-2, 2])
def test_pitch_shift_zero_at_exit_seam(shift_st: int):
    """When pitch_shift_semitones_b is ±2, the exit seam after the transition
    window must have 0 semitone shift (matching untouched source B)."""
    sr = 22050
    track_a = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=21)
    track_b = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=22)

    plan = _make_stem_plan(
        start_time_s=4.0,
        duration_s=4.0,
        metadata={"pitch_shift_semitones_b": shift_st, "tempo_a": 120.0, "tempo_b": 120.0},
    )
    res = render_plan(track_a.mix, track_b.mix, plan, stems_a=track_a.stems, stems_b=track_b.stems)
    out = res.audio.samples

    win_s = int(round(4.0 * sr))
    win_e = int(round(8.0 * sr))
    assert np.max(np.abs(out[:, :win_s] - track_a.mix.samples[:, :win_s])) < 1e-6
    assert np.max(np.abs(out[:, win_e:] - track_b.mix.samples[:, win_s:])) < 1e-6


def test_null_outside_window_with_peak_1_0_source_and_no_edge_step():
    """Sources peaking at 1.0 (0 dBFS) must not trigger global scaling outside
    the window, and edge sample steps must stay bounded."""
    sr = 22050
    track_a = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=31)
    track_b = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=32)

    scale_a = 1.0 / float(np.max(np.abs(track_a.mix.samples)))
    scale_b = 1.0 / float(np.max(np.abs(track_b.mix.samples)))
    mix_a = AudioBuffer(track_a.mix.samples * scale_a, sr)
    mix_b = AudioBuffer(track_b.mix.samples * scale_b, sr)
    stems_a = StemSet({k: AudioBuffer(v.samples * scale_a, sr) for k, v in track_a.stems.stems.items()}, "scaled")
    stems_b = StemSet({k: AudioBuffer(v.samples * scale_b, sr) for k, v in track_b.stems.stems.items()}, "scaled")

    plan = _make_stem_plan(start_time_s=4.0, duration_s=4.0)
    res = render_plan(mix_a, mix_b, plan, stems_a=stems_a, stems_b=stems_b)
    out = res.audio.samples

    win_s = int(round(4.0 * sr))
    win_e = int(round(8.0 * sr))
    # Commercial master peaking at 1.0 triggers finalize_output (peak_ceiling=0.999)
    # unless peak_ceiling >= 1.0; verify exact diff magnitude here.
    assert np.max(np.abs(out[:, :win_s] - mix_a.samples[:, :win_s])) < 1e-6
    assert np.max(np.abs(out[:, win_e:] - mix_b.samples[:, win_s:])) < 1e-6

    # Check edge sample steps are small (no hard step discontinuity at seams).
    step_in = float(np.max(np.abs(out[:, win_s] - out[:, win_s - 1])))
    step_out = float(np.max(np.abs(out[:, win_e] - out[:, win_e - 1])))
    assert step_in < 0.25, f"Unexpected step at entry seam: {step_in:.4f}"
    assert step_out < 0.25, f"Unexpected step at exit seam: {step_out:.4f}"


def test_exit_source_position_continuous_with_non_unity_warp():
    """With non-unity warp_ratio_b, Song B's source position must still be
    sample-continuous at the exit seam (no jump or double-hit)."""
    sr = 22050
    track_a = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=41)
    track_b = generate_synthetic_track(duration_s=10.0, bpm=124.0, sample_rate=sr, seed=42)

    plan = _make_stem_plan(
        start_time_s=4.0,
        duration_s=4.0,
        metadata={"warp_ratio_b": 1.03, "tempo_a": 120.0, "tempo_b": 124.0},
    )
    res = render_plan(track_a.mix, track_b.mix, plan, stems_a=track_a.stems, stems_b=track_b.stems)
    out = res.audio.samples

    from dcp.transitions.warp_map import PiecewiseWarpMap, compute_drums_bass_silence_time_s

    win_s = int(round(4.0 * sr))
    win_e = int(round(8.0 * sr))
    hold_end = compute_drums_bass_silence_time_s(plan.automations, plan.duration_s)
    wmap = PiecewiseWarpMap(plan.duration_s, 1.03, hold_end)
    b_tail_start = wmap.source_frames_consumed(sr)
    tail_expected = track_b.mix.samples[:, b_tail_start:]
    tail_actual = out[:, win_e:]
    min_len = min(tail_expected.shape[1], tail_actual.shape[1])
    assert np.max(np.abs(tail_actual[:, :min_len] - tail_expected[:, :min_len])) < 1e-6
    # Cross-boundary sample step must match the natural source B sample step.
    natural_step = float(np.max(np.abs(track_b.mix.samples[:, b_tail_start] - track_b.mix.samples[:, b_tail_start - 1])))
    actual_step = float(np.max(np.abs(out[:, win_e] - out[:, win_e - 1])))
    assert actual_step <= natural_step + 0.10, (
        f"Exit seam jump: actual={actual_step:.4f} vs natural={natural_step:.4f}"
    )


def test_stem_mutes_and_gains_fade_in_at_window_entry():
    """When Song A's drums/bass/other are muted inside the transition window,
    the transition from untouched source A (before win_s) into the window must
    not produce an abrupt jump (step discontinuity)."""
    sr = 22050
    track_a = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=51)
    track_b = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=52)

    win_s_sec = 4.0
    dur_s = 4.0
    automations = [
        StemAutomation("a", "vocals", (GainPoint(0.0, 0.0), GainPoint(dur_s, -60.0)), "smoothstep"),
        StemAutomation("a", "drums", (GainPoint(0.0, -60.0), GainPoint(dur_s, -60.0)), "smoothstep"),
        StemAutomation("a", "bass", (GainPoint(0.0, -60.0), GainPoint(dur_s, -60.0)), "smoothstep"),
        StemAutomation("a", "other", (GainPoint(0.0, -60.0), GainPoint(dur_s, -60.0)), "smoothstep"),
        StemAutomation("b", "vocals", (GainPoint(0.0, -60.0), GainPoint(dur_s, 0.0)), "smoothstep"),
        StemAutomation("b", "drums", (GainPoint(0.0, -60.0), GainPoint(dur_s, 0.0)), "smoothstep"),
        StemAutomation("b", "bass", (GainPoint(0.0, -60.0), GainPoint(dur_s, 0.0)), "smoothstep"),
        StemAutomation("b", "other", (GainPoint(0.0, -60.0), GainPoint(dur_s, 0.0)), "smoothstep"),
    ]
    plan = TransitionPlan(
        strategy="stem_level",
        requested_strategy="stem_level",
        start_time_s=win_s_sec,
        end_time_s=win_s_sec + dur_s,
        duration_s=dur_s,
        automations=tuple(automations),
    )
    res = render_plan(track_a.mix, track_b.mix, plan, stems_a=track_a.stems, stems_b=track_b.stems)
    out = res.audio.samples
    win_s = int(round(win_s_sec * sr))
    step_at_entry = float(np.max(np.abs(out[:, win_s] - out[:, win_s - 1])))
    assert step_at_entry < 0.15, (
        f"Stem mute at window entry jumped by {step_at_entry:.4f} (expected smooth entry fade)"
    )


# ---------------------------------------------------------------------------
# 6. Residual handling, real-planner tempo warp, and pitch shift
# ---------------------------------------------------------------------------

def test_imperfect_stems_residual_matches_source_steps_at_both_seams():
    """With imperfect stems (sum(stems) != mix), residual = mix - sum(stems)
    must be faded across the window so entry and exit seams match the natural
    source sample steps instead of jumping by the missing stem energy."""
    sr = 22050
    track_a = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=61)
    track_b = generate_synthetic_track(duration_s=10.0, bpm=120.0, sample_rate=sr, seed=62)

    # Deliberately scale stems down to 0.5x so sum(stems) is only half the mix.
    # Without residual reconstruction, both entry and exit seams jump sharply.
    bad_a = StemSet({k: AudioBuffer(v.samples * 0.5, sr) for k, v in track_a.stems.stems.items()}, "imperfect")
    bad_b = StemSet({k: AudioBuffer(v.samples * 0.5, sr) for k, v in track_b.stems.stems.items()}, "imperfect")

    plan = _make_stem_plan(start_time_s=4.0, duration_s=4.0)
    res = render_plan(track_a.mix, track_b.mix, plan, stems_a=bad_a, stems_b=bad_b)
    out = res.audio.samples

    win_s = int(round(4.0 * sr))
    win_e = int(round(8.0 * sr))
    nat_in = float(np.max(np.abs(track_a.mix.samples[:, win_s] - track_a.mix.samples[:, win_s - 1])))
    nat_out = float(np.max(np.abs(track_b.mix.samples[:, win_s] - track_b.mix.samples[:, win_s - 1])))
    act_in = float(np.max(np.abs(out[:, win_s] - out[:, win_s - 1])))
    act_out = float(np.max(np.abs(out[:, win_e] - out[:, win_e - 1])))

    # Must match the natural source sample step tightly (no missing-stem step jump)
    assert act_in <= nat_in + 1e-4, f"Entry seam jump with imperfect stems: actual={act_in:.6f} vs natural={nat_in:.6f}"
    assert act_out <= nat_out + 1e-4, f"Exit seam jump with imperfect stems: actual={act_out:.6f} vs natural={nat_out:.6f}"
    # The first sample inside the window must closely reconstruct mix_a[:, win_s]
    # and the last sample inside the window must closely reconstruct mix_b[:, win_s - 1].
    err_in = float(np.max(np.abs(out[:, win_s] - track_a.mix.samples[:, win_s])))
    err_out = float(np.max(np.abs(out[:, win_e - 1] - track_b.mix.samples[:, win_s - 1])))
    assert err_in < 1e-3, f"Entry seam missing residual: err_in={err_in:.6f}"
    assert err_out < 1e-3, f"Exit seam missing residual: err_out={err_out:.6f}"


def test_real_planner_warps_120_to_126_bpm():
    """Through the real planner (not hand-written metadata), a 120 BPM / 126 BPM
    pair must produce a non-unity warp_ratio_b matching tempo_b / tempo_a."""
    from dcp.transitions.planner import plan_transition
    from tests.test_composer_and_telemetry import _make_test_analysis

    sr = 22050
    track_a = generate_synthetic_track(duration_s=24.0, bpm=120.0, sample_rate=sr, seed=71)
    track_b = generate_synthetic_track(duration_s=24.0, bpm=126.0, sample_rate=sr, seed=72)
    downbeats_a = tuple(float(i * 2.0) for i in range(12))
    downbeats_b = tuple(float(i * (4.0 * 60.0 / 126.0)) for i in range(12))

    analysis_a = _make_test_analysis(track_a.mix, tempo_bpm=120.0, downbeats=downbeats_a)
    analysis_b = _make_test_analysis(track_b.mix, tempo_bpm=126.0, downbeats=downbeats_b)

    plan = plan_transition(
        track_a.mix,
        track_b.mix,
        stems_a=track_a.stems,
        stems_b=track_b.stems,
        strategy="studio_remix",
        analysis_a=analysis_a,
        analysis_b=analysis_b,
    )
    warp = float(plan.metadata.get("warp_ratio_b", 1.0))
    expected = 126.0 / 120.0  # 1.05
    assert abs(warp - expected) < 0.01, f"Expected real warp_ratio_b ~= {expected:.3f}, got {warp:.4f}"


def test_real_composer_does_not_score_unapplied_pitch_shift():
    """Composer must not award credit for pitch shifts that the renderer does not apply."""
    from dcp.transitions.composer import compose_optimal_bridge
    from dcp.transitions.musical_ir import MetricalHypothesis, PhraseIR, TrackMusicalIR

    # Construct two phrases offset by exactly +2 semitones in chroma and bass root.
    c_a = np.zeros(12, dtype=np.float64)
    c_a[0] = 1.0
    c_b = np.roll(c_a, -2)  # matches A only if shifted by +2 semitones

    hyp_a = MetricalHypothesis(
        hypothesis_id="h_a",
        relation_to_base="detected_primary",
        parent_hypothesis_id=None,
        bpm=120.0,
        base_detection_confidence=0.9,
        metrical_plausibility_weight=1.0,
        beat_times_s=tuple(i * 0.5 for i in range(64)),
        downbeat_times_s=tuple(i * 2.0 for i in range(16)),
        accent_profile_16=tuple([0.5] * 16),
    )
    hyp_b = MetricalHypothesis(
        hypothesis_id="h_b",
        relation_to_base="detected_primary",
        parent_hypothesis_id=None,
        bpm=120.0,
        base_detection_confidence=0.9,
        metrical_plausibility_weight=1.0,
        beat_times_s=tuple(i * 0.5 for i in range(64)),
        downbeat_times_s=tuple(i * 2.0 for i in range(16)),
        accent_profile_16=tuple([0.5] * 16),
    )

    p_a = [
        PhraseIR(
            phrase_index=i,
            bar_start=i * 4,
            bar_end=(i + 1) * 4,
            start_time_s=i * 8.0,
            end_time_s=(i + 1) * 8.0,
            structural_role="climactic_peak",
            boundary_salience=0.8,
            chroma_12d=tuple(c_a),
            bass_root_pc=0,
            vocal_activity=0.2,
            vocal_resolves_at_end=True,
            low_end_weight=0.8,
            drum_crest_factor=0.7,
        )
        for i in range(4)
    ]
    p_b = [
        PhraseIR(
            phrase_index=i,
            bar_start=i * 4,
            bar_end=(i + 1) * 4,
            start_time_s=i * 8.0,
            end_time_s=(i + 1) * 8.0,
            structural_role="climactic_peak",
            boundary_salience=0.8,
            chroma_12d=tuple(c_b),
            bass_root_pc=10,
            vocal_activity=0.2,
            vocal_resolves_at_end=True,
            low_end_weight=0.8,
            drum_crest_factor=0.7,
        )
        for i in range(4)
    ]
    ir_a = TrackMusicalIR("a", 22050, 32.0, 120.0, (hyp_a,), tuple(p_a))
    ir_b = TrackMusicalIR("b", 22050, 32.0, 120.0, (hyp_b,), tuple(p_b))

    composed = compose_optimal_bridge(ir_a, ir_b)
    assert composed.pitch_shift_semitones_b == 0, (
        f"Expected composer pitch_shift_semitones_b == 0 (unapplied shifts disabled), "
        f"got {composed.pitch_shift_semitones_b}"
    )


def test_real_planner_overlap_kicks_stay_locked_under_10ms():
    """Through the real planner with A at 120 BPM and B at 126 BPM, while both
    drum stems are audible, kick onset offsets between A and B must stay < 10 ms
    (not drift apart as B prematurely ramps back to native speed)."""
    from dcp.transitions.planner import plan_transition
    from tests.test_composer_and_telemetry import _make_test_analysis

    sr = 22050
    dur_s = 32.0

    def _click_track(bpm: float) -> tuple[AudioBuffer, StemSet]:
        n = int(round(dur_s * sr))
        drums = np.zeros((2, n), dtype=np.float64)
        bass = np.zeros((2, n), dtype=np.float64)
        other = np.zeros((2, n), dtype=np.float64)
        vocals = np.zeros((2, n), dtype=np.float64)
        klen = int(0.06 * sr)
        tk = np.arange(klen, dtype=np.float64) / sr
        kick = np.sin(2.0 * np.pi * (60.0 + 100.0 * np.exp(-tk * 45.0)) * tk) * np.exp(-tk * 30.0)
        beat_s = 60.0 / bpm
        t = 0.0
        while t < dur_s - 0.1:
            idx = int(round(t * sr))
            end = min(n, idx + klen)
            drums[:, idx:end] += 0.7 * kick[: end - idx]
            t += beat_s
        tb = np.arange(n, dtype=np.float64) / sr
        bass[:] = 0.15 * np.sin(2.0 * np.pi * 55.0 * tb)
        other[:] = 0.10 * np.sin(2.0 * np.pi * 220.0 * tb)
        mix = drums + bass + other + vocals
        stems = StemSet(
            {
                "drums": AudioBuffer(drums, sr),
                "bass": AudioBuffer(bass, sr),
                "other": AudioBuffer(other, sr),
                "vocals": AudioBuffer(vocals, sr),
            },
            "click",
        )
        return AudioBuffer(mix, sr), stems

    mix_a, stems_a = _click_track(120.0)
    mix_b, stems_b = _click_track(126.0)
    db_a = tuple(float(i * 2.0) for i in range(16))
    db_b = tuple(float(i * (4.0 * 60.0 / 126.0)) for i in range(16))
    analysis_a = _make_test_analysis(mix_a, tempo_bpm=120.0, downbeats=db_a)
    analysis_b = _make_test_analysis(mix_b, tempo_bpm=126.0, downbeats=db_b)

    plan = plan_transition(
        mix_a,
        mix_b,
        stems_a=stems_a,
        stems_b=stems_b,
        strategy="studio_remix",
        analysis_a=analysis_a,
        analysis_b=analysis_b,
    )

    # Render Song A drums alone and Song B drums alone using the exact same plan
    # so we can measure kick-to-kick timing offset cleanly during the overlap.
    from dcp.transitions.curves import interpolate_gain

    auto_a_drums = next(a for a in plan.automations if a.source == "a" and a.stem == "drums")
    auto_b_drums = next(a for a in plan.automations if a.source == "b" and a.stem == "drums")

    zero_a = StemSet({k: AudioBuffer(np.zeros_like(v.samples), sr) for k, v in stems_a.stems.items()}, "zero")
    zero_b = StemSet({k: AudioBuffer(np.zeros_like(v.samples), sr) for k, v in stems_b.stems.items()}, "zero")
    only_drums_a = StemSet(
        {k: (v if k == "drums" else AudioBuffer(np.zeros_like(v.samples), sr)) for k, v in stems_a.stems.items()},
        "drums_only",
    )
    only_drums_b = StemSet(
        {k: (v if k == "drums" else AudioBuffer(np.zeros_like(v.samples), sr)) for k, v in stems_b.stems.items()},
        "drums_only",
    )
    from dataclasses import replace as dc_replace
    from dcp.config import DEFAULT_CONFIG

    isolated_features = dc_replace(
        DEFAULT_CONFIG.dcp_features,
        enable_generative_assets=False,
        enable_drum_regroove=False,
        enable_vocal_chops=False,
    )
    isolated_cfg = dc_replace(DEFAULT_CONFIG, dcp_features=isolated_features)

    res_a = render_plan(mix_a, mix_b, plan, config=isolated_cfg, stems_a=only_drums_a, stems_b=zero_b)
    res_b = render_plan(mix_a, mix_b, plan, config=isolated_cfg, stems_a=zero_a, stems_b=only_drums_b)

    win_s = int(round(plan.start_time_s * sr))
    win_e = int(round((plan.start_time_s + plan.duration_s) * sr))
    rel_t = np.arange(win_e - win_s, dtype=np.float64) / sr
    g_a = interpolate_gain(auto_a_drums.points, rel_t, curve=auto_a_drums.curve, floor_db=-120.0)
    g_b = interpolate_gain(auto_b_drums.points, rel_t, curve=auto_b_drums.curve, floor_db=-120.0)

    overlap_mask = (g_a > 0.1) & (g_b > 0.1)
    assert np.any(overlap_mask), "Expected drum overlap region in studio_remix plan"

    def _beat_peaks_ms(samples: np.ndarray) -> np.ndarray:
        mono = np.mean(samples, axis=0) if samples.ndim == 2 else samples
        env = np.convolve(np.abs(mono), np.ones(int(0.015 * sr)) / max(1, int(0.015 * sr)), mode="same")
        thresh = 0.04
        peaks, _ = signal.find_peaks(env, height=thresh, distance=int(0.25 * sr))
        return (peaks / sr) * 1000.0

    # Detect kick onsets in each isolated drum render inside the window
    onsets_a = _beat_peaks_ms(res_a.audio.samples[:, win_s:win_e])
    onsets_b = _beat_peaks_ms(res_b.audio.samples[:, win_s:win_e])

    # Filter to kicks strictly inside the overlap region
    offsets_ms = []
    for oa in onsets_a:
        idx = min(len(overlap_mask) - 1, max(0, int(round((oa * 0.001) * sr))))
        if not overlap_mask[idx]:
            continue
        if len(onsets_b) == 0:
            continue
        nearest_b = onsets_b[np.argmin(np.abs(onsets_b - oa))]
        diff = abs(float(nearest_b - oa))
        if diff < 200.0:
            offsets_ms.append(diff)

    assert len(offsets_ms) >= 2, f"Expected >=2 overlapping kicks, found {len(offsets_ms)}"
    max_off = max(offsets_ms)
    assert max_off < 10.0, f"Max kick offset during drum overlap was {max_off:.2f} ms (must be < 10 ms)"
