"""Unit tests for the Music-Aware Brain and Song-Aware Synthesis upgrades."""

from __future__ import annotations

import numpy as np

from dcp.analysis.basic import analyze_track, analyze_window_key, key_name_to_pitch_class
from dcp.analysis.structure import recommend_music_aware_cues, segment_structure_cpu
from dcp.models import AudioBuffer
from dcp.rendering.drum_regroove import regroove_drums_half_time
from dcp.rendering.song_c import (
    generate_harmonic_shimmer_swell,
    generate_noise_riser,
    generate_reverse_crash,
    generate_sub_bass_808,
)
from dcp.rendering.vocal_chop import generate_vocal_chops


def _chord_buf(freqs: tuple[float, ...], duration_s: float, sr: int = 22050, amp: float = 0.2) -> AudioBuffer:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    sig = sum(np.sin(2.0 * np.pi * f * t) for f in freqs)
    sig = (amp * sig / max(len(freqs), 1)).astype(np.float32)
    return AudioBuffer(np.vstack([sig, sig]), sr)


def test_key_name_to_pitch_class() -> None:
    assert key_name_to_pitch_class("C major") == 0
    assert key_name_to_pitch_class("F# minor") == 6
    assert key_name_to_pitch_class("Bb major") == 10
    assert key_name_to_pitch_class(None) is None
    assert key_name_to_pitch_class("") is None


def test_analyze_window_key_short_and_normal() -> None:
    # A minor triad: A3, C4, E4
    buf = _chord_buf((220.0, 261.63, 329.63), duration_s=4.0, sr=22050)
    k_short = analyze_window_key(buf, 0.0, 0.4)
    assert k_short == (None, None, 0.0, None)

    key_name, camelot, conf, pc = analyze_window_key(buf, 0.5, 3.5)
    assert key_name is not None
    assert camelot is not None
    assert 0.0 <= conf <= 1.0
    assert pc is not None and 0 <= pc <= 11


def test_segment_structure_cpu_and_recommend_cues() -> None:
    sr = 22050
    dur_s = 24.0
    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float64) / sr

    # Build track A: loud middle, quiet outro
    env_a = np.ones(n, dtype=np.float64) * 0.4
    env_a[: int(4 * sr)] = 0.08
    env_a[int(18 * sr) :] = 0.05
    sig_a = (env_a * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf_a = AudioBuffer(np.vstack([sig_a, sig_a]), sr)

    # Build track B: quiet intro, loud groove
    env_b = np.ones(n, dtype=np.float64) * 0.45
    env_b[: int(4 * sr)] = 0.05
    sig_b = (env_b * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    buf_b = AudioBuffer(np.vstack([sig_b, sig_b]), sr)

    analysis_a = analyze_track(buf_a)
    analysis_b = analyze_track(buf_b)
    segs_a = segment_structure_cpu(buf_a, analysis=analysis_a)
    assert segs_a
    assert segs_a[0][0] == 0.0
    assert abs(segs_a[-1][1] - dur_s) < 1e-6

    cues = recommend_music_aware_cues(buf_a, analysis_a, buf_b, analysis_b, transition_s=6.0)
    assert "recommended_start_a_s" in cues
    assert "recommended_cue_b_s" in cues
    assert 0.0 <= float(cues["recommended_start_a_s"]) <= dur_s - 6.0
    assert 0.0 <= float(cues["recommended_cue_b_s"]) <= dur_s - 10.0


def test_song_c_generators_finite_and_deterministic() -> None:
    sr = 22050
    r1 = generate_noise_riser(2.0, sr, sidechain_bpm=120.0, root_pitch_class=2)
    r2 = generate_noise_riser(2.0, sr, sidechain_bpm=120.0, root_pitch_class=2)
    assert np.allclose(r1, r2)
    assert np.all(np.isfinite(r1))
    assert r1.shape[0] == 2

    sh = generate_harmonic_shimmer_swell(2.0, sr, root_pitch_class=2, minor=True, level_db=-18.0)
    assert sh.shape[0] == 2
    assert np.all(np.isfinite(sh))

    cr = generate_reverse_crash(1.5, sr=sr, level_db=-9.0, bpm=124.0)
    assert cr.shape[0] == 2
    assert np.all(np.isfinite(cr))

    sub = generate_sub_bass_808(1.5, sr=sr, root_pitch_class=7, level_db=-6.0)
    assert sub.shape[0] == 2
    assert np.all(np.isfinite(sub))


def test_vocal_chop_onset_locked_deterministic() -> None:
    sr = 22050
    n = int(2.0 * sr)
    voc = np.zeros((2, n), dtype=np.float32)
    for center_s in (0.25, 0.75, 1.25, 1.75):
        s = int((center_s - 0.06) * sr)
        e = int((center_s + 0.06) * sr)
        tt = np.arange(e - s) / sr
        burst = (0.5 * np.sin(2.0 * np.pi * 550.0 * tt) * np.hanning(e - s)).astype(np.float32)
        voc[:, s:e] = burst

    c1 = generate_vocal_chops(voc, sr, bpm=120.0, duration_s=2.0, level_db=-8.0, seed=42)
    c2 = generate_vocal_chops(voc, sr, bpm=120.0, duration_s=2.0, level_db=-8.0, seed=42)
    assert np.allclose(c1, c2)
    assert np.all(np.isfinite(c1))
    assert c1.shape == (2, int(2.0 * sr))
    assert float(np.max(np.abs(c1))) > 0.0


def test_drum_regroove_multi_hit_pool_and_fill() -> None:
    sr = 22050
    n = int(3.0 * sr)
    drums = np.zeros((2, n), dtype=np.float32)
    # Alternating kick (70 Hz) and snare (3500 Hz burst) transients
    for idx in range(6):
        s = int(idx * 0.5 * sr)
        l = int(0.12 * sr)
        tt = np.arange(l) / sr
        if idx % 2 == 0:
            hit = 0.8 * np.sin(2.0 * np.pi * 70.0 * tt) * np.exp(-20.0 * tt)
        else:
            hit = 0.6 * np.sin(2.0 * np.pi * 3500.0 * tt) * np.exp(-35.0 * tt)
        drums[:, s : s + l] = hit.astype(np.float32)

    out = regroove_drums_half_time(drums, sr, bpm=120.0, duration_s=4.0, groove_style="half_time")
    assert out.shape == (2, int(4.0 * sr))
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0
