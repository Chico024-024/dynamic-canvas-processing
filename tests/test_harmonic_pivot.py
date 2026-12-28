"""Unit and integration tests for stem-aware harmonic pivot routing and Rule-of-3 budgeting."""

from __future__ import annotations

import numpy as np

from dcp.models import AudioBuffer, StemSet
from dcp.rendering.stem_mix import render_plan
from dcp.transitions.harmonic_pivot import (
    StemKeyResult,
    build_archetype_gain_profiles,
    calibrate_effect_level_db,
    detect_stem_window_key,
    select_bridge_archetype,
    to_relative_major_pc,
)
from dcp.transitions.plan import GainPoint, StemAutomation, TransitionPlan


def test_relative_major_normalization() -> None:
    # A minor (pc 9) == C major (pc 0)
    assert to_relative_major_pc("A minor", 9) == 0
    assert to_relative_major_pc("Am", 9) == 0
    assert to_relative_major_pc("C major", 0) == 0
    assert to_relative_major_pc("F# minor", 6) == 9
    assert to_relative_major_pc(None, None) is None


def test_detect_stem_window_key_ignores_heavy_drum_noise() -> None:
    sr = 22050
    dur = 4.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.RandomState(0)

    # Clean C major triad in `other` + C2 in `bass`
    chord = (
        np.sin(2.0 * np.pi * 261.63 * t)
        + np.sin(2.0 * np.pi * 329.63 * t)
        + np.sin(2.0 * np.pi * 392.00 * t)
    ) / 3.0
    other = AudioBuffer(np.vstack([chord * 0.35, chord * 0.35]).astype(np.float32), sr)
    bass = AudioBuffer(np.vstack([0.35 * np.sin(2.0 * np.pi * 65.41 * t)] * 2).astype(np.float32), sr)
    noisy_drums = AudioBuffer(rng.randn(2, n).astype(np.float32) * 0.9, sr)
    mix = AudioBuffer(other.samples + bass.samples + noisy_drums.samples, sr)
    stems = StemSet({"other": other, "bass": bass, "drums": noisy_drums}, source_label="demucs_test")

    res = detect_stem_window_key(stems, mix, 0.0, dur)
    assert res.source == "harmonic_stems_window"
    assert res.key_name is not None
    assert res.confidence >= 0.25


def test_select_bridge_archetype_routing() -> None:
    k_c = StemKeyResult("C major", "8B", 0.72, 0, 0, "harmonic_stems_window")
    k_a_min = StemKeyResult("A minor", "8A", 0.68, 9, 0, "harmonic_stems_window")
    k_fs = StemKeyResult("F# major", "2B", 0.75, 6, 6, "harmonic_stems_window")
    k_low = StemKeyResult("C major", "8B", 0.25, 0, 0, "harmonic_stems_window")

    # Relative minor/major (0 st) with high confidence -> Tier A vocal_over_beat
    d_tier_a = select_bridge_archetype(
        has_real_stems=True, warp_ratio_b=1.0, key_a=k_c, key_b=k_a_min, song_a_vocal_rms=0.05
    )
    assert d_tier_a.archetype == "vocal_over_beat"
    assert d_tier_a.mashup_mode is True
    assert d_tier_a.pitch_shift_semitones == 0.0

    # +6 st tritone gap -> Tier B percussive_harmonic_pivot with ZERO raw vocal pitch shift
    d_tritone = select_bridge_archetype(
        has_real_stems=True, warp_ratio_b=1.0, key_a=k_c, key_b=k_fs, song_a_vocal_rms=0.05
    )
    assert d_tritone.archetype == "percussive_harmonic_pivot"
    assert d_tritone.mashup_mode is True
    assert d_tritone.pitch_shift_semitones == 0.0

    # Low confidence -> Tier B percussive_harmonic_pivot (never blindly pitch-shift on noisy key)
    d_low = select_bridge_archetype(
        has_real_stems=True, warp_ratio_b=1.0, key_a=k_c, key_b=k_low, song_a_vocal_rms=0.05
    )
    assert d_low.archetype == "percussive_harmonic_pivot"
    assert d_low.pitch_shift_semitones == 0.0

    # No real stems -> standard
    d_std = select_bridge_archetype(
        has_real_stems=False, warp_ratio_b=1.0, key_a=k_c, key_b=k_a_min, song_a_vocal_rms=0.05
    )
    assert d_std.archetype == "standard"
    assert d_std.mashup_mode is False


def test_calibrate_effect_level_db_bounds() -> None:
    loud = calibrate_effect_level_db(0.30, -7.0, min_db=-24.0, max_db=-6.0)
    quiet = calibrate_effect_level_db(0.01, -14.0, min_db=-24.0, max_db=-4.0)
    assert -24.0 <= loud <= -6.0
    assert quiet == -24.0


def test_percussive_harmonic_pivot_render_rule_of_three_and_seams() -> None:
    sr = 22050
    dur = 12.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr

    def _s(freq: float, amp: float = 0.22) -> np.ndarray:
        sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return np.vstack([sig, sig])

    stems_a = StemSet(
        {
            "drums": AudioBuffer(_s(90.0), sr),
            "bass": AudioBuffer(_s(65.41), sr),
            "other": AudioBuffer(_s(261.63), sr),
            "vocals": AudioBuffer(_s(523.25), sr),
        },
        source_label="demucs_a",
    )
    stems_b = StemSet(
        {
            "drums": AudioBuffer(_s(110.0), sr),
            "bass": AudioBuffer(_s(92.50), sr),
            "other": AudioBuffer(_s(370.0), sr),
            "vocals": AudioBuffer(_s(740.0), sr),
        },
        source_label="demucs_b",
    )
    mix_a = AudioBuffer(sum(s.samples for s in stems_a.stems.values()), sr)
    mix_b = AudioBuffer(sum(s.samples for s in stems_b.stems.values()), sr)

    start_s, tx_dur, t_intro, t_breath, t_impact = 1.0, 8.0, 2.5, 5.75, 6.0
    profiles = build_archetype_gain_profiles(
        archetype="percussive_harmonic_pivot",
        duration_s=tx_dur,
        t_intro_s=t_intro,
        t_breath_s=t_breath,
        t_impact_s=t_impact,
    )
    automations = tuple(
        StemAutomation(
            source=src,
            stem=stem,
            points=tuple(GainPoint(time_s=max(1e-3, min(tx_dur - 1e-3, ts)), gain_db=gdb) for ts, gdb in pts),
            curve="linear",
        )
        for (src, stem), pts in profiles.items()
    )
    plan = TransitionPlan(
        strategy="studio_remix",
        requested_strategy="studio_remix",
        duration_s=tx_dur,
        start_time_s=start_s,
        end_time_s=start_s + tx_dur,
        automations=automations,
        metadata={
            "studio_remix": True,
            "bridge_archetype": "percussive_harmonic_pivot",
            "mashup_mode": True,
            "mashup_pitch_shift_semitones": 0.0,
            "mashup_reason": "Archetype B (Percussive Harmonic Pivot): key gap +6 st -> drums-first bridge.",
            "t_intro_s": t_intro,
            "t_breath_s": t_breath,
            "t_impact_s": t_impact,
            "master_bpm": 120.0,
        },
    )

    res = render_plan(mix_a, mix_b, plan, stems_a=stems_a, stems_b=stems_b)
    out = res.audio.samples
    win_s = int(round(start_s * sr))
    win_e = int(round((start_s + tx_dur) * sr))
    assert np.all(np.isfinite(out))
    assert np.allclose(out[:, :win_s], mix_a.samples[:, :win_s], atol=1e-6)
    assert float(np.max(np.abs(out[:, win_s:win_e]))) <= 0.90
    notes_txt = "\n".join(res.notes)
    assert "Archetype B (Percussive Harmonic Pivot)" in notes_txt
    # Rule-of-3: no redundant drum regroove or overlapping vocal chops on top of Song B's drums.
    assert "call-and-response vocal chops" not in notes_txt
    assert "half-time drum groove" not in notes_txt
