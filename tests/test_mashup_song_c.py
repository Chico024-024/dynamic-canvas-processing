"""Unit tests for Song C Mashup Mode (stem_mix.py + composer.py gate)."""

from __future__ import annotations

import numpy as np

from dcp.models import AudioBuffer, StemSet
from dcp.rendering.stem_mix import render_plan
from dcp.transitions.composer import (
    build_mashup_gain_profiles,
    evaluate_mashup_gate,
    shortest_semitone_delta,
)
from dcp.transitions.plan import EffectSpec, GainPoint, StemAutomation, TransitionPlan


def test_shortest_semitone_delta() -> None:
    assert shortest_semitone_delta(0, 1) == 1
    assert shortest_semitone_delta(1, 0) == -1
    assert shortest_semitone_delta(11, 1) == 2
    assert shortest_semitone_delta(1, 11) == -2


def test_evaluate_mashup_gate_rules() -> None:
    ok = evaluate_mashup_gate(
        has_real_stems=True,
        warp_ratio_b=1.04,
        root_pc_a=0,
        root_pc_b=1,
        song_a_vocal_rms_in_bridge=0.05,
    )
    assert ok.enabled is True
    assert ok.pitch_shift_semitones == 1.0

    no_stems = evaluate_mashup_gate(
        has_real_stems=False,
        warp_ratio_b=1.0,
        root_pc_a=0,
        root_pc_b=0,
        song_a_vocal_rms_in_bridge=0.1,
    )
    assert no_stems.enabled is False

    big_key = evaluate_mashup_gate(
        has_real_stems=True,
        warp_ratio_b=1.0,
        root_pc_a=0,
        root_pc_b=5,
        song_a_vocal_rms_in_bridge=0.1,
    )
    assert big_key.enabled is False


def test_build_mashup_gain_profiles_covers_eight_stems() -> None:
    profiles = build_mashup_gain_profiles(
        duration_s=8.0,
        t_intro_s=2.0,
        t_breath_s=5.0,
        t_impact_s=5.3,
    )
    assert len(profiles) == 8
    for key in (
        ("a", "drums"),
        ("a", "bass"),
        ("a", "other"),
        ("a", "vocals"),
        ("b", "drums"),
        ("b", "bass"),
        ("b", "other"),
        ("b", "vocals"),
    ):
        pts = profiles[key]
        assert len(pts) >= 3
        times = [t for t, _ in pts]
        assert times == sorted(times)


def test_mashup_render_peak_and_seam_nulling() -> None:
    sr = 22050
    dur_s = 10.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr

    def _sine(freq: float, amp: float = 0.25) -> np.ndarray:
        sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return np.vstack([sig, sig])

    stems_a = StemSet(
        {
            "drums": AudioBuffer(_sine(100.0, 0.25), sr),
            "bass": AudioBuffer(_sine(55.0, 0.25), sr),
            "other": AudioBuffer(_sine(330.0, 0.25), sr),
            "vocals": AudioBuffer(_sine(880.0, 0.30), sr),
        },
        source_label="demucs_a",
    )
    stems_b = StemSet(
        {
            "drums": AudioBuffer(_sine(120.0, 0.25), sr),
            "bass": AudioBuffer(_sine(65.0, 0.30), sr),
            "other": AudioBuffer(_sine(440.0, 0.25), sr),
            "vocals": AudioBuffer(_sine(660.0, 0.25), sr),
        },
        source_label="demucs_b",
    )
    mix_a = AudioBuffer(sum(s.samples for s in stems_a.stems.values()), sr)
    mix_b = AudioBuffer(sum(s.samples for s in stems_b.stems.values()), sr)

    start_s = 1.0
    tx_dur_s = 6.0
    t_intro_s = 1.5
    t_impact_s = 4.0
    t_breath_s = 3.75

    profiles = build_mashup_gain_profiles(
        duration_s=tx_dur_s,
        t_intro_s=t_intro_s,
        t_breath_s=t_breath_s,
        t_impact_s=t_impact_s,
    )
    automations = [
        StemAutomation(
            source=src,
            stem=stem,
            points=[GainPoint(time_s=ts, gain_db=gdb) for ts, gdb in pts],
            curve="linear",
            effects=(
                [EffectSpec(kind="hpf_sweep", start_hz=80.0, end_hz=360.0, start_s=t_intro_s, end_s=t_breath_s)]
                if (src, stem) == ("b", "drums")
                else []
            ),
        )
        for (src, stem), pts in profiles.items()
    ]
    plan = TransitionPlan(
        strategy="studio_remix",
        start_time_s=start_s,
        duration_s=tx_dur_s,
        automations=automations,
        metadata={
            "studio_remix": True,
            "mashup_mode": True,
            "mashup_pitch_shift_semitones": 1.0,
            "t_intro_s": t_intro_s,
            "t_breath_s": t_breath_s,
            "t_impact_s": t_impact_s,
            "master_bpm": 120.0,
        },
    )

    res = render_plan(mix_a, mix_b, plan, stems_a=stems_a, stems_b=stems_b)
    out = res.audio.samples
    assert np.all(np.isfinite(out))

    win_s = int(round(start_s * sr))
    win_e = int(round((start_s + tx_dur_s) * sr))
    # Untouched Song A prefix must null sample-exactly against mix_a.
    assert np.allclose(out[:, :win_s], mix_a.samples[:, :win_s], atol=1e-6)
    # Transition window peak must stay <= -1.0 dBFS (~0.8913).
    assert float(np.max(np.abs(out[:, win_s:win_e]))) <= 0.90
