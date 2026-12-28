"""Regression tests verifying Song B's last sample is preserved under tempo warping."""

from __future__ import annotations

import numpy as np
import pytest

from dcp.models import AudioBuffer, MIX_STEM
from dcp.rendering.stem_mix import render_plan, rendered_duration_s
from dcp.transitions.plan import GainPoint, StemAutomation, TransitionPlan
from dcp.transitions.warp_map import PiecewiseWarpMap


@pytest.mark.parametrize("warp_ratio_b", [0.95, 1.0, 1.05])
def test_rendered_duration_and_last_sample_preserved_under_warp(warp_ratio_b: float) -> None:
    sr = 22050
    dur_a = 10.0
    dur_b = 10.0
    n_a = int(sr * dur_a)
    n_b = int(sr * dur_b)
    t_a = np.arange(n_a, dtype=np.float64) / sr
    t_b = np.arange(n_b, dtype=np.float64) / sr

    samples_a = np.vstack([0.2 * np.sin(2.0 * np.pi * 220.0 * t_a)] * 2).astype(np.float32)
    samples_b = np.vstack([0.2 * np.sin(2.0 * np.pi * 330.0 * t_b)] * 2).astype(np.float32)
    # Stamp a unique marker on the very last sample of Song B.
    marker = np.float32(0.777)
    samples_b[:, -1] = marker

    song_a = AudioBuffer(samples_a, sr)
    song_b = AudioBuffer(samples_b, sr)

    start_s = 2.0
    tx_dur = 4.0
    cue_b = 1.0
    hold_end_s = 2.5

    plan = TransitionPlan(
        strategy="stem_level",
        requested_strategy="stem_level",
        duration_s=tx_dur,
        start_time_s=start_s,
        end_time_s=start_s + tx_dur,
        automations=(
            StemAutomation(
                source="a",
                stem=MIX_STEM,
                points=(GainPoint(0.001, 0.0), GainPoint(tx_dur - 0.001, -120.0)),
                curve="linear",
            ),
            StemAutomation(
                source="b",
                stem=MIX_STEM,
                points=(GainPoint(0.001, -120.0), GainPoint(tx_dur - 0.001, 0.0)),
                curve="linear",
            ),
        ),
        metadata={
            "cue_offset_b_s": cue_b,
            "warp_ratio_b": warp_ratio_b,
            "warp_hold_end_s": hold_end_s,
        },
    )

    wm = PiecewiseWarpMap(tx_dur, warp_ratio_b, hold_end_s)
    b_src_win = wm.source_frames_consumed(sr)
    b_tail_start = int(round(cue_b * sr)) + b_src_win
    remaining_tail = n_b - b_tail_start
    expected_frames = max(n_a, int(round(start_s * sr)) + int(round(tx_dur * sr)) + remaining_tail)

    est_s = rendered_duration_s(song_a, song_b, plan)
    assert est_s == pytest.approx(expected_frames / sr, abs=2.0 / sr)

    res = render_plan(song_a, song_b, plan)
    out = res.audio.samples
    assert out.shape[1] == expected_frames
    # Song B's exact last sample must be present at the end of the rendered output.
    assert np.allclose(out[:, -1], marker, atol=1e-5)
