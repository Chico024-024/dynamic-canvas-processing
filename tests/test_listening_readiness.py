import numpy as np

from dcp.analysis import analyze_track
from dcp.models import AudioBuffer, StemSet
from dcp.rendering import render_plan
from dcp.rendering.common import true_peak_envelope
from dcp.synthetic import generate_synthetic_track
from dcp.transitions import plan_transition
from dcp.transitions.curves import interpolate_gain
from dcp.validation import validate_audio

SR = 44100


def _track(bpm, seed, lead_in=0.4, lead_out=0.8, root=57, mode="minor"):
    return generate_synthetic_track(bpm=bpm, duration_s=16.0, sample_rate=SR, seed=seed,
                                    root_midi=root, mode=mode,
                                    vocal_lead_in_s=lead_in, vocal_lead_out_s=lead_out)


def _pair():
    return _track(120.0, 7), _track(124.0, 8, 1.0, 0.4, 60, "major")


def _render(strategy, a, b, aa=None):
    plan = plan_transition(a.mix, b.mix, stems_a=a.stems, stems_b=b.stems, strategy=strategy,
                           duration_s=8.0, analysis_a=aa or analyze_track(a.mix),
                           analysis_b=analyze_track(b.mix))
    return plan, render_plan(a.mix, b.mix, plan, stems_a=a.stems, stems_b=b.stems)


def test_studio_remix_validates_and_holds_true_peak():
    plan, res = _render("studio_remix", *_pair())
    report = validate_audio(res.audio)
    assert report.passed, report.format_text()
    s, e = (int(round(t * SR)) for t in (plan.start_time_s, plan.start_time_s + plan.duration_s))
    assert 20 * np.log10(true_peak_envelope(res.audio.samples[:, s:e]).max()) <= -0.95


def test_stem_level_has_no_loudness_hole():
    plan, res = _render("stem_level", *_pair())
    mono = res.audio.samples.mean(axis=0)
    w = int(0.4 * SR)
    s, e = int(plan.start_time_s * SR), int((plan.start_time_s + plan.duration_s) * SR)
    db = np.array([10 * np.log10(np.mean(mono[i:i + w] ** 2) + 1e-12)
                   for i in range(s - 2 * w, e + w, w)])
    assert -np.diff(db).min() <= 6.0, np.round(db, 1)


def test_bass_swaps_on_a_real_downbeat_when_song_is_offset():
    import dataclasses
    a, b = _pair()
    shift = int(0.37 * SR)

    def pad(buf):
        return AudioBuffer(np.pad(buf.samples, ((0, 0), (shift, 0))), SR)

    moved = dataclasses.replace(a, mix=pad(a.mix),
                                stems=StemSet({k: pad(v) for k, v in a.stems.stems.items()}, "t"))
    base = analyze_track(a.mix)
    aa = dataclasses.replace(analyze_track(moved.mix),
                             downbeat_times_s=tuple(d + 0.37 for d in base.downbeat_times_s))
    plan, _ = _render("stem_level", moved, b, aa)
    bass = {x.source: x for x in plan.automations if x.stem == "bass"}
    t = np.linspace(0, plan.duration_s, 4000)
    gain_a, gain_b = (interpolate_gain(bass[k].points, t) for k in "ab")  # linear gain
    assert not np.any((gain_a > 0.5) & (gain_b > 0.5))
    swap = min(p.time_s for p in bass["a"].points if p.gain_db <= -100)
    assert min(abs(plan.start_time_s + swap - d) for d in aa.downbeat_times_s) < 0.01


def test_bass_swap_points_clamps_fade_on_short_duration():
    from types import SimpleNamespace as NS
    from dcp.transitions.strategies import _bass_swap_points

    ctx = NS(
        song_a=NS(duration_s=1.0),
        analysis_a=NS(downbeat_times_s=()),
    )
    out_pts, in_pts = _bass_swap_points(ctx, duration=0.1, floor_db=-120.0, fade=0.03)
    out_times = [p.time_s for p in out_pts]
    in_times = [p.time_s for p in in_pts]
    assert out_times == sorted(out_times) and len(set(out_times)) == len(out_times)
    assert in_times == sorted(in_times) and len(set(in_times)) == len(in_times)
    import pytest

    assert out_pts[1].time_s == pytest.approx(0.05 - 0.02)
    assert in_pts[2].time_s == pytest.approx(0.05 + 0.02)


def test_studio_remix_eps_cut_never_passes_impact_on_short_breath():
    from dcp.transitions.strategies import StudioRemixStrategy
    from dcp.transitions.context import TransitionContext
    from dcp.config import DEFAULT_CONFIG

    a, b = _pair()
    aa = analyze_track(a.mix)
    ab = analyze_track(b.mix)
    ctx = TransitionContext(
        song_a=a.mix,
        song_b=b.mix,
        stems_a=a.stems,
        stems_b=b.stems,
        analysis_a=aa,
        analysis_b=ab,
        requested_duration_s=8.0,
        requested_strategy="studio_remix",
        config=DEFAULT_CONFIG,
    )
    strat = StudioRemixStrategy()
    view_a = {k: v for k, v in a.stems.stems.items()}
    view_b = {k: v for k, v in b.stems.stems.items()}
    reasoning, warnings = [], []
    # Force a very short breath gap (0.015s) between t_breath and t_impact.
    autos = strat._build_studio_remix_automations(
        ctx, view_a, view_b,
        duration_s=8.0, bridge_start_a=8.0, launchpad_a=12.0, impact_b=4.0,
        breath_start=3.985, breath_end=4.0, bar_duration_a=2.0, bar_duration_b=2.0,
        floor_db=-120.0, tempo_a=120.0, tempo_b=120.0,
        reasoning=reasoning, warnings=warnings,
        archetype="VACUUM_BREATH_DROP", breath_beats=1,
        t_impact=4.0, t_intro=2.0, t_breath=3.985,
    )
    a_drums = next(x for x in autos if x.source == "a" and x.stem == "drums")
    # The floor cut point after t_breath (3.985s) must land at or before t_impact (4.0s).
    cut_pts = [p.time_s for p in a_drums.points if p.time_s > 3.985 and p.gain_db <= -119.0]
    assert cut_pts and cut_pts[0] <= 4.0 + 1e-9
