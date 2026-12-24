from types import SimpleNamespace as NS

import numpy as np

from dcp.models import AudioBuffer, StemSet
from dcp.rendering.stem_mix import render_plan
from dcp.transitions.composer import compose_optimal_bridge
from dcp.transitions.plan import EffectSpec, GainPoint, StemAutomation, TransitionPlan

SR = 22050
NAMES = ("drums", "bass", "other", "vocals")


def _tone(hz, level, secs=14):
    t = np.arange(secs * SR) / SR
    return np.tile(level * np.sin(2 * np.pi * hz * t), (2, 1))


def _stems(x):
    zero = np.zeros_like(x)
    return StemSet({n: AudioBuffer(x if n == "other" else zero, SR) for n in NAMES}, "t")


def _render(a, b, effects=()):
    autos = []
    for n in NAMES:
        fx = tuple(effects) if n == "other" else ()
        autos.append(StemAutomation("a", n, (GainPoint(0, 0), GainPoint(4, -60)), "smoothstep", fx))
        autos.append(StemAutomation("b", n, (GainPoint(0, -60), GainPoint(4, 0)), "smoothstep"))
    plan = TransitionPlan(strategy="stem_level", requested_strategy="stem_level", start_time_s=4.0,
                          end_time_s=8.0, duration_s=4.0, automations=tuple(autos))
    return render_plan(AudioBuffer(a, SR), AudioBuffer(b, SR), plan,
                       stems_a=_stems(a), stems_b=_stems(b)).audio.samples


def test_freeze_tail_rings_past_window_then_b_is_exact():
    a, b = _tone(330, 0.3), _tone(220, 0.3)
    out = _render(a, b, [EffectSpec(kind="spatial_freeze", start_s=1.0)])
    diff = np.abs(out[:, 8 * SR:] - b[:, 4 * SR:4 * SR + out.shape[1] - 8 * SR])
    assert diff[:, : SR // 2].max() > 1e-3
    assert diff[:, 3 * SR:].max() < 1e-9
    assert np.abs(np.diff(out[:, 8 * SR - 50 : 8 * SR + 50])).max() < 0.1


def test_one_peak_does_not_turn_down_the_whole_window():
    a, b = _tone(330, 0.3), _tone(220, 0.3)
    spiked = a.copy()
    spiked[:, int(4.3 * SR)] = 2.5
    clean, hot = _render(a, b), _render(spiked, b)
    assert np.abs(hot).max() <= 0.999 + 1e-9
    assert np.abs(hot[:, int(5.5 * SR):] - clean[:, int(5.5 * SR):]).max() < 1e-9


def test_viable_pair_beats_higher_scoring_unviable_one():
    def phrase(i, similarity, weight):
        chroma = np.zeros(12)
        chroma[0], chroma[3] = similarity, np.sqrt(1 - similarity**2)
        return NS(phrase_index=i, bar_start=8 * i, chroma_12d=chroma, bass_root_pc=2,
                  vocal_activity=0.0, vocal_resolves_at_end=True, low_end_weight=weight,
                  boundary_salience=weight, drum_crest_factor=0.3, end_time_s=16.0, start_time_s=16.0)

    hyp = NS(bpm=120.0, relation_to_base="detected_primary", base_detection_confidence=1.0,
             metrical_plausibility_weight=1.0, accent_profile_16=np.eye(16)[0], hypothesis_id="p")
    launch = phrase(1, 1.0, 0.0)
    launch.bass_root_pc = 0
    ir_a = NS(phrases=[launch], metrical_hypotheses=[hyp], base_bpm=120.0)
    viable = phrase(1, 0.46, 0.0)    # just passes the harmony gate
    unviable = phrase(2, 0.44, 1.0)  # fails it, but scores higher overall
    ir_b = NS(phrases=[phrase(0, 0.0, 0.0), viable, unviable, phrase(3, 0.0, 0.0)], metrical_hypotheses=[hyp], base_bpm=120.0)
    plan = compose_optimal_bridge(ir_a, ir_b, min_feasibility_threshold=0.3,
                                  allow_pitch_shift_semitones=0)
    assert plan.is_viable


def test_peak_near_window_start_does_not_step_the_seam():
    a, b = _tone(330, 0.3), _tone(220, 0.3)
    spiked = a.copy()
    spiked[:, int(4.02 * SR)] = 2.5
    clean, hot = _render(a, b), _render(spiked, b)
    assert np.abs(hot - clean)[:, 4 * SR:4 * SR + 3].max() < 1e-3
    assert np.abs(hot).max() <= 0.999 + 1e-9
