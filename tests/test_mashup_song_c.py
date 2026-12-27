"""Unit and integration tests for Song C Mashup Mode and its 5 DSP upgrades."""

from __future__ import annotations

import numpy as np

from dcp.models import AudioBuffer, StemSet
from dcp.rendering.stem_mix import (
    _build_hook_tease_calls,
    _compute_shared_kick_duck_env,
    _compute_vocal_rider_env,
    _find_final_vocal_peak_frame,
    _generate_last_syllable_tail_catch,
    _pitch_shift_instrumental_hold_and_glide,
    _pitch_shift_vocal_semitones,
    render_plan,
)
from dcp.transitions.composer import (
    build_mashup_gain_profiles,
    evaluate_mashup_gate,
    shortest_semitone_delta,
)
from dcp.transitions.plan import EffectSpec, GainPoint, StemAutomation, TransitionPlan


def _dominant_freq(sig: np.ndarray, sr: int) -> float:
    x = np.mean(sig, axis=0) if sig.ndim == 2 else sig
    win = np.hanning(x.size)
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    return float(freqs[int(np.argmax(spec))])


def test_shortest_semitone_delta() -> None:
    assert shortest_semitone_delta(0, 1) == 1
    assert shortest_semitone_delta(1, 0) == -1
    assert shortest_semitone_delta(11, 1) == 2
    assert shortest_semitone_delta(1, 11) == -2


def test_evaluate_mashup_gate_rules() -> None:
    one_st = evaluate_mashup_gate(
        has_real_stems=True,
        warp_ratio_b=1.04,
        root_pc_a=0,
        root_pc_b=1,
        song_a_vocal_rms_in_bridge=0.05,
    )
    assert one_st.enabled is True
    assert one_st.pitch_shift_semitones == 1.0
    assert one_st.pitch_target == "instrumental_b"

    two_st = evaluate_mashup_gate(
        has_real_stems=True,
        warp_ratio_b=1.0,
        root_pc_a=0,
        root_pc_b=2,
        song_a_vocal_rms_in_bridge=0.05,
    )
    assert two_st.enabled is True
    assert two_st.pitch_shift_semitones == 2.0
    assert two_st.pitch_target == "vocal_a"

    zero_st = evaluate_mashup_gate(
        has_real_stems=True,
        warp_ratio_b=1.0,
        root_pc_a=5,
        root_pc_b=5,
        song_a_vocal_rms_in_bridge=0.05,
    )
    assert zero_st.enabled is True
    assert zero_st.pitch_target == "none"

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


def test_instrumental_first_hold_and_glide_pitch_shift() -> None:
    sr = 22050
    dur_s = 3.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.vstack([tone, tone])

    hold_end = int(1.5 * sr)
    glide_end = int(2.5 * sr)
    out = _pitch_shift_instrumental_hold_and_glide(
        stereo, sr, semitones=-1.0, hold_end_idx=hold_end, glide_end_idx=glide_end
    )
    assert out.shape == stereo.shape
    assert np.all(np.isfinite(out))

    # Hold window should sit near 440 * 2^(-1/12) ≈ 415.3 Hz
    f_hold = _dominant_freq(out[:, int(0.3 * sr) : int(1.2 * sr)], sr)
    assert abs(f_hold - 440.0 * (2.0 ** (-1.0 / 12.0))) < 6.0
    # After glide completes, pitch should return to 440 Hz
    f_after = _dominant_freq(out[:, int(2.55 * sr) : int(2.95 * sr)], sr)
    assert abs(f_after - 440.0) < 6.0


def test_formant_preserving_vocal_shift_moves_pitch_and_stays_finite() -> None:
    sr = 22050
    dur_s = 1.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr
    # Harmonic buzz shaped by a vowel-like formant peak around 1000 Hz
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 14):
        f = 200.0 * k
        amp = np.exp(-0.5 * ((f - 1000.0) / 300.0) ** 2)
        sig += amp * np.sin(2.0 * np.pi * f * t)
    sig = (0.3 * sig / max(np.max(np.abs(sig)), 1e-6)).astype(np.float32)
    stereo = np.vstack([sig, sig])

    shifted_fp = _pitch_shift_vocal_semitones(stereo, sr, 2.0, preserve_formants=True)
    shifted_raw = _pitch_shift_vocal_semitones(stereo, sr, 2.0, preserve_formants=False)
    assert shifted_fp.shape == stereo.shape
    assert np.all(np.isfinite(shifted_fp))
    assert not np.allclose(shifted_fp, shifted_raw, atol=1e-4)

    # Check spectral energy moved upward in pitch (fundamental 200 Hz -> ~224.5 Hz)
    spec = np.abs(np.fft.rfft(shifted_fp[0] * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    band = (freqs >= 170.0) & (freqs <= 260.0)
    f0_shifted = float(freqs[band][int(np.argmax(spec[band]))])
    assert abs(f0_shifted - 200.0 * (2.0 ** (2.0 / 12.0))) < 8.0


def test_vocal_rider_levels_quiet_vocal_and_relaxes_on_silence() -> None:
    sr = 22050
    n = int(2.0 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Quiet vocal active in first half, silent in second half
    voc = np.zeros((2, n), dtype=np.float32)
    voc[:, : n // 2] = (0.06 * np.sin(2.0 * np.pi * 500.0 * t[: n // 2])).astype(np.float32)
    # Loud pop bed across entire segment
    bed = np.vstack([(0.25 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32)] * 2)

    env = _compute_vocal_rider_env(voc, bed, sr, target_margin_db=2.5, min_db=-4.0, max_db=6.0)
    assert env is not None
    assert env.shape == (n,)
    max_lin = float(10.0 ** (6.0 / 20.0))
    min_lin = float(10.0 ** (-4.0 / 20.0))
    assert float(np.max(env)) <= max_lin + 1e-4
    assert float(np.min(env)) >= min_lin - 1e-4
    # Active quiet vocal should be boosted noticeably; silent tail should relax near 1.0
    assert float(np.mean(env[int(0.2 * sr) : int(0.8 * sr)])) > 1.3
    assert abs(float(np.mean(env[int(1.4 * sr) : int(1.9 * sr)])) - 1.0) < 0.05


def test_last_syllable_tail_catch_picks_final_peak_and_decays() -> None:
    sr = 22050
    n = int(2.0 * sr)
    voc = np.zeros((2, n), dtype=np.float32)
    # Two bursts: earlier at 0.4s, final at 1.2s
    for center_s in (0.4, 1.2):
        s = int((center_s - 0.08) * sr)
        e = int((center_s + 0.08) * sr)
        tt = np.arange(e - s) / sr
        burst = (0.5 * np.sin(2.0 * np.pi * 660.0 * tt) * np.hanning(e - s)).astype(np.float32)
        voc[:, s:e] = burst

    peak_f = _find_final_vocal_peak_frame(voc, 0, int(1.5 * sr), sr)
    assert peak_f is not None
    assert abs(peak_f / sr - 1.2) < 0.08

    caught = _generate_last_syllable_tail_catch(voc, peak_f, sr, bpm=120.0, channels=2, enable_fdn=True)
    assert caught is not None
    throw_audio, start_f = caught
    assert throw_audio.shape[0] == 2
    assert start_f < peak_f
    assert np.all(np.isfinite(throw_audio))
    # Tail energy should decay cleanly toward end
    rms_early = float(np.sqrt(np.mean(throw_audio[:, : throw_audio.shape[1] // 3] ** 2)))
    rms_late = float(np.sqrt(np.mean(throw_audio[:, -throw_audio.shape[1] // 6 :] ** 2)))
    assert rms_early > rms_late


def test_hook_tease_places_two_offbeat_calls_before_intro() -> None:
    sr = 22050
    n = int(8.0 * sr)
    b_other = np.zeros((2, n), dtype=np.float32)
    # Sharp transient synth stab at 2.0s
    s = int(2.0 * sr)
    l = int(0.4 * sr)
    tt = np.arange(l) / sr
    stab = (0.7 * np.sin(2.0 * np.pi * 1000.0 * tt) * np.exp(-8.0 * tt)).astype(np.float32)
    b_other[:, s : s + l] = stab

    win_s = int(1.0 * sr)
    intro_frame = int(5.5 * sr)
    calls = _build_hook_tease_calls(
        b_other, None, 0, n, sr, bpm_pre=120.0, bpm_post=120.0, win_s=win_s, intro_frame=intro_frame
    )
    assert len(calls) == 2
    (c1, p1), (c2, p2) = calls
    assert win_s <= p1 < p2 < intro_frame
    assert p2 + c2.shape[1] <= intro_frame
    rms1 = float(np.sqrt(np.mean(c1 ** 2)))
    rms2 = float(np.sqrt(np.mean(c2 ** 2)))
    # -8 dB vs -11 dB -> ~3 dB louder
    ratio_db = 20.0 * np.log10(rms2 / max(rms1, 1e-9))
    assert 2.5 <= ratio_db <= 3.5


def test_shared_kick_duck_env_clamped_within_2_5_db() -> None:
    sr = 22050
    n = int(2.0 * sr)
    drums = np.zeros((2, n), dtype=np.float32)
    # Four 70 Hz kick hits on beats at 120 BPM
    for beat_i in range(4):
        s = int(beat_i * 0.5 * sr)
        l = int(0.15 * sr)
        tt = np.arange(l) / sr
        kick = (0.9 * np.sin(2.0 * np.pi * 70.0 * tt) * np.exp(-15.0 * tt)).astype(np.float32)
        drums[:, s : s + l] = kick

    env = _compute_shared_kick_duck_env(drums, sr, bpm=120.0, max_duck_db=2.0)
    assert env is not None
    min_db = float(20.0 * np.log10(max(np.min(env), 1e-9)))
    assert -2.51 <= min_db <= -0.5
    assert float(np.max(env)) <= 1.0 + 1e-6


def _build_mashup_plan_and_render(pitch_semitones: float) -> tuple[AudioBuffer, AudioBuffer, TransitionPlan, object]:
    sr = 22050
    dur_s = 12.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr

    def _sine(freq: float, amp: float = 0.25) -> np.ndarray:
        sig = (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return np.vstack([sig, sig])

    # Add pulsing low kick in B drums so shared kick glue triggers
    kick_env = np.exp(-18.0 * np.mod(t, 0.5))
    b_drums = (0.5 * np.sin(2.0 * np.pi * 70.0 * t) * kick_env).astype(np.float32)

    stems_a = StemSet(
        {
            "drums": AudioBuffer(_sine(100.0, 0.20), sr),
            "bass": AudioBuffer(_sine(55.0, 0.20), sr),
            "other": AudioBuffer(_sine(330.0, 0.20), sr),
            "vocals": AudioBuffer(_sine(880.0, 0.25), sr),
        },
        source_label="demucs_a",
    )
    stems_b = StemSet(
        {
            "drums": AudioBuffer(np.vstack([b_drums, b_drums]), sr),
            "bass": AudioBuffer(_sine(65.0, 0.25), sr),
            "other": AudioBuffer(_sine(440.0, 0.25), sr),
            "vocals": AudioBuffer(_sine(660.0, 0.20), sr),
        },
        source_label="demucs_b",
    )
    mix_a = AudioBuffer(sum(s.samples for s in stems_a.stems.values()), sr)
    mix_b = AudioBuffer(sum(s.samples for s in stems_b.stems.values()), sr)

    start_s = 1.0
    tx_dur_s = 8.0
    t_intro_s = 3.0
    t_breath_s = 5.75
    t_impact_s = 6.0

    profiles = build_mashup_gain_profiles(
        duration_s=tx_dur_s,
        t_intro_s=t_intro_s,
        t_breath_s=t_breath_s,
        t_impact_s=t_impact_s,
    )
    automations = tuple(
        StemAutomation(
            source=src,
            stem=stem,
            points=tuple(GainPoint(time_s=max(1e-3, min(tx_dur_s - 1e-3, ts)), gain_db=gdb) for ts, gdb in pts),
            curve="linear",
            effects=(
                (EffectSpec(kind="zdf_highpass_sweep", start_hz=80.0, end_hz=360.0, start_s=t_intro_s, end_s=t_breath_s),)
                if (src, stem) == ("b", "drums")
                else ()
            ),
        )
        for (src, stem), pts in profiles.items()
    )
    plan = TransitionPlan(
        strategy="studio_remix",
        requested_strategy="studio_remix",
        duration_s=tx_dur_s,
        start_time_s=start_s,
        end_time_s=start_s + tx_dur_s,
        automations=automations,
        metadata={
            "studio_remix": True,
            "mashup_mode": True,
            "mashup_pitch_shift_semitones": pitch_semitones,
            "t_intro_s": t_intro_s,
            "t_breath_s": t_breath_s,
            "t_impact_s": t_impact_s,
            "master_bpm": 120.0,
        },
    )
    res = render_plan(mix_a, mix_b, plan, stems_a=stems_a, stems_b=stems_b)
    return mix_a, mix_b, plan, res


def test_mashup_render_peak_and_seam_nulling() -> None:
    for semi, expected_note in (
        (1.0, "instrumental-first pitch-lock shifted Song B"),
        (2.0, "formant-preserving pitch-locked Song A vocals"),
    ):
        mix_a, _mix_b, plan, res = _build_mashup_plan_and_render(semi)
        out = res.audio.samples
        sr = mix_a.sample_rate
        assert np.all(np.isfinite(out))

        win_s = int(round(plan.start_time_s * sr))
        win_e = int(round(plan.end_time_s * sr))
        assert np.allclose(out[:, :win_s], mix_a.samples[:, :win_s], atol=1e-6)
        assert float(np.max(np.abs(out[:, win_s:win_e]))) <= 0.90
        notes_joined = "\n".join(res.notes)
        assert expected_note in notes_joined, notes_joined
        assert "vocal rider" in notes_joined, notes_joined
        assert "last-syllable tail catch" in notes_joined, notes_joined
        assert "hook tease" in notes_joined, notes_joined
        assert "shared <150 Hz kick-pulse sidechain glue" in notes_joined, notes_joined


def test_studio_remix_strategy_wires_mashup_gate() -> None:
    from dcp.analysis import analyze_track
    from dcp.transitions import plan_transition

    sr = 22050
    n = sr * 24
    t = np.arange(n, dtype=np.float64) / sr

    def _s(f: float, amp: float = 0.25) -> AudioBuffer:
        sig = (amp * np.sin(2.0 * np.pi * f * t)).astype(np.float32)
        return AudioBuffer(np.vstack([sig, sig]), sr)

    stems_a = StemSet({"drums": _s(80.0), "bass": _s(55.0), "other": _s(220.0), "vocals": _s(660.0)}, "demucs_a")
    stems_b = StemSet({"drums": _s(90.0), "bass": _s(55.0), "other": _s(220.0), "vocals": _s(660.0)}, "demucs_b")
    mix_a = AudioBuffer(sum(s.samples for s in stems_a.stems.values()) * 0.5, sr)
    mix_b = AudioBuffer(sum(s.samples for s in stems_b.stems.values()) * 0.5, sr)

    from conftest import make_analysis

    db = tuple(float(i * 2.0) for i in range(12))
    aa = make_analysis(mix_a, tempo_bpm=120.0, confidence=0.9, downbeat_times_s=db)
    ab = make_analysis(mix_b, tempo_bpm=120.0, confidence=0.9, downbeat_times_s=db)

    plan_real = plan_transition(
        mix_a, mix_b, stems_a=stems_a, stems_b=stems_b,
        strategy="studio_remix", duration_s=12.0, analysis_a=aa, analysis_b=ab,
    )
    assert plan_real.metadata.get("mashup_mode") is True
    assert "mashup_pitch_target" in plan_real.metadata

    # DSP fallback tier stems must NOT engage mashup mode
    dsp_a = StemSet(stems_a.stems, "dsp_a")
    dsp_b = StemSet(stems_b.stems, "dsp_b")
    plan_dsp = plan_transition(
        mix_a, mix_b, stems_a=dsp_a, stems_b=dsp_b,
        strategy="studio_remix", duration_s=12.0, analysis_a=aa, analysis_b=ab,
    )
    assert plan_dsp.metadata.get("mashup_mode") is False
