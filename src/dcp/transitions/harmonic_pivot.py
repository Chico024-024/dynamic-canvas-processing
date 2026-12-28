"""Stem-aware harmonic analysis, Rule-of-3 bridge archetype routing, and RMS level calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..analysis.basic import key_name_to_pitch_class
from ..analysis.key_detection import detect_key
from ..models import AudioBuffer, StemSet


@dataclass(frozen=True)
class StemKeyResult:
    key_name: str | None
    camelot: str | None
    confidence: float
    raw_pc: int | None
    rel_major_pc: int | None
    source: str


@dataclass(frozen=True)
class BridgeDecision:
    archetype: str  # "vocal_over_beat" | "percussive_harmonic_pivot" | "standard"
    mashup_mode: bool
    pitch_shift_semitones: float  # Strictly clamped to [-2, +2]; 0.0 for pivot mode
    key_gap_semitones: int
    key_confidence: float
    reason: str


def to_relative_major_pc(key_name: str | None, raw_pc: int | None) -> int | None:
    """Map minor keys (+3 st) onto their relative major so A minor == C major (0 st)."""
    if raw_pc is None:
        return None
    s = (key_name or "").strip().lower()
    is_minor = ("min" in s) or (s.endswith("m") and not s.endswith("maj"))
    return (int(raw_pc) + (3 if is_minor else 0)) % 12


def shortest_semitone_delta(pc_a: int, pc_b: int) -> int:
    delta = (int(pc_b) - int(pc_a)) % 12
    return delta - 12 if delta > 6 else delta


def detect_stem_window_key(
    stems: StemSet | None,
    fallback_mix: AudioBuffer,
    start_s: float,
    end_s: float,
    *,
    global_key: str | None = None,
    global_conf: float = 0.0,
) -> StemKeyResult:
    """Estimate transition-window key from harmonic stems (`bass` + `other`) only.

    Removing drums and vocal pitch-bends dramatically improves chroma accuracy
    over full-mix heuristic key detection.
    """
    sr = fallback_mix.sample_rate
    s0 = max(0, int(round(start_s * sr)))
    s1 = max(s0, int(round(end_s * sr)))

    harmonic_mono: np.ndarray | None = None
    source = "mix_window"

    if stems is not None and not ("dsp" in (getattr(stems, "source_label", "") or "").lower()):
        parts: list[np.ndarray] = []
        for stem_name, weight in (("other", 1.0), ("bass", 0.85)):
            if stem_name in stems:
                buf = stems[stem_name]
                b_s1 = min(buf.frames, s1)
                b_s0 = min(b_s1, s0)
                if b_s1 - b_s0 >= sr:
                    parts.append(np.mean(buf.samples[:, b_s0:b_s1].astype(np.float64), axis=0) * weight)
        if parts:
            min_len = min(p.size for p in parts)
            harmonic_mono = sum(p[:min_len] for p in parts)
            source = "harmonic_stems_window"

    if harmonic_mono is None:
        m_full = fallback_mix.mono()
        m_s1 = min(m_full.size, s1)
        m_s0 = min(m_s1, s0)
        if m_s1 - m_s0 >= sr:
            harmonic_mono = m_full[m_s0:m_s1].astype(np.float64)

    if harmonic_mono is not None and harmonic_mono.size >= sr:
        key_name, camelot, _mode, conf = detect_key(harmonic_mono.astype(np.float32), sr)
        if key_name != "unknown" and float(conf) >= 0.25:
            raw_pc = key_name_to_pitch_class(key_name)
            return StemKeyResult(
                key_name=key_name,
                camelot=camelot,
                confidence=float(conf),
                raw_pc=raw_pc,
                rel_major_pc=to_relative_major_pc(key_name, raw_pc),
                source=source,
            )

    raw_pc = key_name_to_pitch_class(global_key)
    return StemKeyResult(
        key_name=global_key,
        camelot=None,
        confidence=float(global_conf),
        raw_pc=raw_pc,
        rel_major_pc=to_relative_major_pc(global_key, raw_pc),
        source="global_fallback",
    )


def select_bridge_archetype(
    *,
    has_real_stems: bool,
    warp_ratio_b: float,
    key_a: StemKeyResult,
    key_b: StemKeyResult,
    song_a_vocal_rms: float,
    min_key_confidence: float = 0.42,
    max_warp_pct: float = 0.12,
    min_vocal_rms: float = 0.015,
) -> BridgeDecision:
    """Select an uncluttered studio bridge archetype with strict pitch-safety guards."""
    if not has_real_stems:
        return BridgeDecision(
            archetype="standard",
            mashup_mode=False,
            pitch_shift_semitones=0.0,
            key_gap_semitones=0,
            key_confidence=0.0,
            reason="Standard bridge: requires isolated 4-stem separation.",
        )

    joint_conf = min(key_a.confidence, key_b.confidence)
    gap = 0
    if key_a.rel_major_pc is not None and key_b.rel_major_pc is not None:
        gap = shortest_semitone_delta(key_a.rel_major_pc, key_b.rel_major_pc)

    # Tier A: True Vocal-Over-Beat Mashup — only when key gap <= +-2 st AND key confidence is trustworthy.
    if (
        abs(gap) <= 2
        and joint_conf >= min_key_confidence
        and abs(warp_ratio_b - 1.0) <= max_warp_pct
        and song_a_vocal_rms >= min_vocal_rms
    ):
        return BridgeDecision(
            archetype="vocal_over_beat",
            mashup_mode=True,
            pitch_shift_semitones=float(gap),
            key_gap_semitones=gap,
            key_confidence=joint_conf,
            reason=(
                f"Archetype A (Vocal-Over-Beat Mashup): harmonic stems gap {gap:+d} st "
                f"(conf {joint_conf:.2f}, {key_a.key_name} -> {key_b.key_name})."
            ),
        )

    # Tier B: Percussive Harmonic Pivot — bridges ANY key gap (including +6 st) cleanly without
    # torturing vocal pitch: Song B's key-agnostic drums bridge Song A's dissolving tail into Beat 1.
    why = (
        f"key gap {gap:+d} st"
        if abs(gap) > 2
        else (f"low key confidence {joint_conf:.2f}" if joint_conf < min_key_confidence else "groove pivot")
    )
    return BridgeDecision(
        archetype="percussive_harmonic_pivot",
        mashup_mode=True,
        pitch_shift_semitones=0.0,
        key_gap_semitones=gap,
        key_confidence=joint_conf,
        reason=(
            f"Archetype B (Percussive Harmonic Pivot): {why} -> drums-first bridge, "
            "zero raw vocal pitch distortion, clean Beat-1 harmonic drop."
        ),
    )


def build_archetype_gain_profiles(
    *,
    archetype: str,
    duration_s: float,
    t_intro_s: float,
    t_breath_s: float,
    t_impact_s: float,
    floor_db: float = -60.0,
) -> dict[tuple[str, str], list[tuple[float, float]]]:
    """Rule-of-3 Studio Gain Profiles: never allow two competing chord beds to collide."""
    t0 = 0.0
    t_swap = max(0.25, t_intro_s)
    t_mid = t_swap + 0.50 * max(0.2, t_breath_s - t_swap)
    t_b_vox_in = max(t_impact_s - 0.03, t_breath_s)
    t_end = duration_s

    if archetype == "percussive_harmonic_pivot":
        return {
            ("a", "drums"): [(t0, 0.0), (t_swap * 0.75, -5.0), (t_swap, floor_db), (t_end, floor_db)],
            ("a", "bass"): [(t0, 0.0), (t_swap * 0.70, -8.0), (t_swap, floor_db), (t_end, floor_db)],
            ("a", "other"): [(t0, 0.0), (t_swap, -9.0), (t_mid, floor_db), (t_end, floor_db)],
            ("a", "vocals"): [(t0, 0.0), (t_swap, 0.0), (t_mid, -2.5), (t_breath_s, floor_db), (t_end, floor_db)],
            ("b", "drums"): [(t0, floor_db), (t_swap * 0.65, -9.0), (t_swap, -1.5), (t_breath_s, -1.0), (t_impact_s, 0.0), (t_end, 0.0)],
            ("b", "bass"): [(t0, floor_db), (t_breath_s, floor_db), (t_impact_s, 0.0), (t_end, 0.0)],
            ("b", "other"): [(t0, floor_db), (t_mid, floor_db), (t_breath_s, -12.0), (t_impact_s, 0.0), (t_end, 0.0)],
            ("b", "vocals"): [(t0, floor_db), (t_b_vox_in, floor_db), (t_impact_s, 0.0), (t_end, 0.0)],
        }

    # Default: Archetype A ("vocal_over_beat") — Song A vocal floats solo over Song B's full instrumental bed.
    t_a_rhythm_out = min(t_breath_s, t_swap + 0.30 * max(0.2, t_breath_s - t_swap))
    return {
        ("a", "drums"): [(t0, 0.0), (t_swap * 0.80, -4.0), (t_a_rhythm_out, floor_db), (t_end, floor_db)],
        ("a", "bass"): [(t0, 0.0), (t_swap * 0.75, -7.0), (t_swap, floor_db), (t_end, floor_db)],
        ("a", "other"): [(t0, 0.0), (t_swap, -8.0), (t_breath_s, -24.0), (t_impact_s, floor_db), (t_end, floor_db)],
        ("a", "vocals"): [(t0, 0.0), (t_swap, 0.5), (t_breath_s, -1.0), (t_impact_s, floor_db), (t_end, floor_db)],
        ("b", "drums"): [(t0, floor_db), (t_swap * 0.70, -9.0), (t_swap, -1.5), (t_breath_s, -1.0), (t_impact_s, 0.0), (t_end, 0.0)],
        ("b", "bass"): [(t0, floor_db), (t_swap, -4.0), (t_breath_s, -4.0), (t_impact_s, 0.0), (t_end, 0.0)],
        ("b", "other"): [(t0, floor_db), (t_swap, -5.0), (t_breath_s, -3.0), (t_impact_s, 0.0), (t_end, 0.0)],
        ("b", "vocals"): [(t0, floor_db), (t_b_vox_in, floor_db), (t_impact_s, 0.0), (t_end, 0.0)],
    }


def calibrate_effect_level_db(
    ref_rms: float,
    relative_to_mix_db: float,
    *,
    min_db: float = -24.0,
    max_db: float = -4.0,
) -> float:
    """Scale a synthesized layer relative to actual track RMS so it neither buries nor clips."""
    ref_db = 20.0 * float(np.log10(max(ref_rms, 1e-4)))
    return float(np.clip(ref_db + relative_to_mix_db, min_db, max_db))
