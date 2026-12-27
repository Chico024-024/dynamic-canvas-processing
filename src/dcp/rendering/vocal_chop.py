"""Autonomous Vocal Chop & Onset-Locked Rhythmic Sampler Engine."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def _detect_vocal_onsets(mono: np.ndarray, sr: int, min_gap_s: float = 0.09) -> np.ndarray:
    """Locate syllable/vowel attack transients via smoothed short-time RMS positive derivative."""
    win = max(16, int(round(0.015 * sr)))
    env = np.sqrt(np.convolve(mono.astype(np.float64) ** 2, np.ones(win) / win, mode="same"))
    diff = np.maximum(np.diff(env, prepend=env[0]), 0.0)
    if float(np.max(diff)) < 1e-6:
        return np.array([], dtype=np.int64)
    min_dist = max(1, int(round(min_gap_s * sr)))
    prom = max(1e-5, float(np.percentile(diff, 85.0)) * 0.6)
    peaks, _ = find_peaks(diff, distance=min_dist, prominence=prom)
    return peaks


def _mpc_envelope(n_samples: int, sr: int) -> np.ndarray:
    """Punchy asymmetric sampler envelope: crisp 4 ms attack, musical exponential release."""
    env = np.ones(n_samples, dtype=np.float32)
    att = min(n_samples // 4, max(4, int(round(0.004 * sr))))
    env[:att] = (0.5 * (1.0 - np.cos(np.pi * np.arange(att) / att))).astype(np.float32)
    rel_start = min(n_samples - 1, max(att, int(round(0.45 * n_samples))))
    rel_len = n_samples - rel_start
    if rel_len > 1:
        t_rel = np.linspace(0.0, 1.0, rel_len, dtype=np.float32)
        env[rel_start:] = np.exp(-3.2 * t_rel) * (0.5 * (1.0 + np.cos(np.pi * t_rel)))
    return env


def generate_vocal_chops(
    vocal_audio: np.ndarray,
    sr: int,
    bpm: float,
    duration_s: float,
    level_db: float = -8.0,
    stutter_prob: float = 0.65,
    seed: int = 42,
) -> np.ndarray:
    if vocal_audio.ndim == 1:
        stereo = np.vstack([vocal_audio, vocal_audio])
    elif vocal_audio.shape[0] == 1:
        stereo = np.vstack([vocal_audio[0], vocal_audio[0]])
    else:
        stereo = vocal_audio[:2]

    total_samples = int(round(duration_s * sr))
    if total_samples <= 0 or stereo.shape[1] < 1024:
        return np.zeros((2, total_samples), dtype=np.float32)

    sixteenth_dur = (60.0 / max(40.0, bpm)) * 0.25
    slice_len = int(round(sixteenth_dur * sr * 1.5))  # Dotted-16th musical chop length
    if slice_len <= 16:
        return np.zeros((2, total_samples), dtype=np.float32)

    env = _mpc_envelope(slice_len, sr)
    mono = np.mean(stereo, axis=0)
    onsets = _detect_vocal_onsets(mono, sr, min_gap_s=max(0.08, sixteenth_dur * 0.75))

    candidate_slices: list[tuple[float, np.ndarray]] = []
    # Prefer true syllable onset slices so chops never start mid-consonant.
    for onset in onsets:
        s0 = max(0, int(onset) - int(round(0.004 * sr)))
        s1 = s0 + slice_len
        if s1 <= stereo.shape[1]:
            seg = stereo[:, s0:s1].astype(np.float32, copy=False)
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms > 0.015:
                # Normalize slice loudness lightly so quiet & loud syllables groove evenly.
                norm_gain = float(np.clip(0.18 / max(rms, 1e-4), 0.5, 2.2))
                candidate_slices.append((rms, seg * norm_gain * env[np.newaxis, :]))

    # Fallback to grid slicing if onset detection found too few strong syllables.
    if len(candidate_slices) < 2:
        step = max(16, int(round(sixteenth_dur * sr)))
        for s0 in range(0, max(0, stereo.shape[1] - slice_len + 1), step):
            seg = stereo[:, s0 : s0 + slice_len].astype(np.float32, copy=False)
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms > 0.015:
                candidate_slices.append((rms, seg * env[np.newaxis, :]))

    if not candidate_slices:
        return np.zeros((2, total_samples), dtype=np.float32)

    # Keep the top 4 cleanest, loudest vocal hooks so the pattern feels catchy and coherent.
    candidate_slices.sort(key=lambda item: item[0], reverse=True)
    hook_pool = [item[1] for item in candidate_slices[:4]]

    rng = np.random.RandomState(seed)
    n_slots = int(np.ceil(duration_s / sixteenth_dur))
    out = np.zeros((2, total_samples + slice_len), dtype=np.float32)
    groove_indices = {0, 3, 6, 8, 11, 14}  # Syncopated dotted-8th / club vocal motif grid
    pan_angles = (0.20 * np.pi, 0.30 * np.pi, 0.25 * np.pi)

    hit_count = 0
    for slot in range(n_slots):
        step_in_bar = slot % 16
        if step_in_bar in groove_indices and rng.uniform() < stutter_prob:
            # Anchor bar downbeats to the strongest hook; vary syncopated off-beats.
            chop = hook_pool[0] if step_in_bar in (0, 8) else hook_pool[rng.randint(0, len(hook_pool))]
            theta = pan_angles[hit_count % len(pan_angles)]
            hit_count += 1
            pos = int(round(slot * sixteenth_dur * sr))
            if pos < total_samples:
                avail = min(chop.shape[1], out.shape[1] - pos)
                mono_chop = 0.5 * (chop[0, :avail] + chop[1, :avail])
                out[0, pos : pos + avail] += mono_chop * float(np.cos(theta))
                out[1, pos : pos + avail] += mono_chop * float(np.sin(theta))

    res = out[:, :total_samples]
    beat_dur = sixteenth_dur * 4.0
    t = np.arange(total_samples, dtype=np.float64) / sr
    duck = 0.28 + 0.72 * np.clip(((t % beat_dur) / beat_dur) / 0.45, 0.0, 1.0)
    res *= duck.astype(np.float32)[np.newaxis, :]
    return (res * float(np.power(10.0, level_db / 20.0))).astype(np.float32)
