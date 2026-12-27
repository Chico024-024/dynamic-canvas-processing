"""Autonomous Drum Re-Grooving & Humanized Half-Time Reconstruction Engine."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import signal
from scipy.signal import find_peaks


def detect_transient_onsets(drums_mono: np.ndarray, sr: int, min_distance_ms: float = 40.0) -> np.ndarray:
    sos = signal.butter(2, min(3000.0, sr * 0.45) / (0.5 * sr), btype="highpass", output="sos")
    novelty = np.abs(signal.sosfilt(sos, drums_mono.astype(np.float64)))
    sos_lp = signal.butter(1, min(100.0, sr * 0.45) / (0.5 * sr), btype="lowpass", output="sos")
    env = signal.sosfilt(sos_lp, novelty)
    min_dist_samples = max(1, int((min_distance_ms * 0.001) * sr))
    prominence = np.quantile(env, 0.75) * 0.5
    peaks, _ = find_peaks(env, distance=min_dist_samples, prominence=max(1e-4, prominence))
    return peaks


def _shape_hit(hit: np.ndarray, sr: int, max_ms: float = 280.0) -> np.ndarray:
    """Trim excessively long slices and apply click-free attack/release ramps."""
    max_len = min(hit.shape[1], max(64, int(round(max_ms * 0.001 * sr))))
    out = hit[:, :max_len].astype(np.float32, copy=True)
    att = min(out.shape[1] // 6, max(2, int(round(0.0015 * sr))))
    rel = min(out.shape[1] // 3, max(8, int(round(0.015 * sr))))
    if att > 1:
        out[:, :att] *= (0.5 * (1.0 - np.cos(np.pi * np.arange(att) / att))).astype(np.float32)
    if rel > 1:
        out[:, -rel:] *= (0.5 * (1.0 + np.cos(np.pi * np.arange(rel) / rel))).astype(np.float32)
    return out


def regroove_drums_half_time(
    drums_audio: np.ndarray,
    sr: int,
    bpm: float,
    duration_s: float,
    groove_style: Literal["half_time", "syncopated_trap", "breakbeat"] = "half_time",
    swing: float = 0.08,
) -> np.ndarray:
    if drums_audio.ndim == 1:
        mono, stereo = drums_audio, np.vstack([drums_audio, drums_audio])
    elif drums_audio.shape[0] == 1:
        mono, stereo = drums_audio[0], np.vstack([drums_audio[0], drums_audio[0]])
    else:
        stereo = drums_audio[:2]
        mono = np.mean(stereo, axis=0)

    total_samples = int(round(duration_s * sr))
    if total_samples <= 0 or len(mono) < 1024:
        return np.zeros((2, total_samples), dtype=np.float32)

    peaks = detect_transient_onsets(mono, sr)
    if len(peaks) < 2:
        return (
            stereo[:, :total_samples].copy()
            if stereo.shape[1] >= total_samples
            else np.pad(stereo, ((0, 0), (0, total_samples - stereo.shape[1])))
        )

    low_sos = signal.butter(2, min(150.0, sr * 0.45) / (0.5 * sr), btype="lowpass", output="sos")
    high_sos = signal.butter(2, min(2500.0, sr * 0.45) / (0.5 * sr), btype="highpass", output="sos")

    slices = []
    for i in range(len(peaks)):
        s0 = int(peaks[i])
        s1 = min(len(mono), int(peaks[i + 1]) if i + 1 < len(peaks) else s0 + int(0.35 * sr))
        if s1 - s0 > 64:
            seg_m = mono[s0:s1].astype(np.float64)
            low_e = float(np.sum(signal.sosfilt(low_sos, seg_m) ** 2))
            high_e = float(np.sum(signal.sosfilt(high_sos, seg_m) ** 2))
            tot_e = float(np.sum(seg_m ** 2)) + 1e-12
            if tot_e > 1e-8:
                slices.append(
                    {
                        "audio": _shape_hit(stereo[:, s0:s1], sr),
                        "low_ratio": low_e / tot_e,
                        "high_ratio": high_e / tot_e,
                    }
                )

    if not slices:
        return stereo[:, :total_samples].copy()

    # Round-robin pools (top 3 kicks & top 3 snares) prevent robotic machine-gun repetition.
    kick_pool = [x["audio"] for x in sorted(slices, key=lambda x: x["low_ratio"], reverse=True)[:3]]
    snare_pool = [x["audio"] for x in sorted(slices, key=lambda x: x["high_ratio"], reverse=True)[:3]]
    if len(snare_pool) == 0:
        snare_pool = kick_pool

    beat_dur = 60.0 / max(40.0, bpm)
    bar_dur = beat_dur * 4.0
    n_bars = max(1, int(np.ceil(duration_s / bar_dur)))
    out = np.zeros((2, total_samples + int(sr * 1.0)), dtype=np.float32)

    def _place(hit: np.ndarray, time_s: float, gain: float = 1.0) -> None:
        pos = int(round(time_s * sr))
        if 0 <= pos < total_samples:
            h_len = min(hit.shape[1], out.shape[1] - pos)
            out[:, pos : pos + h_len] += hit[:, :h_len] * gain

    for bar_idx in range(n_bars):
        bar_start_s = bar_idx * bar_dur
        kick_a = kick_pool[bar_idx % len(kick_pool)]
        kick_b = kick_pool[(bar_idx + 1) % len(kick_pool)]
        snare_a = snare_pool[bar_idx % len(snare_pool)]
        snare_b = snare_pool[(bar_idx + 1) % len(snare_pool)]

        # Beat 1: main kick
        _place(kick_a, bar_start_s, 1.0)
        # Beat 3: half-time snare crack
        _place(snare_a, bar_start_s + 2.0 * beat_dur, 0.96)

        if groove_style in ("syncopated_trap", "half_time"):
            _place(kick_b, bar_start_s + 3.5 * beat_dur + swing * beat_dur, 0.74)
        elif groove_style == "breakbeat":
            _place(kick_b, bar_start_s + 1.5 * beat_dur + swing * beat_dur, 0.78)
            _place(snare_b, bar_start_s + 3.25 * beat_dur, 0.65)

        # Final-bar pre-drop fill: tight snare pickup ramping into the DJ breath.
        if n_bars >= 2 and bar_idx == n_bars - 1:
            _place(snare_b, bar_start_s + 3.25 * beat_dur, 0.58)
            _place(snare_a, bar_start_s + 3.50 * beat_dur, 0.74)
            _place(snare_b, bar_start_s + 3.75 * beat_dur, 0.90)

    return np.tanh(out[:, :total_samples] * 0.95).astype(np.float32)
