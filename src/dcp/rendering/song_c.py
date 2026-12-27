"""
Song C Synthesized Elements Generator (Harmonically & Rhythmically Aware).
1. Noise Riser (with optional harmonic root+fifth sheen)
2. Reverse Crash (tempo-adaptive decay)
3. Sub-Bass 808 Slam (tuned + speaker-translating harmonic warmth)
4. Harmonic Shimmer Swell (key-locked chordal pad for Song C bridge glue)
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def _pitch_class_hz(root_pitch_class: int, min_hz: float, max_hz: float) -> float:
    f0 = 32.70319566 * (2.0 ** ((int(root_pitch_class) % 12) / 12.0))
    while f0 > max_hz:
        f0 *= 0.5
    while f0 < min_hz:
        f0 *= 2.0
    return float(f0)


def generate_noise_riser(
    duration_s: float,
    sr: int,
    start_hz: float = 250.0,
    end_hz: float = 12000.0,
    level_db: float = -14.0,
    sidechain_bpm: float = 126.0,
    root_pitch_class: int | None = None,
) -> np.ndarray:
    n_samples = max(64, int(round(duration_s * sr)))
    t = np.arange(n_samples, dtype=np.float64) / sr
    t_norm = t / max(duration_s, 1e-4)

    rng = np.random.RandomState(42)
    noise = rng.randn(2, n_samples).astype(np.float32)

    nyq = 0.5 * sr
    f_start = max(40.0, min(start_hz, sr * 0.45))
    f_end = max(40.0, min(end_hz, sr * 0.45))
    cutoffs = f_start * np.power(f_end / f_start, t_norm)

    block_size = 512
    out = np.zeros_like(noise)
    n_blocks = int(np.ceil(n_samples / block_size))
    zi = np.zeros((2, 2, 2), dtype=np.float64)

    for b in range(n_blocks):
        s0 = b * block_size
        s1 = min(s0 + block_size, n_samples)
        fc = float(cutoffs[s0])
        f_low = max(25.0, fc * 0.55)
        f_high = min(nyq * 0.95, max(f_low + 40.0, fc * 1.85))
        sos = signal.butter(
            2,
            [max(0.002, f_low / nyq), min(0.96, f_high / nyq)],
            btype="bandpass",
            output="sos",
        )
        chunk = noise[:, s0:s1].astype(np.float64)
        filtered, zi = signal.sosfilt(sos, chunk, axis=1, zi=zi)
        out[:, s0:s1] = filtered.astype(np.float32)

    # Optional harmonic root + fifth tonal sheen that resolves onto Beat 1 of Song B.
    if root_pitch_class is not None:
        f_root = _pitch_class_hz(root_pitch_class, 220.0, 440.0)
        f_fifth = f_root * 1.498307  # Equal-temperament perfect fifth
        # Gentle upward pitch glide (+0.5 semitone into exact root) builds musical tension.
        glide = np.power(2.0, -0.5 * (1.0 - t_norm) / 12.0)
        ph_root = 2.0 * np.pi * np.cumsum(f_root * glide) / sr
        ph_fifth = 2.0 * np.pi * np.cumsum(f_fifth * glide) / sr
        tone_l = 0.16 * np.sin(ph_root) + 0.10 * np.sin(ph_fifth + 0.35)
        tone_r = 0.16 * np.sin(ph_root + 0.18) + 0.10 * np.sin(ph_fifth)
        tone_env = np.power(t_norm, 2.3)
        out[0] += (tone_l * tone_env).astype(np.float32)
        out[1] += (tone_r * tone_env).astype(np.float32)

    out *= np.power(t_norm, 1.8).astype(np.float32)[np.newaxis, :]

    if sidechain_bpm > 20.0:
        beat_dur = 60.0 / sidechain_bpm
        beat_phase = (t % beat_dur) / beat_dur
        pump = 0.35 + 0.65 * np.clip(beat_phase / 0.65, 0.0, 1.0)
        out *= pump.astype(np.float32)[np.newaxis, :]

    return (out * float(np.power(10.0, level_db / 20.0))).astype(np.float32)


def generate_harmonic_shimmer_swell(
    duration_s: float,
    sr: int,
    root_pitch_class: int,
    *,
    minor: bool = False,
    level_db: float = -16.0,
) -> np.ndarray:
    """Key-locked stereo shimmer pad (root + 5th + octave + subtle 3rd) for Song C glue."""
    n_samples = max(64, int(round(duration_s * sr)))
    t = np.arange(n_samples, dtype=np.float64) / sr
    t_norm = t / max(duration_s, 1e-4)

    f_root = _pitch_class_hz(root_pitch_class, 130.0, 260.0)
    third_ratio = 2.0 ** (3.0 / 12.0) if minor else 2.0 ** (4.0 / 12.0)
    ratios = (1.0, 1.498307, 2.0, third_ratio * 2.0)
    weights = (0.40, 0.28, 0.20, 0.12)

    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)
    for idx, (ratio, w) in enumerate(zip(ratios, weights)):
        freq = f_root * ratio
        detune = 1.0 + 0.0022 * (1 if idx % 2 == 0 else -1)
        left += w * np.sin(2.0 * np.pi * freq * t)
        right += w * np.sin(2.0 * np.pi * (freq * detune) * t + 0.4 * idx)

    # Smooth rise + gentle release right before impact.
    env = np.power(np.sin(np.pi * np.clip(t_norm, 0.0, 1.0)), 1.4)
    stereo = np.vstack([left * env, right * env])
    return (stereo * float(np.power(10.0, level_db / 20.0))).astype(np.float32)


def generate_reverse_crash(
    duration_s: float = 1.8,
    sr: int = 48000,
    level_db: float = -9.0,
    bpm: float | None = None,
) -> np.ndarray:
    n_samples = max(64, int(round(duration_s * sr)))
    t = np.arange(n_samples, dtype=np.float64) / sr

    rng = np.random.RandomState(1337)
    noise = rng.randn(2, n_samples).astype(np.float32)
    nyq = 0.5 * sr
    sos = signal.butter(
        4,
        [2500.0 / nyq, min(sr * 0.45, 11000.0) / nyq],
        btype="bandpass",
        output="sos",
    )
    filtered = signal.sosfilt(sos, noise.astype(np.float64), axis=1).astype(np.float32)

    # Scale decay constant to duration/tempo so short swells stay crisp and long swells bloom smoothly.
    decay_rate = 3.2 / max(0.5, duration_s / 1.5)
    if bpm is not None and bpm > 40.0:
        decay_rate *= float(np.clip(bpm / 120.0, 0.75, 1.35))

    forward = filtered * np.exp(-t * decay_rate).astype(np.float32)[np.newaxis, :]
    reverse = np.ascontiguousarray(forward[:, ::-1])

    fade_len = min(n_samples // 4, int(0.22 * sr))
    if fade_len > 0:
        fade_in = (0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len) / fade_len))).astype(np.float32)
        reverse[:, :fade_len] *= fade_in[np.newaxis, :]

    return (reverse * float(np.power(10.0, level_db / 20.0))).astype(np.float32)


def generate_sub_bass_808(
    duration_s: float = 1.8,
    sr: int = 48000,
    root_pitch_class: int = 2,
    octave_hz: float = 43.65,
    level_db: float = -6.0,
) -> np.ndarray:
    n_samples = max(64, int(round(duration_s * sr)))
    t = np.arange(n_samples, dtype=np.float64) / sr

    f0 = _pitch_class_hz(root_pitch_class, 36.0, 65.0)
    inst_freq = f0 * (1.0 + 1.25 * np.exp(-t * 36.0))
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
    # Fundamental + subtle 2nd harmonic warmth so the 808 punch translates on phone speakers.
    body = np.sin(phase) + 0.14 * np.sin(2.0 * phase) * np.exp(-t * 6.0)

    attack_samples = max(1, int(0.003 * sr))
    env = np.ones(n_samples, dtype=np.float64)
    env[:attack_samples] = np.linspace(0.0, 1.0, attack_samples)
    env[attack_samples:] = np.exp(-3.1 * (t[attack_samples:] - t[attack_samples]))

    driven = (np.tanh((body * env) * 1.75) * 0.68).astype(np.float32)
    stereo = np.vstack([driven, driven]).astype(np.float32)
    return (stereo * float(np.power(10.0, level_db / 20.0))).astype(np.float32)
