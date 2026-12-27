"""Shared offline-rendering helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import DEFAULT_CONFIG, RenderConfig
from ..models import AudioBuffer, RenderError


@dataclass(frozen=True)
class RenderResult:
    audio: AudioBuffer
    notes: tuple[str, ...] = ()
    master_gain_db: float = 0.0


def finalize_output(
    samples: np.ndarray,
    sample_rate: int,
    *,
    config: RenderConfig | None = None,
    notes: tuple[str, ...] | list[str] = (),
    label: str = "output",
) -> RenderResult:
    """Validate numbers, apply sample-peak limiting, and build a RenderResult.

    Note: This applies digital sample-peak scaling to enforce ``cfg.peak_ceiling``
    (default 0.999 / -0.01 dBFS) to prevent digital integer clipping. It does
    not perform 4x oversampled ITU-R BS.1770 true-peak reconstruction limiting,
    which is part of the Phase 3 mastering chain.
    """

    cfg = config or DEFAULT_CONFIG.render
    working = np.ascontiguousarray(samples, dtype=np.float64)
    if not np.all(np.isfinite(working)):
        raise RenderError(f"{label} contains NaN or infinite samples")
    if working.ndim != 2:
        raise RenderError(f"{label} must be two-dimensional")

    peak = float(np.max(np.abs(working)))
    master_gain_db = 0.0
    final_notes = list(notes)

    if peak > cfg.peak_ceiling:
        if cfg.prevent_clipping:
            gain = cfg.peak_ceiling / peak
            working = working * gain
            master_gain_db = float(20.0 * np.log10(gain))
            final_notes.append(
                f"Master gain {master_gain_db:.2f} dB was applied to prevent "
                f"clipping (raw peak {peak:.4f})."
            )
        else:
            final_notes.append(
                f"Output peak {peak:.4f} exceeds full scale and clipping is "
                "allowed; the rendered file may clip."
            )

    return RenderResult(
        audio=AudioBuffer(working, sample_rate),
        notes=tuple(final_notes),
        master_gain_db=master_gain_db,
    )


def add_unique_note(notes: list[str], note: str) -> None:
    if note not in notes:
        notes.append(note)


def true_peak_envelope(samples, oversample=4):
    """Per-sample inter-sample peak, estimated by polyphase oversampling."""
    from scipy.signal import resample_poly
    x = np.atleast_2d(np.asarray(samples, dtype=np.float64))
    up = np.abs(resample_poly(x, oversample, 1, axis=-1)).max(axis=0)
    return up[: x.shape[-1] * oversample].reshape(-1, oversample).max(axis=1)


def true_peak_gain(samples, sample_rate, ceiling):
    """Look-ahead gain curve that keeps the true peak at or below ``ceiling``."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    x = np.atleast_2d(np.asarray(samples, dtype=np.float64))
    total = np.ones(x.shape[-1])
    span = max(2, int(round(0.01 * sample_rate)))
    for _ in range(4):  # gain changes can create small new overshoots
        level = true_peak_envelope(x * total)
        if level.size == 0 or level.max() <= ceiling * 1.0005:
            break
        need = np.minimum(1.0, ceiling / np.maximum(level, 1e-12))
        total *= uniform_filter1d(minimum_filter1d(need, 2 * span + 1), span)
    return total
