"""Shared piecewise source-position warp map for tempo-locked transitions.

Single source of truth used by both the planner (cue & impact alignment) and
the renderer (phase vocoder source-frame mapping, residual reconstruction, and
tail copy).

Rate convention (matches ``time_stretch_phase_vocoder_numpy``):
- ``stretch_ratio = r > 1.0`` slows audio down (output BPM = input BPM / r).
- Instantaneous source speed is ``ds/dt = 1.0 / r(t)``.
- On ``[0, hold_end_s]``: ``r(t) = warp_ratio`` (constant — locks B to A's BPM).
- On ``[hold_end_s, duration_s]``: ``r(t)`` ramps linearly from ``warp_ratio``
  to ``1.0`` (returns smoothly to B's native speed before the exit seam).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PiecewiseWarpMap:
    duration_s: float
    warp_ratio: float
    hold_end_s: float

    def __post_init__(self) -> None:
        if self.duration_s <= 0.0:
            raise ValueError("duration_s must be positive")
        clamped_hold = float(np.clip(self.hold_end_s, 0.0, self.duration_s))
        object.__setattr__(self, "hold_end_s", clamped_hold)
        object.__setattr__(self, "warp_ratio", float(np.clip(self.warp_ratio, 0.92, 1.08)))

    @property
    def is_identity(self) -> bool:
        return abs(self.warp_ratio - 1.0) <= 1e-4

    def rate_at(self, t_s: float | np.ndarray) -> np.ndarray:
        """Return instantaneous stretch ratio r(t) at output time(s) t_s."""
        t = np.asarray(t_s, dtype=np.float64)
        t_c = np.clip(t, 0.0, self.duration_s)
        if self.is_identity:
            return np.ones_like(t_c)
        ramp_len = self.duration_s - self.hold_end_s
        if ramp_len <= 1e-9:
            return np.where(t_c < self.duration_s, self.warp_ratio, 1.0)
        frac = np.clip((t_c - self.hold_end_s) / ramp_len, 0.0, 1.0)
        return self.warp_ratio + (1.0 - self.warp_ratio) * frac

    def source_time_s(self, t_s: float | np.ndarray) -> np.ndarray:
        """Exact analytical integral s(t) = int_0^t (1 / r(tau)) dtau."""
        t = np.asarray(t_s, dtype=np.float64)
        t_c = np.clip(t, 0.0, self.duration_s)
        if self.is_identity:
            return t_c

        w = self.warp_ratio
        t_h = self.hold_end_s
        ramp_len = self.duration_s - t_h

        # Part 1: constant hold on [0, min(t, t_h)]
        t_hold_part = np.minimum(t_c, t_h)
        s = t_hold_part / w

        # Part 2: linear ramp r(tau) = w + a * (tau - t_h) on [t_h, t_c]
        if ramp_len > 1e-9:
            a = (1.0 - w) / ramp_len
            u = np.maximum(0.0, t_c - t_h)
            if abs(a) > 1e-12:
                s = s + np.log((w + a * u) / w) / a
            else:
                s = s + u / w
        return s

    def total_source_duration_s(self) -> float:
        return float(self.source_time_s(self.duration_s))

    def source_frames_consumed(self, sample_rate: int) -> int:
        return max(1, int(round(self.total_source_duration_s() * sample_rate)))


def compute_drums_bass_silence_time_s(
    automations: tuple,
    duration_s: float,
    silence_db: float = -36.0,
) -> float:
    """Return the earliest output time in [0, duration_s] at which Song A's
    drums and bass automations have both fallen to or below ``silence_db``.

    Falls back to ``duration_s * 0.75`` if neither stem is present.
    """
    relevant = [
        au for au in automations
        if str(au.source).lower() == "a" and str(au.stem).lower() in ("drums", "bass")
    ]
    if not relevant:
        return duration_s * 0.75

    grid = np.linspace(0.0, duration_s, 1001, dtype=np.float64)
    from .curves import interpolate_gain

    lin_thresh = 10.0 ** (silence_db / 20.0)
    all_silent = np.ones_like(grid, dtype=bool)
    for au in relevant:
        gains = interpolate_gain(au.points, grid, curve=au.curve, floor_db=-120.0)
        all_silent &= gains <= lin_thresh

    idx = np.flatnonzero(all_silent)
    if len(idx) == 0:
        return duration_s * 0.75
    return float(grid[idx[0]])
