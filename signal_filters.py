"""
One Euro Filter — adaptive low-latency smoothing (Casiez et al.).
Used on 3D landmark coordinates before kinematic angle extraction.
"""

from __future__ import annotations

import math
import numpy as np

NUM_LANDMARKS = 33


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter1D:
    """Single-channel One Euro filter."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def filter(self, x: float, t: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._t_prev = t
            self._x_prev = x
            return x

        dt = max(t - self._t_prev, 1e-6)
        dx = (x - self._x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        edx = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = edx

        cutoff = self.min_cutoff + self.beta * abs(edx)
        a = _alpha(cutoff, dt)
        xf = a * x + (1.0 - a) * self._x_prev

        self._t_prev = t
        self._x_prev = xf
        return xf


class LandmarkOneEuroFilter:
    """33×3 independent One Euro channels for world-space landmark arrays."""

    def __init__(
        self,
        min_cutoff: float = 1.7,
        beta: float = 0.3,
        d_cutoff: float = 1.0,
    ):
        self._filters = [
            [OneEuroFilter1D(min_cutoff, beta, d_cutoff) for _ in range(3)]
            for _ in range(NUM_LANDMARKS)
        ]

    def reset(self) -> None:
        for row in self._filters:
            for f in row:
                f.reset()

    def apply(self, pts: np.ndarray, t_sec: float) -> np.ndarray:
        """pts: (33, 3) float64. Returns smoothed copy."""
        out = np.empty_like(pts, dtype=np.float64)
        for i in range(NUM_LANDMARKS):
            for j in range(3):
                out[i, j] = self._filters[i][j].filter(float(pts[i, j]), t_sec)
        return out
