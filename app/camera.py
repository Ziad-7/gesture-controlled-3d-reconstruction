"""Camera moves around a pivot, as plain maths. z is up and nothing here needs a window."""

from __future__ import annotations

import math

import numpy as np

MIN_DISTANCE, MAX_DISTANCE = 0.4, 12.0  # zoom range, in object radii


def orbit(position: np.ndarray, pivot: np.ndarray, degrees: float) -> np.ndarray:
    """Camera position after a turn about the vertical axis through ``pivot``.

    Positive moves the camera to its right, so the near side of the object moves left on screen.
    """
    x, y, z = position - pivot
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return pivot + np.array([c * x - s * y, s * x + c * y, z])


def dolly(position: np.ndarray, pivot: np.ndarray, log_factor: float, radius: float) -> np.ndarray:
    """Camera position after scaling its distance to ``pivot`` by exp(log_factor), within the zoom range.

    The mouse wheel can go past the range. From there the camera may come back but not go further,
    and it never jumps the wrong way.
    """
    offset = position - pivot
    distance = max(float(np.linalg.norm(offset)), 1e-9)
    nearest = min(MIN_DISTANCE * radius, distance)
    farthest = max(MAX_DISTANCE * radius, distance)
    return pivot + offset * (min(max(distance * math.exp(log_factor), nearest), farthest) / distance)
