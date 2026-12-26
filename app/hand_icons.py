"""Small outline drawings of the five control poses.

They show what the preview shows: the user's right hand in a mirror, palm forward, thumb
on the left. A drawing is a list of layers from back to front. A layer is a list of paths,
and each path is drawn as a finger-thick stroke with round ends. Strokes of one layer share
one outline, so fingers join the palm, while a folded finger lies in front of it.
x and y run from 0 to 1 and y points down.
"""

from __future__ import annotations

FINGER = 0.155  # finger thickness


def _palm(top: float, bottom: float, top_x: tuple, bottom_x: tuple) -> list:
    """Zigzag of nine rows, close enough together to leave no gaps."""
    path = []
    for i in range(9):
        t = i / 8
        row = [(a + t * (b - a), top + t * (bottom - top)) for a, b in zip(top_x, bottom_x, strict=True)]
        path += row[::-1] if i % 2 else row
    return path


PALM = _palm(0.61, 0.89, (0.38, 0.73), (0.45, 0.66))
UP = [  # index, middle, ring, little finger
    [(0.37, 0.60), (0.27, 0.18)],
    [(0.49, 0.58), (0.47, 0.09)],
    [(0.61, 0.58), (0.68, 0.15)],
    [(0.73, 0.62), (0.90, 0.31)],
]
RING_FOLDED = [(0.62, 0.51), (0.62, 0.66)]
LITTLE_FOLDED = [(0.75, 0.56), (0.74, 0.68)]
THUMB_OUT = [(0.45, 0.86), (0.25, 0.74), (0.09, 0.54)]
THUMB_TUCKED = [(0.38, 0.82), (0.60, 0.77)]
OK_THUMB = [(0.45, 0.86), (0.22, 0.79), (0.09, 0.62), (0.10, 0.44)]
OK_INDEX = [(0.38, 0.60), (0.37, 0.42), (0.25, 0.33), (0.11, 0.40)]

ICONS = {  # same keys as gesture_control.POSES
    "three2": [[PALM, THUMB_OUT, UP[0], UP[1]], [RING_FOLDED], [LITTLE_FOLDED]],
    "ok": [[PALM, OK_THUMB, OK_INDEX, UP[1], UP[2], UP[3]]],
    "open_palm": [[PALM, THUMB_OUT, *UP]],
    "fist": [
        [_palm(0.55, 0.83, (0.27, 0.74), (0.33, 0.66))],
        [[(0.26, 0.34), (0.26, 0.54)]],
        [[(0.42, 0.29), (0.42, 0.53)]],
        [[(0.58, 0.30), (0.58, 0.54)]],
        [[(0.74, 0.36), (0.73, 0.55)]],
        [[(0.26, 0.72), (0.40, 0.68), (0.58, 0.68)]],
    ],
    "three": [[PALM, UP[0], UP[1], UP[2]], [LITTLE_FOLDED], [THUMB_TUCKED]],
}
