"""Colours, spacing and fonts for the viewer (one place to restyle everything).

Tokens follow the "3D Reconstruction Viewer: ImGui style tokens" board made in
Claude Design: flat fills, 1 px borders, rounded rectangles, one accent, a 4 px
spacing grid and Segoe UI in three sizes. Status never relies on hue alone
(failed objects get a hollow ring, successful ones a filled dot).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def hex_rgba(value: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    v = value.lstrip("#")
    return (int(v[0:2], 16) / 255, int(v[2:4], 16) / 255, int(v[4:6], 16) / 255, alpha)


def hex_rgb(value: str) -> tuple[float, float, float]:
    r, g, b, _ = hex_rgba(value)
    return r, g, b


def to_linear(rgb) -> np.ndarray:
    """sRGB (what designers and PLY files use) -> linear (what the 3D renderer expects).

    Polyscope gamma-corrects scene colours on output, so passing sRGB values
    straight in washes them out (#15171B renders as #56595F).
    """
    return np.power(np.clip(np.asarray(rgb, dtype=float), 0.0, 1.0), 2.2)


def scene_rgb(value: str) -> tuple[float, float, float]:
    r, g, b = (float(c) for c in to_linear(hex_rgb(value)))
    return r, g, b


@dataclass(frozen=True)
class Theme:
    # surfaces and lines
    viewport: str = "#12151A"
    panel: str = "#1A1E25"
    surface: str = "#20252D"
    surface_hover: str = "#252B34"
    surface_active: str = "#2D3440"
    border: str = "#2B313B"
    # text
    text: str = "#E8EBF1"
    text_dim: str = "#B4BCC9"
    text_muted: str = "#8993A3"
    # accent (one)
    accent: str = "#6E9BFF"
    accent_hover: str = "#8AB0FF"
    accent_on: str = "#0B1020"
    accent_dim: str = "#1F2B47"
    # status and grade
    good: str = "#4CC38A"
    warn: str = "#E3B341"
    danger: str = "#F0716B"
    on_good: str = "#07140D"
    on_warn: str = "#1A1405"
    on_danger: str = "#1F0807"
    # scene-only colours
    raw_points: str = "#B4BCC9"
    mesh_plain: str = "#C9CDD4"
    # spacing (4 px grid)
    margin: float = 16.0
    pad: float = 16.0
    gap: float = 8.0
    card_gap: float = 12.0
    left_width: float = 264.0
    right_width: float = 296.0
    row_object: float = 36.0
    row_layer: float = 32.0
    row_metric: float = 28.0
    row_flag: float = 36.0
    button_h: float = 32.0
    toggle_w: float = 30.0
    toggle_h: float = 18.0
    toggle_knob: float = 12.0
    # shape
    radius: float = 12.0
    radius_frame: float = 8.0
    radius_badge: float = 6.0
    # type (Segoe UI; ImGui's built-in font if missing)
    font_regular: str = "C:/Windows/Fonts/segoeui.ttf"
    font_semibold: str = "C:/Windows/Fonts/seguisb.ttf"
    size_value: float = 18.0
    size_body: float = 15.0
    size_caption: float = 13.0

    @staticmethod
    def font_path(path: str) -> str | None:
        return path if Path(path).exists() else None


THEME = Theme()
