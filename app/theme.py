"""Shared colours, typography and scale for the studio and model viewer."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import os
from pathlib import Path

import numpy as np

SCALE_RANGE = (0.8, 2.0)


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
    name: str = "Caliper"
    light: bool = False
    scale: float = 1.0
    # surfaces and lines
    viewport: str = "#151617"
    panel: str = "#1D1F20"
    surface: str = "#282929"
    surface_hover: str = "#333434"
    surface_active: str = "#494947"
    border: str = "#404143"
    # text
    text: str = "#F7F5EF"
    text_dim: str = "#C9C8C3"
    text_muted: str = "#B5B4AE"
    # accent (one)
    accent: str = "#FF743C"
    accent_hover: str = "#FF9061"
    accent_on: str = "#191A1B"
    accent_dim: str = "#402B21"
    # status and grade
    good: str = "#62E1AE"
    warn: str = "#FFC577"
    danger: str = "#FF847E"
    on_good: str = "#07140D"
    on_warn: str = "#1A1405"
    on_danger: str = "#1F0807"
    # scene-only colours
    raw_points: str = "#C9C8C3"
    mesh_plain: str = "#C9CDD4"
    # spacing (4 px grid)
    margin: float = 16.0
    pad: float = 16.0
    gap: float = 8.0
    card_gap: float = 12.0
    left_width: float = 260.0
    right_width: float = 290.0
    row_object: float = 32.0
    row_layer: float = 28.0
    row_metric: float = 24.0
    row_flag: float = 36.0
    button_h: float = 36.0
    # shape
    radius: float = 4.0
    radius_frame: float = 2.0
    # type (Segoe UI; ImGui's built-in font if missing)
    font_regular: str = "C:/Windows/Fonts/segoeui.ttf"
    font_semibold: str = "C:/Windows/Fonts/seguisb.ttf"
    size_value: float = 26.0
    size_body: float = 17.0
    size_caption: float = 15.0

    def px(self, n: float) -> float:
        """A hard-coded size or offset, scaled to whole pixels. A visible size never becomes 0."""
        return float(max(1, round(n * self.scale))) if n > 0 else 0.0

    def scaled(self, scale: float) -> Theme:
        """This theme with every text and layout size multiplied by ``scale``."""
        t = replace(self, scale=self.scale * scale)
        sizes = (
            f.name for f in fields(self) if f.name != "scale" and isinstance(getattr(self, f.name), float)
        )
        return replace(t, **{name: float(round(getattr(self, name) * scale)) for name in sizes})

    @staticmethod
    def font_path(path: str) -> str | None:
        return path if Path(path).exists() else None


THEME = Theme()

FOLIO = Theme(
    name="Folio",
    light=True,
    viewport="#F4F0E6",
    panel="#FBF8F0",
    surface="#EBE6D7",
    surface_hover="#E3DCCB",
    surface_active="#CCC2AD",
    border="#C9C4B6",
    text="#25291F",
    text_dim="#505548",
    text_muted="#595F52",
    accent="#8D3824",
    accent_hover="#702914",
    accent_on="#FFFBF3",
    accent_dim="#F1DDD0",
    good="#276345",
    warn="#895100",
    danger="#A52D28",
    on_good="#FFFFFF",
    on_warn="#FFFFFF",
    on_danger="#FFFFFF",
    raw_points="#50483C",
    radius=2.0,
)
BLUEPRINT = replace(
    THEME,
    name="Blueprint",
    viewport="#0D1927", panel="#122337", surface="#1B3046",
    surface_hover="#223F59", surface_active="#345470", border="#3E5870",
    text="#EFF7FF", text_dim="#BFD4E8", text_muted="#9EB7CF",
    accent="#69D8FA", accent_hover="#9CE8FF", accent_on="#0B1B2B", accent_dim="#163E53",
)
PORCELAIN = replace(
    FOLIO,
    name="Porcelain",
    viewport="#EFF4F4", panel="#FAFDFC", surface="#E0ECEB",
    surface_hover="#D5E6E4", surface_active="#B8D3D0", border="#AEC7C5",
    text="#142A2D", text_dim="#344F54", text_muted="#476268",
    accent="#006B69", accent_hover="#004E4B", accent_on="#FFFFFF", accent_dim="#CCEBE6",
    raw_points="#30474A",
)
THEMES = {theme.name: theme for theme in (THEME, FOLIO, BLUEPRINT, PORCELAIN)}


def preference_file():
    root = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CONFIG_HOME")
    return (Path(root) if root else Path.home() / ".config") / "Orbit" / "theme.txt"


def preferred_theme():
    try:
        return THEMES.get(preference_file().read_text(encoding="utf8").strip(), THEME)
    except (OSError, UnicodeError):
        return THEME


def remember_theme(theme):
    try:
        path = preference_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(theme.name, encoding="utf8")
    except OSError:
        # A read-only profile can still switch themes for this session.
        pass
