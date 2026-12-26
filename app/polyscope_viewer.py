"""Polyscope front end: 3D scene plus custom Dear ImGui panels.

Everything toolkit-specific lives here. Data comes from ``scene.py``, view
commands from ``commands.py`` and every colour or size from ``theme.py``.
Layout follows the Claude Design mockup: object/layer card on the left,
quality and flag cards on the right, a floating toolbar at the bottom. With hand
control on, a camera card sits beside the object card, or replaces the right-hand
cards when the window is too narrow for both.
"""

from __future__ import annotations

import gc
import math
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import polyscope as ps
import polyscope.imgui as psim

from .commands import Command, CommandBus, CommandEvent
from .gesture_control import POSES, SKELETON, GestureCamera, velocity
from .gl_texture import Texture
from .scene import ObjectView, find_object, group_flags, load_info, load_object
from .theme import THEME, Theme, hex_rgba, scene_rgb, to_linear

LAYERS = [
    ("raw", "Raw cloud"),
    ("cleaned", "Cleaned cloud"),
    ("normals", "Normals"),
    ("mesh", "Mesh"),
    ("support", "Support distance heatmap"),
    ("flags", "Flagged regions"),
    ("texture", "Photo texture"),
]
VIEWS = {  # azimuth, elevation in degrees (z up, front = -y)
    "Front": (-90.0, 8.0),
    "Side": (0.0, 8.0),
    "Top": (-90.0, 89.0),
    "Iso": (-55.0, 28.0),
}
WIDE_WINDOW = 1560  # at scale 1. Narrower than this, the camera card takes the place of the right-hand cards
SCREENSHOTS = Path("results/screenshots")  # relative to the working directory
CACHED_OBJECTS = 2  # a textured object takes up to about 200 MB
ROTATE_STEP_DEG = 20.0
ZOOM_STEP = 0.82
SUPPORT_RANGE = 5.0  # heat map tops out at 5 point spacings (R3's "unsupported" threshold)
VIRIDIS = ["#440154", "#3B528B", "#21918C", "#5EC962", "#FDE725"]
PANEL_FLAGS = (
    psim.ImGuiWindowFlags_NoDecoration
    | psim.ImGuiWindowFlags_NoMove
    | psim.ImGuiWindowFlags_NoSavedSettings
    | psim.ImGuiWindowFlags_NoFocusOnAppearing
    | psim.ImGuiWindowFlags_NoNav
    | psim.ImGuiWindowFlags_AlwaysAutoResize
)

BADGE_PAD = 7  # left and right of a badge's text
NO_LIMIT = 3.4e38  # FLT_MAX: no maximum text width

_FONTS: dict[str, object] = {}
T = THEME


def set_scale(scale: float) -> None:
    """Scale all text and layout sizes. Call before ``Viewer.init``."""
    global T
    T = THEME.scaled(scale)


# --------------------------------------------------------------------- styling
def _prepare_fonts(atlas, theme: Theme | None = None):
    theme = theme or T
    regular = theme.font_path(theme.font_regular)
    semibold = theme.font_path(theme.font_semibold) or regular
    if regular:
        _FONTS["regular"] = atlas.AddFontFromFileTTF(regular, theme.size_body)
        _FONTS["semibold"] = atlas.AddFontFromFileTTF(semibold, theme.size_body)
    else:  # machine without Segoe UI: ImGui's built-in font
        _FONTS["regular"] = _FONTS["semibold"] = atlas.AddFontDefault()
    return _FONTS["regular"], _FONTS["regular"]


def _configure_style(theme: Theme | None = None):
    theme = theme or T
    style = psim.GetStyle()
    style.WindowRounding = theme.radius
    style.PopupRounding = theme.radius
    style.ChildRounding = theme.radius_frame
    style.FrameRounding = theme.radius_frame
    style.GrabRounding = theme.radius_frame
    style.ScrollbarRounding = theme.radius_frame
    style.ScrollbarSize = theme.px(6)
    style.ScrollbarPadding = 0.0
    style.WindowBorderSize = theme.px(1)
    style.FrameBorderSize = 0.0
    style.WindowPadding = (theme.pad, theme.pad)
    style.FramePadding = (theme.px(12), theme.px(7))
    style.ItemSpacing = (theme.gap, theme.gap)
    style.ItemInnerSpacing = (theme.px(8), theme.px(4))
    style.FontSizeBase = theme.size_body
    colors = {
        psim.ImGuiCol_WindowBg: theme.panel,
        psim.ImGuiCol_ChildBg: theme.panel,
        psim.ImGuiCol_PopupBg: theme.panel,
        psim.ImGuiCol_Border: theme.border,
        psim.ImGuiCol_Separator: theme.border,
        psim.ImGuiCol_Text: theme.text,
        psim.ImGuiCol_TextDisabled: theme.text_muted,
        psim.ImGuiCol_FrameBg: theme.surface,
        psim.ImGuiCol_FrameBgHovered: theme.surface_hover,
        psim.ImGuiCol_FrameBgActive: theme.surface_active,
        psim.ImGuiCol_Button: theme.surface,
        psim.ImGuiCol_ButtonHovered: theme.surface_hover,
        psim.ImGuiCol_ButtonActive: theme.surface_active,
        psim.ImGuiCol_Header: theme.accent_dim,
        psim.ImGuiCol_HeaderHovered: theme.surface_hover,
        psim.ImGuiCol_HeaderActive: theme.surface_active,
        psim.ImGuiCol_CheckMark: theme.accent,
        psim.ImGuiCol_SliderGrab: theme.accent,
        psim.ImGuiCol_ScrollbarBg: theme.panel,
        psim.ImGuiCol_ScrollbarGrab: theme.surface_active,
        psim.ImGuiCol_ScrollbarGrabHovered: theme.text_muted,
        psim.ImGuiCol_ScrollbarGrabActive: theme.text_muted,
    }
    for idx, color in colors.items():
        style.Colors[idx] = hex_rgba(color)


# --------------------------------------------------------------------- drawing helpers
def _u32(color: str, alpha: float = 1.0) -> int:
    return psim.GetColorU32(hex_rgba(color, alpha))


def _font(bold: bool):
    return _FONTS["semibold" if bold else "regular"]


def _measure(s: str, *, bold: bool = False, size: float | None = None, wrap: float = 0.0) -> tuple[float, float]:
    """Size of ``s`` as ``_draw_text`` draws it. (PushFont + CalcTextSize ignores the size here.)"""
    w, h = _font(bold).CalcTextSizeA(size or T.size_body, NO_LIMIT, wrap, s)
    return float(math.ceil(w)), h


def _draw_text(
    dl, pos, s: str, color: str, *, bold: bool = False, size: float | None = None, wrap: float = 0.0
) -> None:
    dl.AddText(_font(bold), size or T.size_body, pos, _u32(color), s, wrap)


def _wrapped(s: str, color: str, width: float, *, size: float | None = None) -> None:
    size = size or T.size_caption
    pos = psim.GetCursorScreenPos()
    _draw_text(psim.GetWindowDrawList(), pos, s, color, size=size, wrap=width)
    psim.Dummy(_measure(s, size=size, wrap=width))


def _title(s: str) -> None:
    _draw_text(psim.GetWindowDrawList(), psim.GetCursorScreenPos(), s, T.text, bold=True)
    psim.Dummy(_measure(s, bold=True))


def _divider() -> None:
    x, y = psim.GetCursorScreenPos()
    width = psim.GetContentRegionAvail()[0]
    psim.GetWindowDrawList().AddLine((x, y + T.px(4)), (x + width, y + T.px(4)), _u32(T.border), T.px(1))
    psim.Dummy((width, T.px(8)))


def _status(grade: str | None, ok: bool) -> tuple[str, str]:
    """(colour, on-colour) for a grade; failures use danger."""
    if not ok:
        return T.danger, T.on_danger
    return {"good": (T.good, T.on_good), "fair": (T.warn, T.on_warn)}.get(grade or "", (T.danger, T.on_danger))


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _badge(dl, x: float, y: float, label: str, fg: str, bg: str, *, solid: bool = True) -> tuple[float, float]:
    tw, th = _measure(label, bold=True, size=T.size_caption)
    w, h = tw + 2 * T.px(BADGE_PAD), th + T.px(4)
    text_pos = (x + T.px(BADGE_PAD), y + T.px(2))
    if solid:
        dl.AddRectFilled((x, y), (x + w, y + h), _u32(fg), T.radius_badge)
        _draw_text(dl, text_pos, label, bg, bold=True, size=T.size_caption)
    else:
        dl.AddRectFilled((x, y), (x + w, y + h), _u32(bg), T.radius_badge)
        dl.AddRect((x, y), (x + w, y + h), _u32(fg, 0.55), T.radius_badge, 0, T.px(1))
        _draw_text(dl, text_pos, label, fg, bold=True, size=T.size_caption)
    return w, h


def _chevron(dl, a: tuple[float, float], tip: tuple[float, float], b: tuple[float, float], color: str) -> None:
    dl.PathLineTo(a)
    dl.PathLineTo(tip)
    dl.PathLineTo(b)
    dl.PathStroke(_u32(color), 0, 1.5 * T.scale)


def _switch(dl, x: float, y: float, on: bool, *, hovered: bool = False, enabled: bool = True) -> None:
    w, h, knob = T.toggle_w, T.toggle_h, T.toggle_knob
    alpha = 1.0 if enabled else 0.4
    track = (T.accent_hover if hovered else T.accent) if on else (T.surface_active if hovered else T.border)
    dl.AddRectFilled((x, y), (x + w, y + h), _u32(track, alpha), h / 2)
    cx = x + w - h / 2 if on else x + h / 2
    dl.AddCircleFilled((cx, y + h / 2), knob / 2, _u32(T.accent_on if on else T.text_dim, alpha))


# --------------------------------------------------------------------- viewer
class Viewer:
    def __init__(
        self,
        folders: list[Path],
        data_root: Path | None = None,
        bus: CommandBus | None = None,
        screenshot_dir: Path | None = None,
        start: str | None = None,
        camera: int | str = 0,
    ):
        if not folders:
            raise SystemExit("No result folders found (expected <results>/<object>/result.json).")
        self.folders = folders
        self.data_root = data_root
        self.bus = bus or CommandBus()
        self.screenshot_dir = screenshot_dir or SCREENSHOTS
        self.infos = [load_info(f) for f in folders]
        self.cache: dict[Path, ObjectView] = {}  # geometry of the last objects shown
        self.index = find_object(self.infos, start) if start is not None else 0
        self.obj: ObjectView | None = None
        self.layers = {key: False for key, _ in LAYERS}
        self.available = {key: False for key, _ in LAYERS}
        self.active_view: str | None = "Iso"
        self.auto_rotate = False
        self.pending_yaw = 0.0
        self.pending_zoom = 0.0  # log-scale
        self.center = np.zeros(3)
        self.radius = 1.0
        self.toast: tuple[str, float] | None = None
        self.flag_groups: list[list[int]] = []  # indices into obj.flags
        self.flag_places: list[int] = []  # the place each group shows
        self.chosen_flag: int | None = None  # index into obj.flags
        self.flag_radius = 0.01  # of a marker in the scene
        self.show_metrics = False  # "Details" on the quality card, when it does not fit in full
        self.camera = camera
        self.hand: GestureCamera | None = None  # running camera, if hand control is on
        self.hand_command = Command.NONE
        self.hand_velocity = np.zeros(2)  # yaw degrees/s, log zoom/s
        self.preview: Texture | None = None
        self.preview_number = -1
        self.last_time = time.perf_counter()

    # ---------------------------------------------------------------- setup
    def init(self, width: int = 1600, height: int = 900) -> None:
        ps.set_program_name("Reconstruction viewer")
        ps.set_use_prefs_file(False)
        ps.set_prepare_imgui_fonts_callback(_prepare_fonts)
        ps.set_configure_imgui_style_callback(_configure_style)
        ps.init()
        ps.set_window_size(width, height)
        ps.set_build_default_gui_panels(False)
        ps.set_open_imgui_window_for_user_callback(False)
        ps.set_up_dir("z_up")
        ps.set_front_dir("neg_y_front")
        ps.set_navigation_style("turntable")
        ps.set_background_color(scene_rgb(T.viewport))
        ps.set_ground_plane_mode("shadow_only")
        ps.set_shadow_darkness(0.55)
        ps.set_shadow_blur_iters(6)
        ps.set_SSAA_factor(2)
        ps.set_user_callback(self.frame)
        self.select(self.index)

    # ---------------------------------------------------------------- scene
    def _load(self, i: int) -> ObjectView:
        folder = self.folders[i]
        if folder not in self.cache:
            while len(self.cache) >= CACHED_OBJECTS:
                self.cache.pop(next(iter(self.cache)))
            self.cache[folder] = load_object(folder, self.data_root)
        return self.cache[folder]

    def select(self, i: int) -> None:
        self.index = i % len(self.folders)
        obj = self.obj = self._load(self.index)
        ps.remove_all_structures()
        spacing = obj.spacing or self._estimate_spacing(obj)

        self.available = {
            "raw": obj.raw is not None,
            "cleaned": obj.cleaned is not None,
            "normals": obj.cleaned is not None and obj.cleaned.normals is not None,
            "mesh": obj.mesh is not None,
            "support": obj.mesh is not None and obj.mesh.support is not None,
            "flags": bool(obj.flags),
            "texture": obj.mesh is not None and obj.mesh.texture is not None,
        }
        if obj.raw is not None:
            pc = ps.register_point_cloud("raw", obj.raw.points)
            pc.set_radius(0.45 * spacing, relative=False)
            pc.set_color(scene_rgb(T.raw_points))
        if obj.cleaned is not None:
            pc = ps.register_point_cloud("cleaned", obj.cleaned.points)
            pc.set_radius(0.5 * spacing, relative=False)
            if obj.cleaned.colors is not None:
                pc.add_color_quantity("color", to_linear(obj.cleaned.colors), enabled=True)
            if obj.cleaned.normals is not None:
                n = len(obj.cleaned.points)
                pick = np.random.default_rng(0).permutation(n)[: min(n, 3500)]
                arrows = ps.register_point_cloud("normals", obj.cleaned.points[pick])
                arrows.set_radius(0.35 * spacing, relative=False)
                arrows.set_color(scene_rgb(T.mesh_plain))
                arrows.add_vector_quantity(
                    "n",
                    obj.cleaned.normals[pick] * 5 * spacing,
                    vectortype="ambient",
                    enabled=True,
                    color=scene_rgb(T.accent),
                    radius=0.12 * spacing,
                )
        if obj.mesh is not None:
            m = ps.register_surface_mesh("mesh", obj.mesh.vertices, obj.mesh.faces, smooth_shade=True)
            m.set_color(scene_rgb(T.mesh_plain))
            m.set_back_face_policy("identical")
        self.flag_groups = group_flags(obj.flags)
        self.flag_places = [0] * len(self.flag_groups)
        self.chosen_flag = None
        self.flag_radius = 6 * spacing
        if obj.flags:
            centers = np.array([f["centroid"] for f in obj.flags], dtype=float)
            fc = ps.register_point_cloud("flags", centers)
            fc.set_radius(self.flag_radius, relative=False)
            fc.add_color_quantity("route", np.array([scene_rgb(self._flag_color(f)) for f in obj.flags]), enabled=True)

        # default layers: the mesh if there is one, otherwise whatever points exist
        self.layers = {key: False for key, _ in LAYERS}
        if obj.mesh is not None:
            self.layers["mesh"] = True
            self.layers["texture"] = self.available["texture"]
        elif obj.cleaned is not None:
            self.layers["cleaned"] = True
        else:
            self.layers["raw"] = True
        self._apply_layers()

        bounds = obj.bounds()
        if bounds is not None:
            lo, hi = bounds
            self.center = (lo + hi) / 2
            self.radius = max(float(np.linalg.norm(hi - lo)) / 2, 1e-6)
        self.pending_yaw = self.pending_zoom = 0.0
        self.set_view("Iso", fly=False)
        gc.collect()  # meshes and texture uploads sit in reference cycles of 100+ MB

    @staticmethod
    def _estimate_spacing(obj: ObjectView) -> float:
        """Median nearest-neighbour distance, for objects that failed before R3 measured it."""
        cloud = obj.cleaned or obj.raw
        if cloud is None or len(cloud.points) < 2:
            return 0.01
        from scipy.spatial import cKDTree

        d, _ = cKDTree(cloud.points).query(cloud.points, k=2)
        return float(np.median(d[:, 1])) or 0.01

    @staticmethod
    def _flag_color(flag: dict) -> str:
        return T.warn if flag.get("target") == "R1" else T.danger

    def set_layer(self, key: str, on: bool) -> None:
        if self.available.get(key):
            self.layers[key] = on
            self._apply_layers()

    def _apply_layers(self) -> None:
        for key in ("raw", "cleaned", "normals", "flags"):
            if ps.has_point_cloud(key):
                ps.get_point_cloud(key).set_enabled(self.layers[key] and self.available[key])
        if ps.has_surface_mesh("mesh") and self.obj is not None and self.obj.mesh is not None:
            # Polyscope's Python API has no quantity handles, so the active colouring is re-added
            mesh = self.obj.mesh
            m = ps.get_surface_mesh("mesh")
            show_support = self.layers["support"] and self.available["support"]
            m.set_enabled(self.layers["mesh"] or show_support)
            m.remove_all_quantities()
            # Photos already contain the real light, so shading them again would darken them
            textured = self.layers["texture"] and self.available["texture"] and not show_support
            m.set_material("flat" if textured else "clay")
            if show_support:
                m.add_scalar_quantity(
                    "support",
                    np.minimum(mesh.support, SUPPORT_RANGE),
                    enabled=True,
                    cmap="viridis",
                    vminmax=(0.0, SUPPORT_RANGE),
                )
            elif textured:
                m.add_parameterization_quantity("uv", mesh.corner_uv.reshape(-1, 2), defined_on="corners")
                m.add_color_quantity(
                    "photo",
                    mesh.texture.astype(np.float32) / 255,  # flat material shows sRGB values unchanged
                    defined_on="texture",
                    param_name="uv",
                    enabled=True,
                )
            elif mesh.colors is not None:
                m.add_color_quantity("color", to_linear(mesh.colors), enabled=True)

    # ---------------------------------------------------------------- camera
    def _camera(self) -> np.ndarray:
        return np.asarray(ps.get_view_camera_parameters().get_position(), dtype=float)

    def set_view(self, name: str, fly: bool = True) -> None:
        az, el = (math.radians(a) for a in VIEWS[name])
        d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        dist = self.radius / math.tan(math.radians(ps.get_vertical_fov_degrees() / 2)) * 1.45
        ps.look_at(self.center + dist * d, self.center, fly_to=fly)
        self.active_view = name

    def _orbit(self, deg: float) -> None:
        pos = self._camera() - self.center
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        ps.look_at(self.center + rot @ pos, self.center)
        self.active_view = None

    def _dolly(self, log_factor: float) -> None:
        pos = self._camera() - self.center
        dist = float(np.linalg.norm(pos))
        new = float(np.clip(dist * math.exp(log_factor), 0.4 * self.radius, 12 * self.radius))
        ps.look_at(self.center + pos / max(dist, 1e-9) * new, self.center)

    def apply(self, command: Command) -> None:
        if command is Command.ROTATE_LEFT:
            self.pending_yaw = max(self.pending_yaw - ROTATE_STEP_DEG, -120)
        elif command is Command.ROTATE_RIGHT:
            self.pending_yaw = min(self.pending_yaw + ROTATE_STEP_DEG, 120)
        elif command is Command.ZOOM_IN:
            self.pending_zoom = max(self.pending_zoom + math.log(ZOOM_STEP), 4 * math.log(ZOOM_STEP))
        elif command is Command.ZOOM_OUT:
            self.pending_zoom = min(self.pending_zoom - math.log(ZOOM_STEP), -4 * math.log(ZOOM_STEP))
        elif command is Command.RESET:
            self.pending_yaw = self.pending_zoom = 0.0
            self.auto_rotate = False
            self.set_view("Iso")

    def _animate(self, dt: float) -> None:
        k = 1.0 - math.exp(-dt * 9.0)  # ease-out, frame-rate independent
        if abs(self.pending_yaw) > 0.05:
            step = self.pending_yaw * k
            self.pending_yaw -= step
            self._orbit(step)
        else:
            self.pending_yaw = 0.0
        if abs(self.pending_zoom) > 1e-3:
            step = self.pending_zoom * k
            self.pending_zoom -= step
            self._dolly(step)
        else:
            self.pending_zoom = 0.0
        if self.auto_rotate and not psim.IsMouseDown(0):
            self._orbit(18.0 * dt)
        if psim.IsMouseDragging(0) and not psim.GetIO().WantCaptureMouse:
            self.active_view = None

    def screenshot(self, include_ui: bool = False) -> Path:
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        name = self.obj.name if self.obj else "view"
        stem = f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
        path, n = self.screenshot_dir / f"{stem}.png", 2
        while path.exists():  # several in one second
            path, n = self.screenshot_dir / f"{stem}_{n}.png", n + 1
        ps.screenshot(str(path), transparent_bg=False, include_UI=include_ui)
        self.toast = (f"Saved to {path.as_posix()}", time.perf_counter())
        return path

    # ---------------------------------------------------------------- hand control
    def set_hand_control(self, on: bool) -> None:
        if self.hand is not None:
            self.hand.stop()
            self.hand = None
        self.hand_command = Command.NONE
        self.hand_velocity[:] = 0.0
        self.preview_number = -1
        if on:
            self.hand = GestureCamera(self.camera)
            self.hand.start()

    def _hand_motion(self, dt: float) -> None:
        """Move while a pose is held. Motion eases in, and stops as soon as the pose is lost."""
        if self.hand is None:
            return
        self.hand.poll()
        if self.hand.take_reset():
            self.hand_velocity[:] = 0.0
            self.apply(Command.RESET)
            self.bus.last = CommandEvent(Command.RESET, None, "gesture", time.time())
        command = self.hand_command = self.hand.command()
        if command is Command.NONE:
            self.hand_velocity[:] = 0.0
            return
        snap = self.hand.snapshot
        self.bus.last = CommandEvent(command, snap.score if snap else None, "gesture", time.time())
        self.auto_rotate = False
        self.hand_velocity += (np.array(velocity(command)) - self.hand_velocity) * (1.0 - math.exp(-dt * 12.0))
        yaw, zoom = self.hand_velocity * dt
        if yaw:
            self._orbit(float(yaw))
        if zoom:
            self._dolly(float(zoom))

    # ---------------------------------------------------------------- input
    def _keyboard(self) -> None:
        if psim.GetIO().WantCaptureKeyboard:
            return
        keys = {
            psim.ImGuiKey_LeftArrow: Command.ROTATE_LEFT,
            psim.ImGuiKey_RightArrow: Command.ROTATE_RIGHT,
            psim.ImGuiKey_UpArrow: Command.ZOOM_IN,
            psim.ImGuiKey_Equal: Command.ZOOM_IN,
            psim.ImGuiKey_KeypadAdd: Command.ZOOM_IN,
            psim.ImGuiKey_DownArrow: Command.ZOOM_OUT,
            psim.ImGuiKey_Minus: Command.ZOOM_OUT,
            psim.ImGuiKey_KeypadSubtract: Command.ZOOM_OUT,
            psim.ImGuiKey_R: Command.RESET,
        }
        for key, command in keys.items():
            if psim.IsKeyPressed(key, True):
                self.bus.push(command, source="keyboard")
        if psim.IsKeyPressed(psim.ImGuiKey_Space, False):
            self.auto_rotate = not self.auto_rotate
        if psim.IsKeyPressed(psim.ImGuiKey_Tab, False) or psim.IsKeyPressed(psim.ImGuiKey_PageDown, False):
            self.select(self.index + 1)
        if psim.IsKeyPressed(psim.ImGuiKey_PageUp, False):
            self.select(self.index - 1)
        if psim.IsKeyPressed(psim.ImGuiKey_G, False):
            self.set_hand_control(self.hand is None)
        if psim.IsKeyPressed(psim.ImGuiKey_P, False):
            self.screenshot()
        for n, (key, _) in enumerate(LAYERS):
            if psim.IsKeyPressed(getattr(psim, f"ImGuiKey_{n + 1}"), False):
                self.set_layer(key, not self.layers[key])

    # ---------------------------------------------------------------- frame
    def frame(self) -> None:
        now = time.perf_counter()
        dt, self.last_time = min(now - self.last_time, 0.1), now
        self._keyboard()
        for event in self.bus.drain():
            self.apply(event.command)
        self._hand_motion(dt)
        self._animate(dt)
        w, h = psim.GetIO().DisplaySize
        self._chosen_marker(w, h)
        self._left_card()
        wide = w >= T.px(WIDE_WINDOW)
        if self.hand is not None:
            self._hand_card(T.margin + T.left_width + T.card_gap if wide else w - T.margin - T.left_width)
        if self.hand is None or wide:
            bottom = self._quality_card(w)
            self._flags_card(w, bottom + T.card_gap)
        self._toolbar(w, h)
        self._toast(w)

    # ---------------------------------------------------------------- left card
    def _left_card(self) -> None:
        psim.SetNextWindowPos((T.margin, T.margin))
        psim.SetNextWindowSize((T.left_width, 0))
        psim.Begin("##left", PANEL_FLAGS)
        _title("Objects")
        psim.Dummy((0, T.px(2)))
        psim.PushStyleVar(psim.ImGuiStyleVar_ItemSpacing, (T.gap, T.px(2)))
        for i in range(len(self.folders)):
            obj = self.infos[i]
            if self._object_row(i, obj) and i != self.index:
                self.select(i)
        psim.PopStyleVar(1)
        psim.Dummy((0, T.px(2)))
        _divider()
        _title("Layers")
        psim.Dummy((0, T.px(2)))
        psim.PushStyleVar(psim.ImGuiStyleVar_ItemSpacing, (T.gap, 0.0))
        for key, label in LAYERS:
            self._layer_row(key, label)
        psim.PopStyleVar(1)
        if self.layers["support"] and self.available["support"]:
            self._support_legend()
        if not self.available["raw"] and self.data_root is None:
            _wrapped("Raw cloud: start with --data <R2 input root>", T.text_muted, psim.GetContentRegionAvail()[0])
        psim.End()

    def _object_row(self, i: int, obj: ObjectView) -> bool:
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        h = T.row_object
        clicked = psim.InvisibleButton(f"##obj{i}", (width, h))
        hovered = psim.IsItemHovered()
        selected = i == self.index
        dl = psim.GetWindowDrawList()
        if selected:
            dl.AddRectFilled((x, y), (x + width, y + h), _u32(T.accent_dim), T.radius_frame)
            dl.AddRect((x, y), (x + width, y + h), _u32(T.accent), T.radius_frame, 0, T.px(1))
        elif hovered:
            dl.AddRectFilled((x, y), (x + width, y + h), _u32(T.surface_hover), T.radius_frame)
        color, _ = _status(obj.grade, obj.ok)
        cx, cy = x + T.px(16), y + h / 2
        if obj.ok:
            dl.AddCircleFilled((cx, cy), T.px(4), _u32(color))
        else:
            dl.AddCircle((cx, cy), T.px(4), _u32(color), 0, 1.6 * T.scale)
        _, th = _measure(obj.name)
        _draw_text(dl, (x + T.px(30), y + (h - th) / 2), obj.name, T.text if selected else T.text_dim, bold=selected)
        tag = obj.grade if obj.ok else "failed"
        if (hovered or selected) and tag:
            tw, ch = _measure(tag, size=T.size_caption)
            _draw_text(dl, (x + width - tw - T.px(12), y + (h - ch) / 2), tag, T.text_muted, size=T.size_caption)
        return clicked

    def _layer_row(self, key: str, label: str) -> None:
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        h = T.row_layer
        enabled = self.available[key]
        clicked = psim.InvisibleButton(f"##layer_{key}", (width, h))
        hovered = psim.IsItemHovered() and enabled
        if clicked and enabled:
            self.set_layer(key, not self.layers[key])
        on = self.layers[key] and enabled
        dl = psim.GetWindowDrawList()
        if hovered:
            dl.AddRectFilled((x - T.px(6), y), (x + width + T.px(6), y + h), _u32(T.surface_hover, 0.7), T.radius_frame)
        _, th = _measure(label)
        color = T.text if on else (T.text_dim if enabled else T.text_muted)
        _draw_text(dl, (x, y + (h - th) / 2), label, color, bold=on)
        _switch(dl, x + width - T.toggle_w, y + (h - T.toggle_h) / 2, on, hovered=hovered, enabled=enabled)
        if hovered:
            psim.SetMouseCursor(psim.ImGuiMouseCursor_Hand)

    def _support_legend(self) -> None:
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        dl = psim.GetWindowDrawList()
        y += T.px(4)
        ty = y + T.px(10)
        seg = width / (len(VIRIDIS) - 1)
        for i in range(len(VIRIDIS) - 1):
            a, b = _u32(VIRIDIS[i]), _u32(VIRIDIS[i + 1])
            dl.AddRectFilledMultiColor((x + i * seg, y), (x + (i + 1) * seg, y + T.px(6)), a, b, b, a)
        _draw_text(dl, (x, ty), "on the points", T.text_muted, size=T.size_caption)
        label = f"{SUPPORT_RANGE:g}+ spacings away"
        tw, th = _measure(label, size=T.size_caption)
        _draw_text(dl, (x + width - tw, ty), label, T.text_muted, size=T.size_caption)
        psim.Dummy((width, T.px(14) + th))

    # ---------------------------------------------------------------- camera card
    def _hand_card(self, left: float) -> None:
        psim.SetNextWindowPos((left, T.margin))
        psim.SetNextWindowSize((T.left_width, 0))
        psim.Begin("##hand", PANEL_FLAGS)
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        dl = psim.GetWindowDrawList()
        snap, error = self.hand.snapshot, self.hand.error
        _draw_text(dl, (x, y), "Hand control", T.text, bold=True)
        if snap is not None and not error:
            source = "Live" if isinstance(self.hand.source, int) else "Recording"
            sw, _ = _measure(source, size=T.size_caption)
            _draw_text(dl, (x + width - sw, y + T.px(1)), source, T.good, size=T.size_caption)
        psim.Dummy((width, T.size_body + T.px(4)))
        if error:
            _wrapped(error, T.danger, width)
            _wrapped("Press G twice to try again.", T.text_muted, width)
        elif snap is None:
            _wrapped("Starting the camera…", T.text_dim, width)
        else:
            self._hand_preview(snap, width)
            self._hand_state(snap, width)
            self._hand_numbers(snap, width)
            _divider()
            self._pose_guide(snap, width)
        psim.End()

    def _hand_preview(self, snap, width: float) -> None:
        if self.preview is None:
            self.preview = Texture()
        if snap.number != self.preview_number:
            self.preview.update(snap.preview)
            self.preview_number = snap.number
        x, y = psim.GetCursorScreenPos()
        ph, pw = snap.preview.shape[:2]
        h = width * ph / pw
        dl = psim.GetWindowDrawList()
        white = psim.GetColorU32((1.0, 1.0, 1.0, 1.0))
        ref = psim.ImTextureRef(self.preview.id)
        dl.AddImageRounded(ref, (x, y), (x + width, y + h), (0.0, 0.0), (1.0, 1.0), white, T.radius_frame)
        if snap.landmarks is not None:
            pts = [(x + float(u) * width, y + float(v) * h) for u, v in snap.landmarks]
            line = _u32(T.good if self.hand_command is not Command.NONE else T.accent)
            for chain in SKELETON:
                for a, b in pairwise(chain):
                    dl.AddLine(pts[a], pts[b], line, T.px(2))
            for p in pts:
                dl.AddCircleFilled(p, 2.5 * T.scale, _u32(T.text))
        psim.Dummy((width, h))

    def _hand_state(self, snap, width: float) -> None:
        """What the hand is doing, and how far the hold has been confirmed."""
        active = snap.command is not Command.NONE
        released = not active and snap.progress >= 1  # reset fired; waiting for the hand to let go
        if snap.turn_hand:
            title, note, color = "Turn palm forward", "Zoom needs your palm facing the camera", T.warn
        elif snap.landmarks is None:
            title, note, color = "Raise one hand", "Palm to the camera, whole hand in view", T.text_dim
        elif active:
            title, note, color = snap.command.label.capitalize(), "Active", T.good
        elif released:
            title, note, color = "Reset done", "Lower your hand to use it again", T.good
        elif snap.pose in POSES:
            title, note, color = POSES[snap.pose][1], "Hold still…", T.warn
        else:
            title, note, color = "No command", "Pose not recognized", T.text_dim
        x, y = psim.GetCursorScreenPos()
        dl = psim.GetWindowDrawList()
        note_y = y + T.size_value + T.px(2)
        bar_y, bar_h = note_y + T.size_caption + T.px(6), T.px(4)
        _draw_text(dl, (x, y), title, color, bold=True, size=T.size_value)
        if snap.score > 0:
            match = f"{100 * snap.score:.0f}% match"
            mw, _ = _measure(match, size=T.size_caption)
            _draw_text(
                dl,
                (x + width - mw, y + T.size_value - T.size_caption - T.px(3)),
                match,
                T.text_muted,
                size=T.size_caption,
            )
        _draw_text(dl, (x, note_y), note, T.text_muted, size=T.size_caption)
        dl.AddRectFilled((x, bar_y), (x + width, bar_y + bar_h), _u32(T.border), T.px(2))
        if snap.progress > 0:
            done = width * min(1.0, snap.progress)
            dl.AddRectFilled((x, bar_y), (x + done, bar_y + bar_h), _u32(color), T.px(2))
        psim.Dummy((width, bar_y + bar_h + T.px(4) - y))

    def _hand_numbers(self, snap, width: float) -> None:
        cells = [
            ("Camera", f"{snap.fps:.0f} fps"),
            ("Inference", f"{snap.inference_ms:.0f} ms"),
            ("Last response", "—" if snap.response_ms is None else f"{snap.response_ms:.0f} ms"),
            ("Palm width", "—" if snap.palm_px is None else f"{snap.palm_px:.0f} px"),
        ]
        x, y = psim.GetCursorScreenPos()
        dl = psim.GetWindowDrawList()
        cell_h = T.size_caption + T.size_body
        pitch = cell_h + T.px(6)
        for i, (label, value) in enumerate(cells):
            cx, cy = x + (i % 2) * width / 2, y + (i // 2) * pitch
            _draw_text(dl, (cx, cy), label, T.text_muted, size=T.size_caption)
            _draw_text(dl, (cx, cy + T.size_caption), value, T.text, bold=True)
        psim.Dummy((width, pitch + cell_h))

    def _pose_guide(self, snap, width: float) -> None:
        x, y = psim.GetCursorScreenPos()
        dl = psim.GetWindowDrawList()
        row = T.size_caption + T.px(5)
        for i, (pose, (name, action)) in enumerate(POSES.items()):
            on = snap.pose == pose
            ty = y + i * row
            _draw_text(dl, (x, ty), name, T.text if on else T.text_dim, bold=on, size=T.size_caption)
            aw, _ = _measure(action, bold=on, size=T.size_caption)
            color = T.good if on else T.text_muted
            _draw_text(dl, (x + width - aw, ty), action, color, bold=on, size=T.size_caption)
        psim.Dummy((width, len(POSES) * row - T.px(4)))

    # ---------------------------------------------------------------- right cards
    def _metric(self, label: str, value: str, color: str | None = None) -> None:
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        dl = psim.GetWindowDrawList()
        _, th = _measure(label)
        ty = y + (T.row_metric - th) / 2
        _draw_text(dl, (x, ty), label, T.text_dim)
        vw, _ = _measure(value, bold=True)
        _draw_text(dl, (x + width - vw, ty), value, color or T.text, bold=True)
        psim.Dummy((width, max(0.0, T.row_metric - T.gap)))

    def _quality_card(self, screen_w: float) -> float:
        obj = self.obj
        top = T.margin
        if obj is None:
            return top
        psim.SetNextWindowPos((screen_w - T.margin - T.right_width, top))
        psim.SetNextWindowSize((T.right_width, 0))
        psim.Begin("##quality", PANEL_FLAGS)
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        dl = psim.GetWindowDrawList()
        _draw_text(dl, (x, y), "Quality", T.text, bold=True)
        fg, on = _status(obj.grade, obj.ok)
        badge = (obj.grade or "—").capitalize() if obj.ok else "Failed"
        bw, _ = _measure(badge, bold=True, size=T.size_caption)
        _badge(dl, x + width - bw - 2 * T.px(BADGE_PAD), y - T.px(1), badge, fg, on)
        if obj.ok and not self._metrics_fit(width):
            tw, _ = _measure("Quality", bold=True)
            if self._details_toggle(x + tw + T.px(12), y):
                self.show_metrics = not self.show_metrics
            psim.SetCursorScreenPos((x, y))
            show_metrics = self.show_metrics
        else:
            show_metrics = True
        psim.Dummy((width, T.size_body + T.px(4)))

        if not obj.ok:
            _wrapped(f"Stopped at the {obj.stage} stage", T.danger, width, size=T.size_body)
            psim.Dummy((0, T.px(2)))
            _wrapped(obj.explanation or obj.error or "No explanation recorded.", T.text_dim, width)
            psim.Dummy((0, T.px(4)))
            self._metric("Raw points", _fmt(obj.result.get("raw_points")))
            reg = f"{obj.result.get('views_registered', '—')} / {obj.result.get('views_total', '—')}"
            self._metric("Views registered", reg)
        else:
            self._fscore_box(obj.quality.get("fscore"), width)
            if show_metrics:
                for metric in self._metrics(obj.quality):
                    self._metric(*metric)
            artifacts = obj.result.get("artifacts") or []
            if artifacts:
                psim.Dummy((0, T.px(2)))
                _divider()
                for a in artifacts:
                    _wrapped(f"• {a}", T.warn, width)
        bottom = psim.GetWindowPos()[1] + psim.GetWindowSize()[1]
        psim.End()
        return bottom

    @staticmethod
    def _metrics(q: dict) -> list[tuple[str, str, str | None]]:
        """(label, value, colour) of every row under the F-score."""
        acc = (q.get("accuracy") or {}).get("mean")
        unsup = q.get("unsupported_area_fraction")
        iou = q.get("silhouette_iou")
        holes, comps, nm = q.get("holes"), q.get("components"), q.get("non_manifold_edges")
        rows = [
            ("Precision", _fmt(q.get("precision")), None),
            ("Recall", _fmt(q.get("recall")), None),
            ("Mean distance", f"{acc:.2f} sp" if acc is not None else "—", None),
            ("Triangles", _fmt(q.get("triangles")), None),
            ("Watertight", _fmt(q.get("watertight")), None if q.get("watertight") else T.warn),
            ("Holes", _fmt(holes), T.warn if holes else None),
            ("Components", _fmt(comps), T.warn if comps and comps > 1 else None),
            ("Non-manifold edges", _fmt(nm), T.warn if nm else None),
            (
                "Unsupported area",
                f"{100 * unsup:.1f}%" if unsup is not None else "—",
                T.warn if unsup and unsup > 0.05 else None,
            ),
        ]
        if iou is not None:
            rows.append(("Silhouette IoU", _fmt(iou), None))
        return rows

    def _metrics_fit(self, width: float) -> bool:
        """Is there room for every metric with two flag groups below?"""
        obj = self.obj
        h = 2 * T.pad + T.size_body + T.px(4) + T.gap + self._fscore_height()
        h += T.gap + T.row_metric * len(self._metrics(obj.quality)) - T.gap
        artifacts = obj.result.get("artifacts") or []
        if artifacts:
            h += T.gap + T.px(2) + T.gap + T.px(8)
            h += sum(T.gap + _measure(f"• {a}", size=T.size_caption, wrap=width)[1] for a in artifacts)
        flags = self._flags_header_height() + self._flag_rows_height(self.flag_groups[:2], width)
        return T.margin + h + T.card_gap + flags <= self._cards_bottom()

    def _details_toggle(self, x: float, y: float) -> bool:
        label = "Details"
        tw, th = _measure(label, size=T.size_caption)
        pad, arrow = T.px(6), T.px(4)
        w, h = tw + 2 * arrow + 3 * pad, th + T.px(4)
        y -= T.px(1)
        psim.SetCursorScreenPos((x, y))
        clicked = psim.InvisibleButton("##details", (w, h))
        hovered = psim.IsItemHovered()
        dl = psim.GetWindowDrawList()
        dl.AddRectFilled((x, y), (x + w, y + h), _u32(T.surface_hover if hovered else T.surface), T.radius_badge)
        color = T.text if hovered else T.text_dim
        _draw_text(dl, (x + pad, y + T.px(2)), label, color, size=T.size_caption)
        cx, cy = x + w - pad - arrow, y + h / 2
        tip = -arrow / 2 if self.show_metrics else arrow / 2
        _chevron(dl, (cx - arrow, cy - tip), (cx, cy + tip), (cx + arrow, cy - tip), color)
        if hovered:
            psim.SetMouseCursor(psim.ImGuiMouseCursor_Hand)
        return clicked

    @staticmethod
    def _fscore_height() -> float:
        return T.size_value + T.px(26)

    def _fscore_box(self, fscore: float | None, width: float) -> None:
        x, y = psim.GetCursorScreenPos()
        pad, bar_h = T.px(12), T.px(4)
        h = self._fscore_height()
        dl = psim.GetWindowDrawList()
        dl.AddRectFilled((x, y), (x + width, y + h), _u32(T.surface), T.radius_frame)
        _draw_text(
            dl,
            (x + pad, y + T.px(6) + (T.size_value - T.size_caption) / 2),
            "F-score",
            T.text_muted,
            size=T.size_caption,
        )
        value = _fmt(fscore)
        vw, _ = _measure(value, bold=True, size=T.size_value)
        _draw_text(dl, (x + width - vw - pad, y + T.px(6)), value, T.text, bold=True, size=T.size_value)
        bx0, bx1, by = x + pad, x + width - pad, y + h - T.px(14)
        dl.AddRectFilled((bx0, by), (bx1, by + bar_h), _u32(T.border), T.px(2))
        if fscore is not None:
            end = bx0 + (bx1 - bx0) * max(0.0, min(1.0, fscore))
            dl.AddRectFilled((bx0, by), (end, by + bar_h), _u32(T.accent), T.px(2))
        psim.Dummy((width, h))

    @staticmethod
    def _toolbar_top(screen_h: float) -> float:
        """Top edge of the toolbar: one row of buttons with 8 px above and below."""
        return screen_h - T.margin - T.button_h - 2 * T.px(8)

    def _cards_bottom(self) -> float:
        """Side cards end here. The toolbar reaches under them in a narrow window."""
        return self._toolbar_top(psim.GetIO().DisplaySize[1]) - T.px(8)

    @staticmethod
    def _flags_header_height() -> float:
        """The flags card without its rows."""
        return 2 * T.pad + T.size_body + T.px(2) + T.gap

    def _flags_card(self, screen_w: float, top: float) -> None:
        obj = self.obj
        if obj is None or not obj.ok:
            return
        psim.SetNextWindowPos((screen_w - T.margin - T.right_width, top))
        psim.SetNextWindowSize((T.right_width, 0))
        psim.Begin("##flags", PANEL_FLAGS)
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        dl = psim.GetWindowDrawList()
        _draw_text(dl, (x, y), "Flags", T.text, bold=True)
        count = str(len(obj.flags))
        cw, _ = _measure(count, size=T.size_caption)
        _draw_text(dl, (x + width - cw, y + T.px(1)), count, T.text_muted, size=T.size_caption)
        psim.Dummy((width, T.size_body + T.px(2)))
        if not obj.flags:
            _wrapped("Nothing flagged for R1 or R2.", T.text_muted, width)
        else:
            room = self._cards_bottom() - top - self._flags_header_height()
            height = min(self._flag_rows_height(self.flag_groups, width), room)
            if height >= T.px(40):  # less than that shows nothing useful
                # the scrollbar sits in the card's padding, so rows are as wide as without it
                psim.BeginChild("##flag_rows", (width + T.px(12), height))
                for group in range(len(self.flag_groups)):
                    self._flag_row(group, width)
                psim.EndChild()
        psim.End()

    def _flag_row_height(self, group: list[int], width: float) -> float:
        """One title line and the longest message of the group, so that browsing it moves nothing."""
        pad = T.px(10)
        messages = (str(self.obj.flags[i].get("message", "")) for i in group)
        longest = max(_measure(m, size=T.size_caption, wrap=width - 2 * pad)[1] for m in messages)
        return 2 * pad + T.size_body + T.px(6) + longest

    def _flag_rows_height(self, groups: list[list[int]], width: float) -> float:
        return sum(self._flag_row_height(g, width) + T.gap for g in groups) - (T.gap if groups else 0)

    def _flag_row(self, n: int, width: float) -> None:
        x, y = psim.GetCursorScreenPos()
        group, place = self.flag_groups[n], self.flag_places[n]
        flag = self.obj.flags[group[place]]
        target = str(flag.get("target", "?"))
        kind = str(flag.get("type", "flag")).replace("_", " ").capitalize()
        message = str(flag.get("message", ""))
        pad = T.px(10)
        h = self._flag_row_height(group, width)
        dl = psim.GetWindowDrawList()
        dl.ChannelsSplit(2)  # the row's background goes below its buttons, which take the mouse first
        dl.ChannelsSetCurrent(1)
        step = 0
        if len(group) > 1:
            size = T.px(24)
            counter = f"{place + 1} of {len(group)}"
            widest, _ = _measure(f"{len(group)} of {len(group)}", size=T.size_caption)  # so the buttons stay put
            cw, _ = _measure(counter, size=T.size_caption)
            bx, by = x + width - T.px(4) - 2 * size - widest, y + T.px(7)
            step -= self._step_button(f"##prev{n}", bx, by, size, -1)
            _draw_text(dl, (bx + size + (widest - cw) / 2, y + pad + T.px(1)), counter, T.text_dim, size=T.size_caption)
            step += self._step_button(f"##next{n}", bx + size + widest, by, size, 1)
            psim.SetCursorScreenPos((x, y))
        clicked = psim.InvisibleButton(f"##flag{n}", (width, h))
        hovered = psim.IsItemHovered()
        selected = self.chosen_flag == group[place]
        color = self._flag_color(flag)
        bw, _ = _badge(dl, x + pad, y + pad - T.px(1), target, color, T.panel, solid=False)
        title_x = x + pad + bw + T.px(8)
        if len(group) > 1:
            places = f"{kind}, {len(group)} places"
            if title_x + _measure(places, bold=True)[0] <= bx:
                kind = places
        _draw_text(dl, (title_x, y + pad), kind, T.text, bold=True)
        if hovered:
            psim.SetMouseCursor(psim.ImGuiMouseCursor_Hand)
            if len(group) == 1:
                hint = "Look at it"
                hw, _ = _measure(hint, size=T.size_caption)
                _draw_text(dl, (x + width - hw - pad, y + pad + T.px(1)), hint, T.accent, size=T.size_caption)
        message_y = y + pad + T.size_body + T.px(6)
        text = T.text if selected else T.text_dim
        _draw_text(dl, (x + pad, message_y), message, text, size=T.size_caption, wrap=width - 2 * pad)
        dl.ChannelsSetCurrent(0)
        fill = T.accent_dim if selected else (T.surface_hover if hovered else T.surface)
        dl.AddRectFilled((x, y), (x + width, y + h), _u32(fill), T.radius_frame)
        if selected:
            dl.AddRect((x, y), (x + width, y + h), _u32(T.accent), T.radius_frame, 0, T.px(1))
        dl.ChannelsMerge()
        if step:
            self.flag_places[n] = (place + step) % len(group)
        if step or clicked:
            self._look_at_flag(group[self.flag_places[n]])

    def _step_button(self, name: str, x: float, y: float, size: float, direction: int) -> bool:
        """A small "<" or ">" button."""
        psim.SetCursorScreenPos((x, y))
        clicked = psim.InvisibleButton(name, (size, size))
        hovered = psim.IsItemHovered()
        dl = psim.GetWindowDrawList()
        if hovered:
            dl.AddRectFilled((x, y), (x + size, y + size), _u32(T.surface_active), T.radius_badge)
            psim.SetMouseCursor(psim.ImGuiMouseCursor_Hand)
        cx, cy, a = x + size / 2, y + size / 2, T.px(4)
        tip = direction * a / 2
        color = T.text if hovered else T.text_dim
        _chevron(dl, (cx - tip, cy - a), (cx + tip, cy), (cx - tip, cy + a), color)
        return clicked

    def _look_at_flag(self, index: int) -> None:
        c = np.asarray(self.obj.flags[index]["centroid"], dtype=float)
        out = c - self.center
        n = float(np.linalg.norm(out))
        direction = out / n if n > 1e-9 else np.array([0.0, -1.0, 0.3])
        ps.look_at(c + direction * 1.6 * self.radius, self.center, fly_to=True)
        self.auto_rotate = False
        self.active_view = None
        self.set_layer("flags", True)
        self.chosen_flag = index
        marker = ps.register_point_cloud("chosen flag", c[None])
        marker.set_radius(1.6 * self.flag_radius, relative=False)
        marker.set_color(scene_rgb(T.accent))

    def _chosen_marker(self, screen_w: float, screen_h: float) -> None:
        """Ring around the chosen marker. It also shows when the marker is behind or inside the object."""
        if self.chosen_flag is None:
            return
        if not self.layers["flags"]:
            self.chosen_flag = None
            ps.remove_point_cloud("chosen flag", error_if_absent=False)
            return
        camera = ps.get_view_camera_parameters()
        c = np.asarray(self.obj.flags[self.chosen_flag]["centroid"], dtype=float)
        x, y, z = (np.asarray(camera.get_view_mat()) @ np.append(c, 1.0))[:3]
        if z >= 0:  # behind the camera
            return
        zoom = screen_h / 2 / math.tan(math.radians(camera.get_fov_vertical_deg() / 2)) / -z
        pos = (screen_w / 2 + x * zoom, screen_h / 2 - y * zoom)
        r = max(1.6 * self.flag_radius * zoom + T.px(6), T.px(14))
        dl = psim.GetBackgroundDrawList()
        dl.AddCircle(pos, r, _u32(T.viewport), 0, T.px(6))
        dl.AddCircle(pos, r, _u32(T.text), 0, T.px(2))

    # ---------------------------------------------------------------- toolbar
    def _toolbar(self, screen_w: float, screen_h: float) -> None:
        psim.SetNextWindowPos((screen_w / 2, screen_h - T.margin), psim.ImGuiCond_Always, (0.5, 1.0))
        psim.PushStyleVar(psim.ImGuiStyleVar_WindowPadding, (T.px(8), T.px(8)))
        psim.PushStyleVar(psim.ImGuiStyleVar_ItemSpacing, (T.px(4), 0.0))
        psim.Begin("##toolbar", PANEL_FLAGS)
        for i, name in enumerate(VIEWS):
            if i:
                psim.SameLine()
            if self._tool_button(name, active=self.active_view == name):
                self.auto_rotate = False
                self.set_view(name)
        self._tool_separator()
        if self._tool_switch("Auto-rotate", self.auto_rotate):
            self.auto_rotate = not self.auto_rotate
        psim.SameLine()
        if self._tool_switch("Hand control", self.hand is not None):
            self.set_hand_control(self.hand is None)
        psim.SameLine()
        if self._tool_button("Screenshot"):
            self.screenshot()
        self._tool_separator()
        self._gesture_pill()
        psim.End()
        psim.PopStyleVar(2)

    def _tool_separator(self) -> None:
        psim.SameLine(0, T.px(10))
        x, y = psim.GetCursorScreenPos()
        psim.GetWindowDrawList().AddLine((x, y + T.px(8)), (x, y + T.button_h - T.px(8)), _u32(T.border), T.px(1))
        psim.Dummy((T.px(1), T.button_h))
        psim.SameLine(0, T.px(10))

    def _tool_button(self, label: str, *, active: bool = False) -> bool:
        tw, th = _measure(label, bold=active)
        w, h = tw + 2 * T.px(12), T.button_h
        x, y = psim.GetCursorScreenPos()
        clicked = psim.InvisibleButton(f"##tb_{label}", (w, h))
        hovered = psim.IsItemHovered()
        dl = psim.GetWindowDrawList()
        if active:
            dl.AddRectFilled((x, y), (x + w, y + h), _u32(T.accent_hover if hovered else T.accent), T.radius_frame)
        elif hovered:
            dl.AddRectFilled((x, y), (x + w, y + h), _u32(T.surface_hover), T.radius_frame)
        color = T.accent_on if active else (T.text if hovered else T.text_dim)
        _draw_text(dl, (x + T.px(12), y + (h - th) / 2), label, color, bold=active)
        return clicked

    def _tool_switch(self, label: str, on: bool) -> bool:
        tw, th = _measure(label)
        pad, gap = T.px(10), T.px(8)
        w, h = T.toggle_w + gap + tw + 2 * pad, T.button_h
        x, y = psim.GetCursorScreenPos()
        clicked = psim.InvisibleButton(f"##ts_{label}", (w, h))
        hovered = psim.IsItemHovered()
        dl = psim.GetWindowDrawList()
        if hovered:
            dl.AddRectFilled((x, y), (x + w, y + h), _u32(T.surface_hover), T.radius_frame)
        _switch(dl, x + pad, y + (h - T.toggle_h) / 2, on, hovered=hovered)
        _draw_text(dl, (x + pad + T.toggle_w + gap, y + (h - th) / 2), label, T.text if on else T.text_dim)
        return clicked

    def _gesture_pill(self) -> None:
        last = self.bus.last
        fresh = last is not None and time.time() - last.time < 1.5
        source = last.source if last is not None else "gesture"
        command = last.command.label if last is not None else "waiting"
        score = f"{100 * last.score:.0f}%" if last is not None and last.score is not None else ""
        sw, th = _measure(source, size=T.size_caption)
        cw, _ = _measure(command, bold=True, size=T.size_caption)
        pw, _ = _measure(score, size=T.size_caption)
        h = T.button_h
        pad, gap = T.px(14), T.px(8)
        w = pad + sw + 2 * gap + cw + (gap + pw if score else 0) + pad
        x, y = psim.GetCursorScreenPos()
        dl = psim.GetWindowDrawList()
        dl.AddRectFilled((x, y), (x + w, y + h), _u32(T.surface), h / 2)
        ty = y + (h - th) / 2
        cx = x + pad
        _draw_text(dl, (cx, ty), source, T.text_muted, size=T.size_caption)
        cx += sw + gap
        dl.AddCircleFilled((cx, y + h / 2), T.px(3), _u32(T.accent if fresh else T.text_muted))
        cx += gap
        _draw_text(dl, (cx, ty), command, T.text if fresh else T.text_dim, bold=True, size=T.size_caption)
        if score:
            _draw_text(dl, (cx + cw + gap, ty), score, T.text_muted, size=T.size_caption)
        psim.Dummy((w, h))

    def _toast(self, screen_w: float) -> None:
        if self.toast is None:
            return
        msg, since = self.toast
        age = time.perf_counter() - since
        if age > 2.5:
            self.toast = None
            return
        alpha = min(1.0, (2.5 - age) / 0.4)
        psim.SetNextWindowPos((screen_w / 2, T.margin), psim.ImGuiCond_Always, (0.5, 0.0))
        psim.PushStyleVar(psim.ImGuiStyleVar_Alpha, alpha)
        psim.PushStyleVar(psim.ImGuiStyleVar_WindowPadding, (T.px(14), T.px(8)))
        psim.Begin("##toast", PANEL_FLAGS | psim.ImGuiWindowFlags_NoInputs)
        _wrapped(msg, T.text, T.px(400))
        psim.End()
        psim.PopStyleVar(2)

    # ---------------------------------------------------------------- run
    def run(self) -> None:
        try:
            ps.show()
        finally:
            self.set_hand_control(False)  # release the camera

    def render_to(self, path: Path, frames: int = 30, include_ui: bool = True) -> None:
        """Draw a few frames then save a screenshot (used for docs and smoke tests)."""
        for _ in range(frames):
            ps.frame_tick()
        path.parent.mkdir(parents=True, exist_ok=True)
        ps.screenshot(str(path), transparent_bg=False, include_UI=include_ui)
