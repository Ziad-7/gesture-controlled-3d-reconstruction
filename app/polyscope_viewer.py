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

from .banner import BannerTimer
from .camera import dolly, orbit
from .commands import Command, CommandBus, CommandEvent
from .gesture_control import POSES, SKELETON, GestureCamera, HandMessage, hand_message, is_stale, velocity
from .gl_texture import Texture
from .hand_icons import FINGER, ICONS
from .pacing import frame_sleep
from .photo_import import PhotoImport
from .studio import Studio
from .scene import ObjectView, find_object, group_flags, heat_colors, load_info, load_object, no_model_message, relief
from .theme import THEME, THEMES, preferred_theme, remember_theme, Theme, hex_rgb, hex_rgba, scene_rgb, to_linear

LAYERS = [
    ("raw", "Raw cloud"),
    ("cleaned", "Cleaned cloud"),
    ("normals", "Normals"),
    ("mesh", "Mesh"),
    ("support", "Support distance heatmap"),
    ("flags", "Flagged regions"),
    ("texture", "Photo texture"),
]
LAYER_KEYS = {key: str(i) for i, (key, _) in enumerate(LAYERS, 1)}
LOOKS = [("texture", "Photo"), ("plain", "Plain"), ("support", "Heatmap")]  # how the mesh is drawn, one at a time
SWITCHES = [(key, label) for key, label in LAYERS if key not in dict(LOOKS)]  # on or off independently
VIEWS = {  # azimuth, elevation in degrees (z up, front = -y)
    "Front": (-90.0, 8.0),
    "Side": (0.0, 8.0),
    "Top": (-90.0, 89.0),
    "Iso": (-55.0, 28.0),
}
WIDE_WINDOW = 1800  # at scale 1. Narrower than this, the camera card takes the place of the right-hand cards
SCREENSHOTS = Path("results/screenshots")  # relative to the working directory
CACHED_OBJECTS = 2  # a textured object takes up to about 200 MB
ROTATE_STEP_DEG = 20.0
ZOOM_STEP = 0.82
SUPPORT_RANGE = 5.0  # heat map tops out at 5 point spacings (R3's "unsupported" threshold)
VIRIDIS = ["#440154", "#3B528B", "#21918C", "#5EC962", "#FDE725"]
ALL_KEYS = range(int(psim.ImGuiKey_NamedKey_BEGIN), int(psim.ImGuiKey_NamedKey_END))
PANEL_FLAGS = (
    psim.ImGuiWindowFlags_NoDecoration
    | psim.ImGuiWindowFlags_NoMove
    | psim.ImGuiWindowFlags_NoSavedSettings
    | psim.ImGuiWindowFlags_NoFocusOnAppearing
    | psim.ImGuiWindowFlags_NoNav
    | psim.ImGuiWindowFlags_AlwaysAutoResize
)

BANNER_WIDEST = "Show your whole hand"  # sets the banner's width, so that it stays the same for every message
SHORTCUTS = [
    ("← / →", "Rotate"),
    ("↑ / ↓", "Zoom"),
    ("R", "Reset view"),
    ("Space", "Auto-rotate"),
    ("F", "Focus mode"),
    ("G", "Hand control"),
    ("M", "Mute effects"),
    ("1 – 7", "Layers, mesh look"),
    ("Tab", "Next object"),
    ("P", "Screenshot"),
    ("Right-drag", "Pan"),
    ("Wheel", "Zoom"),
]
BADGE_PAD = 7  # left and right of a badge's text
PREVIEW_HEIGHT = 172  # at most, so that the camera card ends above the toolbar
ICON_SIZE = 31  # drawing of a pose
NO_LIMIT = 3.4e38  # FLT_MAX: no maximum text width

_FONTS: dict[str, object] = {}
T = THEME


def set_scale(scale: float) -> None:
    """Scale all text and layout sizes. Call before ``Viewer.init``."""
    global T
    T = preferred_theme().scaled(scale)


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
    for key, filename, fallback in (
        ("Caliper", "bahnschrift", "semibold"),
        ("Folio", "georgia", "semibold"),
        ("mono", "consola", "regular"),
    ):
        path = theme.font_path(f"C:/Windows/Fonts/{filename}.ttf")
        _FONTS[key] = atlas.AddFontFromFileTTF(path, theme.size_body) if path else _FONTS[fallback]
    return _FONTS["regular"], _FONTS["regular"]


def _configure_style(theme: Theme | None = None):
    theme = theme or T
    style = psim.GetStyle()
    style.WindowRounding = theme.radius_frame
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
    if T.light:
        return _FONTS["semibold" if bold else "regular"]
    return _FONTS["Caliper" if bold else "mono"]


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


def _badge(dl, x: float, y: float, label: str, fg: str) -> tuple[float, float]:
    tw, th = _measure(label, bold=True, size=T.size_caption)
    w, h = tw + 2 * T.px(BADGE_PAD), th + T.px(4)
    text_pos = (x + T.px(BADGE_PAD), y + T.px(2))
    dl.AddRect((x, y), (x + w, y + h), _u32(fg, 0.65), T.radius_frame, 0, T.px(1))
    _draw_text(dl, text_pos, label, fg, bold=True, size=T.size_caption)
    return w, h


def _chevron(dl, a: tuple[float, float], tip: tuple[float, float], b: tuple[float, float], color: str) -> None:
    dl.PathLineTo(a)
    dl.PathLineTo(tip)
    dl.PathLineTo(b)
    dl.PathStroke(_u32(color), 0, 1.5 * T.scale)


def _indicator(dl, x, y, on, enabled):
    size, inset = T.px(15), T.px(3)
    color = T.accent if on else T.text_muted if enabled else T.border
    dl.AddRect((x, y), (x + size, y + size), _u32(color))
    if on:
        dl.AddRectFilled((x + inset, y + inset), (x + size - inset, y + size - inset), _u32(color))


def _tone(tone: str) -> str:
    """Colour of a hand control message."""
    return {"good": T.good, "warn": T.warn}.get(tone, T.text_dim)


def _pose_icon(dl, x: float, y: float, size: float, layers: list, color: str) -> None:
    """Outline of a hand: each layer is stroked thick in ``color``, then thinner in the card's colour."""
    outer = FINGER * size
    for layer in layers:
        for thick, fill in ((outer, _u32(color)), (outer - 3 * T.scale, _u32(T.panel))):
            for path in layer:
                pts = [(x + u * size, y + v * size) for u, v in path]
                for a, b in pairwise(pts):
                    dl.AddLine(a, b, fill, thick)
                for p in pts:
                    dl.AddCircleFilled(p, thick / 2, fill)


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
        self.folders = folders
        self.upload = PhotoImport()
        self.studio = None
        self.home = self.focus = False
        self.data_root = data_root
        self.bus = bus or CommandBus()
        self.screenshot_dir = screenshot_dir or SCREENSHOTS
        self.infos = [load_info(f) for f in folders]
        self.cache: dict[Path, ObjectView] = {}  # geometry of the last objects shown
        self.index = find_object(self.infos, start) if start is not None else 0
        self.obj: ObjectView | None = None
        self.layers = {key: False for key, _ in SWITCHES}
        self.look = "plain"  # key from LOOKS
        self.available = {key: False for key, _ in LAYERS + LOOKS}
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
        self.show_metrics = False  # expand quality metrics and flag descriptions together
        self.camera = camera
        self.hand: GestureCamera | None = None  # running camera, if hand control is on
        self.hand_command = Command.NONE
        self.hand_velocity = np.zeros(2)  # yaw degrees/s, log zoom/s
        self.preview: Texture | None = None
        self.preview_number = -1
        self.listed_index = -1  # object last brought into view in the list
        self.left_rest = 0.0  # height of the left card without its object list, from the last frame
        self.banner = BannerTimer()
        self.help_open = False
        self.help_hovered = False  # mouse on the toolbar's "?" button
        self.last_time = time.perf_counter()
        self.paced = False  # only run() sleeps between frames; ps.frame_tick() scripts go at full speed
        self.last_active = self.last_frame = self.last_time
        self.last_view: tuple | None = None  # camera and window size, to notice any movement

    # ---------------------------------------------------------------- setup
    def init(self, width: int = 1600, height: int = 900, *, home=False) -> None:
        self.studio = Studio(self.infos)
        self.home = home or not self.folders
        ps.set_program_name("Orbit | 3D Studio")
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
        ps.set_SSAA_factor(1)
        ps.set_user_callback(self.frame)
        if not self.home:
            self.select(self.index)

    def change_theme(self, name):
        global T
        T = THEMES[name].scaled(T.scale)
        _configure_style(T)
        ps.set_background_color(scene_rgb(T.viewport))
        ps.request_redraw()
        remember_theme(T)

    def open_model(self, index):
        self.home = self.focus = False
        self.select(index)

    def go_home(self):
        self.set_hand_control(False)
        self.auto_rotate = self.help_open = self.focus = False
        self.home = True
        ps.remove_all_structures()
        self.cache.clear()
        self.obj = None
        self.studio.show("create")

    def start_import(self, paths=None):
        try:
            self.upload.start(paths)
        except OSError as exc:
            self.upload.error = str(exc)

    # ---------------------------------------------------------------- scene
    def _load(self, i: int) -> ObjectView:
        folder = self.folders[i]
        if folder not in self.cache:
            while len(self.cache) >= CACHED_OBJECTS:
                self.cache.pop(next(iter(self.cache)))
            obj = load_object(folder, self.data_root)
            if (obj.result.get("coordinate_system") or {}).get("convention") == "opencv":
                # Camera coordinates have y down. Display the first camera upright
                # in the z-up viewer, with a proper rotation (no reflection).
                rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
                if obj.mesh is not None:
                    obj.mesh.vertices = obj.mesh.vertices @ rotation
                for cloud in (obj.raw, obj.cleaned):
                    if cloud is not None:
                        cloud.points = cloud.points @ rotation
                        if cloud.normals is not None:
                            cloud.normals = cloud.normals @ rotation
                for flag in obj.flags:
                    flag["centroid"] = (flag["centroid"] @ rotation).tolist()
            self.cache[folder] = obj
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
            "plain": obj.mesh is not None,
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
        if obj.mesh is not None:
            self.show_layers({"mesh", "texture"})
        else:
            self.show_layers({"cleaned"} if obj.cleaned is not None else {"raw"})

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

    def is_shown(self, key: str) -> bool:
        if key in dict(LOOKS):
            return self.layers["mesh"] and self.look == key
        return self.layers[key]

    def set_layer(self, key: str, on: bool) -> None:
        """Switch a layer, or pick a mesh look. Turning a look off goes back to the photo, or to plain."""
        if not self.available.get(key):
            return
        if key not in dict(LOOKS):
            self.layers[key] = on
        elif on:
            self.look = key
            self.layers["mesh"] = True
        elif self.look == key:
            self.look = "texture" if key != "texture" and self.available["texture"] else "plain"
        self._apply_layers()

    def show_layers(self, names: set[str]) -> None:
        """Show exactly these LAYERS, as far as the object has them. A look brings the mesh with it."""
        self.look = next((k for k in ("support", "texture") if k in names and self.available[k]), "plain")
        self.layers = {key: key in names and self.available[key] for key, _ in SWITCHES}
        self.layers["mesh"] = self.available["mesh"] and bool(names & {"mesh", "support", "texture"})
        self._apply_layers()

    def _apply_layers(self) -> None:
        for key in ("raw", "cleaned", "normals", "flags"):
            if ps.has_point_cloud(key):
                ps.get_point_cloud(key).set_enabled(self.layers[key] and self.available[key])
        if ps.has_surface_mesh("mesh") and self.obj is not None and self.obj.mesh is not None:
            # Polyscope's Python API has no quantity handles, so the active colouring is re-added
            mesh = self.obj.mesh
            m = ps.get_surface_mesh("mesh")
            m.set_enabled(self.layers["mesh"])
            m.remove_all_quantities()
            # Photos already contain the real light, and the heat map has to match its legend: both stay unlit
            m.set_material("clay" if self.look == "plain" else "flat")
            if self.look == "support":
                colors = heat_colors(mesh.support, SUPPORT_RANGE, [hex_rgb(c) for c in VIRIDIS])
                m.add_color_quantity("support", colors * relief(mesh)[:, None], enabled=True)
            elif self.look == "texture":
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

    def _aim(self, position: np.ndarray, target: np.ndarray, fly: bool = False) -> None:
        """Look at ``target`` and make it the pivot of every later turn and zoom, by mouse or command.

        Polyscope keeps this point, and panning moves it along with the view. ``look_at`` alone
        leaves it somewhere else on the line of sight, so it is set each time.
        """
        ps.look_at(position, target, fly_to=fly)
        ps.set_view_center_raw(target)

    def set_view(self, name: str, fly: bool = True) -> None:
        az, el = (math.radians(a) for a in VIEWS[name])
        d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        dist = self.radius / math.tan(math.radians(ps.get_vertical_fov_degrees() / 2)) * 1.45
        self._aim(self.center + dist * d, self.center, fly)
        self.active_view = name

    def _orbit(self, deg: float) -> None:
        pivot = ps.get_view_center()
        self._aim(orbit(self._camera(), pivot, deg), pivot)
        self.active_view = None

    def _dolly(self, log_factor: float) -> None:
        pivot = ps.get_view_center()
        self._aim(dolly(self._camera(), pivot, log_factor, self.radius), pivot)

    def apply(self, command: Command) -> None:
        if command is Command.ROTATE_LEFT:
            self.pending_yaw = min(self.pending_yaw + ROTATE_STEP_DEG, 120)  # see camera.orbit
        elif command is Command.ROTATE_RIGHT:
            self.pending_yaw = max(self.pending_yaw - ROTATE_STEP_DEG, -120)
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
        if self.studio is not None:
            self.studio.effects.play("shutter")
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
            self.banner.view_reset(time.perf_counter())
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
        if self.help_open and psim.IsKeyPressed(psim.ImGuiKey_Escape, False):
            self.help_open = False
        for n, (key, _) in enumerate(LAYERS):
            if psim.IsKeyPressed(getattr(psim, f"ImGuiKey_{n + 1}"), False):
                self.set_layer(key, not self.is_shown(key))

    # ---------------------------------------------------------------- frame
    def frame(self) -> None:
        if psim.IsKeyPressed(psim.ImGuiKey_M, False):
            self.studio.effects.toggle()
            self.studio.effects.play("on")
        surface = self.upload.poll()
        if self.upload.picked:
            self.studio.review(self.upload.picked)
            self.upload.picked = None
        if surface is not None:
            self.folders.append(surface)
            self.infos.append(load_info(surface))
            self.studio.link_model(len(self.infos) - 1, self.infos[-1])
            self.open_model(len(self.folders) - 1)
            self.studio.effects.play("finish")
            self.toast = ("Model saved and opened", time.perf_counter())
        now = time.perf_counter()
        dt, self.last_time = min(now - self.last_time, 0.1), now
        w, h = psim.GetIO().DisplaySize
        if self.home:
            self.bus.drain()
            self.studio.draw(self, T, _FONTS, w, h)
            if self.paced:
                moving = (
                    self.studio.opening.capture is not None
                    or self.studio.page == "team"
                    or (self.studio.page == "create" and not self.studio.demo.paused)
                    or self.upload.process is not None
                )
                self._pace(moving)
            return
        if psim.IsKeyPressed(psim.ImGuiKey_F, False):
            self.focus = not self.focus
        self._keyboard()
        events = self.bus.drain()
        for event in events:
            self.apply(event.command)
        self._hand_motion(dt)
        self._animate(dt)
        self._chosen_marker(w, h)
        if not self.focus:
            self._bearing(w)
            self._left_card()
        wide = w >= T.px(WIDE_WINDOW)
        if self.hand is not None and not self.focus:
            self._hand_card(T.margin + T.left_width + T.card_gap if wide else w - T.margin - T.left_width)
        if not self.focus and (self.hand is None or wide):
            bottom = self._quality_card(w)
            self._flags_card(w, bottom + T.card_gap)
        self._no_model(w, h, wide)
        self._toolbar(w, h)
        if self.home:
            return
        self._hand_banner(w, self._help_card(w, h))
        self._toast(w)
        if self.paced:
            self._pace(bool(events))

    def _is_active(self) -> bool:
        """True while the user does something or anything on screen moves."""
        io = psim.GetIO()
        # Comparing the camera also covers Polyscope's own mouse control and fly-to animations.
        view = (ps.get_camera_view_matrix().tobytes(), tuple(io.DisplaySize))
        moved, self.last_view = view != self.last_view, view
        return bool(
            moved
            or self.auto_rotate
            or self.pending_yaw
            or self.pending_zoom
            or self.toast is not None
            or self.hand is not None
            or any(io.MouseDelta)
            or io.MouseWheel
            or io.MouseWheelH
            or psim.IsAnyMouseDown()
            or any(psim.IsKeyDown(key) for key in ALL_KEYS)
        )

    def _pace(self, commands: bool) -> None:
        """Sleep out spare time: about 60 fps while active, about 25 when nothing happens."""
        active = self._is_active()
        now = time.perf_counter()
        if active or commands:
            self.last_active = now
        wait = frame_sleep(now, self.last_frame, self.last_active)
        if wait > 0:
            time.sleep(wait)
        self.last_frame = time.perf_counter()

    # ---------------------------------------------------------------- left card
    def _bearing(self, width: float) -> None:
        """Azimuth scale driven by the camera, including mouse and hand motion."""
        left = T.margin + T.left_width + T.card_gap
        if self.hand and width >= T.px(WIDE_WINDOW):
            left += T.left_width + T.card_gap
        room = min(width / 2 - left, width / 2 - T.margin - T.right_width - T.card_gap)
        if room < T.px(125) or self.toast is not None:
            return
        dx, dy, _ = self._camera() - np.asarray(ps.get_view_center())
        angle = math.degrees(math.atan2(dx, -dy)) % 360
        dl = psim.GetBackgroundDrawList()
        cx, y = width / 2, T.margin
        pitch = T.px(9)
        limit = int(min(room, T.px(320)) / pitch)
        for i in range(-limit, limit + 1):
            mark = math.floor(angle / 2) + i
            x = cx + (mark - angle / 2) * pitch
            h = T.px(14 if mark % 15 == 0 else 9 if mark % 5 == 0 else 5)
            dl.AddLine((x, y), (x, y + h), _u32(T.text_muted, 0.8 if mark % 5 == 0 else 0.36))
        dl.AddLine((cx, y - T.px(2)), (cx, y + T.px(16)), _u32(T.accent), T.px(2))
        label = f"AZ  {round(angle) % 360:03d}°"
        last = self.bus.last
        if last and last.command is not Command.NONE and time.time() - last.time < 1.5:
            detail = last.source if last.score is None else f"{last.score:.0%}"
            label = f"{last.command.label.upper()}   /   {detail}"
        tw, _ = _measure(label, size=T.size_caption)
        _draw_text(dl, (cx - tw / 2, y + T.px(21)), label, T.text_dim, size=T.size_caption)

    def _left_card(self) -> None:
        psim.SetNextWindowPos((T.margin, T.margin))
        psim.SetNextWindowSize((T.left_width, 0))
        psim.Begin("##left", PANEL_FLAGS)
        _title("SCENE  //  MODELS")

        psim.Dummy((0, T.px(2)))
        psim.PushStyleVar(psim.ImGuiStyleVar_ItemSpacing, (T.gap, T.px(2)))
        width = psim.GetContentRegionAvail()[0]
        rows = len(self.folders) * (T.row_object + T.px(2)) - T.px(2)
        room = max(self._cards_bottom() - T.margin - self.left_rest, 2 * T.row_object)
        scroll = rows > room  # a long list scrolls, so that the layers below stay on screen
        if scroll:
            psim.BeginChild("##object_rows", (width + T.px(12), room))  # scrollbar in the card's padding
        for i in range(len(self.folders)):
            clicked = self._object_row(i, self.infos[i], width)
            if i == self.index != self.listed_index:  # chosen with Tab, it may be out of sight
                if scroll:
                    psim.SetScrollHereY(0.5)
                self.listed_index = i
            if clicked and i != self.index:
                self.studio.effects.play("inspect")
                self.listed_index = i  # clicked, so already in sight
                self.select(i)
        if scroll:
            psim.EndChild()
        psim.PopStyleVar(1)
        psim.Dummy((0, T.px(2)))
        _divider()
        _title("LAYERS")
        psim.Dummy((0, T.px(2)))
        psim.PushStyleVar(psim.ImGuiStyleVar_ItemSpacing, (T.gap, 0.0))
        if any(self.available.values()):
            for key, label in SWITCHES:
                self._layer_row(key, label)
                if key == "mesh":
                    self._look_row()
        else:
            _wrapped("Nothing to show for this object.", T.text_muted, psim.GetContentRegionAvail()[0])
        psim.PopStyleVar(1)
        self.left_rest = psim.GetCursorPosY() + T.pad - (room if scroll else rows)
        psim.End()

    def _object_row(self, i: int, obj: ObjectView, width: float) -> bool:
        x, y = psim.GetCursorScreenPos()
        h = T.row_object
        clicked = psim.InvisibleButton(f"##obj{i}", (width, h))
        hovered = psim.IsItemHovered()
        selected = i == self.index
        dl = psim.GetWindowDrawList()
        if selected or hovered:
            fill = T.surface if selected else T.surface_hover
            dl.AddRectFilled((x, y), (x + width, y + h), _u32(fill))
        if selected:
            dl.AddRectFilled((x, y), (x + T.px(3), y + h), _u32(T.accent))
        color, _ = _status(obj.grade, obj.ok)
        dl.AddCircleFilled((x + width - T.px(10), y + h / 2), T.px(3), _u32(color))
        label = obj.name if T.light else obj.name.upper()
        dl.PushClipRect((x, y), (x + width - T.px(20), y + h), True)
        _draw_text(dl, (x + T.px(12), y + (h - T.size_body) / 2), label,
                   T.accent if selected else T.text_dim, bold=selected)
        dl.PopClipRect()
        if hovered:
            psim.SetMouseCursor(psim.ImGuiMouseCursor_Hand)
            psim.SetTooltip(f"{obj.name}  /  {obj.grade or obj.status}")
        return clicked

    def _layer_row(self, key: str, label: str) -> None:
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        h = T.row_layer
        enabled = self.available[key]
        clicked = psim.InvisibleButton(f"##layer_{key}", (width, h))
        hovered = psim.IsItemHovered()
        if clicked and enabled:
            self.studio.effects.play("off" if self.layers[key] else "on")
            self.set_layer(key, not self.layers[key])
        on = self.layers[key] and enabled
        dl = psim.GetWindowDrawList()
        if hovered and enabled:
            dl.AddRectFilled((x - T.px(4), y), (x + width, y + h), _u32(T.surface_hover, 0.7))
            psim.SetMouseCursor(psim.ImGuiMouseCursor_Hand)
        if hovered and not enabled:
            psim.SetTooltip("No flags" if key == "flags" else "Unavailable for this model")
        _indicator(dl, x, y + (h - T.px(15)) / 2, on, enabled)
        color = T.accent if on else T.text_dim if enabled else T.text_muted
        _draw_text(dl, (x + T.px(27), y + (h - T.size_body) / 2), label, color, bold=on)
        shortcut = LAYER_KEYS[key] if enabled else "—"
        _draw_text(dl, (x + width - T.px(14), y + (h - T.size_caption) / 2),
                   shortcut, T.text_muted, size=T.size_caption)

    def _look_row(self) -> None:
        """Segmented control for the mesh: photo, plain or heat map. Picking one also shows the mesh."""
        looks = [(key, label) for key, label in LOOKS if self.available[key]]
        if len(looks) < 2:
            return
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        h, seg = T.button_h, width / len(looks)
        dl = psim.GetWindowDrawList()
        dl.AddRectFilled((x, y), (x + width, y + h), _u32(T.surface), T.radius_frame)
        for i, (key, label) in enumerate(looks):
            sx = x + i * seg
            psim.SetCursorScreenPos((sx, y))
            if psim.InvisibleButton(f"##look_{key}", (seg, h)):
                self.studio.effects.play("select")
                self.set_layer(key, True)
            hovered, on = psim.IsItemHovered(), self.is_shown(key)
            if on:
                dl.AddRectFilled((sx, y), (sx + seg, y + h), _u32(T.accent_dim), T.radius_frame)
                dl.AddRect((sx, y), (sx + seg, y + h), _u32(T.accent), T.radius_frame, 0, 1.0)
            elif hovered:
                dl.AddRectFilled((sx, y), (sx + seg, y + h), _u32(T.surface_active), T.radius_frame)
            if hovered:
                psim.SetMouseCursor(psim.ImGuiMouseCursor_Hand)
            tw, th = _measure(label, bold=on, size=T.size_caption)
            color = T.accent if on else T.text if hovered else T.text_dim
            _draw_text(dl, (sx + (seg - tw) / 2, y + (h - th) / 2), label, color, bold=on, size=T.size_caption)
        psim.Dummy((width, T.gap))
        if self.is_shown("support"):
            self._support_legend()

    def _support_legend(self) -> None:
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        dl = psim.GetWindowDrawList()
        _, th = _measure("0", size=T.size_caption)
        _draw_text(dl, (x, y), "Nearest point distance", T.text_dim, size=T.size_caption)
        y += th + T.px(4)
        seg = width / (len(VIRIDIS) - 1)
        for i in range(len(VIRIDIS) - 1):
            a, b = _u32(VIRIDIS[i]), _u32(VIRIDIS[i + 1])
            dl.AddRectFilledMultiColor((x + i * seg, y), (x + (i + 1) * seg, y + T.gap), a, b, b, a)
        y += T.gap + T.px(4)
        _draw_text(dl, (x, y), "0", T.text_muted, size=T.size_caption)
        label = f"{SUPPORT_RANGE:g}+ spacings away"
        tw, _ = _measure(label, size=T.size_caption)
        _draw_text(dl, (x + width - tw, y), label, T.text_muted, size=T.size_caption)
        psim.Dummy((width, 2 * th + 2 * T.gap + T.px(8)))

    # ---------------------------------------------------------------- no model
    def _no_model(self, screen_w: float, screen_h: float, wide: bool) -> None:
        """Say why there is no model, in the space between the cards. Points, if any, stay in view."""
        obj = self.obj
        if obj is None or obj.mesh is not None:
            return
        left = T.margin + T.left_width
        right = screen_w - T.margin - (T.right_width if self.hand is None or wide else T.left_width)
        if self.hand is not None and wide:
            left += T.card_gap + T.left_width
        if obj.cleaned is None and obj.raw is None:
            y, pivot = screen_h / 2, 0.5
        else:  # just above the toolbar
            y, pivot = screen_h - T.margin - T.button_h - 2 * T.gap - T.card_gap, 1.0
        title, reason, step = no_model_message(obj)
        lines = [(title, T.text, T.size_value), (reason, T.text_dim, T.size_body), (step, T.text_dim, T.size_body)]
        room = right - left - 2 * T.card_gap - 2 * T.pad
        width = min(room, max(_measure(s, bold=i == 0, size=size)[0] for i, (s, _, size) in enumerate(lines)))
        psim.SetNextWindowPos(((left + right) / 2, y), psim.ImGuiCond_Always, (0.5, pivot))
        psim.SetNextWindowSize((width + 2 * T.pad, 0))
        psim.Begin("##no_model", PANEL_FLAGS | psim.ImGuiWindowFlags_NoInputs)
        for i, (text, color, size) in enumerate(lines):
            tw, _ = _measure(text, bold=i == 0, size=size)
            if tw > width:
                _wrapped(text, color, width, size=size)
                continue
            x, top = psim.GetCursorScreenPos()
            _draw_text(psim.GetWindowDrawList(), (x + (width - tw) / 2, top), text, color, bold=i == 0, size=size)
            psim.Dummy((width, _measure(text, size=size)[1]))
        psim.End()

    # ---------------------------------------------------------------- camera card
    def _hand_card(self, left: float) -> None:
        psim.SetNextWindowPos((left, T.margin))
        psim.SetNextWindowSize((T.left_width, 0))
        psim.Begin("##hand", PANEL_FLAGS)
        width = psim.GetContentRegionAvail()[0]
        snap, error = self.hand.snapshot, self.hand.error
        _title("GESTURES")
        if error:
            _wrapped(error, T.danger, width)
            if psim.Button("Try again", (width, T.button_h)):
                self.set_hand_control(True)
        else:
            stale = snap is not None and is_stale(snap)
            message = hand_message(snap, self.hand_command, stale)
            if snap is not None:
                self._camera_status(stale)
                self._hand_preview(snap, width, stale)
            self._hand_state(snap, message, width, stale)
            if snap is not None:
                self._hand_numbers(snap, width, stale)
            _divider()
            self._pose_guide(None if snap is None or stale else snap.pose, message, width)
        psim.End()

    def _camera_status(self, stale: bool) -> None:
        live = isinstance(self.hand.source, int)
        x, y = psim.GetCursorScreenPos()
        y -= T.size_body + T.gap
        dl = psim.GetWindowDrawList()
        color = T.warn if stale else T.good if live else T.accent
        text = "PAUSED" if stale else "LIVE" if live else "REPLAY"
        tw, _ = _measure(text, size=T.size_caption)
        x += psim.GetContentRegionAvail()[0] - tw
        dl.AddCircleFilled((x - T.px(10), y + T.size_caption / 2), T.px(3), _u32(color))
        _draw_text(dl, (x, y), text, color, size=T.size_caption)

    def _hand_preview(self, snap, width: float, stale: bool) -> None:
        if self.preview is None:
            self.preview = Texture()
        if snap.number != self.preview_number:
            self.preview.update(snap.preview)
            self.preview_number = snap.number
        x, y = psim.GetCursorScreenPos()
        ph, pw = snap.preview.shape[:2]
        h = min(width * ph / pw, T.px(PREVIEW_HEIGHT))
        w = h * pw / ph
        dl = psim.GetWindowDrawList()
        if w < width:
            dl.AddRectFilled((x, y), (x + width, y + h), _u32(T.viewport), T.radius_frame)
        x0 = x + (width - w) / 2
        tint = psim.GetColorU32((1.0, 1.0, 1.0, 0.4 if stale else 1.0))  # a frozen picture is dimmed
        ref = psim.ImTextureRef(self.preview.id)
        dl.AddImageRounded(ref, (x0, y), (x0 + w, y + h), (0.0, 0.0), (1.0, 1.0), tint, T.radius_frame)
        if snap.landmarks is not None and not stale:
            pts = [(x0 + float(u) * w, y + float(v) * h) for u, v in snap.landmarks]
            line = _u32(T.good if self.hand_command is not Command.NONE else T.accent)
            dl.PushClipRect((x, y), (x + width, y + h), True)  # landmarks can lie outside the picture
            for chain in SKELETON:
                for a, b in pairwise(chain):
                    dl.AddLine(pts[a], pts[b], line, T.px(2))
            for p in pts:
                dl.AddCircleFilled(p, 2.5 * T.scale, _u32(T.text))
            dl.PopClipRect()
        psim.Dummy((width, h))

    def _hand_state(self, snap, message: HandMessage, width: float, stale: bool) -> None:
        """What the hand is doing, and how far the hold has been confirmed."""
        color = _tone(message.tone)
        x, y = psim.GetCursorScreenPos()
        dl = psim.GetWindowDrawList()
        bar_y, bar_h = y + T.size_body + T.px(6), T.px(3)
        _draw_text(dl, (x, y), message.title, color, bold=True)
        if snap is not None and snap.pose in POSES and not stale:
            match = f"{100 * snap.score:.0f}%"
            mw, _ = _measure(match, size=T.size_caption)
            if _measure(message.title, bold=True)[0] + mw + T.gap <= width:
                _draw_text(dl, (x + width - mw, y), match, T.text_muted, size=T.size_caption)
        dl.AddRectFilled((x, bar_y), (x + width, bar_y + bar_h), _u32(T.border), T.px(2))
        if message.progress > 0:
            dl.AddRectFilled((x, bar_y), (x + width * message.progress, bar_y + bar_h), _u32(color), T.px(2))
        psim.Dummy((width, bar_y + bar_h + T.px(4) - y))

    def _hand_numbers(self, snap, width: float, stale: bool) -> None:
        cells = [
            ("Response", "—" if snap.response_ms is None else f"{snap.response_ms:.0f} ms"),
            ("Camera", "—" if stale else f"{snap.fps:.0f} fps"),
            ("Inference", f"{snap.inference_ms:.0f} ms"),
            ("Palm", "—" if snap.palm_px is None or stale else f"{snap.palm_px:.0f} px"),
        ]
        x, y = psim.GetCursorScreenPos()
        dl = psim.GetWindowDrawList()
        pitch = T.size_caption + T.px(4)
        split = width - T.px(106)
        for i, (label, value) in enumerate(cells):
            cx, right = (x + split, x + width) if i % 2 else (x, x + split - T.px(12))
            cy = y + (i // 2) * pitch
            _draw_text(dl, (cx, cy), label, T.text_muted, size=T.px(13))
            vw, _ = _measure(value, bold=True, size=T.size_caption)
            _draw_text(dl, (right - vw, cy), value, T.text, bold=True, size=T.size_caption)
        psim.Dummy((width, pitch + T.size_caption))

    def _pose_guide(self, pose: str | None, message: HandMessage, width: float) -> None:
        """The five poses and what they do. The pose being shown takes the colour of the message."""
        x, y = psim.GetCursorScreenPos()
        dl = psim.GetWindowDrawList()
        icon, row = T.px(ICON_SIZE), T.px(ICON_SIZE + 5)
        for i, (key, (_, action)) in enumerate(POSES.items()):
            on = key == pose
            color = _tone(message.tone) if on else T.text
            top = y + i * row
            _pose_icon(dl, x, top, icon, ICONS[key], color if on else T.text_dim)
            tx, ty = x + icon + T.px(14), top + (icon - T.size_body) / 2
            _draw_text(dl, (tx, ty), action, color, bold=on)
        psim.Dummy((width, len(POSES) * row - T.px(4)))

    # ---------------------------------------------------------------- right cards
    def _metric(self, label: str, value: str, color: str | None = None) -> None:
        x, y = psim.GetCursorScreenPos()
        width = psim.GetContentRegionAvail()[0]
        width = min(width, T.right_width - 2 * T.pad)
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
        _draw_text(dl, (x, y), "QUALITY", T.text, bold=True)
        fg, _ = _status(obj.grade, obj.ok)
        badge = (obj.grade or "—").upper() if obj.ok else "FAILED"
        bw, _ = _measure(badge, bold=True, size=T.size_caption)
        _badge(dl, x + width - bw - 2 * T.px(BADGE_PAD), y - T.px(1), badge, fg)
        if obj.ok:
            tw, _ = _measure("QUALITY", bold=True)
            if self._details_toggle(x + tw + T.px(12), y):
                self.show_metrics = not self.show_metrics
            psim.SetCursorScreenPos((x, y))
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
            metrics = self._metrics(obj.quality)
            artifacts = obj.result.get("artifacts") or []
            if self.show_metrics:
                # Keep one flag row usable even with a long report on a small display.
                reserve = self._flags_header_height() + self._flag_rows_height(self.flag_groups[:1], width)
                room = self._cards_bottom() - psim.GetCursorScreenPos()[1] - T.pad - T.card_gap - reserve
                needed = len(metrics) * T.row_metric
                if artifacts:
                    needed += T.px(10) + 2 * T.gap
                    needed += sum(T.gap + _measure(f"• {a}", size=T.size_caption, wrap=width)[1] for a in artifacts)
                scroll = needed > room
                if scroll:
                    psim.BeginChild("##metrics", (width + T.px(10), max(room, 2 * T.row_metric)))
                for metric in metrics:
                    self._metric(*metric)
                if artifacts:
                    psim.Dummy((0, T.px(2)))
                    _divider()
                    for a in artifacts:
                        _wrapped(f"• {a}", T.warn, width)
                if scroll:
                    psim.EndChild()
            else:
                for metric in metrics:
                    if metric[0] in ("Triangles", "Watertight"):
                        self._metric(*metric)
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
        dl.AddRectFilled((x, y), (x + w, y + h), _u32(T.surface_hover if hovered else T.surface), T.radius_frame)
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
        _draw_text(dl, (x, y), "FLAGS", T.text, bold=True)
        count = str(len(obj.flags))
        cw, _ = _measure(count, size=T.size_caption)
        _draw_text(dl, (x + width - cw, y + T.px(1)), count, T.text_muted, size=T.size_caption)
        psim.Dummy((width, T.size_body + T.px(2)))
        if not obj.flags:
            _wrapped("No flagged regions", T.text_muted, width)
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
        """Reserve the longest description in the expanded view."""
        if not self.show_metrics:
            return T.row_flag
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
        bw, _ = _badge(dl, x + pad, y + pad - T.px(1), target, color)
        title_x = x + pad + bw + T.px(8)
        if self.show_metrics and len(group) > 1:
            places = f"{kind}, {len(group)} places"
            if title_x + _measure(places, bold=True)[0] <= bx:
                kind = places
        _draw_text(dl, (title_x, y + pad), kind, T.text, bold=True)
        if hovered:
            psim.SetMouseCursor(psim.ImGuiMouseCursor_Hand)
            if len(group) == 1:
                hint = "Locate"
                hw, _ = _measure(hint, size=T.size_caption)
                _draw_text(dl, (x + width - hw - pad, y + pad + T.px(1)), hint, T.accent, size=T.size_caption)
        message_y = y + pad + T.size_body + T.px(6)
        text = T.text if selected else T.text_dim
        if self.show_metrics:
            _draw_text(dl, (x + pad, message_y), message, text, size=T.size_caption, wrap=width - 2 * pad)
        elif hovered:
            psim.SetTooltip(message)
        dl.ChannelsSetCurrent(0)
        fill = T.accent_dim if selected else (T.surface_hover if hovered else T.panel)
        dl.AddRectFilled((x, y), (x + width, y + h), _u32(fill), T.radius_frame)
        if selected:
            dl.AddRect((x, y), (x + width, y + h), _u32(T.accent), T.radius_frame, 0, T.px(1))
        dl.ChannelsMerge()
        if step:
            self.flag_places[n] = (place + step) % len(group)
        if step or clicked:
            self.studio.effects.play("turn")
            self._look_at_flag(group[self.flag_places[n]])

    def _step_button(self, name: str, x: float, y: float, size: float, direction: int) -> bool:
        """A small "<" or ">" button."""
        psim.SetCursorScreenPos((x, y))
        clicked = psim.InvisibleButton(name, (size, size))
        hovered = psim.IsItemHovered()
        dl = psim.GetWindowDrawList()
        if hovered:
            dl.AddRectFilled((x, y), (x + size, y + size), _u32(T.surface_active), T.radius_frame)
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
        self._aim(c + direction * 1.6 * self.radius, self.center, fly=True)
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
        back = self._tool_button("Studio", sound="back")
        self._tool_separator()
        for i, name in enumerate(VIEWS):
            if i:
                psim.SameLine()
            if self._tool_button(name, active=self.active_view == name, sound="turn"):
                self.auto_rotate = False
                self.set_view(name)
        self._tool_separator()
        if self._tool_button("Reset", sound="navigate"):
            self.apply(Command.RESET)
        psim.SameLine()
        if self._tool_button("Auto", active=self.auto_rotate):
            self.auto_rotate = not self.auto_rotate
        psim.SameLine()
        if self._tool_button("Hand", active=self.hand is not None):
            self.set_hand_control(self.hand is None)
        self._tool_separator()
        if self._tool_button("Screenshot", sound=None):
            self.screenshot()
        psim.SameLine()
        if self._tool_button("Focus", active=self.focus):
            self.focus = not self.focus
        psim.SameLine()
        if self._tool_button("?", active=self.help_open):
            self.help_open = not self.help_open
        self.help_hovered = psim.IsItemHovered()
        psim.End()
        psim.PopStyleVar(2)
        if back:
            self.go_home()

    def _tool_separator(self) -> None:
        psim.SameLine(0, T.px(8))
        x, y = psim.GetCursorScreenPos()
        psim.GetWindowDrawList().AddLine((x, y + T.px(8)), (x, y + T.button_h - T.px(8)), _u32(T.border), T.px(1))
        psim.Dummy((T.px(1), T.button_h))
        psim.SameLine(0, T.px(8))

    def _tool_button(self, label: str, *, active: bool = False, sound: str | None = "toggle") -> bool:
        label = label if T.light else label.upper()
        tw, th = _measure(label, size=T.size_caption)
        w, h = tw + 2 * T.px(11), T.button_h
        x, y = psim.GetCursorScreenPos()
        clicked = psim.InvisibleButton(f"##tb_{label}", (w, h))
        if clicked and sound:
            if sound == "toggle":
                sound = "off" if active else "on"
            self.studio.effects.play(sound)
        hovered = psim.IsItemHovered()
        dl = psim.GetWindowDrawList()
        if hovered:
            psim.SetMouseCursor(psim.ImGuiMouseCursor_Hand)
        if active or hovered:
            fill = T.accent_dim if active else T.surface_hover
            dl.AddRectFilled((x, y), (x + w, y + h), _u32(fill), T.radius_frame)
        border = T.accent if active else T.text_muted if hovered else T.border
        dl.AddRect((x, y), (x + w, y + h), _u32(border), T.radius_frame)
        color = T.accent if active else T.text if hovered else T.text_dim
        _draw_text(dl, (x + (w - tw) / 2, y + (h - th) / 2), label, color, size=T.size_caption)
        return clicked

    # ---------------------------------------------------------------- above the toolbar
    def _place_above(self, screen_w: float, bottom: float, width: float, height: float) -> None:
        """Place the next window: centred on the screen, but between the side cards."""
        left, right = T.margin + T.left_width, screen_w - T.margin
        if self.hand is None:
            right -= T.right_width
        elif screen_w >= T.px(WIDE_WINDOW):
            left += T.card_gap + T.left_width
            right -= T.right_width
        else:
            right -= T.left_width
        left, right = left + T.card_gap, right - T.card_gap
        width = min(width, right - left)
        x = min(max((screen_w - width) / 2, left), right - width)
        psim.SetNextWindowPos((round(x), bottom - height))
        psim.SetNextWindowSize((width, height))

    def _help_card(self, screen_w: float, screen_h: float) -> float:
        """Keyboard and mouse shortcuts. Returns the bottom edge left for the banner."""
        bottom = screen_h - T.margin - T.button_h - 2 * T.px(8) - T.card_gap
        if not self.help_open:
            return bottom
        row, head = T.size_body + T.px(6), T.size_body + T.px(10)
        height = 2 * T.pad + head + len(SHORTCUTS) * row - T.px(6)
        self._place_above(screen_w, bottom, T.px(264), height)
        psim.Begin("##help", PANEL_FLAGS)
        x, y = psim.GetCursorScreenPos()
        dl = psim.GetWindowDrawList()
        _draw_text(dl, (x, y), "Shortcuts", T.text, bold=True)
        for i, (keys, action) in enumerate(SHORTCUTS):
            ty = y + head + i * row
            _draw_text(dl, (x, ty), keys, T.text)
            _draw_text(dl, (x + T.px(112), ty), action, T.text_dim)
        inside = psim.IsWindowHovered() or self.help_hovered  # the button closes it by itself
        psim.End()
        if not inside and (psim.IsMouseClicked(0) or psim.IsMouseClicked(1)):
            self.help_open = False
        return bottom - height - T.card_gap

    def _hand_banner(self, screen_w: float, bottom: float) -> None:
        """What the hand is doing, readable from 1-2 m. Follows ``hand_command``, i.e. the real motion."""
        if self.hand is None:
            self.banner.clear()
            return
        now, snap, message = time.perf_counter(), self.hand.snapshot, None
        if snap is not None and snap.landmarks is not None and not self.hand.error:
            message = hand_message(snap, self.hand_command, is_stale(snap, now))
        banner = self.banner.update(message, self.hand_command is not Command.NONE, now)
        if banner is None:
            return
        size, bar_h, pad = T.px(34), T.px(6), T.px(20)
        widest = max(_measure(s, bold=True, size=size)[0] for s in (BANNER_WIDEST, banner.title))
        height = T.px(8) + size + T.px(10) + bar_h + T.px(14)
        self._place_above(screen_w, bottom, widest + 2 * pad, height)
        psim.PushStyleVar(psim.ImGuiStyleVar_Alpha, banner.alpha)
        psim.Begin("##banner", PANEL_FLAGS | psim.ImGuiWindowFlags_NoInputs)
        x, y = psim.GetWindowPos()
        width = psim.GetWindowSize()[0]
        inner = width - 2 * pad
        dl = psim.GetWindowDrawList()
        color = {"good": T.good, "warn": T.warn}.get(banner.tone, T.text_dim)
        tw, _ = _measure(banner.title, bold=True, size=size)
        if tw > inner:  # a very narrow window
            size = math.floor(size * inner / tw)
            tw, _ = _measure(banner.title, bold=True, size=size)
        _draw_text(dl, (x + (width - tw) / 2, y + T.px(8)), banner.title, color, bold=True, size=size)
        bar_y = y + height - T.px(14) - bar_h
        dl.AddRectFilled((x + pad, bar_y), (x + pad + inner, bar_y + bar_h), _u32(T.border), T.px(3))
        if banner.progress > 0:
            done = inner * min(1.0, banner.progress)
            dl.AddRectFilled((x + pad, bar_y), (x + pad + done, bar_y + bar_h), _u32(color), T.px(3))
        psim.End()
        psim.PopStyleVar(1)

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
        # Polyscope's frame limiter spins a full core until the next frame; waiting for the screen does not.
        ps.set_max_fps(-1)
        ps.set_enable_vsync(True)
        self.paced = True
        try:
            ps.show()
        finally:
            self.paced = False
            self.studio.effects.stop()
            self.studio.opening.close()
            self.upload.close()
            self.set_hand_control(False)  # release the camera

    def render_to(self, path: Path, frames: int = 30, include_ui: bool = True) -> None:
        """Draw a few frames then save a screenshot (used for docs and smoke tests)."""
        for _ in range(frames):
            ps.frame_tick()
        path.parent.mkdir(parents=True, exist_ok=True)
        ps.screenshot(str(path), transparent_bg=False, include_UI=include_ui)
