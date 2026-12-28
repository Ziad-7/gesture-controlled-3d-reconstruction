"""Lightweight two-dimensional studio screens drawn in the existing GL context."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import time

import numpy as np
import polyscope.imgui as ui

from .build_demo import BuildDemo
from .gl_texture import Texture
from .opening import Opening
from .orbit_demo import OrbitDemo, ease
from .sounds import Effects
from .team import TeamGallery
from .theme import THEMES, hex_rgba


@dataclass(frozen=True)
class Sample:
    title: str
    files: tuple[Path, ...]
    model: str


def samples():
    sources = [
        ("Figurine", Path("data/objects/figurine"), "figurine"),
        ("Shoes", Path("data/objects/shoes"), "shoes"),
    ]
    sources.extend(
        (f"Scan {p.name[4:]}", p / "image", p.name) for p in sorted(Path("data/dtu").glob("scan*"))
    )
    for title, folder, model in sources:
        if folder.is_dir():
            files = tuple(
                sorted(
                    p
                    for p in folder.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file()
                )
            )
            if len(files) >= 2:
                yield Sample(title, files, model)


def thumbnail(path):
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as image:
            if path.name == "turntable.png" and image.width > 3 * image.height:
                # The report is a four-view contact sheet. Frame one view, without its caption.
                tile = image.crop((0, 30, image.width // 4 - 4, image.height)).convert("RGB")
                y, x = np.nonzero(np.min(np.asarray(tile), axis=2) < 224)
                if len(x):
                    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
                    side = max(np.ptp(x), np.ptp(y)) * 0.66
                    tile = tile.crop((cx - side, cy - side, cx + side, cy + side))
                return np.asarray(ImageOps.pad(tile, (640, 384), color="white"))
            image.draft("RGB", (620, 360))
            return np.asarray(ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (640, 384)))
    except (OSError, ValueError, Image.DecompressionBombError):
        return np.full((384, 640, 3), [25, 40, 54], np.uint8)


def stage_progress(status):
    """Return current step and real subtask fraction, if the worker reports a count."""
    stage = re.match(r"([1-4])/4\s+", status)
    count = re.search(r"(\d+)/(\d+)$", status)
    return (
        int(stage[1]) if stage else 0,
        min(1.0, int(count[1]) / int(count[2])) if count and int(count[2]) else None,
    )


class Studio:
    def __init__(self, infos=()):
        self.samples = list(samples())
        self.models = {}
        # Saved imports arrive newest first. A successful new job supersedes them.
        for index in reversed(range(len(infos))):
            self.link_model(index, infos[index])
        self.page = "create"
        self.selection = []
        self.excluded = set()
        self.selection_name = ""
        self.tile_page = 0
        self.opening = Opening()
        self.effects = Effects()
        self.fade_started = None
        self.demo = OrbitDemo()
        self.build_demo = BuildDemo()
        self.team = TeamGallery()
        self.slots = {}

    def link_model(self, index, obj):
        if not obj.ok:
            return
        key = obj.name.casefold()
        if obj.folder.name == "surface":
            try:
                key = (obj.folder.parent / "sample.txt").read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                # Earlier imports kept only the folder label, time and photo count.
                if re.fullmatch(r"shoes [0-9]{2}-[0-9]{2}", key) and obj.result.get("views_total") == 50:
                    key = "shoes"
            except (OSError, UnicodeError):
                return
        if any(sample.model == key for sample in self.samples):
            if any((obj.folder / ("mesh." + ext)).is_file() for ext in ("ply", "glb", "obj")):
                self.models[key] = index

    def show(self, page):
        if self.page == "team" and page != "team":
            self.team.leave()
        self.fade_started = None
        self.page = page
        self.tile_page = 0

    def review(self, paths, name=""):
        self.selection = list(dict.fromkeys(paths))
        self.excluded.clear()
        self.selection_name = name
        self.show("review")

    def pt(self, x, y):
        return (self.ox + x * self.s, self.oy + y * self.s)

    @staticmethod
    def ink(color, alpha=1.0):
        return ui.GetColorU32(hex_rgba(color, alpha))

    def text(self, x, y, text, size=17, color=None, bold=False, center=False, wrap=0):
        font = self.fonts[("Folio" if self.light else "Caliper") if bold else ("regular" if self.light else "mono")]
        width = wrap * self.s
        if center:
            x -= font.CalcTextSizeA(size * self.s, 1e6, 0.0, text)[0] / (2 * self.s)
        self.dl.AddText(font, size * self.s, self.pt(x, y), self.ink(color or self.t.text), text, width)

    def box(self, x, y, w, h, color, radius=12, border=None):
        p, q = self.pt(x, y), self.pt(x + w, y + h)
        self.dl.AddRectFilled(p, q, self.ink(color), min(radius, 3) * self.s)
        if border:
            self.dl.AddRect(p, q, self.ink(border), min(radius, 3) * self.s)

    def line(self, x, y, a, b, color, width=1, alpha=1.0):
        self.dl.AddLine(self.pt(x, y), self.pt(a, b), self.ink(color, alpha), width * self.s)

    def hit(self, key, x, y, w, h, *, sound="select"):
        ui.SetCursorScreenPos(self.pt(x, y))
        clicked = ui.InvisibleButton("##studio_" + key, (w * self.s, h * self.s))
        hovered = ui.IsItemHovered()
        if hovered:
            ui.SetMouseCursor(ui.ImGuiMouseCursor_Hand)
        if clicked and sound:
            self.effects.play(sound)
        return clicked, hovered

    def button(self, label, x, y, w, primary=False, height=46, *, sound="select"):
        click, hover = self.hit(label, x, y, w, height, sound=sound)
        t = self.t
        fill = (
            (t.accent_hover if hover else t.accent) if primary else (t.surface_hover if hover else t.surface)
        )
        self.box(x, y, w, height, fill, 11, None if primary else t.border)
        self.text(x + w / 2, y + (height - 19) / 2, label, 18, t.accent_on if primary else t.text, True, True)
        return click

    def arrow(self, x, y):
        self.line(x, y + 12, x + 12, y, self.t.accent, 1.8)
        self.line(x + 1, y, x + 12, y, self.t.accent, 1.8)
        self.line(x + 12, y, x + 12, y + 11, self.t.accent, 1.8)

    def photo(self, slot, path, x, y, w, h):
        if slot not in self.slots or self.slots[slot][0] != path:
            texture = self.slots[slot][1] if slot in self.slots else Texture()
            texture.update(thumbnail(path))
            self.slots[slot] = (path, texture)
        # Crop the cached preview around its centre without stretching.
        aspect = w / h / (640 / 384)
        u, v = 0.5 * min(1, aspect), 0.5 * min(1, 1 / aspect)
        self.dl.AddImageRounded(
            ui.ImTextureRef(self.slots[slot][1].id),
            self.pt(x, y),
            self.pt(x + w, y + h),
            (0.5 - u, 0.5 - v),
            (0.5 + u, 0.5 + v),
            self.ink("#FFFFFF"),
            4 * self.s,
        )

    def brand(self):
        t = self.t
        if self.light:
            self.text(0, 8, "Orbit", 56, bold=True)
            self.text(157, 36, "3D Studio", 18, t.text_dim)
            return
        for y in [41, 35, 29]:
            for a, b, c, d in [(0, 8, 15, 0), (15, 0, 30, 8), (30, 8, 15, 16), (15, 16, 0, 8)]:
                self.line(2 + a, y + b, 2 + c, y + d, t.accent, 2.1)
        self.text(44, 25, "Orbit", 29, bold=True)
        self.text(116, 34, "3D STUDIO", 13, t.text_muted, True)

    def header(self, viewer):
        t = self.t
        self.brand()
        home, hover = self.hit("home", 0, 18, 192, 50, sound="back")
        if hover:
            ui.SetTooltip("Main menu")
        if home:
            self.show("create")
            viewer.upload.error = ""
        for i, page in enumerate(("create", "library", "team")):
            x = 332 + i * 141
            label = page.title() if self.light else f"0{i+1}  {page.upper()}"
            click, hover = self.hit(page, x, 22, 136, 42, sound=None)
            active = page == self.page or (page == "create" and self.page == "review")
            color = t.accent if active or hover else t.text_dim
            self.text(x + 68, 32, label, 21 if self.light else 17, color, self.light, True)
            if click:
                if page != self.page and page != "team":
                    self.effects.play("back" if page == "create" else "navigate")
                self.show(page)
                viewer.upload.error = ""
        self.theme_switch()
        self.line(0, 84, 1080, 84, t.text if self.light else t.border)

    def theme_switch(self):
        t = self.t
        clicked, hover = self.hit("themes", 888, 22, 192, 42, sound="on")
        self.box(888, 22, 192, 42, t.surface_hover if hover else t.panel, 3, t.border)
        self.box(903, 37, 12, 12, t.accent, 1)
        self.text(929, 33, t.name, 19, t.text, True)
        self.line(1050, 40, 1056, 46, t.text_dim, 1.5)
        self.line(1056, 46, 1062, 40, t.text_dim, 1.5)
        if clicked:
            ui.OpenPopup("studio_themes")
        ui.SetNextWindowPos(self.pt(858, 70))
        ui.SetNextWindowSize((222 * self.s, (12 + 46 * len(THEMES)) * self.s))
        if ui.BeginPopup("studio_themes"):
            parent = self.dl
            self.dl = ui.GetWindowDrawList()
            for i, theme in enumerate(THEMES.values()):
                y = 76 + 46 * i
                click, hover = self.hit(theme.name, 864, y, 210, 46, sound="select")
                active = theme.name == t.name
                if active or hover:
                    self.box(864, y, 210, 46, t.accent_dim if active else t.surface_hover)
                self.box(876, y + 11, 34, 24, theme.viewport, 2, t.border)
                self.box(883, y + 18, 10, 10, theme.accent, 1)
                self.box(896, y + 18, 7, 10, theme.text, 1)
                self.text(923, y + 13, theme.name, 18, t.accent if active else t.text, True)
                if active:
                    self.line(1044, y + 23, 1049, y + 28, t.accent, 2)
                    self.line(1049, y + 28, 1059, y + 17, t.accent, 2)
                if click:
                    self.requested_theme = theme.name
                    ui.CloseCurrentPopup()
            self.dl = parent
            ui.EndPopup()

    def create(self, v):
        t = self.t
        if self.light:
            self.text(0, 131, "P H O T O G R A M M E T R Y", 15, t.accent)
            self.text(0, 178, "From photos", 75, bold=True)
            self.text(0, 249, "to form.", 75, bold=True)
            self.text(0, 347, "Photograph the object from overlapping angles.", 21, t.text_dim)
            self.line(530, 114, 530, 475, t.border)
            y = 412
        else:
            self.text(0, 133, "[ 01 ]   RECONSTRUCTION", 17, t.accent)
            self.text(0, 184, "Photos to 3D", 77, bold=True)
            self.text(
                0,
                285,
                "Move around a still object. Keep each\nview overlapping the previous one.",
                19,
                t.text_dim,
            )
            self.box(505, 111, 575, 369, t.panel, 2)
            for x in range(523, 1080, 27):
                for row in range(129, 472, 27):
                    self.box(x, row, 1.5, 1.5, t.border, 0)
            for x, dx in [(505, 15), (1079, -15)]:
                for row, dy in [(111, 15), (480, -15)]:
                    self.line(x, row, x + dx, row, t.text_dim)
                    self.line(x, row, x, row + dy, t.text_dim)
            y = 380
        self.demo.panel(self)
        if self.button("Upload photos     +", 0, y, 224, True, 54):
            v.start_import()
        self.text(250, y + 18, "JPG  /  PNG", 16, t.text_muted)
        self.line(0, 507, 1080, 507, t.text if self.light else t.border)
        if self.light:
            self.text(0, 524, "Sample collection", 26, bold=True)
        else:
            self.text(0, 527, "[ 02 ]   SAMPLE SETS", 17, t.text_dim)
        self.pager(len(self.samples), 3, 902, 516)
        for i, item in enumerate(self.samples[self.tile_page * 3 : self.tile_page * 3 + 3]):
            x = 367 * i
            index = self.models.get(item.model)
            can_rebuild = item.model == "shoes" and index is not None
            clicked, hover = self.hit(
                item.title, x, 570, 346, 124 if can_rebuild else 173,
                sound="inspect" if index is not None else "navigate",
            )
            fraction = {"Shoes": 0.55, "Figurine": 0.11}.get(item.title, 0.66)
            self.photo(i, item.files[round((len(item.files) - 1) * fraction)], x, 573, 346, 119)
            prefix = "" if self.light else f"{self.tile_page*3+i+1:02}   "
            self.text(x, 705, prefix + item.title, 23, t.accent if hover else t.text, True)
            if can_rebuild:
                review, over = self.hit("review_shoes", x + 114, 695, 112, 48, sound="navigate")
                open_saved, on_open = self.hit("open_shoes", x + 226, 695, 120, 48, sound="inspect")
                title_click, _ = self.hit("shoes_title", x, 695, 114, 48, sound="inspect")
                self.text(x + 170, 710, "Review", 16, t.accent if over else t.text_dim, center=True)
                self.text(x + 286, 709, "Open model", 17, t.accent_hover if on_open else t.accent, True, True)
                if review:
                    self.review(item.files, item.title)
                clicked = clicked or open_saved or title_click
            else:
                action = "Open model" if index is not None else "Review photos"
                self.text(x + 282, 709, action if hover else f"{len(item.files)} photos",
                          16, t.accent if hover else t.text_dim, center=True)
            if clicked:
                if index is not None:
                    v.open_model(index)
                else:
                    self.review(item.files, item.title)
        if not self.samples:
            self.text(
                0, 582, "No sample photos found. Open the library to explore finished models.", 19, t.text_dim
            )

    def pager(self, count, per_page, x, y):
        if count <= per_page:
            return
        pages = math.ceil(count / per_page)
        self.tile_page %= pages
        if self.button("‹", x, y, 42, height=38, sound="turn"):
            self.tile_page = (self.tile_page - 1) % pages
        self.text(x + 88, y + 9, f"{self.tile_page+1} / {pages}", 17, self.t.text_dim, center=True)
        if self.button("›", x + 133, y, 42, height=38, sound="turn"):
            self.tile_page = (self.tile_page + 1) % pages

    def library(self, v):
        t = self.t
        self.text(0, 123, "Model library", 38, bold=True)
        self.text(0, 180, "Saved on this computer   /   " + str(len(v.infos)) + " models", 18, t.text_dim)
        self.pager(len(v.infos), 8, 680, 138)
        if self.button("Upload photos", 884, 132, 196, True):
            v.start_import()
        for k, obj in enumerate(v.infos[self.tile_page * 8 : self.tile_page * 8 + 8]):
            x, y = 550 * (k % 2), 238 + 124 * (k // 2)
            click, hover = self.hit(str(k), x, y, 530, 108, sound="inspect")
            self.box(
                x, y, 530, 108, t.surface_hover if hover else t.panel, 16, t.accent if hover else t.border
            )
            image = obj.folder / "turntable.png"
            if image.exists():
                self.photo(k, image, x + 10, y + 10, 110, 88)
            self.text(x + 142, y + 22, obj.name[:1].upper() + obj.name[1:], 22, bold=True)
            faces = obj.quality.get("triangles", 0)
            self.text(x + 142, y + 58, f"{faces:,} triangles  ·  {obj.grade or obj.status}", 17, t.text_dim)
            self.arrow(x + 477, y + 47)
            if click:
                v.open_model(k + self.tile_page * 8)

    def photos(self, v):
        files, t = self.selection, self.t
        chosen = [p for p in files if p not in self.excluded]
        self.text(0, 125, self.selection_name or "Review photos", 38, bold=True)
        self.text(
            0,
            185,
            f"{len(chosen)} of {len(files)} photos selected   /   {len(chosen)*(len(chosen)-1)//2:,} pairs",
            19,
            t.text_dim,
        )
        self.pager(len(files), 10, 902, 159)
        if self.excluded and self.button("Select all", 733, 159, 143, height=38, sound="on"):
            self.excluded.clear()
        for i, path in enumerate(files[self.tile_page * 10 : self.tile_page * 10 + 10]):
            x, y = (i % 5) * 218, 239 + 154 * (i // 5)
            click, hover = self.hit(f"photo{i}", x, y, 206, 142, sound="on" if path in self.excluded else "off")
            if click:
                self.excluded.symmetric_difference_update({path})
            self.photo(i, path, x, y, 206, 142)
            enabled = path not in self.excluded
            if not enabled:
                self.dl.AddRectFilled(
                    self.pt(x, y), self.pt(x + 206, y + 142), self.ink(t.viewport, 0.76), 4 * self.s
                )
            if hover:
                self.dl.AddRect(self.pt(x, y), self.pt(x + 206, y + 142), self.ink(t.accent), 4 * self.s)
                ui.SetTooltip(path.name)
            self.box(
                x + 174,
                y + 10,
                22,
                22,
                t.accent if enabled else t.surface,
                7,
                t.accent if enabled else t.text_dim,
            )
            if enabled:
                self.line(x + 179, y + 21, x + 183, y + 25, t.accent_on, 2)
                self.line(x + 183, y + 25, x + 191, y + 17, t.accent_on, 2)
        self.text(0, 563, "Before you build", 22, bold=True)
        self.text(
            0,
            603,
            "Click a photo to exclude or restore it. Keep sharp views of the same object.",
            19,
            t.text_dim,
        )
        self.text(0, 633, "Large sets may take several minutes. Keep this window open.", 18, t.text_muted)
        if self.button("Choose other photos", 0, 684, 228):
            v.start_import()
        if len(chosen) >= 2:
            if self.button("Build model", 870, 684, 210, True, sound="navigate"):
                v.start_import(chosen)
        else:
            self.text(706, 697, "Select at least two different photos.", 18, t.warn)

    def loading(self, v):
        t = self.t
        status = v.upload.status
        stage, fraction = stage_progress(status)
        self.box(0, 108, 1080, 330, t.panel, 22, t.border)
        self.build_demo.draw(self, stage, status, v.upload.started)
        self.text(44, 150, "BUILD IN PROGRESS", 14, t.accent, True)
        self.text(
            44,
            190,
            ["Preparing photos", "Matching features", "Aligning views", "Mapping depth", "Building the mesh"][
                stage
            ],
            38,
            bold=True,
        )
        detail = re.sub(r"^\d/4\s+", "", status)
        if detail == "Building the mesh":
            detail = "Reconstructing the surface"
        self.text(44, 260, detail, 21, t.text_dim)
        self.box(44, 312, 438, 6, t.border, 3)
        if fraction is None:
            self.box(44 + 340 * (0.5 + 0.5 * math.sin(time.monotonic() * 2)), 312, 98, 6, t.accent, 3)
        elif fraction > 0:
            self.box(44, 312, 438 * fraction, 6, t.accent, 3)
        m, s = divmod(int(time.monotonic() - v.upload.started), 60)
        self.text(44, 350, f"Elapsed   {m:02}:{s:02}", 18, t.text_dim)
        for i, label in enumerate(["Prepare", "Match", "Align", "Depth", "Mesh"]):
            x = 106 + 217 * i
            color = t.accent if i <= stage else t.text_muted
            if i < 4:
                self.line(x + 28, 531, x + 189, 531, t.accent if i < stage else t.border, 2)
            self.box(x - 20, 511, 40, 40, t.accent_dim if i <= stage else t.panel, 20, color)
            if i < stage:
                self.line(x - 7, 531, x - 2, 536, color, 2)
                self.line(x - 2, 536, x + 8, 525, color, 2)
            else:
                self.text(x, 521, str(i + 1), 18, color, True, True)
            self.text(x, 566, label, 18, color, True, True)
        self.text(
            540,
            632,
            "Keep this window open. Your original photos stay unchanged.",
            18,
            t.text_dim,
            center=True,
        )
        if self.button("Cancel build", 448, 682, 184, sound="back"):
            v.upload.close()
            self.show("create")

    def draw(self, viewer, theme, fonts, width, height):
        self.t, self.fonts = theme, fonts
        self.light = theme.light
        self.requested_theme = None
        self.s = max(0.1, min(width / 1160, height / 780, 1.35 * theme.scale))
        self.ox, self.oy = (width - 1080 * self.s) / 2, (height - 760 * self.s) / 2
        ui.SetNextWindowPos((0, 0))
        ui.SetNextWindowSize((width, height))
        ui.PushStyleVar(ui.ImGuiStyleVar_WindowRounding, 0.0)
        ui.PushStyleVar(ui.ImGuiStyleVar_WindowPadding, (0.0, 0.0))
        gallery = (
            self.page == "team"
            and self.opening.capture is None
            and not viewer.upload.error
            and viewer.upload.process is None
        )
        if not gallery:
            self.team.leave()
        ui.PushStyleColor(ui.ImGuiCol_WindowBg, hex_rgba(theme.viewport, 0 if gallery else 1))
        ui.Begin(
            "##studio",
            ui.ImGuiWindowFlags_NoDecoration
            | ui.ImGuiWindowFlags_NoMove
            | ui.ImGuiWindowFlags_NoSavedSettings
            | ui.ImGuiWindowFlags_NoNav,
        )
        self.dl = ui.GetWindowDrawList()
        if viewer.upload.process is not None and viewer.upload.started is None:
            self.text(540, 320, "Choose photos in the file picker", 30, bold=True, center=True)
            if self.button("Cancel", 448, 412, 184, sound="back"):
                viewer.upload.close()
        elif viewer.upload.process is not None:
            self.text(0, 29, "Orbit   /   Reconstruction", 23, bold=True)
            self.theme_switch()
            self.loading(viewer)
        elif self.opening.capture is not None and not viewer.upload.error:
            if not self.opening.draw(self, width, height):
                self.fade_started = time.monotonic()
        else:
            self.header(viewer)
            if viewer.upload.error:
                self.text(0, 170, "Couldn’t build this model", 36, bold=True)
                self.text(0, 252, viewer.upload.error, 21, theme.warn, wrap=900)
                if self.button("Back to upload", 0, 490, 200, True, sound="back"):
                    viewer.upload.error = ""
                    self.show("create")
            elif self.page == "create":
                self.create(viewer)
                if self.fade_started is not None:
                    opacity = 1 - ease((time.monotonic() - self.fade_started) / 0.62)
                    if opacity > 0:
                        self.dl.AddRectFilled((0, 0), (width, height), self.ink("#0A090C", opacity))
                    else:
                        self.fade_started = None
            elif self.page == "team":
                self.team.draw(self, height)
            elif self.page == "library":
                self.library(viewer)
            else:
                self.photos(viewer)
        ui.End()
        ui.PopStyleColor(1)
        ui.PopStyleVar(2)
        if self.requested_theme:
            viewer.change_theme(self.requested_theme)
