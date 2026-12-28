"""A 3D turntable and interactive Meshy busts made from the five bundled team sculptures."""

from functools import lru_cache
from pathlib import Path
import math
import time

import numpy as np
import polyscope as ps
import polyscope.imgui as ui

from .orbit_demo import ease
from .scene import read_studio_mesh
from .theme import hex_rgb, to_linear

ASSETS = Path(__file__).with_name("assets") / "team"
CREDITS = {
    "Essmat": (
        "Abdelrahman Essmat", "Feature matching",
        "Abdelrahman built the first stage of reconstruction. He prepared the images, compared SIFT and ORB, "
        "and matched keypoints across different views of the same object.",
    ),
    "Fathallah": (
        "Ziad Fathallah", "Gesture recognition",
        "Ziad combined a ResNet-18 image classifier with a model trained on hand landmarks. "
        "He connected their predictions to the viewer's rotation, zoom and reset commands.",
    ),
    "Hesham": (
        "Hesham Elkateb", "Surface reconstruction",
        "Hesham turned point clouds into textured meshes and built the tools that check their quality. "
        "He also developed the 3D viewer and integrated live hand control.",
    ),
    "Wageeh": (
        "Mohammed Wagih", "Hand controls",
        "Mohammed built the static hand controls. He used finger positions and hold times to confirm commands "
        "and created a live dashboard to measure tracking and response time.",
    ),
    "Ziad": (
        "Ziad Rabie", "Camera geometry",
        "Ziad used matching features to estimate camera positions and triangulate a sparse 3D point cloud. "
        "He connected the reconstruction stages and photographed the figurine.",
    ),
}
MEMBERS = tuple(CREDITS)
RADIUS = 5.05
SEGMENTS = 144
STEP = 1.22
REVEAL = 0.94
INTRO_END = (len(MEMBERS) - 1) * STEP + REVEAL
MIN_SPEED = 0.21


def reveal_amount(index, elapsed):
    return ease((elapsed - index * STEP) / REVEAL)


def entrance_position(elapsed):
    """Pass each mark slowly, with a continuous velocity through the last handoff."""
    turns = (elapsed - REVEAL) / STEP
    return turns - (1 - MIN_SPEED * STEP) * math.sin(math.tau * turns) / math.tau


def ring_transform(index, position):
    """Fractional member index at the front. Side portraits turn slightly inward."""
    a = math.tau * (index - position) / len(MEMBERS)
    x, y = math.sin(a), -math.cos(a)
    c, s = math.cos(-0.58 * x), math.sin(-0.58 * x)
    return np.array([[c, -s, 0, RADIUS * x], [s, c, 0, RADIUS * y], [0, 0, 1, 0], [0, 0, 0, 1]])


def band(name, center, radii, colors):
    """A flat, softly shaded annulus. Interpolated edges keep the grazing angle smooth."""
    a = np.linspace(0, math.tau, SEGMENTS, endpoint=False)
    unit = np.column_stack((np.cos(a), np.sin(a), np.zeros_like(a)))
    vertices = np.vstack([center + r * unit for r in radii])
    i = np.arange(len(vertices) - len(a))
    j = i + 1 - ((i + 1) % len(a) == 0) * len(a)
    faces = np.vstack((np.c_[i, i + len(a), j], np.c_[j, i + len(a), j + len(a)]))
    mesh = ps.register_surface_mesh(name, vertices, faces, material="flat", back_face_policy="identical")
    mesh.add_color_quantity("Falloff", np.repeat(colors, len(a), axis=0), enabled=True)
    return mesh


def portrait_colors(model):
    """Lift warm facial midtones in sRGB, leaving the clothes and hair alone."""
    rgb = model.colors
    red, green, blue = rgb.T
    warmth = np.clip((red - blue - 0.05) / 0.11, 0, 1)
    midtone = np.clip((green - 0.13) / 0.19, 0, 1)
    above_collar = np.clip((model.vertices[:, 2] - 1.22) / 0.36, 0, 1)
    lift = 0.135 * warmth * midtone * above_collar
    return to_linear(rgb + (1 - rgb) * lift[:, None]).astype(np.float32)


class TeamGallery:
    def __init__(self):
        self.portraits = []
        self.rails = []
        self.seat_buffers = []
        self.yaw = 0.0
        self.reset_motion()

    def reset_motion(self):
        self.index = None
        self.last = None
        self.position = entrance_position(0)
        self.destination = 0
        self.playing = True
        self.elapsed = 0.0
        self.dragging = False
        self.tween = None
        self.last_pose = None

    @staticmethod
    @lru_cache(maxsize=len(MEMBERS))
    def load(name):
        return read_studio_mesh(ASSETS / (name.lower() + ".ply"))

    def enter(self, theme):
        ps.set_SSAA_factor(2)
        ps.set_ground_plane_mode("none")
        # Composite just the nearest surface so nested meshes do not show through clothing.
        ps.set_transparency_mode("pretty")
        ps.set_transparency_render_passes(1)
        self.fading = True
        for name in MEMBERS:
            model = read_studio_mesh(ASSETS / "busts" / (name.lower() + ".ply"))
            mesh = ps.register_surface_mesh(
                name, model.vertices, model.faces, smooth_shade=True, material="clay", enabled=False
            )
            # Upload pigment once. Only rigid transforms change during rotation.
            mesh.add_color_quantity("Pigment", portrait_colors(model), enabled=True)
            self.portraits.append(mesh)
        self.track(theme)

    def track(self, theme):
        self.seat_buffers.clear()
        for rail in self.rails:
            ps.remove_surface_mesh(rail.get_name())
        bg = np.array(hex_rgb(theme.viewport))
        line = np.array(hex_rgb(theme.text_muted))
        accent = np.array(hex_rgb(theme.accent))
        soft = bg * 0.76 + accent * 0.24
        mid = bg * 0.48 + line * 0.52
        self.rails = [
            band("Turntable", [0, 0, -0.01], RADIUS + np.array([-0.16, -0.05, 0, 0.05, 0.16]),
                 [bg, bg * 0.9 + line * 0.1, mid, bg * 0.9 + line * 0.1, bg]),
        ]
        # Each seat travels with the ring so the base stays aligned with the feet.
        tones = np.array([bg, bg, soft, accent, soft, bg])
        for i in range(len(MEMBERS)):
            seat = band(f"Seat {i}", [0, 0, -0.005], [0.001, 0.68, 0.87, 0.9, 0.93, 1.12], tones)
            self.seat_buffers.append(seat.get_quantity_buffer("Falloff", "colors"))
            self.rails.append(seat)
        self.rail_bg = bg
        self.rail_color = np.repeat(tones - bg, SEGMENTS, axis=0)
        self.track_theme = theme.name
        self.last_pose = None

    def leave(self):
        if not self.portraits:
            return
        self.seat_buffers.clear()
        for mesh in self.portraits + self.rails:
            ps.remove_surface_mesh(mesh.get_name())
        ps.set_transparency_mode("none")
        ps.set_SSAA_factor(1)
        ps.set_ground_plane_mode("shadow_only")
        self.portraits.clear()
        self.rails.clear()
        self.reset_motion()

    def select(self, index):
        self.elapsed = INTRO_END
        self.yaw = 0.0
        self.index = None if index is None else index % len(MEMBERS)
        if self.index is not None:
            self.playing = False
            self.position = self.destination = self.index
            self.tween = None
        self.dragging = False

    def turn(self, step):
        self.elapsed = INTRO_END
        self.playing = False
        self.destination += step
        self.tween = (self.position, 0.0) if self.position != self.destination else None

    def focus(self, index):
        half = len(MEMBERS) // 2
        self.turn((index - self.destination + half) % len(MEMBERS) - half)

    def toggle(self):
        self.playing = not self.playing
        self.tween = None

    def advance(self, dt):
        if self.tween is not None:
            start, seconds = self.tween
            delta = self.destination - start
            duration = 0.24 + 0.45 * min(1.5, abs(delta))
            seconds += dt
            self.position = start + delta * ease(seconds / duration)
            self.tween = (start, seconds) if seconds < duration else None
            return
        if not self.playing:
            return
        if self.elapsed < INTRO_END:
            self.elapsed = min(INTRO_END, self.elapsed + dt)
            self.position = entrance_position(self.elapsed)
        else:
            # The idle orbit retains the same speed as the entrance at each portrait.
            self.position += dt * (MIN_SPEED + 0.29 * (1 - math.cos(math.tau * self.position)))
        self.destination = round(self.position)
        if self.elapsed < INTRO_END:
            self.destination = max(0, self.destination)

    def render_ring(self, c, height, hover, clicked):
        focal = height / (2 * c.s * math.tan(math.radians(ps.get_vertical_fov_degrees() / 2)))
        distance = RADIUS + focal / 120
        ps.look_at([0, -distance, 1.91], [0, 0, 1.91], fly_to=False)
        mx, my = ui.GetMousePos()
        mx, my = (mx - c.ox) / c.s, (my - c.oy) / c.s
        candidates = []
        changed = self.last_pose != (self.position, self.elapsed)
        self.last_pose = (self.position, self.elapsed)
        self.rails[0].set_enabled(True)
        for i, mesh in enumerate(self.portraits):
            amount = reveal_amount(i, self.elapsed)
            seat = self.rails[i + 1]
            mesh.set_enabled(amount > 0)
            seat.set_enabled(amount > 0)
            if amount <= 0:
                continue
            transform = ring_transform(i, self.position)
            dx, dy = transform[:2, 3]
            # Emphasize the front seat without rewriting the portrait buffers.
            if changed:
                frontness = 0.5 - dy / (2 * RADIUS)
                seat.set_transform(transform)
                self.seat_buffers[i].update_data(
                    self.rail_bg + self.rail_color * (0.12 + 0.88 * frontness**6) * amount
                )
                transform[:3, :3] *= 0.94 + 0.06 * amount
                mesh.set_transform(transform)
                if self.fading:
                    mesh.set_transparency(amount)
            scale = focal / (distance + dy)
            x = 540 + dx * scale
            if amount > 0.45 and hover and abs(mx - x) < 0.71 * scale and abs(my - 380) < 1.95 * scale:
                candidates.append((dy, i))
        front = self.destination if self.elapsed < INTRO_END else round(self.position) % len(MEMBERS)
        if candidates:
            _, i = min(candidates)
            ui.SetTooltip(MEMBERS[i])
            if clicked:
                if i == front:
                    self.select(i)
                else:
                    self.focus(i)
                c.effects.play("inspect" if i == front else "turn")
        return front

    def lineup(self, c, height, dt):
        t = c.t
        c.text(0, 113, "Behind Orbit" if c.light else "THE TEAM", 29, t.text, True)
        c.text(0, 159, "Drag to turn the ring", 16, t.text_dim)
        playing = self.playing
        if c.button("Pause" if playing else "Play", 960, 116, 120, height=40, sound="off" if playing else "on"):
            self.toggle()
            dt = 0.0
        for label, x, key, direction in (("<", 352, ui.ImGuiKey_LeftArrow, -1), (">", 674, ui.ImGuiKey_RightArrow, 1)):
            if c.button(label, x, 665, 54, sound=None) or ui.IsKeyPressed(key, False):
                self.turn(direction)
                c.effects.play("turn")
        clicked, hover = c.hit("ring", 0, 175, 1080, 477, sound=None)
        if ui.IsItemActive() and ui.IsMouseDragging(0):
            if not self.dragging:
                c.effects.play("turn")
            self.dragging = True
            self.playing = False
            self.tween = None
            self.elapsed = INTRO_END
            self.position -= ui.GetIO().MouseDelta[0] / (350 * c.s)
            self.destination = round(self.position)
        elif self.dragging:
            self.dragging = clicked = False
            self.turn(0)
        else:
            self.advance(dt)
        front = self.render_ring(c, height, hover, clicked)
        c.text(540, 668, MEMBERS[front], 33, bold=True, center=True)
        for i, name in enumerate(MEMBERS):
            x = 540 + (i - 2) * 26
            click, over = c.hit("focus_" + name, x - 12, 714, 24, 28, sound="turn")
            if over:
                ui.SetTooltip(name)
            if click:
                self.focus(i)
            color = t.accent if i == front else t.text_dim if over else t.border
            c.dl.AddCircleFilled(c.pt(x, 728), (5 if i == front else 3.5) * c.s, c.ink(color))
        if c.button("Inspect model", 875, 665, 205, sound="inspect"):
            self.select(front)

    def inspect(self, c, height):
        t = c.t
        c.text(0, 148, "Behind Orbit" if c.light else "THE TEAM", 34, bold=True)
        for i, name in enumerate(MEMBERS):
            y = 220 + i * 64
            click, hover = c.hit("member" + name, 0, y, 215, 52, sound="turn")
            if click:
                self.select(i)
            active = i == self.index
            if hover or active:
                c.box(0, y, 215, 52, t.accent_dim if active else t.surface_hover)
            c.text(12, y + 17, f"{i+1:02}", 16, t.accent if active else t.text_muted)
            c.text(55, y + 13, name, 24, t.accent if active else t.text, True)
        if c.button("All five", 0, 597, 215, sound=None) or ui.IsKeyPressed(ui.ImGuiKey_Escape, False):
            self.select(None)
            c.effects.play("back")
            return
        for key, step in ((ui.ImGuiKey_LeftArrow, -1), (ui.ImGuiKey_RightArrow, 1)):
            if ui.IsKeyPressed(key, False):
                self.select(self.index + step)
                c.effects.play("turn")
        c.hit("rotate_bust", 227, 110, 575, 555, sound=None)
        if ui.IsItemActive() and ui.IsMouseDragging(0):
            self.yaw += ui.GetIO().MouseDelta[0] / (135 * c.s)
        c.text(540, 685, "DRAG TO TURN", 15, t.text_muted, center=True)
        for rail in self.rails:
            rail.set_enabled(False)
        for i, mesh in enumerate(self.portraits):
            mesh.set_enabled(i == self.index)
            if i == self.index and self.last_pose != (self.index, self.yaw):
                self.last_pose = (self.index, self.yaw)
                transform = np.eye(4)
                co, sn = math.cos(self.yaw), math.sin(self.yaw)
                transform[:2, :2] = [[co, -sn], [sn, co]]
                mesh.set_transform(transform)
        # Pin the upper body to the optical axis, independent of the last ring transform.
        focal = height / (2 * c.s * math.tan(math.radians(ps.get_vertical_fov_degrees() / 2)))
        ps.look_at([0, -focal / 125, 1.75], [0, 0, 1.75], fly_to=False)
        name, role, bio = CREDITS[MEMBERS[self.index]]
        c.text(818, 226, name, 26, t.text, True)
        c.text(818, 271, role, 18, t.accent, True)
        c.line(818, 313, 1080, 313, t.border)
        font = c.fonts["regular"]
        line, y = "", 338
        for word in bio.split():
            candidate = (line + " " + word).strip()
            if font.CalcTextSizeA(21 * c.s, 1e6, 0.0, candidate)[0] > 262 * c.s:
                c.dl.AddText(font, 21 * c.s, c.pt(818, y), c.ink(t.text_dim), line)
                line, y = word, y + 28
            else:
                line = candidate
        c.dl.AddText(font, 21 * c.s, c.pt(818, y), c.ink(t.text_dim), line)

    def draw(self, c, height):
        if not self.portraits:
            self.enter(c.t)
            c.effects.play("team")
        if self.track_theme != c.t.name:
            self.track(c.t)
        now = time.monotonic()
        dt = min(0.1, now - self.last) if self.last is not None else 0
        self.last = now
        if self.index is None:
            self.lineup(c, height, dt)
        else:
            self.inspect(c, height)
        if self.fading and self.elapsed >= INTRO_END:
            # After the entrance, draw the opaque orbit without an extra compositing pass.
            for mesh in self.portraits:
                mesh.set_transparency(1.0)
            ps.set_transparency_mode("none")
            self.fading = False
        ps.request_redraw()
