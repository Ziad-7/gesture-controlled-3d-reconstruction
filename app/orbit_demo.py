"""An interactive sequence made from the shared figurine, independent of build progress.

The projection runs in the studio's existing ImGui drawing layer. No second
renderer, video decoder, worker, or camera is needed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import math
import time

import numpy as np
import polyscope.imgui as ui

from .gesture_control import POSES, SKELETON
from .gl_texture import Texture
from .scene import read_studio_mesh

CHAPTERS = ("Views", "Points", "Mesh", "Hands")
ACTIONS = ("ok", "open_palm", "three2", "fist", "three")
# Chapter boundaries in seconds. One loop ends when the reset pose completes.
CUTS = (0.0, 3.2, 6.0, 9.0, 22.0)


def ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def chapter(position):
    return sum(position >= t for t in CUTS[1:-1])


def hand_motion(position):
    """Return an action, local phase, yaw and scale. Each pose starts at the last endpoint."""
    t = np.clip((position - CUTS[3]) / 2.6, 0.0, 4.999999)
    index = int(t)
    local = t - index
    amount = ease((local - 0.14) / 0.75)
    yaw = (0.0, 1.8, 1.8, -0.38, -0.38, 0.0)
    zoom = (1.0, 1.0, 1.14, 1.14, 0.82, 1.0)

    def tween(values):
        return values[index] + amount * (values[index + 1] - values[index])

    return ACTIONS[index], local, tween(yaw), tween(zoom)


@lru_cache(maxsize=1)
def sculpture():
    """Cluster the shipped binary PLY once, keeping its own triangle connectivity."""
    path = Path(__file__).resolve().parents[1] / "results/models/figurine/mesh.ply"
    mesh = read_studio_mesh(path)
    xyz = mesh.vertices
    xyz -= (xyz.max(0) + xyz.min(0)) / 2
    xyz /= np.ptp(xyz, axis=0).max()
    ids = np.rint(xyz * 26).astype(int) @ [1, 64, 4096]
    _, group, count = np.unique(ids, return_inverse=True, return_counts=True)
    points = np.stack([np.bincount(group, weights=v) / count for v in xyz.T], axis=1)
    faces = group[mesh.faces]
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (c != a)]
    _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[keep]
    # Fit the dancer's vertical axis to the stage. Coordinates are right, down, forward.
    points = points @ np.array([[1, 0, 0], [0, 0.924, -0.382], [0, 0.382, 0.924]])
    points -= (points.max(0) + points.min(0)) / 2
    points /= np.ptp(points[:, 1])
    return points, faces


def project(points, yaw, pitch):
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = math.cos(pitch), math.sin(pitch)
    return points @ np.array([[c, b * s, -a * s], [0, a, b], [s, -b * c, a * c]])


def joints(pose):
    """Wrist plus four landmarks per finger, in preview (mirrored) order."""
    hand = [[0.52, 0.96]]
    spread = pose == "open_palm"
    if pose == "ok":
        hand += [[0.31, 0.80], [0.14, 0.69], [0.06, 0.55], [0.13, 0.42]]
    elif spread or pose == "three2":
        hand += [[0.32, 0.8], [0.19, 0.73], [0.08, 0.60], [0.01, 0.49]]
    else:
        hand += [[0.31, 0.80], [0.32, 0.69], [0.46, 0.65], [0.61, 0.65]]
    for i in range(4):
        x = 0.30 + 0.15 * i
        y = (0.51, 0.47, 0.50, 0.57)[i]
        hand.append([x, y])
        if i == 0 and pose == "ok":
            hand += [[0.32, 0.36], [0.23, 0.31], [0.13, 0.42]]
        elif pose == "fist" or (i >= 2 and pose == "three2") or (i == 3 and pose == "three"):
            hand += [[x + 0.015, y - 0.115], [x + 0.036, y + 0.014], [x + 0.01, y + 0.11]]
        else:
            dx = (-0.12, -0.025, 0.08, 0.19)[i] * (1 if spread or pose == "ok" else 0.60)
            dy = (-0.415, -0.465, -0.42, -0.31)[i]
            hand += [[x + dx * t, y + dy * t] for t in (0.43, 0.74, 1.0)]
    return np.array(hand)


RIG = {pose: joints(pose) for pose in ACTIONS}


def draw_hand(canvas, x, y, size, pose, local, alpha):
    # Wrist flexion and knuckle movement settle before the object starts to move.
    amount = ease(local / 0.12)
    previous = ACTIONS[ACTIONS.index(pose) - 1]
    points = RIG[previous] * (1 - amount) + RIG[pose] * amount
    tilt = 0.10 * math.sin(2 * math.pi * local)
    c, s = math.cos(tilt), math.sin(tilt)
    points = ((points - [0.5, 0.95]) @ [[c, s], [-s, c]] + [0.5, 0.95]) * size + [x, y]
    for chain in SKELETON:
        for i, j in zip(chain, chain[1:]):
            canvas.line(*points[i], *points[j], canvas.t.accent, size * 0.067, alpha * 0.12)
            canvas.line(*points[i], *points[j], canvas.t.accent, size * 0.015, alpha * 0.95)
    for i, p in enumerate(points):
        tip = i in (4, 8, 12, 16, 20)
        radius = (size * 0.030 if tip else size * 0.020) * canvas.s
        canvas.dl.AddCircleFilled(
            canvas.pt(*p), radius, canvas.ink(canvas.t.text if tip else canvas.t.text_dim, alpha), 8
        )
        if tip:
            canvas.dl.AddCircle(
                canvas.pt(*p), radius * 1.9, canvas.ink(canvas.t.text, alpha * 0.48), 12, canvas.s
            )


class OrbitDemo:
    def __init__(self):
        self.position = 0.0
        self.last = None
        self.paused = False
        self.spin = 0.0
        self.tilt = 0.0
        self.scrubbing = False
        self.photos = {}

    def seek(self, step):
        self.position = CUTS[step] + (0.55 if step == 3 else 0.9)
        self.spin = self.tilt = 0.0

    def tick(self, now):
        dt = min(0.10, max(0.0, now - self.last)) if self.last is not None else 0.0
        self.last = now
        if not self.paused:
            self.position = (self.position + dt) % CUTS[-1]

    def plate(self, canvas, path, x, y, angle, alpha):
        """Small, fixed set of contact prints. Load only reduced JPEGs."""
        from PIL import Image, ImageOps

        if path not in self.photos:
            tex = Texture()
            with Image.open(path) as im:
                im.draft("RGB", (140, 180))
                crop = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (140, 180))
                tex.update(np.asarray(ImageOps.expand(crop, border=4, fill="#DFE9E8")))
            self.photos[path] = tex
        c, s = math.cos(angle), math.sin(angle)
        corners = [
            canvas.pt(x + dx * c - dy * s, y + dx * s + dy * c)
            for dx, dy in ((-36, -46), (36, -46), (36, 46), (-36, 46))
        ]
        canvas.dl.AddImageQuad(
            ui.ImTextureRef(self.photos[path].id), *corners, col=canvas.ink("#FFFFFF", alpha)
        )

    def render(self, c, x, y, scale=1.0):
        """Local stage is 500 x 266. All drawing is clipped to it, including zoom."""
        old = (c.ox, c.oy, c.s)
        c.ox, c.oy = c.pt(x, y)
        c.s *= scale
        c.dl.PushClipRect(c.pt(0, 0), c.pt(500, 266), True)
        try:
            self.scene(c)
        finally:
            c.dl.PopClipRect()
            c.ox, c.oy, c.s = old

    def scene(self, c):
        t = self.position
        hands = ease((t - 8.4) / 0.85) * (1 - ease((t - 21.35) / 0.65))
        turns = ease(t / 8.8) - ease((t - 21.2) / 0.8)
        pose, local, yaw, zoom = hand_motion(t)
        cx = 250 - 77 * hands
        cy = 130
        plates = 1 - ease((t - 2.35) / 1.2) + ease((t - 21.3) / 0.7)
        angle = self.spin - 0.55 + 1.19 * turns - yaw
        pitch = 0.16 + self.tilt + 0.08 * math.sin(t * math.pi / 11)
        size = (180 + 26 * ease((t - 2) / 1.5) - 26 * ease((t - 21.3) / 0.7)) * zoom
        # Datum arcs and the camera positions share the same horizontal orbit.
        radius = 136 - 14 * hands

        def ring(a):
            return cx + radius * math.cos(a), cy + 84 + 24 * math.sin(a)

        for i in range(80):
            a = i * math.pi / 40
            c.line(*ring(a), *ring(a + 0.063), c.t.accent, 0.9, 0.23 if i % 5 else 0.7)
        for i in range(3):
            a = 2 * math.pi * i / 3 - angle
            px, py = ring(a)
            c.dl.AddCircleFilled(c.pt(px, py), 2.7 * c.s, c.ink(c.t.accent, 0.8))
            if plates > 0.01:
                c.line(px, py, cx, cy - 20, c.t.accent, 1, plates * 0.35)
        try:
            points, faces = sculpture()
        except (OSError, ValueError, IndexError, KeyError):
            draw_hand(c, 183, 35, 135, pose, local, 1)
            c.text(250, 190, POSES[pose][1], 19, c.t.accent, True, True)
            return
        xyz = project(points, angle, pitch)
        xy = xyz[:, :2] * size + [cx, cy]
        # Beam travelling up the surface converts dots into wire, then shaded facets.
        front = (t - 5.0) * 0.45 if t < 20.9 else (21.8 - t) * 1.6
        if front > -0.25:
            self.facets(c, xyz, xy, faces, front)
        if front < 1.25:
            self.cloud(c, xyz, xy, front, plates)
        if plates > 0.01:
            sample = next((s for s in c.samples if s.model == "figurine"), None)
            if sample:
                for i, (px, py, deg) in enumerate(((74, 100, -0.16), (411, 67, 0.12), (424, 190, -0.08))):
                    path = sample.files[round((len(sample.files) - 1) * (0.10, 0.41, 0.85)[i])]
                    point = xy[(58, 342, 691)[i] % len(xy)]
                    start = (px + (30 if i == 0 else -30), py)
                    c.line(*start, *point, c.t.text, 1, 0.6 * plates)
                    u = (t * 0.54 + i / 3) % 1
                    dot = (1 - u) * np.asarray(start) + point * u
                    c.dl.AddCircleFilled(c.pt(*dot), 2.6 * c.s, c.ink(c.t.text, plates))
                    try:
                        self.plate(c, path, px, py, deg, plates)
                    except OSError:
                        continue
        if hands > 0.01:
            draw_hand(c, 334, 53, 100, pose, local, hands)
            if hands > 0.55:
                c.text(383, 167, POSES[pose][1], 20, c.t.accent, True, True)
                c.text(383, 196, POSES[pose][0], 14, c.t.text_dim, center=True)
                for i, action in enumerate(ACTIONS):
                    c.box(332 + 21 * i, 225, 16, 2, c.t.accent if action == pose else c.t.border, 1)

    @staticmethod
    def cloud(c, xyz, xy, front, plates):
        # Reveal the triangulated locations progressively as the photos recede.
        palette = [
            c.ink(tone, a) for tone in (c.t.text_muted, c.t.accent, c.t.text) for a in (0.25, 0.5, 0.8, 1)
        ]
        visible = np.clip((0.5 - xyz[:, 1] - front + 0.04) * 7, 0, 1)
        weight = np.clip((1.25 - plates * 0.8 - (np.arange(len(xy)) * 0.618 % 1)) * 5, 0, 1)
        intensity = np.clip(visible * weight, 0, 1)
        level = np.clip((1.25 - xyz[:, 2] * 3).astype(int), 0, 2)
        colors = level * 4 + (intensity * 3).astype(int)
        screen = (xy * c.s + [c.ox, c.oy]).tolist()
        radii = ((0.85 + level * 0.40) * c.s).tolist()
        colors = colors.tolist()
        for i in np.flatnonzero(intensity > 0.01).tolist():
            c.dl.AddCircleFilled(screen[i], radii[i], palette[colors[i]], 5)

    @staticmethod
    def facets(c, xyz, xy, faces, front):
        # Painters' order on the small clustered model; no scene-sized depth buffer.
        a, b, d = xyz[faces].transpose(1, 0, 2)
        norm = np.cross(b - a, d - a)
        norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-10)
        norm[norm[:, 2] > 0] *= -1
        light = np.clip(0.15 + norm @ [-0.48, -0.65, -0.53], 0, 1)
        level = (light * 31).astype(int)
        palette = []
        for k in range(32):
            v = k / 31
            palette.append(ui.GetColorU32((0.36 + 0.64 * v, 0.23 + 0.69 * v, 0.15 + 0.60 * v, 1.0)))
        middle = (a + b + d) / 3
        heights = 0.5 - middle[:, 1]
        order = np.argsort(middle[:, 2])[::-1]
        screen = (xy * c.s + [c.ox, c.oy]).tolist()
        stroke = c.ink(c.t.accent, 0.72)
        wire = c.ink(c.t.surface, 0.95)
        # Convert in bulk to avoid unpacking NumPy scalars at every draw call.
        visible = order[heights[order] < front + 0.17]
        shades = np.where(heights[visible] < front, level[visible], -1)
        fill = c.dl.AddTriangleFilled
        for (p, q, r), shade in zip(faces[visible].tolist(), shades.tolist()):
            fill(screen[p], screen[q], screen[r], palette[shade] if shade >= 0 else wire)
            if shade < 0:
                c.dl.AddTriangle(screen[p], screen[q], screen[r], stroke, 0.75 * c.s)

    def panel(self, c):
        self.tick(time.monotonic())
        step = chapter(self.position)
        if not c.light:
            c.text(544, 132, "FIG. 01", 14, c.t.text_muted)
        _, hover = c.hit("turn", 545, 115, 300 if step == 3 else 502, 316, sound=None)
        if ui.IsItemActive() and ui.IsMouseDragging(0):
            dx, dy = ui.GetIO().MouseDelta
            self.spin -= dx * 0.012 / c.s
            self.tilt = max(-0.7, min(0.7, self.tilt + dy * 0.009 / c.s))
        elif hover:
            ui.SetTooltip("Drag to turn the figurine")
        if step == 3:
            click, hover = c.hit("gesture", 845, 143, 202, 278)
            if hover:
                ui.SetTooltip("Show next gesture")
            if click:
                index = ACTIONS.index(hand_motion(self.position)[0])
                self.position = CUTS[3] + 2.6 * ((index + 1) % len(ACTIONS)) + 0.55
        self.render(c, 496, 115, 1.2)
        shown = self.position
        for i, label in enumerate(CHAPTERS):
            x = 550 + i * 110
            click, hover = c.hit(label, x, 434, 103, 46)
            if ui.IsItemActive() and ui.IsMouseDragging(0):
                # Scrub continuously across the four chapter tracks.
                fraction = min(3.999, max(0.0, ((ui.GetMousePos()[0] - c.ox) / c.s - 550) / 110))
                part = int(fraction)
                self.position = CUTS[part] + (fraction - part) * (CUTS[part + 1] - CUTS[part])
                self.scrubbing = True
            elif click and not self.scrubbing:
                self.seek(i)
            color = c.t.accent if i == step else c.t.text if hover else c.t.text_dim
            c.text(x + 51, 448, label, 16, color, True, True)
            c.box(x + 3, 434, 97, 2, c.t.border, 1)
            if i == step:
                f = (shown - CUTS[i]) / (CUTS[i + 1] - CUTS[i])
                c.box(x + 3, 434, min(97, max(3, 97 * f)), 2, c.t.accent, 1)
        if not ui.IsMouseDown(0):
            self.scrubbing = False
        click, hover = c.hit("play", 999, 434, 46, 46, sound="on" if self.paused else "off")
        if click:
            self.paused = not self.paused
        if hover:
            ui.SetTooltip("Play demo" if self.paused else "Pause demo")
        color = c.t.accent if hover else c.t.text
        if self.paused:
            c.dl.AddTriangleFilled(
                c.pt(1017, 449), c.pt(1029, 457), c.pt(1017, 465), c.ink(color)
            )
        else:
            for x in (1018, 1025):
                c.box(x, 450, 3, 14, color, 1)
