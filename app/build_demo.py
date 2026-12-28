"""Illustrate worker stages with corresponding projections of the sample geometry."""

from functools import lru_cache
import math
import time

import numpy as np

from .orbit_demo import OrbitDemo, ease, project, sculpture


@lru_cache(maxsize=1)
def geometry():
    try:
        points, faces = sculpture()
    except (OSError, ValueError, IndexError, KeyError):
        # A photo-only installation can still illustrate reconstruction.
        import trimesh

        model = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        points = np.asarray(model.vertices) * [0.72, 1, 0.72]
        faces = np.asarray(model.faces)

    # Pick landmarks from the near side at different heights, once for both cameras.
    landmarks = [
        (0, -0.46), (-0.20, -0.36), (0.14, -0.29), (-0.08, -0.15), (0.05, -0.04),
        (-0.16, 0.09), (0.16, 0.19), (-0.20, 0.28), (0.10, 0.37), (-0.04, 0.47),
    ]
    indices = [np.argmin(np.linalg.norm(points - [x, y, -0.25], axis=1)) for x, y in landmarks]
    indices = np.unique(indices)
    return points, faces, indices[np.argsort(points[indices, 1])]


def phase(stage, status):
    if stage == 1 and "Matching pairs" not in status:
        return "Keypoints"
    if stage == 4 and "Removing" in status:
        return "Surface"
    return ("Image preparation", "Feature matching", "Triangulation", "Depth map", "Surface mesh")[stage]


class BuildDemo:
    def __init__(self):
        self.step = None

    def draw(self, c, stage, status, started):
        label = phase(stage, status)
        now = time.monotonic()
        if (started, label) != self.step:
            self.step = (started, label)
            self.since = now
        seconds = now - self.since
        points, faces, ids = geometry()
        c.line(495, 137, 495, 409, c.t.border)
        c.text(785, 393, "Figurine   /   " + label, 15, c.t.text_muted, center=True)
        if stage <= 2:
            self.views(c, points, faces, ids, seconds, stage, label)
            return

        xyz = project(points, 0.48 * math.sin(seconds * 0.65), 0.12)
        xy = xyz[:, :2] * 224 + [785, 255]
        if stage == 3:
            self.depth(c, xyz, xy, seconds)
        else:
            # Sweep the wire frontier up the point cloud, then hold the shaded mesh.
            front = 1.25 if label == "Surface" else -0.16 + 1.45 * ease((seconds % 5) / 3.5)
            OrbitDemo.cloud(c, xyz, xy, front, 0)
            OrbitDemo.facets(c, xyz, xy, faces, front)

    @staticmethod
    def marker(c, pos, radius=3):
        c.dl.AddCircleFilled(c.pt(*pos), (radius + 1.5) * c.s, c.ink(c.t.viewport))
        c.dl.AddCircleFilled(c.pt(*pos), radius * c.s, c.ink(c.t.accent), 12)
        c.dl.AddCircle(c.pt(*pos), (radius + 3) * c.s, c.ink(c.t.text, 0.85), 16, c.s)

    def views(self, c, points, faces, ids, seconds, stage, label):
        align = stage == 2
        spread = ease(seconds / 0.75) if align else 0
        size = 180 - 60 * spread
        w, h = size * 0.94, size * 1.22
        views = []
        for side in (-1, 1):
            x, y = 785 + side * (150 + 52 * spread), 252 + 42 * spread
            xyz = project(points, side * 0.34, 0.1)
            xy = xyz[:, :2] * size + [x, y]
            views.append(xy[ids])
            c.box(x - w / 2, y - h / 2, w, h, c.t.viewport, 2, c.t.border)
            OrbitDemo.facets(c, xyz, xy, faces, 1.3)
            for dx in (-1, 1):
                for dy in (-1, 1):
                    a, b = x + dx * w / 2, y + dy * h / 2
                    c.line(a, b, a - dx * 10, b, c.t.text_dim, 1.4)
                    c.line(a, b, a, b - dy * 10, c.t.text_dim, 1.4)
            if stage == 0 or label == "Keypoints":
                scan = (seconds / 2.5) % 1
                row = y + (scan - 0.5) * h
                c.line(x - w / 2, row, x + w / 2, row, c.t.accent, 2)
                if stage == 0:
                    c.dl.AddRectFilled(c.pt(x - w / 2, row), c.pt(x + w / 2, y + h / 2), c.ink(c.t.panel, 0.58))
        if stage == 0:
            return

        if align:
            xyz = project(points, 0.3 * math.sin(seconds), 0.1)
            xy = xyz[:, :2] * (196 * spread) + [785, 252 - 18 * spread]
            if spread > 0.3:
                OrbitDemo.cloud(c, xyz, xy, -0.15, 1.35 - 0.92 * ease((seconds - 0.5) / 3))
            # Follow a single correspondence through both rays to their common point.
            tick = max(0, seconds - 0.55) / 0.87
            i = int(tick) % len(ids)
            target = xy[ids[i]]
            amount = ease((tick % 1) / 0.62)
            for view in views:
                for pos in view:
                    self.marker(c, pos, 1.7)
                a = view[i]
                self.marker(c, a, 4)
                c.line(*a, *target, c.t.accent, 1, spread * 0.45)
                c.line(*a, *(a + amount * (target - a)), c.t.accent, 2)
            if amount == 1:
                self.marker(c, target, 5)
            return

        detecting = label == "Keypoints"
        cycle = seconds % (2.5 if detecting else 4.6)
        for i, (left, right) in enumerate(zip(*views)):
            if detecting:
                if cycle / 2.5 < 0.5 + (left[1] - 252) / h:
                    continue
            else:
                if cycle < i * 0.055:
                    continue
                distance = ease((cycle - 0.55 - i * 0.24) / 0.58)
                if distance:
                    c.line(*left, *(left + distance * (right - left)), c.t.accent, 1.5, 0.9 if distance < 1 else 0.53)
            self.marker(c, left)
            self.marker(c, right)

    @staticmethod
    def depth(c, xyz, xy, seconds):
        # Paint far to near. The scan line replaces sparse samples with depth-coded points.
        row = 140 + 235 * (seconds % 3.6) / 3.6
        colors = [c.ink(col) for col in (c.t.border, c.t.text_muted, c.t.text, c.t.accent)]
        depth = np.clip((1.7 - xyz[:, 2] * 5).astype(int), 0, 3)
        for i in np.argsort(-xyz[:, 2]):
            seen = xy[i, 1] < row
            if seen or i % 4 == 0:
                c.dl.AddCircleFilled(c.pt(*xy[i]), (2.3 if seen else 1.1) * c.s, colors[depth[i] if seen else 0], 6)
        c.line(657, row, 913, row, c.t.accent, 1.4)
        for i, color in enumerate(colors[::-1]):
            c.dl.AddRectFilled(c.pt(966, 208 + 24 * i), c.pt(976, 230 + 24 * i), color)
        c.text(971, 180, "Near", 14, c.t.text_dim, center=True)
        c.text(971, 312, "Far", 14, c.t.text_dim, center=True)
