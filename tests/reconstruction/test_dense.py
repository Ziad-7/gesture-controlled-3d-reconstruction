import json

import cv2
import numpy as np
import pytest

from reconstruction.r2.dense import (
    DenseSettings,
    confirmed_points,
    densify,
    load_photos,
    neighbours,
    semiglobal,
)


@pytest.fixture
def scene(tmp_path):
    """A textured, tilted plane photographed by five cameras on an arc."""
    rng = np.random.default_rng(3)
    small = rng.integers(0, 255, (120, 120), np.uint8)
    texture = cv2.resize(small, (960, 960), interpolation=cv2.INTER_CUBIC)
    # Plane z = 0.3 x, texture coordinates map to x, y in [-1, 1].
    A = np.array([[2 / 959, 0, -1], [0, 2 / 959, -1], [0.6 / 959, 0, -0.3]])
    K = np.array([[700.0, 0, 319.5], [0, 700, 239.5], [0, 0, 1]])
    folder = tmp_path / "plane"
    (folder / "images").mkdir(parents=True)
    (folder / "masks").mkdir()
    rows = []
    for i, angle in enumerate(np.radians([-24, -12, 0, 12, 24])):
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        t = np.array([0, 0, 4.0])
        H = K @ (R @ A + np.outer(t, [0, 0, 1]))
        image = cv2.warpPerspective(texture, H, (640, 480), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(texture, 255), H, (640, 480))
        cv2.imwrite(str(folder / "images" / f"{i}.png"), image)
        cv2.imwrite(str(folder / "masks" / f"{i}.png"), mask)
        rows.append(
            dict(image=f"{i}.png", registered=True, K=K.tolist(), R=R.tolist(), t=t.tolist())
        )
    rows.append(dict(image="lost.png", registered=False))
    (folder / "cameras.json").write_text(json.dumps({"cameras": rows}))
    xy = rng.uniform(-0.9, 0.9, (60, 2))
    points = np.column_stack([xy, 0.3 * xy[:, 0]])
    np.savez(folder / "point_cloud.npz", points=points, colors=np.zeros((60, 3)))
    return folder


def test_dense_cloud_lies_on_the_surface(scene):
    report = densify(scene)
    assert report["used"] and report["points"] > 5000
    assert report["depth_vs_features"]["median"] < 0.003
    with np.load(scene / "point_cloud.npz") as data:
        points, colors = data["points"], data["colors"]
    off = np.abs(points[:, 2] - 0.3 * points[:, 0]) / np.hypot(1, 0.3)
    assert np.median(off) < 0.005 and np.percentile(off, 95) < 0.03
    # Covers the plane rather than a corner of it.
    assert np.ptp(points[:, 0]) > 1.7 and np.ptp(points[:, 1]) > 1.7
    assert colors.shape == points.shape and 0 <= colors.min() <= colors.max() <= 1
    with np.load(scene / "sparse_point_cloud.npz") as data:
        assert len(data["points"]) == 60
    with np.load(scene / "depth" / "2.npz") as data:
        assert data["depth"].shape == (480, 640) and (data["depth"] > 0).mean() > 0.1
        assert data["K"].shape == (3, 3)


def test_untextured_photos_keep_the_sparse_cloud(scene):
    for path in (scene / "images").iterdir():
        cv2.imwrite(str(path), np.full((480, 640), 128, np.uint8))
    report = densify(scene)
    assert not report["used"]
    with np.load(scene / "point_cloud.npz") as data:
        assert len(data["points"]) == 60
    assert not (scene / "sparse_point_cloud.npz").exists()


def test_neighbours_respect_the_angle_limits(scene):
    photos = load_photos(scene, 800)
    links = neighbours(photos, np.zeros(3), DenseSettings(max_angle=15))
    assert links[0] == [1] and sorted(links[2]) == [1, 3]


def test_tilted_surface_is_not_biased(scene):
    """Fronto-parallel windows alone reach a median error of 0.0006 here."""
    densify(scene)
    with np.load(scene / "point_cloud.npz") as data:
        points = data["points"]
    off = np.abs(points[:, 2] - 0.3 * points[:, 0]) / np.hypot(1, 0.3)
    assert np.median(off) < 0.0002 and np.percentile(off, 95) < 0.0008


def test_unconfirmed_depth_is_dropped(scene):
    photos = load_photos(scene, 800)
    # The true depth of the plane z = 0.3 x in every photo.
    depths = []
    for photo in photos:
        h, w = photo.gray.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(photo.K).T @ photo.R
        normal = np.array([-0.3, 0, 1])
        depth = -(normal @ photo.center) / (rays @ normal)
        depths.append(np.where(photo.mask, depth, 0).astype(np.float32))
    depths[2][200:240, 300:340] *= 1.05  # a wrong patch only this photo believes
    points, colors, confirmed = confirmed_points(2, photos, depths, [1, 3], DenseSettings())
    assert not confirmed[200:240, 300:340].any()
    assert (confirmed[250:280, 300:340] > 0).all()
    assert len(points) == len(colors) == np.count_nonzero(confirmed)
    assert np.abs(points[:, 2] - 0.3 * points[:, 0]).max() < 0.005


def test_smoothness_fills_plain_areas():
    cost = np.full((20, 30, 16), 60, np.uint8)
    cost[..., 5] = 0
    cost[8:12, 10:20] = 60  # no plane stands out here
    assert (semiglobal(cost, 4).argmin(axis=2) == 5).all()
