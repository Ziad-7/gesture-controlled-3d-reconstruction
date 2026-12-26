"""Normal orientation: a surface seen by cameras must face them."""

import numpy as np
import pytest

from reconstruction.surface.cleaning import median_spacing
from reconstruction.surface.normals import estimate_normals, orient_normals, visibility_votes
from reconstruction.surface.render import orbit_cameras
from reconstruction.surface.synthetic import blob_mesh, visible_samples


def gable(rng, half_angle_deg, noise=0.0, count=9000):
    """Two roof planes meeting at a ridge, with their outward normals."""
    a = np.radians(half_angle_deg)
    side = np.where(np.arange(count) < 0.7 * count, 1.0, -1.0)
    along, down = rng.uniform(-1, 1, count), rng.uniform(0, 1.2, count)
    points = np.stack([side * np.sin(a) * down, along, 0.6 - np.cos(a) * down], axis=1)
    normals = np.stack([side * np.cos(a), np.zeros(count), np.full(count, np.sin(a))], axis=1)
    return points + rng.normal(scale=max(noise, 1e-9), size=points.shape), normals


def agreement(points, truth, cameras, noise=0.0, k=16):
    normals, _ = estimate_normals(points, k)
    oriented, info = orient_normals(points, normals, cameras, median_spacing(points), noise)
    return np.einsum("ij,ij->i", oriented, truth) > 0, info


@pytest.fixture
def cameras():
    return orbit_cameras((0, 0, 0), 4.5, 12, elevation_deg=25)


@pytest.mark.parametrize("half_angle", [15, 20, 25, 30, 45])
def test_both_sides_of_a_sharp_ridge_face_the_cameras(cameras, half_angle):
    points, truth = gable(np.random.default_rng(0), half_angle)
    right, _ = agreement(points, truth, cameras)
    side = points[:, 0] > 0
    # Next to the ridge the walls are closer than the visibility tolerance (3
    # spacings), so cameras cannot tell them apart there.
    apart = np.abs(points[:, 0]) * 2 > 5 * median_spacing(points)
    assert right[side & apart].mean() > 0.99 and right[~side & apart].mean() > 0.99
    assert right.mean() > 0.95


def test_noisy_ridge_is_oriented(cameras):
    points, truth = gable(np.random.default_rng(1), 30, noise=0.02)
    right, _ = agreement(points, truth, cameras, noise=0.02, k=96)
    assert right.mean() > 0.95


def test_unseen_points_follow_their_seen_neighbours(cameras):
    """A camera sees the middle of a wall only; the rest continues with the same side."""
    rng = np.random.default_rng(2)
    points = np.column_stack([np.zeros(6000), rng.uniform(-1, 1, (6000, 2))])
    cam = min(cameras, key=lambda c: np.linalg.norm(c.center / np.linalg.norm(c.center) - [1, 0, 0]))
    cam.K = cam.K.copy()
    cam.K[:2, :2] *= 5
    normals, _ = estimate_normals(points)
    normals[rng.random(len(normals)) < 0.5] *= -1
    spacing = median_spacing(points)
    votes = visibility_votes(points, normals, [cam], spacing)
    assert 0.02 < np.mean(votes != 0) < 0.6
    oriented, _ = orient_normals(points, normals, [cam], spacing)
    assert np.mean(oriented[:, 0] * np.sign(cam.center[0]) > 0) > 0.99


def test_result_does_not_depend_on_the_input_signs(cameras):
    rng = np.random.default_rng(3)
    points, _ = gable(rng, 25, count=5000)
    normals, _ = estimate_normals(points)
    spacing = median_spacing(points)
    first, _ = orient_normals(points, normals, cameras, spacing)
    second, _ = orient_normals(points, normals * rng.choice([-1, 1], (len(points), 1)), cameras, spacing)
    assert np.mean(np.einsum("ij,ij->i", first, second) > 0) > 0.995


def test_grazing_leaks_behind_the_rim_do_not_flip_a_closed_object():
    """The z-buffer tolerance lets cameras above see a strip of the underside."""
    cams = orbit_cameras((0, 0, 0), 4.5, 12, elevation_deg=45)
    rng = np.random.default_rng(4)
    points, _ = visible_samples(blob_mesh(), cams, 12000, 2, rng)
    points = points + rng.normal(scale=0.01, size=points.shape)
    right, _ = agreement(points, points, cams, noise=0.007)
    assert right.mean() > 0.99
