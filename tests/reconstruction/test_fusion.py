"""Tests for depth-map (TSDF) fusion and the optional mesh cleanup."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import trimesh

from reconstruction.surface import Settings, run_object
from reconstruction.surface.cleaning import median_spacing
from reconstruction.surface.fusion import fuse_depth_maps
from reconstruction.surface.io import DepthMap, load_cameras, load_depth_maps, save_cameras
from reconstruction.surface.meshing import (
    fill_small_holes,
    postprocess_mesh,
    reconstruct_surface,
    smooth_borders,
)
from reconstruction.surface.quality import boundary_loops, edge_topology
from reconstruction.surface.render import orbit_cameras


def sphere_depth(cam, radius=1.0, center=(0.0, 0.0, 0.0)):
    """Exact depth image of a sphere, 0 where the ray misses it."""
    v, u = np.mgrid[: cam.height, : cam.width]
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(cam.K).T
    middle = cam.R @ np.asarray(center) + cam.t
    a = (rays**2).sum(axis=-1)
    b = rays @ middle
    root = b**2 - a * (middle @ middle - radius**2)
    return np.where(root > 0, (b - np.sqrt(np.maximum(root, 0))) / a, 0).astype(np.float32)


def sphere_maps(count=12, elevations=(-35, 35)):
    cams = []
    for e in elevations:
        cams += orbit_cameras((0, 0, 0), 4.0, count, elevation_deg=e, width=320, height=320)
    return [DepthMap(cam, sphere_depth(cam), sphere_depth(cam) > 0) for cam in cams]


def lift(maps, step=4):
    points = []
    for m in maps:
        v, u = np.nonzero(m.depth)
        v, u = v[::step], u[::step]
        rays = np.column_stack([u, v, np.ones(len(u))]) @ np.linalg.inv(m.camera.K).T
        points.append((rays * m.depth[v, u][:, None] - m.camera.t) @ m.camera.R)
    return np.concatenate(points)


BOX = (np.full(3, -1.0), np.full(3, 1.0))
WIDE_BOX = (np.full(3, -1.0), np.array([1.9, 1.0, 1.2]))


def test_fused_sphere_is_accurate_and_closed():
    verts, faces, info = fuse_depth_maps(sphere_maps(), BOX, resolution=80)
    mesh = trimesh.Trimesh(verts, faces)
    radius = np.linalg.norm(mesh.vertices, axis=1)
    assert abs(radius.mean() - 1) < 0.005 and radius.std() < 0.01
    assert mesh.is_watertight and mesh.volume > 0  # faces point outwards
    assert info["depth_maps"] == 24


def test_unobserved_side_stays_empty():
    maps = [m for m in sphere_maps() if m.camera.center[0] > 1.5]
    verts, faces, _ = fuse_depth_maps(maps, BOX, resolution=80)
    assert np.abs(np.linalg.norm(verts[np.unique(faces)], axis=1) - 1).max() < 0.1
    assert verts[:, 0].min() > -0.9
    assert not trimesh.Trimesh(verts, faces).is_watertight


def test_only_narrow_gaps_are_bridged():
    maps = [m for m in sphere_maps() if m.camera.center[0] > 1.5]
    spot = np.array([1.0, 0, 0])
    for m in maps:  # nobody measured a small spot in the middle
        v, u = np.nonzero(m.depth)
        rays = np.column_stack([u, v, np.ones(len(u))]) @ np.linalg.inv(m.camera.K).T
        xyz = (rays * m.depth[v, u][:, None] - m.camera.t) @ m.camera.R
        gone = np.linalg.norm(xyz - spot, axis=1) < 0.1
        m.depth[v[gone], u[gone]] = 0

    def surface(gap):
        verts, faces, _ = fuse_depth_maps(maps, BOX, resolution=80, gap=gap)
        mesh = trimesh.Trimesh(verts, faces)
        return mesh, np.linalg.norm(mesh.vertices - spot, axis=1).min()

    holed, distance = surface(0)
    assert distance > 0.05
    bridged, distance = surface(5)
    assert distance < 0.03
    assert np.abs(np.linalg.norm(bridged.vertices, axis=1) - 1).max() < 0.1
    assert bridged.vertices[:, 0].min() > holed.vertices[:, 0].min() - 0.06  # open side stays open
    assert not bridged.is_watertight


def with_ghost(maps):
    """Same maps, but the first one also measured a small ball beside the object."""
    ghost = sphere_depth(maps[0].camera, 0.3, (1.5, 0, 0.8))
    assert (ghost > 0).any()
    return np.where(ghost > 0, ghost, maps[0].depth).astype(np.float32)


def test_free_space_removes_a_ghost_surface():
    maps = sphere_maps()
    maps = [DepthMap(maps[0].camera, with_ghost(maps))] + [DepthMap(m.camera, m.depth) for m in maps[1:]]

    def ghost_faces(some):
        verts, faces, _ = fuse_depth_maps(some, WIDE_BOX, resolution=80)
        return int((np.linalg.norm(verts[faces].mean(axis=1), axis=1) > 1.15).sum())

    alone = ghost_faces(maps[:1])
    assert alone > 50
    assert ghost_faces(maps) < alone


def test_object_masks_carve_what_depth_cannot():
    maps = sphere_maps()
    maps[0] = DepthMap(maps[0].camera, with_ghost(maps))
    verts, faces, info = fuse_depth_maps(maps, WIDE_BOX, resolution=80)
    assert np.linalg.norm(verts[np.unique(faces)], axis=1).max() < 1.1
    assert info["carved_voxels"] > 0


def test_fusion_needs_depth_and_overlap():
    with pytest.raises(ValueError, match="depth maps"):
        fuse_depth_maps([], BOX)
    with pytest.raises(ValueError, match="No depth"):
        fuse_depth_maps(sphere_maps(2), (np.full(3, 50.0), np.full(3, 51.0)), resolution=32)


@pytest.fixture()
def sphere_object(tmp_path):
    maps = sphere_maps()
    root = tmp_path / "ball"
    (root / "depth").mkdir(parents=True)
    names = [f"p{i:02d}.jpg" for i in range(len(maps))]
    save_cameras(root / "cameras.json", [m.camera for m in maps], image_names=names)
    np.savez(root / "point_cloud.npz", points=lift(maps, step=40))
    for name, m in zip(names, maps, strict=True):
        np.savez_compressed(root / "depth" / name.replace(".jpg", ".npz"), depth=m.depth, K=m.camera.K)
    return root


def test_depth_maps_load_at_their_own_resolution(sphere_object):
    cameras, _ = load_cameras(sphere_object / "cameras.json")
    path = sphere_object / "depth" / "p00.npz"
    with np.load(path) as data:
        depth, K = data["depth"][::2, ::2], data["K"].copy()
    K[:2] /= 2
    np.savez(path, depth=depth, K=K)
    cameras[1].registered = False
    maps = load_depth_maps(sphere_object, cameras)
    assert len(maps) == 23
    assert (maps[0].camera.width, maps[0].camera.height) == (160, 160)
    assert np.allclose(maps[0].camera.K, K)
    assert maps[0].camera.name == "p00" and maps[1].camera.name == "p02"


def test_pipeline_fuses_depth_and_falls_back_without_it(sphere_object, tmp_path):
    settings = Settings(method="tsdf", resolution=64, side_by_side_views=0)
    result = run_object(sphere_object, tmp_path / "a", settings)
    assert result["status"] == "success", result["error"]
    assert result["meshing"]["method"] == "tsdf"
    (sphere_object / "depth").rename(sphere_object / "unused")
    result = run_object(sphere_object, tmp_path / "b", settings)
    assert result["status"] == "success", result["error"]
    assert result["meshing"]["method"] == "poisson"
    assert "no depth maps" in result["surface_choice"]["reason"]


def test_pipeline_uses_poisson_when_depth_is_too_sparse(sphere_object, tmp_path):
    (sphere_object / "masks").mkdir()
    for path in (sphere_object / "depth").glob("*.npz"):
        with np.load(path) as data:
            depth, K = data["depth"].copy(), data["K"]
        cv2.imwrite(str(sphere_object / "masks" / f"{path.stem}.png"), (depth > 0).astype(np.uint8) * 255)
        depth[::2] = 0  # half of the object has no depth
        np.savez(path, depth=depth, K=K)
    for limit, method in ((0.4, "tsdf"), (0.6, "poisson")):
        settings = Settings(method="tsdf", resolution=48, side_by_side_views=0, min_depth_coverage=limit)
        result = run_object(sphere_object, tmp_path / method, settings)
        choice = json.loads((tmp_path / method / "result.json").read_text())["surface_choice"]
        assert result["meshing"]["method"] == choice["method"] == method
        assert choice["depth_coverage"] == pytest.approx(0.5, abs=0.02)
    assert "covers 50%" in choice["reason"]


def test_tsdf_without_depth_is_a_clear_error():
    points = np.asarray(trimesh.creation.icosphere(3).vertices)
    with pytest.raises(ValueError, match="depth maps"):
        reconstruct_surface(points, points, 0.1, method="tsdf")


# --- cleanup -----------------------------------------------------------------


def open_sphere():
    """Sphere without its lower cap (big opening) and without one small patch on top."""
    mesh = trimesh.creation.icosphere(4)
    c = mesh.triangles_center
    small = np.linalg.norm(c - [0, 0, 1], axis=1) < 0.12
    mesh.update_faces((c[:, 2] > -0.5) & ~small)
    mesh.remove_unreferenced_vertices()
    return mesh


def test_only_small_holes_are_filled():
    mesh = open_sphere()
    assert len(boundary_loops(edge_topology(mesh)["boundary_edges"])) == 2
    filled, count = fill_small_holes(mesh, 1.3)
    topo = edge_topology(filled)
    assert count == 1
    assert len(boundary_loops(topo["boundary_edges"])) == 1
    assert topo["non_manifold_edges"] == 0 and filled.is_winding_consistent
    assert filled.vertices[:, 2].min() == pytest.approx(mesh.vertices[:, 2].min())


def test_real_openings_can_be_kept():
    mesh = open_sphere()
    filled, count = fill_small_holes(mesh, 1.3, keep_open=lambda centers: centers[:, 2] > 0.9)
    assert count == 0 and len(filled.faces) == len(mesh.faces)


def test_holes_that_touch_at_one_vertex_fill_cleanly():
    mesh = trimesh.creation.icosphere(3)
    around = np.flatnonzero((mesh.faces == 300).any(axis=1))
    first = around[0]
    shared = [len(set(mesh.faces[first]) & set(mesh.faces[f])) for f in around]
    second = around[shared.index(1)]  # touches the first face only at vertex 300
    keep = np.ones(len(mesh.faces), bool)
    keep[[first, second]] = False
    mesh.update_faces(keep)
    filled, count = fill_small_holes(mesh, 1.0)
    topo = edge_topology(filled)
    assert count == 2
    assert len(topo["boundary_edges"]) == 0 and topo["non_manifold_edges"] == 0


def test_border_smoothing_moves_only_the_border():
    grid = np.stack(np.meshgrid(np.arange(20.0), np.arange(20.0), [0.0], indexing="ij"), -1).reshape(-1, 3)
    i = np.arange(400).reshape(20, 20)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    grid[i[2:-2:2, 0], 1] += 0.5  # saw-tooth edge
    before = grid.copy()
    mesh = trimesh.Trimesh(grid, np.vstack([np.c_[a, b, c], np.c_[a, c, d]]), process=False)
    after = np.asarray(smooth_borders(mesh, 5).vertices)
    assert after[i[3:17, 0], 1].std() < 0.4 * before[i[3:17, 0], 1].std()
    inner = i[1:-1, 1:-1].ravel()
    assert np.allclose(after[inner], before[inner])


def test_cleanup_is_off_by_default_and_runs_after_trimming():
    bit = trimesh.creation.icosphere(2, radius=0.05)
    bit.apply_translation([2, 0, 0])
    both = trimesh.util.concatenate([open_sphere(), bit])
    points, normals = np.array(both.triangles_center), np.array(both.face_normals)
    spacing = median_spacing(points)
    options = dict(min_component_fraction=0.0, smoothing_iterations=0)
    plain, info = postprocess_mesh(both.copy(), points, normals, None, spacing, **options)
    assert len(plain.faces) == len(both.faces)
    assert not {"filled_holes", "removed_fragments"} & set(info)
    options.update(fill_holes=0.4, fragment_fraction=0.1, border_iterations=3)
    clean, info = postprocess_mesh(both.copy(), points, normals, None, spacing, **options)
    assert info["removed_fragments"] == 1 and info["filled_holes"] == 1
    assert clean.vertices[:, 0].max() < 1.1
