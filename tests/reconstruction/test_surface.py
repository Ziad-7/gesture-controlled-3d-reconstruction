"""Tests for the R3 surface-reconstruction stage (reconstruction/surface)."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import trimesh

from reconstruction.surface import Settings, run_dataset
from reconstruction.surface.cleaning import clean_point_cloud, median_spacing
from reconstruction.surface.io import load_cameras, load_point_cloud, save_cameras, save_point_cloud
from reconstruction.surface.meshing import postprocess_mesh, reconstruct_surface
from reconstruction.surface.normals import estimate_normals, orient_normals
from reconstruction.surface.quality import detect_artifacts, grade, mesh_quality
from reconstruction.surface.render import orbit_cameras, render_mesh, silhouette_iou
from reconstruction.surface.synthetic import make_demo_dataset, ring_mesh, visible_samples


def sphere_points(n=12000, noise=0.004, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    return p + rng.normal(scale=noise, size=p.shape)


def oriented_sphere(**kw):
    points = sphere_points(**kw)
    spacing = median_spacing(points)
    normals, _ = estimate_normals(points)
    normals, _ = orient_normals(points, normals)
    return points, normals, spacing


def test_point_cloud_and_camera_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    points = rng.normal(size=(100, 3))
    colors = rng.uniform(size=(100, 3))
    save_point_cloud(tmp_path / "point_cloud.ply", points, colors)
    loaded, loaded_colors = load_point_cloud(tmp_path / "point_cloud.ply")
    assert np.allclose(loaded, points, atol=1e-5)
    assert np.allclose(loaded_colors, colors, atol=1 / 255)

    cams = orbit_cameras((0, 0, 0), 4.0, 3)
    cams[2].registered = False
    save_cameras(tmp_path / "cameras.json", cams, {"units": "test"}, image_names=["a.png", "b.png", "c.png"])
    loaded_cams, coords = load_cameras(tmp_path / "cameras.json")
    assert coords == {"units": "test"}
    assert [c.registered for c in loaded_cams] == [True, True, False]
    assert np.allclose(loaded_cams[0].center, cams[0].center)


def test_camera_projection_convention():
    cam = orbit_cameras((0, 0, 0), 5.0, 1, elevation_deg=0)[0]
    uv, z = cam.project(np.zeros((1, 3)))
    assert z[0] == pytest.approx(5.0)
    assert uv[0] == pytest.approx([cam.width / 2, cam.height / 2])
    # +z (world up) must appear above the image centre (smaller v).
    uv_up, _ = cam.project(np.array([[0.0, 0.0, 0.5]]))
    assert uv_up[0, 1] < cam.height / 2


def test_cleaning_removes_outliers_and_keeps_surface():
    rng = np.random.default_rng(2)
    surface = sphere_points(8000)
    outliers = rng.uniform(-3, 3, size=(400, 3))
    outliers = outliers[np.linalg.norm(outliers, axis=1) > 1.3]
    result = clean_point_cloud(np.vstack([surface, outliers]))
    kept_outliers = np.sum(np.abs(np.linalg.norm(result.points, axis=1) - 1) > 0.1)
    assert kept_outliers < 0.1 * len(outliers)
    assert len(result.points) > 0.95 * len(surface)
    assert [s["step"] for s in result.steps][:2] == ["duplicates", "statistical_outliers"]


def test_normals_point_outward_without_cameras():
    points, normals, _ = oriented_sphere()
    assert np.mean(np.einsum("ij,ij->i", normals, points) > 0) > 0.99


def test_camera_visibility_orients_inside_of_ring():
    mesh = ring_mesh()
    cams = orbit_cameras((0, 0, 0), 4.5, 12, elevation_deg=15) + orbit_cameras(
        (0, 0, 0), 4.5, 12, elevation_deg=45, start_deg=15
    )
    rng = np.random.default_rng(3)
    points, _ = visible_samples(mesh, cams, 12000, 2, rng)
    spacing = median_spacing(points)
    normals, _ = estimate_normals(points)
    normals, info = orient_normals(points, normals, cams, spacing)
    _, vertex = trimesh.proximity.ProximityQuery(mesh).vertex(points)
    truth = mesh.vertex_normals[vertex]
    assert info["orientation"] == "camera_visibility_patches"
    assert np.mean(np.einsum("ij,ij->i", normals, truth) > 0) > 0.98


def test_poisson_sphere_is_watertight_and_accurate():
    points, normals, spacing = oriented_sphere()
    mesh, _ = reconstruct_surface(points, normals, spacing, method="poisson", resolution=64)
    mesh, _ = postprocess_mesh(mesh, points, normals, None, spacing)
    radius = np.linalg.norm(mesh.vertices, axis=1)
    assert mesh.is_watertight
    assert abs(radius.mean() - 1) < 0.01 and radius.std() < 0.01
    assert mesh.volume == pytest.approx(4 / 3 * np.pi, rel=0.03)


def test_sdf_leaves_unobserved_region_open():
    points, normals, spacing = oriented_sphere()
    keep = points[:, 2] > -0.5
    mesh, _ = reconstruct_surface(points[keep], normals[keep], spacing, method="sdf", resolution=64)
    mesh, _ = postprocess_mesh(mesh, points[keep], normals[keep], None, spacing)
    q = mesh_quality(mesh, points[keep], spacing, samples=20000)
    assert not q["watertight"] and q["holes"] >= 1
    assert mesh.vertices[:, 2].min() > -0.65
    assert any("not watertight" in a for a in detect_artifacts(q))


def test_poisson_fills_unobserved_region_and_reports_it():
    points, normals, spacing = oriented_sphere()
    keep = points[:, 2] > -0.3
    mesh, _ = reconstruct_surface(points[keep], normals[keep], spacing, resolution=64)
    mesh, _ = postprocess_mesh(mesh, points[keep], normals[keep], None, spacing)
    q = mesh_quality(mesh, points[keep], spacing, samples=20000)
    assert q["watertight"]
    assert q["unsupported_area_fraction"] > 0.05


def test_quality_topology_on_known_meshes():
    box = trimesh.creation.box()
    pts = np.asarray(trimesh.sample.sample_surface(box, 5000, seed=0)[0])
    spacing = median_spacing(pts)
    q = mesh_quality(box, pts, spacing, samples=5000)
    assert q["triangles"] == 12 and q["watertight"] and q["holes"] == 0 and q["components"] == 1
    assert q["euler_number"] == 2

    open_box = box.copy()
    open_box.update_faces(np.arange(len(box.faces)) != 0)
    q_open = mesh_quality(open_box, pts, spacing, samples=5000)
    assert not q_open["watertight"]
    assert q_open["holes"] == 1 and q_open["boundary_edges"] == 3


def test_grade_penalises_shredded_meshes():
    base = {
        "fscore": 0.98,
        "unsupported_area_fraction": 0.0,
        "holes": 0,
        "components": 1,
        "non_manifold_edges": 0,
        "silhouette_iou": 0.97,
    }
    assert grade(base) == "good"
    assert grade({**base, "holes": 500}) == "poor"
    assert grade({**base, "silhouette_iou": 0.8}) == "fair"


def test_render_matches_own_silhouette():
    mesh = trimesh.creation.icosphere(subdivisions=3)
    cam = orbit_cameras((0, 0, 0), 4.0, 1, width=200, height=150)[0]
    img, mask = render_mesh(mesh, cam)
    assert img.shape == (150, 200, 3)
    assert mask[75, 100] and not mask[0, 0]
    assert silhouette_iou(mask, mask) == 1.0


@pytest.fixture(scope="module")
def demo_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("r3")
    make_demo_dataset(root / "data", views=12)
    settings = Settings(resolution=64, side_by_side_views=2)
    results = run_dataset(root / "data", root / "out", settings, log=lambda *_: None)
    return root / "out", {r["object"]: r for r in results}


def test_pipeline_reports_every_object_including_failures(demo_run):
    out, results = demo_run
    assert set(results) == {"blob", "ring", "one_sided", "noisy", "too_sparse"}
    with open(out / "summary.csv", encoding="utf-8") as fh:
        rows = {row["object"]: row for row in csv.DictReader(fh)}
    assert len(rows) == 5
    assert rows["too_sparse"]["status"] == "failed"
    assert "too few points" in results["too_sparse"]["error"]
    assert results["too_sparse"]["explanation"]
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "too_sparse" in report and "Failed" in report


def test_pipeline_exports_viewable_mesh_and_figures(demo_run):
    out, results = demo_run
    blob = results["blob"]
    assert blob["status"] == "success" and blob["grade"] == "good"
    assert blob["quality"]["watertight"]
    assert blob["quality"]["silhouette_iou"] > 0.9
    for name in ("cleaned_point_cloud.ply", "mesh.ply", "mesh.obj", "mesh.glb", "turntable.png"):
        assert (out / "blob" / name).exists(), name
    assert any(f.startswith("side_by_side_") for f in blob["figures"])
    glb = trimesh.load(out / "blob" / "mesh.glb", force="mesh")
    assert len(glb.faces) == blob["quality"]["triangles"]


def test_unseen_side_is_flagged_for_r1(demo_run):
    out, results = demo_run
    flags = json.loads((out / "one_sided" / "flags.json").read_text(encoding="utf-8"))
    assert any(f["target"] == "R1" and f["type"] == "missing" for f in flags)
    assert results["ring"]["grade"] in {"good", "fair"}


def test_missing_pose_counts_as_attempted_view(tmp_path):
    from reconstruction.surface.pipeline import run_object

    source = tmp_path / "example"
    source.mkdir()
    np.savez(source / "point_cloud.npz", points=sphere_points(20))
    registered = dict(K=np.eye(3).tolist(), R=np.eye(3).tolist(), t=[0, 0, 0], width=640, height=480)
    missing = dict(image="failed.jpg", registered=False)
    (source / "cameras.json").write_text(json.dumps({"cameras": [registered, missing]}))
    result = run_object(source, tmp_path / "out")
    assert result["views_registered"] == 1
    assert result["views_total"] == 2


def test_clumped_cloud_keeps_its_sparse_areas():
    """Feature points bunch up on texture; that must not shrink the spacing and delete the rest."""
    rng = np.random.default_rng(0)
    even = sphere_points(1500)
    centres = even[rng.choice(len(even), 40, replace=False)]
    clumps = (centres[:, None] + rng.normal(scale=5e-4, size=(40, 100, 3))).reshape(-1, 3)
    cleaned = clean_point_cloud(np.vstack([even, clumps]))
    gap = np.linalg.norm(even[:, None] - cleaned.points[None], axis=2).min(axis=1)
    assert (gap < 0.05).mean() > 0.95
    assert cleaned.spacing > 0.02
    assert cleaned.steps[1]["step"] == "merge_clumps"


def test_even_cloud_is_not_merged():
    points = sphere_points(1500)
    cleaned = clean_point_cloud(points)
    assert "merge_clumps" not in [s["step"] for s in cleaned.steps]
    assert np.isin(cleaned.points, points).all()
