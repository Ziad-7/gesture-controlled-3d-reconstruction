import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from reconstruction.r2 import refinement
from reconstruction.r2.geometry import project, triangulate, IDENTITY
from reconstruction.r2.inputs import View, calibration
from reconstruction.r2.mapping import link_tracks, observations
from reconstruction.r2.refinement import refine
from reconstruction.r2.run import run


def test_track_conflicts():
    links = [(0, (0, 1), (1, 2)), (1, (1, 2), (2, 3)), (2, (2, 3), (0, 8))]
    assert link_tracks(links) == [{0: 1, 1: 2, 2: 3}]


def test_parallel_rays():
    other = IDENTITY.copy()
    other[0, 3] = -1
    ray = np.zeros((1, 2))
    _, valid, _ = triangulate(IDENTITY, other, ray, ray)
    assert not valid.any()


def make_scene(n=80):
    rng = np.random.default_rng(7)
    root = Path("results/r1/example")
    photos = Path("data/objects/example")
    photos.mkdir(parents=True)
    folder = root / "SIFT"
    for name in ("matches", "features"):
        (folder / name).mkdir(parents=True)
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1.0]])
    (photos.parent / "camera_info.json").write_text(
        json.dumps({"example": {"camera_matrix": K.tolist()}})
    )
    xyz = rng.uniform([-1, -1, 4], [1, 1, 7], (n, 3))
    metadata = []
    features = []
    marks = {}
    for i, offset in enumerate([0.5, -0.6, 0.0, 1.0]):
        name = f"view{i}.jpg"
        metadata.append(dict(image_id=i, filename=name, scale_x=0.5, scale_y=0.5))
        cv2.imwrite(str(photos / name), np.full((480, 640, 3), 100, np.uint8))
        pose = IDENTITY.copy()
        pose[0, 3] = offset
        uv, _ = project(pose, xyz, K)
        marks[name] = uv[0].tolist()
        features.append(uv[1:] * 0.5)
        np.savez(folder / "features" / f"{i}.npz", points=features[i])
    Path("marks.json").write_text(json.dumps({"held_out": marks}))
    (root / "images.json").write_text(json.dumps(metadata))
    for i, j in combinations(range(4), 2):
        q = np.arange(n - 1)
        t = q.copy()
        t[-5:] = np.roll(t[-5:], 1)
        np.savez(
            folder / "matches" / f"{i}_{j}.npz",
            image1=i,
            image2=j,
            points1=features[i],
            points2=features[j][t],
            query_indices=q,
            train_indices=t,
            distances=q.astype(float),
        )
    return root


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_scene()
    out = Path("handoff")
    report = run("example", handoff=out, landmarks=Path("marks.json"))
    assert len(report["registered"]) == 4
    assert report["exported"] >= 70
    assert report["landmarks"]["held_out"]["held_out_px"]["median"] < 0.01
    cameras = json.loads((out / "example/cameras.json").read_text())["cameras"]
    assert cameras[0]["K"][0][0] == 600
    assert np.load(out / "example/point_cloud.npz")["colors"].shape == (
        report["exported"],
        3,
    )
    with np.load("results/r2/example/SIFT/ransac/matches/0_1.npz") as data:
        assert len(data["mask"]) == 79
        np.testing.assert_array_equal(
            np.flatnonzero(data["mask"]), data["query_indices"]
        )
        assert not data["mask"][-5:].any()


def test_too_few_matches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_scene(6)
    report = run("example", handoff=Path("handoff"))
    assert len(report["failed_views"]) == 4
    assert not Path("handoff/example").exists()


def test_background_is_excluded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_scene()
    folder = Path("data/objects/example/masks")
    folder.mkdir()
    for i in range(4):
        cv2.imwrite(str(folder / f"view{i}.png"), np.zeros((480, 640), np.uint8))
    report = run("example", handoff=Path("out"))
    assert report["exported"] == 0
    assert not Path("out/example").exists()


def test_custom_distortion_and_no_ransac(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make_scene()
    path = Path("data/objects/camera_info.json")
    data = json.loads(path.read_text())
    data["example"]["distortion_coefficients"] = [0.0] * 5
    path.write_text(json.dumps(data))
    report = run("example", robust=False)
    assert report["pairs"] == 6
    report = run("example", handoff=Path("out"))
    assert report["exported"] > 0
    assert Path("out/example/images/view0.png").exists()


def orbit_views(focal_error, lens="phone", radial=(0.06, 0.0), n=200):
    """Eight cameras around an object. EXIF focal length is wrong by a known factor."""
    rng = np.random.default_rng(3)
    xyz = rng.uniform(-1, 1, (n, 3))
    truth = np.array([[1000.0, 0, 450], [0, 1000, 600], [0, 0, 1]])
    views, poses = {}, {}
    for i, angle in enumerate(np.linspace(0, 2.4, 8)):
        R = cv2.Rodrigues(np.array([0.3 + 0.2 * (i % 2), 0, 0]))[0]
        R = R @ cv2.Rodrigues(np.array([0, angle, 0]))[0]
        poses[i] = np.column_stack([R, [0, 0, 4.0]])
        uv = cv2.projectPoints(xyz, R, poses[i][:, 3], truth, np.r_[radial, 0, 0])[0]
        uv = uv.reshape(-1, 2) + rng.normal(0, 0.2, (n, 2))
        K = truth.copy()
        K[[0, 1], [0, 1]] /= focal_error
        source = "35mm approximation" if lens else "calibration"
        view = View(i, Path(f"{i}.jpg"), None, K, np.ones(2), None, source, uv, None)
        view.raw, view.lens, view.nominal = uv, lens, K[0, 0]
        view.place()
        views[i] = view
    # Express the world in the first camera, with a unit first baseline.
    R0, t0 = poses[0][:, :3], poses[0][:, 3]
    moved = {i: np.column_stack([p[:, :3] @ R0.T, p[:, 3] - p[:, :3] @ R0.T @ t0]) for i, p in poses.items()}
    base = np.linalg.norm(moved[1][:, 3])
    for p in moved.values():
        p[:, 3] /= base
    points = dict(enumerate((xyz @ R0.T + t0) / base))
    tracks = [{i: k for i in views} for k in range(n)]
    visible = {k: {i: 0.0 for i in views} for k in range(n)}
    return moved, points, tracks, views, visible


def test_lens_is_recovered_from_wrong_exif():
    scene = orbit_views(1.03)
    poses, points, fitted = refine(*scene, lenses=["phone"])
    view = scene[3][0]
    assert abs(view.K[0, 0] - 1000) < 5
    np.testing.assert_allclose(view.distortion[0], 0.06, atol=0.01)
    assert fitted[0]["views"] == 8
    assert 0 < fitted[0]["focal_sigma_percent"] < 0.5
    left = observations(points, scene[2], scene[3], poses)
    assert np.median([e for o in left.values() for e in o.values()]) < 0.4


def test_measured_lens_stays_fixed():
    scene = orbit_views(1.0, lens=None, radial=(0, 0))
    before = scene[3][0].K.copy()
    _, _, fitted = refine(*scene)
    assert fitted == []
    np.testing.assert_array_equal(scene[3][0].K, before)


def exif_photo(path, make, zoom):
    exif = Image.Exif()
    exif[271] = make
    exif.get_ifd(34665).update({41988: zoom, 41989: 24})
    Image.new("RGB", (360, 240)).save(path, exif=exif)
    return path


def test_samsung_zoom_scales_focal_length(tmp_path):
    focal = lambda make: calibration(exif_photo(tmp_path / "a.jpg", make, 2.0), {})[0][0, 0]
    np.testing.assert_allclose([focal("samsung"), focal("Apple")], [480, 240])


def test_focal_stays_when_photos_cannot_determine_it(monkeypatch):
    scene = orbit_views(1.0)
    before = scene[3][0].K.copy()
    monkeypatch.setattr(refinement, "MAX_FOCAL_SIGMA", 0.0)
    _, _, fitted = refine(*scene, lenses=["phone"])
    assert fitted == []
    np.testing.assert_array_equal(scene[3][0].K, before)


def write_orbit(focal_error):
    """Store the orbit as an R1 result whose photos have only an EXIF focal length."""
    _, points, _, views, _ = orbit_views(focal_error)
    root, photos = Path("results/r1/orbit"), Path("data/objects/orbit")
    photos.mkdir(parents=True)
    for name in ("features", "matches"):
        (root / "SIFT" / name).mkdir(parents=True)
    focal = views[0].nominal * np.hypot(36, 24) / np.hypot(900, 1200)
    info = {"orbit": {"focal_35mm": focal}}
    (photos.parent / "camera_info.json").write_text(json.dumps(info))
    rows = []
    for i, view in views.items():
        name = f"{i}.jpg"
        rows.append(dict(image_id=i, filename=name, scale_x=1.0, scale_y=1.0))
        cv2.imwrite(str(photos / name), np.full((1200, 900, 3), 90, np.uint8))
        np.savez(root / "SIFT/features" / f"{i}.npz", points=view.raw)
    (root / "images.json").write_text(json.dumps(rows))
    q = np.arange(len(points))
    for i, j in combinations(views, 2):
        np.savez(
            root / "SIFT/matches" / f"{i}_{j}.npz",
            image1=i,
            image2=j,
            points1=views[i].raw,
            points2=views[j].raw,
            query_indices=q,
            train_indices=q,
            distances=q.astype(float),
        )


def test_fitted_lens_reaches_the_export(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_orbit(1.03)
    report = run("orbit", handoff=Path("out"))
    assert len(report["registered"]) == 8
    np.testing.assert_allclose(report["fitted_lenses"][0]["focal_change_percent"], 3, atol=0.6)
    camera = json.loads(Path("out/orbit/cameras.json").read_text())["cameras"][0]
    np.testing.assert_allclose(camera["K"][0][0], 1000, atol=6)
    assert Path("out/orbit/images", camera["image"]).exists()

    report = run("orbit", handoff=Path("fixed"), accurate=False)
    assert report["fitted_lenses"] == []
    camera = json.loads(Path("fixed/orbit/cameras.json").read_text())["cameras"][0]
    np.testing.assert_allclose(camera["K"][0][0], 1000 / 1.03, atol=1e-6)
