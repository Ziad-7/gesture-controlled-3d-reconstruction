import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from reconstruction.r2.geometry import project, triangulate, IDENTITY
from reconstruction.r2.mapping import link_tracks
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
