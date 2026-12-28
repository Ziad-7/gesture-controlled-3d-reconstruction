"""Tests for the GUI-independent parts of the viewer (no window is opened)."""

import json
import os
import socket
import time

import numpy as np
import pytest
import trimesh

from app.commands import Command, CommandBus, listen_udp, send_udp
from app.scene import discover, find_object, group_flags, load_info, load_object, read_ply_vertices
from reconstruction.surface.io import save_point_cloud


def _sphere_points(n=500, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def test_ply_roundtrip_keeps_normals_and_colors(tmp_path):
    pts = _sphere_points()
    colors = np.clip(pts * 0.5 + 0.5, 0, 1)
    save_point_cloud(tmp_path / "c.ply", pts, colors, normals=pts)
    cloud = read_ply_vertices(tmp_path / "c.ply")
    assert cloud.points.shape == (500, 3)
    assert np.allclose(cloud.points, pts, atol=1e-6)
    assert np.allclose(cloud.normals, pts, atol=1e-6)
    assert np.allclose(cloud.colors, colors, atol=1 / 255)


def _write_success(folder):
    folder.mkdir(parents=True)
    mesh = trimesh.creation.icosphere(subdivisions=2)
    mesh.export(folder / "mesh.ply")
    pts = _sphere_points(2000)
    save_point_cloud(folder / "cleaned_point_cloud.ply", pts, None, normals=pts)
    flags = [{"type": "missing", "target": "R1", "centroid": [0, 0, 1], "size": 0.1, "message": "m"}]
    result = {"object": folder.name, "status": "success", "grade": "good", "quality": {"spacing": 0.05}, "flags": flags}
    (folder / "result.json").write_text(json.dumps(result))


def test_load_success_and_failed_objects(tmp_path):
    _write_success(tmp_path / "ball")
    failed = tmp_path / "broken"
    failed.mkdir()
    (failed / "result.json").write_text(json.dumps({"object": "broken", "status": "failed", "stage": "clean"}))

    folders = discover(tmp_path)
    assert [f.name for f in folders] == ["ball", "broken"]

    info = load_info(folders[0])
    assert info.ok and info.grade == "good" and info.mesh is None and info.cleaned is None
    ball = load_object(folders[0])
    assert ball.ok and ball.grade == "good"
    assert ball.mesh is not None and len(ball.mesh.faces) == 320
    assert ball.cleaned is not None and ball.cleaned.normals is not None
    # points lie on the unit sphere, so the mesh is supported everywhere (within a few spacings)
    assert ball.mesh.support is not None and ball.mesh.support.max() < 3
    assert len(ball.flags) == 1
    lo, hi = ball.bounds()
    assert np.allclose(hi - lo, 2, atol=0.05)

    broken = load_object(folders[1])
    assert not broken.ok and broken.stage == "clean"
    assert broken.mesh is None and broken.cleaned is None and broken.bounds() is None


def test_workflow_jobs_load_with_their_own_raw_cloud(tmp_path):
    for i, job in enumerate(("job-old", "job-new")):
        surface = tmp_path / job / "surface"
        _write_success(surface)
        result = json.loads((surface / "result.json").read_text())
        (surface / "result.json").write_text(json.dumps({**result, "object": "keyboard"}))
        os.utime(surface / "result.json", (1000 + i, 1000 + i))
        handoff = tmp_path / job / "objects" / "keyboard"
        handoff.mkdir(parents=True)
        pts = _sphere_points(100 + i)
        np.savez(handoff / "point_cloud.npz", points=pts, colors=np.full_like(pts, 0.5))

    folders = discover(tmp_path)
    assert [f.parent.name for f in folders] == ["job-new", "job-old"]
    assert discover(tmp_path / "job-old") == [folders[1]]
    obj = load_object(folders[0])
    assert obj.name == "keyboard"
    assert obj.raw is not None and len(obj.raw.points) == 101
    assert np.allclose(obj.raw.colors, 0.5)


def test_find_object_by_name_folder_or_job(tmp_path):
    names = {"job-new": "scan24", "job-mid": "figurine", "job-old": "scan24"}
    for job, name in names.items():
        folder = tmp_path / job / "surface"
        folder.mkdir(parents=True)
        (folder / "result.json").write_text(json.dumps({"object": name}), encoding="utf-8")
    infos = [load_info(tmp_path / job / "surface") for job in names]
    assert find_object(infos, "figurine") == 1
    assert find_object(infos, "SCAN24") == 0  # newest of the two
    assert find_object(infos, "surface") == 0
    assert find_object(infos, "job-old") == 2
    with pytest.raises(ValueError, match="unknown object 'nope'. Available: scan24, figurine$"):
        find_object(infos, "nope")


def test_unknown_object_is_a_command_line_error(tmp_path, capsys, monkeypatch):
    pytest.importorskip("polyscope")
    from app.__main__ import main

    # Keep saved uploads in the developer's working directory out of this fixture.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ring").mkdir()
    (tmp_path / "ring" / "result.json").write_text(json.dumps({"object": "ring"}), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        main(["--results", str(tmp_path), "--object", "nope"])
    assert stop.value.code == 2
    assert "Available: ring" in capsys.readouterr().err


def test_screenshots_share_one_folder_and_never_overwrite(tmp_path, monkeypatch):
    viewer_module = pytest.importorskip("app.polyscope_viewer")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(viewer_module.time, "strftime", lambda _: "20260102_030405")
    monkeypatch.setattr(viewer_module.ps, "screenshot", lambda path, **_: open(path, "x").close())
    viewer = viewer_module.Viewer([tmp_path / "job-a" / "surface"])
    paths = [viewer.screenshot().as_posix() for _ in range(3)]
    stem = "results/screenshots/view_20260102_030405"
    assert paths == [f"{stem}.png", f"{stem}_2.png", f"{stem}_3.png"]
    assert viewer.toast[0] == f"Saved to {stem}_3.png"
    assert viewer_module.Viewer([tmp_path], screenshot_dir=tmp_path / "own").screenshot().parent == tmp_path / "own"


def test_photo_texture_is_attached_only_to_its_own_mesh(tmp_path):
    from PIL import Image
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    folder = tmp_path / "ball"
    _write_success(folder)
    mesh = trimesh.load(folder / "mesh.ply", process=False)
    material = PBRMaterial(baseColorTexture=Image.new("RGB", (8, 8), (200, 100, 50)))
    visual = TextureVisuals(uv=np.full((len(mesh.vertices), 2), 0.5), material=material)
    trimesh.Trimesh(mesh.vertices, mesh.faces, visual=visual, process=False).export(folder / "mesh_textured.glb")
    loaded = load_object(folder).mesh
    assert loaded.corner_uv.shape == (len(mesh.faces), 3, 2)
    assert loaded.texture.shape == (8, 8, 3) and tuple(loaded.texture[0, 0]) == (200, 100, 50)

    mesh.vertices[:, 0] *= 1.5  # a newer mesh must not wear the old texture
    mesh.export(folder / "mesh.ply")
    assert load_object(folder).mesh.texture is None


def test_command_bus_filters_and_parses():
    bus = CommandBus(min_score=0.5)
    bus.push("Rotate Left", 0.9)
    bus.push("zoom-in", 0.2)  # below min_score: dropped
    bus.push("no command", 0.99)  # shown in the pill but not executed
    events = bus.drain()
    assert [e.command for e in events] == [Command.ROTATE_LEFT]
    assert bus.last.command is Command.NONE
    assert bus.drain() == []


def test_udp_bridge_delivers_commands():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    bus = CommandBus()
    listen_udp(bus, port)
    send_udp(Command.ZOOM_OUT, 0.77, port=port)
    deadline = time.time() + 2
    events = []
    while not events and time.time() < deadline:
        events = bus.drain()
        time.sleep(0.01)
    assert events and events[0].command is Command.ZOOM_OUT and events[0].score == 0.77


def test_flags_are_grouped_by_type_and_target():
    kinds = [("hole", "R2"), ("missing", "R1"), ("hole", "R2"), ("missing", "R2"), ("hole", "R2")]
    flags = [{"type": t, "target": r, "message": str(i)} for i, (t, r) in enumerate(kinds)]
    assert group_flags(flags) == [[0, 2, 4], [1], [3]]
    assert group_flags([]) == []
    assert group_flags([{}, {}]) == [[0, 1]]
