import json
import time
from pathlib import Path

import pytest
from PIL import Image

from app import photo_import as photos
from app.scene import load_info
from reconstruction.r2.inputs import calibration


def test_large_selection_reduces_matching_cost():
    assert photos.matching_settings(40) == {"max_image_size": 2200, "sift_features": 8000}
    assert photos.matching_settings(81) == {"max_image_size": 1600, "sift_features": 4000}


def test_import_keeps_originals_and_handles_colliding_names(tmp_path):
    source = []
    for name in ("a", "b"):
        path = tmp_path / name / "same.PNG"
        path.parent.mkdir()
        Image.new("RGB", (120, 90), "red" if name == "a" else "blue").save(path)
        source.append(path)
    folder = tmp_path / "upload-abcde"
    folder.mkdir()
    assert photos.prepare(source, folder).startswith("a ")
    for i, original in enumerate(source):
        assert (folder / f"{i:05}.png").read_bytes() == original.read_bytes()
    info = json.loads((folder / "import.json").read_text())
    assert calibration(source[0], info)[0][0, 0] > 0
    with pytest.raises(ValueError, match="camera_matrix"):
        calibration(source[0], {})


def test_invalid_photos(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a jpeg")
    with pytest.raises(ValueError, match="two different"):
        photos.prepare([bad, bad], tmp_path)
    with pytest.raises(ValueError, match="Cannot read"):
        photos.prepare([bad, tmp_path / "next.png"], tmp_path)


def test_save_only_completed_imports(tmp_path):
    for name in ("a", "b"):
        surface = tmp_path / name / "job-123" / "surface"
        surface.mkdir(parents=True)
        (surface / "result.json").write_text('{"status":"success","object":"upload-id"}')
    (surface.parent / "label.txt").write_text("Shoes")
    assert photos.saved_models(tmp_path) == [surface]
    assert load_info(surface).name == "Shoes"


@pytest.mark.parametrize("action", ["cancel", "invalid", "empty"])
def test_worker_cleanup(tmp_path, monkeypatch, action):
    monkeypatch.chdir(tmp_path)
    job = photos.PhotoImport()
    job.start([] if action == "empty" else [Path("photo.jpg")])
    try:
        if action == "cancel":
            job.close()
        limit = time.monotonic() + 30
        while job.process is not None and time.monotonic() < limit:
            job.poll()
            time.sleep(.02)
        assert job.process is None
        assert bool(job.error) == (action == "invalid")
        assert not job.output.exists()
        assert not Path("data/objects").exists()
    finally:
        job.close()


def test_recovery_leaves_live_jobs_and_unrelated_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pending = photos.LIBRARY / ".pending"
    work = pending / ("work-" + "a" * 32)
    work.mkdir(parents=True)
    (work / "inputs.jpg").touch()
    other = pending / "work-manual"
    other.mkdir()
    with photos._lock(work):
        photos.recover_imports()
        assert work.exists()
    photos.recover_imports()
    assert not work.exists()
    assert other.is_dir()


def test_publish_preserves_model_and_cloud_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    work = photos.LIBRARY / ".pending" / ("work-" + "b" * 32)
    job = work / "jobs/job-123"
    surface = job / "surface"
    surface.mkdir(parents=True)
    (surface / "result.json").write_text('{"status":"success","object":"shoe"}')
    (surface / "mesh.glb").touch()
    (job / "label.txt").write_text("Shoe")
    (job / "sample.txt").write_text("shoes")
    raw = job / "objects/shoe"
    raw.mkdir(parents=True)
    (raw / "point_cloud.npz").touch()
    (raw / "source.jpg").touch()
    dest = photos.publish(work, surface)
    photos.recover_imports()
    assert photos.saved_models() == [dest]
    assert (dest / "mesh.glb").exists()
    assert (dest.parent / "sample.txt").read_text() == "shoes"
    assert (dest.parent / "objects/shoe/point_cloud.npz").exists()
    assert not list(photos.LIBRARY.rglob("*.jpg"))
