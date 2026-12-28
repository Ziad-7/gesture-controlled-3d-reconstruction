"""Studio controls and crash recovery, without using real photos or opening a window."""

from pathlib import Path
import subprocess
import sys

import pytest

from app import photo_import as photos
from app.studio import Studio, samples, stage_progress


def test_sources_only_show_available_photos(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("data/objects/shoes", "data/dtu/scan24/image", "data/objects/figurine"):
        folder = Path(name)
        folder.mkdir(parents=True)
        for file in ("a.jpg", "b.PNG", "other.json"):
            (folder / file).touch()
    Path("data/dtu/scan37/image").mkdir(parents=True)
    assert [(s.title, len(s.files)) for s in samples()] == [("Figurine", 2), ("Shoes", 2), ("Scan 24", 2)]
    studio = Studio()
    assert studio.page == "create"
    paths = studio.samples[1].files
    studio.review([*paths, *paths])
    assert studio.page == "review" and studio.selection == list(paths)
    studio.excluded.add(paths[0])
    studio.review(paths)
    assert not studio.excluded


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Finding object  3/10", (0, 0.3)),
        ("1/4  Matching pairs  1620/3240", (1, 0.5)),
        ("2/4  Registering photos", (2, None)),
        ("3/4  Depth maps  9/9", (3, 1)),
        ("4/4  Building the mesh", (4, None)),
    ],
)
def test_real_counter(message, expected):
    assert stage_progress(message) == expected


def test_process_crash_releases_work_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    work = photos.LIBRARY / ".pending" / ("work-" + "d" * 32)
    work.mkdir(parents=True)
    code = """
from filelock import FileLock
import sys, os
with FileLock(sys.argv[1] + '.lock'):
    os._exit(21)
"""
    result = subprocess.run([sys.executable, "-c", code, str(work)], check=False)
    assert result.returncode == 21
    photos.recover_imports()
    assert not work.exists()


def test_shoes_links_latest_successful_build_and_recovers_old_labels(tmp_path, monkeypatch):
    from app.scene import ObjectView

    monkeypatch.chdir(tmp_path)
    folder = Path("data/objects/shoes")
    folder.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg"):
        (folder / name).touch()

    def saved(name, label, tag=None, count=50):
        path = tmp_path / name / "surface"
        path.mkdir(parents=True)
        (path / "mesh.ply").touch()
        if tag is not None:
            (path.parent / "sample.txt").write_text(tag)
        return ObjectView(label, path, status="success", result={"views_total": count})

    older = saved("a", "shoes 10-05")
    newer = saved("b", "shoes 10-06")
    unrelated = saved("c", "Shoes_data 10-07")
    same_name = saved("d", "shoes 10-08", tag="")
    studio = Studio([same_name, unrelated, newer, older])
    assert studio.models["shoes"] == 2
    subset = saved("e", "shoes 10-09", tag="shoes", count=31)
    studio.link_model(4, subset)
    assert studio.models["shoes"] == 4
    assert Studio([subset, newer]).models["shoes"] == 0
    missing = saved("f", "shoes 10-10", tag="shoes")
    (missing.folder / "mesh.ply").unlink()
    failed = saved("g", "shoes 10-11", tag="shoes")
    failed.status = "failed"
    assert "shoes" not in Studio([missing, failed, unrelated, same_name]).models
