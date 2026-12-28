"""Local photo selection and isolated, cancellable reconstruction jobs."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
from datetime import datetime
from uuid import uuid4
from time import monotonic
from filelock import FileLock, Timeout

LIBRARY = Path("results/uploads")
STAGES = {
    "matching": "1/4  Matching photos",
    "geometry": "2/4  Estimating cameras",
    "dense": "3/4  Computing depth",
    "surface": "4/4  Building the mesh",
}


def pick_photos():
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        return [
            Path(p)
            for p in filedialog.askopenfilenames(
                parent=root,
                title="Choose overlapping photos of one object",
                filetypes=[("Photos", "*.jpg *.jpeg *.png")],
            )
        ]
    finally:
        root.destroy()


def prepare(paths, folder):
    """Keep EXIF for camera fitting. Number copies to avoid filename collisions."""
    from PIL import Image

    paths = list(dict.fromkeys(Path(p).resolve() for p in paths))
    if len(paths) < 2:
        raise ValueError("Choose at least two different photos. Aim for 20-40 views.")
    for i, path in enumerate(paths):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Choose JPEG or PNG photos.")
        try:
            with Image.open(path) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ValueError("Choose JPEG or PNG photos.")
                image.load()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Cannot read {path.name}. Choose another photo.") from exc
        shutil.copyfile(path, folder / f"{i:05}{path.suffix.lower()}")
    (folder / "import.json").write_text(json.dumps({"fallback_focal_35mm": 28}), encoding="utf-8")
    base = re.sub(r"[^A-Za-z0-9_-]+", " ", paths[0].parent.name).strip()[:12] or "Object"
    return f"{base} {datetime.now():%H-%M}"


def foreground(folder, progress):
    """Estimate a centered subject at low resolution, then restore upright mask size."""
    import cv2
    import numpy as np

    photos = sorted(p for p in folder.iterdir() if p.suffix != ".json")
    masks = folder / "masks"
    masks.mkdir()
    cv2.setRNGSeed(353)
    accepted = 0
    for i, path in enumerate(photos, 1):
        progress(f"Finding object  {i}/{len(photos)}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot decode photo {i}.")
        height, width = image.shape[:2]
        scale = min(1, 400 / max(height, width))
        w, h = round(width * scale), round(height * scale)
        if min(w, h) < 32:
            raise ValueError("Choose larger photos with the object centered.")
        small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        x, y = w // 12, h // 12
        mask, _, _ = cv2.grabCut(
            small, None, (x, y, w - 2 * x, h - 2 * y), None, None, 4, cv2.GC_INIT_WITH_RECT
        )
        mask &= 1
        if not 0.025 < mask.mean() < 0.68:
            continue
        # Drop isolated background patches, retaining separate parts of the subject.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        area = stats[:, cv2.CC_STAT_AREA]
        keep = area >= area[1:].max() * 0.05
        keep[0] = False
        mask = cv2.dilate(keep[labels].astype(np.uint8), np.ones((3, 3), np.uint8))
        full = cv2.resize(mask * 255, (width, height), interpolation=cv2.INTER_NEAREST)
        if not cv2.imwrite(str(masks / (path.stem + ".png")), full):
            raise OSError("Could not save the object mask.")
        accepted += 1
    if accepted < len(photos) / 2:
        shutil.rmtree(masks)


def matching_settings(count):
    # The cost of exhaustive matching scales with both pairs and descriptors squared.
    if count > 40:
        return {"max_image_size": 1600, "sift_features": 4000}
    return {"max_image_size": 2200, "sift_features": 8000}


def build(paths, folder, output, progress):
    progress("Checking photos")
    label = prepare(paths, folder)
    foreground(folder, progress)
    from reconstruction.workflow import reconstruct

    result = reconstruct(
        folder.name,
        output=output,
        config=matching_settings(len(paths)),
        on_stage=lambda stage: progress(STAGES[stage]),
        on_progress=progress,
        data_root=folder.parent.parent,
    )
    if result["status"] != "success":
        raise ValueError(
            f"{result['stage']}: {result.get('error') or 'Reconstruction failed'}. "
            "Try more overlapping views of a stationary object."
        )
    surface = Path(result["directory"]) / "surface"
    (surface.parent / "label.txt").write_text(label, encoding="utf-8")
    # Store a stable source key, never the user's original file paths. An empty key
    # distinguishes unrelated uploads named "shoes" from older untagged imports.
    shoes = Path("data/objects/shoes").resolve()
    sample = "shoes" if all(Path(path).resolve().parent == shoes for path in paths) else ""
    (surface.parent / "sample.txt").write_text(sample, encoding="utf-8")
    return surface


def saved_models(library=LIBRARY):
    return sorted(
        (
            p.parent
            for p in library.glob("*/job-*/surface/result.json")
            if (p.parent.parent / "label.txt").exists()
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def _lock(work):
    return FileLock(str(work) + ".lock", timeout=0)


def discard(work):
    """Only remove this app's private staging folders. Never follow a linked root."""
    if not re.fullmatch(r"work-[0-9a-f]{32}", work.name) or work.parent != LIBRARY / ".pending":
        return
    try:
        if work.resolve() != Path.cwd().resolve() / work or not work.is_dir():
            return
        with _lock(work):
            shutil.rmtree(work)
    except (Timeout, OSError):
        # Still running, or Windows has a file open. Retry on the next launch.
        return


def recover_imports():
    pending = LIBRARY / ".pending"
    for work in pending.glob("work-*"):
        discard(work)


def publish(work, surface):
    """Move only finished geometry, metrics and the raw cloud into the library."""
    ready = work / "ready"
    job = ready / surface.parent.name
    job.mkdir(parents=True)
    (surface.parent / "label.txt").rename(job / "label.txt")
    tag = surface.parent / "sample.txt"
    if tag.exists():
        tag.rename(job / tag.name)
    for cloud in (surface.parent / "objects").glob("*/point_cloud.npz"):
        dest = job / "objects" / cloud.parent.name
        dest.mkdir(parents=True)
        cloud.rename(dest / cloud.name)
    surface.rename(job / "surface")
    target = LIBRARY / ("import-" + work.name[5:])
    ready.rename(target)  # same filesystem, atomic publication
    return target / job.name / "surface"


def _worker(pipe, work, paths):
    with pipe:
        try:
            if paths is None:
                chosen = pick_photos()
                pipe.send(("picked", chosen))
                return
            if not paths:
                pipe.send(("cancel", None))
                return
            os.environ["MPLBACKEND"] = "Agg"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            try:
                with _lock(work):
                    folder = work / "objects" / ("upload-" + work.name[-8:])
                    folder.mkdir(parents=True)
                    surface = build(paths, folder, work / "jobs", lambda s: pipe.send(("progress", s)))
                    completed = publish(work, surface)
                    pipe.send(("progress", "4/4  Removing temporary files"))
            finally:
                discard(work)
            pipe.send(("done", completed))
        except Exception as exc:
            pipe.send(("error", str(exc)[:200] or type(exc).__name__))


class PhotoImport:
    """The file picker and the build run separately so selection can be reviewed."""

    def __init__(self):
        self.process = None
        self.error = self.status = ""
        self.started = None
        self.picked = None

    def start(self, paths=None):
        if self.process is not None:
            return
        self.error = ""
        self.status = "Choosing photos" if paths is None else "Preparing photos"
        self.started = None if paths is None else monotonic()
        self.picked = None
        pending = LIBRARY / ".pending"
        pending.mkdir(parents=True, exist_ok=True)
        self.output = pending / ("work-" + uuid4().hex)
        context = mp.get_context("spawn")
        self.pipe, sender = context.Pipe(duplex=False)
        self.process = context.Process(target=_worker, args=(sender, self.output, paths), daemon=True)
        try:
            self.process.start()
        except Exception:
            self.process = None
            self.pipe.close()
            raise
        finally:
            sender.close()

    def poll(self):
        if self.process is None:
            return
        while True:
            try:
                if not self.pipe.poll():
                    return
                kind, value = self.pipe.recv()
            except (EOFError, OSError):
                self.error = "Build stopped unexpectedly. Try fewer or smaller photos."
                self.close()
                return
            if kind == "progress":
                self.status = value
                continue
            if kind == "error":
                self.error = value
            if kind == "picked":
                self.picked = value
            self.close()
            return value if kind == "done" else None

    def close(self):
        if self.process is None:
            return
        if self.process.is_alive():
            self.process.terminate()
        self.process.join()
        self.process.close()
        self.process = None
        self.pipe.close()
        discard(self.output)
