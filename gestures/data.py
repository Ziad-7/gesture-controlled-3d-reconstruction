"""Shared image loading, split validation and preprocessing."""
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

COMMANDS = ("rotate_left", "rotate_right", "zoom_in", "zoom_out", "reset", "no_command")
PILOT = ("fist", "open_palm", "ok", "three", "three2", "no_command")


@dataclass(frozen=True)
class Example:
    path: Path
    label: str
    group: str
    name: str


def read_splits(manifest, pilot=False):
    labels = PILOT if pilot else COMMANDS
    splits = {"train": [], "val": []}
    if not pilot:
        splits["test"] = []
    groups, seen, hashes = {}, set(), set()
    digest = hashlib.sha256(manifest.read_bytes())
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"path", "label", "split", "group"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest requires path,label,split,group")
        for line, row in enumerate(reader, 2):
            name, label, split, group = [(row[k] or "").strip() for k in ("path", "label", "split", "group")]
            if not name or label not in labels or split not in splits or not group:
                raise ValueError(f"Invalid manifest row {line}: {row}")
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Group crosses splits: {group}")
            path = (manifest.parent / name).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            checksum = hashlib.sha256(path.read_bytes()).digest()
            if path in seen or checksum in hashes:
                raise ValueError(f"Duplicate image: {path}")
            seen.add(path)
            hashes.add(checksum)
            digest.update(checksum)
            splits[split].append(Example(path, label, group, name))
    for split, rows in splits.items():
        missing = set(labels) - {r.label for r in rows}
        if not rows or (missing and not (pilot and split == "val")):
            raise ValueError(f"{split} missing classes: {sorted(missing)}")
    return labels, splits, digest.hexdigest()


def load_image(path):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot decode {path}")
    return frame


def validate_frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
            frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
        raise ValueError("Expected a nonempty H x W x 3 uint8 BGR frame")


def square(frame, size):
    validate_frame(frame)
    h, w = frame.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x, y = (size - new_w) // 2, (size - new_h) // 2
    return cv2.copyMakeBorder(resized, y, size - new_h - y, x, size - new_w - x,
                              cv2.BORDER_CONSTANT, value=(104, 116, 124))
