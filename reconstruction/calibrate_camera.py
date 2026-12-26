"""Measure a camera from checkerboard photos and save it for one object.

    python -m reconstruction.calibrate_camera --make-board board.pdf
    python -m reconstruction.calibrate_camera mug path/to/checkerboard_photos
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from reconstruction.r2.inputs import capture_settings

INNER = (9, 6)  # inner corners of the printed board
PHOTOS = {".jpg", ".jpeg", ".png"}
MIN_BOARDS = 10
MAX_RMS = 0.5  # pixels when the photo is scaled to 1200 px on its long edge
MIN_COVERAGE = 0.6  # share of a 5 x 5 grid over the photo that contains corners
MAX_FOCAL_SIGMA = 1.0  # percent


def make_board(path, dpi=300):
    """Write an A4 landscape board with 25 mm squares, as PNG or PDF."""
    square = round(25 / 25.4 * dpi)
    page = np.full((round(210 / 25.4 * dpi), round(297 / 25.4 * dpi)), 255, np.uint8)
    rows, cols = INNER[1] + 1, INNER[0] + 1
    top, left = (page.shape[0] - rows * square) // 2, (page.shape[1] - cols * square) // 2
    for r in range(rows):
        for c in range(r % 2, cols, 2):
            y, x = top + r * square, left + c * square
            page[y : y + square, x : x + square] = 0
    Image.fromarray(page).save(path, dpi=(dpi, dpi), resolution=dpi)


def find_corners(gray):
    """Find the board on a small copy, then refine at full resolution."""
    scale = min(1.0, 1600 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCornersSB(small, INNER)
    if not found:
        return None
    # A resize maps pixel centers, hence the half pixel shifts.
    corners = ((corners.reshape(-1, 2) + 0.5) / scale - 0.5).astype(np.float32)
    grid = corners.reshape(INNER[1], INNER[0], 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=a), axis=2).min() for a in (0, 1))
    window = int(np.clip(spacing / 4, 2, 15))
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.001)
    return cv2.cornerSubPix(gray, corners, (window, window), (-1, -1), stop)


def fit(corners, size):
    board = np.zeros((INNER[0] * INNER[1], 3), np.float32)
    board[:, :2] = np.mgrid[: INNER[0], : INNER[1]].T.reshape(-1, 2)
    rms, K, dist, _, _, sigma, _, errors = cv2.calibrateCameraExtended(
        [board] * len(corners), corners, size, None, None, flags=cv2.CALIB_FIX_K3
    )
    return rms, K, dist.ravel(), 100 * sigma.ravel()[:2].max() / K[0, 0], errors.ravel()


def calibrate(folder):
    """Return the camera_info entry. Raise ValueError when it cannot be trusted."""
    corners, names, settings = [], [], {}
    for photo in sorted(Path(folder).iterdir()):
        if photo.suffix.lower() not in PHOTOS:
            continue
        # OpenCV turns photos upright, exactly like the reconstruction does.
        gray = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
        found = None if gray is None else find_corners(gray)
        if found is None:
            print("No complete board:", photo.name)
            continue
        settings[photo.name] = capture_settings(photo)
        corners.append(found)
        names.append(photo.name)
    if len(set(settings.values())) > 1:
        raise ValueError(
            "The board photos differ in size, orientation, lens or zoom. Use one setting:\n"
            + "\n".join(f"  {name}: {value}" for name, value in settings.items())
        )
    if len(corners) < MIN_BOARDS:
        raise ValueError(f"Found {len(corners)} boards, need at least {MIN_BOARDS}")
    size = next(iter(settings.values()))[0]
    rms, K, dist, sigma, errors = fit(corners, size)
    good = errors <= 3 * np.median(errors)
    if not good.all() and good.sum() >= MIN_BOARDS:
        print("Ignored blurred or bent boards:", [n for n, g in zip(names, good) if not g])
        corners = [c for c, g in zip(corners, good) if g]
        rms, K, dist, sigma, errors = fit(corners, size)
    cells = np.floor(np.vstack(corners).reshape(-1, 2) / size * 5).astype(int)
    coverage = len(np.unique(cells.clip(0, 4), axis=0)) / 25
    limit = MAX_RMS * max(size) / 1200
    if rms > limit:
        raise ValueError(f"RMS error {rms:.2f} px is above {limit:.2f}. Is the board flat and sharp?")
    if coverage < MIN_COVERAGE:
        raise ValueError(
            f"The boards cover {coverage:.0%} of the photo, need {MIN_COVERAGE:.0%}. "
            "Move the board into the corners and edges."
        )
    if sigma > MAX_FOCAL_SIGMA:
        raise ValueError(
            f"Focal length is uncertain by {sigma:.1f}%. Tilt the board more, in several directions."
        )
    return dict(
        original_width=size[0],
        original_height=size[1],
        camera_matrix=K.tolist(),
        distortion_coefficients=dist.tolist(),
        calibration=dict(
            capture=list(next(iter(settings.values()))[1:]),
            boards=len(corners),
            rms_px=round(float(rms), 4),
            coverage=round(coverage, 2),
            focal_sigma_percent=round(float(sigma), 4),
        ),
    )


def check_object(folder, entry):
    """Refuse a camera that differs from the one that photographed the object."""
    expected = [entry["original_width"], entry["original_height"]], entry["calibration"]["capture"]
    for photo in sorted(folder.iterdir()) if folder.is_dir() else []:
        if photo.suffix.lower() in PHOTOS:
            size, *capture = capture_settings(photo)
            if capture[-1] is None:  # No EXIF, so only the size can be compared
                capture = expected[1]
            if (list(size), capture) != expected:
                raise ValueError(
                    f"{photo.name} was taken with {list(size), capture}, the board with {expected}. "
                    "Size, orientation, lens and zoom must match."
                )


def save(name, entry, path):
    """Update one object in camera_info.json and keep everything else."""
    info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    info[name] = {**info.get(name, {}), **entry}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(info, indent=4), encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("object", nargs="?", help="Folder name in data/objects")
    parser.add_argument("photos", nargs="?", type=Path, help="Folder of board photos")
    parser.add_argument("--make-board", type=Path, metavar="FILE", help="Write a .png or .pdf to print")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    if args.make_board:
        make_board(args.make_board)
        print("Print this at any scale and tape it to something flat:", args.make_board)
        return 0
    if not args.object or not args.photos:
        parser.error("give an object name and a folder of board photos, or --make-board")
    if Path(args.object).name != args.object or args.object in {".", ".."}:
        parser.error("expected one object name")
    if not args.photos.is_dir():
        parser.error(f"missing folder: {args.photos}")
    try:
        entry = calibrate(args.photos)
        check_object(args.data / "objects" / args.object, entry)
    except ValueError as error:
        print("Not saved.", error)
        return 1
    path = args.data / "objects/camera_info.json"
    save(args.object, entry, path)
    print("Saved", args.object, "in", path, entry["calibration"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
