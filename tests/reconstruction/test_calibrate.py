import json

import cv2
import numpy as np
import pytest
from PIL import Image

from reconstruction import calibrate_camera as cc
from reconstruction.r2.inputs import calibration

SIZE = (900, 1200)
K = np.array([[1000.0, 0, 440], [0, 1005, 610], [0, 0, 1]])
DIST = np.array([0.08, -0.12, 0.001, -0.001])


def photograph(board, tilt, turn, spin, x, y, z):
    """Render the printed page (297 x 210 mm) through the camera above."""
    w, h = SIZE
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    pixels = np.dstack([u, v]).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(pixels, K, DIST).reshape(-1, 2)
    R = cv2.Rodrigues(np.array([tilt, turn, 0.0]))[0] @ cv2.Rodrigues(np.array([0, 0, spin]))[0]
    # The page plane is Z = 0, so rays map to it through a homography.
    H = np.linalg.inv(np.column_stack([R[:, :2], [x, y, z]]))
    page = np.column_stack([rays, np.ones(len(rays))]) @ H.T
    page = page[:, :2] / page[:, 2:]
    scale = board.shape[1] / 297
    at = (page + [148.5, 105]) * scale - 0.5
    maps = at.reshape(h, w, 2).astype(np.float32)
    image = cv2.remap(board, maps, None, cv2.INTER_AREA, borderValue=128)
    return cv2.GaussianBlur(image, (0, 0), 0.8)


@pytest.fixture(scope="module")
def shots(tmp_path_factory):
    path = tmp_path_factory.mktemp("board") / "board.png"
    cc.make_board(path)
    page = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    page = cv2.resize(page, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(4)
    poses = []
    for x in (-75, 75):
        for y in (-150, -50, 50, 150):
            for _ in range(2):
                tilt, turn = rng.uniform(-0.6, 0.6, 2)
                poses.append((tilt, turn, np.pi / 2 + rng.uniform(-0.1, 0.1), x, y, 480))
    return page, [photograph(page, *p) for p in poses]


def write(folder, images, exif=None):
    folder.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        Image.fromarray(image).save(folder / f"{i:02}.jpg", quality=95, exif=exif or Image.Exif())
    return folder


def test_recovers_camera_and_keeps_other_entries(shots, tmp_path):
    info = tmp_path / "data/objects/camera_info.json"
    info.parent.mkdir(parents=True)
    info.write_text(json.dumps({"other": {"focal_35mm": 24}, "mug": {"camera_make": "X"}}))
    # Phones store sideways pixels plus an orientation flag. K must fit the upright photo.
    exif = Image.Exif()
    exif[274] = 6
    sideways = [np.rot90(s) for s in shots[1]]
    folder = write(tmp_path / "boards", sideways, exif)
    assert cc.main(["mug", str(folder), "--data", str(tmp_path / "data")]) == 0
    saved = json.loads(info.read_text())
    assert saved["other"] == {"focal_35mm": 24}
    assert saved["mug"]["camera_make"] == "X"
    assert [saved["mug"]["original_width"], saved["mug"]["original_height"]] == list(SIZE)
    np.testing.assert_allclose(saved["mug"]["camera_matrix"], K, atol=3)
    np.testing.assert_allclose(saved["mug"]["distortion_coefficients"][:2], DIST[:2], atol=0.02)
    matrix, source = calibration(folder / "00.jpg", saved["mug"])
    assert source == "calibration" and matrix[0, 0] == saved["mug"]["camera_matrix"][0][0]
    # The same camera held the other way needs its own calibration.
    Image.fromarray(shots[1][0].T).save(tmp_path / "landscape.jpg")
    with pytest.raises(ValueError, match="differs"):
        calibration(tmp_path / "landscape.jpg", saved["mug"])


def test_refuses_poor_sets(shots, tmp_path, monkeypatch):
    page, images = shots
    with pytest.raises(ValueError, match="Found 5 boards"):
        cc.calibrate(write(tmp_path / "few", images[:5]))
    centered = [photograph(page, a, b, np.pi / 2, 0, 0, 900) for a in (-0.5, 0, 0.5) for b in (-0.5, -0.1, 0.1, 0.5)]
    with pytest.raises(ValueError, match="cover"):
        cc.calibrate(write(tmp_path / "center", centered))
    with pytest.raises(ValueError, match="differ in size"):
        cc.calibrate(write(tmp_path / "mixed", images[:10] + [cv2.resize(images[0], None, fx=0.8, fy=0.8)]))
    monkeypatch.setattr(cc, "MAX_RMS", 0.001)
    with pytest.raises(ValueError, match="RMS"):
        cc.calibrate(write(tmp_path / "rms", images))


def test_failed_calibration_changes_nothing(shots, tmp_path):
    info = tmp_path / "data/objects/camera_info.json"
    info.parent.mkdir(parents=True)
    info.write_text('{"mug": {"focal_35mm": 24}}')
    folder = write(tmp_path / "few", shots[1][:3])
    assert cc.main(["mug", str(folder), "--data", str(tmp_path / "data")]) == 1
    assert info.read_text() == '{"mug": {"focal_35mm": 24}}'


def test_object_photos_must_match(shots, tmp_path):
    folder = write(tmp_path / "boards", shots[1])
    write(tmp_path / "data/objects/mug", [np.zeros((400, 300), np.uint8)])
    assert cc.main(["mug", str(folder), "--data", str(tmp_path / "data")]) == 1
    assert not (tmp_path / "data/objects/camera_info.json").exists()


def test_pdf_board(tmp_path):
    assert cc.main(["--make-board", str(tmp_path / "board.pdf")]) == 0
    assert (tmp_path / "board.pdf").read_bytes().startswith(b"%PDF")
