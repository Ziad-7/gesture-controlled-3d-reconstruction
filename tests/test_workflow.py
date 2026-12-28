import json
from pathlib import Path

import pytest
from reconstruction.workflow import reconstruct


def test_input_failure_is_reported_and_runs_are_isolated(tmp_path):
    stages = []
    first = reconstruct(
        "nonexistent-photo-set", output=tmp_path, on_stage=stages.append
    )
    second = reconstruct("nonexistent-photo-set", output=tmp_path)
    assert stages == ["matching"]
    assert first["status"] == "failed"
    assert first["directory"] != second["directory"]
    assert first["mesh"] is first["cloud"] is None
    assert json.loads((Path(first["directory"]) / "summary.json").read_text()) == first


def test_name_cannot_escape_dataset(tmp_path):
    with pytest.raises(ValueError):
        reconstruct("../outside", output=tmp_path)


def test_upload_streams_all_pairs_with_same_sift_handoff(tmp_path):
    import cv2
    import numpy as np
    import yaml
    from reconstruction.r1.pipeline import match_upload, run_method
    from reconstruction.r1.preprocessing import load_images, preprocess_images
    from reconstruction.r2.inputs import load_pairs, load_views

    source = tmp_path / "objects" / "upload"
    source.mkdir(parents=True)
    (source / "import.json").write_text('{"fallback_focal_35mm": 28}')
    image = np.random.default_rng(1).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    for i in range(4):
        assert cv2.imwrite(str(source / f"{i}.png"), np.roll(image, i * 6, axis=1))
    config = yaml.safe_load(Path("config.yaml").read_text())
    config["max_image_size"] = 256
    output = tmp_path / "r1" / source.name
    events = []
    match_upload(source, output, config, events.append)
    assert events[3].endswith("4/4")
    assert events[-1].endswith("6/6")
    assert not (output / "ORB").exists()
    views = load_views(output, "SIFT", data=tmp_path)
    actual = list(load_pairs(output, "SIFT", views))
    images, names = load_images(source)
    _, gray, _ = preprocess_images(images, config)
    _, expected, _ = run_method(gray, names, "SIFT", config, tmp_path / "comparison")
    assert len(actual) == len(expected) == 6
    for pair, reference in zip(actual, expected):
        assert pair.ids == (reference["image1"], reference["image2"])
        np.testing.assert_array_equal(pair.indices[:, 0], reference["query_indices"])
        np.testing.assert_array_equal(pair.indices[:, 1], reference["train_indices"])
        np.testing.assert_allclose(pair.distances, reference["distances"])
