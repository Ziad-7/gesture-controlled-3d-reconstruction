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
