import json
import shlex
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from node_runner.src.checkpoint_transfer.metadata import (
    CheckpointTransferMetadata,
    build_metadata_callback,
)

pytestmark = pytest.mark.unit


def test_save_metadata(tmp_path):
    metadata = CheckpointTransferMetadata(str(tmp_path / "step"), "s3://bucket/step")

    metadata.save()

    path = tmp_path / "step/artifacts/where_is_my_step.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "source_nfs_path": str(tmp_path / "step"),
        "s3_uri": "s3://bucket/step",
        "error": "",
    }
    assert list(path.parent.iterdir()) == [path]


def test_failed_write_keeps_metadata(tmp_path, monkeypatch):
    metadata = CheckpointTransferMetadata(str(tmp_path), "s3://bucket/step")
    path = tmp_path / "artifacts" / f"where_is_my_{tmp_path.name}.json"
    path.parent.mkdir()
    path.write_text("previous metadata", encoding="utf-8")
    write_text = Path.write_text

    def fail_write(temporary, text, *, encoding):
        write_text(temporary, "partial metadata", encoding=encoding)
        raise OSError("NFS unavailable")

    monkeypatch.setattr(Path, "write_text", fail_write)

    with pytest.raises(OSError, match="NFS unavailable"):
        metadata.save()

    assert path.read_text(encoding="utf-8") == "previous metadata"
    assert list(path.parent.iterdir()) == [path]


def test_callback_quotes_paths(monkeypatch):
    source = Path("/nfs/a 'quoted'\nstep")
    destination = "remote:bucket/$(touch forbidden)"
    monkeypatch.setattr(Path, "read_text", MagicMock(return_value=""))
    constructor = MagicMock()

    callback = build_metadata_callback(source, destination)
    command = shlex.split(callback)
    exec(command[2], {"CheckpointTransferMetadata": constructor})

    assert command[:2] == ["python3", "-c"]
    constructor.assert_called_once_with(str(source), destination)
    constructor.return_value.save.assert_called_once_with()
