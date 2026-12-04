from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from node_runner.src.checkpoint_transfer.cloud import CloudCheckpointTransfer
from node_runner.src.config_model import GigaFSDPCheckpointTransferConfig

pytestmark = pytest.mark.unit


@pytest.fixture
def transfer():
    return CloudCheckpointTransfer(
        Path("/nfs/model/step"),
        "gigaeye-s3:bucket/model/step",
        GigaFSDPCheckpointTransferConfig(upload_to_s3=True),
        "run",
    )


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setenv("MLS_NTB_WORKSPACE_NAME", "workspace")
    monkeypatch.setenv("JOB_DISPATCHER_BASE_URL", "https://jd.example/api")
    monkeypatch.setenv("JOB_DISPATCHER_TOKEN", "test-token")
    monkeypatch.delenv("PAM_QUEUE_NAME", raising=False)
    monkeypatch.delenv("PAM_PRIORITY_CLASS", raising=False)
    monkeypatch.setattr(
        "node_runner.src.checkpoint_transfer.cloud.build_metadata_callback",
        MagicMock(return_value="save metadata"),
    )
    post = MagicMock()
    post.return_value.json.return_value = {"pipeline_id": 123}
    monkeypatch.setattr("node_runner.src.checkpoint_transfer.cloud.requests.post", post)
    return post


@pytest.mark.parametrize(
    ("delete", "destination", "custom_env"),
    [
        (False, "gigaeye-s3:bucket/model/step", True),
        (True, "gigaeye-s3:bucket/model/step", True),
        (True, "papayaeye-papaya:archive/model/step", False),
    ],
)
def test_submit_step(transfer, post, monkeypatch, delete, destination, custom_env):
    transfer.config.delete_from_nfs = delete
    transfer.destination = destination
    expected_settings = {"workspace_name": "wm-train", "queue_name": "shared"}
    if custom_env:
        monkeypatch.setenv("PAM_QUEUE_NAME", "custom-queue")
        monkeypatch.setenv("PAM_PRIORITY_CLASS", "custom-priority")
        expected_settings = {
            "workspace_name": "workspace",
            "queue_name": "custom-queue",
            "priority_class": "custom-priority",
        }
    else:
        monkeypatch.delenv("MLS_NTB_WORKSPACE_NAME")

    result = transfer.submit()

    assert result == 123
    post.return_value.raise_for_status.assert_called_once_with()
    post.assert_called_once_with(
        "https://jd.example/api/single_job/s3_send",
        json={
            "directory": "/nfs/model/step",
            "s3_path": destination,
            "exclude": ["/artifacts/**"],
            "delete_on_success": delete,
            "size_only": True,
            "on_success_callback": "save metadata",
            "job_desc": "checkpoint-transfer-run",
            **expected_settings,
        },
        headers={"Authorization": "test-token"},
        timeout=30,
        verify=False,
    )


def test_missing_pipeline_id(transfer, post):
    post.return_value.json.return_value = {}

    with pytest.raises(ValueError, match="pipeline ID"):
        transfer.submit()


def test_request_failure(transfer, post):
    post.return_value.raise_for_status.side_effect = requests.HTTPError("rejected")

    with pytest.raises(requests.HTTPError):
        transfer.submit()

    post.assert_called_once()
    post.return_value.json.assert_not_called()


def test_destination_formats(monkeypatch):
    monkeypatch.setenv("RCLONE_REMOTE", "gigaeye-s3")
    accepted = [
        ("gigaeye-s3:bucket", "gigaeye-s3:bucket"),
        ("gigaeye-s3:bucket/archive/", "gigaeye-s3:bucket/archive/"),
        ("gigaeye-s3:bucket/archive?x=1#part", "gigaeye-s3:bucket/archive?x=1#part"),
        ("papayaeye-papaya:archive/", "papayaeye-papaya:archive/"),
        ("papayaeye-papaya:archive:part/", "papayaeye-papaya:archive:part/"),
    ]
    for uri, expected in accepted:
        config = GigaFSDPCheckpointTransferConfig(s3_uri=uri)
        assert config.s3_uri == uri
        assert config.get_s3_destination(False) == expected
        assert config.get_s3_destination(True) == expected

    rejected = [
        "s3:bucket/archive",
        "pa:pa:ya-lala",
        "https://bucket/archive",
        "/nfs/model/step",
        "bucket/archive",
    ]
    for uri in rejected:
        with pytest.raises(ValueError):
            GigaFSDPCheckpointTransferConfig(s3_uri=uri)


def test_delete_requires_upload():
    with pytest.raises(
        ValueError, match="delete_from_nfs=true requires upload_to_s3=true"
    ):
        GigaFSDPCheckpointTransferConfig(upload_to_s3=False, delete_from_nfs=True)

    config = GigaFSDPCheckpointTransferConfig(upload_to_s3=False, delete_from_nfs=False)
    assert config.upload_to_s3 is False
    assert config.delete_from_nfs is False


def test_custom_remote(monkeypatch):
    monkeypatch.setenv("RCLONE_REMOTE", "custom")
    config = GigaFSDPCheckpointTransferConfig(s3_uri="s3://bucket/archive")

    assert config.get_s3_destination(False) == "custom:bucket/archive"
    assert config.s3_uri == "s3://bucket/archive"


@pytest.mark.parametrize("uri", [None, ""])
def test_default_destination(monkeypatch, uri):
    monkeypatch.delenv("RCLONE_REMOTE", raising=False)
    config = GigaFSDPCheckpointTransferConfig(s3_uri=uri)

    assert (
        config.get_s3_destination(False)
        == "gigaeye-s3:gigaeye-pretrain-checkpoints/gigafsdp_checkpoints"
    )
    assert config.get_s3_destination(True) == "papayaeye-papaya:gigafsdp_checkpoints"


@pytest.mark.parametrize(
    ("uri", "cloud", "slurm"),
    [
        (
            "s3://gigaeye-pretrain-checkpoints/papaya/my-checkpoints",
            "gigaeye-s3:gigaeye-pretrain-checkpoints/papaya/my-checkpoints",
            "papayaeye-papaya:my-checkpoints",
        ),
        (
            "s3://gigaeye-pretrain-checkpoints/papaya",
            "gigaeye-s3:gigaeye-pretrain-checkpoints/papaya",
            "papayaeye-papaya:",
        ),
    ],
)
def test_s3_destination_mapping(monkeypatch, uri, cloud, slurm):
    monkeypatch.delenv("RCLONE_REMOTE", raising=False)
    config = GigaFSDPCheckpointTransferConfig(s3_uri=uri)

    assert config.get_s3_destination(False) == cloud
    assert config.get_s3_destination(True) == slurm
    assert config.s3_uri == uri


@pytest.mark.parametrize(
    "uri",
    ["s3://bucket/path", "s3://gigaeye-pretrain-checkpoints/papaya-other/path"],
)
def test_slurm_rejects_other_roots(uri):
    config = GigaFSDPCheckpointTransferConfig(s3_uri=uri)

    with pytest.raises(ValueError, match="Slurm S3 URI"):
        config.get_s3_destination(True)
