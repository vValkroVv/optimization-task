from pathlib import Path
from unittest.mock import MagicMock

import pytest

from node_runner.src.checkpoint_transfer.slurm import SlurmCheckpointTransfer
from node_runner.src.config_model import GigaFSDPCheckpointTransferConfig

pytestmark = pytest.mark.unit


@pytest.fixture
def transfer():
    return SlurmCheckpointTransfer(
        Path("/nfs/model/step"),
        "gigaeye-s3:bucket/model/step",
        GigaFSDPCheckpointTransferConfig(upload_to_s3=True),
        "run",
    )


@pytest.fixture
def rclone_job(monkeypatch):
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "o1")
    monkeypatch.setenv("SLURM_JOB_USER", "user")
    monkeypatch.setattr(
        "node_runner.src.checkpoint_transfer.slurm.build_metadata_callback",
        MagicMock(return_value="save metadata"),
    )
    rclone_job = MagicMock()
    rclone_job.return_value.submitted_job_id = "123"
    monkeypatch.setattr(
        "node_runner.src.checkpoint_transfer.slurm.RcloneCopyJob", rclone_job
    )
    return rclone_job


@pytest.mark.parametrize(
    ("delete", "destination"),
    [
        (False, "gigaeye-s3:bucket/model/step"),
        (True, "papayaeye-papaya:archive/model/step"),
    ],
)
def test_submit_step(transfer, rclone_job, delete, destination):
    transfer.config.delete_from_nfs = delete
    transfer.destination = destination

    result = transfer.submit()

    assert result == "123"
    rclone_job.assert_called_once_with(
        user_login="user",
        region="o1",
        delete_on_success=delete,
        exp_name="checkpoint-transfer-run",
        source_path="/nfs/model/step",
        destination_path=destination,
        exclude=["/artifacts/**"],
        time_limit="1-00:00:00",
        enable_auto_track=False,
        on_success_callback="save metadata",
    )
    rclone_job.return_value.submit.assert_called_once_with()


def test_missing_job_id(transfer, rclone_job):
    rclone_job.return_value.submitted_job_id = None

    with pytest.raises(RuntimeError, match="job ID"):
        transfer.submit()

    rclone_job.return_value.submit.assert_called_once_with()


def test_missing_cluster(transfer, rclone_job, monkeypatch):
    monkeypatch.delenv("SLURM_CLUSTER_NAME")

    with pytest.raises(ValueError, match="cluster and user"):
        transfer.submit()

    rclone_job.assert_not_called()
