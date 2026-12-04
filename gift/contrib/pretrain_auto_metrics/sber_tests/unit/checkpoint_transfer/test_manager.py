from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from node_runner.src.checkpoint_transfer.manager import GigaFSDPCheckpointTransfer
from node_runner.src.config_model import GigaFSDPCheckpointTransferConfig, GlobalsConfig

pytestmark = pytest.mark.unit


@pytest.fixture
def source():
    return Path("/nfs/model/step")


@pytest.fixture
def config():
    return GigaFSDPCheckpointTransferConfig(
        s3_uri="s3://bucket/prefix", upload_to_s3=True
    )


@pytest.fixture
def submitters(monkeypatch):
    mocks = MagicMock()
    monkeypatch.setattr(
        "node_runner.src.checkpoint_transfer.manager.CloudCheckpointTransfer",
        mocks.cloud,
    )
    monkeypatch.setattr(
        "node_runner.src.checkpoint_transfer.manager.SlurmCheckpointTransfer",
        mocks.slurm,
    )
    return mocks


@pytest.fixture
def transfer(monkeypatch):
    monkeypatch.setenv("RCLONE_REMOTE", "gigaeye-s3")
    return GigaFSDPCheckpointTransfer()


@pytest.mark.parametrize(
    ("is_slurm", "uri", "destination"),
    [
        (
            False,
            "s3://bucket/prefix",
            "gigaeye-s3:bucket/prefix/model_25686172e36cbc117af037945d3fb9c5/step",
        ),
        (
            True,
            "s3://gigaeye-pretrain-checkpoints/papaya/prefix",
            "papayaeye-papaya:prefix/model_25686172e36cbc117af037945d3fb9c5/step",
        ),
        (
            False,
            None,
            "gigaeye-s3:gigaeye-pretrain-checkpoints/gigafsdp_checkpoints/model_25686172e36cbc117af037945d3fb9c5/step",
        ),
        (
            True,
            None,
            "papayaeye-papaya:gigafsdp_checkpoints/model_25686172e36cbc117af037945d3fb9c5/step",
        ),
    ],
)
def test_submit(transfer, source, submitters, is_slurm, uri, destination):
    config = GigaFSDPCheckpointTransferConfig(s3_uri=uri, upload_to_s3=True)
    submitter, other = (
        (submitters.slurm, submitters.cloud)
        if is_slurm
        else (submitters.cloud, submitters.slurm)
    )

    transfer.start(source, config, "run", is_slurm=is_slurm)

    submitter.assert_called_once_with(source, destination, config, "run")
    submitter.return_value.submit.assert_called_once_with()
    other.assert_not_called()


@pytest.mark.parametrize("is_slurm", [False, True])
def test_disabled_transfer(transfer, source, submitters, is_slurm):
    config = GlobalsConfig().gigafsdp_checkpoint_transfer
    assert config.upload_to_s3 is False
    assert config.delete_from_nfs is False

    transfer.start(source, config, "run", is_slurm=is_slurm)

    submitters.cloud.assert_not_called()
    submitters.slurm.assert_not_called()


def test_timeout_without_retry(transfer, source, config, submitters):
    submitters.cloud.return_value.submit.side_effect = requests.Timeout("response lost")

    transfer.start(source, config, "run")

    submitters.cloud.assert_called_once_with(
        source,
        "gigaeye-s3:bucket/prefix/model_25686172e36cbc117af037945d3fb9c5/step",
        config,
        "run",
    )
    submitters.cloud.return_value.submit.assert_called_once_with()


def test_steps_share_destination(transfer, config, submitters):
    destination = "gigaeye-s3:bucket/prefix/model_25686172e36cbc117af037945d3fb9c5"

    for step in ("ep0_ba5", "ep0_ba10"):
        source = Path("/nfs/model") / step
        transfer.start(source, config, "run")
        submitters.cloud.assert_called_with(
            source, f"{destination}/{step}", config, "run"
        )

    assert submitters.cloud.call_count == 2
