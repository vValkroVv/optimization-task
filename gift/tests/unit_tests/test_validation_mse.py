"""Element-weighted validation through the real Validator and loss."""

import math
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from torchtitan.components.loss import MSELoss
from torchtitan.components.validate import Validator
from torchtitan.config import ParallelismConfig
from torchtitan.tools import utils


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, inputs, **kwargs):
        return inputs


def validate(batches, mesh=None):
    metrics = SimpleNamespace(log_validation=Mock())
    validator = Validator(
        Validator.Config(steps=len(batches)),
        parallelism=ParallelismConfig(),
        dp_world_size=1 if mesh is None else mesh.size(),
        dp_rank=0,
        tokenizer=None,
        parallel_dims=SimpleNamespace(
            pp_enabled=False,
            cp_enabled=False,
            dp_enabled=mesh is not None,
            dp_cp_enabled=mesh is not None,
            get_mesh=lambda name: mesh,
            get_optional_mesh=lambda name: mesh,
        ),
        loss_fn=MSELoss.Config().build(),
        validation_context=nullcontext,
        metrics_processor=metrics,
        seq_len=256,
        local_batch_size=1,
    )
    validator._validation_dataloader = batches
    validator.validate([Model()], step=7)
    return metrics.log_validation.call_args.kwargs["loss"]


def batch(shape, value=1.0, label=0.0):
    return (
        {
            "input": torch.full(shape, value, dtype=torch.float16),
            "token_mask": torch.ones((), dtype=torch.bool).expand(shape),
            "pre_shift_target_counts": torch.full(
                (shape[0],), math.prod(shape[1:]), dtype=torch.int64
            ),
        },
        torch.full(shape, label, dtype=torch.float16),
    )


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(utils, "device_type", "cpu")


def test_fp16_element_mean():
    assert validate([batch((1, 256, 256))]) == 1.0


def test_unequal_batches_and_negative_100_is_a_label():
    assert validate(
        [batch((1, 2, 3), 2), batch((2, 1, 2), -99, -100)]
    ) == pytest.approx(2.8)


def test_count_above_float32_exact_integer_range(monkeypatch):
    # Expanded views make the actual >2**24-element count cheap to construct.
    n = 2**24 + 1
    labels = torch.zeros(()).expand(1, n)
    inputs = torch.ones(()).expand_as(labels)
    # Isolate counting from allocation of an unnecessary 64 MiB squared-error buffer.
    monkeypatch.setattr(
        MSELoss, "__call__", lambda self, pred, target, **kw: torch.tensor(1.0)
    )
    assert (
        validate(
            [
                (
                    {
                        "input": inputs,
                        "token_mask": torch.ones((), dtype=torch.bool).expand_as(
                            labels
                        ),
                        "pre_shift_target_counts": torch.tensor([n], dtype=torch.int64),
                    },
                    labels,
                )
            ]
        )
        == 1.0 / n
    )


def _distributed(rank, rendezvous, output):
    utils.device_type = "cpu"
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=40),
    )
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("batch",))
        # Unequal rank and validation-window populations must pool sums/counts.
        result = validate([batch((rank + 1, 2, 3), rank + 1)], mesh)
        assert result == pytest.approx(3.0)
        n = 2**24 + rank + 1
        large = torch.ones(()).expand(1, n)
        original_call = MSELoss.__call__
        MSELoss.__call__ = lambda self, pred, target, **kw: torch.tensor(1.0)
        try:
            assert validate(
                [
                    (
                        {
                            "input": large,
                            "token_mask": torch.ones((), dtype=torch.bool).expand_as(
                                large
                            ),
                            "pre_shift_target_counts": torch.tensor(
                                [n], dtype=torch.int64
                            ),
                        },
                        torch.zeros(()).expand_as(large),
                    )
                ],
                mesh,
            ) == 2.0 / (2**25 + 3)
        finally:
            MSELoss.__call__ = original_call
        from pathlib import Path

        Path(output, str(rank)).write_text("PASS")
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo(tmp_path):
    import torch.multiprocessing as mp

    # Parent runner supplies a short TMPDIR to stay within AF_UNIX limits.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="mse-") as directory:
        output = directory
        mp.start_processes(
            _distributed,
            args=(f"file://{directory}/pg", output),
            nprocs=2,
            join=True,
            start_method="fork",
        )
        from pathlib import Path

        assert all(Path(output, str(rank)).read_text() == "PASS" for rank in range(2))
