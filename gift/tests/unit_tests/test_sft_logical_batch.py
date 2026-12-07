"""Logical SFT collation, row slicing and checkpoint replay use real MDS data."""

import atexit
from itertools import islice
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from streaming.base import MDSWriter

from tests.utils import make_loss_metadata
from torchtitan.config.schema.datasets.streaming.text.configs import (
    StreamingTextDatasetConfig,
    TextStreamConfig,
)
from torchtitan.datasets.streaming.text.dataloader import StreamingTextDataLoader
from torchtitan.distributed.data_world import DataWorld


@pytest.fixture(autouse=True)
def _clean_shared_memory(monkeypatch):
    from streaming.base.shared.memory import SharedMemory

    allocations = []
    original = SharedMemory.__init__

    def track(self, *args, **kwargs):
        original(self, *args, **kwargs)
        allocations.append(self)

    monkeypatch.setattr(SharedMemory, "__init__", track)
    yield
    for allocation in reversed(allocations):
        allocation.cleanup()
        atexit.unregister(allocation.cleanup)


def _write_rows(path, count):
    widths = [8, 2, 3, 4, 2, 3, 2]
    with MDSWriter(
        out=str(path),
        columns={
            "tokens": "bytes",
            "labels": "bytes",
            "dtype": "int8",
            "seq_length": "int64",
        },
    ) as writer:
        for row in range(count):
            width = widths[row % len(widths)]
            tokens = np.full(width, row + 3, dtype=np.int64)
            labels = tokens.copy()
            labels[-1] = -100
            writer.write(
                dict(
                    tokens=tokens.tobytes(),
                    labels=labels.tobytes(),
                    dtype=2,
                    seq_length=width - 1,
                )
            )


def _loader(
    path,
    *,
    logical=6,
    microbatch=1,
    drop_last=True,
    infinite=False,
    workers=0,
    rank=0,
    degree=1,
    persistent=False,
    shuffle=False,
    canonical_nodes=1,
):
    config = StreamingTextDataLoader.Config(
        dataset=StreamingTextDatasetConfig(
            streams=[TextStreamConfig(local=str(path))],
            num_canonical_nodes=canonical_nodes,
            shuffle=shuffle,
        ),
        sft_mode=True,
        logical_batch_size=logical,
        num_workers=workers,
        persistent_workers=persistent,
        drop_last=drop_last,
        infinite=infinite,
    )
    loader = config.build(
        data_world=DataWorld(rank=rank, world_size=degree),
        tokenizer=SimpleNamespace(eos_id=2, bos_id=1),
        seq_len=8,
        local_batch_size=microbatch,
    )
    if workers:
        # Forking a process that already owns streaming download threads can
        # deadlock during worker shutdown; spawn also verifies picklability.
        loader._loader.multiprocessing_context = "spawn"
    return loader


def _values(batch):
    inputs, labels = batch
    return {name: tensor.tolist() for name, tensor in inputs.items()}, labels.tolist()


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_logical_size_rejects_invalid_values(size):
    with pytest.raises(
        ValueError, match="logical_batch_size must be a positive integer"
    ):
        StreamingTextDataLoader.Config(sft_mode=True, logical_batch_size=size)


def test_logical_size_requires_sft_and_microbatch_divisibility(tmp_path):
    with pytest.raises(ValueError, match="requires sft_mode"):
        StreamingTextDataLoader.Config(logical_batch_size=6)
    with pytest.raises(ValueError, match="divisible by local_batch_size"):
        _loader(tmp_path, logical=3, microbatch=2)


def test_six_microbatches_match_one_logical_collation_and_keep_metadata(tmp_path):
    _write_rows(tmp_path, 6)
    loader = _loader(tmp_path)
    iterator = iter(loader)
    first = next(iterator)
    # Upstream counts full label rows before the adapter emits the first view.
    assert loader._loader.num_samples_yielded == 6
    assert loader.dataset.batch_size == loader._loader.batch_size == 6
    batches = [first, *iterator]
    assert len(batches) == 6
    expected_inputs, expected_labels = next(iter(_loader(tmp_path, microbatch=6)))
    assert set(expected_inputs) == {
        "input",
        "positions",
        "token_mask",
        "token_labels_mask",
        "pre_shift_target_counts",
    }
    for name, expected in expected_inputs.items():
        actual = torch.cat([inputs[name] for inputs, _ in batches])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.cat([labels for _, labels in batches]), expected_labels, rtol=0, atol=0
    )
    assert expected_inputs["token_mask"].sum(-1).tolist() == [7, 1, 2, 3, 1, 2]
    assert expected_inputs["pre_shift_target_counts"].tolist() == [7, 1, 2, 3, 1, 2]
    assert all(labels.shape == (1, 8) for _, labels in batches)
    state = loader.state_dict()
    assert state["dp_rank_0"]["sample_in_epoch"] == 6
    assert "logical_batch" not in state


def test_optimizer_boundary_resume_preserves_native_rows_at_either_batch_width(
    tmp_path,
):
    _write_rows(tmp_path, 13)
    loader = _loader(tmp_path)
    iterator = iter(loader)
    assert len(list(islice(iterator, 6))) == 6
    state = loader.state_dict()
    assert "logical_batch" not in state
    expected = [_values(batch) for batch in iterator]
    assert len(expected) == 6  # The thirteenth row is dropped at logical width.
    resumed = _loader(tmp_path)
    resumed.load_state_dict(state)
    assert [_values(batch) for batch in resumed] == expected
    unsliced = _loader(tmp_path, logical=None)
    unsliced.load_state_dict(state)
    assert len(list(unsliced)) == 7


@pytest.mark.parametrize("workers", [0, 2])
def test_full_optimizer_boundary_continues_across_epoch(tmp_path, workers):
    _write_rows(tmp_path, 7)
    loader = _loader(tmp_path, microbatch=2, infinite=True, workers=workers)
    iterator = iter(loader)
    consumed = list(islice(iterator, 6))
    assert [len(labels) for _, labels in consumed] == [2] * 6
    state = loader.state_dict()
    expected = [_values(batch) for batch in islice(iterator, 9)]
    resumed = _loader(tmp_path, microbatch=2, infinite=True, workers=workers)
    resumed.load_state_dict(state)
    assert [_values(batch) for batch in islice(iter(resumed), 9)] == expected
    iterator.close()


def test_sft_rejects_partial_row_batches():
    with pytest.raises(ValueError, match="requires drop_last=True"):
        StreamingTextDataLoader.Config(sft_mode=True, drop_last=False)
    config = StreamingTextDataLoader.Config(sft_mode=True)
    config.drop_last = False
    with pytest.raises(ValueError, match="requires drop_last=True"):
        config.build(
            data_world=DataWorld(rank=0, world_size=1),
            tokenizer=None,
            seq_len=8,
            local_batch_size=1,
        )


def test_collated_full_batch_and_microbatches_have_equal_loss_and_gradients(tmp_path):
    from torchtitan.components.loss import CrossEntropyLoss

    _write_rows(tmp_path, 6)
    torch.manual_seed(31)
    model = torch.nn.Sequential(torch.nn.Embedding(16, 7), torch.nn.Linear(7, 16))
    reference = torch.nn.Sequential(torch.nn.Embedding(16, 7), torch.nn.Linear(7, 16))
    reference.load_state_dict(model.state_dict())
    loss = CrossEntropyLoss.Config().build()
    total = torch.zeros(())
    loss.execution_scale = 1 / 6
    for inputs, labels in _loader(tmp_path):
        metadata = make_loss_metadata(labels, counts=inputs["pre_shift_target_counts"])
        value = loss(model(inputs["input"]), labels, batch_metadata=metadata)
        total += value.detach()
        value.backward()
    inputs, labels = next(iter(_loader(tmp_path, microbatch=6)))
    metadata = make_loss_metadata(labels, counts=inputs["pre_shift_target_counts"])
    loss.execution_scale = 1.0
    expected = loss(reference(inputs["input"]), labels, batch_metadata=metadata)
    expected.backward()
    torch.testing.assert_close(total, expected)
    for actual, expected_parameter in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(
            actual.grad, expected_parameter.grad, atol=1e-7, rtol=1e-5
        )


@pytest.mark.parametrize(
    "global_batch,microbatch,degree,error",
    [
        (4, 1, 1, ValueError),
        (-1, 1, 1, ValueError),
        (5, 2, 1, AssertionError),
        (12, 1, 2, RuntimeError),
    ],
)
def test_trainer_rejects_logical_size_different_from_optimizer_batch(
    monkeypatch, global_batch, microbatch, degree, error
):
    from tests.unit_tests.sft_config_helpers import gift_3_5_debugmodel_sft
    from torchtitan import trainer as module

    config = gift_3_5_debugmodel_sft()
    config.dataloader.logical_batch_size = 6
    config.training.local_batch_size = microbatch
    config.training.global_batch_size = global_batch
    # Stop real Trainer construction at the batch guard; model math is tested
    # separately above, and this case must not allocate distributed resources.
    model = torch.nn.Linear(2, 2)
    model.verify_module_protocol = Mock()
    owner = SimpleNamespace(
        prepare_config=Mock(), get_nparams_and_flops=lambda *args: (6, 12)
    )
    model_config = config.model_spec.model
    monkeypatch.setattr(type(model_config), "owner", lambda self: owner)
    monkeypatch.setattr(type(model_config), "build", lambda self: model)
    config.model_spec = SimpleNamespace(
        name="guard",
        flavor="cpu",
        to_dict=lambda: {},
        model=model_config,
    )
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(module, "build_sharding_backend", Mock())
    monkeypatch.setattr(module.utils, "device_type", "cpu")
    monkeypatch.setattr(
        module.utils, "device_module", SimpleNamespace(set_device=Mock())
    )
    monkeypatch.setattr(module.utils, "GarbageCollection", Mock())
    monkeypatch.setattr(module.dist_utils, "set_determinism", Mock())
    monkeypatch.setattr(
        module.Trainer,
        "init_distributed",
        lambda self: SimpleNamespace(
            dp_enabled=degree > 1,
            get_mesh=lambda name: SimpleNamespace(
                size=lambda: degree, get_local_rank=lambda: 0
            ),
        ),
    )
    monkeypatch.setattr(module, "has_quantization", lambda config: False)
    monkeypatch.setattr(module, "fp8_flops_fraction", lambda *args: 0)
    monkeypatch.setattr(
        type(config.metrics),
        "build",
        lambda *args, **kwargs: SimpleNamespace(
            color=SimpleNamespace(blue="", red="", reset="")
        ),
    )

    trace_span = module.sl.log_trace_span

    def stop_after_batch_guard(name):
        if name == "model_parallelism_init":
            raise RuntimeError("batch guard accepted")
        return trace_span(name)

    monkeypatch.setattr(module.sl, "log_trace_span", stop_after_batch_guard)
    match = (
        "must equal the per-rank optimizer"
        if error is ValueError
        else "must be multiple"
        if error is AssertionError
        else "batch guard accepted"
    )
    with pytest.raises(error, match=match):
        module.Trainer(config)


@pytest.mark.parametrize("microbatch", [0, -1])
def test_invalid_microbatch_rejected_before_division(tmp_path, microbatch):
    with pytest.raises(ValueError, match="local_batch_size must be positive"):
        _loader(tmp_path, microbatch=microbatch)


@pytest.mark.parametrize(
    "obsolete",
    [
        {"logical_batch": {}},
        {"data_geometry": "{}"},
        {"dp_rank_0": {"sft_resume": "{}"}},
    ],
)
def test_partial_legacy_state_fails_explicitly(tmp_path, obsolete):
    _write_rows(tmp_path, 12)
    loader = _loader(tmp_path)
    state = loader.state_dict()
    for key, value in obsolete.items():
        if key == "dp_rank_0":
            state[key].update(value)
        else:
            state[key] = value
    with pytest.raises(ValueError, match="(?i)legacy|unsupported|optimizer boundary"):
        loader.load_state_dict(state)


def test_required_tensor_load_remains_strict(tmp_path):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.api import CheckpointException
    from torchtitan.components.checkpoint import CheckpointManager

    data = tmp_path / "mds"
    _write_rows(data, 12)
    loader = _loader(data)
    iterator = iter(loader)
    list(islice(iterator, 6))
    checkpoint = str(tmp_path / "checkpoint")
    dcp.save({"dataloader": loader}, checkpoint_id=checkpoint)
    manager = CheckpointManager.__new__(CheckpointManager)
    manager.checkpoint_adapter, manager.states, manager.pg = None, {}, None
    with pytest.raises(
        CheckpointException, match="Missing key in checkpoint state_dict: required"
    ):
        manager.dcp_load(
            {"dataloader": _loader(data), "required": torch.zeros(2)},
            checkpoint,
            False,
            False,
            is_model_part_of_load=False,
        )
    iterator.close()


@pytest.mark.parametrize(
    "obsolete",
    [
        {"logical_batch": {"rows_consumed": 1}},
        {"data_geometry": "{}"},
        {"dp_rank_0": {"sft_resume": "{}"}},
    ],
)
def test_dcp_rejects_obsolete_partial_state_before_loading(tmp_path, obsolete):
    import torch.distributed.checkpoint as dcp
    from torchtitan.components.checkpoint import CheckpointManager

    data = tmp_path / "mds"
    _write_rows(data, 12)
    state = _loader(data).state_dict()
    for key, value in obsolete.items():
        if key == "dp_rank_0":
            state[key].update(value)
        else:
            state[key] = value
    checkpoint = str(tmp_path / "obsolete")
    dcp.save({"dataloader": state}, checkpoint_id=checkpoint)
    manager = CheckpointManager.__new__(CheckpointManager)
    manager.checkpoint_adapter, manager.states, manager.pg = None, {}, None
    with pytest.raises(ValueError, match="(?i)legacy|unsupported|optimizer boundary"):
        manager.dcp_load(
            {"dataloader": _loader(data)},
            checkpoint,
            False,
            False,
            is_model_part_of_load=False,
        )
