"""Real CPU/Gloo + DCP coverage for mid-epoch SFT loader resizing."""

import atexit
from collections import Counter
from datetime import timedelta
from itertools import islice
import json
from pathlib import Path
import time
import uuid
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp

from tests.unit_tests.test_sft_logical_batch import _write_rows
from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.config.schema.datasets.streaming.text.configs import (
    StreamingTextDatasetConfig,
    TextStreamConfig,
)
from torchtitan.datasets.streaming.text.dataloader import StreamingTextDataLoader
from torchtitan.distributed.data_world import DataWorld


def _loader(data_path, rank, world_size, namespace, *, logical, microbatch):
    config = StreamingTextDataLoader.Config(
        dataset=StreamingTextDatasetConfig(
            streams=[TextStreamConfig(local=str(data_path))],
            num_canonical_nodes=1,
            shuffle=False,
        ),
        sft_mode=True,
        logical_batch_size=logical,
        num_workers=0,
        persistent_workers=False,
        drop_last=True,
        infinite=False,
    )
    return config.build(
        data_world=DataWorld(
            rank=rank,
            world_size=world_size,
            local_rank=rank,
            local_world_size=world_size,
            shared_memory_namespace=namespace,
            process_group=dist.group.WORLD,
        ),
        tokenizer=SimpleNamespace(eos_id=2, bos_id=1),
        seq_len=8,
        local_batch_size=microbatch,
    )


def _row_ids(batch):
    inputs, _ = batch
    return [int(row) for row in inputs["input"][:, 0].tolist()]


def _rank_entrypoint(rank, world_size, store_path, phase, *args):
    from streaming.base.shared.memory import SharedMemory

    allocations, original_init = [], SharedMemory.__init__

    def track(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        allocations.append(self)

    SharedMemory.__init__ = track
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=45),
    )
    try:
        logical, microbatch = (4, 2) if phase == "resize" else (6, 1)
        loader = _loader(
            args[0], rank, world_size, args[1], logical=logical, microbatch=microbatch
        )
        required = (
            torch.arange(2)
            if phase == "source"
            else torch.full((2,), -1, dtype=torch.int64)
        )
        if phase != "source":
            manager = CheckpointManager.__new__(CheckpointManager)
            manager.checkpoint_adapter, manager.states, manager.pg = None, {}, None
            source = args[2] if phase == "resize" else args[3]
            manager.dcp_load(
                {"dataloader": loader, "required": required},
                source,
                False,
                False,
                is_model_part_of_load=True,
            )
        torch.testing.assert_close(required, torch.arange(2), rtol=0, atol=0)

        iterator = iter(loader)
        if phase == "reload":
            rows = [row for batch in iterator for row in _row_ids(batch)]
        else:
            steps = logical // microbatch
            rows = [row for batch in islice(iterator, steps) for row in _row_ids(batch)]
            if phase == "source":
                assert rows == list(range(3, 9))
                target = args[2]
            else:
                assert len(rows) == 4
                target = args[3]
            dcp.save({"dataloader": loader, "required": required}, checkpoint_id=target)
            iterator.close()

        result_name = {
            "source": "source.json",
            "resize": f"rank{rank}.json",
            "reload": "final.json",
        }[phase]
        (Path(args[4]) / result_name).write_text(
            json.dumps({"rows": rows, "required": required.tolist()}),
            encoding="utf-8",
        )
    finally:
        dist.destroy_process_group()
        for allocation in reversed(allocations):
            allocation.cleanup()
            atexit.unregister(allocation.cleanup)
        SharedMemory.__init__ = original_init


def _run_phase(tmp_path, name, world_size, phase, *args):
    context = mp.start_processes(
        _rank_entrypoint,
        args=(world_size, str(tmp_path / f"{name}.store"), phase, *args),
        nprocs=world_size,
        join=False,
        start_method="fork",
    )
    deadline = time.monotonic() + 60
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
            for process in context.processes:
                process.join(timeout=5)
            pytest.fail(f"Gloo phase {name} exceeded its 60 second deadline")
        if context.join(timeout=min(5, remaining)):
            return


def test_real_dcp_streaming_resize_1_to_2_to_1(tmp_path):
    data_path = tmp_path / "mds"
    _write_rows(data_path, 38)
    checkpoint_a, checkpoint_b = (
        str(tmp_path / name) for name in ("checkpoint_a", "checkpoint_b")
    )
    result_dir = tmp_path / "results"
    result_dir.mkdir()

    for name, world_size in (("source", 1), ("resize", 2), ("reload", 1)):
        _run_phase(
            tmp_path,
            name,
            world_size,
            name,
            str(data_path),
            f"gloo_resize_{uuid.uuid4().hex}_{name}",
            checkpoint_a,
            checkpoint_b,
            str(result_dir),
        )

    def read(name):
        return json.loads((result_dir / name).read_text(encoding="utf-8"))

    source, final = read("source.json"), read("final.json")
    ranks = [read(f"rank{rank}.json") for rank in range(2)]
    assert all(result["required"] == [0, 1] for result in ranks)
    assert final["required"] == [0, 1]
    rows = source["rows"] + [row for result in ranks for row in result["rows"]]
    assert Counter(rows + final["rows"]) == Counter(range(3, 41))
