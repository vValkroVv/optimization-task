"""Bounded process execution for Muon's distributed unit tests."""

import contextlib
import tempfile
import time
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch.distributed as dist
import torch.multiprocessing as mp


@contextlib.contextmanager
def file_rendezvous() -> Iterator[str]:
    """Keep a unique file-store path alive until every worker exits."""
    with tempfile.TemporaryDirectory() as folder:
        yield (Path(folder) / "store").as_uri()


def init_process_group(*args: Any, **kwargs: Any) -> None:
    kwargs.setdefault("timeout", timedelta(seconds=60))
    dist.init_process_group(*args, **kwargs)


def spawn_with_timeout(
    worker: Callable[..., None],
    *,
    args: tuple = (),
    nprocs: int,
    timeout: float = 180,
) -> None:
    """Bound worker execution itself, including startup and collective hangs."""
    context = mp.spawn(worker, args=args, nprocs=nprocs, join=False)
    assert context is not None
    deadline = time.monotonic() + timeout
    try:
        while not context.join(timeout=min(1, max(0, deadline - time.monotonic()))):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Distributed workers exceeded {timeout:g} seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
