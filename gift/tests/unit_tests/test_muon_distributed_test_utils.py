"""Mock worker hangs and failures without launching native subprocesses."""

from types import SimpleNamespace
from typing import NoReturn

import pytest

from tests.unit_tests import muon_distributed_test_utils as helpers


class WorkerProcess:
    def __init__(self) -> None:
        self.alive = True
        self.terminated = False
        self.killed = False

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.alive = False

    def join(self, *, timeout: float | None) -> None:
        pass


def test_hung_workers_are_terminated_and_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = WorkerProcess()
    context = SimpleNamespace(processes=[process], join=lambda **kwargs: False)
    monkeypatch.setattr(helpers.mp, "spawn", lambda *args, **kwargs: context)
    times = iter([0, 0, 2])
    monkeypatch.setattr(helpers.time, "monotonic", lambda: next(times))
    with pytest.raises(TimeoutError, match="exceeded"):
        helpers.spawn_with_timeout(lambda rank: None, nprocs=1, timeout=1)
    assert process.terminated
    assert process.killed
    assert not process.alive


def test_worker_failure_is_propagated_and_remaining_workers_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = WorkerProcess()

    def failure(**kwargs: object) -> NoReturn:
        raise RuntimeError("worker failed")

    context = SimpleNamespace(processes=[process], join=failure)
    monkeypatch.setattr(helpers.mp, "spawn", lambda *args, **kwargs: context)
    with pytest.raises(RuntimeError, match="worker failed"):
        helpers.spawn_with_timeout(lambda rank: None, nprocs=1)
    assert process.terminated
    assert process.killed


def test_file_rendezvous_gives_a_new_store_for_each_spawn_and_removes_it() -> None:
    """Two rendezvous at the same time have different stores, and no port."""
    from pathlib import Path

    with helpers.file_rendezvous() as first, helpers.file_rendezvous() as second:
        assert first != second
        assert all(url.startswith("file://") for url in (first, second))
        stores = [Path(url.removeprefix("file://")) for url in (first, second)]
        for store in stores:
            # The first worker makes the store file.
            assert store.parent.is_dir() and not store.exists()
    assert not any(store.parent.exists() for store in stores)
