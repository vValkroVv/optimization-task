"""Stream ordering checks without initializing CUDA."""

from __future__ import annotations

import contextlib
from unittest.mock import MagicMock

import pytest
import torch

from torchtitan.components.muon.muon import Muon
from torchtitan.components.muon.routing import WaveTable
from torchtitan.components.muon.streams import MuonStreams


def test_cuda_transfer_reuses_comm_stream_and_waits_for_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace = []
    compute, comm = MagicMock(), MagicMock()
    source, output = MagicMock(), MagicMock()
    source.device = torch.device("cuda:0")
    output.device = source.device
    source.dtype = output.dtype = torch.float32
    comm.wait_stream.side_effect = lambda stream: trace.append("producer")
    source.record_stream.side_effect = lambda stream: trace.append("source_lifetime")
    output.record_stream.side_effect = lambda stream: trace.append("output_lifetime")
    work = MagicMock()
    work.wait.side_effect = lambda: trace.append("completion")
    event = MagicMock(spec=torch.cuda.Event)
    group = MagicMock(spec=torch.distributed.ProcessGroup)

    def record_event() -> torch.cuda.Event:
        trace.append("event")
        return event

    comm.record_event.side_effect = record_event
    factory = MagicMock(return_value=comm)
    transfer = MagicMock(return_value=work)
    monkeypatch.setattr(torch.cuda, "Stream", factory)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: compute)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.distributed, "all_to_all_single", transfer)
    streams = MuonStreams()
    for _ in range(2):
        assert streams.transfer(output, source, [1], [1], group=group) is event
    factory.assert_called_once_with(device=source.device)
    comm.wait_stream.assert_called_with(compute)
    assert (
        trace
        == ["producer", "source_lifetime", "output_lifetime", "completion", "event"] * 2
    )
    assert transfer.call_args.kwargs == {"group": group, "async_op": True}
    streams.wait(source.device, event)
    compute.wait_event.assert_called_once_with(event)


def test_cpu_transfer_never_initializes_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("CPU path accessed CUDA")

    monkeypatch.setattr(torch.cuda, "Stream", forbidden)
    monkeypatch.setattr(torch.cuda, "current_stream", forbidden)
    transfer = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_to_all_single", transfer)
    source = torch.ones(1)
    output = torch.empty(1)
    streams = MuonStreams()
    event = streams.transfer(output, source, [1], [1], group=None)
    streams.wait(source.device, event)
    assert event is None
    assert "async_op" not in transfer.call_args.kwargs


def test_invalid_compute_devices_do_not_initialize_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Invalid input accessed CUDA")

    monkeypatch.setattr(torch.cuda, "current_stream", forbidden)
    optimizer = object.__new__(Muon)
    optimizer._local_views = {0: MagicMock(device=torch.device("cuda:1"))}
    with pytest.raises(ValueError, match="share one device"):
        optimizer._muon_step_routed({0: MagicMock(device=torch.device("cuda:0"))})


@pytest.mark.parametrize("mismatch", ["device", "dtype"])
def test_transfer_rejects_incompatible_buffers_before_collective(
    monkeypatch: pytest.MonkeyPatch, mismatch: str
) -> None:
    transfer = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_to_all_single", transfer)
    source = MagicMock(device=torch.device("cpu"), dtype=torch.float32)
    output = MagicMock(device=source.device, dtype=source.dtype)
    setattr(
        output,
        mismatch,
        torch.device("cuda:0") if mismatch == "device" else torch.float64,
    )
    with pytest.raises(ValueError, match="share a device and dtype"):
        MuonStreams().transfer(output, source, [1], [1], group=None)
    transfer.assert_not_called()


def test_wave_prefetch_preserves_collective_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizer = object.__new__(Muon)
    optimizer._routing_group = None
    optimizer.wire_dtype = torch.float32
    optimizer._shard_updates = None
    optimizer._wave_tables = [
        WaveTable(
            wave=0,
            fwd_send_copies=[],
            rev_recv_copies=[],
            fwd_send_splits=[0],
            fwd_recv_splits=[0],
            rev_send_splits=[0],
            rev_recv_splits=[0],
        )
        for _ in range(3)
    ]
    trace = []
    transfers = iter(
        ["forward0", "forward1", "reverse0", "forward2", "reverse1", "reverse2"]
    )
    streams = MagicMock()
    streams.transfer.side_effect = lambda *args, **kwargs: trace.append(next(transfers))
    optimizer._streams = streams
    monkeypatch.setattr(
        optimizer,
        "_ortho_resident",
        lambda table, *args: trace.append(
            "compute"
            + str(
                next(
                    i
                    for i, value in enumerate(optimizer._wave_tables)
                    if value is table
                )
            )
        ),
    )
    optimizer._muon_step_routed_compute({0: torch.ones(1)})
    assert trace == [
        "forward0",
        "forward1",
        "compute0",
        "reverse0",
        "forward2",
        "compute1",
        "reverse1",
        "compute2",
        "reverse2",
    ]


def test_globally_empty_phases_are_skipped_without_reordering_other_transfers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizer = object.__new__(Muon)
    optimizer._routing_group = None
    optimizer.wire_dtype = torch.float32
    optimizer._shard_updates = None
    optimizer._wave_tables = [
        WaveTable(
            wave=0,
            fwd_send_copies=[],
            rev_recv_copies=[],
            fwd_send_splits=[0],
            fwd_recv_splits=[0],
            rev_send_splits=[0],
            rev_recv_splits=[0],
            forward_communication=forward,
            reverse_communication=reverse,
        )
        for forward, reverse in [(False, True), (True, False), (False, False)]
    ]
    trace = []
    transfers = iter(["forward1", "reverse0"])
    streams = MagicMock()

    def record_transfer(*args: object, **kwargs: object) -> str:
        label = next(transfers)
        trace.append(label)
        return label

    streams.transfer.side_effect = record_transfer
    optimizer._streams = streams
    monkeypatch.setattr(
        optimizer,
        "_ortho_resident",
        lambda table, *args: trace.append(
            "compute"
            + str(
                next(
                    i
                    for i, value in enumerate(optimizer._wave_tables)
                    if value is table
                )
            )
        ),
    )
    optimizer._muon_step_routed_compute({0: torch.ones(1)})
    assert trace == ["forward1", "compute0", "reverse0", "compute1", "compute2"]
    assert streams.transfer.call_count == 2
    assert [call.args[1] for call in streams.wait.call_args_list] == [
        None,
        "reverse0",
        "forward1",
        None,
        None,
        None,
    ]


def test_routed_failure_releases_local_and_combined_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizer = object.__new__(Muon)
    optimizer._local_views = {0: torch.ones(1)}
    optimizer._streams = MuonStreams()

    def fail(combined: dict[int, torch.Tensor]) -> None:
        optimizer._local_update_buffer = torch.ones(1)
        assert optimizer._routing_combined is combined
        raise ValueError("failed wave")

    monkeypatch.setattr(optimizer, "_muon_step_routed_compute", fail)
    with pytest.raises(ValueError, match="failed wave"):
        optimizer._muon_step_routed({0: torch.ones(1)})
    assert optimizer._routing_combined is None
    assert optimizer._local_update_buffer is None
