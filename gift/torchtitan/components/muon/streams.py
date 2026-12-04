"""Muon-owned communication streams with caller-stream compute."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
import torch.distributed as dist


class MuonStreams:
    """Keep one communication stream per CUDA device, created on first use."""

    def __init__(self) -> None:
        self._comm: dict[torch.device, torch.cuda.Stream] = {}

    def transfer(
        self,
        output: torch.Tensor,
        source: torch.Tensor,
        output_splits: Sequence[int],
        input_splits: Sequence[int],
        *,
        group: dist.ProcessGroup | None,
    ) -> torch.cuda.Event | None:
        """Enqueue an all-to-all and return a dependency for its consumer."""
        device = source.device
        if output.device != device or output.dtype != source.dtype:
            raise ValueError("Muon transfer buffers must share a device and dtype")
        if device.type != "cuda":
            dist.all_to_all_single(
                output, source, list(output_splits), list(input_splits), group=group
            )
            return None
        compute = torch.cuda.current_stream(device)
        comm = self._comm.get(device)
        if comm is None:
            # Older torch stubs return the base class instead of the public Stream.
            comm = cast(torch.cuda.Stream, torch.cuda.Stream(device=device))
            self._comm[device] = comm
        comm.wait_stream(compute)
        source.record_stream(comm)
        output.record_stream(comm)
        with torch.cuda.stream(comm):
            work = dist.all_to_all_single(
                output,
                source,
                list(output_splits),
                list(input_splits),
                group=group,
                async_op=True,
            )
            # NCCL Work.wait orders the current stream after collective completion.
            assert work is not None
            work.wait()
            done = comm.record_event()
        return cast(torch.cuda.Event, done)

    @staticmethod
    def wait(device: torch.device, event: torch.cuda.Event | None) -> None:
        if event is not None:
            torch.cuda.current_stream(device).wait_event(event)
