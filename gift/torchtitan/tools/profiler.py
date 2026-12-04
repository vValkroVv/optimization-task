# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kineto profiler + memory-snapshot lifecycle."""

import os
import pickle
import time

import torch

from torchtitan.config import Configurable
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from torchtitan.distributed import ParallelDims

from torchtitan.config.schema.tools.profiler import ProfilerConfig
from torchtitan.observability import structured_logger as sl
from torchtitan.tools.logging import logger
from torchtitan.tools.utils import device_module

# Paths expects by meta internal tooling
PROFILE_ITER_DIR = "iteration_{step}"  # PROFILE_DIR/{PROFILE_ITER_DIR}
PROFILE_FILE = "rank{rank}_trace.json"  # PROFILE_DIR/PROFILE_ITER_DIR/{PROFILE_FILE}

MEMORY_STEP_DIR = "step_{step:012d}"  # MEMORY_DIR/{MEMORY_STEP_DIR}
MEMORY_EXIT_DIR = "step_{step:012d}_exit"  # OOM dump variant
MEMORY_FILE = (
    "{rank:06d}_step_{step}.pickle"  # MEMORY_DIR/MEMORY_STEP_DIR/{MEMORY_FILE}
)

# how much memory allocation/free ops to record in memory snapshots
MEMORY_SNAPSHOT_MAX_ENTRIES = 100000


class MemoryProfiler:
    """Record one memory window; ``step(exit_ctx=True)`` dumps it on OOM."""

    def __init__(
        self,
        step_num: int,
        start_step: int,
        end_step: int,
        snapshot_dir: str,
        leaf_folder: str,
        rank: int,
    ) -> None:
        self.step_num = step_num
        self._loaded_step = step_num
        self._start_step = start_step
        self._end_step = end_step
        self._active = False
        self._snapshot_dir = snapshot_dir
        self._leaf_folder = leaf_folder
        self._rank = rank
        if start_step == 1:
            self.start()

    def start(self) -> None:
        device_module.memory._record_memory_history(
            max_entries=MEMORY_SNAPSHOT_MAX_ENTRIES
        )
        self._active = True

    def close(self) -> None:
        if self._active:
            try:
                device_module.memory._record_memory_history(enabled=None)
            finally:
                self._active = False

    def step(self, exit_ctx: bool = False) -> None:
        if not exit_ctx:
            self.step_num += 1
        relative_step = self.step_num - self._loaded_step
        if not exit_ctx and relative_step != self._end_step:
            if relative_step + 1 == self._start_step:
                self.start()
            return
        if not self._active:
            return
        if not exit_ctx:
            curr_step = self.step_num
            dir_name = MEMORY_STEP_DIR.format(step=curr_step)
        else:
            curr_step = self.step_num + 1
            dir_name = MEMORY_EXIT_DIR.format(step=curr_step)
        curr_snapshot_dir = os.path.join(
            self._snapshot_dir, dir_name, self._leaf_folder
        )
        logger.info(f"Dumping memory snapshot at step {curr_step}")
        begin = time.monotonic()
        output_file = os.path.join(
            curr_snapshot_dir, MEMORY_FILE.format(rank=self._rank, step=curr_step)
        )
        try:
            os.makedirs(curr_snapshot_dir, exist_ok=True)
            with open(output_file, "wb") as output:
                # Protocol 4 for compatibility with pytorch.org/memory_viz JS parser
                pickle.dump(device_module.memory._snapshot(), output, protocol=4)
        finally:
            self.close()
        logger.info(
            f"Finished dumping memory snapshot in {time.monotonic() - begin:.2f} seconds"
        )


class Profiler(Configurable):
    """Capture memory, then traces; call ``step()`` after each training iteration.

    Windows are relative to this execution; ``global_step`` offsets filenames.
    Output uses ``base_folder`` and optional ``leaf_folder`` (e.g. FT replica).
    ``parallel_dims`` selects one GPU per PP stage, otherwise rank 0.
    See docs/config.md for scheduling and all-rank capture.
    """

    Config: TypeAlias = ProfilerConfig

    def __init__(
        self,
        config: Config,
        *,
        global_step: int = 0,
        base_folder: str = "",
        leaf_folder: str = "",
        parallel_dims: "ParallelDims | None" = None,
    ) -> None:
        self._config = config
        self._global_step = global_step
        self._base_folder = base_folder
        self._leaf_folder = leaf_folder
        self._parallel_dims = parallel_dims
        self._relative_step = 0
        self.torch_profiler = None
        self.memory_profiler = None

    def active(
        self,
        *,
        global_step: int = 0,
        base_folder: str = "",
        leaf_folder: str = "",
        parallel_dims: "ParallelDims | None" = None,
    ) -> "Profiler":
        """Set runtime args and return self as a context manager."""
        self._global_step = global_step
        self._base_folder = base_folder
        self._leaf_folder = leaf_folder
        self._parallel_dims = parallel_dims
        return self

    def __enter__(self) -> "Profiler":
        self._relative_step = 0
        self._config.__post_init__()  # Configs may have been edited after decoding.
        if not (self._config.enable_profiling or self._config.enable_memory_snapshot):
            return self
        self._selected = self._config.profile_all_ranks
        if not self._selected:
            dims = self._parallel_dims
            self._selected = (
                all(
                    mesh.get_local_rank() == 0
                    for name, mesh in dims.get_all_one_dimensional_meshes().items()
                    if name != "pp"
                )
                if dims is not None and dims.pp_enabled
                else torch.distributed.get_rank() == 0
            )
        if not self._selected:
            return self
        self.memory_profiler = self.build_memory_profiler(
            global_step=self._global_step,
            base_folder=self._base_folder,
            leaf_folder=self._leaf_folder,
        )
        if not self._config.enable_memory_snapshot:
            self.torch_profiler = self.build_torch_profiler(
                global_step=self._global_step,
                base_folder=self._base_folder,
                leaf_folder=self._leaf_folder,
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        try:
            if self.memory_profiler is not None:
                try:
                    if isinstance(exc_val, torch.OutOfMemoryError):
                        self.memory_profiler.step(exit_ctx=True)
                finally:
                    self.memory_profiler.close()
        except Exception:
            if exc_val is None:
                raise
            logger.exception(
                "Memory profiler cleanup failed; preserving training error"
            )
        finally:
            self.memory_profiler = None
            try:
                if self.torch_profiler is not None:
                    self.torch_profiler.__exit__(exc_type, exc_val, exc_tb)
            finally:
                self.torch_profiler = None
        return False

    def step(self) -> None:
        """Advance all active profilers by one training step."""

        self._relative_step += 1
        cfg = self._config
        if self.memory_profiler is not None:
            with sl.log_trace_span("memory_profiler_step_call"):
                self.memory_profiler.step()
            if self._relative_step == cfg.memory_end_step:
                self.memory_profiler = None
        if self.torch_profiler is not None:
            with sl.log_trace_span("kineto_profiler_step_call"):
                self.torch_profiler.step()
            wait = cfg.profile_freq - cfg.profiler_warmup - cfg.profiler_active
            end = (cfg.profiler_skip_first or 0) + cfg.profile_freq * (
                cfg.profiler_repeat or 0
            )
            end -= wait if cfg.profiler_skip_first_wait else 0
            if cfg.profiler_repeat and self._relative_step >= end:
                finished = self.torch_profiler
                self.torch_profiler = None
                finished.__exit__(None, None, None)
        if (
            cfg.enable_memory_snapshot
            and cfg.enable_profiling
            and self._relative_step == cfg.memory_end_step
        ):
            # Every rank participates; all selected PP exports must finish first.
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            if self._selected:
                self.torch_profiler = self.build_torch_profiler(
                    global_step=self._global_step,
                    base_folder=self._base_folder,
                    leaf_folder=self._leaf_folder,
                    start_step=self._relative_step,
                )

    def build_torch_profiler(
        self,
        *,
        global_step: int,
        base_folder: str,
        leaf_folder: str,
        start_step: int = 0,
    ):
        """Start Kineto unless disabled; ``__exit__`` closes it."""
        cfg = self._config
        if not cfg.enable_profiling:
            return None

        trace_dir = os.path.join(base_folder, cfg.save_traces_folder)
        profile_freq, warmup, active = (
            cfg.profile_freq,
            cfg.profiler_warmup,
            cfg.profiler_active,
        )

        rank = torch.distributed.get_rank()
        post_processor = (
            cfg.trace_post_processor.build() if cfg.trace_post_processor else None
        )

        def trace_handler(prof):
            curr_step = global_step + start_step + prof.step_num
            curr_trace_dir_name = PROFILE_ITER_DIR.format(step=curr_step)
            curr_trace_dir = os.path.join(trace_dir, curr_trace_dir_name, leaf_folder)
            if not os.path.exists(curr_trace_dir):
                os.makedirs(curr_trace_dir, exist_ok=True)

            logger.info(f"Dumping profiler traces at step {curr_step}")
            begin = time.monotonic()

            output_file = os.path.join(curr_trace_dir, PROFILE_FILE.format(rank=rank))
            prof.export_chrome_trace(output_file)

            if post_processor is not None:
                post_processor(output_file)

            logger.info(
                f"Finished dumping profiler traces in {time.monotonic() - begin:.2f} seconds"
            )

        logger.info(f"Profiling active. Traces will be saved at {trace_dir}")

        if not os.path.exists(trace_dir):
            os.makedirs(trace_dir, exist_ok=True)

        additional_params = {
            key: val
            for key, val in [
                ("repeat", cfg.profiler_repeat),
                ("skip_first", cfg.profiler_skip_first),
                ("skip_first_wait", cfg.profiler_skip_first_wait),
            ]
            if val is not None
        }

        wait = profile_freq - (active + warmup)
        assert wait >= 0, (
            "profile_freq must be greater than or equal to warmup + active"
        )
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        elif torch.xpu.is_available():
            activities.append(torch.profiler.ProfilerActivity.XPU)

        schedule = torch.profiler.schedule(
            wait=wait, warmup=warmup, active=active, **additional_params
        )
        torch_profiler = torch.profiler.profile(
            activities=activities,
            schedule=lambda step: schedule(step + start_step),
            on_trace_ready=trace_handler,
            record_shapes=True,
        )
        torch_profiler.__enter__()
        return torch_profiler

    def build_memory_profiler(
        self,
        *,
        global_step: int,
        base_folder: str,
        leaf_folder: str,
    ):
        """Build the memory recorder unless disabled."""
        cfg = self._config
        if not cfg.enable_memory_snapshot:
            return None

        snapshot_dir = os.path.join(base_folder, cfg.save_memory_snapshot_folder)
        if not os.path.exists(snapshot_dir):
            os.makedirs(snapshot_dir, exist_ok=True)
        rank = torch.distributed.get_rank()

        logger.info(f"Memory profiler active. Snapshot will be saved at {snapshot_dir}")
        return MemoryProfiler(
            global_step,
            cfg.memory_start_step,
            cfg.memory_end_step,
            snapshot_dir,
            leaf_folder,
            rank,
        )
