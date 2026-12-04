from typing import ClassVar

from torchtitan.config.configurable import config, Configurable
from torchtitan.config.function import Function
from torchtitan.config.errors import ConfigFieldError

PROFILE_DIR = "profiling/traces"  # Profiler.Config.save_traces_folder default
MEMORY_DIR = (
    "profiling/memory_snapshot"  # Profiler.Config.save_memory_snapshot_folder default
)


@config
class ProfilerConfig(Configurable.Config):
    _owner_spec: ClassVar[str] = "torchtitan.tools.profiler:Profiler"

    enable_profiling: bool = False

    save_traces_folder: str = PROFILE_DIR

    profile_freq: int = 10
    """In iterations."""

    profiler_repeat: int | None = None
    """``torch.profiler.schedule`` ``repeat``."""

    profiler_skip_first: int | None = None
    """``torch.profiler.schedule`` ``skip_first``."""

    profiler_skip_first_wait: int | None = None
    """``torch.profiler.schedule`` ``skip_first_wait``."""

    profiler_active: int = 1
    """``torch.profiler.schedule`` ``active``, in steps."""

    profiler_warmup: int = 3
    """``torch.profiler.schedule`` ``warmup``, in steps per cycle."""

    enable_memory_snapshot: bool = False

    memory_start_step: int = 1
    """First recorded step, relative to this execution (including after resume)."""

    memory_end_step: int = 5
    """Dump once after this step and disable memory history; inclusive."""

    profile_all_ranks: bool = False
    """Otherwise record only zero non-PP mesh coordinates, or rank 0 without PP."""

    save_memory_snapshot_folder: str = MEMORY_DIR

    trace_post_processor: Function.Config | None = None
    """``fn(trace_path: str) -> None`` called after each trace export.

    Set by the trainer that needs it (e.g. the graph trainer), not from YAML.
    """

    def __post_init__(self):
        if self.enable_memory_snapshot:
            if self.memory_start_step < 1:
                raise ConfigFieldError("memory_start_step", "must be at least 1")
            if self.memory_end_step < self.memory_start_step:
                raise ConfigFieldError(
                    "memory_end_step", "must be >= memory_start_step"
                )
        if self.enable_profiling:
            if self.profiler_active < 1 or self.profiler_warmup < 0:
                raise ConfigFieldError(
                    "profiler_active", "active must be >= 1 and warmup >= 0"
                )
            wait = self.profile_freq - self.profiler_warmup - self.profiler_active
            if wait < 0:
                raise ConfigFieldError("profile_freq", "must be >= warmup + active")
            if (self.profiler_repeat or 0) < 0 or (self.profiler_skip_first or 0) < 0:
                raise ConfigFieldError(
                    "profiler_repeat", "repeat and skip_first must be >= 0"
                )
            first_wait = (self.profiler_skip_first or 0) + (
                0 if self.profiler_skip_first_wait else wait
            )
            if self.enable_memory_snapshot and first_wait < self.memory_end_step:
                raise ConfigFieldError(
                    "memory_end_step",
                    "memory recording must finish before trace warmup; increase "
                    "profile_freq/skip_first or reduce memory_end_step",
                )
