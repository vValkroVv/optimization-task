from typing import TYPE_CHECKING

from .events import EventsStream, EventStatus
from .metrics import MetricsStream, NvidiaSmiSampler
from .report.distributed import DistributedReport

if TYPE_CHECKING:
    from ..config_manager import ConfigManager


class Trace:
    _nvidia_smi = NvidiaSmiSampler()
    _report: DistributedReport | None = None

    @classmethod
    def setup(cls, config_manager: "ConfigManager", *, mode: str | None = None) -> None:
        cls._report = DistributedReport(
            config_manager.artifacts_path,
            str(config_manager.job_id),
            config_manager.node_name,
            [
                "mpimaster-0",
                *[f"mpiworker-{i}" for i in range(config_manager.global_nnodes - 1)],
            ],
            is_master=config_manager.is_master,
        )
        cls._report.start()
        EventsStream.setup(config_manager, mode=mode)
        MetricsStream.setup(config_manager)
        cls._nvidia_smi.start()

    @classmethod
    def close(cls, status: EventStatus = "ok") -> None:
        cls._nvidia_smi.stop()
        EventsStream.close(status)
        MetricsStream.close()
        report, cls._report = cls._report, None
        if report is not None:
            report.close()
