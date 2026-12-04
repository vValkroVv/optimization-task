import sys
from pathlib import Path

from node_runner.src.trace.report.collect import TraceLogs
from node_runner.src.trace.report.report import TraceReport


if __name__ == "__main__":
    """
python3 trace.py <artifacts_path>        # папка, внутри которой лежит traces
python3 trace.py <artifacts_path>/traces # сама папка с трейсами
python3 trace.py <path> <job_id>         # отчёт по конкретному job, по умолчанию берётся последний
    """
    if len(sys.argv) > 1 and any(Path(sys.argv[1]).glob(TraceLogs.EVENTS_GLOB)):
        sys.argv[1] = str(Path(sys.argv[1]).parent)
    raise SystemExit(TraceReport.main())
