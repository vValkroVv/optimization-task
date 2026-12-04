from pathlib import Path


class TracePaths:
    @staticmethod
    def traces_dir(artifacts_path: str | Path) -> Path:
        return Path(artifacts_path, "traces")

    @staticmethod
    def node_trace_dir(artifacts_path: str | Path, node_name: str) -> Path:
        return Path(TracePaths.traces_dir(artifacts_path), node_name)

    @staticmethod
    def done_marker(metrics_path: str | Path) -> Path:
        metrics_path = Path(metrics_path)
        return Path(metrics_path.parent, ".done", f"{metrics_path.stem}.done")
