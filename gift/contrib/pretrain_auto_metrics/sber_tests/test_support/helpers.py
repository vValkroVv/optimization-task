import json
import os
from contextlib import contextmanager
from pathlib import Path

from node_runner.src.config_model import JudgeEndpoint


def setup_tmp_checkpoint(tmp_path: Path):
    checkpoint_path = tmp_path / "checkpoint"
    artifacts_path = checkpoint_path / "artifacts"
    config_path = checkpoint_path / "artifacts" / "pam_config.yaml"
    os.makedirs(checkpoint_path, exist_ok=True)
    os.makedirs(artifacts_path, exist_ok=True)
    return checkpoint_path, artifacts_path, config_path


@contextmanager
def set_env(**environ):
    old_values = {key: os.environ.get(key) for key in environ}
    os.environ.update(environ)
    try:
        yield
    finally:
        for key, old_value in old_values.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def judge_endpoints(
    base_urls: dict[str, str], instances: dict[str, int] | None = None
) -> dict[str, JudgeEndpoint]:
    endpoints = {}
    for name, base_url in base_urls.items():
        endpoints[name] = JudgeEndpoint(base_url, (instances or {}).get(name, 1))
    return endpoints


def write_gigametric_result(
    base_dir: Path, validation_id: str, tasks: list[dict]
) -> Path:
    metrics = {}
    rows = []
    for task in tasks:
        rows.append(
            {
                "task_status": task["status"],
                "answers": 1,
                "errors": 0,
                "eval_errors": 0,
                "setup_errors": 0,
                "inference_errors": 0,
                "aggregation_failed": False,
                **task,
            }
        )
        if task["status"] == "completed":
            key = (
                f"gigametric/{task['model_id']}/{task['benchmark_id']}/"
                f"{task['primary_metric_name']}"
            )
            metrics[key] = task["primary_metric"]
    path = base_dir / f"{validation_id}.pam_metrics.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "validation_id": validation_id,
                "status": "completed",
                "is_partial": False,
                "metrics": metrics,
                "tasks": rows,
            }
        ),
        encoding="utf-8",
    )
    return path


def compact_metrics(rows: list[dict]) -> str:
    series: dict[tuple, int] = {}
    points = []
    for row in rows:
        key = (
            row.get("log_profile", ""),
            row.get("model_name"),
            row.get("source", ""),
            row.get("endpoint", ""),
            row["metric"],
            row.get("kind", "gauge"),
            tuple(sorted(row.get("labels", {}).items())),
        )
        points.append([series.setdefault(key, len(series)), row["ts"], row["value"]])
    return (
        json.dumps(
            {
                "format": "pam-metrics-v2",
                "reset": True,
                "series": list(series),
                "points": points,
            }
        )
        + "\n"
    )
