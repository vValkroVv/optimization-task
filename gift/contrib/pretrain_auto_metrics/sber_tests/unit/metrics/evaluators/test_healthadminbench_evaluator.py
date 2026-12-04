import json
from unittest.mock import Mock

import pytest

from node_runner.src.config_model import (
    HealthAdminBenchEvaluatorConfig,
    JudgeEndpoint,
    ModelInfoConfig,
)
from node_runner.src.job_dispatcher import JD
from node_runner.src.metrics.evaluators import harbor_rli_judged as shared
from node_runner.src.metrics.evaluators.healthadminbench import (
    HealthAdminBenchEvaluator,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def evaluator(tmp_path, monkeypatch):
    root = tmp_path / "shooter"
    package = root / "harbor_rli"
    image = package / "adapters/healthadminbench/image.json"
    image.parent.mkdir(parents=True)
    image.write_text(json.dumps({"env_name": "browser", "env_version": "fixture"}))
    (package / "harbor_rli_version.txt").write_text(
        json.dumps(
            {"rli": "harbor-ref", "benchmarks": {"healthadminbench": "health-ref"}}
        )
    )
    config = HealthAdminBenchEvaluatorConfig(
        judge_model_name="health-judge", shooter_root=str(root)
    )
    config.judge_endpoints = {config.judge_model_name: JudgeEndpoint("http://judge", 3)}
    config.apply_defaults(inference_instances=2, base_url="http://actor")
    evaluator = HealthAdminBenchEvaluator()
    evaluator.setup(
        config,
        tmp_path / "artifacts",
        tmp_path / "model",
        ModelInfoConfig(model_class="sft", size="10b", username="test"),
    )
    monkeypatch.setattr(evaluator, "get_rli_url", lambda: "https://rli.test")
    monkeypatch.setattr(shared.Logger, "error", Mock())
    monkeypatch.setattr(shared.Logger, "warning", Mock())
    return evaluator


def write_result(evaluator, metrics=None):
    evaluator.metrics_path.write_text(
        json.dumps(
            {
                "complete": True,
                "metrics": metrics
                if metrics is not None
                else {
                    "healthadminbench/all/success_rate": 0.5,
                    "healthadminbench/all/mean_percentage": 50.0,
                },
            }
        )
    )


def test_stages_use_their_own_judge_and_shooter_config(evaluator, monkeypatch):
    payloads = []
    manager = Mock()
    manager.is_successful.return_value = True

    def launch(command, log, **kwargs):
        from pathlib import Path

        payloads.append(json.loads(Path(command[-1]).read_text()))
        assert kwargs["env"]["RLI_API_BASE"] == "https://rli.test"
        return manager

    monkeypatch.setattr(shared, "SubprocessManager", launch)
    generation, scoring = evaluator.stages()
    assert generation.engine_keys == ("evaluated",)
    assert scoring.engine_keys == ("health-judge",)
    generation.run()
    scoring.run()

    payload = payloads[1]
    assert payload["model"]["api_base"] == "http://actor/v1"
    assert payload["judge"]["api_base"] == "http://judge/v1"
    assert payload["model"]["name"] == "model"
    assert payload["judge"]["name"] == "health-judge"
    assert payload["env_name"] == "browser"
    assert payload["parallel"] == 16
    assert payload["judge_parallel"] == 24
    assert "shooter_root" not in payload
    assert "venv_python" not in payload


def test_scoring_normalizes_only_supported_metrics(evaluator):
    evaluator._phase = "scoring"
    write_result(
        evaluator,
        {
            "healthadminbench/all/success_rate": 0.5,
            "healthadminbench/all/mean_percentage": 50.0,
            "healthadminbench/all/num_tasks": 135,
        },
    )

    assert evaluator.get_metrics() == {
        "healthadminbench/all/success_rate": 0.5,
        "healthadminbench/all/mean_normalized_score": 0.5,
    }


@pytest.mark.parametrize(
    "metric,value",
    [("success_rate", -0.1), ("success_rate", 1.1), ("mean_percentage", 101)],
)
def test_invalid_scale_blocks_publication(evaluator, metric, value):
    evaluator._phase = "scoring"
    write_result(evaluator, {f"healthadminbench/all/{metric}": value})

    assert evaluator.get_metrics() == {}


def test_generation_does_not_publish_stale_results(evaluator):
    write_result(evaluator)
    assert evaluator.get_metrics() == {}


def test_subset_does_not_publish_full_benchmark_score(evaluator):
    evaluator.autometric_runs_config.tasks = ["subset.json"]
    evaluator._phase = "scoring"
    write_result(evaluator)
    assert evaluator.get_metrics() == {}


@pytest.mark.parametrize("publish", [True, False])
@pytest.mark.parametrize("episode_timeout", [None, 60])
def test_publication_preserves_normalized_scores_and_run_settings(
    evaluator, monkeypatch, publish, episode_timeout
):
    evaluator._phase = "scoring"
    if episode_timeout is not None:
        evaluator.autometric_runs_config.benchmark_kwargs["max_time_seconds"] = (
            episode_timeout
        )
    write_result(evaluator)
    send = Mock()
    monkeypatch.setattr(JD, "can_send_metrics", Mock(return_value=publish))
    monkeypatch.setattr(JD, "send_evaluator_metrics_with_scores", send)
    archive = Mock()
    monkeypatch.setattr(JD, "tar_metrics_dir", archive)
    monkeypatch.setattr(JD, "symlink_metrics_for_transfer", Mock())

    evaluator.after_run(evaluator.get_metrics())

    if publish:
        scores = send.call_args.kwargs["scores"].metrics
        timeout = episode_timeout if episode_timeout is not None else "UNLIMITED"
        suffix = f"MODEL_MAX_TOKENS_32768_AGENT_TIMEOUT_SEC_7200_EPISODE_MAX_TIME_SEC_{timeout}_JUDGE_HEALTH_JUDGE_JUDGE_MAX_TOKENS_32768"
        assert scores == {
            f"HEALTHADMINBENCH_ALL_SUCCESS_RATE_{suffix}": 0.5,
            f"HEALTHADMINBENCH_ALL_MEAN_NORMALIZED_SCORE_{suffix}": 0.5,
        }
        assert send.call_args.kwargs["shooter_version"] == "harbor-ref+health-ref"
    else:
        send.assert_not_called()
    archive.assert_called_once()
