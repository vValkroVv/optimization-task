import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from node_runner.src.config_model import ModelInfoConfig, PierRliEvaluatorConfig
from node_runner.src.job_dispatcher import JD
from node_runner.src.metrics.evaluators.pier_rli import PierRliEvaluator

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "network_config",
    [{}, {"allow-internet-access": False}, {"allow_internet_access": False}],
)
def test_deepswe_defaults_to_isolated_network(network_config):
    config = PierRliEvaluatorConfig.model_validate(
        {"benchmark": "deepswe", **network_config}
    )

    assert config.to_dict()["allow-internet-access"] is False


@pytest.mark.parametrize("alias", ["allow-internet-access", "allow_internet_access"])
def test_deepswe_preserves_explicit_internet_access(alias):
    config = PierRliEvaluatorConfig.model_validate(
        {"benchmark": "deepswe", alias: True}
    )

    assert config.to_dict()["allow-internet-access"] is True


@pytest.mark.parametrize(
    "venv_python", ["/home/user/pier_rli_env/bin/python", "python"]
)
def test_pier_runtime_and_reward_selection(tmp_path: Path, monkeypatch, venv_python):
    evaluator = PierRliEvaluator()
    evaluator.setup(
        PierRliEvaluatorConfig(
            benchmark="deepswe",
            backend="rli",
            egress_root_urls={"rli": "http://127.0.0.2:29999"},
            venv_python=venv_python,
        ),
        artifacts_path=tmp_path / "artifacts",
        hf_checkpoint_path=tmp_path / "checkpoint",
        model_info=ModelInfoConfig(model_class="sft", size="lite", username="u"),
    )

    assert evaluator.ENV_ROOT == "/home/user/pier_rli_env"
    assert evaluator.runtime_root == evaluator.ENV_ROOT
    assert evaluator._build_cmd()[:4] == [
        venv_python,
        "-m",
        "pier_rli.cli",
        "run",
    ]

    result = tmp_path / "result.json"
    result.write_text('{"n_total_trials": 2}')
    for task, reward in (("failed", 0), ("passed", 1)):
        trial = tmp_path / task
        trial.mkdir()
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "task_name": task,
                    "verifier_result": {"rewards": {"reward": reward, "p2p": 1}},
                }
            )
        )
    evaluator.metrics_path.write_text(
        json.dumps({"job_result_path": str(result), "total": 2})
    )
    send = Mock()
    monkeypatch.setattr(JD, "send_evaluator_metrics_with_scores", send)

    evaluator._send_metrics_to_jd({"DEEPSWE": 0.5})

    send.assert_called_once()
    scores = send.call_args.kwargs["scores"]
    assert [row["score"] for row in scores.records["DEEPSWE"]] == [0.0, 1.0]


def test_deepswe_yt_resolves_its_manifest_in_selected_runtime():
    config = PierRliEvaluatorConfig.model_validate(
        {"venv_python": "/runtime/pier/bin/python"}
    )
    assert (
        config.yt_config
        == "/runtime/pier/pier_rli/configs/yt/pretrain-ai-agent/deepswe.yaml"
    )
    assert config.to_dict()["backend"] == "yt"
    assert config.to_dict()["yt-config"] == config.yt_config
    assert config.allow_internet_access is False


def test_deepswe_backend_changes_cache_identity():
    rli = PierRliEvaluatorConfig(backend="rli").cache_config()
    yt = PierRliEvaluatorConfig(backend="yt").cache_config()
    assert rli != yt
    assert yt["backend"] == "yt"


@pytest.mark.parametrize(
    "alias", ["verifier-allow-internet-access", "verifier_allow_internet_access"]
)
def test_online_verifier_changes_cache_identity_and_keeps_agent_offline(alias):
    offline = PierRliEvaluatorConfig(backend="yt")
    online = PierRliEvaluatorConfig.model_validate({"backend": "yt", alias: True})
    assert online.to_dict()["verifier-allow-internet-access"] is True
    assert online.to_dict()["allow-internet-access"] is False
    assert online.cache_config() != offline.cache_config()


def test_relocated_pier_runtime_tracks_shared_transport_and_sdk(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    version = runtime / "pier_rli/pier_rli_version.txt"
    version.parent.mkdir(parents=True)
    version.write_text(
        json.dumps(
            {
                "rli": "pier-revision+harbor.shared-revision",
                "yt": "sdk-revision",
                "benchmarks": {"deepswe": "dataset-revision"},
            }
        )
    )
    monkeypatch.setattr(JD, "get_shooter_version", lambda path: Path(path).read_text())
    evaluator = PierRliEvaluator()
    evaluator.setup(
        PierRliEvaluatorConfig(backend="yt", venv_python=str(runtime / "bin/python")),
        artifacts_path=tmp_path / "artifacts",
        hf_checkpoint_path=tmp_path / "checkpoint",
        model_info=ModelInfoConfig(model_class="sft", size="lite", username="u"),
    )
    assert (
        evaluator.shooter_version
        == "pier-revision+harbor.shared-revision+dataset-revision"
    )
    assert evaluator._yt_sdk_version == "sdk-revision"
