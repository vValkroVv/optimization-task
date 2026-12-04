from pathlib import Path

import pytest
from pydantic import ValidationError

from node_runner.src.config_model import (
    EvaluatorsConfig,
    HealthAdminBenchEvaluatorConfig,
    JudgeEndpoint,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("settings", [None, {}], ids=["null", "empty-mapping"])
def test_empty_settings_enable_healthadminbench_with_defaults(settings):
    evaluators = EvaluatorsConfig.model_validate({"healthadminbench": settings})

    config = evaluators.healthadminbench
    assert isinstance(config, HealthAdminBenchEvaluatorConfig)
    assert list(evaluators) == [("healthadminbench", config)]
    assert config.judge_model_name == "Qwen3.5-397B-A17B-FP8"
    assert config.model.max_tokens == 32768
    assert config.judge.max_tokens == 32768
    assert config.model.temperature == 0
    assert config.judge.temperature == 0


def test_omitted_healthadminbench_stays_disabled():
    evaluators = EvaluatorsConfig.model_validate({})

    assert evaluators.healthadminbench is None
    assert list(evaluators) == []


@pytest.mark.parametrize("as_model", [False, True], ids=["mapping", "model"])
def test_evaluators_preserve_explicit_healthadminbench_settings(as_model):
    values = {
        "judge-model-name": "custom-judge",
        "n-concurrent": 3,
        "model": {"temperature": 0.4},
    }
    settings = (
        HealthAdminBenchEvaluatorConfig.model_validate(values) if as_model else values
    )

    evaluators = EvaluatorsConfig.model_validate({"healthadminbench": settings})

    config = evaluators.healthadminbench
    assert isinstance(config, HealthAdminBenchEvaluatorConfig)
    assert config.judge_model_name == "custom-judge"
    assert config.n_concurrent == 3
    assert config.model.temperature == 0.4


@pytest.mark.parametrize(
    "observation,action", [("axtree_only", "coordinate"), ("screenshot_only", "dom")]
)
def test_observation_requires_matching_action_space(observation, action):
    with pytest.raises(ValidationError, match="requires action_space"):
        HealthAdminBenchEvaluatorConfig(
            judge_model_name="judge",
            benchmark_kwargs={"observation_mode": observation, "action_space": action},
        )


def test_nested_settings_cannot_override_shared_fields():
    with pytest.raises(ValidationError, match="duplicates common fields"):
        HealthAdminBenchEvaluatorConfig(
            judge_model_name="judge", benchmark_kwargs={"parallel": 4}
        )


def test_model_request_body_cannot_override_explicit_fields():
    with pytest.raises(ValidationError, match="must not override"):
        HealthAdminBenchEvaluatorConfig(
            judge_model_name="judge", model={"extra_body": {"max_tokens": 1}}
        )


def test_defaults_preserve_explicit_parallelism_and_model_names():
    config = HealthAdminBenchEvaluatorConfig(
        judge_model_name="judge",
        n_concurrent=5,
        judge_n_concurrent=7,
        model={"name": "actor-name", "extra_body": {"top_p": 0.8}},
        judge={"name": "judge-name"},
        benchmark_kwargs={
            "observation_mode": "screenshot_only",
            "action_space": "coordinate",
        },
    )
    config.judge_endpoints = {"judge": JudgeEndpoint("http://judge", 3)}
    config.apply_defaults(inference_instances=2, base_url="http://actor")

    payload = config.to_shooter_config(
        checkpoint=Path("/models/checkpoint"), image={"env_name": "browser"}
    )

    assert payload["parallel"] == 5
    assert payload["judge_parallel"] == 7
    assert payload["model"]["name"] == "actor-name"
    assert payload["model"]["extra_body"] == {"top_p": 0.8}
    assert payload["judge"]["name"] == "judge-name"
    assert payload["observation_mode"] == "screenshot_only"
    assert payload["action_space"] == "coordinate"
