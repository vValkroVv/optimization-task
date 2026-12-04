import pytest
from pydantic import ValidationError

from node_runner.src.config_model import (
    BfclEvaluatorConfig,
    EvaluatorsConfig,
    GigaMetricEvaluatorConfig,
    GigaMetricJudgedEvaluatorConfig,
    HarborRliEvaluatorConfig,
    HarborRliJudgedEvaluatorConfig,
    JobBenchEvaluatorConfig,
    Nl2RepoEvaluatorConfig,
    PierRliEvaluatorConfig,
    SkillsBenchEvaluatorConfig,
    SweBenchEvaluatorConfig,
    TerminalBenchEvaluatorConfig,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "values,expected",
    [
        (
            {},
            "/home/user/pier_rli_env/pier_rli/configs/yt/pretrain-ai-agent/deepswe.yaml",
        ),
        (
            {"venv_python": "python"},
            "/home/user/pier_rli_env/pier_rli/configs/yt/pretrain-ai-agent/deepswe.yaml",
        ),
        (
            {"venv_python": "python", "yt-config": "/profiles/custom.yaml"},
            "/profiles/custom.yaml",
        ),
    ],
)
def test_deepswe_yt_profile_uses_own_runtime_unless_explicit(values, expected):
    config = PierRliEvaluatorConfig.model_validate({"backend": "yt", **values})

    assert config.yt_config == expected


@pytest.mark.parametrize("endpoint", [None, "https://rli.example/api/"])
def test_bfcl_preserves_environment_rli_upstream(monkeypatch, endpoint):
    monkeypatch.delenv("RLI_API_BASE", raising=False)
    if endpoint is not None:
        monkeypatch.setenv("RLI_API_BASE", endpoint)
    config = BfclEvaluatorConfig(model="model", test_category="simple")

    assert config.egress_overrides() == (
        {} if endpoint is None else {"rli": "https://rli.example/api"}
    )


@pytest.mark.parametrize(
    "config_type,extra",
    [
        (GigaMetricEvaluatorConfig, {}),
        (GigaMetricJudgedEvaluatorConfig, {"judges": {"judge": ["benchmark"]}}),
    ],
)
@pytest.mark.parametrize(
    "environment,configured,expected",
    [
        (None, {}, {}),
        ("https://env.example/api/", {}, {"rli": "https://env.example/api"}),
        (
            "https://env.example/api/",
            {"RLI_API_BASE": "https://config.example/api/"},
            {"rli": "https://config.example/api"},
        ),
    ],
)
def test_gigametric_preserves_rli_upstream_precedence(
    monkeypatch, config_type, extra, environment, configured, expected
):
    monkeypatch.delenv("RLI_API_BASE", raising=False)
    if environment is not None:
        monkeypatch.setenv("RLI_API_BASE", environment)
    config = config_type(validation_config={}, env=configured, **extra)

    assert config.egress_overrides() == expected
    assert config.env == configured


@pytest.mark.parametrize(
    "config_type,values,retry_field",
    [
        (SweBenchEvaluatorConfig, {}, "max-retries"),
        (TerminalBenchEvaluatorConfig, {}, "max-retries"),
        (SkillsBenchEvaluatorConfig, {}, "max-retries"),
        (Nl2RepoEvaluatorConfig, {}, "max-retries"),
        (HarborRliEvaluatorConfig, {"benchmark": "swe-bench-verified"}, "max-retries"),
        (PierRliEvaluatorConfig, {"benchmark": "deepswe"}, "max-retries"),
        (JobBenchEvaluatorConfig, {}, "max-retries"),
    ],
)
@pytest.mark.parametrize("retries", [None, 0, 3, 12])
def test_serializes_rli_retry_budgets(config_type, values, retry_field, retries):
    if retries is not None:
        values = {**values, retry_field: retries, "request-retries": retries}
    config = config_type.model_validate(values)
    payload = config.to_dict()
    expected = 10 if retries is None else retries
    expected_request_retries = 1 if retries is None else retries

    assert payload[retry_field] == expected
    assert payload["request-retries"] == expected_request_retries
    assert payload["transfer-retries"] == 10
    if isinstance(config, JobBenchEvaluatorConfig):
        assert config.to_shooter_config()["max_retries"] == expected
        assert config.to_shooter_config()["request_retries"] == expected_request_retries


@pytest.mark.parametrize(
    "config_type, benchmark",
    [(HarborRliEvaluatorConfig, "cowork-bench"), (PierRliEvaluatorConfig, "deepswe")],
)
@pytest.mark.parametrize("kwargs_key", ["benchmark-kwargs", "benchmark_kwargs"])
@pytest.mark.parametrize(
    "retry_key",
    ["max-retries", "max_retries", "infrastructure-retries", "infrastructure_retries"],
)
@pytest.mark.parametrize("retries", [0, 12])
def test_legacy_retry_kwargs_are_promoted(
    config_type, benchmark, kwargs_key, retry_key, retries
):
    kwargs = {retry_key: retries, "env-version": "v1"}
    config = config_type.model_validate(
        {"benchmark": benchmark, "backend": "rli", kwargs_key: kwargs}
    )

    payload = config.to_dict()
    assert payload["max-retries"] == retries
    assert payload["benchmark-kwargs"] == {"env-version": "v1"}
    assert kwargs == {retry_key: retries, "env-version": "v1"}
    assert config_type.model_validate(payload).to_dict() == payload


@pytest.mark.parametrize(
    "retry_key",
    ["max-retries", "max_retries", "infrastructure-retries", "infrastructure_retries"],
)
def test_legacy_retry_kwargs_reject_negative_values(retry_key):
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        HarborRliEvaluatorConfig.model_validate(
            {"benchmark": "cowork-bench", "benchmark-kwargs": {retry_key: -1}}
        )


@pytest.mark.parametrize(
    "retry_key",
    ["max-retries", "max_retries", "infrastructure-retries", "infrastructure_retries"],
)
@pytest.mark.parametrize("retries", [0, 12])
def test_legacy_retry_kwargs_reject_explicit_common_limit(retry_key, retries):
    with pytest.raises(
        ValidationError, match="max-retries is specified more than once"
    ):
        HarborRliEvaluatorConfig.model_validate(
            {
                "benchmark": "cowork-bench",
                retry_key: retries,
                "benchmark-kwargs": {"max-retries": 0},
            }
        )


def test_legacy_retry_kwargs_reject_multiple_aliases():
    with pytest.raises(
        ValidationError, match="max-retries is specified more than once"
    ):
        HarborRliEvaluatorConfig.model_validate(
            {
                "benchmark": "cowork-bench",
                "benchmark-kwargs": {"max-retries": 0, "infrastructure-retries": 12},
            }
        )


def test_harbor_config_rejects_null_input():
    with pytest.raises(ValidationError, match="valid dictionary"):
        HarborRliEvaluatorConfig.model_validate(None)


@pytest.mark.parametrize("verify_ssl", [False, True])
def test_judged_rli_egress_uses_configured_ssl_verification(verify_ssl):
    config = HarborRliJudgedEvaluatorConfig(
        judge_model_name="judge", verify_ssl=verify_ssl
    )

    assert config.egress_verify_ssl is verify_ssl


@pytest.mark.parametrize("kwargs_key", ["benchmark-kwargs", "benchmark_kwargs"])
@pytest.mark.parametrize("kwargs", [None, []])
def test_harbor_config_rejects_non_dictionary_benchmark_kwargs(kwargs_key, kwargs):
    with pytest.raises(ValidationError, match="valid dictionary"):
        HarborRliEvaluatorConfig.model_validate(
            {"benchmark": "cowork-bench", kwargs_key: kwargs}
        )


@pytest.mark.parametrize("endpoint", [None, "https://rli.example/api/"])
def test_single_harbor_run_overrides_only_an_explicit_egress_endpoint(endpoint):
    config = HarborRliEvaluatorConfig(
        benchmark="cowork-bench", backend="rli", env_api_base=endpoint
    )

    assert config.egress_overrides() == (
        {} if endpoint is None else {"rli": "https://rli.example/api"}
    )


def test_harbor_evaluators_keep_their_own_egress_routes():
    configs = EvaluatorsConfig.model_validate(
        {
            "cowork_bench": {"env-api-base": "https://cowork.example/"},
            "harness_bench_lite": {},
        }
    )
    cowork = configs.cowork_bench
    harness = configs.harness_bench_lite
    assert cowork.egress_overrides() == {"rli": "https://cowork.example"}
    assert harness.egress_overrides() == {}
    cowork.egress_root_urls = {"rli": "http://proxy.example/cowork"}
    harness.egress_root_urls = {"rli": "http://proxy.example/default"}
    for _, config in configs:
        config.apply_defaults(inference_instances=1, base_url="http://model.example")

    assert [
        config.to_shooter_config()["env-api-base"] for config in (cowork, harness)
    ] == [
        "http://proxy.example/cowork",
        "http://proxy.example/default",
    ]
