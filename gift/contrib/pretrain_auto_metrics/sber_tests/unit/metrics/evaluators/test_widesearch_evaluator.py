import json
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from node_runner.src.config_model import (
    DEFAULT_PARALLEL_PER_INFERENCE_INSTANCE,
    DEFAULT_REQUEST_TIMEOUT,
    WIDESEARCH_DEFAULT_PARALLEL_PER_INFERENCE_INSTANCE,
    JudgeEndpoint,
    ModelInfoConfig,
    WideSearchEvaluatorConfig,
)
from node_runner.src.metrics.evaluators import widesearch as ws
from node_runner.src.obm_proxy.obm_proxy_manager import ObmProxyManager

pytestmark = pytest.mark.unit


@pytest.fixture
def evaluator(tmp_path, monkeypatch):
    config = WideSearchEvaluatorConfig(judge={"model_name": "judge"})
    config.egress_root_urls = {
        "rli": "http://gateway",
        "gateway": "http://search-proxy",
    }
    config.judge_endpoints = {config.judge.model_name: JudgeEndpoint("http://judge", 2)}
    config.apply_defaults(inference_instances=2, base_url="http://candidate")
    result = ws.WideSearchEvaluator()
    result.setup(
        config,
        tmp_path,
        tmp_path / "checkpoint",
        ModelInfoConfig(model_class="sft", size="test", username="test"),
    )
    monkeypatch.setattr(
        ws.JD, "parse_checkpoint_path", lambda path: ("nfs", "candidate", 0, 1)
    )
    return result


def test_proxy_presence_changes_identity_without_credentials(evaluator, monkeypatch):
    monkeypatch.delenv("WEB_FETCH_PROXY", raising=False)
    monkeypatch.delenv("WEB_FETCH_PROXY_FILE", raising=False)
    config = evaluator.autometric_runs_config
    original = config.result_identity()
    monkeypatch.setenv("WEB_FETCH_PROXY", "http://first:secret@proxy.invalid:8080")
    enabled = config.result_identity()
    assert enabled != original
    assert "secret" not in json.dumps(enabled)
    monkeypatch.setenv("WEB_FETCH_PROXY", "http://second:rotated@proxy.invalid:8080")
    assert config.result_identity() == enabled
    monkeypatch.delenv("WEB_FETCH_PROXY")
    config.web_fetch_proxy_file = "/run/secrets/web_fetch_proxy"
    assert config.result_identity() == enabled


def test_defaults_and_request_overrides(evaluator):
    config = evaluator.autometric_runs_config
    payload = config.build_overrides(
        out_dir=evaluator.metrics_dir,
        checkpoint_path=evaluator.hf_checkpoint_path,
        checkpoint_model_name="candidate",
    )
    assert config.secondary_model_names == ["judge"]
    assert evaluator.judge_model_name == "judge"
    assert (
        evaluator.offered_load == 2 * WIDESEARCH_DEFAULT_PARALLEL_PER_INFERENCE_INSTANCE
    )
    assert payload["judge_thread_num"] == 2 * DEFAULT_PARALLEL_PER_INFERENCE_INSTANCE
    assert payload["model"]["api_base"] == "http://candidate/v1"
    assert payload["judge"]["api_base"] == "http://judge/v1"
    assert payload["model"]["timeout"] == DEFAULT_REQUEST_TIMEOUT
    assert payload["judge"]["timeout"] == DEFAULT_REQUEST_TIMEOUT
    assert payload["checkpoint_path"] == str(evaluator.hf_checkpoint_path)
    assert payload["dataset_dir"] == "/home/user/widesearch/dataset"
    assert payload["search_backend"] == "gateway"
    assert payload["gw_base"] == "http://search-proxy"
    assert payload["gw_rps"] == 2.0
    assert payload["gw_num_retries"] == 10
    assert (
        not {"gw_fetchers", "gw_search_providers", "gw_search_routes"} & payload.keys()
    )
    assert "dataset_dir" not in type(config).model_fields
    assert "base_url" not in payload
    assert "judge_api_base" not in payload


def test_gateway_runtime_settings_do_not_change_result_identity(evaluator):
    config = evaluator.autometric_runs_config
    identity = config.result_identity()
    config.gw_rps = 1.0
    config.gw_num_retries = 4
    payload = config.build_overrides(
        out_dir=evaluator.metrics_dir,
        checkpoint_path=evaluator.hf_checkpoint_path,
        checkpoint_model_name="candidate",
    )
    assert (payload["gw_rps"], payload["gw_num_retries"]) == (1.0, 4)
    assert config.result_identity() == identity


@pytest.mark.parametrize("use_defaults", [True, False])
def test_proxy_settings_do_not_change_runtime_or_identity(
    evaluator, monkeypatch, use_defaults
):
    config = evaluator.autometric_runs_config
    identity = config.result_identity()
    overrides = config.build_overrides(
        out_dir=evaluator.metrics_dir,
        checkpoint_path=evaluator.hf_checkpoint_path,
        checkpoint_model_name="candidate",
    )
    proxy = ObmProxyManager()
    proxy.use_default_sampling_params = use_defaults
    proxy.sampling_params = {"temperature": 0.25, "max_tokens": 4096}
    register = MagicMock(return_value=config.egress_root_urls)
    monkeypatch.setattr(proxy, "add_egress_targets", register)
    evaluator.register_egress("widesearch", proxy)
    register.assert_called_once_with(
        "widesearch", evaluator.egress_targets(), config.egress_verify_ssl
    )
    assert config.result_identity() == identity
    assert (
        config.build_overrides(
            out_dir=evaluator.metrics_dir,
            checkpoint_path=evaluator.hf_checkpoint_path,
            checkpoint_model_name="candidate",
        )
        == overrides
    )
    assert "proxy_generation_policy" not in overrides


def test_proxy_template_changes_do_not_invalidate_widesearch(
    evaluator, tmp_path, monkeypatch
):
    config = evaluator.autometric_runs_config
    template = tmp_path / "template.jinja"
    template.write_text("first template")
    proxy = ObmProxyManager()
    proxy.chat_template = str(template)
    monkeypatch.setattr(
        proxy, "add_egress_targets", MagicMock(return_value=config.egress_root_urls)
    )
    evaluator.register_egress("widesearch", proxy)
    identity = config.result_identity()
    template.write_text("second template")
    evaluator.register_egress("widesearch", proxy)
    assert config.result_identity() == identity
    template.unlink()
    evaluator.register_egress("widesearch", proxy)
    assert config.result_identity() == identity


@pytest.mark.parametrize(
    "overrides",
    [
        {"gw_rps": 0},
        {"gw_rps": -1},
        {"gw_rps": float("nan")},
        {"gw_rps": float("inf")},
        {"gw_num_retries": 0},
        {"gw_num_retries": True},
    ],
)
def test_invalid_gateway_request_settings(overrides):
    with pytest.raises(ValidationError):
        WideSearchEvaluatorConfig(judge={"model_name": "judge"}, **overrides)


@pytest.mark.parametrize("internet", [False, True])
@pytest.mark.parametrize("gateway", [None, "https://custom.example/search/"])
def test_search_gateway_uses_its_own_proxy_route(
    evaluator, monkeypatch, internet, gateway
):
    monkeypatch.setattr(ws.JD, "internet_is_available", lambda: internet)
    config = evaluator.autometric_runs_config
    config.gw_base = gateway
    targets = {**evaluator.egress_targets(), **config.egress_overrides()}
    assert targets == {
        "rli": "https://rli.sberdevices.ru" if internet else "https://gym.static.space",
        "gateway": gateway.rstrip("/")
        if gateway
        else "https://gigagateway.eye.salute.ru",
    }
    manager = MagicMock()
    manager.is_successful.return_value = True
    factory = MagicMock(return_value=manager)
    monkeypatch.setattr(ws, "SubprocessManager", factory)

    evaluator.run()

    args, kwargs = factory.call_args
    assert json.loads(args[0][-1])["gw_base"] == "http://search-proxy"
    assert kwargs["env"]["RLI_API_URL"] == "http://gateway"
    assert {"gateway", "search-proxy"} <= set(kwargs["env"]["NO_PROXY"].split(","))
    assert kwargs["env"]["no_proxy"] == kwargs["env"]["NO_PROXY"]
    assert config.gw_base == gateway


@pytest.mark.parametrize(
    "verify,configured,requests_ca,curl_ca,expected",
    [
        (False, "/configured.pem", "/requests.pem", "/curl.pem", False),
        (True, None, None, None, True),
        (True, None, None, "/curl.pem", "/curl.pem"),
        (True, None, "/requests.pem", None, "/requests.pem"),
        (True, None, "/requests.pem", "/curl.pem", "/requests.pem"),
        (True, "/configured.pem", "/requests.pem", "/curl.pem", "/configured.pem"),
    ],
)
def test_gateway_proxy_preserves_tls_settings(
    monkeypatch, verify, configured, requests_ca, curl_ca, expected
):
    for name, value in (
        ("REQUESTS_CA_BUNDLE", requests_ca),
        ("CURL_CA_BUNDLE", curl_ca),
    ):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    config = WideSearchEvaluatorConfig(
        judge={"model_name": "judge"}, gw_verify_ssl=verify, ca_bundle=configured
    )

    assert config.egress_verify_ssl == expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"trial_num": 0},
        {"model": {"top_k": 10}},
        {"thread_num": 0},
        {"judge_thread_num": 0},
        {"languages": []},
        {"limit": 0},
        {"model": {"timeout": 0}},
        {"judge": {"model_name": ""}},
        {"judge": {"model_name": " \t "}},
        {"model": {"num_retries": 0}},
        {"ca_bundle": "relative/ca.pem"},
        {"ca_bundle": ""},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValidationError) as error:
        WideSearchEvaluatorConfig(**{"judge": {"model_name": "judge"}, **overrides})
    assert all(item["loc"][0] in overrides for item in error.value.errors())


@pytest.mark.parametrize("failed_phase", ["generation", "evaluation"])
def test_failed_phase_never_publishes_stale_metrics(
    evaluator, monkeypatch, failed_phase
):
    path = evaluator.metrics_dir / "widesearch_metrics.json"
    path.write_text(json.dumps({"widesearch/success_rate": 1.0}))
    manager = MagicMock()
    manager.is_successful.return_value = failed_phase != "generation"
    manager.exit_code = 1
    factory = MagicMock(return_value=manager)
    monkeypatch.setattr(ws, "SubprocessManager", factory)
    evaluator.run()
    evaluator.scoring()
    manager.is_successful.return_value = False
    evaluator.run()
    assert evaluator.get_metrics() == {}
    assert factory.call_count == (1 if failed_phase == "generation" else 2)


@pytest.mark.parametrize("ca_bundle", [None, "/workload/ca.pem"])
@pytest.mark.parametrize("web_fetch_proxy_file", [None, "/run/secrets/web_fetch_proxy"])
def test_successful_phases_delegate_resume_and_publish_metrics(
    evaluator, monkeypatch, ca_bundle, web_fetch_proxy_file
):
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/system/ca.pem")
    monkeypatch.setenv("WEB_FETCH_PROXY_FILE", "/system/web_fetch_proxy")
    config = WideSearchEvaluatorConfig(
        judge={"model_name": "judge"},
        ca_bundle=ca_bundle,
        web_fetch_proxy_file=web_fetch_proxy_file,
    )
    assert config.ca_bundle == ca_bundle
    evaluator.autometric_runs_config.ca_bundle = config.ca_bundle
    evaluator.autometric_runs_config.web_fetch_proxy_file = config.web_fetch_proxy_file
    manager = MagicMock()
    manager.is_successful.return_value = True
    factory = MagicMock(return_value=manager)
    monkeypatch.setattr(ws, "SubprocessManager", factory)
    evaluator.run_phase("generation")
    assert evaluator.get_metrics() == {}
    evaluator.run_phase("evaluation")
    metrics = {"widesearch/success_rate": 0.5, "widesearch/eval_error_rate": 0.0}
    (evaluator.metrics_dir / "widesearch_metrics.json").write_text(json.dumps(metrics))
    assert evaluator.get_metrics() == metrics
    args, kwargs = factory.call_args
    payload = json.loads(args[0][-1])
    assert payload["resume"] is True
    assert kwargs["env"]["RLI_API_URL"] == "http://gateway"
    assert kwargs["env"]["REQUESTS_CA_BUNDLE"] == (ca_bundle or "/system/ca.pem")
    assert kwargs["env"]["WEB_FETCH_PROXY_FILE"] == (
        web_fetch_proxy_file or "/system/web_fetch_proxy"
    )
    assert "ca_bundle" not in payload
    assert "web_fetch_proxy_file" not in payload
    assert args[0][3] == "evaluation"


@pytest.mark.parametrize(
    "content",
    [
        None,
        "{",
        "[]",
        "{}",
        '{"bad": null}',
        '{"bad": NaN}',
        '{"widesearch/infer_failed_rate": 0.1}',
    ],
)
def test_bad_or_failed_results_are_withheld(evaluator, content):
    evaluator.scoring()
    if content is not None:
        (evaluator.metrics_dir / "widesearch_metrics.json").write_text(content)
    assert evaluator.get_metrics() == {}


def test_missing_runner_fails_the_stage(evaluator, monkeypatch):
    manager = MagicMock()
    manager.start.side_effect = OSError("missing runner")
    monkeypatch.setattr(ws, "SubprocessManager", MagicMock(return_value=manager))
    with pytest.raises(OSError, match="missing runner"):
        evaluator.run_phase("generation")
    evaluator.run_phase("evaluation")
    assert evaluator.get_metrics() == {}


def test_jd_identity_contains_protocol_provider_judge_and_trials(evaluator):
    converted = evaluator._convert_metrics_to_jd_keys(
        {"widesearch/success_rate": 0.5, "widesearch/n_tasks": 200}
    )
    assert len(converted) == 1
    key = next(iter(converted))
    assert "CANDIDATE" not in key
    assert "JUDGE_JUDGE" in key
    assert "PROTOCOL_NATIVE" in key
    assert "TRIALS_4" in key
    assert "PROVIDERS_DEFAULT_ROUTES_DEFAULT" in key


@pytest.mark.parametrize("can_send", [True, False])
def test_after_run_uses_current_jd_helpers(evaluator, monkeypatch, can_send):
    monkeypatch.setattr(ws.JD, "can_send_metrics", lambda **kwargs: can_send)
    monkeypatch.setattr(ws.JD, "get_shooter_version", lambda path: "revision")
    send = MagicMock()
    archive = MagicMock(return_value="metrics.tar")
    transfer = MagicMock()
    monkeypatch.setattr(ws.JD, "send_evaluator_metrics", send)
    monkeypatch.setattr(ws.JD, "tar_metrics_dir", archive)
    monkeypatch.setattr(ws.JD, "symlink_metrics_for_transfer", transfer)
    evaluator.after_run({"widesearch/success_rate": 0.5})
    assert send.call_count == int(can_send)
    archive.assert_called_once()
    transfer.assert_called_once()


def test_widesearch_registered_only_for_scoring():
    from node_runner.src.config_model import EvaluatorsConfig
    from node_runner.src.metrics.metrics_manager import EVALUATORS

    config = EvaluatorsConfig(widesearch={"judge": {"model_name": "judge"}})
    assert [name for name, _ in config] == ["widesearch"]
    assert EVALUATORS["widesearch"] is ws.WideSearchEvaluator
    evaluator = ws.WideSearchEvaluator()
    evaluator.autometric_runs_config = config.widesearch
    assert [stage.engine_keys for stage in evaluator.stages()] == [
        ("evaluated",),
        (config.widesearch.judge.model_name,),
    ]


def test_request_overrides_preserve_user_limits(tmp_path):
    config = WideSearchEvaluatorConfig(
        thread_num=3,
        judge_thread_num=2,
        model={"timeout": 42, "num_retries": 7},
        judge={"model_name": "judge", "timeout": 43, "num_retries": 8},
    )
    config.judge_endpoints = {config.judge.model_name: JudgeEndpoint("http://judge", 2)}
    config.apply_defaults(inference_instances=5, base_url="http://candidate")
    payload = config.build_overrides(
        out_dir=tmp_path, checkpoint_path=tmp_path, checkpoint_model_name="candidate"
    )
    assert payload["judge"]["api_base"] == "http://judge/v1"
    assert payload["thread_num"] == 3
    assert payload["judge_thread_num"] == 2
    assert payload["model"]["timeout"] == 42
    assert payload["model"]["num_retries"] == 7
    assert payload["judge"]["timeout"] == 43
    assert payload["judge"]["num_retries"] == 8


@pytest.mark.parametrize(
    "overrides",
    [
        {"languages": ["en"]},
        {"limit": 10},
        {"instance_ids": "1,2"},
        {"model": {"temperature": 0.2}},
        {"judge": {"model_name": "judge", "temperature": 0.3}},
        {"gw_fetchers": "gigacollector"},
        {"tool_protocol": "text"},
    ],
)
def test_result_changing_setup_gets_distinct_jd_key(evaluator, overrides):
    metrics = {"widesearch/success_rate": 0.5}
    previous = evaluator._convert_metrics_to_jd_keys(metrics)
    evaluator.autometric_runs_config = WideSearchEvaluatorConfig.model_validate(
        {**evaluator.autometric_runs_config.model_dump(), **overrides}
    )
    assert evaluator._convert_metrics_to_jd_keys(metrics) != previous


def test_runtime_shape_does_not_change_jd_key(evaluator):
    metrics = {"widesearch/success_rate": 0.5}
    previous = evaluator._convert_metrics_to_jd_keys(metrics)
    config = evaluator.autometric_runs_config
    config.thread_num = 37
    config.judge_thread_num = 12
    config.model.timeout = 42
    config.judge.timeout = 43
    config.model.num_retries = 2
    config.judge.num_retries = 3
    config.resume = False
    config.base_url = "http://another-candidate"
    config.judge_api_base = "http://another-judge"
    config.ca_bundle = "/workload/ca.pem"
    assert evaluator._convert_metrics_to_jd_keys(metrics) == previous


def test_unresolved_judge_endpoint_is_not_fabricated(tmp_path):
    config = WideSearchEvaluatorConfig(
        base_url="http://candidate/v1",
        judge={"model_name": "judge"},
    )
    payload = config.build_overrides(
        out_dir=tmp_path, checkpoint_path=tmp_path, checkpoint_model_name="candidate"
    )
    assert "api_base" not in payload["judge"]
    assert payload["model"]["api_base"] == "http://candidate/v1"
