import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from node_runner.src.config_model import (
    EvaluatorsConfig,
    HarborRliEvaluatorConfig,
    ModelInfoConfig,
)
from node_runner.src.job_dispatcher import sync
from node_runner.src.metrics.evaluators import harbor_rli as harbor_module
from node_runner.src.metrics.evaluators.harbor_rli import HarborRliEvaluator
from node_runner.src.metrics.metrics_manager import EVALUATORS

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("backend", [None, "rli", "yt", "auto"])
@pytest.mark.parametrize("version_key", [None, "env-version", "env_version"])
def test_verified_yt_defaults_preserve_version_overrides(
    monkeypatch, backend, version_key
):
    monkeypatch.delenv("HARBOR_YT_CONFIG", raising=False)
    payload = {"backend": backend} if backend is not None else {}
    if backend == "auto":
        payload["backend-concurrency"] = {"rli": 1, "yt": 2}
    if version_key:
        payload["benchmark-kwargs"] = {version_key: "custom-version"}

    config = EvaluatorsConfig.model_validate({"swe_bench": payload}).swe_bench

    assert config.backend == (backend or "yt")
    assert config.allow_internet_access is False
    assert config.yt_config == (
        None
        if backend == "rli"
        else "/home/user/harbor_rli_env/harbor_rli/configs/yt/"
        "pretrain-ai-agent/verified.yaml"
    )
    expected = {version_key: "custom-version"} if version_key else {}
    assert config.benchmark_kwargs == expected


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    "benchmark,profile",
    [
        ("swe-bench-verified", "verified.yaml"),
        ("swe-bench-multilingual", "multilingual.yaml"),
        ("terminal-bench-2.0", "terminal-bench-2.0.yaml"),
        ("terminal-bench-2.1", "terminal-bench-2.1.yaml"),
    ],
)
@pytest.mark.parametrize(
    "venv_python,runtime_root",
    [
        ("/home/user/harbor_rli_env/bin/python", "/home/user/harbor_rli_env"),
        ("/relocated/bin/python", "/relocated"),
        ("python", "/home/user/harbor_rli_env"),
    ],
)
def test_yt_profile_matches_benchmark_and_runtime(
    monkeypatch, explicit, benchmark, profile, venv_python, runtime_root
):
    monkeypatch.setenv("HARBOR_YT_CONFIG", "/environment/profile.yaml")
    payload = {
        "backend": "yt",
        "benchmark": benchmark,
        "venv_python": venv_python,
    }
    if explicit:
        payload["yt-config"] = "/explicit/profile.yaml"

    config = HarborRliEvaluatorConfig.model_validate(payload)

    assert config.yt_config == (
        "/explicit/profile.yaml"
        if explicit
        else f"{runtime_root}/harbor_rli/configs/yt/pretrain-ai-agent/{profile}"
    )


def test_auto_backend_limits_survive_config_and_cli(evaluator_factory, monkeypatch):
    evaluator = evaluator_factory(
        {
            "backend": "auto",
            "backend-concurrency": {"rli": 2, "yt": 5},
            "yt-config": "/profiles/yt.yaml",
        }
    )
    monkeypatch.setattr(evaluator, "get_rli_url", lambda: "https://rli.invalid")
    payload = json.loads(evaluator._build_cmd()[-1])
    assert payload["backend"] == "auto"
    assert payload["backend-concurrency"] == {"rli": 2, "yt": 5}
    assert payload["env-api-base"] == "http://127.0.0.2:29999"
    assert evaluator.offered_load == 7
    assert evaluator._build_env()["RLI_API_BASE"] == "https://rli.invalid"
    assert "127.0.0.2" in evaluator._build_env()["NO_PROXY"].split(",")
    identity = evaluator.autometric_runs_config.cache_config()
    assert identity["backend-concurrency"] == {"rli": 2, "yt": 5}
    assert identity["n-concurrent"] == 7


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "auto"},
        {"backend": "rli", "backend-concurrency": {"rli": 2, "yt": 5}},
        {"backend": "auto", "backend-concurrency": {"rli": 0, "yt": 5}},
        {"backend": "auto", "backend-concurrency": {"rli": True, "yt": 5}},
        {
            "backend": "auto",
            "backend-concurrency": {"rli": 2, "yt": 5},
            "n-concurrent": 7,
        },
    ],
)
def test_auto_backend_rejects_missing_or_ambiguous_capacity(options):
    with pytest.raises(ValidationError):
        HarborRliEvaluatorConfig.model_validate(
            {"benchmark": "swe-bench-verified", **options}
        )


@pytest.mark.parametrize("backend", ["rli", "yt", "mixed"])
def test_auto_reports_observed_backend(
    evaluator_factory, monkeypatch, tmp_path, backend
):
    evaluator = evaluator_factory(
        {
            "backend": "auto",
            "backend-concurrency": {"rli": 1, "yt": 1},
            "yt-config": "/profiles/yt.yaml",
        }
    )
    job_result = tmp_path / "job-result.json"
    job_result.write_text(json.dumps({"execution": {"backend": backend}}))
    evaluator.metrics_path.write_text(json.dumps({"job_result_path": str(job_result)}))
    monkeypatch.setattr(harbor_module.JD, "can_send_metrics", lambda **kwargs: True)
    publish = Mock()
    monkeypatch.setattr(harbor_module.JD, "send_evaluator_metrics_with_scores", publish)
    evaluator._send_metrics_to_jd({"score": 0.5})
    assert publish.call_args.kwargs["extra_body"] == {"backend": backend}


@pytest.mark.parametrize(
    "benchmark, default",
    [
        ("terminal-bench-2.0", True),
        ("terminal-bench-2.1", True),
        ("swe-bench-verified", False),
        ("swe-bench-multilingual", False),
        ("harness-bench-lite", False),
        ("harness-bench-medium", False),
    ],
)
@pytest.mark.parametrize(
    "network_config, explicit",
    [
        ({}, None),
        ({"allow-internet-access": True}, True),
        ({"allow-internet-access": False}, False),
        ({"allow_internet_access": True}, True),
        ({"allow_internet_access": False}, False),
    ],
)
def test_network_defaults_and_explicit_overrides(
    benchmark, default, network_config, explicit
):
    config = HarborRliEvaluatorConfig.model_validate(
        {"benchmark": benchmark, "backend": "rli", **network_config}
    )

    assert config.to_dict()["allow-internet-access"] is (
        default if explicit is None else explicit
    )


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    version_file = tmp_path / "harbor_rli_version.txt"
    version_file.write_text("revision-a\n")
    monkeypatch.setattr(HarborRliEvaluator, "VERSION_FILE", str(version_file))
    return version_file


@pytest.fixture
def evaluator_factory(tmp_path, runtime):
    def build(payload=None):
        payload = dict(payload or {})
        payload.setdefault("benchmark", "terminal-bench-2.0")
        payload.setdefault("backend", "rli")
        config = HarborRliEvaluatorConfig.model_validate(payload)
        config.egress_root_urls = {"rli": "http://127.0.0.2:29999"}
        config.apply_defaults(inference_instances=1, base_url="http://localhost:30000")
        evaluator = HarborRliEvaluator()
        evaluator.setup(
            config,
            artifacts_path=tmp_path / "artifacts",
            hf_checkpoint_path=tmp_path / "global_step_7",
            model_info=ModelInfoConfig(model_class="sft", size="lite", username="u"),
        )
        return evaluator

    return build


def write_metrics(evaluator, *, complete=True, metrics=None):
    evaluator.metrics_path.write_text(
        json.dumps(
            {
                "complete": complete,
                "metrics": metrics
                if metrics is not None
                else {evaluator.metrics_dir.name: 0.5},
            }
        )
    )


@pytest.mark.parametrize(
    "benchmark, concurrency",
    [
        ("terminal-bench-2.0", 8),
        ("terminal-bench-2.1", 8),
        ("harness-bench-lite", 8),
        ("harness-bench-medium", 8),
        ("swe-bench-verified", 8),
        ("swe-bench-multilingual", 8),
    ],
)
def test_cli_contract_and_output_directory(evaluator_factory, benchmark, concurrency):
    evaluator = evaluator_factory(
        {
            "benchmark": benchmark,
            "agent": "mini-swe-agent",
            "venv_python": "python",
            "benchmark-kwargs": {"env-version": "revision-a"},
        }
    )
    cmd = evaluator._build_cmd()
    assert cmd[:6] == [
        "python",
        "-m",
        "harbor_rli.cli",
        "run",
        "--benchmark",
        benchmark,
    ]
    assert cmd[6:9] == ["--metrics-dir", str(evaluator.metrics_dir), "--config-json"]
    payload = json.loads(cmd[-1])
    assert payload["env-version"] == "revision-a"
    assert "task-index" not in payload
    assert "env-name" not in payload
    assert "dataset" not in payload
    assert payload["model-api-base"] == "http://localhost:30000/v1"
    assert payload["n-concurrent"] == concurrency
    assert payload["agent-kwargs"] == {}
    assert "benchmark" not in payload
    assert "benchmark-kwargs" not in payload
    assert "venv_python" not in payload
    assert (
        evaluator.metrics_dir
        == evaluator.artifacts_path / "metrics" / "harbor_rli" / benchmark
    )


@pytest.mark.parametrize("dataset", ["/custom/tasks", "custom-dataset@revision"])
def test_explicit_dataset_overrides_image_default(evaluator_factory, dataset):
    evaluator = evaluator_factory({"benchmark-kwargs": {"dataset": dataset}})
    payload = json.loads(evaluator._build_cmd()[-1])
    assert payload["dataset"] == dataset


def test_cli_omits_unset_endpoint(evaluator_factory):
    evaluator = evaluator_factory()
    evaluator.autometric_runs_config.model_api_base = None
    payload = json.loads(evaluator._build_cmd()[-1])
    assert "model-api-base" not in payload


@pytest.mark.parametrize("pythonpath", [None, "/existing/path"])
def test_runtime_environment(evaluator_factory, monkeypatch, pythonpath):
    evaluator = evaluator_factory()
    monkeypatch.delenv("PYTHONPATH", raising=False)
    if pythonpath is not None:
        monkeypatch.setenv("PYTHONPATH", pythonpath)
    monkeypatch.setattr(evaluator, "get_rli_url", lambda: "https://rli.test")
    env = evaluator._build_env()
    expected_pythonpath = "/home/user/harbor_rli_env"
    if pythonpath:
        expected_pythonpath += f":{pythonpath}"
    assert env["PYTHONPATH"] == expected_pythonpath
    assert evaluator._build_cmd()[0] == "/home/user/harbor_rli_env/bin/python"
    assert env["RLI_API_BASE"] == "https://rli.test"


def test_relocated_venv_uses_matching_code_and_cache_version(
    evaluator_factory, monkeypatch, tmp_path
):
    bundle = tmp_path / "runtime"
    (bundle / "harbor_rli").mkdir(parents=True)
    (bundle / "harbor_rli/harbor_rli_version.txt").write_text("revision-b\n")
    original = evaluator_factory()
    evaluator = evaluator_factory({"venv_python": str(bundle / "bin/python")})
    monkeypatch.setattr(evaluator, "get_rli_url", lambda: "https://rli.test")

    assert evaluator._build_cmd()[0] == str(bundle / "bin/python")
    assert evaluator._build_env()["PYTHONPATH"].split(":")[0] == str(bundle)
    assert evaluator.shooter_version == "revision-b"
    assert evaluator._fingerprint() != original._fingerprint()


def test_relocated_venv_missing_identity_stops_generation(
    evaluator_factory, monkeypatch, tmp_path
):
    evaluator = evaluator_factory(
        {"venv_python": str(tmp_path / "missing-runtime/bin/python")}
    )
    manager = Mock()
    monkeypatch.setattr(harbor_module, "SubprocessManager", manager)

    evaluator.run()

    assert evaluator._version_error
    manager.assert_not_called()


def test_separate_evaluator_defaults_preserve_explicit_values():
    configs = EvaluatorsConfig.model_validate(
        {
            "terminal_bench": {},
            "terminal_bench_2_1": {
                "n-concurrent": 3,
                "model-api-base": "https://external/v1",
                "request-retries": 3,
                "session-ready-poll-interval": 2,
                "create-session-jitter-max-sec": 30,
            },
        }
    )
    payloads = []
    for _, config in configs:
        config.egress_root_urls = {"rli": "http://127.0.0.2:29999"}
        config.apply_defaults(inference_instances=4, base_url="http://localhost:30000")
        payloads.append(config.to_shooter_config())
    assert [payload["n-concurrent"] for payload in payloads] == [32, 3]
    assert [payload["model-api-base"] for payload in payloads] == [
        "http://localhost:30000/v1",
        "https://external/v1",
    ]
    assert [payload["request-retries"] for payload in payloads] == [1, 3]
    assert [payload["session-ready-poll-interval"] for payload in payloads] == [1, 2]
    assert [payload["create-session-jitter-max-sec"] for payload in payloads] == [0, 30]


@pytest.mark.parametrize(
    "payload, message",
    [
        ({}, "Field required"),
        ({"benchmark": "../escape"}, "String should match pattern"),
        ({"benchmark": "terminal-bench-2.0", "runs": []}, "runs is not supported"),
        (
            {
                "benchmark": "terminal-bench-2.0",
                "runs": [{"benchmark": "terminal-bench-2.1"}],
            },
            "runs is not supported",
        ),
    ],
)
def test_invalid_configs(payload, message):
    with pytest.raises(ValidationError, match=message):
        HarborRliEvaluatorConfig.model_validate(payload)


def test_grouped_harbor_evaluator_is_rejected():
    with pytest.raises(ValidationError, match="as separate evaluators"):
        EvaluatorsConfig.model_validate(
            {"harbor_rli": {"runs": [{"benchmark": "terminal-bench-2.0"}]}}
        )


@pytest.mark.parametrize(
    "name, benchmark",
    [
        ("terminal_bench", "terminal-bench-2.0"),
        ("terminal_bench_2_1", "terminal-bench-2.1"),
        ("swe_bench", "swe-bench-verified"),
        ("swe_bench_multilingual", "swe-bench-multilingual"),
        ("harness_bench_lite", "harness-bench-lite"),
        ("harness_bench_medium", "harness-bench-medium"),
        ("cowork_bench", "cowork-bench"),
    ],
)
def test_registered_evaluator_routes_to_harbor_cli(tmp_path, runtime, name, benchmark):
    configs = EvaluatorsConfig.model_validate({name: {"max-tokens": 32768}})
    [(registered_name, config)] = list(configs)
    assert registered_name == name
    config.egress_root_urls = {"rli": "http://127.0.0.2:29999"}
    config.apply_defaults(inference_instances=4, base_url="http://localhost:30000")
    evaluator = EVALUATORS[name]()
    evaluator.setup(
        config,
        artifacts_path=tmp_path / "artifacts",
        hf_checkpoint_path=tmp_path / "global_step_7",
        model_info=ModelInfoConfig(model_class="sft", size="lite", username="u"),
    )
    cmd = evaluator._build_cmd()
    assert cmd[:6] == [
        "/home/user/harbor_rli_env/bin/python",
        "-m",
        "harbor_rli.cli",
        "run",
        "--benchmark",
        benchmark,
    ]
    assert (
        evaluator.metrics_dir == tmp_path / "artifacts" / "metrics" / name / benchmark
    )
    payload = json.loads(cmd[-1])
    assert payload["n-concurrent"] == 32
    assert payload["max-tokens"] == 32768
    assert "benchmark" not in payload
    assert "benchmark-kwargs" not in payload


@pytest.mark.parametrize(
    "key",
    [
        "agent",
        "n-concurrent",
        "n_concurrent",
        "max-steps",
        "max_steps",
    ],
)
def test_adapter_kwargs_cannot_override_common_fields(key):
    with pytest.raises(ValidationError, match="duplicates common fields"):
        HarborRliEvaluatorConfig.model_validate(
            {"benchmark": "terminal-bench-2.0", "benchmark-kwargs": {key: "value"}}
        )


def test_future_benchmark_and_agent_are_adapter_contracts():
    config = HarborRliEvaluatorConfig.model_validate(
        {
            "benchmark": "custom-bench",
            "backend": "rli",
            "agent": "custom-agent",
            "env-version": "v1",
            "benchmark_kwargs": {"custom-mode": True},
        }
    )
    assert config.to_dict()["benchmark-kwargs"] == {"custom-mode": True}
    assert config.to_dict()["env-version"] == "v1"


@pytest.mark.parametrize(
    "benchmark, component",
    [
        ("cowork-bench", "cowork"),
        ("harness-bench-lite", "harness"),
        ("harness-bench-medium", "harness"),
        ("swe-bench-verified", "swe"),
        ("swe-bench-multilingual", "swe"),
        ("terminal-bench-2.0", "terminal20"),
        ("terminal-bench-2.1", "terminal21"),
    ],
)
def test_benchmark_versions_isolate_cache(
    evaluator_factory, runtime, benchmark, component
):
    versions = {
        "rli": "harbor-a+sdk-a",
        "benchmarks": {benchmark: f"{component}.data-a", "other-bench": "other.a"},
    }
    runtime.write_text(json.dumps(versions))
    evaluator = evaluator_factory({"benchmark": benchmark})
    assert evaluator.shooter_version == f"harbor-a+sdk-a+{component}.data-a"
    assert evaluator._capture_fingerprint()
    write_metrics(evaluator)
    evaluator._save_fingerprint()

    versions["benchmarks"]["other-bench"] = "other.b"
    runtime.write_text(json.dumps(versions))
    assert evaluator_factory({"benchmark": benchmark})._is_already_calculated()

    versions["benchmarks"][benchmark] = f"{component}.data-b"
    runtime.write_text(json.dumps(versions))
    assert not evaluator_factory({"benchmark": benchmark})._is_already_calculated()


@pytest.mark.parametrize(
    "contents",
    [
        "{",
        "{}",
        '{"rli": "h+g", "benchmarks": {}}',
        '{"rli": "h+g", "benchmarks": null}',
    ],
)
def test_invalid_version_skips_run_and_cached_metrics(
    evaluator_factory, runtime, process_calls, monkeypatch, contents
):
    cached = evaluator_factory()
    assert cached._capture_fingerprint()
    write_metrics(cached)
    cached._save_fingerprint()
    fingerprint = cached.fingerprint_path.read_text()
    errors = Mock()
    monkeypatch.setattr(harbor_module.Logger, "error", errors)
    runtime.write_text(contents)

    evaluator = evaluator_factory()
    send = Mock()
    archive = Mock()
    monkeypatch.setattr(evaluator, "_send_metrics_to_jd", send)
    monkeypatch.setattr(harbor_module.JD, "tar_metrics_dir", archive)
    evaluator.run()
    evaluator._save_fingerprint()
    evaluator.after_run({"score": 0.5})

    assert process_calls == []
    assert evaluator.get_metrics() == {}
    assert not evaluator._is_already_calculated()
    assert evaluator.fingerprint_path.read_text() == fingerprint
    send.assert_not_called()
    archive.assert_not_called()
    errors.assert_called_once()
    assert str(runtime) in errors.call_args.args[0]
    assert "terminal-bench-2.0" in errors.call_args.args[0]


@pytest.mark.parametrize("has_valid_run", [False, True])
def test_invalid_version_does_not_block_other_evaluators(
    evaluator_factory, runtime, process_calls, has_valid_run
):
    runtime.write_text(
        json.dumps(
            {
                "rli": "h+g",
                "benchmarks": {"terminal-bench-2.0": "terminal20.a"}
                if has_valid_run
                else {},
            }
        )
    )
    terminal = evaluator_factory({"benchmark": "terminal-bench-2.0"})
    cowork = evaluator_factory({"benchmark": "cowork-bench"})
    terminal.run()
    cowork.run()
    assert len(process_calls) == int(has_valid_run)
    assert terminal.get_metrics() == ({"score": 0.5} if has_valid_run else {})
    assert cowork.get_metrics() == {}


def test_image_version_changes_invalidate_cached_results(evaluator_factory, runtime):
    evaluator = evaluator_factory()
    assert evaluator._capture_fingerprint()
    write_metrics(evaluator)
    evaluator._save_fingerprint()
    assert evaluator._is_already_calculated()
    assert evaluator.shooter_version == "revision-a"
    assert evaluator_factory().shooter_version == evaluator.shooter_version
    runtime.write_text("revision-b\n")
    updated = evaluator_factory()
    assert updated.shooter_version == "revision-b"
    assert not updated._is_already_calculated()


@pytest.mark.parametrize(
    "change",
    [
        {"max-tokens": 123},
        {"benchmark-kwargs": {"env-version": "v2"}},
        {"pass-at-k": 2},
        {"n-concurrent": 64},
        {"force-recalc": True},
    ],
)
def test_config_changes_invalidate_cache(evaluator_factory, change):
    evaluator = evaluator_factory()
    assert evaluator._capture_fingerprint()
    write_metrics(evaluator)
    evaluator._save_fingerprint()
    assert not evaluator_factory(change)._is_already_calculated()


def test_runtime_settings_do_not_invalidate_cache(evaluator_factory):
    evaluator = evaluator_factory()
    assert evaluator._capture_fingerprint()
    write_metrics(evaluator)
    evaluator._save_fingerprint()
    updated = evaluator_factory(
        {"job-name": "renamed", "model-api-base": "http://other/v1"}
    )
    assert updated._is_already_calculated()


@pytest.mark.parametrize(
    "state",
    ["missing", "no-fingerprint", "incomplete", "bad-metrics", "bad-fingerprint"],
)
def test_invalid_cache_reruns(evaluator_factory, state):
    evaluator = evaluator_factory()
    if state != "missing":
        write_metrics(evaluator, complete=state != "incomplete")
    if state not in ("missing", "no-fingerprint"):
        evaluator.fingerprint_path.write_text(json.dumps(evaluator._fingerprint()))
    if state == "bad-metrics":
        evaluator.metrics_path.write_text("{")
    if state == "bad-fingerprint":
        evaluator.fingerprint_path.write_text("{")
    assert not evaluator._is_already_calculated()


@pytest.mark.parametrize(
    "contents",
    [
        None,
        "{",
        "[1]",
        "{}",
        '{"complete": true, "metrics": []}',
        '{"complete": false, "metrics": {"score": 1}}',
    ],
)
def test_missing_invalid_or_incomplete_results_are_not_published(
    evaluator_factory, contents
):
    evaluator = evaluator_factory()
    if contents is not None:
        evaluator.metrics_path.write_text(contents)
    assert evaluator.get_metrics() == {}


def test_missing_metrics_directory(evaluator_factory):
    evaluator = evaluator_factory()
    evaluator.metrics_dir = None
    assert evaluator.get_metrics() == {}


def test_only_finite_numeric_metrics_are_published(evaluator_factory):
    evaluator = evaluator_factory()
    write_metrics(
        evaluator,
        metrics={
            "score": 0.5,
            "count": 1,
            "flag": True,
            "nan": float("nan"),
            "inf": float("inf"),
            "label": "text",
        },
    )
    assert evaluator.get_metrics() == {"score": 0.5, "count": 1.0}


@pytest.mark.parametrize(
    "selector",
    [
        {"n-tasks": 1},
        {"task-name": "a"},
        {"exclude-task-name": "a"},
        {"benchmark-kwargs": {"task-id": "a"}},
        {"benchmark-kwargs": {"task_id": "a"}},
        {"benchmark-kwargs": {"tasks": ["task_01_create_hello"]}},
        {"benchmark-kwargs": {"tasks": []}},
    ],
)
@pytest.mark.parametrize(
    "benchmark", ["terminal-bench-2.0", "harness-bench-lite", "harness-bench-medium"]
)
@pytest.mark.parametrize("complete", [False, True])
def test_selector_does_not_override_adapter_completeness(
    evaluator_factory, selector, complete, benchmark
):
    evaluator = evaluator_factory({"benchmark": benchmark, **selector})
    write_metrics(evaluator, complete=complete, metrics={"score": 0.5})
    expected = {"score": 0.5} if complete else {}
    assert evaluator.get_metrics() == expected


def test_separate_evaluators_keep_their_own_metrics(evaluator_factory):
    terminal20 = evaluator_factory({"benchmark": "terminal-bench-2.0"})
    terminal21 = evaluator_factory({"benchmark": "terminal-bench-2.1"})
    write_metrics(terminal20, metrics={"same": 0.25, "tb20": 1})
    write_metrics(terminal21, metrics={"same": 0.75, "tb21": 1})
    assert terminal20.get_metrics() == {"same": 0.25, "tb20": 1}
    assert terminal21.get_metrics() == {"same": 0.75, "tb21": 1}


@pytest.fixture
def process_calls(monkeypatch):
    calls = []

    class FakeManager:
        def __init__(self, cmd, log, **kwargs):
            calls.append((cmd, log, kwargs))
            self.path = Path(cmd[cmd.index("--metrics-dir") + 1])

        def start(self):
            assert not (self.path / "metrics.json").exists()
            assert not (self.path / "harbor_rli_setup.json").exists()
            (self.path / "metrics.json").write_text(
                json.dumps({"complete": True, "metrics": {"score": 0.5}})
            )

        def wait_for_completion(self):
            pass

        def log_error(self):
            pass

    monkeypatch.setattr(harbor_module, "SubprocessManager", FakeManager)
    return calls


def test_single_run_saves_cache_and_skips_completed_run(
    evaluator_factory, process_calls
):
    evaluator = evaluator_factory({"n-concurrent": 3})
    assert evaluator.offered_load == 3
    evaluator.run()
    evaluator.run()
    assert len(process_calls) == 1
    assert process_calls[0][1] == evaluator.log_file
    assert process_calls[0][2]["run_name"] == "harbor_rli"
    assert evaluator.get_metrics() == {"score": 0.5}
    assert evaluator._is_already_calculated()


def test_force_recalc_clears_old_results(evaluator_factory, process_calls):
    evaluator = evaluator_factory({"force-recalc": True})
    assert evaluator._capture_fingerprint()
    write_metrics(evaluator)
    evaluator._save_fingerprint()
    evaluator.run()
    assert len(process_calls) == 1


@pytest.mark.parametrize(
    "change",
    ["backend", "profile", "manifest", "deployment", "shooter", "sdk", "limits"],
)
def test_changed_identity_starts_new_job_and_preserves_previous_attempts(
    evaluator_factory, process_calls, tmp_path, change
):
    manifest = tmp_path / "images.jsonl"
    manifest.write_text('{"image":"first"}')
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text("worker: {child_disk_limit_bytes: 1024}")
    profile = tmp_path / "profile.yaml"
    profile.write_text("deployment_config: deployment.yaml\nmanifest: images.jsonl\n")
    config = {"backend": "yt", "yt-config": str(profile), "job-name": "fixed-job"}
    first = evaluator_factory(config)
    first.run()
    first_job = json.loads(process_calls[-1][0][-1])["job-name"]
    previous = []
    for directory in ("harbor_jobs", "yt_attempts", "backend_attempts"):
        path = first.metrics_dir / directory / first_job / "result.json"
        path.parent.mkdir(parents=True)
        path.write_text('{"original":true}')
        previous.append(path)

    # An interrupted calculation still resumes its own paid attempts.
    write_metrics(first, complete=False)
    evaluator_factory(config).run()
    assert json.loads(process_calls[-1][0][-1])["job-name"] == first_job

    if change == "backend":
        config["backend"] = "rli"
        config.pop("yt-config")
    elif change == "profile":
        other = tmp_path / "other.yaml"
        other.write_text(profile.read_text())
        config["yt-config"] = str(other)
    elif change == "manifest":
        manifest.write_text('{"image":"second"}')
    elif change == "deployment":
        deployment.write_text("worker: {child_disk_limit_bytes: 2048}")
    elif change == "limits":
        config["n-concurrent"] = 16
    updated = evaluator_factory(config)
    if change == "shooter":
        updated.shooter_version = "revision-b"
    elif change == "sdk":
        updated._yt_sdk_version = "revision-b"
    updated.run()

    assert len(process_calls) == 3
    assert json.loads(process_calls[-1][0][-1])["job-name"] != first_job
    assert all(path.read_text() == '{"original":true}' for path in previous)
    assert updated._is_already_calculated()


def test_force_recalc_never_resumes_completed_harbor_job(
    evaluator_factory, process_calls
):
    evaluator = evaluator_factory({"job-name": "fixed-job", "force-recalc": True})
    evaluator.run()
    evaluator.run()
    assert len(process_calls) == 2
    assert (
        json.loads(process_calls[0][0][-1])["job-name"]
        != json.loads(process_calls[1][0][-1])["job-name"]
    )


def test_separate_evaluators_run_pending_and_preserve_cached_results(
    evaluator_factory, monkeypatch
):
    cached = evaluator_factory({"benchmark": "terminal-bench-2.0", "n-concurrent": 3})
    pending = evaluator_factory({"benchmark": "terminal-bench-2.1", "n-concurrent": 2})
    incomplete = evaluator_factory({"benchmark": "custom-bench", "n-concurrent": 1})
    runs = [cached, pending, incomplete]
    assert cached._capture_fingerprint()
    write_metrics(cached)
    cached._save_fingerprint()
    write_metrics(pending, complete=False)
    calls = []

    class FakeManager:
        def __init__(self, cmd, log, **kwargs):
            calls.append(cmd)
            self.path = Path(cmd[cmd.index("--metrics-dir") + 1]) / "metrics.json"

        def start(self):
            assert not self.path.exists()
            self.path.write_text(
                json.dumps(
                    {
                        "complete": self.path == pending.metrics_path,
                        "metrics": {"score": 0.5},
                    }
                )
            )

        def wait_for_completion(self):
            pass

        def log_error(self):
            pass

    monkeypatch.setattr(harbor_module, "SubprocessManager", FakeManager)
    assert [run.offered_load for run in runs] == [3, 2, 1]
    for run in runs:
        run.run()
    assert [cmd[5] for cmd in calls] == ["terminal-bench-2.1", "custom-bench"]
    assert cached.get_metrics() == {"terminal-bench-2.0": 0.5}
    assert pending.get_metrics() == {"score": 0.5}
    assert incomplete.get_metrics() == {}
    assert cached._is_already_calculated()
    assert pending._is_already_calculated()
    assert not incomplete._is_already_calculated()
    write_metrics(incomplete)
    incomplete._save_fingerprint()
    for run in runs:
        run.run()
    assert len(calls) == 2


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize(
    "sync_enabled, online", [(False, False), (True, False), (True, True)]
)
def test_unfinished_runs_defer_archiving_to_metrics_pipeline(
    evaluator_factory, monkeypatch, tmp_path, multiple, sync_enabled, online
):
    evaluator = evaluator_factory({"benchmark": "terminal-bench-2.0"})
    runs = [evaluator]
    if multiple:
        runs.append(evaluator_factory({"benchmark": "terminal-bench-2.1"}))

    class FakeManager:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            for run in runs:
                write_metrics(run, complete=False)

        def wait_for_completion(self):
            pass

        def log_error(self):
            pass

    monkeypatch.setattr(harbor_module, "SubprocessManager", FakeManager)
    monkeypatch.setattr(
        harbor_module.JD, "get_jd_sync_dir", lambda: tmp_path if sync_enabled else None
    )
    monkeypatch.setattr(harbor_module.JD, "internet_is_available", lambda: online)
    archive = Mock(
        side_effect=lambda metrics_dir, *args: metrics_dir / "archive.tar.zst"
    )
    transfer = Mock()
    monkeypatch.setattr(harbor_module.JD, "tar_metrics_dir", archive)
    monkeypatch.setattr(harbor_module.JD, "symlink_metrics_for_transfer", transfer)
    for run in runs:
        run.run()
    archive.assert_not_called()
    transfer.assert_not_called()
    assert evaluator.get_metrics() == {}
    assert all(run.metrics_path.exists() for run in runs)


@pytest.mark.parametrize(
    "state, selector",
    [
        ("missing", {}),
        ("invalid", {}),
        ("incomplete", {}),
        ("incomplete", {"task-name": "a"}),
        (
            "incomplete",
            {
                "benchmark": "harness-bench-lite",
                "benchmark-kwargs": {"tasks": ["task_01_create_hello"]},
            },
        ),
        ("complete", {}),
        ("complete", {"task-name": "*"}),
    ],
)
def test_after_run_publishes_only_adapter_complete_results(
    evaluator_factory, monkeypatch, state, selector
):
    evaluator = evaluator_factory(selector)
    if state == "invalid":
        evaluator.metrics_path.write_text("{")
    elif state != "missing":
        write_metrics(evaluator, complete=state == "complete")
    publish, archive, transfer = Mock(), Mock(), Mock()
    monkeypatch.setattr(evaluator, "_send_metrics_to_jd", publish)
    monkeypatch.setattr(harbor_module.JD, "tar_metrics_dir", archive)
    monkeypatch.setattr(harbor_module.JD, "symlink_metrics_for_transfer", transfer)
    evaluator.after_run(evaluator.get_metrics(), None)
    assert publish.call_count == int(state == "complete")
    assert archive.call_count == transfer.call_count == 1


@pytest.mark.parametrize("state", ["missing", "invalid", "incomplete"])
@pytest.mark.parametrize("online", [False, True])
def test_partial_runs_archive_failed_results_only_offline(
    evaluator_factory, monkeypatch, tmp_path, state, online
):
    complete = evaluator_factory({"benchmark": "terminal-bench-2.0"})
    failed = evaluator_factory({"benchmark": "terminal-bench-2.1"})
    write_metrics(complete)
    if state == "invalid":
        failed.metrics_path.write_text("{")
    elif state == "incomplete":
        write_metrics(failed, complete=False)
    successful_publish, failed_publish = Mock(), Mock()
    monkeypatch.setattr(complete, "_send_metrics_to_jd", successful_publish)
    monkeypatch.setattr(failed, "_send_metrics_to_jd", failed_publish)
    monkeypatch.setattr(harbor_module.JD, "internet_is_available", lambda: online)
    monkeypatch.setattr(harbor_module.JD, "get_jd_sync_dir", lambda: tmp_path / "sync")
    compressor, transfer = Mock(), Mock()
    monkeypatch.setattr(sync, "SubprocessManager", compressor)
    monkeypatch.setattr(harbor_module.JD, "symlink_metrics_for_transfer", transfer)

    metrics = complete.get_metrics()
    complete.after_run(metrics)
    failed.after_run(failed.get_metrics())

    assert metrics == {"terminal-bench-2.0": 0.5}
    successful_publish.assert_called_once_with(metrics)
    failed_publish.assert_not_called()
    assert compressor.call_count == (0 if online else 2)
    expected_archives = (
        [None, None]
        if online
        else [
            complete.artifacts_path / "terminal-bench-2.0_artifacts.tar.zst",
            failed.artifacts_path / "terminal-bench-2.1_artifacts.tar.zst",
        ]
    )
    assert [call.args[0] for call in transfer.call_args_list] == expected_archives


@pytest.mark.parametrize(
    "benchmark, shooter",
    [
        ("harness-bench-lite", "harness_bench"),
        ("harness-bench-medium", "harness_bench"),
        ("swe-bench-verified", "swe_bench"),
        ("swe-bench-multilingual", "swe_bench"),
        ("terminal-bench-2.0", "terminal_bench"),
        ("terminal-bench-2.1", "terminal_bench"),
        ("custom-bench", "custom_bench"),
    ],
)
def test_jd_identity_and_task_scores(
    evaluator_factory, harbor_job, monkeypatch, benchmark, shooter
):
    evaluator = evaluator_factory({"benchmark": benchmark, "pass-at-k": 2})
    path = harbor_job({"a": [1, 0], "b": [0, 0]})
    evaluator.metrics_path.write_text(
        json.dumps({"job_result_path": str(path), "total": 4})
    )
    publish = Mock()
    monkeypatch.setattr(harbor_module.JD, "can_send_metrics", lambda **kwargs: True)
    monkeypatch.setattr(harbor_module.JD, "send_evaluator_metrics_with_scores", publish)
    evaluator._send_metrics_to_jd(
        {"quality/mean": 0.25, "quality/pass_at_2": 0.5, "quality/pass@2": 0.5}
    )
    payload = publish.call_args.kwargs
    assert payload["shooter_name"] == shooter
    assert payload["shooter_version"] == f"{evaluator.shooter_version}-{benchmark}"
    assert payload["scores"].metrics == {
        "QUALITY_MEAN": 0.25,
        "QUALITY_PASS_AT_2": 0.5,
        "QUALITY_PASS@2": 0.5,
    }
    assert {
        key: [row["score"] for row in rows]
        for key, rows in payload["scores"].records.items()
    } == {
        "QUALITY_MEAN": [0.5, 0.0],
        "QUALITY_PASS_AT_2": [1.0, 0.0],
        "QUALITY_PASS@2": [1.0, 0.0],
    }


@pytest.mark.parametrize("can_send", [True, False])
def test_jd_without_task_scores(evaluator_factory, monkeypatch, can_send):
    evaluator = evaluator_factory()
    publish = Mock()
    monkeypatch.setattr(harbor_module.JD, "can_send_metrics", lambda **kwargs: can_send)
    monkeypatch.setattr(harbor_module.JD, "send_evaluator_metrics_with_scores", publish)
    evaluator._send_metrics_to_jd({"score": 0.5})
    assert publish.call_count == int(can_send)
    if can_send:
        assert publish.call_args.kwargs["scores"].records == {}


@pytest.mark.parametrize("benchmark", ["harness-bench-lite", "harness-bench-medium"])
def test_explicit_task_index_is_forwarded_to_cli(evaluator_factory, benchmark):
    evaluator = evaluator_factory(
        {
            "benchmark": benchmark,
            "benchmark-kwargs": {"task-index": "/custom/task-index.json"},
        }
    )
    payload = json.loads(evaluator._build_cmd()[-1])
    assert payload["task-index"] == "/custom/task-index.json"


@pytest.mark.parametrize("benchmark", ["harness-bench-lite", "harness-bench-medium"])
def test_benchmark_kwargs_preserve_harness_options(benchmark):
    options = {
        "recursion-limit": 80,
        "transient-attempts": 8,
        "forward-reasoning-history": False,
    }
    config = HarborRliEvaluatorConfig.model_validate(
        {"benchmark": benchmark, "backend": "rli", "benchmark_kwargs": options}
    )
    assert config.to_dict()["benchmark-kwargs"] == options


@pytest.mark.parametrize(
    "selector",
    [
        {"n-tasks": 1},
        {"task-name": "a"},
        {"exclude-task-name": "a"},
        {"benchmark-kwargs": {"task-id": "a"}},
        {"benchmark-kwargs": {"task_id": "a"}},
    ],
)
def test_filtered_results_are_available(evaluator_factory, selector):
    evaluator = evaluator_factory({"benchmark": "swe-bench-verified", **selector})
    write_metrics(evaluator)
    assert evaluator.get_metrics() == {"swe-bench-verified": 0.5}


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize(
    "sync_enabled, online", [(False, False), (True, False), (True, True)]
)
def test_run_leaves_archiving_to_after_run(
    evaluator_factory, monkeypatch, tmp_path, multiple, sync_enabled, online
):
    evaluator = evaluator_factory({"benchmark": "swe-bench-verified"})
    runs = [evaluator]
    if multiple:
        runs.append(evaluator_factory({"benchmark": "swe-bench-multilingual"}))

    class FakeManager:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            for run in runs:
                write_metrics(run, complete=False)

        def wait_for_completion(self):
            pass

        def log_error(self):
            pass

    monkeypatch.setattr(harbor_module, "SubprocessManager", FakeManager)
    monkeypatch.setattr(
        harbor_module.JD, "get_jd_sync_dir", lambda: tmp_path if sync_enabled else None
    )
    monkeypatch.setattr(harbor_module.JD, "internet_is_available", lambda: online)
    archive = Mock(
        side_effect=lambda metrics_dir, *args: metrics_dir / "archive.tar.zst"
    )
    transfer = Mock()
    monkeypatch.setattr(harbor_module.JD, "tar_metrics_dir", archive)
    monkeypatch.setattr(harbor_module.JD, "symlink_metrics_for_transfer", transfer)
    for run in runs:
        run.run()
    archive.assert_not_called()
    transfer.assert_not_called()
    assert evaluator.get_metrics() == {}
    assert all(run.metrics_path.exists() for run in runs)


@pytest.mark.parametrize("state", ["missing", "incomplete", "filtered", "complete"])
def test_after_run_publishes_complete_results(evaluator_factory, monkeypatch, state):
    payload = {"benchmark": "swe-bench-verified"}
    if state == "filtered":
        payload["task-name"] = "a"
    evaluator = evaluator_factory(payload)
    if state != "missing":
        write_metrics(evaluator, complete=state != "incomplete")
    publish, archive, transfer = Mock(), Mock(), Mock()
    monkeypatch.setattr(evaluator, "_send_metrics_to_jd", publish)
    monkeypatch.setattr(harbor_module.JD, "tar_metrics_dir", archive)
    monkeypatch.setattr(harbor_module.JD, "symlink_metrics_for_transfer", transfer)
    evaluator.after_run(evaluator.get_metrics())
    assert publish.call_count == int(state in ("filtered", "complete"))
    assert archive.call_count == transfer.call_count == 1


@pytest.mark.parametrize("backend", ["rli", "yt"])
def test_backend_config_validation(backend, monkeypatch):
    monkeypatch.setenv("HARBOR_YT_CONFIG", "/profiles/yt.yaml")
    config = HarborRliEvaluatorConfig(benchmark="swe-bench-verified", backend=backend)
    assert config.backend == backend
    with pytest.raises(ValidationError):
        HarborRliEvaluatorConfig(benchmark="swe-bench-verified", backend="docker")


def test_yt_cache_identity_includes_manifest_content(
    evaluator_factory, tmp_path, monkeypatch
):
    manifest = tmp_path / "images.jsonl"
    manifest.write_text('{"image":"first-digest"}')
    (tmp_path / "deployment.yaml").write_text("deployment: {alias_prefix: isolated}")
    profile = tmp_path / "yt.yaml"
    profile.write_text("deployment_config: deployment.yaml\nmanifest: images.jsonl\n")
    evaluator = evaluator_factory({"backend": "yt", "yt-config": str(profile)})
    rli = evaluator_factory()
    assert evaluator._fingerprint() != rli._fingerprint()
    first = evaluator._fingerprint()
    manifest.write_text('{"image":"second-digest"}')
    assert evaluator._fingerprint() != first
    monkeypatch.setattr(
        evaluator,
        "get_rli_url",
        Mock(side_effect=AssertionError("YT requested RLI URL")),
    )
    evaluator.autometric_runs_config.egress_root_urls = {}
    evaluator._build_env()
    payload = json.loads(evaluator._build_cmd()[-1])
    assert payload["backend"] == "yt"
    assert payload["yt-config"] == str(profile)
    assert "env-api-base" not in payload


def test_yt_prefers_robot_credential(evaluator_factory, monkeypatch):
    monkeypatch.setenv("SWE_YT_TOKEN", "launcher-token")
    monkeypatch.setenv("YT_ROBOT_SWE_TOKEN", "robot-token")
    evaluator = evaluator_factory({"backend": "yt"})

    assert evaluator._build_env()["SWE_YT_TOKEN"] == "robot-token"


@pytest.mark.parametrize("credential", ["private", "missing", "empty", "public"])
def test_yt_token_file_is_only_passed_to_child_environment(
    evaluator_factory, tmp_path, monkeypatch, process_calls, credential
):
    (tmp_path / "images.jsonl").write_text("{}")
    (tmp_path / "deployment.yaml").write_text("deployment: {alias_prefix: isolated}")
    profile = tmp_path / "profile.yaml"
    profile.write_text("deployment_config: deployment.yaml\nmanifest: images.jsonl\n")
    token_file = tmp_path / "robot-token"
    if credential != "missing":
        token_file.write_text("" if credential == "empty" else "synthetic-yt-secret\n")
        token_file.chmod(0o644 if credential == "public" else 0o600)
    monkeypatch.setenv("SWE_YT_TOKEN", "previous-token")
    monkeypatch.setenv("YT_ROBOT_SWE_TOKEN", "robot-token")
    evaluator = evaluator_factory(
        {
            "backend": "yt",
            "yt-config": str(profile),
            "yt-token-file": str(token_file),
        }
    )
    config = evaluator.autometric_runs_config
    assert "yt-token-file" not in config.cache_config()
    assert "yt-token-file" not in config.to_shooter_config()
    evaluator.run()
    assert harbor_module.os.environ["SWE_YT_TOKEN"] == "previous-token"
    if credential == "private":
        assert len(process_calls) == 1
        command, _, kwargs = process_calls[0]
        assert kwargs["env"]["SWE_YT_TOKEN"] == "synthetic-yt-secret"
        assert "synthetic-yt-secret" not in str(command) + str(evaluator._fingerprint())
        assert token_file.exists()
    else:
        assert process_calls == []
        assert not evaluator.metrics_path.exists()


def test_rli_rejects_yt_token_file():
    with pytest.raises(ValidationError, match="yt-token-file requires backend=yt/auto"):
        HarborRliEvaluatorConfig(
            benchmark="swe-bench-verified",
            backend="rli",
            yt_token_file="/private/token",
        )


def test_yt_cache_identity_tracks_inherited_deployment_config(
    evaluator_factory, tmp_path, monkeypatch
):
    (tmp_path / "images.jsonl").write_text("{}")
    (tmp_path / "deployment.yaml").write_text(
        "extends: base\ndeployment: {alias_prefix: isolated}"
    )
    base = tmp_path / "base.yaml"
    base.write_text("worker: {child_disk_limit_bytes: 1024}")
    profile = tmp_path / "profile.yaml"
    profile.write_text("deployment_config: deployment.yaml\nmanifest: images.jsonl\n")
    evaluator = evaluator_factory()
    evaluator.autometric_runs_config.backend = "yt"
    evaluator.autometric_runs_config.yt_config = str(profile)
    before = evaluator._fingerprint()
    base.write_text("worker: {child_disk_limit_bytes: 2048}")
    assert evaluator._fingerprint() != before


def test_unsupported_yt_benchmark_fails_in_config():
    with pytest.raises(ValidationError, match="YT backend is not configured"):
        HarborRliEvaluatorConfig(benchmark="cowork-bench", backend="yt")


@pytest.mark.parametrize("invalid", ["missing", "yaml", "key", "cycle", "empty"])
@pytest.mark.parametrize("cached", [False, True])
def test_invalid_yt_identity_prevents_generation(
    evaluator_factory, tmp_path, monkeypatch, invalid, cached
):
    profile = tmp_path / "profile.yaml"
    (tmp_path / "deployment.yaml").write_text("extends: deployment.yaml\n")
    (tmp_path / "images.jsonl").write_text("{}")
    if invalid == "yaml":
        profile.write_text("manifest: [\n")
    elif invalid == "key":
        profile.write_text("manifest: images.jsonl\n")
    elif invalid in {"cycle", "empty"}:
        profile.write_text(
            "deployment_config: deployment.yaml\nmanifest: images.jsonl\n"
        )
        if invalid == "empty":
            (tmp_path / "deployment.yaml").write_text("")
    evaluator = evaluator_factory({"backend": "yt", "yt-config": str(profile)})
    if cached:
        write_metrics(evaluator)
        evaluator.fingerprint_path.write_text("{}")
    launch = Mock()
    monkeypatch.setattr(harbor_module, "SubprocessManager", launch)
    evaluator.run()
    launch.assert_not_called()
    assert evaluator.fingerprint_path.exists() is cached
    assert evaluator.metrics_path.exists() is cached
    assert evaluator.get_metrics() == {}
    publish = Mock()
    monkeypatch.setattr(evaluator, "_send_metrics_to_jd", publish)
    monkeypatch.setattr(harbor_module.JD, "tar_metrics_dir", Mock())
    monkeypatch.setattr(harbor_module.JD, "symlink_metrics_for_transfer", Mock())
    evaluator.after_run({"stale/reward": 1})
    publish.assert_not_called()


def test_yt_profile_accepts_absolute_paths(evaluator_factory, tmp_path):
    manifest = tmp_path / "images.jsonl"
    manifest.write_text("{}")
    deployment = tmp_path / "deployment.yaml"
    deployment.write_text("deployment: {alias_prefix: isolated}\n")
    profile = tmp_path / "profile.yaml"
    profile.write_text(f"deployment_config: {deployment}\nmanifest: {manifest}\n")
    explicit = evaluator_factory({"backend": "yt", "yt-config": str(profile)})
    assert explicit._capture_fingerprint()
    assert set(explicit._fingerprint()["yt"]) == {
        "manifest",
        "deployment_config",
        "sdk_version",
    }


def test_yt_result_keeps_identity_from_before_generation(
    evaluator_factory, tmp_path, monkeypatch, process_calls
):
    manifest = tmp_path / "images.jsonl"
    manifest.write_text("{}")
    (tmp_path / "deployment.yaml").write_text("worker: {child_disk_limit_bytes: 1024}")
    profile = tmp_path / "profile.yaml"
    profile.write_text("deployment_config: deployment.yaml\nmanifest: images.jsonl\n")
    evaluator = evaluator_factory({"backend": "yt", "yt-config": str(profile)})
    before = evaluator._fingerprint()
    original = harbor_module.SubprocessManager

    class UpdatingManager(original):
        def wait_for_completion(self):
            manifest.write_text('{"changed":true}')

    monkeypatch.setattr(harbor_module, "SubprocessManager", UpdatingManager)
    evaluator.run()
    assert json.loads(evaluator.fingerprint_path.read_text()) == before
    assert evaluator._is_already_calculated() is False


def test_yt_jd_cache_uses_recorded_manifest_identity(
    evaluator_factory, harbor_job, monkeypatch
):
    evaluator = evaluator_factory({"backend": "yt", "yt-config": "/profiles/yt.yaml"})
    path = harbor_job({"a": [1], "b": [0]})
    evaluator.metrics_path.write_text(
        json.dumps({"job_result_path": str(path), "total": 2})
    )
    publish = Mock()
    monkeypatch.setattr(harbor_module.JD, "can_send_metrics", lambda **kwargs: True)
    monkeypatch.setattr(harbor_module.JD, "send_evaluator_metrics_with_scores", publish)
    ids = []
    for manifest in ("first", "second"):
        evaluator.fingerprint_path.write_text(
            json.dumps({"yt": {"manifest": manifest, "sdk_version": "pinned"}})
        )
        evaluator._send_metrics_to_jd({"quality/mean": 0.5})
        ids.append(
            [
                row["uid"]
                for row in publish.call_args.kwargs["scores"].records["QUALITY_MEAN"]
            ]
        )
    assert ids[0] != ids[1]


@pytest.mark.parametrize("limits", [{"rli": 2, "yt": 2}, {"rli": 2, "yt": 1}])
def test_auto_cache_identity_tracks_limits_and_yt_manifest(
    evaluator_factory, tmp_path, limits
):
    manifest = tmp_path / "images.jsonl"
    manifest.write_text('{"image":"first"}')
    (tmp_path / "deployment.yaml").write_text("worker: {}")
    profile = tmp_path / "yt.yaml"
    profile.write_text("deployment_config: deployment.yaml\nmanifest: images.jsonl\n")
    config = {
        "backend": "auto",
        "backend-concurrency": {"rli": 1, "yt": 2},
        "yt-config": str(profile),
    }
    evaluator = evaluator_factory(config)
    before = evaluator._fingerprint()
    manifest.write_text('{"image":"second"}')
    assert evaluator._fingerprint() != before
    manifest.write_text('{"image":"first"}')
    assert evaluator._capture_fingerprint()
    write_metrics(evaluator)
    evaluator._save_fingerprint()
    assert evaluator_factory(config)._is_already_calculated()
    other = evaluator_factory({**config, "backend-concurrency": limits})
    assert other._fingerprint() != before
    assert not other._is_already_calculated()


def test_missing_pre_run_identity_does_not_create_cache(evaluator_factory, monkeypatch):
    evaluator = evaluator_factory()
    write_metrics(evaluator)
    fingerprint = Mock(
        side_effect=AssertionError("Identity recomputed after generation")
    )
    monkeypatch.setattr(evaluator, "_fingerprint", fingerprint)

    evaluator._save_fingerprint()

    fingerprint.assert_not_called()
    assert not evaluator.fingerprint_path.exists()
    assert evaluator.get_metrics() == {"terminal-bench-2.0": 0.5}


@pytest.mark.parametrize(
    "benchmark",
    [
        "swe-bench-verified",
        "swe-bench-multilingual",
        "terminal-bench-2.0",
        "terminal-bench-2.1",
        "harness-bench-lite",
        "harness-bench-medium",
        "cowork-bench",
    ],
)
@pytest.mark.parametrize("alias", ["max-steps", "max_steps"])
def test_max_steps_reaches_shooter_config(benchmark, alias):
    config = HarborRliEvaluatorConfig.model_validate(
        {"benchmark": benchmark, "backend": "rli", alias: 250}
    )
    config.egress_root_urls = {"rli": "http://127.0.0.2:29999"}
    payload = config.to_shooter_config()
    assert payload["max-steps"] == 250
    assert "max_steps" not in payload


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "invalid"])
def test_max_steps_rejects_invalid_values(value):
    with pytest.raises(ValidationError):
        HarborRliEvaluatorConfig.model_validate(
            {"benchmark": "terminal-bench-2.1", "max-steps": value}
        )


def test_omitted_max_steps_preserves_agent_default():
    config = HarborRliEvaluatorConfig(benchmark="terminal-bench-2.1")
    config.egress_root_urls = {"rli": "http://127.0.0.2:29999"}
    assert "max-steps" not in config.to_shooter_config()
