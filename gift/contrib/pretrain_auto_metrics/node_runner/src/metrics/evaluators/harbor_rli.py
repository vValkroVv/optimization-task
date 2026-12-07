from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import cast
from uuid import uuid4

import yaml

from ...config_model import (
    HarborRliEvaluatorConfig,
    MetricsEvaluatorConfig,
    ModelInfoConfig,
)
from ...job_dispatcher import JD
from ...job_dispatcher.cache_scores.scalar import ScalarCacheScoresBuilder
from ...job_dispatcher.measurement import MeasurementUpload
from ...job_dispatcher.submetrics import MetricValue
from ...logger import Logger
from ...metrics.evaluators.interface import MetricsEvaluator
from ...subprocess_manager import SHOOTER_TIMEOUT_SECONDS, SubprocessManager
from .harbor import task_rewards


class HarborRliEvaluator(MetricsEvaluator):
    autometric_runs_config: HarborRliEvaluatorConfig
    artifacts_path: Path
    metrics_dir: Path
    shooter_version: str

    LATENCY = True

    NAME = "harbor_rli"
    CLI_MODULE = "harbor_rli.cli"
    VERSION_FILE = "/home/user/harbor_rli/harbor_rli_version.txt"
    ENV_ROOT = "/home/user/harbor_rli_env"
    REWARD_KEY: str | None = None
    SHOOTER_NAMES = {
        "cowork-bench": "harbor_rli",
        "harness-bench-lite": "harness_bench",
        "harness-bench-medium": "harness_bench",
        "swe-bench-verified": "swe_bench",
        "swe-bench-multilingual": "swe_bench",
        "terminal-bench-2.0": "terminal_bench",
        "terminal-bench-2.1": "terminal_bench",
    }

    def setup(
        self,
        autometric_runs_config: MetricsEvaluatorConfig,
        artifacts_path: Path,
        hf_checkpoint_path: Path,
        model_info: ModelInfoConfig,
    ) -> None:
        autometric_runs_config = cast(HarborRliEvaluatorConfig, autometric_runs_config)
        self.autometric_runs_config = autometric_runs_config
        self.artifacts_path = Path(artifacts_path)
        self.hf_checkpoint_path = Path(hf_checkpoint_path)
        self.model_info = model_info
        self.node_runner_root = Path(__file__).resolve().parents[3]
        self._version_error = False
        self._identity_error = False
        self._run_fingerprint: dict[str, object] | None = None
        self._create_metrics_dir(self.artifacts_path, self.NAME)
        self.metrics_dir = self.metrics_dir / autometric_runs_config.benchmark
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self._yt_sdk_version = None
        self.runtime_root = self.ENV_ROOT
        version_file = self.VERSION_FILE
        python_path = Path(autometric_runs_config.venv_python)
        if python_path.is_absolute() and python_path.parent.name == "bin":
            self.runtime_root = str(python_path.parent.parent)
            if self.runtime_root != self.ENV_ROOT:
                package = self.CLI_MODULE.split(".", 1)[0]
                version_file = str(
                    Path(self.runtime_root) / package / f"{package}_version.txt"
                )
        if autometric_runs_config.backend in {"yt", "auto"}:
            profile = (
                Path(self.runtime_root)
                / autometric_runs_config.YT_PACKAGE
                / "configs/yt/pretrain-ai-agent"
                / autometric_runs_config.YT_PROFILES[autometric_runs_config.benchmark]
            )
            if autometric_runs_config.yt_config == str(profile) and self.internet:
                autometric_runs_config.yt_config = str(
                    profile.parent / "direct" / profile.name
                )
        self.shooter_version = JD.get_shooter_version(version_file)
        if self.runtime_root != self.ENV_ROOT and self.shooter_version == "PAM_FILE":
            self._version_error = True
        if self.shooter_version.startswith("{"):
            try:
                versions = json.loads(self.shooter_version)
                self._yt_sdk_version = versions.get("yt")
                self.shooter_version = (
                    versions.get("rli")
                    + "+"
                    + versions.get("benchmarks", {}).get(
                        autometric_runs_config.benchmark
                    )
                )
            except (json.JSONDecodeError, AttributeError, TypeError) as error:
                self._version_error = True
                Logger.error(
                    f"Skipping {self.NAME} benchmark={autometric_runs_config.benchmark}: "
                    f"invalid shooter version in {version_file}: {error}"
                )
        self.metrics_path = self.metrics_dir / "metrics.json"
        self.fingerprint_path = self.metrics_dir / f"{self.NAME}_setup.json"

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self.autometric_runs_config.backend in {"rli", "auto"}:
            env.update(self.rli_env())
        if self.autometric_runs_config.backend in {"yt", "auto"}:
            env.setdefault("SWE_SESSION_RUN_ID", "pam_cluster")
            if robot_token := env.get("YT_ROBOT_SWE_TOKEN"):
                env["SWE_YT_TOKEN"] = robot_token
        python_paths = [self.runtime_root]
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = ":".join(python_paths)
        return env

    def _build_cmd(self) -> list[str]:
        payload = self.autometric_runs_config.to_shooter_config()
        if self._run_fingerprint is not None:
            identity = hashlib.sha256(
                json.dumps(self._run_fingerprint, sort_keys=True).encode()
            ).hexdigest()
            if self.autometric_runs_config.force_recalc:
                identity += f"-{uuid4().hex}"
            job_name = payload.get("job-name", self.autometric_runs_config.benchmark)
            payload["job-name"] = f"{job_name}-{identity}"
        config_json = json.dumps(payload)
        return [
            self.autometric_runs_config.venv_python,
            "-m",
            self.CLI_MODULE,
            "run",
            "--benchmark",
            self.autometric_runs_config.benchmark,
            "--metrics-dir",
            str(self.metrics_dir),
            "--config-json",
            config_json,
        ]

    def _fingerprint(self) -> dict[str, object]:
        fingerprint: dict[str, object] = {
            "checkpoint": str(self.hf_checkpoint_path),
            "config": self.autometric_runs_config.cache_config(),
            "shooter_version": self.shooter_version,
        }
        if self.autometric_runs_config.backend in {"yt", "auto"}:
            profile_path = Path(
                cast(str, self.autometric_runs_config.yt_config)
            ).resolve()
            profile = yaml.safe_load(profile_path.read_text())
            identities: dict[str, str] = {}
            for name in ("deployment_config", "manifest"):
                profile_file = Path(profile[name])
                path: Path | None = (
                    profile_file
                    if profile_file.is_absolute()
                    else profile_path.parent / profile_file
                )
                digest = hashlib.sha256()
                seen = set()
                while path is not None:
                    path = path.resolve()
                    if path in seen:
                        raise ValueError(f"YT deployment config extends cycle: {path}")
                    seen.add(path)
                    contents = path.read_bytes()
                    digest.update(hashlib.sha256(contents).digest())
                    parent = None
                    if name == "deployment_config":
                        deployment = yaml.safe_load(contents)
                        if not isinstance(deployment, dict):
                            raise ValueError(f"YT deployment must be a mapping: {path}")
                        parent = deployment.get("extends")
                    if parent and "/" not in parent and not parent.endswith(".yaml"):
                        parent += ".yaml"
                    path = path.parent / parent if parent else None
                identities[name] = digest.hexdigest()
            fingerprint["yt"] = {**identities, "sdk_version": self._yt_sdk_version}
        return fingerprint

    def _load_metrics_payload(self) -> dict | None:
        if self._version_error or self._identity_error:
            return None
        if self.metrics_dir is None or not self.metrics_path.exists():
            Logger.error(f"{self.NAME} metrics file not found at {self.metrics_path}")
            return None
        try:
            payload = self._load_json_file(self.metrics_path)
        except (OSError, TypeError, ValueError) as error:
            Logger.error(
                f"Failed to read {self.NAME} metrics at {self.metrics_path}: {error}"
            )
            return None
        if not isinstance(payload, dict):
            Logger.error(
                f"{self.NAME} metrics at {self.metrics_path} are not an object"
            )
            return None
        return payload

    @staticmethod
    def _numeric_metrics(payload: dict) -> dict[str, float]:
        named_metrics = payload.get("metrics")
        if not isinstance(named_metrics, dict):
            return {}
        return {
            str(name): float(value)
            for name, value in named_metrics.items()
            if type(value) in (int, float) and math.isfinite(value)
        }

    @classmethod
    def _is_publishable_payload(cls, payload: dict) -> bool:
        return payload.get("complete") is True and bool(cls._numeric_metrics(payload))

    def _is_already_calculated(self) -> bool:
        if self.autometric_runs_config.force_recalc:
            return False
        if not self.metrics_path.exists() or not self.fingerprint_path.exists():
            return False
        payload = self._load_metrics_payload()
        if payload is None or not self._is_publishable_payload(payload):
            return False
        try:
            return self._load_json_file(self.fingerprint_path) == self._fingerprint()
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
            return False

    @property
    def offered_load(self) -> int:
        return int(self.autometric_runs_config.n_concurrent or 1)

    def run(self) -> None:
        if self._version_error:
            return
        if self._is_already_calculated():
            Logger.info(f"{self.NAME} already calculated at {self.metrics_path}")
            return
        if not self._capture_fingerprint():
            return
        self.metrics_path.unlink(missing_ok=True)
        self.fingerprint_path.unlink(missing_ok=True)
        env = self._build_env()
        if token_file := self.autometric_runs_config.yt_token_file:
            try:
                with Path(token_file).open() as stream:
                    private = not os.fstat(stream.fileno()).st_mode & 0o077
                    token = stream.read().strip()
            except OSError as error:
                Logger.error(f"Cannot read YT credential file: {error}")
                return
            if not private or not token:
                Logger.error("YT credential file must be private and nonempty")
                return
            env["SWE_YT_TOKEN"] = token
        cmd = self._build_cmd()
        Logger.info(f"Starting {self.NAME} run: {cmd}")
        manager = SubprocessManager(
            cmd,
            self.log_file,
            cwd=str(self.node_runner_root),
            run_name=self.NAME,
            env=env,
            timeout=SHOOTER_TIMEOUT_SECONDS,
        )
        manager.start()
        manager.wait_for_completion()
        manager.log_error()
        self._save_fingerprint()
        Logger.info(f"{self.NAME} run completed")

    def _capture_fingerprint(self) -> bool:
        try:
            self._run_fingerprint = self._fingerprint()
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            self._identity_error = True
            Logger.error(f"Cannot prepare {self.NAME} cache identity: {error}")
            return False
        self._identity_error = False
        return True

    def _save_fingerprint(self) -> None:
        if self._run_fingerprint is None:
            return
        payload = self._load_metrics_payload()
        if payload is not None and self._is_publishable_payload(payload):
            self.fingerprint_path.write_text(
                json.dumps(
                    self._run_fingerprint,
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    def get_metrics(self) -> dict[str, float]:
        payload = self._load_metrics_payload()
        if payload is None or not self._is_publishable_payload(payload):
            return {}
        return self._numeric_metrics(payload)

    def after_run(
        self, metrics: dict[str, float], uploaded: MeasurementUpload | None = None
    ) -> None:
        if self._version_error:
            return
        payload = self._load_metrics_payload()
        if payload is None or not self._is_publishable_payload(payload):
            Logger.warning(
                f"{self.NAME} result is incomplete, skipping JD metrics send"
            )
        else:
            self._send_metrics_to_jd(metrics)
        tar_path = JD.tar_metrics_dir(
            self.metrics_dir, self.artifacts_path, type(self).__name__
        )
        JD.symlink_metrics_for_transfer(
            tar_path, self.hf_checkpoint_path, type(self).__name__
        )

    def _send_metrics_to_jd(self, processed_metrics: dict[str, float]) -> None:
        if not JD.can_send_metrics(
            metrics=processed_metrics,
            hf_checkpoint_path=self.hf_checkpoint_path,
            metrics_dir=self.metrics_dir,
            model_info=self.model_info,
        ):
            return

        jd_metrics: dict[str, MetricValue] = {
            metric_name.replace("/", "_").upper(): value
            for metric_name, value in processed_metrics.items()
        }
        scores = ScalarCacheScoresBuilder(self.metrics_dir, dict(jd_metrics))
        reported_backend: str = self.autometric_runs_config.backend
        if reported_backend == "auto":
            reported_backend = "unknown"
        try:
            payload = json.loads(self.metrics_path.read_text())
            if self.autometric_runs_config.backend == "auto":
                job_result = self._load_json_file(Path(payload["job_result_path"]))
                reported_backend = job_result["execution"]["backend"] or "unknown"
            k = self.autometric_runs_config.pass_at_k
            rewards = task_rewards(
                Path(payload["job_result_path"]),
                k,
                int(payload["total"]),
                binary=True,
                reward_key=self.REWARD_KEY,
            )
            identity = self.autometric_runs_config.cache_config()
            if self.autometric_runs_config.backend in {"yt", "auto"}:
                fingerprint = self._run_fingerprint or self._load_json_file(
                    self.fingerprint_path
                )
                identity = {**identity, "yt": fingerprint["yt"]}
        except (OSError, ValueError, KeyError, TypeError) as error:
            Logger.warning(f"{self.NAME} CI unavailable: {error}")
        else:
            for key in jd_metrics:
                if key.endswith((f"_PASS_AT_{k}", f"_PASS@{k}")):
                    values = [
                        (uid, float(any(trials))) for uid, trials in rewards.items()
                    ]
                else:
                    values = [(uid, sum(trials) / k) for uid, trials in rewards.items()]
                scores.add_metric(
                    key,
                    values,
                    identity,
                )
        JD.send_evaluator_metrics_with_scores(
            scores=scores,
            hf_checkpoint_path=self.hf_checkpoint_path,
            metrics_dir=self.metrics_dir,
            shooter_name=self.SHOOTER_NAMES.get(
                self.autometric_runs_config.benchmark,
                self.autometric_runs_config.benchmark.replace("-", "_"),
            ),
            shooter_version=f"{self.shooter_version}-{self.autometric_runs_config.benchmark}",
            model_info=self.model_info,
            extra_body={"backend": reported_backend},
        )
