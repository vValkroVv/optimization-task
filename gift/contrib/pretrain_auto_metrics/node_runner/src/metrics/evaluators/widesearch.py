import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import cast

from ...config_model import (
    MetricsEvaluatorConfig,
    ModelInfoConfig,
    WideSearchEvaluatorConfig,
)
from ...job_dispatcher import JD
from ...job_dispatcher.measurement import MeasurementUpload
from ...job_dispatcher.submetrics import JDMetricEntry
from ...logger import Logger
from ...subprocess_manager import SHOOTER_TIMEOUT_SECONDS, SubprocessManager
from .interface import ScoringMetricsEvaluator


class WideSearchEvaluator(ScoringMetricsEvaluator):
    autometric_runs_config: WideSearchEvaluatorConfig
    artifacts_path: Path
    metrics_dir: Path

    def egress_targets(self) -> dict[str, str]:
        return {
            **super().egress_targets(),
            "gateway": "https://gigagateway.eye.salute.ru",
        }

    def inference(self) -> None:
        self._phase = "generation"
        self._failed = False
        self._generation_succeeded = False

    def scoring(self) -> None:
        self._phase = "evaluation"

    @property
    def judge_model_name(self) -> str:
        return self.autometric_runs_config.judge.model_name

    @property
    def offered_load(self) -> int:
        return self.autometric_runs_config.thread_num or 1

    def apply_scoring_defaults(
        self, *, inference_instances: int, base_url: str
    ) -> None:
        self.autometric_runs_config.apply_scoring_defaults(
            inference_instances=inference_instances, base_url=base_url
        )

    def setup(
        self,
        autometric_runs_config: MetricsEvaluatorConfig,
        artifacts_path: Path,
        hf_checkpoint_path: Path,
        model_info: ModelInfoConfig,
    ) -> None:
        autometric_runs_config = cast(WideSearchEvaluatorConfig, autometric_runs_config)
        self.autometric_runs_config = autometric_runs_config
        self.artifacts_path = Path(artifacts_path)
        self.hf_checkpoint_path = Path(hf_checkpoint_path)
        self.model_info = model_info
        self._create_metrics_dir(self.artifacts_path, "widesearch")
        self.inference()

    def run_phase(self, phase: str) -> None:
        if phase == "generation":
            self.inference()
        else:
            self.scoring()
        self.run()

    def run(self) -> None:
        if self._phase == "evaluation" and not self._generation_succeeded:
            self._failed = True
            Logger.error(
                "widesearch: generation failed, refusing to score stale outputs"
            )
            return
        _, model_name, _, _ = JD.parse_checkpoint_path(self.hf_checkpoint_path)
        overrides = self.autometric_runs_config.build_overrides(
            out_dir=self.metrics_dir,
            checkpoint_path=self.hf_checkpoint_path,
            checkpoint_model_name=model_name,
        )
        env = dict(os.environ)
        env["TIKTOKEN_CACHE_DIR"] = "/home/user/widesearch/tiktoken_cache"
        env.update(self.rli_env("RLI_API_URL"))
        if self.autometric_runs_config.ca_bundle is not None:
            env["REQUESTS_CA_BUNDLE"] = self.autometric_runs_config.ca_bundle
        if self.autometric_runs_config.web_fetch_proxy_file is not None:
            env["WEB_FETCH_PROXY_FILE"] = (
                self.autometric_runs_config.web_fetch_proxy_file
            )
        manager = SubprocessManager(
            [
                "/home/user/widesearch_env/bin/python",
                "/home/user/widesearch/runner/run_widesearch.py",
                "--phase",
                self._phase,
                "--overrides-json",
                json.dumps(overrides),
            ],
            self.log_file,
            "/home/user/widesearch",
            f"WideSearch {self._phase}",
            env=env,
            timeout=SHOOTER_TIMEOUT_SECONDS,
        )
        manager.start()
        manager.wait_for_completion()
        manager.log_error()
        if not manager.is_successful():
            self._failed = True
            Logger.error(
                f"widesearch: {self._phase} failed with exit code {manager.exit_code}"
            )
            return
        if self._phase == "generation":
            self._generation_succeeded = True

    def get_metrics(self) -> dict[str, float]:
        if self._phase == "generation" or self._failed:
            return {}
        path = self.metrics_dir / "widesearch_metrics.json"
        try:
            raw = json.loads(path.read_text())
            metrics = {name: float(value) for name, value in raw.items()}
        except (OSError, ValueError, TypeError, AttributeError) as error:
            Logger.error(f"widesearch: cannot read metrics at {path}: {error}")
            return {}
        if not metrics or any(not math.isfinite(value) for value in metrics.values()):
            Logger.error(f"widesearch: missing or nonfinite metrics at {path}")
            return {}
        if any(
            metrics.get(f"widesearch/{key}", 0)
            for key in ("infer_failed_rate", "eval_error_rate")
        ):
            Logger.error(
                f"widesearch: infrastructure failures in {path}, metrics withheld"
            )
            return {}
        return metrics

    def _convert_metrics_to_jd_keys(
        self, metrics: dict[str, float]
    ) -> dict[str, JDMetricEntry]:
        config = self.autometric_runs_config
        identity_hash = hashlib.sha256(
            json.dumps(
                config.result_identity(), sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()[:12]
        setup = (
            f"judge_{self.judge_model_name}_search_{config.search_backend}"
            f"_providers_{config.gw_search_providers or 'default'}"
            f"_routes_{config.gw_search_routes or 'default'}"
            f"_protocol_{config.tool_protocol}_force_search_{config.force_search}"
            f"_trials_{config.trial_num}_setup_{identity_hash}"
        )
        return {
            re.sub(r"[^A-Za-z0-9]+", "_", f"{name}_{setup}").strip("_").upper(): value
            for name, value in metrics.items()
            if name.rsplit("/", 1)[-1]
            in {"success_rate", "success_rate_max_n", "row_f1", "item_f1"}
        }

    def after_run(
        self, metrics: dict[str, float], uploaded: MeasurementUpload | None = None
    ) -> None:
        if JD.can_send_metrics(
            metrics=metrics,
            hf_checkpoint_path=self.hf_checkpoint_path,
            metrics_dir=self.metrics_dir,
            model_info=self.model_info,
        ):
            JD.send_evaluator_metrics(
                hf_checkpoint_path=self.hf_checkpoint_path,
                metrics_dir=self.metrics_dir,
                jd_metrics=self._convert_metrics_to_jd_keys(metrics),
                shooter_name="widesearch",
                shooter_version=JD.get_shooter_version(
                    "/home/user/widesearch/widesearch_version.txt"
                ),
                model_info=self.model_info,
            )
        tar_path = JD.tar_metrics_dir(
            self.metrics_dir, self.artifacts_path, type(self).__name__
        )
        JD.symlink_metrics_for_transfer(
            tar_path, self.hf_checkpoint_path, type(self).__name__
        )
