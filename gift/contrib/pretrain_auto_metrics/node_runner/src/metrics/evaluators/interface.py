from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, ClassVar, Optional
from urllib.parse import urlsplit

from ...job_dispatcher import JD
from ...job_dispatcher.cache_scores import CacheScoresBuilder
from ...job_dispatcher.measurement import MeasurementFiles, MeasurementUpload
from ...config_model import (
    MetricsEvaluatorConfig,
    ModelInfoConfig,
)
from ...obm_proxy.obm_proxy_manager import ObmProxyManager
from ...trace.events.model import PhaseName

EVALUATED = "evaluated"


@dataclass(frozen=True)
class Stage:
    engine_keys: tuple[str, ...]
    run: Callable[[], None]
    pins_workers: bool = False

    @property
    def judge(self) -> str | None:
        for key in self.engine_keys:
            if key != EVALUATED:
                return key
        return None

    @property
    def phase(self) -> PhaseName:
        uses_evaluated = EVALUATED in self.engine_keys
        uses_judge = self.judge is not None
        if not uses_evaluated:
            return "scoring"
        if uses_judge:
            return "parallel"
        return "single"


class MetricsEvaluator(ABC):
    LATENCY = False
    PUBLISH_PARTIAL_METRICS = False
    METRICS_DIR_NAME: ClassVar[str]
    hf_checkpoint_path: Path
    run: Callable[[], None]

    def __init__(self) -> None:
        self.autometric_runs_config: MetricsEvaluatorConfig | None = None
        self.artifacts_path: Path | None = None
        self.metrics_dir: Path | None = None
        self.measurement_files: MeasurementFiles | None = None
        self.cmds_to_run = None

    @property
    def egress_root_urls(self) -> dict[str, str]:
        assert self.autometric_runs_config is not None
        return self.autometric_runs_config.egress_root_urls

    @property
    def internet(self) -> bool:
        return JD.internet_is_available()

    @staticmethod
    def _pythonpath_without_contrib_lm_eval(pythonpath: str) -> str:
        return ":".join(
            p
            for p in pythonpath.split(":")
            if p and "contrib/lm_evaluation_harness" not in p
        )

    @staticmethod
    def _load_json_file(file_path: Path) -> dict:
        with open(file_path, "r") as f:
            return json.load(f)

    def _create_metrics_dir(self, artifacts_path: Path, evaluator_name: str) -> None:
        self.metrics_dir = Path(artifacts_path, "metrics", evaluator_name)
        os.makedirs(self.metrics_dir, exist_ok=True)

    def _create_measurement_files(
        self, hf_checkpoint_path: Path, evaluator_name: str
    ) -> None:
        assert self.metrics_dir is not None
        self.measurement_files = MeasurementFiles(
            self.metrics_dir,
            JD.read_metrics_files_mtime_ns(
                JD.checkpoint_artifacts_path(hf_checkpoint_path), evaluator_name
            ),
        )

    def measured_files_mtime_ns(self) -> Optional[int]:
        return self.measurement_files.mtime_ns() if self.measurement_files else None

    @property
    def log_file(self) -> Path:
        assert self.metrics_dir is not None
        return self.metrics_dir / "autometrics.log"

    def get_rli_url(self) -> str:
        return self.egress_root_urls["rli"]

    def rli_env(
        self, variable: str = "RLI_API_BASE", *, env: Mapping[str, str] | None = None
    ) -> dict[str, str]:
        url = self.get_rli_url()
        env = os.environ if env is None else env
        no_proxy = ",".join(
            filter(
                None,
                (
                    env.get("NO_PROXY"),
                    env.get("no_proxy"),
                    *(
                        urlsplit(root).hostname
                        for root in self.egress_root_urls.values()
                    ),
                ),
            )
        )
        return {variable: url, "NO_PROXY": no_proxy, "no_proxy": no_proxy}

    def egress_targets(self) -> dict[str, str]:
        if self.internet:
            return {"rli": "https://rli.sberdevices.ru"}
        return {"rli": "https://gym.static.space"}

    def register_egress(self, shooter: str, proxy: ObmProxyManager) -> None:
        config = self.autometric_runs_config
        assert config is not None
        config.egress_root_urls = proxy.add_egress_targets(
            shooter,
            {**self.egress_targets(), **config.egress_overrides()},
            config.egress_verify_ssl,
        )

    def get_yt_url(self) -> str:
        if JD.internet_is_available():
            return "http://yt.eye.salute.ru:8888"
        return "http://saurus.static.space:8888"

    @abstractmethod
    def setup(
        self,
        autometric_runs_config: MetricsEvaluatorConfig,
        artifacts_path: Path,
        hf_checkpoint_path: Path,
        model_info: ModelInfoConfig,
    ) -> None:
        """
        Method for setting up the evaluator of metrics.

        :param: autometric_runs_config: MetricsEvaluatorConfig
        :param: artifacts_path: Path
        :param: hf_checkpoint_path: Path
        :param: model_info: ModelInfoConfig
        :return: None
        """
        ...

    @abstractmethod
    def get_metrics(self) -> dict[str, float]:
        """
        Method for parsing/converting metrics to dict for saving in wandb/tensorboard etc.

        Format: key: metric_name, value: metric_value

        Example:
        {
            "mmlu_pro/biology/5-shot/exact_match.custom-extract": 0.6387726638772664,
            "mmlu_pro/business/5-shot/exact_match.custom-extract": 0.44106463878326996,
            "mmlu_pro/health/5-shot/exact_match.custom-extract": 0.4877750611246944,
            "hellaswag/0-shot/acc": 0.5121951219512195,
            "gsm8k/4-shot/exact_match.strict-match": 0.7422289613343442,
            "gsm8k/4-shot/exact_match.flexible-extract": 0.7422289613343442,
            "hendrycks_math/4-shot/exact_match": 0.2272,
            "openbookqa/5-shot/acc": 0.392,
            "openbookqa/5-shot/acc_norm": 0.488,
        }

        :param: None

        :return: dict[str, float]
        """
        ...

    @abstractmethod
    def after_run(
        self, metrics: dict[str, float], uploaded: Optional[MeasurementUpload] = None
    ) -> None:
        """
        Method for cleaning up after the evaluator of metrics.

        :param: metrics: dict[str, float]

        :return: None
        """
        ...

    def stages(self) -> list[Stage]:
        return [Stage((EVALUATED,), self.run)]

    def make_cache_scores_builder(
        self, run_files: Optional[set[Path]] = None
    ) -> Optional[CacheScoresBuilder]:
        return None

    def measurement_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        return metrics

    @staticmethod
    def _model_slug(model_name: str) -> str:
        bare_name = model_name.rsplit(":", 1)[-1].rsplit("/", 1)[-1]
        return re.sub(r"[^a-z0-9]+", "_", bare_name.lower()).strip("_")


class ScoringMetricsEvaluator(MetricsEvaluator):
    SCORING_PHASE = "evaluation"

    def stages(self) -> list[Stage]:
        assert self.autometric_runs_config is not None
        (judge,) = self.autometric_runs_config.secondary_model_names
        generation = partial(self.run_phase, "generation")
        scoring = partial(self.run_phase, self.SCORING_PHASE)
        return [
            Stage((EVALUATED,), generation),
            Stage((judge,), scoring),
        ]

    @abstractmethod
    def run_phase(self, phase: str) -> None: ...


class ParallelInferenceEvaluator(MetricsEvaluator):
    def stages(self) -> list[Stage]:
        assert self.autometric_runs_config is not None
        stages = []
        for judge in self.autometric_runs_config.secondary_model_names:
            run_with_judge = partial(self.run_on_model_name, judge)
            stages.append(Stage((EVALUATED, judge), run_with_judge))
        return stages

    @abstractmethod
    def run_on_model_name(
        self,
        model_name: str,
    ) -> None: ...
