import json
from pathlib import Path

from ...config_model import HealthAdminBenchEvaluatorConfig
from ...logger import Logger
from .harbor_rli_judged import HarborRliJudgedEvaluator


class HealthAdminBenchEvaluator(HarborRliJudgedEvaluator):
    BENCHMARK = "healthadminbench"
    METRICS_DIR_NAME = "harbor_rli_judged"
    autometric_runs_config: HealthAdminBenchEvaluatorConfig

    def _build_shooter_config(self) -> dict:
        root = Path(self.autometric_runs_config.shooter_root)
        image = json.loads(
            (root / "harbor_rli/adapters/healthadminbench/image.json").read_text()
        )
        return self.autometric_runs_config.to_shooter_config(
            checkpoint=self.hf_checkpoint_path, image=image
        )

    def get_metrics(self) -> dict[str, float]:
        if self.autometric_runs_config.tasks is not None:
            Logger.warning("HealthAdminBench subset metrics will not be published")
            return {}
        payload = self.read_complete_result()
        if payload is None:
            return {}
        metrics = {}
        for key, value in payload["metrics"].items():
            scope, _, metric = key.rpartition("/")
            if metric == "success_rate":
                value = float(value)
            elif metric == "mean_percentage":
                key = f"{scope}/mean_normalized_score"
                value = float(value) / 100
            else:
                continue
            if not 0 <= value <= 1:
                Logger.error(f"HealthAdminBench metric outside 0..1: {key}={value}")
                return {}
            metrics[key] = value
        return metrics

    def _jd_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        config = self.autometric_runs_config
        judge = self._model_slug(self.judge_model_name)
        agent_timeout = config.benchmark_kwargs.get("agent_timeout", 7200)
        episode_timeout = config.benchmark_kwargs.get("max_time_seconds")
        if episode_timeout is None:
            episode_timeout = "UNLIMITED"
        suffix = (
            f"MODEL_MAX_TOKENS_{config.model.max_tokens}"
            f"_AGENT_TIMEOUT_SEC_{agent_timeout}"
            f"_EPISODE_MAX_TIME_SEC_{episode_timeout}"
            f"_JUDGE_{judge}_JUDGE_MAX_TOKENS_{config.judge.max_tokens}"
        )
        return {
            f"{key.replace('/', '_')}_{suffix}".upper(): value
            for key, value in metrics.items()
        }
