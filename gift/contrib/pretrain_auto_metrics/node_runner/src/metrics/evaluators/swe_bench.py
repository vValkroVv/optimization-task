from ...config_model import SweBenchEvaluatorConfig
from .harbor_rli import HarborRliEvaluator


class SweBenchEvaluator(HarborRliEvaluator):
    NAME = "swe_bench"
    autometric_runs_config: SweBenchEvaluatorConfig
