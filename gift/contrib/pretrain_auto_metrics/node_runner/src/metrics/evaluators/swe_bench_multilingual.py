from ...config_model import SweBenchMultilingualEvaluatorConfig
from .harbor_rli import HarborRliEvaluator


class SweBenchMultilingualEvaluator(HarborRliEvaluator):
    NAME = "swe_bench_multilingual"
    autometric_runs_config: SweBenchMultilingualEvaluatorConfig
