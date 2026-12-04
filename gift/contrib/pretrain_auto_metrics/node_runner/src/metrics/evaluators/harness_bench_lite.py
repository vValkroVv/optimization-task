from ...config_model import HarnessBenchLiteEvaluatorConfig
from .harbor_rli import HarborRliEvaluator


class HarnessBenchLiteEvaluator(HarborRliEvaluator):
    NAME = "harness_bench_lite"
    autometric_runs_config: HarnessBenchLiteEvaluatorConfig
