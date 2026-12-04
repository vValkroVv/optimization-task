from ...config_model import HarnessBenchMediumEvaluatorConfig
from .harbor_rli import HarborRliEvaluator


class HarnessBenchMediumEvaluator(HarborRliEvaluator):
    NAME = "harness_bench_medium"
    autometric_runs_config: HarnessBenchMediumEvaluatorConfig
