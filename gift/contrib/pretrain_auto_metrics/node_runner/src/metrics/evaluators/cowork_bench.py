from ...config_model import CoworkBenchEvaluatorConfig
from .harbor_rli import HarborRliEvaluator


class CoworkBenchEvaluator(HarborRliEvaluator):
    NAME = "cowork_bench"
    autometric_runs_config: CoworkBenchEvaluatorConfig
