from ...config_model import TerminalBenchEvaluatorConfig
from .harbor_rli import HarborRliEvaluator


class TerminalBenchEvaluator(HarborRliEvaluator):
    NAME = "terminal_bench"
    autometric_runs_config: TerminalBenchEvaluatorConfig
