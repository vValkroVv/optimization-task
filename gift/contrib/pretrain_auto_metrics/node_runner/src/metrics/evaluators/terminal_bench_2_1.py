from ...config_model import TerminalBench21EvaluatorConfig
from .harbor_rli import HarborRliEvaluator


class TerminalBench21Evaluator(HarborRliEvaluator):
    NAME = "terminal_bench_2_1"
    autometric_runs_config: TerminalBench21EvaluatorConfig
