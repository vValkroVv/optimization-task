import json
from collections import Counter, namedtuple
from typing import Dict, List

from errant.commands.compare_m2 import evaluate_edits, process_edits
from sage.evaluation import Scorer
from sage.evaluation.ruerrant_wrapper.scorer import RuErrantScorer

from lm_eval.api.filter import Filter
from lm_eval.api.registry import register_filter


CATEGORIES = ("SPELL", "CASE", "PUNCT", "YO")
ProcessingArgs = namedtuple("ProcessingArgs", ["dt", "ds", "single", "multi", "filt", "cse"])
EvaluationArgs = namedtuple("EvaluationArgs", ["beta", "verbose"])


@register_filter("sage_scorer")
class SageScorer(Filter):
    def __init__(self):
        self.errant = RuErrantScorer("ru_core_news_lg")
        self.processing_args = ProcessingArgs(False, False, False, False, [], True)
        self.evaluation_args = EvaluationArgs(1.0, False)

    def apply(self, results, docs) -> List[Dict[str, float]]:
        counts = [
            self.count_edits(doc["source"], doc["correction"], resp[0])
            for resp, doc in zip(results, docs)
        ]
        scores = [{"F1": 0.0} for _ in counts]
        for cat in CATEGORIES:
            tp, fp, fn = zip(*(c.get(cat, [0, 0, 0]) for c in counts))
            precision = self.pseudo_values(tp, [t + f for t, f in zip(tp, fp)])
            recall = self.pseudo_values(tp, [t + f for t, f in zip(tp, fn)])
            f1 = self.pseudo_values(
                [2 * t for t in tp], [2 * t + p + n for t, p, n in zip(tp, fp, fn)]
            )
            for score, p, r, f in zip(scores, precision, recall, f1):
                score[f"{cat}_Precision"] = p
                score[f"{cat}_Recall"] = r
                score[f"{cat}_F1"] = f
                score["F1"] += f / len(CATEGORIES)
        return scores

    def count_edits(self, source: str, correction: str, answer: str) -> Dict[str, List[int]]:
        if not answer:
            return {}
        parse = self.errant.annotator.parse
        src = parse(source)
        hyp_edits = self.errant.annotate_errors(src, parse(answer))
        ref_edits = self.errant.annotate_errors(src, parse(correction))
        _, cat_dict = evaluate_edits(
            process_edits(hyp_edits, self.processing_args),
            process_edits(ref_edits, self.processing_args),
            Counter({"tp": 0, "fp": 0, "fn": 0}),
            0,
            self.evaluation_args,
        )
        return cat_dict

    @staticmethod
    def pseudo_values(numerators, denominators) -> List[float]:
        total = sum(denominators)
        if not total:
            return [1.0] * len(numerators)
        value = sum(numerators) / total
        n = len(numerators)
        return [value + n * (a - value * b) / total for a, b in zip(numerators, denominators)]


def process_results(doc, results):
    """
    Returns the LIBRA score consisting of the following metrics:
    SPELL_Precision;
    SPELL_Recall;
    SPELL_F1;
    CASE_Precision;
    CASE_Recall;
    CASE_F1;
    PUNCT_Precision;
    PUNCT_Recall;
    PUNCT_F1;
    YO_Precision;
    YO_Recall;
    YO_F1;
    F1
    Where CASE: erroneously used case;
    SPELL: spelling and grammar errors;
    PUNCT: punctuation errors;
    YO: unnecessary replacement of 'YO' (ё) letter
    """
    return results[0]


_scorer = None


def _get_scorer() -> Scorer:
    global _scorer
    if _scorer is None:
        _scorer = Scorer()
    return _scorer


def _score_single(source: str, gold: str, answer: str) -> float:
    scores = _get_scorer().score(
        sources=[source], corrections=[gold], answers=[answer], metrics=["errant"]
    )
    return (
        scores["SPELL_F1"]
        + scores["CASE_F1"]
        + scores["PUNCT_F1"]
        + scores["YO_F1"]
    ) / 4


def score_all_responses(resps: list, docs: list) -> list:
    result = []
    for resp, doc in zip(resps, docs):
        strings = resp if resp else [""]
        scores = [
            _score_single(doc["source"], doc["correction"], s) for s in strings
        ]
        result.append([json.dumps(scores)])
    return result


def mean_at_k(references: list, predictions: list, k=None) -> dict:
    scores = json.loads(predictions[0][0])
    n = len(scores)
    if k is None:
        k_list = [n]
    elif isinstance(k, int):
        k_list = [k]
    else:
        k_list = k
    return {f"mean@{ki}": sum(scores[:ki]) / ki for ki in k_list if ki <= n}
