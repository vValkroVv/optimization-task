import re
from collections import defaultdict
from functools import partial

from lm_eval.api.samplers import ContextSampler


_ANSWER_PREFIX = re.compile(r"^\s*(?:ответ|answer)\s*[:\-–—]?\s*", re.IGNORECASE)
_FORMATTING = re.compile(r"[*`_#>~\\$«»\"'“”]")
_MINUSES = re.compile(r"[−–—]")
_NUM_TOKEN = re.compile(r"-?\d+(?:[.,]\d+)?")
_DECIMAL_RE = re.compile(r"^-?\d+[.,]\d+$")
_INT_RE = re.compile(r"^-?\d+$")
_FRACTION = re.compile(r"\d[.,]\d")
_NUM_UNIT = re.compile(r"^(-?\d+(?:[.,]\d+)?)\s*[a-zа-яё%°/²³·\s]{0,8}$", re.IGNORECASE)


def _pre(pred) -> str:
    p = str(pred).split("<|")[0]
    p = _MINUSES.sub("-", p)
    p = _FORMATTING.sub("", p)
    p = _ANSWER_PREFIX.sub("", p.strip())
    return p.strip().rstrip(".").strip()


def _wordnorm(s) -> str:
    s = _MINUSES.sub("-", str(s)).lower().replace("ё", "е")
    s = _FORMATTING.sub("", s)
    return re.sub(r"[\s,;:.!?()\[\]{}/-]+", "", s)


def _answers_equal(alt: str, p: str) -> bool:
    if _DECIMAL_RE.match(alt):
        a = alt.replace(",", ".")
        if p.replace(",", ".") == a:
            return True
        m = _NUM_UNIT.match(p)
        if m and m.group(1).replace(",", ".") == a:
            return True
        cands = _NUM_TOKEN.findall(p)
        return len(cands) == 1 and cands[0].replace(",", ".") == a
    if _INT_RE.match(alt):
        if _FRACTION.search(p):
            cands = _NUM_TOKEN.findall(p)
            return len(cands) == 1 and float(cands[0].replace(",", ".")) == int(alt)
        digits = re.sub(r"[^0-9-]", "", p)
        neg = digits.startswith("-")
        digits = digits.replace("-", "")
        return bool(digits) and (("-" + digits) if neg else digits) == alt
    w = _wordnorm(alt)
    return bool(w) and w == _wordnorm(p)


_ANSWER_RE = re.compile(r"(?:\\boxed\{|Ответ\s*:\s*)([^\n}]+)")


def _candidates(pred: str) -> list[str]:
    ms = [m for m in _ANSWER_RE.findall(str(pred)) if "краткий ответ" not in m]
    if not ms:
        p = str(pred)
        lines = [ln for ln in p.splitlines() if ln.strip()]
        return list(dict.fromkeys(([lines[0]] if lines else []) + [p]))
    return list(dict.fromkeys([ms[0], ms[-1]]))


def _alternatives(target) -> list[str]:
    return [_MINUSES.sub("-", a.strip()) for a in str(target).split("|") if a.strip()]


def doc_to_text(doc) -> str:
    return f"{doc['context'].strip()}\nОтвет:"


def doc_to_target(doc) -> str:
    return _alternatives(doc["continuation"])[0]


def process_results(doc, results):
    cands = [_pre(c) for c in _candidates(results[0] if results else "")]
    hit = any(
        _answers_equal(a, p) for a in _alternatives(doc["continuation"]) for p in cands
    )
    return {"exact_match": 1.0 if hit else 0.0}


class SameTaskSampler(ContextSampler):
    def __init__(self, docs, task, fewshot_indices=None, rnd=None):
        super().__init__(docs, task, fewshot_indices=fewshot_indices, rnd=rnd)
        self._by_task = defaultdict(list)
        for d in self.docs:
            self._by_task[d["subject_slug"]].append(d)

    def get_context(self, doc, num_fewshot, gen_prefix=None):
        self._doc = doc
        return super().get_context(doc, num_fewshot, gen_prefix)

    def get_chat_context(
        self, doc, num_fewshot, fewshot_as_multiturn=False, gen_prefix=None
    ):
        self._doc = doc
        return super().get_chat_context(
            doc, num_fewshot, fewshot_as_multiturn, gen_prefix
        )

    def sample(self, n):
        return self._by_task[self._doc["subject_slug"]][:n]


def _select(dataset, subject):
    return dataset.filter(lambda d: d["subject"] == subject)


process_biology = partial(_select, subject="biology")
process_chemistry = partial(_select, subject="chemistry")
process_english = partial(_select, subject="english")
process_french = partial(_select, subject="french")
process_geography = partial(_select, subject="geography")
process_german = partial(_select, subject="german")
process_history = partial(_select, subject="history")
process_inf = partial(_select, subject="inf")
process_literature = partial(_select, subject="literature")
process_math = partial(_select, subject="math")
process_physics = partial(_select, subject="physics")
process_russian = partial(_select, subject="russian")
process_social = partial(_select, subject="social")
process_spanish = partial(_select, subject="spanish")
