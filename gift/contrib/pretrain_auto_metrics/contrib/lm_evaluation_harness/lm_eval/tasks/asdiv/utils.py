import re
from fractions import Fraction


_FINAL_ANSWER_RE = re.compile(r"The final answer is (.*)")
_NUMBER_RE = re.compile(r"-?[$0-9.,]{2,}|-?[0-9]+")
_LEADING_NUMBER_RE = re.compile(r"-?\(?-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?\)?")
_TIME_RE = re.compile(r"\d{1,2}:\d{2}")


def _normalize_text(text: str) -> str:
    text = text.strip().lower().replace("$", "").replace(",", "")
    return re.sub(r"\s+", " ", text).rstrip(".!? ")


def _to_number(text: str):
    match = _LEADING_NUMBER_RE.match(text)
    if match is None:
        return None
    value = match.group(0).replace(" ", "")
    negative = value.startswith("-") != ("(-" in value)
    value = value.replace("-", "").replace("(", "").replace(")", "")
    number = Fraction(value)
    return -number if negative else number


def is_equivalent(prediction: str, gold: str) -> bool:
    prediction, gold = _normalize_text(prediction), _normalize_text(gold)
    if not prediction or prediction == "[invalid]":
        return False
    if "=" in prediction:
        prediction = prediction.rsplit("=", 1)[1].strip()
    if prediction == gold or prediction.startswith(gold + " "):
        return True
    gold_time = _TIME_RE.match(gold)
    if gold_time is not None:
        prediction_time = _TIME_RE.match(prediction)
        return prediction_time is not None and prediction_time.group(0) == gold_time.group(0)
    gold_number = _to_number(gold)
    if gold_number is None or _LEADING_NUMBER_RE.fullmatch(gold) is None:
        return False
    prediction_number = _to_number(prediction)
    return prediction_number is not None and prediction_number == gold_number


def extract_flexible(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    filtered = []
    for resp_set in resps:
        extracted = []
        for resp in resp_set:
            final = _FINAL_ANSWER_RE.findall(resp)
            if final:
                extracted.append(final[-1].strip())
                continue
            numbers = _NUMBER_RE.findall(resp)
            extracted.append(numbers[-1] if numbers else "[invalid]")
        filtered.append(extracted)
    return filtered


def process_results(doc: dict, results: list[str]) -> dict:
    gold = doc["answer"].split(" (")[0]
    return {"exact_match": int(is_equivalent(results[0], gold))}
