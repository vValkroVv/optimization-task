import json
import re
from math import comb
from typing import Union

import evaluate as hf_evaluate


FILE_CONTINUATION_MARKERS = (
    "<\uff5cend\u2581of\u2581file\uff5c>",
    "<|end_of_file|>",
    "<\uff5cbegin\u2581of\u2581file\u2581name\uff5c>",
    "<|begin_of_file_name|>",
)
PARTIAL_STOP_TAIL = re.compile(r"\n\[(?:D(?:O(?:N(?:E\]?)?)?)?)?\s*$")
TIMEOUT = 20.0

try:
    code_eval = hf_evaluate.load("code_eval")

    # run simple test to check code execution is enabled before model generation
    test_cases = ["assert add(2, 3)==5"]
    candidates = [["def add(a,b): return a*b"]]
    results = code_eval.compute(references=test_cases, predictions=candidates, k=[1])
except Exception as e:
    raise e


def pass_at_1(
    references: Union[str, list[str]], predictions: Union[str, list[list[str]]]
) -> float:
    if isinstance(references, str):
        references = [references]
    if isinstance(predictions[0], str):
        predictions = [[p] for p in predictions]
    predictions = [[extract_code_blocks(p) or p for p in ps] for ps in predictions]
    return code_eval.compute(
        references=references,
        predictions=predictions,
        k=[1],
        timeout=TIMEOUT,
    )[0]["pass@1"]


def _looks_like_python(text: str) -> bool:
    return bool(re.search(r"(?m)^\s*(def|class|import|from)\s+", text))


def _defines_code(text: str) -> bool:
    return bool(re.search(r"(?m)^\s*(def|class)\s+", text))


def strip_generation_tail(text: str) -> str:
    end_index = len(text)
    for marker in FILE_CONTINUATION_MARKERS:
        marker_index = text.find(marker)
        if marker_index != -1:
            end_index = min(end_index, marker_index)
    text = re.split(r"\[DONE\]|\[END\]", text[:end_index], maxsplit=1)[0]
    return PARTIAL_STOP_TAIL.sub("", text)


def extract_code_blocks(text: str) -> str:
    text = strip_generation_tail(text)

    head = re.sub(r"^\s*```(?:\w+)?[ \t]*\n", "", text).split("```", 1)[0]
    if _defines_code(head):
        return head.strip()

    blocks = [
        block
        for block in re.findall(r"```(?:\w+)?[ \t]*\n(.*?)(?:```|$)", text, re.DOTALL)
        if _looks_like_python(block)
    ]
    for block in blocks:
        if _defines_code(block):
            return block.strip()
    return blocks[0].strip() if blocks else head.strip()


def build_predictions(resps: list[list[str]], docs: list[dict]) -> list[list[str]]:
    return [[extract_code_blocks(r) for r in resp] for resp in resps]


def reference_program(doc: dict) -> str:
    if "test" in doc:
        return doc["test"]
    setup = [doc.get("test_setup_code", "")]
    return "\n".join(doc.get("test_imports", []) + setup + doc["test_list"])


def score_all_responses(resps: list[list[str]], docs: list[dict]) -> list:
    result = []
    for resp, doc in zip(resps, docs):
        strings = resp if resp else [""]
        ref = reference_program(doc)
        candidates = [extract_code_blocks(r) or r for r in strings]
        _, detail = code_eval.compute(
            references=[ref] * len(candidates),
            predictions=[[c] for c in candidates],
            k=[1],
            timeout=TIMEOUT,
        )
        scores = [1 if detail[i][0][1]["passed"] else 0 for i in range(len(candidates))]
        result.append([json.dumps(scores)])
    return result


def pass_at_k(references: list, predictions: list, k=None) -> dict:
    assert k is not None
    if isinstance(k, int):
        k = [k]
    scores = json.loads(predictions[0][0])
    n, c = len(scores), sum(scores)
    out = {}
    for ki in k:
        if ki > n:
            out[f"pass@{ki}"] = float("nan")
        elif c == 0:
            out[f"pass@{ki}"] = 0.0
        elif n - c < ki:
            out[f"pass@{ki}"] = 1.0
        else:
            out[f"pass@{ki}"] = 1.0 - comb(n - c, ki) / comb(n, ki)
    return out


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


def list_fewshot_samples():
    return [
        {
            "task_id": 2,
            "text": "Write a function to find the similar elements from the given two tuple lists.",
            "code": "def similar_elements(test_tup1, test_tup2):\r\n  res = tuple(set(test_tup1) & set(test_tup2))\r\n  return (res) ",
            "test_list": [
                "assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)",
                "assert similar_elements((1, 2, 3, 4),(5, 4, 3, 7)) == (3, 4)",
                "assert similar_elements((11, 12, 14, 13),(17, 15, 14, 13)) == (13, 14)",
            ],
            "is_fewshot": True,
        },
        {
            "task_id": 3,
            "text": "Write a python function to identify non-prime numbers.",
            "code": "import math\r\ndef is_not_prime(n):\r\n    result = False\r\n    for i in range(2,int(math.sqrt(n)) + 1):\r\n        if n % i == 0:\r\n            result = True\r\n    return result",
            "test_list": [
                "assert is_not_prime(2) == False",
                "assert is_not_prime(10) == True",
                "assert is_not_prime(35) == True",
            ],
            "is_fewshot": True,
        },
        {
            "task_id": 4,
            "text": "Write a function to find the largest integers from a given list of numbers using heap queue algorithm.",
            "code": "import heapq as hq\r\ndef heap_queue_largest(nums,n):\r\n  largest_nums = hq.nlargest(n, nums)\r\n  return largest_nums",
            "test_list": [
                "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],3)==[85, 75, 65] ",
                "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],2)==[85, 75] ",
                "assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],5)==[85, 75, 65, 58, 35]",
            ],
            "is_fewshot": True,
        },
    ]


def list_plus_fewshot_samples():
    return [
        {
            "task_id": 1,
            "text": "Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].",
            "code": "R = 3\r\nC = 3\r\ndef min_cost(cost, m, n): \r\n\ttc = [[0 for x in range(C)] for x in range(R)] \r\n\ttc[0][0] = cost[0][0] \r\n\tfor i in range(1, m+1): \r\n\t\ttc[i][0] = tc[i-1][0] + cost[i][0] \r\n\tfor j in range(1, n+1): \r\n\t\ttc[0][j] = tc[0][j-1] + cost[0][j] \r\n\tfor i in range(1, m+1): \r\n\t\tfor j in range(1, n+1): \r\n\t\t\ttc[i][j] = min(tc[i-1][j-1], tc[i-1][j], tc[i][j-1]) + cost[i][j] \r\n\treturn tc[m][n]",
            "test_list": [
                "assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8",
                "assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12",
                "assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16",
            ],
            "is_fewshot": True,
        },
        {
            "task_id": 5,
            "text": "Write a function to find the number of ways to fill it with 2 x 1 dominoes for the given 3 x n board.",
            "code": "def count_ways(n): \r\n\tA = [0] * (n + 1) \r\n\tB = [0] * (n + 1) \r\n\tA[0] = 1\r\n\tA[1] = 0\r\n\tB[0] = 0\r\n\tB[1] = 1\r\n\tfor i in range(2, n+1): \r\n\t\tA[i] = A[i - 2] + 2 * B[i - 1] \r\n\t\tB[i] = A[i - 1] + B[i - 2] \r\n\treturn A[n] ",
            "test_list": [
                "assert count_ways(2) == 3",
                "assert count_ways(8) == 153",
                "assert count_ways(12) == 2131",
            ],
            "is_fewshot": True,
        },
        {
            "task_id": 10,
            "text": "Write a function to get the n smallest items from a dataset.",
            "code": "import heapq\r\ndef small_nnum(list1,n):\r\n  smallest=heapq.nsmallest(n,list1)\r\n  return smallest",
            "test_list": [
                "assert small_nnum([10, 20, 50, 70, 90, 20, 50, 40, 60, 80, 100],2)==[10,20]",
                "assert small_nnum([10, 20, 50, 70, 90, 20, 50, 40, 60, 80, 100],5)==[10,20,20,40,50]",
                "assert small_nnum([10, 20, 50, 70, 90, 20, 50, 40, 60, 80, 100],3)==[10,20,20]",
            ],
            "is_fewshot": True,
        },
    ]
