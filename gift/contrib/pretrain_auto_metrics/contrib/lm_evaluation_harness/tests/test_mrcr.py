"""Unit tests for MRCR benchmark scoring functions."""

import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import yaml


# Load utils module directly to avoid lm_eval import chain
_UTILS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "lm_eval", "tasks", "mrcr", "utils.py"
)
_spec = importlib.util.spec_from_file_location("mrcr_utils", _UTILS_PATH)
mrcr_utils = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mrcr_utils)


class _ConfigurableTask:
    def __init__(self, config=None):
        self.config = config


_task_module = types.ModuleType("lm_eval.api.task")
_task_module.ConfigurableTask = _ConfigurableTask
_TASK_PATH = os.path.join(
    os.path.dirname(__file__), "..", "lm_eval", "tasks", "mrcr", "task.py"
)
_task_spec = importlib.util.spec_from_file_location("mrcr_task", _TASK_PATH)
mrcr_task = importlib.util.module_from_spec(_task_spec)
with patch.dict(sys.modules, {"lm_eval.api.task": _task_module}):
    _task_spec.loader.exec_module(mrcr_task)

doc_to_text = mrcr_utils.doc_to_text
process_results = mrcr_utils.process_results
filter_2needle = mrcr_utils.filter_2needle
filter_4needle = mrcr_utils.filter_4needle
filter_8needle = mrcr_utils.filter_8needle


class TestProcessResults:
    """Tests for MRCR process_results."""

    def _make_doc(self, answer, random_string):
        return {
            "answer": answer,
            "random_string_to_prepend": random_string,
        }

    def test_perfect_match(self):
        prefix = "ABC123"
        answer_body = "The quick brown fox"
        doc = self._make_doc(prefix + answer_body, prefix)
        results = [prefix + answer_body]
        score = process_results(doc, results)["mrcr_score"]
        assert score == pytest.approx(1.0)

    def test_wrong_prefix(self):
        doc = self._make_doc("ABC123answer", "ABC123")
        results = ["WRONG_PREFIX_answer"]
        score = process_results(doc, results)["mrcr_score"]
        assert score == 0.0

    def test_partial_match(self):
        prefix = "XYZ"
        doc = self._make_doc(prefix + "abcdef", prefix)
        results = [prefix + "abcxyz"]
        score = process_results(doc, results)["mrcr_score"]
        assert 0.0 < score < 1.0

    def test_empty_response(self):
        doc = self._make_doc("ABC123answer", "ABC123")
        results = [""]
        score = process_results(doc, results)["mrcr_score"]
        assert score == 0.0

    def test_whitespace_stripped(self):
        prefix = "PRE"
        answer_body = "the answer"
        doc = self._make_doc(prefix + answer_body, prefix)
        results = ["  " + prefix + answer_body + "  "]
        score = process_results(doc, results)["mrcr_score"]
        assert score == pytest.approx(1.0)


class TestDocToText:
    """Tests for MRCR doc_to_text."""

    def test_valid_chat_messages(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        doc = {"prompt": json.dumps(messages)}
        result = doc_to_text(doc)
        expected = "System: You are a helpful assistant.\n\nUser: Hello!\n\nAssistant: Hi there!"
        assert result == expected

    def test_single_message(self):
        messages = [{"role": "user", "content": "test"}]
        doc = {"prompt": json.dumps(messages)}
        result = doc_to_text(doc)
        assert result == "User: test"


class TestMRCRTask:
    def test_preserves_chat_messages(self):
        messages = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Return the first answer"},
        ]
        chat_template = Mock(return_value="formatted prompt")
        task = object.__new__(mrcr_task.MRCR)
        result = task.fewshot_context(
            {"prompt": json.dumps(messages)},
            num_fewshot=0,
            apply_chat_template=True,
            chat_template=chat_template,
        )

        assert result == "formatted prompt"
        chat_template.assert_called_once_with(messages, add_generation_prompt=True)

    def test_requires_chat_template(self):
        task = object.__new__(mrcr_task.MRCR)

        with pytest.raises(ValueError, match="requires --apply_chat_template"):
            task.fewshot_context({"prompt": "[]"}, num_fewshot=0)


class TestFilters:
    """Tests for MRCR needle filter functions."""

    class FakeDataset:
        """Minimal dataset mock that supports .filter()."""

        def __init__(self, rows):
            self.rows = rows

        def filter(self, fn):
            return TestFilters.FakeDataset([r for r in self.rows if fn(r)])

    def test_filter_2needle(self):
        ds = self.FakeDataset(
            [
                {"n_needles": 2, "id": 1},
                {"n_needles": 4, "id": 2},
                {"n_needles": 8, "id": 3},
                {"n_needles": 2, "id": 4},
            ]
        )
        filtered = filter_2needle(ds)
        assert all(r["n_needles"] == 2 for r in filtered.rows)
        assert len(filtered.rows) == 2

    def test_filter_4needle(self):
        ds = self.FakeDataset(
            [
                {"n_needles": 2},
                {"n_needles": 4},
                {"n_needles": 4},
            ]
        )
        filtered = filter_4needle(ds)
        assert all(r["n_needles"] == 4 for r in filtered.rows)
        assert len(filtered.rows) == 2

    def test_filter_8needle(self):
        ds = self.FakeDataset(
            [
                {"n_needles": 8},
                {"n_needles": 2},
            ]
        )
        filtered = filter_8needle(ds)
        assert all(r["n_needles"] == 8 for r in filtered.rows)
        assert len(filtered.rows) == 1

    def test_filter_empty_result(self):
        ds = self.FakeDataset([{"n_needles": 4}])
        filtered = filter_2needle(ds)
        assert len(filtered.rows) == 0

    @pytest.mark.parametrize(
        "filter_fn, needles, lower, upper",
        [
            (mrcr_utils.filter_2needle_256k, 2, 131072, 262144),
            (mrcr_utils.filter_2needle_512k, 2, 262144, 524288),
            (mrcr_utils.filter_2needle_1m, 2, 524288, 1048576),
            (mrcr_utils.filter_4needle_256k, 4, 131072, 262144),
            (mrcr_utils.filter_4needle_512k, 4, 262144, 524288),
            (mrcr_utils.filter_4needle_1m, 4, 524288, 1048576),
            (mrcr_utils.filter_8needle_256k, 8, 131072, 262144),
            (mrcr_utils.filter_8needle_512k, 8, 262144, 524288),
            (mrcr_utils.filter_8needle_1m, 8, 524288, 1048576),
        ],
    )
    def test_long_context_filters(self, filter_fn, needles, lower, upper):
        lengths = [lower - 1, lower, lower + 1, upper - 1, upper, upper + 1]
        rows = [
            {"n_needles": n, "tokens": length} for n in [2, 4, 8] for length in lengths
        ]

        with patch.object(
            mrcr_utils, "_token_count", side_effect=lambda doc: doc["tokens"]
        ):
            result = filter_fn(self.FakeDataset(rows))

        assert result.rows == [
            {"n_needles": needles, "tokens": lower + 1},
            {"n_needles": needles, "tokens": upper - 1},
            {"n_needles": needles, "tokens": upper},
        ]


@pytest.mark.parametrize(
    "tokens, expected_bin",
    [
        (4095, None),
        (4096, "8k"),
        (4097, "8k"),
        (8191, "8k"),
        (8192, "8k"),
        (8193, "16k"),
        (16383, "16k"),
        (16384, "16k"),
        (16385, "32k"),
        (32767, "32k"),
        (32768, "32k"),
        (32769, "64k"),
        (65535, "64k"),
        (65536, "64k"),
        (65537, "128k"),
        (131071, "128k"),
        (131072, "128k"),
        (131073, "256k"),
        (262143, "256k"),
        (262144, "256k"),
        (262145, "512k"),
        (524287, "512k"),
        (524288, "512k"),
        (524289, "1m"),
        (1048575, "1m"),
        (1048576, "1m"),
        (1048577, None),
    ],
)
def test_context_bins_have_no_gaps_or_overlaps(tokens, expected_bin):
    with patch.object(mrcr_utils, "_token_count", return_value=tokens):
        matches = [
            key
            for key in mrcr_utils.CONTEXT_BINS
            if mrcr_utils._is_in_context_bin({}, key)
        ]
    assert matches == ([] if expected_bin is None else [expected_bin])


def test_token_count_uses_each_message_content_and_answer():
    doc = {
        "prompt": json.dumps(
            [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "b"},
            ]
        ),
        "answer": "!",
    }
    assert mrcr_utils._token_count(doc) == 3


def test_group_registers_all_24_needle_context_pairs():
    task_dir = Path(_UTILS_PATH).parent
    group = yaml.safe_load((task_dir / "mrcr.yaml").read_text())
    names = {
        f"mrcr_{needles}needle_{context}"
        for needles in [2, 4, 8]
        for context in ["8k", "16k", "32k", "64k", "128k", "256k", "512k", "1m"]
    }
    assert len(group["task"]) == 24
    assert set(group["task"]) == names
    assert group["aggregate_metric_list"] == [
        {"metric": "mrcr_score", "weight_by_size": True}
    ]
    for name in names:
        config = yaml.load(
            (task_dir / f"{name}.yaml").read_text(), Loader=yaml.BaseLoader
        )
        assert config["task"] == name
        assert config["include"] == "_mrcr_common_yaml"
        assert config["test_split"] == "train"
        assert config["process_docs"] == "utils.filter_" + name.removeprefix("mrcr_")
