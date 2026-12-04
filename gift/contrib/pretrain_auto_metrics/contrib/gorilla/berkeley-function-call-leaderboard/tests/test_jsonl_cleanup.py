import json
import sys
from pathlib import Path

import pytest

from bfcl_eval.utils import (
    clean_invalid_json_lines_in_file,
    load_file,
    sort_file_content_by_id,
    write_list_of_dicts_to_file,
)

BFCL_ROOT = Path(__file__).resolve().parents[1]
if str(BFCL_ROOT) not in sys.path:
    sys.path.insert(0, str(BFCL_ROOT))

import visualize_multi_turn_dialogs as visualizer  # noqa: E402

UNICODE_LINE_SEPARATORS = ["\x85", "\u2028", "\u2029"]


@pytest.mark.parametrize("sep", UNICODE_LINE_SEPARATORS)
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_clean_invalid_json_lines_preserves_unicode_separators(
    tmp_path, sep, newline
):
    path = tmp_path / "BFCL_v4_web_search_no_snippet_result.json"
    entries = [
        {"id": "web_search_no_snippet_1", "result": f"left{sep}right"},
        {"id": "web_search_no_snippet_0", "result": sep},
    ]
    raw = (
        newline.join(json.dumps(entry, ensure_ascii=False) for entry in entries)
        + newline
    ).encode("utf-8")
    path.write_bytes(raw)

    assert clean_invalid_json_lines_in_file(path) == 0
    assert path.read_bytes() == raw
    assert load_file(path) == entries

    sort_file_content_by_id(path)
    assert load_file(path) == entries[::-1]


@pytest.mark.parametrize("sep", UNICODE_LINE_SEPARATORS)
def test_clean_invalid_json_lines_drops_only_corrupt_line_with_unicode_separators(
    tmp_path, sep
):
    path = tmp_path / "BFCL_v4_web_search_no_snippet_result.json"
    entries = [
        {"id": "web_search_no_snippet_0", "result": f"before{sep}after"},
        {"id": "web_search_no_snippet_1", "result": f"second{sep}entry"},
    ]
    payload = (
        json.dumps(entries[0], ensure_ascii=False)
        + "\nBROKEN JSON LINE\n"
        + json.dumps(entries[1], ensure_ascii=False)
        + "\n"
    )
    path.write_text(payload, encoding="utf-8")

    assert clean_invalid_json_lines_in_file(path, dry_run=True) == 1
    assert path.read_text(encoding="utf-8") == payload

    assert clean_invalid_json_lines_in_file(path) == 1
    assert load_file(path) == entries


def test_clean_invalid_json_lines_ensures_trailing_newline_before_append(tmp_path):
    path = tmp_path / "BFCL_v4_web_search_no_snippet_result.json"
    first = {"id": "web_search_no_snippet_0", "result": "ok"}
    second = {"id": "web_search_no_snippet_1", "result": "a\u2028b"}
    third = {"id": "web_search_no_snippet_2", "result": "appended"}

    path.write_text(
        json.dumps(first, ensure_ascii=False)
        + "\nBROKEN\n"
        + json.dumps(second, ensure_ascii=False),
        encoding="utf-8",
    )

    assert clean_invalid_json_lines_in_file(path) == 1

    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(third, ensure_ascii=False) + "\n")

    assert clean_invalid_json_lines_in_file(path) == 0
    assert load_file(path) == [first, second, third]


@pytest.mark.parametrize("sep", UNICODE_LINE_SEPARATORS)
def test_visualizer_loads_score_and_result_with_unicode_separators(tmp_path, sep):
    score_path = tmp_path / "BFCL_v4_multi_turn_base_score.json"
    result_path = tmp_path / "BFCL_v4_multi_turn_base_result.json"
    out_path = tmp_path / "dialogs.html"

    score_rows = [
        {"accuracy": 0.0, "correct_count": 0, "total_count": 1},
        {"id": "multi_turn_base_0", "valid": False, "error": f"err{sep}detail"},
    ]
    result_rows = [
        {
            "id": "multi_turn_base_0",
            "result": f"ans{sep}text",
            "inference_log": [],
        }
    ]
    write_list_of_dicts_to_file(score_path, score_rows)
    write_list_of_dicts_to_file(result_path, result_rows)

    scores = visualizer.load_score_by_id(score_path)
    assert scores["multi_turn_base_0"]["correct"] is False
    assert sep in scores["multi_turn_base_0"]["reason"]

    old_argv = sys.argv
    try:
        sys.argv = [
            "visualize_multi_turn_dialogs.py",
            "--input",
            str(result_path),
            "--score",
            str(score_path),
            "--output",
            str(out_path),
        ]
        visualizer.main()
    finally:
        sys.argv = old_argv

    html_text = out_path.read_text(encoding="utf-8")
    assert "multi_turn_base_0" in html_text
