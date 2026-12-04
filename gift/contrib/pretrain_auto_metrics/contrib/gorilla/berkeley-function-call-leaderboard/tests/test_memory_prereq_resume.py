import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bfcl_eval import _llm_response_generation as llm_gen
from bfcl_eval.utils import (
    extract_test_category_from_id,
    get_directory_structure_by_category,
    get_directory_structure_by_id,
    get_file_name_by_category,
    load_file,
    write_list_of_dicts_to_file,
)

MODEL_NAME = "test-model"
CATEGORY = "memory_rec_sum"


def _make_args(result_dir: Path, *, allow_overwrite: bool = False, run_ids: bool = False, num_threads: int = 4):
    return SimpleNamespace(
        result_dir=result_dir,
        allow_overwrite=allow_overwrite,
        run_ids=run_ids,
        temperature=0.001,
        num_threads=num_threads,
        include_input_log=False,
        exclude_state_log=False,
    )


def _build_scenario(scenario: str, num_prereqs: int, num_questions: int, p_start: int, q_start: int):
    prereqs, prereq_ids = [], []
    for offset in range(num_prereqs):
        eid = f"{CATEGORY}_prereq_{p_start + offset}-{scenario}-{offset}"
        prereqs.append(
            {
                "id": eid,
                "scenario": scenario,
                "involved_classes": ["MemoryAPI_rec_sum"],
                "depends_on": list(prereq_ids),
                "function": [],
                "question": [[{"role": "user", "content": f"{scenario} prereq {offset}"}]],
            }
        )
        prereq_ids.append(eid)
    questions = [
        {
            "id": f"{CATEGORY}_{q_start + offset}-{scenario}-{offset}",
            "scenario": scenario,
            "involved_classes": ["MemoryAPI_rec_sum"],
            "depends_on": list(prereq_ids),
            "function": [],
            "question": [[{"role": "user", "content": f"{scenario} question {offset}"}]],
        }
        for offset in range(num_questions)
    ]
    return prereqs, questions


def _category_paths(result_dir: Path):
    cat_dir = result_dir / MODEL_NAME / get_directory_structure_by_category(CATEGORY)
    result_file = cat_dir / get_file_name_by_category(CATEGORY, is_result_file=True)
    prereq_file = cat_dir / get_file_name_by_category(f"{CATEGORY}_prereq", is_result_file=True)
    snapshot_dir = cat_dir / "memory_snapshot"
    return cat_dir, result_file, prereq_file, snapshot_dir, snapshot_dir / "prereq_checkpoints"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


class _FakeMemoryHandler:
    def __init__(self, fail_ids: set[str]):
        self.fail_ids = fail_ids
        self.executed_ids: list[str] = []

    def inference(self, test_case, include_input_log, exclude_state_log):
        test_id = test_case["id"]
        self.executed_ids.append(test_id)
        if test_id in self.fail_ids:
            raise RuntimeError(f"synthetic failure for {test_id}")
        return f"answer:{test_id}", {"input_token_count": 10}

    def write(self, result_dict, result_dir: Path, update_mode: bool = False):
        test_id = result_dict["id"]
        out_dir = result_dir / MODEL_NAME / get_directory_structure_by_id(test_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / get_file_name_by_category(
            extract_test_category_from_id(test_id), is_result_file=True
        )
        with out_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result_dict) + "\n")


def test_scheduler_blocks_dependents_on_prereq_failure_without_deadlock(tmp_path, monkeypatch):
    s_prereqs, s_questions = _build_scenario("student", 3, 2, 20, 100)
    c_prereqs, c_questions = _build_scenario("customer", 2, 2, 0, 0)
    failing_id = s_prereqs[1]["id"]

    handler = _FakeMemoryHandler(fail_ids={failing_id})
    monkeypatch.setattr(llm_gen, "build_handler", lambda model_name, temp: handler)
    llm_gen.generate_results(_make_args(tmp_path), MODEL_NAME, s_prereqs + s_questions + c_prereqs + c_questions)

    assert s_prereqs[0]["id"] in handler.executed_ids
    assert failing_id in handler.executed_ids
    assert s_prereqs[2]["id"] not in handler.executed_ids
    assert all(q["id"] not in handler.executed_ids for q in s_questions)
    assert all(e["id"] in handler.executed_ids for e in c_prereqs + c_questions)

    _, result_file, prereq_file, _, _ = _category_paths(tmp_path)
    prereqs_on_disk = {e["id"]: e for e in load_file(prereq_file)}
    assert "traceback" in prereqs_on_disk[failing_id]
    assert s_prereqs[2]["id"] not in prereqs_on_disk
    assert {e["id"] for e in load_file(result_file)} == {q["id"] for q in c_questions}


@pytest.mark.parametrize(
    ("case_name", "saved_prereq_statuses", "checkpoints", "kept_count", "expected_final"),
    [
        # Failed last prereq: keep 0..1, restore final from prereq 1 checkpoint.
        ("failed_last", ["ok", "ok", "traceback"], [0, 1], 2, "ckpt_1"),
        # Failed first prereq: drop all student prereqs & final snapshot.
        ("failed_first", ["traceback", "ok", "ok"], [1], 0, None),
        # Failed middle prereq: drop prereq 1..2 & stale ckpt 2, restore final from prereq 0.
        ("failed_middle", ["ok", "traceback", "ok"], [0, 2], 1, "ckpt_0"),
        # Prereq 2 missing and prereq 1 checkpoint missing: step back to prereq 0 checkpoint.
        ("missing_prev_ckpt", ["ok", "ok"], [0], 1, "ckpt_0"),
        # Prereq 2 missing and all checkpoints missing: step back to 0 and remove final.
        ("all_ckpts_missing", ["ok", "ok"], [], 0, None),
    ],
)
def test_resume_reconciles_failed_or_incomplete_prereqs(
    tmp_path, case_name, saved_prereq_statuses, checkpoints, kept_count, expected_final
):
    s_prereqs, s_questions = _build_scenario("student", 3, 2, 20, 100)
    c_prereqs, c_questions = _build_scenario("customer", 2, 1, 0, 0)
    _, result_file, prereq_file, snapshot_dir, checkpoints_dir = _category_paths(tmp_path)
    result_file.parent.mkdir(parents=True, exist_ok=True)

    prereq_rows = [
        {"id": s_prereqs[i]["id"], "result": "Error", "traceback": f"boom_{case_name}"}
        if status == "traceback"
        else {"id": s_prereqs[i]["id"], "result": "ok"}
        for i, status in enumerate(saved_prereq_statuses)
    ] + [{"id": e["id"], "result": "ok"} for e in c_prereqs]
    result_rows = [
        {"id": q["id"], "result": "stale"} for q in s_questions
    ] + [{"id": q["id"], "result": "ok"} for q in c_questions]
    write_list_of_dicts_to_file(prereq_file, prereq_rows)
    write_list_of_dicts_to_file(result_file, result_rows)

    for idx in checkpoints:
        _write_json(checkpoints_dir / f"{s_prereqs[idx]['id']}.json", {"memory": f"ckpt_{idx}"})
    _write_json(snapshot_dir / "student_final.json", {"memory": "stale_final"})
    _write_json(snapshot_dir / "customer_final.json", {"memory": "valid_customer"})

    args = _make_args(tmp_path, allow_overwrite=False)
    queued = llm_gen.collect_test_cases(args, MODEL_NAME, [CATEGORY], s_prereqs + s_questions + c_prereqs + c_questions)
    queued_by_id = {e["id"]: e for e in queued}

    expected_prereq_queue = [p["id"] for p in s_prereqs[kept_count:]]
    expected_queue_ids = set(expected_prereq_queue) | {q["id"] for q in s_questions}
    assert set(queued_by_id) == expected_queue_ids
    assert queued_by_id[expected_prereq_queue[0]]["depends_on"] == []
    for q in s_questions:
        assert queued_by_id[q["id"]]["depends_on"] == expected_prereq_queue

    assert {e["id"] for e in load_file(prereq_file)} == {
        e["id"] for e in s_prereqs[:kept_count] + c_prereqs
    }
    assert {e["id"] for e in load_file(result_file)} == {q["id"] for q in c_questions}
    assert json.loads((snapshot_dir / "customer_final.json").read_text()) == {"memory": "valid_customer"}

    student_final = snapshot_dir / "student_final.json"
    if expected_final is None:
        assert not student_final.exists()
    else:
        assert json.loads(student_final.read_text()) == {"memory": expected_final}
    for dropped in s_prereqs[kept_count:]:
        assert not (checkpoints_dir / f"{dropped['id']}.json").exists()

    # Re-running collect_test_cases before generation must be idempotent.
    fresh_s_prereqs, fresh_s_questions = _build_scenario("student", 3, 2, 20, 100)
    fresh_c_prereqs, fresh_c_questions = _build_scenario("customer", 2, 1, 0, 0)
    second = llm_gen.collect_test_cases(
        args, MODEL_NAME, [CATEGORY], fresh_s_prereqs + fresh_s_questions + fresh_c_prereqs + fresh_c_questions
    )
    assert {e["id"] for e in second} == expected_queue_ids


def test_clean_partial_resume_and_allow_overwrite(tmp_path):
    s_prereqs, s_questions = _build_scenario("student", 2, 3, 20, 100)
    c_prereqs, c_questions = _build_scenario("customer", 2, 2, 0, 0)
    _, result_file, prereq_file, snapshot_dir, checkpoints_dir = _category_paths(tmp_path)
    result_file.parent.mkdir(parents=True, exist_ok=True)

    write_list_of_dicts_to_file(prereq_file, [{"id": e["id"], "result": "ok"} for e in s_prereqs + c_prereqs])
    write_list_of_dicts_to_file(
        result_file,
        [{"id": s_questions[0]["id"], "result": "ok"}] + [{"id": e["id"], "result": "ok"} for e in c_questions],
    )
    _write_json(checkpoints_dir / f"{s_prereqs[0]['id']}.json", {"memory": "ckpt_0"})
    _write_json(snapshot_dir / "student_final.json", {"memory": "student_done"})
    _write_json(snapshot_dir / "customer_final.json", {"memory": "customer_done"})

    queued = llm_gen.collect_test_cases(
        _make_args(tmp_path, allow_overwrite=False),
        MODEL_NAME,
        [CATEGORY],
        s_prereqs + s_questions + c_prereqs + c_questions,
    )
    assert {e["id"] for e in queued} == {s_questions[1]["id"], s_questions[2]["id"]}
    assert all(e["depends_on"] == [] for e in queued)
    assert json.loads((snapshot_dir / "student_final.json").read_text()) == {"memory": "student_done"}

    s_prereqs2, s_questions2 = _build_scenario("student", 2, 3, 20, 100)
    queued_overwrite = llm_gen.collect_test_cases(
        _make_args(tmp_path, allow_overwrite=True),
        MODEL_NAME,
        [CATEGORY],
        s_prereqs2 + s_questions2,
    )
    assert not result_file.exists()
    assert not prereq_file.exists()
    assert not snapshot_dir.exists()
    assert {e["id"] for e in queued_overwrite} == {e["id"] for e in s_prereqs2 + s_questions2}
