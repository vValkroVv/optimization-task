import json
from pathlib import Path

import pytest
import requests

pytestmark = pytest.mark.unit


def test_pair_uses_router_and_server_reverse(structured_runner, structured_http, structured_result, read_jsonl):
    assert structured_runner.run() == {"succeeded": 1, "failed": 0, "skipped": False}
    assert structured_http.call_count == 2
    call = structured_http.call_args
    assert call.args == ("http://judge-router/v1/chat/completions",)
    assert call.kwargs["timeout"] == 42
    payload = call.kwargs["json"]
    assert set(payload) == {"model", "messages"}
    assert payload["model"] == "gemma4-meanvar"
    assert len(payload["messages"]) == 1
    assert payload["messages"][0]["role"] == "user"
    pair = json.loads(payload["messages"][0]["content"])
    assert pair == {
        "schema": "gemma-mean-var-v1", "question": '"quoted"\nВопрос 🐈',
        "answer_a": "B", "answer_b": "C", "domain": "science",
    }
    row, = read_jsonl(structured_runner.output_file)
    assert row["category"] == "test"
    assert [g["score"] for g in row["games"]] == ["B>A", "A>B"]
    assert [g["role_a"] for g in row["games"]] == ["baseline", "candidate"]
    assert row["games"][0]["answer_a_hash"] == row["games"][1]["answer_b_hash"]
    for i, scores in enumerate((structured_result, structured_result["reverse"])):
        game = row["games"][i]
        assert game["mean_var"]["probabilities"] == scores["probabilities"]
        assert game["mean_var"]["rewards"] == scores["rewards"]
        assert game["mean_var"]["export_manifest_sha256"] == "e"
        assert json.loads(game["prompt"][0]["content"])["answer_a"] == ("B", "C")[i]


@pytest.mark.parametrize("failure", ["json", "verdict", "reverse"])
def test_invalid_response_fails_without_record(structured_runner, structured_http, structured_result, failure):
    valid_response = structured_http.return_value.json.return_value
    if failure == "verdict":
        structured_result["verdict"] = "unknown"
    if failure == "reverse":
        del structured_result["reverse"]
    content = "not json" if failure == "json" else json.dumps(structured_result)
    structured_http.return_value.json.side_effect = [
        valid_response, {"choices": [{"message": {"content": content}}]},
    ]
    with pytest.raises(RuntimeError, match="1 failed"):
        structured_runner.run()
    assert not structured_runner.output_file.exists()


def test_transient_error_uses_existing_api_retries(structured_runner, structured_http):
    reply = structured_http.return_value
    structured_http.side_effect = [reply, requests.Timeout("queue timeout"), reply]
    assert structured_runner.run()["succeeded"] == 1
    assert structured_http.call_count == 3


@pytest.mark.parametrize("attempts", [1, 3])
def test_exhausted_identity_retries_preserve_cache(structured_runner, structured_http, write_jsonl, attempts):
    structured_runner.structured_judge.model.num_retries = attempts
    structured_runner.overwrite = True
    write_jsonl(structured_runner.output_file, [{"uid": "q1"}])
    cached = structured_runner.output_file.read_bytes()

    structured_http.side_effect = requests.ConnectionError("router unavailable")
    with pytest.raises(RuntimeError, match="Cannot verify current judge identity"):
        structured_runner.run()
    assert structured_http.call_count == attempts
    assert structured_runner.output_file.read_bytes() == cached


def test_overwrite_clears_old_judgments_when_no_pairs_match(structured_runner, structured_http, write_jsonl):
    runner = structured_runner
    runner.overwrite = True
    runner.candidate_path.write_text("")
    write_jsonl(runner.output_file, [{"uid": "q1", "games": [{"score": "A=B"}]}])
    write_jsonl(runner.failed_output_file, [{"uid": "q1"}])

    assert runner.run() == {"succeeded": 0, "failed": 0, "skipped": True}
    assert not runner.output_file.exists()
    assert not runner.failed_output_file.exists()
    structured_http.assert_not_called()


@pytest.mark.parametrize("overwrite", [False, True])
def test_legacy_judgments_are_rejudged(structured_runner, structured_http, write_jsonl, overwrite):
    stale = {"uid": "q1", "games": [{"score": "A>B"}]}
    write_jsonl(structured_runner.output_file, [stale])
    before = structured_runner.output_file.read_bytes()
    generation = structured_runner.candidate_path.read_bytes()
    structured_runner.overwrite = overwrite
    assert structured_runner.run()["succeeded"] == 1
    if not overwrite:
        archived, = structured_runner.output_file.parent.glob("previous-judgments-*/judgment.jsonl")
        assert archived.read_bytes() == before
    assert structured_runner.candidate_path.read_bytes() == generation


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("case", ["partial", "complete", "judge", "prompt", "legacy", "mixed", "transport", "tail", "newline", "bundle", "length_limit"])
def test_identity_aware_resume(
    structured_runner, structured_http, structured_result, write_jsonl, read_jsonl, mocker, structured, case
):
    runner = structured_runner
    if not structured:
        if case == "bundle":
            pytest.skip("Bundle hashes are specific to structured judging")
        runner.judge.config["input_format"] = "prompt_template"
        runner.judgment_func = mocker.Mock(side_effect=lambda args: write_jsonl(
            Path(args["output_file"]), [{"uid": args["question"]["uid"], "games": [{"score": "A>B"}]}]
        ))
    for path in (runner.questions_path, runner.candidate_path, runner.baseline_path):
        template, = read_jsonl(path)
        write_jsonl(path, [{**template, "uid": f"q{i}"} for i in range(1, 4)])
    generation = runner.candidate_path.read_bytes(), runner.baseline_path.read_bytes()
    runner.run()
    rows = read_jsonl(runner.output_file)
    if case != "complete":
        write_jsonl(runner.output_file, rows[:2])
    if case == "judge":
        runner.judge.model.name = "another-judge"
    elif case == "prompt":
        runner.judge.system_prompt = "Another system prompt"
        runner.judge_settings.clear()
    elif case == "length_limit":
        runner.judge.config["max_answer_chars"] = 50000
    elif case == "legacy":
        write_jsonl(runner.output_file, [{k: v for k, v in row.items() if k != "judge_identity"} for row in rows[:2]])
    elif case == "mixed":
        write_jsonl(runner.output_file, [{**rows[0], "judge_identity": "another-judge"}, rows[1]])
    elif case == "transport":
        runner.judge.config.update(api_base="http://another-router", request_timeout=777, num_retries=9)
        runner.judge.model.api_base = "http://another-router"
    elif case == "tail":
        with runner.output_file.open("ab") as stream:
            stream.write(b'{"uid": "q3", "text": "\xd0')
    elif case == "newline":
        runner.output_file.write_bytes(runner.output_file.read_bytes().rstrip(b"\n"))
    elif case == "bundle":
        structured_result["export_manifest_sha256"] = "different-export"
        structured_http.return_value.json.return_value["choices"][0]["message"]["content"] = json.dumps(structured_result)
    old_bytes = runner.output_file.read_bytes()
    runner.output_file.with_name("judgment_summary.jsonl").write_text("old summary")
    calls = structured_http if structured else runner.judgment_func
    calls.reset_mock()
    runner.run()
    changed = case in {"judge", "prompt", "legacy", "mixed", "bundle", "length_limit"}
    expected_battles = 3 if changed else int(case != "complete")
    assert calls.call_count == expected_battles + int(structured)
    actual = read_jsonl(runner.output_file)
    assert sorted(row["uid"] for row in actual) == ["q1", "q2", "q3"]
    assert len({row["judge_identity"] for row in actual}) == 1
    archives = list(runner.output_file.parent.glob("previous-judgments-*"))
    assert bool(archives) == changed
    if changed:
        assert (archives[0] / "judgment.jsonl").read_bytes() == old_bytes
        assert (archives[0] / "judgment_summary.jsonl").read_text() == "old summary"
    else:
        assert rows[1] in actual
    assert generation == (runner.candidate_path.read_bytes(), runner.baseline_path.read_bytes())


def test_mixed_current_bundles_fail(structured_runner, structured_http, structured_result):
    runner = structured_runner
    replies = [structured_result, {**structured_result, "export_manifest_sha256": "different-export"}]
    structured_http.return_value.json.side_effect = [
        {"choices": [{"message": {"content": json.dumps(reply)}}]} for reply in replies
    ]
    runner.fail_on_error = False
    with pytest.raises(RuntimeError, match="identity changed"):
        runner.run()
    assert not runner.output_file.exists()


def test_overlong_first_pair_does_not_block_pool_or_duplicate_resume(
    structured_runner, structured_http, write_jsonl, read_jsonl, tmp_path,
):
    from src.judges.runner import JudgeRunner, run_judge_runners

    runner_a = structured_runner
    runner_a.category_namespace = "arena_a"
    long_question = "word " * 13000
    question, = read_jsonl(runner_a.questions_path)
    write_jsonl(runner_a.questions_path, [
        {**question, "prompt": long_question},
        {**question, "uid": "q2", "prompt": "Second question"},
    ])
    questions_b = write_jsonl(tmp_path / "questions_b.jsonl", [
        {**question, "uid": "q3", "prompt": "Other arena"},
    ])
    for path in (runner_a.candidate_path, runner_a.baseline_path):
        row, = read_jsonl(path)
        write_jsonl(path, [row, {**row, "uid": "q2"}, {**row, "uid": "q3"}])

    runner_b = JudgeRunner(
        runner_a.judge, str(questions_b), str(runner_a.candidate_path),
        str(runner_a.baseline_path), str(tmp_path / "out_b"),
        "candidate", "baseline", category_namespace="arena_b",
    )
    reject_long_question = True

    def post(*args, **kwargs):
        pair = json.loads(kwargs["json"]["messages"][0]["content"])
        if reject_long_question and pair["question"] == long_question:
            response = requests.Response()
            response.status_code = 400
            response.url = args[0]
            return response
        return structured_http.return_value

    structured_http.side_effect = post
    runners = [runner_a, runner_b]
    assert run_judge_runners(runners) == [
        {"succeeded": 1, "failed": 1, "skipped": False},
        {"succeeded": 1, "failed": 0, "skipped": False},
    ]
    assert structured_http.call_count == 6  # One probe, three attempts on q1, and q2/q3.
    assert [row["uid"] for row in read_jsonl(runner_a.output_file)] == ["q2"]
    assert [row["uid"] for row in read_jsonl(runner_b.output_file)] == ["q3"]
    cached_b = runner_b.output_file.read_bytes()

    reject_long_question = False
    structured_http.reset_mock()
    assert run_judge_runners(runners) == [
        {"succeeded": 1, "failed": 0, "skipped": False},
        {"succeeded": 0, "failed": 0, "skipped": True},
    ]
    assert structured_http.call_count == 2  # One probe and the previously failed q1.
    assert [row["uid"] for row in read_jsonl(runner_a.output_file)] == ["q2", "q1"]
    assert runner_b.output_file.read_bytes() == cached_b


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("length,baseline_length", [(39999, 1), (40000, 1), (40001, 1), (40001, 40001), (1, 40001)])
def test_candidate_length_policy(
    structured_runner, structured_http, write_jsonl, read_jsonl, mocker, structured, length, baseline_length
):
    from src.utils.judgment_summary import compute_judgment_summary

    runner = structured_runner
    if not structured:
        runner.judge.config["input_format"] = "prompt_template"
        runner.judgment_func = mocker.Mock(side_effect=lambda args: write_jsonl(
            Path(args["output_file"]), [{"uid": args["question"]["uid"], "games": [{"score": "B>A"}]}]
        ))
    for path, size in ((runner.candidate_path, length), (runner.baseline_path, baseline_length)):
        row, = read_jsonl(path)
        row["messages"][0]["content"] = ("я " * size)[:size]
        write_jsonl(path, [row])
    assert runner.run() == {"succeeded": 1, "failed": 0, "skipped": False}
    calls = structured_http if structured else runner.judgment_func
    assert calls.call_count == (0 if length > 40000 else 1 + int(structured))
    row, = read_jsonl(runner.output_file)
    summary = compute_judgment_summary(runner.output_file)
    assert summary["total"] == 1
    assert summary["score_0_100"] == (0 if length > 40000 else 100)
    if length > 40000:
        assert [g["score"] for g in row["games"]] == ["A>B", "B>A"]
        assert [g["role_a"] for g in row["games"]] == ["baseline", "candidate"]
        assert "40001 exceeds max_answer_chars=40000" in row["games"][0]["judgment"]
