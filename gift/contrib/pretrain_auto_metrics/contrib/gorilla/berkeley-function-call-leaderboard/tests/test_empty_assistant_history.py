import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from bfcl_eval.model_handler import base_handler
from bfcl_eval.model_handler.api_inference import deepseek as ds_mod
from bfcl_eval.model_handler.api_inference import gigachat as giga_mod
from bfcl_eval.model_handler.api_inference import openai_completion as oai_mod
from bfcl_eval.utils import (
    get_directory_structure_by_id,
    populate_initial_settings_for_memory_test_cases,
)


def _api_response(*, content=None, tool_calls=None, reasoning_content=None):
    attrs = {"role": "assistant", "content": content, "tool_calls": tool_calls}
    if reasoning_content is not None:
        attrs["reasoning_content"] = reasoning_content
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(**attrs))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


def _tool_call(call_id: str, name: str, arguments: dict):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


def _make_handler(monkeypatch, cls, responses: list, *, is_fc_model: bool = True, model_name: str = "test-model"):
    monkeypatch.setattr(oai_mod, "OpenAI", lambda **kw: object())
    monkeypatch.setattr(oai_mod, "DefaultHttpxClient", lambda **kw: object())
    monkeypatch.setattr(ds_mod, "OpenAI", lambda **kw: object())
    handler = cls(
        model_name=model_name,
        temperature=0.0,
        registry_name=model_name,
        is_fc_model=is_fc_model,
    )
    queue = list(responses)
    handler.recorded_histories = []

    def _fake_query(inference_data: dict):
        handler.recorded_histories.append(deepcopy(inference_data["message"]))
        return queue.pop(0), 0.01

    setattr(handler, "_query_FC" if is_fc_model else "_query_prompting", _fake_query)
    return handler


@pytest.mark.parametrize(
    ("handler_cls", "empty_content", "tool_calls", "expect_reasoning", "expected_raw"),
    [
        (giga_mod.GigaChatAPIHandler, "", None, True, ""),
        (giga_mod.GigaChatAPIHandler, "   \n\t ", None, True, "   \n\t "),
        (giga_mod.GigaChatAPIHandler, None, [], True, []),
        (ds_mod.DeepSeekAPIHandler, "", None, False, ""),
    ],
)
def test_multi_turn_fc_empty_after_tool_keeps_raw_output_and_sanitizes_history(
    monkeypatch, handler_cls, empty_content, tool_calls, expect_reasoning, expected_raw
):
    monkeypatch.setattr(
        base_handler,
        "execute_multi_turn_func_call",
        lambda func_call_list, *a, **kw: (["executed_ok" for _ in func_call_list], {}),
    )
    responses = [
        _api_response(
            content="",
            tool_calls=[_tool_call("tc_1", "ls", {"a": True})],
            reasoning_content="step0 think",
        ),
        _api_response(content=empty_content, tool_calls=tool_calls, reasoning_content="truncated think"),
        _api_response(content="Turn 1 done", tool_calls=None, reasoning_content="turn1 think"),
    ]
    handler = _make_handler(monkeypatch, handler_cls, responses, is_fc_model=True)
    entry = {
        "id": "multi_turn_base_0",
        "involved_classes": ["GorillaFileSystem"],
        "function": [
            {
                "name": "ls",
                "description": "List files",
                "parameters": {"type": "dict", "properties": {"a": {"type": "boolean"}}, "required": []},
            }
        ],
        "question": [
            [{"role": "user", "content": "List files"}],
            [{"role": "user", "content": "Continue"}],
        ],
    }

    all_responses, metadata = handler.inference(entry, include_input_log=False, exclude_state_log=True)

    assert all_responses == [[[{"ls": '{"a": true}'}], expected_raw], ["Turn 1 done"]]
    assert metadata["reasoning_content"] == [["step0 think", "truncated think"], ["turn1 think"]]

    turn1_history = handler.recorded_histories[2]
    assert [m["role"] for m in turn1_history] == ["user", "assistant", "tool", "assistant", "user"]
    expected_msg = {
        "role": "assistant",
        "content": oai_mod.OpenAICompletionsHandler.EMPTY_ASSISTANT_HISTORY_PLACEHOLDER,
    }
    if expect_reasoning:
        expected_msg["reasoning_content"] = "truncated think"
    assert turn1_history[3] == expected_msg


def test_multi_turn_prompting_empty_assistant_sanitizes_history(monkeypatch):
    monkeypatch.setattr(base_handler, "execute_multi_turn_func_call", lambda *a, **kw: ([], {}))
    handler = _make_handler(
        monkeypatch,
        giga_mod.GigaChatAPIHandler,
        [
            _api_response(content="", tool_calls=None, reasoning_content="prompt think"),
            _api_response(content="final answer", tool_calls=None),
        ],
        is_fc_model=False,
    )
    entry = {
        "id": "multi_turn_base_2",
        "involved_classes": ["GorillaFileSystem"],
        "function": [],
        "question": [
            [{"role": "user", "content": "Turn 0 prompt"}],
            [{"role": "user", "content": "Turn 1 prompt"}],
        ],
    }

    res, _ = handler.inference(entry, include_input_log=False, exclude_state_log=True)

    assert res == [[""], ["final answer"]]
    assert [m["role"] for m in handler.recorded_histories[1]] == ["system", "user", "assistant", "user"]
    assert handler.recorded_histories[1][2] == {
        "role": "assistant",
        "content": oai_mod.OpenAICompletionsHandler.EMPTY_ASSISTANT_HISTORY_PLACEHOLDER,
        "reasoning_content": "prompt think",
    }


@pytest.mark.parametrize("empty_on_turn0", ["after_tool", "step0"])
def test_memory_prereq_completes_and_flushes_on_empty_turn(monkeypatch, tmp_path: Path, empty_on_turn0: str):
    test_id = f"memory_rec_sum_prereq_0-student-{0 if empty_on_turn0 == 'after_tool' else 1}"
    if empty_on_turn0 == "after_tool":
        responses = [
            _api_response(content="", tool_calls=[_tool_call("m1", "memory_append", {"text": "Likes tea."})]),
            _api_response(content="", tool_calls=None, reasoning_content="cut off"),
            _api_response(content="Saved note.", tool_calls=None),
        ]
        expected_res = [[[{"memory_append": '{"text": "Likes tea."}'}], ""], ["Saved note."]]
        expected_mem = "Likes tea."
    else:
        responses = [
            _api_response(content="", tool_calls=None, reasoning_content="cut off step 0"),
            _api_response(content="", tool_calls=[_tool_call("m2", "memory_append", {"text": "Likes coffee."})]),
            _api_response(content="Saved on turn 1.", tool_calls=None),
        ]
        expected_res = [[""], [[{"memory_append": '{"text": "Likes coffee."}'}], "Saved on turn 1."]]
        expected_mem = "Likes coffee."

    handler = _make_handler(
        monkeypatch, giga_mod.GigaChatAPIHandler, responses, is_fc_model=True, model_name=f"memory-{empty_on_turn0}"
    )
    entry = {
        "id": test_id,
        "scenario": "student",
        "involved_classes": ["MemoryAPI_rec_sum"],
        "function": [
            {
                "name": "memory_append",
                "description": "Append text to memory",
                "parameters": {"type": "dict", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            }
        ],
        "question": [
            [{"role": "user", "content": "Remember fact 1."}],
            [{"role": "user", "content": "Confirm saved."}],
        ],
    }
    populate_initial_settings_for_memory_test_cases([entry], tmp_path)

    res, _ = handler.inference(entry, include_input_log=False, exclude_state_log=True)

    assert res == expected_res
    for history in handler.recorded_histories:
        roles = [msg["role"] if isinstance(msg, dict) else msg.role for msg in history]
        assert not any(a == "user" and b == "user" for a, b in zip(roles, roles[1:]))

    snapshot_dir = tmp_path / get_directory_structure_by_id(test_id) / "memory_snapshot"
    assert (snapshot_dir / "prereq_checkpoints" / f"{test_id}.json").exists()
    final_file = snapshot_dir / "student_final.json"
    assert expected_mem in json.loads(final_file.read_text(encoding="utf-8"))["memory"]
