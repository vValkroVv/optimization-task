"""End-to-end checks for GigaOmni in the sglang runtime.

Requires a GPU and a GigaOmni HF checkpoint; tests skip when it is absent and
video tests skip when it has no video modality. Regenerate the video golden
after an intentional model/runtime change with:

    GIGAOMNI_UPDATE_GOLDENS=1 \
    GIGAOMNI_TEST_CHECKPOINT_DIR=/path/to/hf_model \
    python -m pytest test/integration/test_gigaomni.py -m gigaomni -k golden
"""

import asyncio
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.gigaomni, pytest.mark.slow]

_DEFAULT_IMAGE_TOKEN_ID = int(
    os.environ.get("GIGAOMNI_TEST_IMAGE_TOKEN_ID", 128004)
)

_GREEDY = {"temperature": 0.0, "max_new_tokens": 16}
_BATCH_SIZE = 4
_CHUNKED_PREFILL_SIZE = 4096
_LONG_PROMPT_REPEATS = 1024
_VIDEO_GOLDEN_PATH = Path(__file__).parent / "goldens" / "gigaomni_video_baseline.json"
_UPDATE_GOLDENS = os.environ.get("GIGAOMNI_UPDATE_GOLDENS") == "1"

# {file type: (file id, file name, request field)} of the media in the test dialogs;
# a `video_audio` file is a video with its soundtrack
_FILES = {
    "image": ("1c63a4ec-0c3b-4662-b0d2-5ba77f37bfe3", "image.jpg", "image_data"),
    "audio": ("e35ec3c0-69c6-4a23-af2b-43646685ddad", "audio.wav", "audio_data"),
    "video": ("7f3a9c2e-5d41-4b8e-9a6f-0c2d8e1b4a73", "video.mp4", "video_data"),
    "video_audio": ("b5e8d2f1-3c74-4a9e-8f06-2d1c9e7a5b38", "video.mp4", "video_data"),
}


@dataclass(frozen=True)
class _Request:
    name: str
    input_ids: list[int]
    image_data: Optional[list[str]] = None
    audio_data: Optional[list[str]] = None
    video_data: Optional[list[str]] = None


def _build_text_dialog(prompt: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "developer system",
            "content": "",
            "tokenize_special_tokens": True,
            "message_index": 0,
        },
        {"role": "system", "content": "ты - Гигачат", "message_index": 1},
        {"role": "user", "content": prompt, "message_index": 2},
    ]


def _build_file_dialog(prompt: str, files: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """A user turn with `files`, (file type, path) pairs of distinct types, in prompt order."""
    added = [{"id": _FILES[file_type][0], "name": _FILES[file_type][1], "type": file_type} for file_type, _ in files]
    return _build_text_dialog(prompt)[:2] + [
        {"role": "added files", "content": added, "message_index": 2},
        {
            "role": "user",
            "content": prompt,
            "embed_files": [{**file, "embed": True, "path": path} for file, (_, path) in zip(added, files)],
            "message_index": 3,
        },
    ]


def _tokenize(tokenizer, dialog: list[dict[str, Any]]) -> list[int]:
    return tokenizer.apply_chat_template(
        dialog,
        tools=[],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
    )


def _make_text_request(tokenizer, name: str, prompt: str) -> _Request:
    return _Request(name=name, input_ids=_tokenize(tokenizer, _build_text_dialog(prompt)))


def _make_file_request(tokenizer, name: str, prompt: str, file_type: str, path: str) -> _Request:
    return _make_files_request(tokenizer, name, prompt, [(file_type, path)])


def _make_files_request(tokenizer, name: str, prompt: str, files: list[tuple[str, str]]) -> _Request:
    return _Request(
        name=name,
        input_ids=_tokenize(tokenizer, _build_file_dialog(prompt, files)),
        **{_FILES[file_type][2]: [path] for file_type, path in files},
    )


def _find_image_token_index(tokenizer, input_ids: list[int]) -> int:
    candidate_ids = []
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    for token in ("[image_token]", "<image_token>", "<image>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != unk_token_id:
            candidate_ids.append(token_id)
    candidate_ids.append(_DEFAULT_IMAGE_TOKEN_ID)

    for token_id in dict.fromkeys(candidate_ids):
        if token_id in input_ids:
            return input_ids.index(token_id)

    raise ValueError(
        "Cannot find image token in tokenized image request. "
        "Set GIGAOMNI_TEST_IMAGE_TOKEN_ID explicitly."
    )


def _make_text_prefix_of_image_request(tokenizer, image_request: _Request) -> _Request:
    image_token_index = _find_image_token_index(tokenizer, image_request.input_ids)
    assert image_token_index > 0, (
        f"Unexpected image token index: {image_token_index}"
    )
    return _Request(
        name=f"{image_request.name}_text_prefix_only",
        input_ids=image_request.input_ids[:image_token_index],
        image_data=None,
    )


@contextmanager
def _engine(checkpoint, **overrides: Any):
    import sglang as sgl

    engine_args = {
        "model_path": str(checkpoint),
        "tokenizer_path": str(checkpoint / "processors" / "GigaOmniVisionProcessor"),
        "trust_remote_code": True,
        "log_level": "warning",
        "disable_fast_image_processor": True,
        "random_seed": 42,
        "chunked_prefill_size": -1,
        "max_running_requests": 1,
        "prefill_max_requests": 1,
        "disable_overlap_schedule": True,
        "disable_radix_cache": True,
        "enable_deterministic_inference": True,
    }
    engine_args.update(overrides)
    llm = sgl.Engine(**engine_args)
    try:
        yield llm
    finally:
        llm.shutdown()


def _generate_kwargs(request: _Request) -> dict[str, Any]:
    kwargs = {"input_ids": request.input_ids, "sampling_params": dict(_GREEDY)}
    for field in ("image_data", "audio_data", "video_data"):
        data = getattr(request, field)
        if data is not None:
            kwargs[field] = data
    return kwargs


def _generate_one(llm, request: _Request) -> dict[str, Any]:
    return llm.generate(**_generate_kwargs(request))


async def _async_generate_one(llm, request: _Request) -> dict[str, Any]:
    return await llm.async_generate(**_generate_kwargs(request))


def _generate_concurrent(llm, requests: list[_Request]) -> list[dict[str, Any]]:
    tasks = [_async_generate_one(llm, request) for request in requests]
    outputs = llm.loop.run_until_complete(asyncio.gather(*tasks))
    assert len(outputs) == len(requests)
    return list(outputs)


def _texts(requests: list[_Request], outputs: list[dict[str, Any]]) -> dict[str, str]:
    return {request.name: output["text"] for request, output in zip(requests, outputs)}


def _cached_tokens(output: dict[str, Any]) -> int:
    return int(output.get("meta_info", {}).get("cached_tokens", 0))


@pytest.fixture(scope="module")
def batch_requests(
    gigaomni_tokenizer, gigaomni_image_path, gigaomni_audio_path
) -> list[_Request]:
    image_path = str(gigaomni_image_path)
    audio_path = str(gigaomni_audio_path)
    return [
        _make_file_request(
            gigaomni_tokenizer,
            "image_describe",
            "Опиши картинку одним коротким предложением.",
            "image",
            image_path,
        ),
        _make_text_request(
            gigaomni_tokenizer,
            "text_math",
            "Сколько будет два плюс два? Ответь одним числом.",
        ),
        _make_file_request(
            gigaomni_tokenizer,
            "image_main_object",
            "Что является главным объектом на картинке? Ответь кратко.",
            "image",
            image_path,
        ),
        _make_file_request(
            gigaomni_tokenizer,
            "audio_transcribe",
            "Что сказано в аудиозаписи? Ответь кратко.",
            "audio",
            audio_path,
        ),
        _make_text_request(
            gigaomni_tokenizer,
            "text_role",
            "Кто ты? Ответь очень кратко.",
        ),
    ]


class TestGigaOmniScheduling:
    def test_concurrent_batch_matches_sequential(self, gigaomni_checkpoint, batch_requests):
        requests = batch_requests[:_BATCH_SIZE]
        with _engine(
            gigaomni_checkpoint,
            max_running_requests=max(_BATCH_SIZE, 2),
            prefill_max_requests=max(_BATCH_SIZE, 2),
            disable_radix_cache=True,
        ) as llm:
            sequential = [_generate_one(llm, request) for request in requests]
            concurrent = _generate_concurrent(llm, requests)

        assert _texts(requests, concurrent) == _texts(requests, sequential)

    def test_concurrent_batch_matches_sequential_with_radix_cache(
        self, gigaomni_checkpoint, batch_requests
    ):
        requests = batch_requests[:_BATCH_SIZE]
        with _engine(
            gigaomni_checkpoint,
            max_running_requests=max(_BATCH_SIZE, 2),
            prefill_max_requests=max(_BATCH_SIZE, 2),
            disable_radix_cache=False,
        ) as llm:
            sequential = []
            for request in requests:
                sequential.append(_generate_one(llm, request))
                llm.flush_cache()

            concurrent = _generate_concurrent(llm, requests)

        assert _texts(requests, concurrent) == _texts(requests, sequential)


class TestGigaOmniRadixCache:
    def test_text_cache_hit_preserves_output(self, gigaomni_checkpoint, gigaomni_tokenizer):
        request = _make_text_request(
            gigaomni_tokenizer,
            "radix_text_repeat",
            "Кратко объясни, зачем нужен RadixCache в inference сервере.",
        )
        with _engine(gigaomni_checkpoint, disable_radix_cache=False) as llm:
            _warm = _generate_one(llm, request)
            cached = _generate_one(llm, request)
            llm.flush_cache()
            cold = _generate_one(llm, request)

        assert cached["text"] == cold["text"]

    def test_image_cache_hit_preserves_output(
        self, gigaomni_checkpoint, gigaomni_tokenizer, gigaomni_image_path
    ):
        request = _make_file_request(
            gigaomni_tokenizer,
            "radix_image_repeat",
            "Опиши картинку одним коротким предложением.",
            "image",
            str(gigaomni_image_path),
        )
        with _engine(gigaomni_checkpoint, disable_radix_cache=False) as llm:
            _warm = _generate_one(llm, request)
            cached = _generate_one(llm, request)
            llm.flush_cache()
            cold = _generate_one(llm, request)

        assert cached["text"] == cold["text"]

    def test_text_prefix_cache_hit_stops_at_image(
        self, gigaomni_checkpoint, gigaomni_tokenizer, gigaomni_image_path
    ):
        image_request = _make_file_request(
            gigaomni_tokenizer,
            "radix_text_prefix_then_image",
            "Опиши картинку одним коротким предложением.",
            "image",
            str(gigaomni_image_path),
        )
        prefix_request = _make_text_prefix_of_image_request(
            gigaomni_tokenizer, image_request
        )

        with _engine(gigaomni_checkpoint, disable_radix_cache=False) as llm:
            _prefix_warm = _generate_one(llm, prefix_request)
            image_cached = _generate_one(llm, image_request)
            llm.flush_cache()
            image_cold = _generate_one(llm, image_request)

        assert image_cached["text"] == image_cold["text"]

        cached = _cached_tokens(image_cached)
        prefix_len = len(prefix_request.input_ids)
        assert cached > 0, "expected a text-prefix cache hit"
        assert cached <= prefix_len, (
            f"cache hit crossed into image tokens: cached={cached}, prefix={prefix_len}"
        )


class TestGigaOmniChunkedPrefill:
    def test_chunked_prefill_matches_unchunked(
        self, gigaomni_checkpoint, gigaomni_tokenizer, gigaomni_image_path
    ):
        long_prompt = (
            "В конце ответь одним словом: готово. " * _LONG_PROMPT_REPEATS
        )
        request = _make_file_request(
            gigaomni_tokenizer,
            "chunked_prefill_image_long_prompt",
            long_prompt,
            "image",
            str(gigaomni_image_path),
        )
        assert len(request.input_ids) > 2 * _CHUNKED_PREFILL_SIZE, "prompt too short"

        with _engine(
            gigaomni_checkpoint, chunked_prefill_size=-1, disable_radix_cache=True
        ) as llm:
            reference = _generate_one(llm, request)

        with _engine(
            gigaomni_checkpoint,
            chunked_prefill_size=_CHUNKED_PREFILL_SIZE,
            disable_radix_cache=True,
        ) as llm:
            chunked = _generate_one(llm, request)

        assert chunked["text"] == reference["text"], (
            f"chunked {chunked['text']!r} != reference {reference['text']!r}"
        )


class TestGigaOmniSessions:
    def test_media_in_a_session_is_refused_and_the_server_keeps_serving(
        self, gigaomni_checkpoint, gigaomni_tokenizer, gigaomni_image_path
    ):
        request = _make_file_request(
            gigaomni_tokenizer,
            "session_image",
            "Опиши картинку одним коротким предложением.",
            "image",
            str(gigaomni_image_path),
        )
        with _engine(gigaomni_checkpoint) as llm:
            before = _generate_one(llm, request)
            session_id = llm.open_session(capacity_of_str_len=1000)

            with pytest.raises(ValueError, match="native sessions"):
                llm.generate(**_generate_kwargs(request), session_params={"id": session_id})

            after = _generate_one(llm, request)

        assert after["text"] == before["text"]


_DESCRIBE_VIDEO = "Опиши, что происходит на видео, одним предложением."
# the Video-MME question of each clip
_VIDEO_QUESTIONS = (
    # Q0B5dLHDQ2w, correct: D
    "Which object does the creature hold in its hand?\n"
    "A. A rifle.\nB. A carrot.\nC. Sunglasses.\nD. A pistol.\n"
    "Answer with the option's letter from the given choices directly.",
    # TVkck1ACKDQ, correct: C (the test checkpoint answers D)
    "How many different people appear in the video?\n"
    "A. 3.\nB. 4.\nC. 1.\nD. 2.\n"
    "Answer with the option's letter from the given choices directly.",
)
_IMAGE_AND_VIDEO_QUESTION = "Что общего у картинки и видео? Ответь одним предложением."
# what each answer must name, one word of each group: the still shows the woman of the
# second clip (a student in a classroom), the giraffes are in neither clip
_VIDEO_2_PERSON = ("девушк", "женщин", "студентк")
_IMAGE_AND_VIDEO_ANSWERS = {
    "image_and_video_still": (_VIDEO_2_PERSON, ("та же", "тот же", "одинаков", "также", "тоже")),
    "image_and_video_giraffes": (("жираф",), _VIDEO_2_PERSON),
}
# the clips take 1-2k tokens at one frame per second
_VIDEO_CHUNKED_PREFILL_SIZE = 512


@pytest.fixture(scope="module")
def video_requests(
    gigaomni_tokenizer, gigaomni_video_files, gigaomni_video_checkpoint
) -> list[_Request]:
    requests = []
    for index, ((file_type, path), question) in enumerate(zip(gigaomni_video_files, _VIDEO_QUESTIONS), start=1):
        for kind, prompt in (("describe", _DESCRIBE_VIDEO), ("question", question)):
            requests.append(
                _make_file_request(gigaomni_tokenizer, f"video_{index}_{kind}", prompt, file_type, str(path))
            )
    return requests


@pytest.fixture(scope="module")
def image_and_video_requests(
    gigaomni_tokenizer, gigaomni_video_files, gigaomni_video_still_path, gigaomni_image_path, gigaomni_video_checkpoint
) -> list[_Request]:
    """The second clip with its soundtrack, then a still of it or the giraffes, in one prompt."""
    file_type, video = gigaomni_video_files[1]
    return [
        _make_files_request(
            gigaomni_tokenizer,
            f"image_and_video_{name}",
            _IMAGE_AND_VIDEO_QUESTION,
            [(file_type, str(video)), ("image", str(image))],
        )
        for name, image in (("still", gigaomni_video_still_path), ("giraffes", gigaomni_image_path))
    ]


class TestGigaOmniVideo:
    def test_outputs_are_reduced_and_match_golden(
        self, gigaomni_checkpoint, gigaomni_tokenizer, gigaomni_video_tokens, video_requests, image_and_video_requests
    ):
        if not _UPDATE_GOLDENS and not _VIDEO_GOLDEN_PATH.exists():
            pytest.skip(f"no golden file at {_VIDEO_GOLDEN_PATH}; regenerate with GIGAOMNI_UPDATE_GOLDENS=1")

        requests = video_requests + image_and_video_requests
        with _engine(gigaomni_checkpoint) as llm:
            outputs = {request.name: _generate_one(llm, request) for request in requests}
        results = {
            name: {"text": output["text"], "prompt_tokens": output["meta_info"]["prompt_tokens"]}
            for name, output in outputs.items()
        }

        # the server schedules what the export's video processor writes (its kept
        # placeholders, timestamps and soundtrack) in place of the template's one or
        # two video tokens: a dropped or trimmed video changes the count
        template_ids = set(gigaomni_tokenizer.convert_tokens_to_ids(["[video_image_token]", "[video_audio_token]"]))
        for request in video_requests:
            text_tokens = sum(token_id not in template_ids for token_id in request.input_ids)
            video_tokens = results[request.name]["prompt_tokens"] - text_tokens
            assert video_tokens == gigaomni_video_tokens[request.video_data[0]], (
                f"{request.name}: {video_tokens} video tokens, the processor writes "
                f"{gigaomni_video_tokens[request.video_data[0]]}"
            )
        assert results["video_1_describe"]["text"] != results["video_2_describe"]["text"], (
            "two different videos got the same description"
        )
        # checked before a regeneration writes the golden file
        for request in image_and_video_requests:
            text = results[request.name]["text"].lower()
            for words in _IMAGE_AND_VIDEO_ANSWERS[request.name]:
                assert any(word in text for word in words), (
                    f"{request.name}: {results[request.name]['text']!r} names none of {words}"
                )

        if _UPDATE_GOLDENS:
            _VIDEO_GOLDEN_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
            pytest.skip(f"updated golden file at {_VIDEO_GOLDEN_PATH}")

        assert results == json.loads(_VIDEO_GOLDEN_PATH.read_text()), (
            "GigaOmni video output drifted from the golden file. "
            "If this is intentional, regenerate with GIGAOMNI_UPDATE_GOLDENS=1."
        )

    @pytest.mark.parametrize("disable_radix_cache", [True, False], ids=["no_radix", "radix"])
    def test_concurrent_batch_matches_sequential(
        self, gigaomni_checkpoint, video_requests, batch_requests, disable_radix_cache
    ):
        # three videos, two of them the same, prefilled together with an image and a text
        requests = [video_requests[0], batch_requests[0], video_requests[2], batch_requests[1], video_requests[1]]
        with _engine(
            gigaomni_checkpoint,
            max_running_requests=len(requests),
            prefill_max_requests=len(requests),
            disable_radix_cache=disable_radix_cache,
        ) as llm:
            sequential = []
            for request in requests:
                sequential.append(_generate_one(llm, request))
                if not disable_radix_cache:
                    llm.flush_cache()

            concurrent = _generate_concurrent(llm, requests)

        assert _texts(requests, concurrent) == _texts(requests, sequential)

    def test_cache_hit_preserves_output(self, gigaomni_checkpoint, gigaomni_video_tokens, video_requests):
        # the clip with its soundtrack
        describe, question = video_requests[2:]
        with _engine(gigaomni_checkpoint, disable_radix_cache=False) as llm:
            warm = _generate_one(llm, describe)
            repeat = _generate_one(llm, describe)
            # a new question on the same video reuses the cached video
            cached = _generate_one(llm, question)
            llm.flush_cache()
            cold = _generate_one(llm, question)

        assert repeat["text"] == warm["text"]
        assert cached["text"] == cold["text"]
        video_tokens = gigaomni_video_tokens[describe.video_data[0]]
        assert _cached_tokens(cached) > video_tokens, (
            f"the video was not reused from the cache: cached={_cached_tokens(cached)}"
        )

    def test_chunked_prefill_matches_unchunked(self, gigaomni_checkpoint, video_requests):
        # the clip with its soundtrack
        request = video_requests[3]
        with _engine(gigaomni_checkpoint) as llm:
            reference = _generate_one(llm, request)
        assert reference["meta_info"]["prompt_tokens"] > 2 * _VIDEO_CHUNKED_PREFILL_SIZE, "video too short"

        with _engine(gigaomni_checkpoint, chunked_prefill_size=_VIDEO_CHUNKED_PREFILL_SIZE) as llm:
            chunked = _generate_one(llm, request)

        assert chunked["text"] == reference["text"], (
            f"chunked {chunked['text']!r} != reference {reference['text']!r}"
        )

    def test_image_and_video_in_one_request(
        self, gigaomni_checkpoint, gigaomni_video_tokens, image_and_video_requests
    ):
        still, giraffes = image_and_video_requests
        with _engine(gigaomni_checkpoint, disable_radix_cache=False) as llm:
            _warm = _generate_one(llm, still)
            # the video comes from the cache, the image after it is embedded anew
            cached = _generate_one(llm, giraffes)
            llm.flush_cache()
            cold = [_generate_one(llm, request) for request in image_and_video_requests]

        with _engine(gigaomni_checkpoint, chunked_prefill_size=_VIDEO_CHUNKED_PREFILL_SIZE) as llm:
            chunked = [_generate_one(llm, request) for request in image_and_video_requests]

        assert _cached_tokens(cached) > gigaomni_video_tokens[giraffes.video_data[0]], (
            f"the video was not reused from the cache: cached={_cached_tokens(cached)}"
        )
        assert cached["text"] == cold[1]["text"]
        assert _texts(image_and_video_requests, chunked) == _texts(image_and_video_requests, cold)
