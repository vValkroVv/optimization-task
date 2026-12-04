"""CPU tests for GigaOmni video serving.

A video's soundtrack rides on the video item and lands in its own
``modality_inputs["video_audio"]`` bundle, which is the input name a
checkpoint-module model's second conformer route reads. These tests pin that
routing, the soundtrack gate, the file handoff to the checkpoint's video
processor, the reduced placeholder count, the per-request video embedding and
the renewal of a broken worker pool. No GPU, no weights.
"""

import asyncio
import base64
import itertools
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.models.gigaomni import GigaOmniForCausalLM
from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.srt.multimodal.processors.gigaomni import GigaOmniMultiModalProcessor
from sglang.srt.utils.common import VideoData

pytestmark = pytest.mark.unit

IMAGE_TOKEN_ID = 128004
VIDEO_IMAGE_TOKEN_ID = 128005
AUDIO_TOKEN_ID = 128006
VIDEO_AUDIO_TOKEN_ID = 128007
VIDEO_AUDIO_KEY = GigaOmniForCausalLM.VIDEO_AUDIO_KEY

_hashes = itertools.count(1)


def _processor(**attrs):
    """A processor without its `__init__`: no checkpoint, no executors."""
    processor = GigaOmniMultiModalProcessor.__new__(GigaOmniMultiModalProcessor)
    processor.__dict__.update(attrs)

    return processor


def _model(**attrs):
    """A model without its `__init__`: no checkpoint modules, no weights."""
    model = GigaOmniForCausalLM.__new__(GigaOmniForCausalLM)
    torch.nn.Module.__init__(model)

    for name, value in attrs.items():
        setattr(model, name, value)

    return model


def _modality(placeholder_token_id):
    return {
        "name": "AudioModality",
        "modality_output": {
            "type": "adapter_outputs",
            "name": "audio_linear_adapter.video_audio",
            "key": "audio_embeds",
            "placeholder_token_id": placeholder_token_id,
        },
    }


def _soundtrack(num_rows=70, lengths=(40, 30), fill=0.0):
    return {
        "spectrograms": torch.full((num_rows, 64), fill, dtype=torch.float32),
        "spectrogram_lengths": torch.tensor(lengths, dtype=torch.long),
        "processor_fallback_count": 0,
    }


def _item(modality, offsets):
    item = MultimodalDataItem(
        modality=modality,
        # A distinct hash per item, so two items never share a pad value and a
        # test cannot pass by comparing a value to itself.
        hash=next(_hashes),
        feature={"spectrograms": torch.zeros(1, 64, dtype=torch.float32)},
        offsets=offsets,
    )
    item.set_pad_value()

    return item


class TestDecodesSoundtracks:
    """Soundtracks are decoded only when a model modality fills their slots."""

    @staticmethod
    def _decodes(modalities, processor_token_id=VIDEO_AUDIO_TOKEN_ID, processors=None):
        if processors is None:
            processors = {
                "video": SimpleNamespace(video_audio_token_id=processor_token_id)
            }

        processor = _processor(
            hf_config=SimpleNamespace(modalities=modalities),
            processors=processors,
        )

        return processor._decodes_soundtracks()

    def test_model_without_the_route_does_not(self):
        assert self._decodes([_modality(AUDIO_TOKEN_ID)]) is False

    def test_model_with_the_route_does(self):
        modalities = [_modality(AUDIO_TOKEN_ID), _modality(VIDEO_AUDIO_TOKEN_ID)]

        assert self._decodes(modalities) is True

    def test_processor_id_no_modality_fills_does_not(self):
        # 128008 is the llm-foundry processor class default
        modalities = [_modality(VIDEO_AUDIO_TOKEN_ID)]

        assert self._decodes(modalities, processor_token_id=128008) is False

    def test_checkpoint_without_a_video_processor_does_not(self):
        assert self._decodes([_modality(VIDEO_AUDIO_TOKEN_ID)], processors={}) is False

    def test_builtin_config_without_modalities_does_not(self):
        processor = _processor(
            hf_config=SimpleNamespace(),
            processors={"video": SimpleNamespace(video_audio_token_id=VIDEO_AUDIO_TOKEN_ID)},
        )

        assert processor._decodes_soundtracks() is False


class TestLoadSingleItem:
    """`load_mm_data` keeps videos as local paths and loads everything else as before."""

    @staticmethod
    def _load_video(data):
        return GigaOmniMultiModalProcessor._load_single_item(data, Modality.VIDEO)

    def test_a_local_path_is_passed_through(self, tmp_path):
        video = tmp_path / "a.mp4"
        video.write_bytes(b"x")

        assert self._load_video(str(video)) == str(video)

    def test_video_data_is_unwrapped(self, tmp_path):
        video = tmp_path / "a.mp4"
        video.write_bytes(b"x")

        assert self._load_video(VideoData(str(video), preprocess_kwargs={"fps": 1})) == str(video)

    @pytest.mark.parametrize(
        "data",
        [
            "/no/such/video.mp4",
            "https://example.com/a.mp4",
            "data:video/mp4;base64," + base64.b64encode(b"video").decode(),
            b"video",
        ],
    )
    def test_anything_but_a_local_file_fails_loudly(self, data):
        with pytest.raises(AssertionError, match="local file path"):
            self._load_video(data)

    def test_other_modalities_use_the_base_loader(self, monkeypatch):
        monkeypatch.setattr(
            BaseMultimodalProcessor,
            "_load_single_item",
            classmethod(lambda cls, data, modality, *args, **kwargs: ("base", data)),
        )

        assert GigaOmniMultiModalProcessor._load_single_item("x", Modality.IMAGE) == ("base", "x")


class TestBuildFilesForProcessor:
    """What the checkpoint's processors are handed."""

    @staticmethod
    def _build(modality_str, base_output, video_with_audio=None):
        if video_with_audio is None:
            video_with_audio = [True] * len(base_output.videos)

        return _processor()._build_files_for_processor(modality_str, base_output, video_with_audio)

    def test_video_files_ask_for_the_soundtrack_by_type(self):
        base_output = SimpleNamespace(images=[], videos=["/a.mp4"], audios=[])

        files = self._build("video", base_output)

        assert len(files) == 1
        assert files[0]["type"] == VIDEO_AUDIO_KEY
        assert files[0]["path"] == "/a.mp4"
        assert "content" not in files[0]

    def test_video_without_its_soundtrack_stays_frames_only(self):
        base_output = SimpleNamespace(images=[], videos=["/a.mp4", "/b.mp4"], audios=[])

        files = self._build("video", base_output, [False, True])

        assert [f["type"] for f in files] == ["video", VIDEO_AUDIO_KEY]

    def test_image_files_still_carry_their_content(self):
        image = object()
        base_output = SimpleNamespace(images=[image], videos=[], audios=[])

        files = self._build("image", base_output)

        assert files[0]["type"] == "image"
        assert files[0]["content"] is image
        assert "path" not in files[0]

    def test_every_video_of_the_request_gets_a_file(self):
        base_output = SimpleNamespace(images=[], videos=["/a.mp4", "/b.mp4"], audios=[])

        files = self._build("video", base_output)

        assert [f["path"] for f in files] == ["/a.mp4", "/b.mp4"]
        assert files[0]["id"] != files[1]["id"]


class TestVideoItem:
    """The video item `process_mm_data_async` hands the scheduler."""

    # two frames of 2 image tokens, each followed by a soundtrack slot
    INPUT_IDS = torch.tensor(
        [1, *([VIDEO_IMAGE_TOKEN_ID] * 2 + [VIDEO_AUDIO_TOKEN_ID]) * 2, 2]
    )

    @classmethod
    def _video_item(cls, soundtrack=None):
        async def load_mm_data(**kwargs):
            return SimpleNamespace(images=[], videos=["/a.mp4"], audios=[], input_text="")

        output = {
            "video": {
                "pixel_values": torch.zeros(2, 3),
                "num_crops_per_frame": torch.tensor([1]),
                "processor_fallback_count": 0,
            }
        }

        if soundtrack is not None:
            output[VIDEO_AUDIO_KEY] = soundtrack

        processed = Future()
        processed.set_result((cls.INPUT_IDS, {"video": output}))
        processor = _processor(
            cpu_executor=SimpleNamespace(submit=lambda *args: processed),
            load_mm_data=load_mm_data,
            mm_tokens=SimpleNamespace(
                get_token_id_by_modality={Modality.VIDEO: VIDEO_IMAGE_TOKEN_ID}.get,
                image_token_id=None,
                video_token_id=VIDEO_IMAGE_TOKEN_ID,
                audio_token_id=None,
            ),
            processors={},
            server_args=SimpleNamespace(model_path="model"),
            _tokenize_input=lambda text: cls.INPUT_IDS,
            _take_video_audio_placeholders=lambda input_ids: (input_ids, [soundtrack is not None]),
        )

        (item,) = asyncio.run(processor.process_mm_data_async([], [], "", SimpleNamespace())).mm_items

        return item

    def test_the_soundtrack_rides_on_the_video_item(self):
        soundtrack = _soundtrack()

        item = self._video_item(soundtrack)

        assert item.modality is Modality.VIDEO
        assert item.model_specific_data[VIDEO_AUDIO_KEY] is soundtrack
        assert "processor_fallback_count" not in soundtrack
        assert set(item.feature) == {"pixel_values", "num_crops_per_frame"}

    def test_the_item_carries_the_prompt(self):
        data = self._video_item().model_specific_data

        assert data[GigaOmniForCausalLM.INPUT_IDS_KEY] is self.INPUT_IDS
        assert data[GigaOmniForCausalLM.VIDEO_START_KEY] == 1
        assert data[VIDEO_AUDIO_KEY] is None

    def test_different_soundtracks_hash_differently(self):
        # the frames are the same: only the soundtrack tells the radix cache apart
        first = self._video_item(_soundtrack(fill=0.0))
        second = self._video_item(_soundtrack(fill=1.0))

        assert first.hash != second.hash


class TestTakeVideoAudioPlaceholders:
    """The chat template's soundtrack token picks which videos are heard."""

    @staticmethod
    def _take(input_ids, processors=None, decodes_soundtracks=True):
        if processors is None:
            processors = {
                "video": SimpleNamespace(
                    video_image_token_id=VIDEO_IMAGE_TOKEN_ID,
                    video_audio_token_id=VIDEO_AUDIO_TOKEN_ID,
                )
            }
        processor = _processor(processors=processors, decodes_soundtracks=decodes_soundtracks)

        return processor._take_video_audio_placeholders(torch.tensor(input_ids))

    def test_model_without_the_route_drops_the_token_and_hears_nothing(self):
        # the template still writes the soundtrack token; left in, it would be a text token
        input_ids, with_audio = self._take(
            [1, VIDEO_IMAGE_TOKEN_ID, VIDEO_AUDIO_TOKEN_ID, 2], decodes_soundtracks=False
        )

        assert input_ids.tolist() == [1, VIDEO_IMAGE_TOKEN_ID, 2]
        assert with_audio == [False]

    def test_soundtrack_token_marks_the_video_and_is_dropped(self):
        input_ids, with_audio = self._take(
            [1, VIDEO_IMAGE_TOKEN_ID, VIDEO_AUDIO_TOKEN_ID, 2]
        )

        assert input_ids.tolist() == [1, VIDEO_IMAGE_TOKEN_ID, 2]
        assert with_audio == [True]

    def test_bare_video_token_is_frames_only(self):
        input_ids, with_audio = self._take([1, VIDEO_IMAGE_TOKEN_ID, 2])

        assert input_ids.tolist() == [1, VIDEO_IMAGE_TOKEN_ID, 2]
        assert with_audio == [False]

    def test_each_video_gets_its_own_flag(self):
        input_ids, with_audio = self._take(
            [VIDEO_IMAGE_TOKEN_ID, 3, VIDEO_IMAGE_TOKEN_ID, VIDEO_AUDIO_TOKEN_ID]
        )

        assert input_ids.tolist() == [VIDEO_IMAGE_TOKEN_ID, 3, VIDEO_IMAGE_TOKEN_ID]
        assert with_audio == [False, True]

    def test_checkpoint_without_a_video_processor_is_a_no_op(self):
        input_ids, with_audio = self._take([1, 2], processors={})

        assert input_ids.tolist() == [1, 2]
        assert with_audio == []


class TestCheckVideoReductionBudget:
    """A reducing model is served only by a video processor that writes its kept placeholders."""

    REDUCING = [{"use_video_tokens_reduction": True, "video_tokens_reduction_params": {"avg_tokens_per_frame": 77}}]

    @staticmethod
    def _check(processors, adapters=REDUCING):
        processor = _processor(hf_config=SimpleNamespace(adapters=adapters), processors=processors)
        processor._check_video_reduction_budget()

    def test_processor_with_the_model_budget_is_served(self):
        self._check({"video": SimpleNamespace(avg_tokens_per_frame=77)})

    # the bundled processor of exports before llm-foundry c886500ec has no budget; a hand-set one may differ
    @pytest.mark.parametrize(
        "video_processor",
        [SimpleNamespace(), SimpleNamespace(avg_tokens_per_frame=None), SimpleNamespace(avg_tokens_per_frame=64)],
    )
    def test_processor_with_another_budget_is_refused(self, video_processor):
        with pytest.raises(ValueError, match="Re-export the checkpoint with llm-foundry c886500ec or later"):
            self._check({"video": video_processor})

    def test_model_without_reduction_takes_any_processor(self):
        self._check({"video": SimpleNamespace()}, adapters=[{"use_video_tokens_reduction": False}])

    def test_checkpoint_without_a_video_processor_is_served(self):
        self._check({"image": SimpleNamespace()})


class TestDeadWorker:
    """A dead `cpu_executor` worker fails its requests, not every later one."""

    def _image_processor(self, submit):
        async def load_mm_data(**kwargs):
            return SimpleNamespace(images=["image.png"], videos=[], audios=[], input_text="")

        return _processor(
            cpu_executor=SimpleNamespace(submit=submit, _max_workers=2),
            load_mm_data=load_mm_data,
            mm_tokens=None,
            processors={"image": None},
            server_args=SimpleNamespace(model_path="model"),
            _tokenize_input=lambda text: torch.tensor([1]),
            _take_video_audio_placeholders=lambda input_ids: (input_ids, []),
            _build_files_for_processor=lambda *args: [],
        )

    def _process(self, processor):
        with pytest.raises(BrokenProcessPool):
            asyncio.run(processor.process_mm_data_async([], [], "", SimpleNamespace()))

    def test_the_next_request_gets_a_fresh_pool(self):
        def submit(*args):
            raise BrokenProcessPool("a worker died")

        processor = self._image_processor(submit)
        self._process(processor)

        assert isinstance(processor.cpu_executor, ProcessPoolExecutor)
        assert processor.cpu_executor._max_workers == 2
        processor.cpu_executor.shutdown()

    def test_a_pool_renewed_by_another_request_is_kept(self):
        renewed = object()

        def submit(*args):
            processor.cpu_executor = renewed
            raise BrokenProcessPool("a worker died")

        processor = self._image_processor(submit)
        self._process(processor)

        assert processor.cpu_executor is renewed


class TestNativeSessions:
    """A request with media in a native session fails before it reaches the scheduler."""

    def test_a_session_request_with_media_is_refused(self):
        async def load_mm_data(**kwargs):
            raise AssertionError("loaded the media of a refused request")

        processor = _processor(load_mm_data=load_mm_data)
        request = SimpleNamespace(session_params={"id": "session"})

        with pytest.raises(ValueError, match="native sessions"):
            asyncio.run(processor.process_mm_data_async(["image.png"], [], "", request))


class _EchoLanguageModel:
    """Returns the input embeddings it is handed; text token `t` embeds to `-t`."""

    def __init__(self, vocab_size=10, hidden=2):
        self.embeddings = torch.nn.Embedding(vocab_size, hidden)
        self.embeddings.weight.data = -torch.arange(vocab_size, dtype=torch.float32)[:, None].repeat(1, hidden)

    def get_input_embeddings(self):
        return self.embeddings

    def __call__(self, input_embeds, **kwargs):
        return input_embeds


class TestVideoRequestEmbeds:
    """A video request takes its prompt rows from its own pass, run once and sliced to each extend window."""

    # text, the video (frames, soundtrack) at 1-4, text
    PROMPT = [1, *[VIDEO_IMAGE_TOKEN_ID] * 3, VIDEO_AUDIO_TOKEN_ID, 2]
    PROMPT_LEN = len(PROMPT)
    TEXT_ID = 3

    @pytest.fixture(autouse=True)
    def _no_graph_capture(self, monkeypatch):
        # the forward's capture check needs a CUDA device
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    @classmethod
    def _video_request(cls, input_ids=PROMPT):
        item = MultimodalDataItem(
            modality=Modality.VIDEO,
            hash=next(_hashes),
            feature={},
            model_specific_data={
                GigaOmniForCausalLM.INPUT_IDS_KEY: torch.tensor(input_ids),
                GigaOmniForCausalLM.VIDEO_START_KEY: 1,
            },
            offsets=[(1, 4)],
        )

        return MultimodalInputs(mm_items=[item])

    @classmethod
    def _forward(cls, mm_inputs, prefix_lens, extend_lens):
        calls = []

        def embed_video_prompt(mm_input):
            calls.append(mm_input)
            num_input_ids = mm_input.mm_items[0].model_specific_data[GigaOmniForCausalLM.INPUT_IDS_KEY].numel()
            # prompt row i embeds to 1000 + i
            return 1000 + torch.arange(num_input_ids, dtype=torch.float32)[:, None].repeat(1, 2)

        model = _model(
            language_model=_EchoLanguageModel(),
            modalities=[
                SimpleNamespace(config=SimpleNamespace(modality_output={"placeholder_token_id": token_id}))
                for token_id in (IMAGE_TOKEN_ID, VIDEO_IMAGE_TOKEN_ID, VIDEO_AUDIO_TOKEN_ID)
            ],
            _embed_video_prompt=embed_video_prompt,
        )
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: False),
            contains_mm_inputs=lambda: True,
            mm_inputs=mm_inputs,
            extend_prefix_lens_cpu=prefix_lens,
            extend_seq_lens_cpu=extend_lens,
        )
        input_ids = torch.full((sum(extend_lens),), cls.TEXT_ID)

        embeds = model.forward(input_ids, None, forward_batch)

        return embeds[:, 0].tolist(), len(calls)

    def test_window_inside_the_prompt_copies_its_rows(self):
        rows, _ = self._forward([self._video_request()], [2], [3])

        assert rows == [1002, 1003, 1004]

    def test_retracted_request_keeps_its_output_as_text(self):
        # a retracted request re-prefills its prompt and the output it had generated
        rows, _ = self._forward([self._video_request()], [4], [4])

        assert rows == [1004, 1005, -self.TEXT_ID, -self.TEXT_ID]

    @pytest.mark.parametrize("split", [3, 4, 5])
    def test_chunks_of_one_request_encode_once(self, split):
        # the media span is 1-4: the rows are kept while a later window still reaches
        # it and freed right after the window that embeds position 4
        mm_input = self._video_request()
        data = mm_input.mm_items[0].model_specific_data

        first, first_calls = self._forward([mm_input], [0], [split])
        kept = GigaOmniForCausalLM.PROMPT_EMBEDS_KEY in data
        second, second_calls = self._forward([mm_input], [split], [self.PROMPT_LEN - split])

        # position 5 is text: copied with the media rows, embedded as text past them
        assert first + second == [*range(1000, 1005), 1005 if split < 5 else -self.TEXT_ID]
        assert first_calls + second_calls == 1
        assert kept == (split <= 4)
        assert GigaOmniForCausalLM.PROMPT_EMBEDS_KEY not in data

    @pytest.mark.parametrize(
        "prefix_len",
        [0, 5, 7],
        # the first chunk of a long text in front of the video; a new question after a
        # video whose prompt prefix is in the radix cache; a decode step mixed into a
        # prefill batch (`--enable-mixed-chunk`)
        ids=["text_before_the_video", "question_after_a_cached_video", "mixed_in_decode"],
    )
    def test_windows_outside_the_media_skip_the_encoders(self, prefix_len):
        rows, calls = self._forward([self._video_request()], [prefix_len], [1])

        assert (rows, calls) == ([-self.TEXT_ID], 0)

    def test_an_image_after_the_video_takes_the_video_pass_rows(self):
        # `_embed_non_video_requests` embeds none of a video request's media, so a
        # window past the video that reaches the image runs the video pass
        mm_input = self._video_request([*self.PROMPT, IMAGE_TOKEN_ID, 2])
        mm_input.mm_items.append(_item(Modality.IMAGE, [(6, 6)]))

        rows, calls = self._forward([mm_input], [5], [2])

        assert (rows, calls) == ([1005, 1006], 1)

    def test_videos_and_text_in_one_prefill_are_embedded_apart(self):
        # `_collate_modality_input` takes one video per batch, so videos never reach it
        rows, calls = self._forward(
            [None, self._video_request(), self._video_request()], [0, 0, 3], [2, 6, 2]
        )

        assert rows == [-self.TEXT_ID, -self.TEXT_ID, *range(1000, 1006), 1003, 1004]
        assert calls == 2

    def test_a_video_in_a_later_session_turn_fails_loudly(self):
        # `adjust_mm_offsets` shifts a later turn's items by the session prefix
        mm_input = self._video_request()
        mm_input.mm_items[0].offsets = [(11, 14)]

        with pytest.raises(AssertionError, match="native sessions"):
            self._forward([mm_input], [0], [self.PROMPT_LEN])

    def test_media_after_the_video_in_a_session_fails_loudly(self):
        mm_input = self._video_request()
        mm_input.mm_items.append(_item(Modality.IMAGE, [(20, 23)]))

        with pytest.raises(AssertionError, match="native sessions"):
            self._forward([mm_input], [self.PROMPT_LEN], [30])


class TestEmbedVideoPrompt:
    """A video request's own data flow pass: its bundles and its prompt ids."""

    @staticmethod
    def _embed(feature, soundtrack=None, num_kept=9):
        video = MultimodalDataItem(
            modality=Modality.VIDEO,
            hash=next(_hashes),
            feature=feature,
            offsets=[(1, 4)],
            model_specific_data={
                VIDEO_AUDIO_KEY: soundtrack,
                GigaOmniForCausalLM.INPUT_IDS_KEY: torch.arange(9),
            },
        )
        seen = {}

        def run_data_flow(modality_inputs, text_inputs):
            seen.update(modality_inputs=modality_inputs, input_ids=text_inputs["input_ids"])
            # a reducing adapter reorders the ids and keeps their length
            outputs = {"input_ids": torch.arange(num_kept), "inputs_embeds": torch.zeros(num_kept, 2)}

            return SimpleNamespace(get=lambda type, name, key: outputs[key])

        model = _model(language_model=_EchoLanguageModel(), modalities=[], _run_data_flow=run_data_flow)
        model._embed_video_prompt(MultimodalInputs(mm_items=[video, _item(Modality.IMAGE, [(7, 8)])]))

        return seen

    def test_frames_and_soundtrack_reach_their_routes(self):
        soundtrack = _soundtrack()

        seen = self._embed({"pixel_values": torch.zeros(2, 3), "num_crops_per_frame": 1}, soundtrack)

        bundles = seen["modality_inputs"]
        assert set(bundles) == {"video", "image", VIDEO_AUDIO_KEY}
        assert bundles[VIDEO_AUDIO_KEY]["spectrograms"] is soundtrack["spectrograms"]
        # the reduction calls `.item()` on it
        assert bundles["video"]["num_crops_per_frame"].shape == (1,)
        assert seen["input_ids"].tolist() == [list(range(9))]

    def test_export_without_a_crop_count_keeps_its_bundle(self):
        seen = self._embed({"pixel_values": torch.zeros(2, 3), "frames_lengths": [256, 256]})

        bundles = seen["modality_inputs"]
        assert set(bundles) == {"video", "image"}
        assert "num_crops_per_frame" not in bundles["video"]
        assert bundles["video"]["frames_lengths"] == [256, 256]

    def test_a_reduction_that_changes_the_length_fails_loudly(self):
        # a processor that passes the budget check but keeps another count than the adapter
        with pytest.raises(AssertionError, match="kept 6 positions, the processor scheduled 9"):
            self._embed({"pixel_values": torch.zeros(2, 3), "num_crops_per_frame": 1}, num_kept=6)
