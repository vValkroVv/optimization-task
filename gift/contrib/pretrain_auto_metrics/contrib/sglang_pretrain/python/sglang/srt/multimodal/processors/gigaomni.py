from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import uuid
import torch

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from transformers import AutoProcessor
from typing import Any, Dict, List, Optional, Tuple

from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.models.gigaomni import GigaOmniForCausalLM
from sglang.srt.managers.mm_utils import hash_feature
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.utils.common import VideoData


class GigaOmniMultiModalProcessor(BaseMultimodalProcessor):
    models = [GigaOmniForCausalLM]
    gpu_image_decode = False

    # Checkpoint processors by model path; the forked `cpu_executor` workers inherit them.
    _ckpt_processors: Dict[str, Dict[str, Any]] = {}

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)

        self.processors = self._load_processors()
        self._ckpt_processors[self.server_args.model_path] = self.processors
        # any checkpoint processor carries the tokenizer, fall back to the model one
        self.tokenizer = next(
            (p.tokenizer for p in self.processors.values() if hasattr(p, "tokenizer")),
            self._processor.tokenizer,
        )

        self.mm_tokens = MultimodalSpecialTokens(
            image_token_id=self.processors["image"].image_token_id if "image" in self.processors else None,
            video_token_id=self.processors["video"].video_image_token_id if "video" in self.processors else None,
            audio_token_id=self.processors["audio"].audio_token_id if "audio" in self.processors else None,
        ).build(self)

        self.decodes_soundtracks = self._decodes_soundtracks()
        self._check_video_reduction_budget()

    def _check_video_reduction_budget(self) -> None:
        """Refuses a video processor that lays videos out for another reduction budget.

        The model's token reduction keeps the placeholders the video processor
        writes for `avg_tokens_per_frame` and only reorders them, so the
        prompt already has its final length.

        Raises:
            ValueError: The model reduces video tokens and the video processor
                has another budget or none: the export writes every frame
                whole (llm-foundry before c886500ec).
        """
        budget = next(
            (
                adapter["video_tokens_reduction_params"]["avg_tokens_per_frame"]
                for adapter in getattr(self.hf_config, "adapters", None) or []
                if adapter.get("use_video_tokens_reduction")
            ),
            None,
        )

        if budget is None or "video" not in self.processors:
            return

        processor_budget = getattr(self.processors["video"], "avg_tokens_per_frame", None)

        if processor_budget != budget:
            raise ValueError(
                f"The model keeps {budget} video tokens per frame, the video processor lays videos out "
                f"for {processor_budget}. Re-export the checkpoint with llm-foundry c886500ec or later, "
                f"with avg_tokens_per_frame {budget} in the video processor config."
            )

    def _decodes_soundtracks(self) -> bool:
        """Whether a model modality fills the soundtrack slots of the checkpoint's video processor.

        Returns:
            `False` without a modality for the processor's soundtrack placeholder
            id: the processor would write slots that stay empty.
        """
        token_id = getattr(self.processors.get("video"), "video_audio_token_id", None)
        placeholder_ids = {
            modality["modality_output"]["placeholder_token_id"]
            for modality in getattr(self.hf_config, "modalities", [])
        }

        return token_id in placeholder_ids

    @classmethod
    def _load_single_item(cls, data, modality: Modality, *args, **kwargs):
        """Loads one item for `load_mm_data`; a video must be a local file path.

        The checkpoint's video processor reads the file itself (fps sampling,
        timestamps, soundtrack), so no sglang decoder is opened for it.

        Args:
            data: The item: a video path, alone or in `VideoData`, or an image
                or audio input.
            modality: Modality of the item.
            *args: Passed to the base loader.
            **kwargs: Passed to the base loader.

        Returns:
            The video path, or the loaded image or audio.
        """
        if modality != Modality.VIDEO:
            return super()._load_single_item(data, modality, *args, **kwargs)

        path = data.url if isinstance(data, VideoData) else data
        assert isinstance(path, str) and os.path.isfile(path), (
            f"GigaOmni takes a video as a local file path, got {str(path)[:100]!r}"
        )

        return path

    @classmethod
    def _run_ckpt_processors(
        cls,
        model_path: str,
        input_ids: torch.Tensor,
        files_by_modality: Dict[str, List[Dict[str, Any]]],
    ) -> Tuple[torch.Tensor, Dict[str, Dict[str, Any]]]:
        """Runs the checkpoint processors in a `cpu_executor` worker.

        Their video and soundtrack decoding holds the GIL (per-frame pyav
        loops), so requests decode concurrently only in separate processes.

        Args:
            model_path: Key of the processors in `_ckpt_processors`.
            input_ids: Prompt ids with one placeholder per file.
            files_by_modality: Files for each processor, by modality name.

        Returns:
            The ids with every placeholder expanded, and the output of each
            processor that had files, by modality name.
        """
        # one worker per CPU already, torch's thread per core would oversubscribe them
        torch.set_num_threads(1)
        outputs = {}

        for modality_str, processor in cls._ckpt_processors[model_path].items():
            files = files_by_modality.get(modality_str)

            if not files:
                continue

            outputs[modality_str] = processor(files=files, input_ids=input_ids)
            input_ids = outputs[modality_str]["text"]["input_ids"]

        return input_ids, outputs

    async def process_mm_data_async(
        self,
        image_data,
        audio_data,
        input_text,
        request_obj,
        **kwargs,
    ) -> Optional[MultimodalProcessorOutput]:
        # a session turn moves the media past the prompt the model embeds a video request from
        if getattr(request_obj, "session_params", None):
            raise ValueError(
                "GigaOmni does not support native sessions (/open_session) for requests with media: "
                "send the whole dialog without session_params"
            )

        base_output = await self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            video_data=getattr(request_obj, "video_data", None),
            audio_data=audio_data,
            multimodal_tokens=self.mm_tokens,
            audio_sample_rate=getattr(self.processors.get("audio"), "sample_rate", None),
        )

        if not base_output.images and not base_output.videos and not base_output.audios:
            return None

        input_ids = self._tokenize_input(base_output.input_text)
        input_ids, video_with_audio = self._take_video_audio_placeholders(input_ids)

        files_by_modality = {
            modality_str: self._build_files_for_processor(modality_str, base_output, video_with_audio)
            for modality_str in self.processors
        }
        executor = self.cpu_executor

        try:
            input_ids, outputs = await asyncio.get_running_loop().run_in_executor(
                executor,
                self._run_ckpt_processors,
                self.server_args.model_path,
                input_ids,
                files_by_modality,
            )
        except BrokenProcessPool:
            # a dead worker (OOM kill, decoder crash) breaks the pool for good: its
            # requests fail, the next ones get a fresh pool
            if self.cpu_executor is executor:
                self.cpu_executor = ProcessPoolExecutor(
                    mp_context=mp.get_context("fork"), max_workers=executor._max_workers
                )

            raise

        # offsets must be computed on final input_ids, later processors shift positions
        items = []

        for modality_str, output in outputs.items():
            modality = Modality.from_str(modality_str)
            # the video processor writes a `video_audio` file's soundtrack as a second bundle
            soundtrack = output.get(GigaOmniForCausalLM.VIDEO_AUDIO_KEY)
            item = self._build_item(input_ids, modality, output[modality_str], soundtrack)

            if modality == Modality.VIDEO:
                # the model embeds a video request on its own, from these ids
                item.model_specific_data = {
                    GigaOmniForCausalLM.VIDEO_AUDIO_KEY: soundtrack,
                    GigaOmniForCausalLM.INPUT_IDS_KEY: input_ids,
                    GigaOmniForCausalLM.VIDEO_START_KEY: item.offsets[0][0],
                }

            items.append(item)

        return MultimodalProcessorOutput(
            mm_items=items,
            input_ids=input_ids.tolist(),
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            audio_token_id=self.mm_tokens.audio_token_id,
        )

    def _load_processors(self):
        processors = {}

        assert self.server_args.trust_remote_code, "Gigaomni processors require --trust-remote-code"
        processors_dir = Path(self.server_args.model_path) / "processors"
        assert processors_dir.exists(), f"Processors directory {processors_dir} does not exist."

        for processor_dir in processors_dir.iterdir():
            if not processor_dir.is_dir():
                continue

            processor = AutoProcessor.from_pretrained(
                processor_dir, trust_remote_code=self.server_args.trust_remote_code
            )
            assert hasattr(processor, "data_modality"), f"Processor {processor_dir} has no data_modality attribute."
            processors[processor.data_modality.value] = processor

        return processors

    def _tokenize_input(self, input_text) -> list[int]:
        if isinstance(input_text, str):
            return self._processor.tokenizer(input_text, return_tensors="pt", add_special_tokens=False)[
                "input_ids"
            ].flatten()
        return torch.as_tensor(input_text).flatten()

    @classmethod
    def _get_content_for_modality(cls, modality_str: str, base_output: BaseMultiModalProcessorOutput) -> Any:
        if modality_str == "image":
            return base_output.images
        elif modality_str == "audio":
            return base_output.audios
        else:
            raise ValueError(f"Modality `{modality_str}` is not supported right now. Please add support for it in `_get_content_for_modality`.")

    @classmethod
    def _generate_file_id(cls, modality_str: str, index: int) -> str:
        file_id_namespace = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")
        return str(uuid.uuid5(file_id_namespace, f"{modality_str}_{index}"))

    def _take_video_audio_placeholders(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, List[bool]]:
        """Finds which videos the prompt asks to hear and drops their soundtrack token.

        The chat template writes `[video_image_token][video_audio_token]` for a
        video with its soundtrack and the first token alone otherwise. The
        checkpoint's video processor expands the first one into the frame and
        soundtrack layout, so the second one is dropped here.

        Args:
            input_ids: Tokenized prompt.

        Returns:
            The ids without soundtrack tokens, and for each video whether its
            soundtrack is decoded: the prompt asks for it and a model modality
            fills it.
        """
        video_processor = self.processors.get("video")

        if video_processor is None:
            return input_ids, []

        # the processor's own id: a model without the route still drops the token
        audio_token_id = getattr(video_processor, "video_audio_token_id", None)
        positions = (input_ids == video_processor.video_image_token_id).nonzero(as_tuple=True)[0]
        with_audio = [
            self.decodes_soundtracks
            and position + 1 < len(input_ids)
            and int(input_ids[position + 1]) == audio_token_id
            for position in positions.tolist()
        ]

        if audio_token_id is not None:
            input_ids = input_ids[input_ids != audio_token_id]

        return input_ids, with_audio

    def _build_files_for_processor(
        self,
        modality_str: str,
        base_output: BaseMultiModalProcessorOutput,
        video_with_audio: List[bool],
    ) -> List[Dict[str, Any]]:
        """Builds the `files` argument of a checkpoint processor.

        Args:
            modality_str: Modality of the processor.
            base_output: Output of `load_mm_data`; its videos are paths.
            video_with_audio: For each video, whether its soundtrack is decoded.

        Returns:
            One file dict per item: videos by path, images and audio by content.
        """
        if modality_str == "video":
            # `video_audio` makes the checkpoint's processor decode the soundtrack
            files = [
                {"type": GigaOmniForCausalLM.VIDEO_AUDIO_KEY if with_audio else "video", "path": path}
                for path, with_audio in zip(base_output.videos, video_with_audio)
            ]
        else:
            files = [
                {"type": modality_str, "content": content}
                for content in self._get_content_for_modality(modality_str, base_output)
            ]

        return [
            {"id": self._generate_file_id(modality_str, idx), "name": "file", "embed": True, **file}
            for idx, file in enumerate(files)
        ]

    def _build_item(
        self,
        input_ids: torch.Tensor,
        modality: Modality,
        bundle: Dict[str, Any],
        soundtrack: Optional[Dict[str, Any]] = None,
    ) -> MultimodalDataItem:
        """Builds the item of one checkpoint processor bundle.

        Args:
            input_ids: Ids sglang schedules.
            modality: Modality of the item.
            bundle: The processor's output for this item.
            soundtrack: The soundtrack bundle of a video, hashed with its frames.

        Returns:
            The item, with offsets of its placeholder runs.
        """
        bundle.pop("processor_fallback_count", None)

        if soundtrack is not None:
            soundtrack.pop("processor_fallback_count", None)

        return MultimodalDataItem(
            modality=modality,
            hash=self._hash_processor_output({**bundle, **(soundtrack or {})}),
            feature=bundle,
            offsets=self.get_mm_items_offset(
                input_ids=input_ids, mm_token_id=self.mm_tokens.get_token_id_by_modality(modality)
            ),
        )

    def _hash_processor_output(self, processor_output: Dict[str, Any]) -> str:
        combined_tensor = torch.tensor([], device="cpu", dtype=torch.float32)
        for _, value in processor_output.items():
            if isinstance(value, torch.Tensor):
                combined_tensor = torch.cat([combined_tensor, value.flatten().to(device="cpu", dtype=torch.float32)])
        return hash_feature(combined_tensor)
