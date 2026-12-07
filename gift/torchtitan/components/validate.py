# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any, TypeAlias

import torch
import torch.nn as nn
from torch.distributed.pipelining.schedules import _PipelineSchedule

from torchtitan.config.schema.components.validate import (
    BaseValidatorConfig,
    ValidatorConfig,
)
from torchtitan.components.dataloader import (
    BaseDataLoader,
    build_replicated_dataloader,
)
from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.loss import BaseLoss, ChunkedCELoss, MSELoss
from torchtitan.components.batch import (
    prepare_decoder_batch,
    prepare_pipeline_inputs,
    split_pipeline_batch,
)
from torchtitan.components.sft_state import preserve_sft_validation_state
from torchtitan.models.common.decoder_blocks import Decoder
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.config import Configurable, ParallelismConfig
from torchtitan.distributed import ParallelDims, utils as dist_utils
from torchtitan.distributed.data_world import DataWorld
from torchtitan.observability import structured_logger as sl
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.tools import utils
from torchtitan.tools.logging import logger

ValidationContext: TypeAlias = Callable[[], AbstractContextManager[None]]


def validate_sft_pipeline_batch(
    labels: torch.Tensor,
    fields: dict[str, Any],
    *,
    local_batch_size: int,
    seq_len: int,
    role: str,
) -> None:
    """Check metadata after callback/input preparation without device-value reads."""
    expected = (local_batch_size, seq_len)
    for name, value in (("labels", labels), *fields.items()):
        if value is not None and tuple(value.shape) != expected:
            raise ValueError(
                f"SFT pipeline {role} requires fixed full batch shape {expected}; "
                f"{name} has shape {tuple(value.shape)}. Dynamic widths and partial "
                "batches (including callback truncation) are unsupported."
            )


class BaseValidator(Configurable):
    Config: TypeAlias = BaseValidatorConfig

    def __init__(
        self,
        config: Config,
        **kwargs,
    ):
        self.config = config

    def validate(self, model_parts: list[nn.Module], step: int) -> None:
        raise NotImplementedError("validate method not implemented")

    def should_validate(self, step: int) -> bool:
        return step == 1 or step % self.config.freq == 0


class Validator(BaseValidator):
    """
    Simple validator focused on correctness and integration.

    Args:
        config: Validator.Config configuration
        parallelism: ParallelismConfig configuration
        dp_world_size: Data parallel world size
        dp_rank: Data parallel rank
        tokenizer: Tokenizer
        parallel_dims: Parallel dimensions
        loss_fn: Loss function to use for validation
        validation_context: Context manager for validation
        metrics_processor: Metrics processor
        pp_schedule: Pipeline schedule (optional)
        pp_has_first_stage: Whether this rank has the first PP stage (optional)
        pp_has_last_stage: Whether this rank has the last PP stage (optional)
    """

    # pyrefly: ignore [bad-override]
    Config: TypeAlias = ValidatorConfig

    # TODO: improve the constructor signature
    def __init__(
        self,
        config: Config,
        *,
        parallelism: ParallelismConfig,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        parallel_dims: ParallelDims,
        loss_fn: ChunkedCELoss,
        validation_context: ValidationContext,
        metrics_processor: MetricsProcessor,
        seq_len: int,
        local_batch_size: int,
        pp_schedule: _PipelineSchedule | None = None,
        pp_has_first_stage: bool | None = None,
        pp_has_last_stage: bool | None = None,
        aux_loss: AuxLossTracker | None = None,
        **kwargs,
    ):
        super().__init__(config=config)
        self.aux_loss = aux_loss
        self.parallelism = parallelism
        self.tokenizer = tokenizer
        self.parallel_dims = parallel_dims
        self.loss_fn = loss_fn
        self._batch_pad_token_id = config.dataloader.pad_token_id
        self._builtin_loss = loss_fn if isinstance(loss_fn, BaseLoss) else None
        self.dl_config = config.dataloader._copy(infinite=config.steps != -1)
        self.dp_world_size = dp_world_size
        self.dp_rank = dp_rank
        self.seq_len = seq_len
        self.local_batch_size = local_batch_size
        self.validation_context = validation_context
        self.metrics_processor = metrics_processor
        self.pp_schedule = pp_schedule
        self.pp_has_first_stage = pp_has_first_stage
        self.pp_has_last_stage = pp_has_last_stage
        self._validation_dataloader: BaseDataLoader | None = None
        self._reuse_validation_dataloader = self.dl_config.supports_reiteration
        if self._reuse_validation_dataloader:
            self.dl_config.validate_for_validation_loop()

        if config.steps == -1:
            logger.warning(
                "Setting validation steps to -1 might cause hangs because of "
                "unequal sample counts across ranks when dataset is exhausted."
            )

    def post_dataloading_process(
        self,
        input_dict: dict[str, torch.Tensor],
        labels: torch.Tensor,
        model_parts: list[nn.Module],
    ) -> tuple[
        torch.Tensor | None, torch.Tensor, dict[str, torch.Tensor], dict[str, Any]
    ]:
        """
        Post-processing hook after data loading and before model forward pass.

        This method processes the raw data from the dataloader and prepares it for
        the model's forward pass. It separates the main input tensor from auxiliary
        inputs and constructs additional keyword arguments (e.g., attention masks).

        Args:
            input_dict: Dictionary containing tensors from dataloader
                Has an "input" key except on PP ranks without first
                stage. May contain auxiliary inputs (e.g. position ids)
            labels: Target labels for the batch.
            model_parts: List of model parts for accessing model methods.

        Returns:
            A tuple of (inputs, labels, extra_inputs, extra_kwargs) where:
                - inputs: Main input tensor, or None when the batch has no
                  "input" (PP non-owner).
                - labels: Target labels (potentially modified by CP sharding).
                - extra_inputs: Dict of auxiliary input tensors (all keys except
                    "input" from input_dict). These are passed to the model forward
                    but are NOT forwarded across pipeline parallel stages.
                - extra_kwargs: Dict of additional keyword arguments for model forward.
                    These ARE forwarded across pipeline parallel stages. Contains
                    attention_masks if flex attention is enabled.

        Note:
            The distinction between extra_inputs and extra_kwargs is important for
            pipeline parallelism: extra_kwargs are forwarded to all pipeline stages,
            while extra_inputs are only available to the first stage.
        """
        if isinstance(self.loss_fn, MSELoss) and not isinstance(
            model_parts[0], Decoder
        ):
            if self.parallel_dims.cp_enabled or self.parallel_dims.pp_enabled:
                raise ValueError("Non-decoder MSE validation requires CP=1 and PP=1")
            return input_dict["input"], labels, {}, {}
        return prepare_decoder_batch(
            input_dict,
            labels,
            model_parts,
            parallel_dims=self.parallel_dims,
            parallelism=self.parallelism,
            needs_hidden_z_weights=(
                self.aux_loss is not None and self.aux_loss.needs_hidden_z_weights
            ),
            needs_final_hidden_z_weights=(
                self.aux_loss is not None and self.aux_loss.needs_final_hidden_z_weights
            ),
            needs_cp_full_token_mask=(
                self.aux_loss is not None and self.aux_loss.needs_cp_full_token_mask
            ),
            sft_mode=self.dl_config.sft_mode,
            pad_token_id=self._batch_pad_token_id,
        )

    @sl.log_trace_span("eval")
    @torch.no_grad()
    def validate(
        self,
        model_parts: list[nn.Module],
        step: int,
    ) -> None:
        guard = (
            preserve_sft_validation_state(
                model_parts,
                self.loss_fn,
                aux_loss=self.aux_loss,
                validator=self,
            )
            if self._builtin_loss is not None and self.dl_config.sft_mode
            else nullcontext()
        )
        with guard:
            self._validate(model_parts, step)

    def _validate(self, model_parts: list[nn.Module], step: int) -> None:
        sl.add_step_tag("eval")
        # Set model to eval mode
        for model in model_parts:
            model.eval()

        parallel_dims = self.parallel_dims

        if self.aux_loss is None and any(
            "final_hidden_z_loss" in getattr(module, "_aux_loss_kinds", ())
            for part in model_parts
            for module in part.modules()
        ):
            self.aux_loss = AuxLossTracker(
                model_parts,
                parallel_dims=parallel_dims,
                device=next(model_parts[0].parameters()).device,
                loss_fn=self.loss_fn,
            )

        accumulated_losses = []
        accumulated_samples = []
        mse_validation = isinstance(self.loss_fn, MSELoss)
        sft_mode = self.dl_config.sft_mode
        device_type = utils.device_type
        num_steps = 0

        # rebuilding a streaming dataset every cycle leaks its shm registration
        validation_dataloader = self._validation_dataloader
        if validation_dataloader is None:
            dataloader_kwargs = {
                "tokenizer": self.tokenizer,
                "seq_len": self.seq_len,
                "local_batch_size": self.local_batch_size,
            }
            if self.dl_config.use_data_world:
                dataloader_kwargs["data_world"] = DataWorld.from_parallel_dims(
                    parallel_dims, role="validation"
                )
            else:
                dataloader_kwargs.update(
                    dp_world_size=self.dp_world_size, dp_rank=self.dp_rank
                )
            # input is consumed only by first PP stage on owner rank
            validation_dataloader = build_replicated_dataloader(
                self.dl_config,
                lambda: self.dl_config.build(**dataloader_kwargs),
                parallel_dims=parallel_dims,
                device=torch.device(device_type),
                owner_only_keys=("input",),
                host_keys=("positions", "token_mask")
                if isinstance(model_parts[0], Decoder)
                else (),
            )
            if self._reuse_validation_dataloader:
                self._validation_dataloader = validation_dataloader

        for input_dict, labels in validation_dataloader:
            # pyrefly: ignore [missing-attribute, unsupported-operation]
            if self.config.steps != -1 and num_steps >= self.config.steps:
                break

            for k, v in input_dict.items():
                if isinstance(v, torch.Tensor) and (
                    k not in ("positions", "token_mask")
                    or not isinstance(model_parts[0], Decoder)
                ):
                    input_dict[k] = v.to(device_type)
            labels = labels.to(device_type)
            self.loss_fn.execution_scale = 1.0
            if self.aux_loss is not None:
                self.aux_loss.set_execution_scale(1.0)

            if not mse_validation:
                num_samples = torch.tensor(
                    labels.shape[0], dtype=torch.int64, device=labels.device
                )
                if parallel_dims.dp_enabled:
                    torch.distributed.all_reduce(
                        num_samples,
                        group=parallel_dims.get_mesh("batch").get_group(),
                    )
                accumulated_samples.append(num_samples)

            if sft_mode and parallel_dims.pp_enabled:
                validate_sft_pipeline_batch(
                    labels,
                    {
                        name: input_dict.get(name)
                        for name in ("input", "positions", "token_mask")
                    },
                    local_batch_size=self.local_batch_size,
                    seq_len=self.seq_len,
                    role="validation",
                )
            batches = (
                split_pipeline_batch(
                    input_dict,
                    labels,
                    batch_size=self.local_batch_size,
                    num_microbatches=self.pp_schedule._n_microbatches,
                )
                if parallel_dims.pp_enabled
                else [(input_dict, labels)]
            )
            prepared = [
                self.post_dataloading_process(data, target, model_parts)
                for data, target in batches
            ]
            if mse_validation:
                # Count the actual local loss targets after CP sharding.
                local_elements = sum(target.numel() for _, target, _, _ in prepared)
                accumulated_samples.append(
                    torch.tensor(
                        local_elements, dtype=torch.int64, device=labels.device
                    )
                )
            inputs, labels, extra_inputs, extra_kwargs = prepared[0]
            loss_metadata = (
                BatchMetadata() if mse_validation else extra_kwargs["batch_metadata"]
            )
            targets_prepared = [target for _, target, _, _ in prepared]
            targets = targets_prepared[0]

            if parallel_dims.pp_enabled:
                assert self.pp_schedule is not None
                assert self.pp_has_first_stage is not None
                assert self.pp_has_last_stage is not None
                # Pipeline Parallel forward inside eval() call
                with self.validation_context():
                    targets = targets_prepared
                    targets, losses = (
                        (targets, []) if self.pp_has_last_stage else (None, None)
                    )
                    arg_mbs, kwarg_mbs = prepare_pipeline_inputs(
                        prepared, has_first_stage=self.pp_has_first_stage
                    )
                    self.pp_schedule.eval(
                        arg_mbs=arg_mbs,
                        kwarg_mbs=kwarg_mbs,
                        target_mbs=targets,
                        losses=losses,
                        return_outputs=False,
                    )

                # accumulate losses across pipeline microbatches
                # TODO: PP+FSDP unexpectedly puts the loss back to the CPU
                if self.pp_has_last_stage:
                    assert losses is not None
                    # Each scheduled invocation returns a local row mean.
                    if mse_validation:
                        loss_sum = torch.sum(torch.stack(losses)).to(device_type)
                    else:
                        row_counts = [target.shape[0] for _, target in batches]
                        loss_sum = (
                            torch.stack(
                                [
                                    value * rows
                                    for value, rows in zip(
                                        losses, row_counts, strict=True
                                    )
                                ]
                            )
                            .sum()
                            .to(device_type)
                        )
                else:
                    loss_sum = torch.tensor([-1.0], device=device_type)
            else:
                with self.validation_context():
                    assert len(model_parts) == 1
                    predictions = model_parts[0](inputs, **extra_inputs, **extra_kwargs)
                    loss_sum = self.loss_fn(
                        predictions,
                        targets,
                        batch_metadata=loss_metadata,
                    )

            if not parallel_dims.pp_enabled and not mse_validation:
                num_rows = (
                    loss_metadata.sequence_shape[0]
                    if loss_metadata.sequence_shape is not None
                    else labels.shape[0]
                )
                loss_sum = loss_sum * num_rows
            accumulated_losses.append(loss_sum.detach())
            num_steps += 1

        # Language losses pool original rows; MSE pools actual target elements.
        # Training gradients average microbatch means with equal outer weights.
        if not accumulated_losses:
            raise ValueError("Validation dataloader produced no batches")
        loss = torch.sum(torch.stack(accumulated_losses))
        if mse_validation:
            elements = torch.stack(accumulated_samples).sum()
            if parallel_dims.dp_cp_enabled:
                group = parallel_dims.get_mesh("loss").get_group()
                torch.distributed.all_reduce(loss, group=group)
                torch.distributed.all_reduce(elements, group=group)
            # Retain exact int64 counts through reduction and use fp64 division
            # so counts beyond fp32's exact integer range are not rounded.
            global_avg_loss = (loss.double() / elements).item()
        else:
            loss /= torch.stack(accumulated_samples).sum().clamp_min(1)
            if parallel_dims.dp_cp_enabled:
                global_avg_loss = dist_utils.dist_sum(
                    loss, parallel_dims.get_optional_mesh("loss")
                )
            else:
                global_avg_loss = float(loss.item())

        self.metrics_processor.log_validation(loss=global_avg_loss, step=step)

        # Set model back to train mode
        for model in model_parts:
            model.train()
