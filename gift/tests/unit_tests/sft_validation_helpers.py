"""Current Validator construction with in-memory SFT batches."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from torchtitan.models.common.attention import AttentionMaskKind, MaskType
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.validate import Validator
from torchtitan.config import ParallelismConfig
from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    StreamingTextDataLoaderConfig,
)
from torchtitan.config.schema.datasets.streaming.text.configs import (
    StreamingTextDatasetConfig,
)


def _validator(batches, *, sft_mode=True):
    """Exercise the real constructor; only the data source stays in memory."""
    validator = Validator(
        Validator.Config(
            steps=len(batches),
            dataloader=StreamingTextDataLoaderConfig(
                sft_mode=sft_mode,
                dataset=StreamingTextDatasetConfig(shuffle=False),
            ),
        ),
        parallelism=ParallelismConfig(),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=None,
        parallel_dims=SimpleNamespace(
            pp_enabled=False,
            cp_enabled=False,
            dp_enabled=False,
            dp_cp_enabled=False,
            get_mesh=lambda name: SimpleNamespace(
                get_group=lambda: torch.distributed.group.WORLD
            ),
            get_optional_mesh=lambda name: None,
        ),
        loss_fn=CrossEntropyLoss.Config().build(),
        validation_context=nullcontext,
        metrics_processor=SimpleNamespace(log_validation=Mock()),
        seq_len=batches[0][1].shape[1],
        local_batch_size=batches[0][1].shape[0],
    )
    validator._validation_dataloader = batches
    return validator


class _Model(torch.nn.Module):
    """Return supplied logits while retaining a parameter for device ownership."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self._num_mtp_heads = 0
        self._needs_token_labels_mask = False
        self.attention_config = SimpleNamespace(
            mask_type=MaskType.CAUSAL, attention_mask_kind=AttentionMaskKind.NONE
        )

    def forward(self, inputs, **kwargs):
        return inputs + self.anchor * 0
