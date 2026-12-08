from dataclasses import field
from typing import ClassVar

from torchtitan.config.configs import (
    ActivationCheckpointConfig,
    CommConfig,
    DebugConfig,
    ParallelismConfig,
    TrainingConfig,
)
from torchtitan.config.configurable import config, Configurable
from torchtitan.config.schema.components.checkpoint import CheckpointManagerConfig
from torchtitan.config.schema.components.lr_scheduler import LRSchedulersContainerConfig
from torchtitan.config.schema.components.optimizer import OptimizersContainerConfig
from torchtitan.config.schema.experiments.rl.loss import RLLossConfig
from torchtitan.config.validation import Issue


@config
class PolicyTrainerConfig(Configurable.Config):
    """PolicyTrainer configuration for optimizer, training, and parallelism."""

    _owner_spec: ClassVar[str] = (
        "torchtitan.experiments.rl.actors.trainer:PolicyTrainer"
    )

    optimizer: OptimizersContainerConfig = field(
        default_factory=OptimizersContainerConfig
    )
    lr_scheduler: LRSchedulersContainerConfig = field(
        default_factory=LRSchedulersContainerConfig
    )
    training: TrainingConfig = field(default_factory=TrainingConfig)
    parallelism: ParallelismConfig = field(default_factory=ParallelismConfig)
    comm: CommConfig = field(default_factory=CommConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    loss: RLLossConfig
    compute_entropy: bool = False
    """Log the mean policy entropy over response tokens as actor/entropy."""
    ac_config: ActivationCheckpointConfig = field(
        default_factory=lambda: ActivationCheckpointConfig(mode="none")
    )
    checkpoint: CheckpointManagerConfig = field(default_factory=CheckpointManagerConfig)
    dump_folder: str = ""
    """Folder for AC debug dumps when using memory_budget mode."""

    def __post_init__(self) -> None:
        if (
            self.parallelism.context_parallel.degree > 1
            and self.parallelism.context_parallel.attention_mode in ("a2a", "a2a_ag")
        ):
            raise ValueError(
                "PolicyTrainer does not support a2a CP: its RL batch/loss path "
                "does not use the shared context-parallel input preparation"
            )

    def validate_model(self, model_config) -> list[Issue]:
        from torchtitan.config.schema.models.common.decoder_blocks.decoder import (
            DecoderConfig,
        )

        if self.parallelism.context_parallel.degree == 1:
            return []
        if isinstance(model_config, DecoderConfig):
            return [
                Issue(
                    path="parallelism.context_parallel.degree",
                    message="PolicyTrainer CP does not use the flattened Decoder batch "
                    "layout and document metadata",
                )
            ]
        if getattr(model_config, "num_mtp", 0):
            return [
                Issue(
                    path="model.mtp",
                    message="PolicyTrainer CP does not support MTP lookahead; its RL "
                    "batch/loss path does not use shared decoder batch preparation",
                )
            ]
        return []
