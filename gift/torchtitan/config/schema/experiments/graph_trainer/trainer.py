from dataclasses import field
from typing import ClassVar

from torchtitan.config.configurable import config
from torchtitan.config.schema.experiments.graph_trainer.configs import (
    GraphTrainerCompileConfig,
)
from torchtitan.config.schema.datasets.streaming.text.dataloader import (
    StreamingTextDataLoaderConfig,
)
from torchtitan.config.schema.trainer import TrainerConfig


@config
class GraphTrainerConfig(TrainerConfig):
    _owner_spec: ClassVar[str] = (
        "torchtitan.experiments.graph_trainer.trainer:GraphTrainer"
    )

    # pyrefly: ignore [bad-override]
    compile: GraphTrainerCompileConfig = field(
        default_factory=GraphTrainerCompileConfig
    )

    def __post_init__(self):
        TrainerConfig.__post_init__(self)
        if (
            isinstance(self.dataloader, StreamingTextDataLoaderConfig)
            and self.dataloader.sft_mode
            and self.compile.enable
            and self.compile.mode == "aot_fx_trace"
        ):
            raise ValueError("SFT mode does not support aot_fx_trace")
