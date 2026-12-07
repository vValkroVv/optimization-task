"""CP geometry at module boundaries."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from torch.distributed.tensor.placement_types import Replicate, Shard

from torchtitan.protocols.batch import BatchMetadata, SequenceShard

if TYPE_CHECKING:
    from torch import nn


CPPlacement = Replicate | Shard


@dataclass(frozen=True, slots=True)
class CPInputLookahead:
    """Positions of a token window, its local reference, and its separate tail."""

    window_slot: int
    reference_slot: int
    tail_slot: int


@dataclass(frozen=True, slots=True)
class CPModuleLayout:
    """Non-default activation layouts on the CP axis."""

    inputs: dict[int, Replicate | Shard] = field(default_factory=dict)
    outputs: dict[int, Replicate | Shard] = field(default_factory=dict)
    sum_inputs: tuple[int, ...] = ()
    input_lookahead: CPInputLookahead | None = None
    output_leading_axes: tuple[str, ...] = ()
    window_reference_kwarg: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CPProjectionLayout:
    """Placements on the CP axis of a flattened projection's four roles."""

    input: CPPlacement
    output: CPPlacement
    grad_input: CPPlacement
    grad_output: CPPlacement
    # This upstream transform reduces the logical input gradient in backward.
    grad_input_module: "nn.Module"


@dataclass(frozen=True, slots=True)
class CPTensorLayout:
    """Layout resolved for one invocation, including the valid flat token range."""

    placement: CPPlacement
    logical_shape: tuple[int, int, int]
    tokens: SequenceShard

    @classmethod
    def from_projection(
        cls,
        placement: CPPlacement,
        shape: tuple[int, ...],
        *,
        metadata: BatchMetadata | None,
        cp_degree: int,
    ) -> "CPTensorLayout":
        if (
            metadata is None
            or metadata.sequence_shape is None
            or metadata.sequence_shard is None
        ):
            raise ValueError(
                "A CP projection capture requires its forward token layout"
            )
        rows, width = metadata.sequence_shape
        shard = metadata.sequence_shard
        tokens = (
            shard
            if placement == Shard(1)
            else SequenceShard(0, shard.length * cp_degree, rows * width)
        )
        if len(shape) != 3 or shape[:2] != (1, tokens.length):
            raise ValueError(
                f"Expected a CP projection tensor [1, {tokens.length}, F], got {shape}"
            )
        features = shape[2] * cp_degree if placement == Shard(2) else shape[2]
        return cls(placement, (rows, width, features), tokens)
