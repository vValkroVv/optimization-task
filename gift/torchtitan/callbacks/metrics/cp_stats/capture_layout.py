"""Map captured CP shards to their original batch and sequence dimensions."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from torchtitan.callbacks.metrics.order_histogram import (
    build_order_histogram,
    PreparedOrder,
    sequence_histogram_stats,
)
from torchtitan.callbacks.metrics.cp_stats.stat_shards import cp_stat_reduction
from torchtitan.callbacks.metrics.reducers import ParallelReducer
from torchtitan.callbacks.metrics.sample import CPShard, Sample
from torchtitan.callbacks.metrics.stat_ops import _broadcast_token_mask
from torchtitan.config.schema.callbacks.metrics.sample import (
    MetricConfig,
    ReduceOp,
    StatOpConfig,
)
from torchtitan.protocols.batch import (
    BatchMetadata,
    SequenceChunk,
    SequenceShard,
    current_microbatch_metadata,
    current_sequence_chunk,
)


@dataclass(slots=True)
class CPCapture:
    """A hook capture with explicit CP placement and sequence geometry."""

    placement: CPShard
    name: str
    reducer: ParallelReducer
    logical_weight: int | None
    sequence_layout: SequenceShard | SequenceChunk | None = None
    empty_tokens: bool = False
    _source_value: torch.Tensor | None = field(default=None, repr=False, compare=False)
    _source_metrics: Sequence[MetricConfig] = field(
        default=(), repr=False, compare=False
    )
    _absolute_source: torch.Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _sequence_results: dict[
        tuple[bool, StatOpConfig, int, torch.Tensor | None], torch.Tensor
    ] = field(default_factory=dict, init=False, repr=False, compare=False)
    _full_source: torch.Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _order_histograms: dict[
        tuple[bool, tuple[torch.Tensor, int] | None],
        PreparedOrder,
    ] = field(default_factory=dict, init=False, repr=False, compare=False)
    _masked_source: tuple[torch.Tensor, "CPCapture"] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @classmethod
    def from_sample(
        cls, sample: Sample, value: torch.Tensor, *, reducer: ParallelReducer
    ) -> "tuple[torch.Tensor, CPCapture | None]":
        """Prepare an explicitly CP-sharded local tensor for capture."""
        placement = sample.cp_shard
        if placement is None or sample.replica_group is not None:
            return value, None
        if isinstance(value, reducer.sharded_tensor_types):
            return value, None
        if reducer.parallel_dims.get_optional_mesh("cp") is None:
            return value, None
        if placement.dim < 0:
            dim = value.ndim + placement.dim
            if dim < 0:
                raise ValueError(f"Invalid CP shard dimension for {sample.name!r}")
            placement = replace(placement, dim=dim)
        sequence_layout: SequenceShard | SequenceChunk | None = sample.cp_sequence_shard
        if sample.cp_sequence_shard is not None:
            value = value.narrow(
                placement.dim, 0, sample.cp_sequence_shard.valid_length
            )
        elif placement.batch_dim is not None:
            value, placement, sequence_layout = trim_cp_capture(
                value,
                current_microbatch_metadata(),
                chunk=current_sequence_chunk(),
                placement=placement,
            )
        shape = placement.logical_shape
        return value, cls(
            placement=placement,
            name=sample.name,
            reducer=reducer,
            logical_weight=math.prod(shape) if shape is not None else None,
            sequence_layout=sequence_layout,
            _source_value=value if len(sample.metrics) > 1 else None,
            _source_metrics=sample.metrics,
        )

    @property
    def sequence_shard(self) -> SequenceShard | None:
        layout = self.sequence_layout
        return layout if isinstance(layout, SequenceShard) else None

    def logical_numel(
        self, placement: CPShard, *, local_value: torch.Tensor | None = None
    ) -> int:
        if placement is self.placement and self.logical_weight is not None:
            return self.logical_weight
        shape = placement.logical_shape
        if shape is None:
            if local_value is not None:
                count = local_value.new_tensor(local_value.numel(), dtype=torch.int64)
                return int(self.reduce_cp(count, ReduceOp.sum).item())
            raise ValueError(f"CP capture {self.name!r} requires a logical shape")
        return math.prod(shape)

    def materialize(
        self,
        value: torch.Tensor,
        placement: CPShard,
        *,
        allow_flat: bool = False,
    ) -> torch.Tensor:
        """Restore a logical tensor for read-only use by a metric plan."""
        shard_dim = placement.dim
        token_shard = self.sequence_shard
        flat_only = token_shard is None and (
            isinstance(self.sequence_layout, SequenceChunk)
            or shard_dim >= value.ndim
            or any(size == 0 for d, size in enumerate(value.shape) if d != shard_dim)
        )
        if flat_only and not allow_flat:
            raise ValueError(
                "Cannot restore a logical tensor without its CP shard layout"
            )
        # All metrics of a sample share this capture. Intermediate results own
        # their materializations, even when they retain the source placement.
        share_source = value is self._source_value and placement == self.placement
        if share_source and self._full_source is not None:
            return self._full_source

        cp_mesh = self.reducer.parallel_dims.get_mesh("cp")
        if flat_only:
            full_value = _gather_cp_values(value, cp_mesh=cp_mesh)
        elif token_shard is not None:
            batch_dim, shape = placement.batch_dim, placement.logical_shape
            assert batch_dim is not None and shape is not None
            token_dims = (batch_dim, shard_dim)
            sequence_shape = (shape[batch_dim], shape[shard_dim])
            tokens = value.movedim(token_dims, (0, 1)).squeeze(0)
            features = tokens.shape[1:]
            elements_per_token = math.prod(features)
            full = _gather_cp_values(
                tokens,
                cp_mesh=cp_mesh,
                shard_numel=token_shard.length * elements_per_token,
            )
            logical_numel = math.prod(sequence_shape) * elements_per_token
            full_value = (
                full[:logical_numel]
                .reshape(*sequence_shape, *features)
                .movedim((0, 1), token_dims)
            )
        else:
            shards = value.movedim(shard_dim, 0)
            full_value = (
                _gather_cp_values(shards, cp_mesh=cp_mesh)
                .reshape(-1, *shards.shape[1:])
                .movedim(0, shard_dim)
            )

        if share_source:
            self._full_source = full_value
        return full_value

    def absolute_values(
        self, value: torch.Tensor, metric: MetricConfig
    ) -> torch.Tensor:
        if value is self._source_value and metric.effective_plan().order_uses_abs:
            if self._absolute_source is not None:
                return self._absolute_source
            if any(
                other is not metric and other.effective_plan().order_uses_abs
                for other in self._source_metrics
            ):
                self._absolute_source = value.abs()
                return self._absolute_source
        return value.abs()

    def order_histogram(
        self,
        value: torch.Tensor,
        placement: CPShard,
        *,
        token_mask: torch.Tensor | None = None,
        token_batch_dim: int | None = None,
    ) -> PreparedOrder:
        absolute = value is self._absolute_source
        share_source = placement == self.placement and (
            value is self._source_value or absolute
        )
        mask_key = None
        if token_mask is not None:
            assert token_batch_dim is not None
            mask_key = (token_mask, token_batch_dim)
        key = (absolute, mask_key)
        if share_source and key in self._order_histograms:
            return self._order_histograms[key]
        histogram = build_order_histogram(
            value,
            group=self.reducer.parallel_dims.get_mesh("cp").get_group(),
            token_mask=_broadcast_token_mask(*mask_key, value.ndim)
            if mask_key is not None
            else None,
        )
        if share_source:
            self._order_histograms[key] = histogram
        return histogram

    def sequence_histogram(
        self,
        value: torch.Tensor,
        placement: CPShard,
        stat: StatOpConfig,
        dim: int,
        *,
        token_mask: torch.Tensor | None,
        token_batch_dim: int | None,
    ) -> torch.Tensor:
        shard = self.sequence_shard
        batch_dim, shape = placement.batch_dim, placement.logical_shape
        if shard is not None and dim != placement.dim:
            raise ValueError(
                "The named sequence axis must match the packed CP sequence dimension"
            )
        if (
            shard is None
            and batch_dim is not None
            and shape is not None
            and value.size(batch_dim) != shape[batch_dim]
        ):
            raise ValueError(
                "A packed CP capture requires row offsets for a sequence histogram"
            )
        absolute = value is self._absolute_source
        share = placement == self.placement and (
            value is self._source_value or absolute
        )
        key = (absolute, stat, dim, token_mask)
        if share and key in self._sequence_results:
            return self._sequence_results[key]
        stats = (stat,)
        if share:
            compatible = {stat: None}
            for metric in self._source_metrics:
                plan = metric.effective_plan()
                op = plan.order_stat
                if (
                    op is not None
                    and plan.order_uses_abs == absolute
                    and op.dim == stat.dim
                ):
                    compatible[op] = None
            stats = tuple(compatible)
        mask = None
        if token_mask is not None:
            assert token_batch_dim is not None
            mask = _broadcast_token_mask(
                token_mask, token_batch_dim, value.ndim
            ).expand_as(value)
        geometry = cp_stat_reduction(
            value,
            dim,
            placement=placement,
            sequence_shard=shard,
            all_reduce=self.reduce_cp,
        )
        masks = (
            mask.split([row.size(dim) for row in geometry.rows], dim=dim)
            if mask is not None
            else (None,) * len(geometry.rows)
        )
        parts = [
            sequence_histogram_stats(
                row,
                dim,
                stats,
                token_mask=row_mask,
                group=self.reducer.parallel_dims.get_mesh("cp").get_group()
                if geometry.all_reduce is not None
                else None,
            )
            for row, row_mask in zip(geometry.rows, masks, strict=True)
        ]
        # The packed shard may span several logical batch rows. Their feature
        # results are small enough to retain after each histogram tile is freed.
        outputs = [
            pieces[0]
            if geometry.alignment is None
            else geometry.alignment.merge(pieces, ReduceOp.sum)
            for pieces in zip(*parts, strict=True)
        ]
        if share:
            self._sequence_results.update(
                ((absolute, op, dim, token_mask), out)
                for op, out in zip(stats, outputs, strict=True)
            )
        return outputs[0]

    def masked_values(
        self, value: torch.Tensor, mask: torch.Tensor, *, numel: int
    ) -> tuple[torch.Tensor, "CPCapture"]:
        share_source = value is self._source_value
        if share_source and self._masked_source is not None:
            return self._masked_source
        values = value.masked_select(mask)
        capture = replace(
            self,
            placement=CPShard(0, logical_shape=(numel,)),
            logical_weight=numel,
            sequence_layout=None,
            _source_value=values if share_source else None,
        )
        if share_source:
            self._masked_source = values, capture
        return values, capture

    def reduce_cp(self, part: torch.Tensor, op: ReduceOp) -> torch.Tensor:
        return self.reducer.reduce_over_groups(part, ("cp",), op)


def _gather_cp_values(
    value: torch.Tensor, *, cp_mesh: DeviceMesh, shard_numel: int | None = None
) -> torch.Tensor:
    """Gather flat shards in rank order. A supplied shard width retains padding."""
    group = cp_mesh.get_group()
    lengths = None
    if shard_numel is None:
        sizes = value.new_empty(cp_mesh.size(), dtype=torch.int64)
        dist.all_gather_into_tensor(
            sizes, sizes.new_tensor([value.numel()]), group=group
        )
        lengths = sizes.tolist()
        shard_numel = max(lengths)
    flat = value.reshape(-1).contiguous()
    if shard_numel == 0:
        return flat
    if flat.numel() < shard_numel:
        flat = torch.nn.functional.pad(flat, (0, shard_numel - flat.numel()))
    gathered = flat.new_empty(cp_mesh.size() * shard_numel)
    dist.all_gather_into_tensor(gathered, flat, group=group)
    if lengths is None or sum(lengths) == gathered.numel():
        return gathered
    return torch.cat(
        [
            row[:n]
            for row, n in zip(gathered.view(-1, shard_numel), lengths, strict=True)
        ]
    )


def trim_cp_capture(
    value: torch.Tensor,
    metadata: BatchMetadata | None,
    *,
    chunk: SequenceChunk | None = None,
    placement: CPShard = CPShard(1, batch_dim=0),
) -> tuple[torch.Tensor, CPShard, SequenceShard | SequenceChunk | None]:
    """Remove CP padding and resolve the capture's logical size and layout."""
    batch_dim, sequence_dim = placement.batch_dim, placement.dim
    if (
        metadata is None
        or metadata.sequence_shape is None
        or metadata.sequence_shard is None
        or batch_dim is None
        or max(batch_dim, sequence_dim) >= value.ndim
        or value.size(batch_dim) != 1
    ):
        return value, placement, chunk
    shape, shard = metadata.sequence_shape, metadata.sequence_shard
    start, end = chunk if chunk is not None else (0, shard.length)
    length = end - start
    if value.size(sequence_dim) != length:
        return value, placement, chunk
    valid = max(0, min(end, shard.valid_length) - start)
    value = value.narrow(sequence_dim, 0, valid)
    logical_shape = list(value.shape)
    layout: SequenceShard | SequenceChunk | None
    if length == shard.length:
        logical_shape[batch_dim], logical_shape[sequence_dim] = shape
        layout = shard
    else:
        # Each full shard contributes the chunk length, with a shorter tail.
        num_full_shards, tail_length = divmod(math.prod(shape), shard.length)
        tail_tokens = max(0, min(end, tail_length) - start)
        logical_shape[sequence_dim] = num_full_shards * length + tail_tokens
        layout = chunk

    return value, replace(placement, logical_shape=tuple(logical_shape)), layout
