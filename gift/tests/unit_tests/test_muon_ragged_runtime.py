"""Production ragged tensor storage with mocked process groups and CPU updates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Placement, Replicate, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor._ops._math_ops import _NormPartial

from torchtitan.components.muon import muon as runtime
from torchtitan.components.muon.contract import OptimPlan
from torchtitan.components.muon.muon import Muon
from torchtitan.components.muon.routing import (
    RankSlab,
    WaveTable,
    build_wave_tables,
    pieces_for_item,
)
from torchtitan.components.muon.schedule import (
    assign_residents,
    assign_waves,
    build_scheduled_items,
)
from torchtitan.components.muon.sharding import local_slab
from torchtitan.components.muon.storage import local_buffer
from torchtitan.distributed.gfsdp import RaggedShard, RaggedShardDTensor
from torchtitan.protocols.optim import (
    MatrixPieceSpec,
    MatrixSpec,
    MatrixSplitOptions,
    MatrixSplitSpec,
    OptimParamSpec,
)


def _mesh_at(ranks: torch.Tensor, coordinate: list[int]) -> MagicMock:
    mesh = MagicMock()
    mesh.mesh = ranks
    mesh.ndim = ranks.ndim
    mesh.shape = ranks.shape
    mesh.device_type = "cpu"
    mesh.get_coordinate.return_value = coordinate
    mesh._sym_get_coordinate.side_effect = lambda axis=None: (
        coordinate if axis is None else coordinate[axis]
    )
    mesh.size.side_effect = ranks.size
    return mesh


@pytest.mark.parametrize(
    ("dtype", "magnitude"),
    [(torch.float32, 1e30), (torch.bfloat16, 1e-30), (torch.float16, 1e-6)],
)
def test_ragged_router_projection_reduces_only_scalar_without_counting_replicas(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, magnitude: float
) -> None:
    full = (torch.arange(1, 13).reshape(3, 4) * magnitude).to(dtype)
    counts = (0, 5, 7)
    norm = torch.linalg.vector_norm(full, dtype=torch.float64)
    target_units = 1.5
    expected = (full.double() / norm * target_units * full.shape[0] ** 0.5).to(dtype)
    plan = OptimPlan(
        {"gate.weight": OptimParamSpec("gate.weight", "adam", router=True)},
        MatrixSplitOptions(),
        (),
        {"gate.weight": "gate.weight"},
        {"gate.weight": tuple(full.shape)},
    )
    reductions = []

    def scalar_full_tensor(value: DTensor, **kwargs: object) -> torch.Tensor:
        assert value.ndim == 0
        assert isinstance(value.placements[0], Replicate)
        partial = value.placements[1]
        assert isinstance(partial, _NormPartial) and partial.norm_type == 2
        reductions.append(value.to_local().clone())
        return norm.clone()

    monkeypatch.setattr(DTensor, "full_tensor", scalar_full_tensor)
    monkeypatch.setattr(
        RaggedShardDTensor,
        "full_tensor",
        lambda self: pytest.fail("Router weights gathered"),
    )
    for replica in range(2):
        projected = []
        for shard_rank, count in enumerate(counts):
            start = sum(counts[:shard_rank])
            local = full.flatten()[start : start + count].clone()
            mesh = _mesh_at(torch.arange(6).reshape(2, 3), [replica, shard_rank])
            spec = DTensorSpec(
                mesh,
                cast(
                    tuple[Placement, ...],
                    (Replicate(), RaggedShard(count, start, counts)),
                ),
                TensorMeta(full.shape, full.stride(), dtype),
            )
            parameter = RaggedShardDTensor.__new__(
                RaggedShardDTensor, local, spec, requires_grad=True
            )
            optimizer = Muon(
                [parameter],
                fqns=["gate.weight"],
                selection=plan,
                router_weight_norm_scale=target_units,
                route=False,
            )
            with torch.no_grad():
                optimizer._project_router_weights([0])
            expected_norm = torch.linalg.vector_norm(
                full.flatten()[start : start + count], dtype=torch.float64
            )
            torch.testing.assert_close(reductions[-1], expected_norm, rtol=0, atol=0)
            torch.testing.assert_close(
                local_buffer(parameter),
                expected.flatten()[start : start + count],
                rtol=0,
                atol=0,
            )
            projected.append(local_buffer(parameter))
        torch.testing.assert_close(
            torch.cat(projected).reshape(full.shape), expected, rtol=0, atol=0
        )
    assert len(reductions) == 6


def _ragged(
    local: torch.Tensor,
    shape: tuple[int, ...],
    mesh: DeviceMesh,
    start: int = 0,
    shard_numels: tuple[int, ...] | None = None,
    *,
    requires_grad: bool = False,
) -> RaggedShardDTensor:
    counts = shard_numels or (local.numel(),)
    stride = torch.empty(shape, device="meta").stride()
    spec = DTensorSpec(
        mesh,
        cast(tuple[Placement, ...], (RaggedShard(local.numel(), start, counts),)),
        TensorMeta(torch.Size(shape), stride, local.dtype),
    )
    return RaggedShardDTensor.__new__(
        RaggedShardDTensor, local, spec, requires_grad=requires_grad
    )


@pytest.mark.parametrize("start,stop", [(0, 3), (3, 9), (9, 12), (3, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ragged_adam_matches_local_adam_without_gather(
    monkeypatch: pytest.MonkeyPatch, start: int, stop: int, dtype: torch.dtype
) -> None:
    mesh = MagicMock()
    mesh.ndim = 1
    mesh.size.return_value = 3
    mesh.get_coordinate.return_value = [1]
    local = torch.arange(start, stop, dtype=torch.float32).to(dtype)
    counts = (start, stop - start, 12 - stop)
    param = _ragged(local.clone(), (12,), mesh, start, counts, requires_grad=True)
    reference = torch.nn.Parameter(local.float().clone())
    plain = torch.nn.Parameter(local.clone())
    plain_optimizer = Muon([plain], fqns=["bias"], route=False, betas=(0.9, 0.95))
    optimizer = Muon([param], fqns=["bias"], route=False, betas=(0.9, 0.95))
    expected = torch.optim.AdamW(
        [reference], lr=0.001, betas=(0.9, 0.95), weight_decay=0.1
    )
    monkeypatch.setattr(optimizer, "_check_distributed_module_plan", lambda: False)
    monkeypatch.setattr(
        RaggedShardDTensor, "full_tensor", lambda self: pytest.fail("Adam gathered")
    )
    for step in range(3):
        grad = (torch.arange(stop - start).float() + step + 1).to(dtype)
        param.grad = _ragged(grad, (12,), mesh, start, counts)
        reference.grad = grad.float()
        plain.grad = grad.clone()
        optimizer.step()
        plain_optimizer.step()
        expected.step()
        torch.testing.assert_close(local_buffer(param), plain, rtol=0, atol=0)
        # BF16 parameters round each update; compare the exact local formula instead.
        if dtype == torch.float32:
            torch.testing.assert_close(
                local_buffer(param), reference, rtol=1e-6, atol=1e-7
            )
    for key in ("exp_avg", "exp_avg_sq"):
        state = optimizer.state[param][key]
        assert isinstance(state, RaggedShardDTensor)
        assert state.dtype == torch.float32
        assert state._spec.tensor_meta is not None
        assert state._spec.tensor_meta.dtype == torch.float32
        assert state._spec.placements == param._spec.placements
        torch.testing.assert_close(local_buffer(state), expected.state[reference][key])


def _exchange(
    send: list[torch.Tensor],
    send_splits: Sequence[Sequence[int]],
    recv_splits: Sequence[Sequence[int]],
) -> list[torch.Tensor]:
    received = [torch.empty(sum(splits), dtype=send[0].dtype) for splits in recv_splits]
    for src in range(len(send)):
        for dst in range(len(send)):
            length = send_splits[src][dst]
            assert length == recv_splits[dst][src]
            source_offset = sum(send_splits[src][:dst])
            target_offset = sum(recv_splits[dst][:src])
            received[dst][target_offset : target_offset + length].copy_(
                send[src][source_offset : source_offset + length]
            )
    return received


@pytest.mark.parametrize("invalid", ["interval", "strided", "gradient"])
def test_invalid_ragged_layout_fails_before_updates(
    monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    mesh = MagicMock()
    mesh.ndim = 1
    mesh.size.return_value = 3
    mesh.get_coordinate.return_value = [1]
    local = torch.ones(12)[::2] if invalid == "strided" else torch.ones(6)
    param = _ragged(local, (12,), mesh, 3, (3, 6, 3), requires_grad=True)
    if invalid == "interval":
        monkeypatch.setattr(param._spec, "placements", (RaggedShard(6, 4, (3, 6, 3)),))
    gradient_start = 4 if invalid == "gradient" else 3
    param.grad = _ragged(torch.ones(6), (12,), mesh, gradient_start, (3, 6, 3))
    optimizer = Muon([param], fqns=["bias"], route=False)
    monkeypatch.setattr(optimizer, "_check_distributed_module_plan", lambda: False)
    with pytest.raises(ValueError, match="ragged|Ragged|placements"):
        optimizer.step()
    assert not optimizer.state
    assert not optimizer._routing_ready
    torch.testing.assert_close(local_buffer(param), torch.ones(6), rtol=0, atol=0)


def test_real_column_partition_ragged_buffers_assemble_and_scatter_without_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    full = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    counts = (2, 5, 5)
    optimizers = []
    slabs: list[RankSlab] = []
    monkeypatch.setattr(
        RaggedShardDTensor,
        "full_tensor",
        lambda self: pytest.fail("Column path gathered"),
    )
    for column in range(2):
        partition = full[:, column * 3 : (column + 1) * 3].contiguous().flatten()
        for shard_rank, count in enumerate(counts):
            start = sum(counts[:shard_rank])
            mesh = _mesh_at(
                torch.tensor([[0, 3], [1, 4], [2, 5]]), [shard_rank, column]
            )
            spec = DTensorSpec(
                mesh,
                cast(
                    tuple[Placement, ...], (RaggedShard(count, start, counts), Shard(1))
                ),
                TensorMeta(full.shape, full.stride(), full.dtype),
            )
            storage = torch.cat(
                (partition.new_zeros(1), partition[start : start + count])
            )
            parameter = RaggedShardDTensor.__new__(
                RaggedShardDTensor,
                storage[1:],
                spec,
                requires_grad=True,
            )
            optimizer = Muon(
                [parameter], fqns=["weight"], route=False, ortho_dtype=torch.float32
            )
            optimizer._routing_rank = len(slabs)
            slabs.append(local_slab(parameter, len(slabs)))
            optimizer._local_views = {0: local_buffer(parameter)}
            optimizer._hypers_by_param = {
                0: dict(lr=1.0, weight_decay=0.0, cautious=False)
            }
            optimizers.append(optimizer)
            repartitioned = runtime._like_param(full, parameter)
            torch.testing.assert_close(
                local_buffer(repartitioned),
                partition[start : start + count],
                rtol=0,
                atol=0,
            )
    for optimizer in optimizers:
        optimizer._slabs = {0: slabs}
    item = optimizers[0]._routed_items[0]
    assembled = torch.empty_like(full)
    pieces = [
        piece.bind_local_view(item, slabs[piece.src])
        for piece in pieces_for_item(item, slabs)
    ]
    for piece in pieces:
        optimizer = optimizers[piece.src]
        view = optimizer._piece_view(optimizer._local_views, piece)
        selections = tuple(slice(lo, hi) for lo, hi in piece.ranges)
        assembled[selections].copy_(view)
    torch.testing.assert_close(assembled, full, rtol=0, atol=0)
    for piece in pieces:
        optimizer = optimizers[piece.src]
        selections = tuple(slice(lo, hi) for lo, hi in piece.ranges)
        update = (full + 100)[selections].contiguous().flatten()
        optimizer._apply_routed_wave(
            WaveTable(wave=0, rev_recv_copies=[(piece, 0)]), update
        )
    for optimizer in optimizers:
        value = optimizer._local_views[0]
        torch.testing.assert_close(value, torch.full_like(value, -100), rtol=0, atol=0)


@pytest.mark.parametrize("normuon", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["whole", "experts", "heads", "joint_mla"])
def test_ragged_resident_updates_match_reference_without_full_gather(
    monkeypatch: pytest.MonkeyPatch, normuon: bool, dtype: torch.dtype, layout: str
) -> None:
    generator = torch.Generator().manual_seed(319)
    shape = {
        "whole": (5, 4),
        "experts": (2, 3, 4),
        "heads": (6, 4),
        "joint_mla": (10, 4),
    }[layout]
    full = torch.randn(shape, generator=generator).to(dtype)
    split = (
        MatrixSplitSpec(batch_ndim=1)
        if layout == "experts"
        else (
            MatrixSplitSpec(num_blocks=3, group_size=1) if layout == "heads" else None
        )
    )
    matrices: tuple[MatrixSpec, ...] = ()
    if layout == "joint_mla":
        matrices = tuple(
            MatrixSpec(
                name,
                tuple(
                    MatrixPieceSpec(
                        "weight",
                        (
                            slice(head * 5 + offset, head * 5 + offset + size),
                            slice(0, 4),
                        ),
                    )
                    for head in range(2)
                ),
            )
            for name, offset, size in (("key", 0, 2), ("value", 2, 3))
        )
    plan = OptimPlan(
        {"weight": OptimParamSpec("weight", "muon", split)},
        MatrixSplitOptions(),
        matrices,
        {"weight": "weight"},
        {"weight": shape},
    )
    reference_parameter = torch.nn.Parameter(full.clone())
    reference = Muon(
        [reference_parameter],
        fqns=["weight"],
        route=False,
        use_normuon=normuon,
        renorm_update_rms=True,
        ortho_dtype=torch.float32,
        selection=plan,
    )
    counts = (0, 3, 8, full.numel() - 11)
    offsets = [sum(counts[:rank]) for rank in range(len(counts))]
    optimizers, parameters = [], []
    monkeypatch.setattr(
        runtime, "distribute_tensor", lambda tensor, *args, **kwargs: tensor
    )
    monkeypatch.setattr(
        RaggedShardDTensor,
        "full_tensor",
        lambda self: pytest.fail("Resident path gathered"),
    )
    for rank, (start, count) in enumerate(zip(offsets, counts)):
        mesh = MagicMock()
        mesh.ndim = 1
        mesh.mesh = torch.arange(len(counts))
        mesh.device_type = "cpu"
        mesh.size.return_value = len(counts)
        mesh.get_coordinate.return_value = [rank]
        parameter = _ragged(
            full.flatten()[start : start + count].clone(),
            full.shape,
            mesh,
            start,
            counts,
            requires_grad=True,
        )
        optimizer = Muon(
            [parameter],
            fqns=["weight"],
            route=False,
            use_normuon=normuon,
            renorm_update_rms=True,
            ortho_dtype=torch.float32,
            selection=plan,
        )
        optimizer._ensure_state(parameter, 0)
        optimizer._routing_rank, optimizer._routing_world = rank, len(counts)
        optimizer._routing_group = MagicMock()
        optimizer._routing_ready = True
        optimizer._slabs = {
            0: [
                RankSlab(owner, (0,) * full.ndim, full.shape, (offset, offset + size))
                for owner, (offset, size) in enumerate(zip(offsets, counts))
            ]
        }
        scheduled = build_scheduled_items(optimizer._routed_items)
        assign_residents(scheduled, world=len(counts), slabs_by_param=optimizer._slabs)
        waves = assign_waves(scheduled, num_waves=1)
        optimizer._wave_tables = build_wave_tables(
            scheduled, optimizer._slabs, len(counts), rank, waves
        )
        monkeypatch.setattr(
            optimizer,
            "_muon_step_routed",
            lambda combined, opt=optimizer: setattr(opt, "_routing_combined", combined),
        )
        parameters.append(parameter)
        optimizers.append(optimizer)
    for _ in range(3):
        gradient = torch.randn(full.shape, generator=generator).to(dtype)
        reference_parameter.grad = gradient.clone()
        reference.step()
        forward, tables = [], []
        for rank, optimizer in enumerate(optimizers):
            parameter = parameters[rank]
            parameter.grad = _ragged(
                gradient.flatten()[
                    offsets[rank] : offsets[rank] + counts[rank]
                ].clone(),
                full.shape,
                parameter.device_mesh,
                offsets[rank],
                counts,
            )
            group = optimizer.param_groups[0]
            hypers = {
                0: dict(
                    lr=group["lr"],
                    weight_decay=group["lr"] * group["weight_decay"],
                    cautious=False,
                    muon_beta=group["muon_momentum"],
                    beta2=group["betas"][1],
                )
            }
            optimizer._step_muon_batch(
                [(0, parameter, optimizer.state[parameter])], hypers
            )
            table = optimizer._wave_tables[0]
            tables.append(table)
            send = torch.empty(table.fwd_send_total, dtype=torch.float32)
            for piece, offset in table.fwd_send_copies:
                send[offset : offset + piece.numel].copy_(
                    optimizer._piece_view(
                        cast(dict[int, torch.Tensor], optimizer._routing_combined),
                        piece,
                    ).reshape(-1)
                )
            forward.append(send)
        received = _exchange(
            forward,
            [table.fwd_send_splits for table in tables],
            [table.fwd_recv_splits for table in tables],
        )
        reverse = []
        for optimizer, table, incoming in zip(optimizers, tables, received):
            outgoing = torch.empty(table.rev_send_total, dtype=torch.float32)
            optimizer._local_update_buffer = torch.empty(
                table.local_reverse_total, dtype=torch.float32
            )
            optimizer._ortho_resident(table, incoming, outgoing)
            reverse.append(outgoing)
        returned = _exchange(
            reverse,
            [table.rev_send_splits for table in tables],
            [table.rev_recv_splits for table in tables],
        )
        for optimizer, parameter, table, incoming in zip(
            optimizers, parameters, tables, returned
        ):
            optimizer._apply_routed_wave(table, incoming)
            local_copies = [
                entry for entries in table.local_reverse.values() for entry in entries
            ]
            optimizer._apply_routed_wave(
                table, cast(torch.Tensor, optimizer._local_update_buffer), local_copies
            )
            start = offsets[optimizer._routing_rank]
            size = counts[optimizer._routing_rank]
            torch.testing.assert_close(
                local_buffer(parameter),
                reference_parameter.flatten()[start : start + size],
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                local_buffer(optimizer.state[parameter]["momentum"]),
                reference.state[reference_parameter]["momentum"].flatten()[
                    start : start + size
                ],
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize("invalid", ["prefix", "missing_placement"])
def test_initial_bad_ragged_metadata_is_coordinated_before_routing(
    monkeypatch: pytest.MonkeyPatch, invalid: str
) -> None:
    """Both simulated ranks reject one rank's bad metadata before any mutation."""
    from torch.distributed.tensor import Replicate

    group = object()
    verdict = None
    static_exchanges = 0
    error_exchanges = 0
    compact_exchanges = 0

    def gather_objects(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        nonlocal verdict, static_exchanges, error_exchanges
        assert kwargs == {"group": group}
        if isinstance(value, tuple) and value[0] == "configuration":
            verdict = value
        if value is None or (isinstance(value, tuple) and value[0] == "configuration"):
            error_exchanges += 1
            assert verdict is not None
            outputs[:] = [verdict, None]
        else:
            static_exchanges += 1
            outputs[:] = [value, value]

    def gather_compact(
        outputs: list[torch.Tensor], value: torch.Tensor, **kwargs: object
    ) -> None:
        nonlocal compact_exchanges
        compact_exchanges += 1
        assert value.shape == (7,)
        for output in outputs:
            output.copy_(value)
        outputs[0][0] = 1
        outputs[1][0] = 0

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather_objects)
    monkeypatch.setattr(torch.distributed, "all_gather", gather_compact)
    monkeypatch.setattr(
        runtime,
        "gather_param_slabs",
        lambda *args: pytest.fail("Invalid initial metadata reached geometry exchange"),
    )
    for rank in (0, 1):
        mesh = MagicMock()
        mesh.ndim = 1
        mesh.size.return_value = 2
        mesh.get_coordinate.return_value = [rank]
        parameter = _ragged(
            torch.ones(6), (3, 4), mesh, rank * 6, (6, 6), requires_grad=True
        )
        parameter.grad = _ragged(torch.ones(6), (3, 4), mesh, rank * 6, (6, 6))
        if rank == 0:
            bad = (
                (RaggedShard(6, 1, (6, 6)),) if invalid == "prefix" else (Replicate(),)
            )
            monkeypatch.setattr(parameter._spec, "placements", bad)
            monkeypatch.setattr(parameter.grad._spec, "placements", bad)
        optimizer = Muon([parameter], fqns=["weight"])
        monkeypatch.setattr(
            optimizer, "_routing_group_for", lambda params: (group, 2, rank, [0, 1])
        )
        monkeypatch.setattr(
            optimizer,
            "_init_routing",
            lambda *args: pytest.fail(
                "Preflight failed to stop routing initialization"
            ),
        )
        before = local_buffer(parameter).clone()
        with pytest.raises(ValueError, match="distributed preflight.*ragged"):
            optimizer.step()
        assert not optimizer.state
        assert getattr(optimizer, "_step_count", 0) == 0
        torch.testing.assert_close(local_buffer(parameter), before, rtol=0, atol=0)
    assert static_exchanges == error_exchanges == compact_exchanges == 2
