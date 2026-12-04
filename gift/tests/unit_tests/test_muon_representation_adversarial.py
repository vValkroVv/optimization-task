"""Tensor representation boundaries using CPU wrapper storage and mocked meshes."""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock

import pytest
import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor.placement_types import Placement

from torchtitan.components.muon.muon import Muon
from torchtitan.components.muon.storage import is_ragged, local_buffer
from torchtitan.distributed.gfsdp import RaggedShard, RaggedShardDTensor


def _mesh() -> DeviceMesh:
    mesh = MagicMock()
    mesh.ndim = 1
    mesh.size.return_value = 2
    mesh.get_coordinate.return_value = [0]
    mesh.mesh = torch.arange(2)
    return cast(DeviceMesh, mesh)


def _wrapper(
    kind: str,
    local: torch.Tensor,
    mesh: DeviceMesh,
    *,
    placement: Placement | RaggedShard | None = None,
    logical_shape: tuple[int, ...] = (4,),
) -> torch.Tensor:
    selected = placement or (
        RaggedShard(2, 0, (2, 2)) if kind == "ragged" else Shard(0)
    )
    spec = DTensorSpec(
        mesh,
        cast(tuple[Placement, ...], (selected,)),
        TensorMeta(torch.Size(logical_shape), (1,), local.dtype),
    )
    if kind == "ragged":
        return RaggedShardDTensor.__new__(
            RaggedShardDTensor, local, spec, requires_grad=False
        )
    return DTensor.__new__(DTensor, local, spec, requires_grad=False)


def _payload(first: torch.Tensor, second: torch.Tensor) -> dict[str, object]:
    return {
        "state": {"bias": {"step": 3, "exp_avg": first, "exp_avg_sq": second}},
        "param_groups": [{"params": ["bias"], "betas": (0.9, 0.95)}],
    }


@pytest.mark.parametrize("kind", ["dtensor", "ragged"])
def test_plain_full_history_is_distinct_from_plain_local_shard(kind: str) -> None:
    mesh = _mesh()
    parameter = _wrapper(kind, torch.ones(2), mesh)
    optimizer = Muon([parameter], fqns=["bias"], route=False)
    optimizer._validate_adam_state(_payload(torch.ones(4), torch.ones(4)))
    with pytest.raises(ValueError, match="logical shape"):
        optimizer._validate_adam_state(_payload(torch.ones(2), torch.ones(2)))
    assert not optimizer.state


@pytest.mark.parametrize(
    "source_kind,target_kind", [("dtensor", "ragged"), ("ragged", "dtensor")]
)
def test_distributed_history_representations_are_not_interchangeable(
    source_kind: str, target_kind: str
) -> None:
    mesh = _mesh()
    parameter = _wrapper(target_kind, torch.ones(2), mesh)
    history = _wrapper(source_kind, torch.ones(2), mesh)
    optimizer = Muon([parameter], fqns=["bias"], route=False)
    with pytest.raises(ValueError, match="representation"):
        optimizer._validate_adam_state(_payload(history, history))


@pytest.mark.parametrize("invalid", ["partial", "mesh", "placement", "local_shape"])
def test_dtensor_import_rejects_incompatible_storage(invalid: str) -> None:
    mesh = _mesh()
    parameter = _wrapper("dtensor", torch.ones(2), mesh)
    source_mesh = _mesh() if invalid == "mesh" else mesh
    placement = (
        Partial()
        if invalid == "partial"
        else (Replicate() if invalid == "placement" else Shard(0))
    )
    history = _wrapper(
        "dtensor",
        torch.ones(3 if invalid == "local_shape" else 2),
        source_mesh,
        placement=placement,
    )
    optimizer = Muon([parameter], fqns=["bias"], route=False)
    with pytest.raises(ValueError, match="mesh|placements|local storage"):
        optimizer._validate_adam_state(_payload(history, history))


@pytest.mark.parametrize("kind", ["plain", "dtensor", "ragged"])
def test_storage_helper_preserves_representation_without_gather(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    local = torch.ones(2)
    value = local if kind == "plain" else _wrapper(kind, local, _mesh())
    monkeypatch.setattr(
        DTensor, "full_tensor", lambda self: pytest.fail("Storage helper gathered")
    )
    monkeypatch.setattr(
        RaggedShardDTensor,
        "full_tensor",
        lambda self: pytest.fail("Storage helper gathered"),
    )
    assert local_buffer(value).data_ptr() == local.data_ptr()
    assert is_ragged(value) == (kind == "ragged")


@pytest.mark.parametrize("kind", ["dtensor", "ragged"])
@pytest.mark.parametrize("leaf", ["gradient", "moment", "import"])
def test_stale_dtype_metadata_rejected_before_mutation(kind: str, leaf: str) -> None:
    mesh = _mesh()
    parameter = _wrapper(kind, torch.ones(2), mesh)
    malformed = _wrapper(kind, torch.ones(2), mesh)
    assert isinstance(malformed, DTensor) or is_ragged(malformed)
    malformed._spec.tensor_meta = TensorMeta(torch.Size((4,)), (1,), torch.bfloat16)
    optimizer = Muon([parameter], fqns=["bias"], route=False)
    if leaf == "import":
        with pytest.raises(ValueError, match="dtype|metadata"):
            optimizer._validate_adam_state(_payload(malformed, malformed))
    else:
        parameter.grad = (
            malformed if leaf == "gradient" else _wrapper(kind, torch.ones(2), mesh)
        )
        if leaf == "moment":
            optimizer.state[parameter]["exp_avg"] = malformed
        with pytest.raises(ValueError, match="dtype|metadata"):
            optimizer._validate_gradient_layouts()
    torch.testing.assert_close(local_buffer(parameter), torch.ones(2))


@pytest.mark.parametrize("kind", ["dtensor", "ragged"])
def test_bf16_parameter_accepts_consistent_fp32_moment_metadata(kind: str) -> None:
    mesh = _mesh()
    parameter = _wrapper(kind, torch.ones(2, dtype=torch.bfloat16), mesh)
    parameter.grad = _wrapper(kind, torch.ones(2, dtype=torch.bfloat16), mesh)
    moment = _wrapper(kind, torch.ones(2, dtype=torch.float32), mesh)
    optimizer = Muon([parameter], fqns=["bias"], route=False)
    optimizer.state[parameter]["exp_avg"] = moment
    optimizer._validate_gradient_layouts()
    optimizer._validate_adam_state(_payload(moment, moment))
    assert local_buffer(moment).dtype == torch.float32


@pytest.mark.parametrize("kind", ["dtensor", "ragged"])
def test_stale_moment_metadata_rejected_without_gradient(kind: str) -> None:
    mesh = _mesh()
    parameter = _wrapper(kind, torch.ones(2), mesh)
    malformed = _wrapper(kind, torch.ones(2), mesh)
    assert isinstance(malformed, DTensor) or is_ragged(malformed)
    malformed._spec.tensor_meta = TensorMeta(torch.Size((4,)), (1,), torch.bfloat16)
    optimizer = Muon([parameter], fqns=["bias"], route=False)
    optimizer.state[parameter]["exp_avg"] = malformed
    assert parameter.grad is None
    with pytest.raises(ValueError, match="dtype|metadata"):
        optimizer._validate_gradient_layouts()
