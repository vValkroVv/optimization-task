"""Builtin adapters survive FSDP class wrapping without accepting custom semantics."""

from collections.abc import Callable

import pytest
from torch import nn
from torch.distributed.fsdp import FSDPModule

from torchtitan.components.muon.contract import collect_optim_plan
from torchtitan.protocols.optim import MatrixSplitOptions


def _wrap(module: nn.Module, *, mixin: type = FSDPModule) -> nn.Module:
    # This is fully_shard's class transformation; no process group or GPU exists.
    original = type(module)
    module.__class__ = type(f"FSDP{original.__name__}", (mixin, original), {})
    return module


@pytest.mark.parametrize(
    "factory",
    [
        lambda: nn.Linear(4, 8),
        lambda: nn.Embedding(8, 4),
        lambda: nn.LayerNorm(4),
        lambda: nn.RMSNorm(4),
        lambda: nn.GroupNorm(2, 4),
        lambda: nn.BatchNorm1d(4),
        lambda: nn.BatchNorm2d(4),
        lambda: nn.BatchNorm3d(4),
    ],
)
def test_fsdp_wrapper_preserves_builtin_roles_and_plan_signature(
    factory: Callable[[], nn.Module],
) -> None:
    module = factory()
    before = collect_optim_plan(module, options=MatrixSplitOptions())
    after = collect_optim_plan(_wrap(module), options=MatrixSplitOptions())
    assert after.signature == before.signature
    assert dict(after.policies) == dict(before.policies)


def test_fsdp_derived_mixin_preserves_builtin_adapter() -> None:
    class DerivedFSDPModule(FSDPModule):
        pass

    module = _wrap(nn.Linear(4, 8), mixin=DerivedFSDPModule)
    plan = collect_optim_plan(module, options=MatrixSplitOptions())
    assert plan.policies["weight"].kind == "muon"
    assert plan.policies["bias"].kind == "adam"


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("base,args", [(nn.Linear, (4, 8)), (nn.LayerNorm, (4,))])
def test_custom_semantics_require_declaration_even_under_fsdp(
    wrapped: bool, base: type, args: tuple[int, ...]
) -> None:
    class CustomModule(base):
        pass

    module = CustomModule(*args)
    if wrapped:
        _wrap(module)
    with pytest.raises(ValueError, match="uncovered"):
        collect_optim_plan(module, options=MatrixSplitOptions())


def test_fsdp_like_class_name_does_not_grant_builtin_adapter() -> None:
    class FSDPLinear(nn.Linear):
        pass

    with pytest.raises(ValueError, match="uncovered"):
        collect_optim_plan(FSDPLinear(4, 8), options=MatrixSplitOptions())


def test_actual_fully_shard_class_transformation_keeps_builtin_contract() -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    module = nn.Linear(4, 8)
    before = collect_optim_plan(module, options=MatrixSplitOptions())
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        fully_shard(module, mesh=init_device_mesh("cpu", (1,)))
        assert isinstance(module, FSDPModule)
        after = collect_optim_plan(module, options=MatrixSplitOptions())
    finally:
        dist.destroy_process_group()
    assert after.signature == before.signature
    assert after.policies["weight"].kind == "muon"
    assert after.policies["bias"].kind == "adam"
