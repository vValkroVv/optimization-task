"""The post-export guard must flag a spuriously permuted export and leave the rest alone."""
import logging

import pytest
import torch

pytest.importorskip("giga_fsdp", reason="giga_fsdp (contrib/gigafsdp) must be on PYTHONPATH")

from giga_fsdp.moe_expert_layout import convert_expert_weight1
from expert_layout_guard import (
    ExpertLayoutError, check_exported_expert_layout, expert_layout_report,
)

E, H, I, LAYERS = 8, 64, 24, 3
GATE_STD, UP_STD = 0.030, 0.020  # a trained model separates the two; at init it does not


def _w1(gate_std, up_std, generator):
    """ggemm weight1 (H, 2*I*E): per expert (H, 2I) chunked [gate | up]."""
    per_expert = [
        torch.cat([torch.randn(H, I, generator=generator) * gate_std,
                   torch.randn(H, I, generator=generator) * up_std], dim=1)
        for _ in range(E)
    ]
    return torch.stack(per_expert).reshape(H, 2 * I * E)


def _export(gate_std=GATE_STD, up_std=UP_STD, permute_experts=False):
    g = torch.Generator().manual_seed(0)
    tensors = {}
    for layer in range(LAYERS):
        w1 = _w1(gate_std, up_std, g)
        if permute_experts:
            # exactly the accident: one sonic -> ggemm pass on weights already in ggemm order
            w1 = convert_expert_weight1(w1, "sonic", "ggemm", hidden_size=H, intermediate_size=I)
        view = w1.view(E, H, 2 * I)
        for e in range(E):
            gate, up = view[e].chunk(2, dim=-1)
            tensors[f"model.layers.{layer}.mlp.experts.{e}.gate_proj.weight"] = gate.t()
            tensors[f"model.layers.{layer}.mlp.experts.{e}.up_proj.weight"] = up.t()
        # dense MLP of a dense layer: never touched by a layout conversion
        tensors[f"model.layers.{LAYERS + layer}.mlp.gate_proj.weight"] = torch.randn(4 * H, H, generator=g) * gate_std
        tensors[f"model.layers.{LAYERS + layer}.mlp.up_proj.weight"] = torch.randn(4 * H, H, generator=g) * up_std
    return tensors


def _check(tensors, **kw):
    return check_exported_expert_layout(tensors.__getitem__, tensors.keys(), **kw)


def test_a_healthy_export_passes():
    assert _check(_export())["verdict"] == "ok"


def test_a_permuted_export_is_caught():
    with pytest.raises(ExpertLayoutError, match="expert_weight_layout"):
        _check(_export(permute_experts=True))


def test_the_permuted_export_only_differs_in_this_statistic():
    # Everything cheaper than the guard sees the two exports as identical.
    healthy, broken = _export(), _export(permute_experts=True)
    assert set(healthy) == set(broken)
    for key in healthy:
        assert healthy[key].shape == broken[key].shape
    torch.testing.assert_close(
        torch.stack([t.float().pow(2).sum() for t in healthy.values()]).sum(),
        torch.stack([t.float().pow(2).sum() for t in broken.values()]).sum())
    assert expert_layout_report(healthy.__getitem__, healthy.keys())["routed_z"] > \
        20 * expert_layout_report(broken.__getitem__, broken.keys())["routed_z"]


def test_an_untrained_model_is_not_judged():
    # gate and up drawn from one distribution: flat routed experts prove nothing here
    assert _check(_export(gate_std=0.02, up_std=0.02, permute_experts=True))["verdict"] == "not checked"


def test_an_export_without_dense_layers_is_not_judged():
    tensors = {k: v for k, v in _export(permute_experts=True).items() if ".experts." in k}
    assert _check(tensors)["verdict"] == "not checked"


def test_warn_only_mode_reports_instead_of_raising(caplog):
    with caplog.at_level(logging.WARNING):
        report = _check(_export(permute_experts=True), strict=False)
    assert report["verdict"] == "routed experts look permuted"
    assert "expert_weight_layout" in caplog.text


@pytest.mark.parametrize("routed_z,dense_z,expected", [
    # Both measured on real 37B exports of the same run, ep0_ba20200 and ep7_ba260000.
    (0.72, 76.6, "routed experts look permuted"),  # one spurious sonic -> ggemm pass
    (18.9, 213.0, "ok"),                           # the same weights exported correctly
    # A small model whose experts cannot reach ROUTED_FLAT_Z on their own.
    (5.0, 400.0, "routed experts look permuted"),
    (5.0, 120.0, "ok"),
    # Untrained: nothing to compare against.
    (1.0, 2.0, "not checked"),
])
def test_thresholds_stay_where_the_measurements_put_them(routed_z, dense_z, expected):
    from expert_layout_guard import verdict
    assert verdict(routed_z, dense_z) == expected
