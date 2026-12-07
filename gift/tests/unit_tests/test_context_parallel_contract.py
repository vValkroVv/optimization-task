"""Pure configuration capability checks and CPU CP wrapper boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from torchtitan.config import CPConfig, ParallelismConfig
from torchtitan.config.configurable import config
from torchtitan.config.schema.models.common.attention.softmax.kernels.base import (
    InnerAttentionConfig,
)
from torchtitan.distributed.context_parallel import (
    _inner_attention_classes,
    apply_cp_to_forward,
    CP_SUPPORTED_ATTENTION,
)
from torchtitan.models.common.attention.base import BaseAttention
from torchtitan.models.common.attention.linear.gdn import GatedDeltaNet
from torchtitan.models.common.attention.softmax.gqa import GQAttention
from torchtitan.models.common.attention.softmax.mla import MLA
from torchtitan.protocols.module import Module


def test_discovery_skips_unbound_bases_and_finds_concrete_descendants():
    @config
    class AbstractKernelConfig(InnerAttentionConfig):
        pass

    class NewKernel(Module):
        @config
        class Config(AbstractKernelConfig):
            pass

    derived = _inner_attention_classes()
    assert NewKernel in derived
    assert Module not in derived
    assert set(CP_SUPPORTED_ATTENTION) <= set(derived)

    # An explicitly bound schema variant is valid even when the owner's Config
    # names the original schema. Discovery must not silently discard it.
    @config
    class VariantConfig(AbstractKernelConfig):
        pass

    VariantConfig._owner = NewKernel
    assert NewKernel in _inner_attention_classes()


def test_discovery_does_not_hide_broken_concrete_bindings(monkeypatch):
    @config
    class BrokenKernelConfig(InnerAttentionConfig):
        pass

    monkeypatch.setattr(
        BrokenKernelConfig, "_owner_spec", "missing_cp_kernel_for_test:Kernel"
    )
    with pytest.raises(ModuleNotFoundError, match="missing_cp_kernel_for_test"):
        _inner_attention_classes()


CP_MESH = SimpleNamespace(ndim=1, mesh_dim_names=("cp",))


def test_sdpa_wraps_nested_kernels_without_distributed_execution(monkeypatch):
    import torchtitan.distributed.context_parallel as cp

    kernel = CP_SUPPORTED_ATTENTION[1].Config().build()
    original = Mock(return_value="output")
    kernel.forward = original
    model = nn.Sequential(nn.Sequential(kernel))
    dispatcher = Mock()
    monkeypatch.setattr(cp, "_enable_context_parallel_dispatcher", dispatcher)

    class LocalDTensor:
        def __init__(self, value):
            self.value = value

        @classmethod
        def from_local(cls, value, mesh, placement, run_check):
            assert mesh is CP_MESH and not run_check
            assert len(placement) == 1 and placement[0].dim == 1
            return cls(value)

    monkeypatch.setattr(cp, "DTensor", LocalDTensor)
    apply_cp_to_forward(model, CP_MESH, config=CPConfig(degree=2))
    assert kernel.forward("q", "k", "v") == "output"
    dispatcher.assert_called_once_with()
    assert [arg.value for arg in original.call_args.args] == ["q", "k", "v"]


def test_all_kernel_capabilities_match_runtime_support():
    # Import the package so discovery includes every built-in registered kernel.
    from torchtitan.models.common.attention.softmax import kernels  # noqa: F401

    for owner in _inner_attention_classes():
        schema = owner.Config
        assert schema.supports_context_parallel == issubclass(
            owner, CP_SUPPORTED_ATTENTION
        ), schema.__name__


def test_new_kernel_cannot_be_silently_skipped_in_nested_stack():
    class UnsupportedKernel(Module):
        @config
        class Config(InnerAttentionConfig):
            pass

    supported = CP_SUPPORTED_ATTENTION[1].Config().build()
    model = nn.Sequential(supported, nn.Sequential(UnsupportedKernel()))
    with pytest.raises(NotImplementedError, match="UnsupportedKernel"):
        apply_cp_to_forward(model, CP_MESH, config=CPConfig(degree=2))


def _model_document(experiment):
    from torchtitan.config.cli import load_document

    document, _ = load_document(f"configs/experiments/{experiment}.yaml", [])
    return document.data["model"]


def _materialize(document):
    from torchtitan.config.build import materialize_model_config
    from torchtitan.config.decode import decode
    from torchtitan.config.sections import ModelSection

    return materialize_model_config(decode(ModelSection, document).config)


@pytest.mark.parametrize("attention_mode", ["a2a", "a2a_ag"])
def test_hybrid_decoder_cp_uses_softmax_default_for_mla(attention_mode):
    from torchtitan.config.schema.models.common.cross_section import (
        model_fits_parallelism,
    )

    tree = _materialize(_model_document("gift_3_5_debug_varlen"))
    parallelism = ParallelismConfig(
        context_parallel=CPConfig(degree=2, attention_mode=attention_mode),
    )
    assert model_fits_parallelism(tree, parallelism) == []


@pytest.mark.parametrize(
    "inner_attention", ["varlen", "flash_varlen_fa3", "sdpa", "flex"]
)
def test_flattened_softmax_accepts_supported_varlen_kernels(inner_attention):
    document = _model_document("llama3_debug")
    attention = document["config"]["blocks"]["dense"]["attention"]
    attention.pop("mask_type", None)
    attention["inner_attention"] = {"type": inner_attention}
    tree = _materialize(document)
    parallelism = ParallelismConfig(
        context_parallel=CPConfig(degree=2, attention_mode="a2a")
    )
    issues = tree.validate_parallelism(parallelism)
    assert bool(issues) == (inner_attention not in {"varlen", "flash_varlen_fa3"}), (
        issues
    )


def test_packed_softmax_rejects_incompatible_cp_modes():
    from torchtitan.config.schema.models.common.cross_section import (
        model_fits_parallelism,
    )

    tree = _materialize(_model_document("llama3_debug_varlen_attn"))
    for mode, message in (
        ("sequence", "VARLEN CP requires"),
        ("a2a_ag", "requires MLA"),
    ):
        issues = model_fits_parallelism(
            tree,
            ParallelismConfig(context_parallel=CPConfig(degree=2, attention_mode=mode)),
        )
        assert any(message in issue.message for issue in issues), issues


def test_decoder_delegates_cp_validation_to_attention(monkeypatch):
    tree = _materialize(_model_document("gift_3_5_debug_varlen"))
    validate_attention = Mock(return_value=[])
    monkeypatch.setattr(MLA.Config, "validate_context_parallel", validate_attention)
    cp = CPConfig(degree=2)

    assert tree.validate_parallelism(ParallelismConfig(context_parallel=cp)) == []
    assert validate_attention.call_count > 0
    for call in validate_attention.call_args_list:
        assert call.args == (cp,)
        assert call.kwargs["path"].startswith("model.")


@pytest.mark.parametrize("attention_type", ["gdn", "kda"])
@pytest.mark.parametrize("position", ["late_main", "late_mtp"])
def test_recurrent_attention_validates_every_placed_position(attention_type, position):
    document = _model_document("gift_3_5_debug_varlen")
    model = document["config"]
    model["blocks"]["gdn_dense"]["attention"]["type"] = attention_type
    model["layers"] = [{"block": "mtp"}]
    model.pop("mtp", None)
    if position == "late_main":
        model["layers"].append({"block": "gdn_dense"})
    else:
        model["mtp"] = {"layers": [{"block": "mtp"}, {"block": "gdn_dense"}]}
    tree = _materialize(document)
    assert not tree.validate_parallelism(ParallelismConfig())
    issues = tree.validate_parallelism(
        ParallelismConfig(context_parallel=CPConfig(degree=2, attention_mode="a2a"))
    )
    if attention_type == "gdn":
        assert not issues
    else:
        assert any(
            issue.path == "parallelism.context_parallel.degree"
            and "'kda'" in issue.message
            for issue in issues
        ), issues


def test_gdn_can_use_contiguous_decoder_shards_with_sequence_softmax_default():
    from torchtitan.config.schema.models.common.cross_section import (
        model_fits_parallelism,
    )

    document = _model_document("gift_3_5_debug")
    model = document["config"]
    model["layers"] = [{"block": "gdn_dense"}]
    model.pop("mtp")
    attention = model["blocks"]["gdn_dense"]["attention"]
    attention.update(mask_type="block_causal", num_k_heads=3, num_v_heads=6)
    tree = _materialize(document)

    def validate(**cp_settings):
        return model_fits_parallelism(
            tree, ParallelismConfig(context_parallel=CPConfig(degree=2, **cp_settings))
        )

    assert validate() == []
    issues = validate(gdn_mode="a2a")
    assert len(issues) == 1
    assert issues[0].path.endswith(".num_k_heads")
    assert "must be divisible by context_parallel.degree" in issues[0].message
    assert any(
        issue.path == "parallelism.context_parallel.load_balancer"
        for issue in validate(load_balancer="headtail")
    )


@pytest.mark.parametrize("attention_mode", ["a2a", "a2a_ag"])
def test_head_exchange_config_rejects_reordered_input(attention_mode):
    with pytest.raises(
        ValueError, match="requires context_parallel.load_balancer=null"
    ):
        CPConfig(degree=2, attention_mode=attention_mode, load_balancer="headtail")


def _attention_module(cls, *, inner=None):
    attention = cls.__new__(cls)
    nn.Module.__init__(attention)
    if inner is not None:
        attention.inner_attention = inner
    return attention


@pytest.mark.parametrize("gdn_mode", ["fla", "a2a"])
def test_gdn_runtime_picks_its_adapter_with_default_softmax_mode(monkeypatch, gdn_mode):
    from torchtitan.models.common.attention.linear import sharding

    install_gdn = Mock()
    monkeypatch.setattr(sharding, "apply_gdn_cp", install_gdn)
    gdn = _attention_module(GatedDeltaNet)
    apply_cp_to_forward(
        nn.Sequential(gdn), CP_MESH, config=CPConfig(degree=2, gdn_mode=gdn_mode)
    )
    install_gdn.assert_called_once_with(
        gdn, cp_mesh=CP_MESH, mode=gdn_mode, save_received_qkv=False
    )


@pytest.mark.parametrize(
    ("attention_type", "mode"),
    [(GQAttention, "a2a"), (MLA, "a2a"), (MLA, "a2a_ag")],
)
def test_gdn_and_softmax_install_independent_adapters(
    monkeypatch, attention_type, mode
):
    import torchtitan.distributed.context_parallel as cp
    from torchtitan.models.common.attention.linear import sharding as linear_sharding
    from torchtitan.models.common.attention.softmax import sharding as softmax_sharding

    gdn = _attention_module(GatedDeltaNet)
    kernel = CP_SUPPORTED_ATTENTION[2].Config().build()
    softmax = _attention_module(attention_type, inner=kernel)
    install_gdn = Mock()
    install_softmax = Mock()
    install_latent = Mock()
    monkeypatch.setattr(linear_sharding, "apply_gdn_cp", install_gdn)
    monkeypatch.setattr(softmax_sharding, "apply_mla_latent_cp", install_latent)
    monkeypatch.setattr(cp, "_apply_ulysses_to_forward", install_softmax)

    apply_cp_to_forward(
        nn.Sequential(gdn, softmax, softmax, kernel),
        CP_MESH,
        config=CPConfig(degree=2, attention_mode=mode),
    )
    install_gdn.assert_called_once_with(
        gdn, cp_mesh=CP_MESH, mode="fla", save_received_qkv=False
    )
    use_latent = mode == "a2a_ag"
    install_softmax.assert_called_once_with(kernel, CP_MESH, use_latent=use_latent)
    if use_latent:
        install_latent.assert_called_once_with(softmax, cp_mesh=CP_MESH)
    else:
        install_latent.assert_not_called()


def test_unsupported_attention_does_not_fall_back_to_its_inner_kernel():
    class UnsupportedAttention(BaseAttention):
        pass

    attention = UnsupportedAttention()
    attention.kernel = CP_SUPPORTED_ATTENTION[2].Config().build()
    with pytest.raises(NotImplementedError, match="UnsupportedAttention"):
        apply_cp_to_forward(
            nn.Sequential(attention),
            CP_MESH,
            config=CPConfig(degree=2, attention_mode="a2a"),
        )


@pytest.mark.parametrize("needs_full_mask", [False, True])
def test_cp_batch_uses_projection_mask_requirement(monkeypatch, needs_full_mask):
    from torchtitan.components import batch
    from torchtitan.models.common.attention.softmax.sharding import apply_mla_latent_cp
    from torchtitan.models.common.regularization import (
        declare_aux_loss,
        needs_cp_full_token_mask,
    )

    mesh = SimpleNamespace(
        ndim=1,
        mesh_dim_names=("cp",),
        size=lambda: 2,
        get_local_rank=lambda: 0,
        get_group=lambda: None,
    )
    attention = _attention_module(MLA)
    attention.n_heads = 2
    attention.wkv_b = nn.Linear(4, 4)
    declare_aux_loss(attention.wkv_b, "hidden_z_loss")
    if needs_full_mask:
        apply_mla_latent_cp(attention, cp_mesh=mesh)
    assert needs_cp_full_token_mask([attention]) is needs_full_mask

    def shard(tensors, attention_masks, cp_mesh, *, load_balancer_type):
        assert cp_mesh is mesh and load_balancer_type is None
        local = {
            key: value[:, :2] if value is not None else None
            for key, value in tensors.items()
        }
        return local, attention_masks

    monkeypatch.setattr(batch, "shard_cp_batch", shard)
    model = SimpleNamespace(
        training=True,
        _num_mtp_heads=0,
        _needs_token_labels_mask=False,
        attention_config=SimpleNamespace(mask_type="block_causal"),
    )
    labels = torch.tensor([[2, -100, 4]])
    cp = CPConfig(degree=2)
    _, _, _, kwargs = batch.prepare_decoder_batch(
        {
            "input": torch.tensor([[1, 0, 3]]),
            "positions": torch.tensor([[0, 1, 0]]),
            "token_mask": torch.tensor([[True, False, True]]),
            "pre_shift_target_counts": torch.tensor([2]),
        },
        labels,
        [model],
        parallel_dims=SimpleNamespace(cp_enabled=True, cp=2, get_mesh=lambda _: mesh),
        parallelism=ParallelismConfig(context_parallel=cp),
        needs_hidden_z_weights=True,
        needs_final_hidden_z_weights=False,
        needs_cp_full_token_mask=needs_cp_full_token_mask([attention]),
        pad_token_id=0,
    )
    metadata = kwargs["batch_metadata"]
    torch.testing.assert_close(metadata.token_mask, torch.tensor([[True, False]]))
    if needs_full_mask:
        torch.testing.assert_close(
            metadata.cp_full_token_mask, torch.tensor([[True, False, True, False]])
        )
    else:
        assert metadata.cp_full_token_mask is None
