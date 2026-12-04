"""The CP preflight preserves default text paths and rejects missing row counts."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp

from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.batch import prepare_decoder_batch
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.components.sft_state import preserve_sft_validation_state
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.components.validate import Validator
from torchtitan.config.configs import ParallelismConfig
from torchtitan.config.schema.datasets.hf.text_datasets import (
    HuggingFaceTextDataLoaderConfig,
)
from torchtitan.config.schema.models.common.attention.softmax.mla import MLAConfig
from torchtitan.config.schema.models.common.cross_section import model_fits_parallelism
from torchtitan.config.schema.models.common.moe.moe import MoEConfig
from torchtitan.models.common.final_hidden_z_loss import (
    attach_final_hidden_z_loss,
    capture_final_hidden_z_loss,
    final_hidden_z_loss,
)
from torchtitan.models.common.regularization import (
    aux_loss_args,
    HiddenZLoss,
    attach_hidden_z_loss,
    bind_hidden_token_mask,
    declare_aux_loss,
    hidden_z_loss,
    wire_aux_loss,
)
from torchtitan.protocols.batch import BatchMetadata
from torchtitan.trainer import Trainer
from tests.unit_tests.sft_config_helpers import _load_experiment


def test_default_text_llama_and_moe_configs_accept_cp_with_physical_controls():
    cp2 = ParallelismConfig(context_parallel_degree=2)
    for name in ("llama3_debug", "gift_moe_streaming_debug"):
        model = _load_experiment(name).model_spec.model
        model.tok_embeddings.padding_idx = 0
        model.hidden_z_loss_eps = 0.01

        modules = list(model.traverse(MoEConfig))
        if name == "gift_moe_streaming_debug":
            assert modules, "the CP2 MoE case must contain a real MoE config"
            mla_modules = [config for _, config, _, _ in model.traverse(MLAConfig)]
            assert mla_modules, "the CP2 MoE case must contain MLA"
            mla_modules[0].kv_latent_hidden_z_loss_coef = 0.01

        issues = model_fits_parallelism(model, cp2)
        assert not issues, (name, issues)


class _HiddenConsumer(nn.Module):
    def __init__(self, kind: str = "hidden_z_loss"):
        super().__init__()
        declare_aux_loss(self, kind)


def _prepare_context(model, token_mask, *, cp_mesh=None):
    sequence = token_mask.shape[1]
    inputs = torch.arange(sequence, dtype=torch.int64).unsqueeze(0)
    labels = inputs + 100
    positions = inputs + 200
    parallel_dims = SimpleNamespace(
        cp_enabled=True,
        get_mesh=lambda axis: cp_mesh if axis == "cp" else None,
    )
    return prepare_decoder_batch(
        {
            "input": inputs,
            "positions": positions,
            "token_mask": token_mask,
            "pre_shift_target_counts": token_mask.sum(dim=-1, dtype=torch.int64),
        },
        labels,
        [model],
        parallel_dims=parallel_dims,
        parallelism=ParallelismConfig(
            context_parallel_degree=2,
            context_parallel_load_balancer="disable",
        ),
        device=torch.device("cpu"),
    )


def test_nonuniform_cp_mask_requires_complete_hidden_row_counts(monkeypatch):
    from torchtitan.components import batch

    shard = Mock(side_effect=AssertionError("CP sharding must not start"))
    monkeypatch.setattr(batch, "prepare_context_parallel_input", shard)
    with pytest.raises(ValueError, match="complete row counts"):
        _prepare_context(
            _HiddenConsumer("hidden_z_loss.q_latent"),
            torch.tensor([[True, True, False, False]]),
        )
    shard.assert_not_called()


def test_nonuniform_mask_without_generic_hidden_penalty_keeps_cp_path(monkeypatch):
    from torchtitan.components import batch

    shard = Mock(
        side_effect=lambda inputs, labels, kwargs, *_args, **_kwargs: (
            inputs,
            labels,
            kwargs,
        )
    )
    monkeypatch.setattr(batch, "prepare_context_parallel_input", shard)
    model = _HiddenConsumer("router_aux_loss")
    mask = torch.tensor([[True, True, False, False]])
    prepared = _prepare_context(model, mask)
    assert prepared[0].shape == (1, 4)
    shard.assert_called_once()


def test_producer_supervision_preserves_first_ignored_source_and_known_tail():
    from torchtitan.components.batch import get_token_labels_mask

    # Aligned labels are all supervised, while the producer records that the
    # first unshifted source label was ignored and the retained tail was known.
    labels = torch.tensor([[2, 3, 4]])
    physical = torch.ones_like(labels, dtype=torch.bool)
    supervision = torch.tensor([[False, True, True]])
    inputs = {
        "token_mask": physical,
        "token_labels_mask": supervision,
        "pre_shift_target_counts": torch.tensor([2], dtype=torch.int64),
    }
    assert get_token_labels_mask(inputs, labels=labels, sft_mode=True) is supervision
    assert not supervision[0, 0]
    assert supervision[0, -1]


def test_producer_supervision_is_required_and_validated_for_sft():
    from torchtitan.components.batch import get_token_labels_mask

    labels = torch.tensor([[2, 3, 4]])
    physical = torch.ones_like(labels, dtype=torch.bool)
    with pytest.raises(ValueError, match="producer token_labels_mask"):
        get_token_labels_mask({"token_mask": physical}, labels=labels, sft_mode=True)
    for malformed in (physical.float(), physical[:, :-1]):
        with pytest.raises(ValueError, match="token_labels_mask must be bool"):
            get_token_labels_mask(
                {"token_mask": physical, "token_labels_mask": malformed},
                labels=labels,
                sft_mode=True,
            )
    assert (
        get_token_labels_mask({"token_mask": physical}, labels=labels, sft_mode=False)
        is physical
    )


class _CPTextTokenizer(BaseTokenizer):
    def __init__(self):
        super().__init__()
        self.bos_id = 1
        self.eos_id = 2

    def encode(self, text, *, add_bos=False, add_eos=False):
        tokens = [3 + ord(character) % 20 for character in text]
        if add_bos:
            tokens.insert(0, self.bos_id)
        if add_eos:
            tokens.append(self.eos_id)
        return tokens

    def decode(self, token_ids):
        return "".join(chr(token - 3) for token in token_ids if token > 2)

    def get_vocab_size(self):
        return 32


def _hf_text_batch(monkeypatch):
    from datasets import Dataset

    from torchtitan.datasets.hf.configs import DatasetConfig
    from torchtitan.datasets.hf.text_datasets import DATASETS, HuggingFaceTextDataLoader

    monkeypatch.setitem(
        DATASETS,
        "cp_boundary_test",
        DatasetConfig(
            path="in-memory",
            loader=lambda _: Dataset.from_dict({"text": ["abc", "def"]}),
            sample_processor=lambda row: row["text"],
        ),
    )
    loader = HuggingFaceTextDataLoader(
        HuggingFaceTextDataLoader.Config(dataset="cp_boundary_test", infinite=False),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=_CPTextTokenizer(),
        seq_len=4,
        local_batch_size=2,
    )
    return next(iter(loader))


class _HFCountConsumer(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Identity()
        self.router.router_balance_without_prefix = True
        self.generic_hidden = nn.Identity()
        declare_aux_loss(self.generic_hidden, "hidden_z_loss.q_latent")
        self.embedding = nn.Embedding(32, 4)
        self.norm = nn.Identity()
        self.head = nn.Linear(4, 32)
        self.hidden_coef = 0.02
        attach_final_hidden_z_loss(
            self.norm, coef=self.hidden_coef, use_forward_hook=False
        )

    def forward(
        self,
        inputs,
        *,
        batch_metadata,
    ):
        self.routing_metadata = batch_metadata
        assert batch_metadata.mtp_heads == ()
        assert batch_metadata.input_horizon_mask is batch_metadata.token_mask
        hidden = self.embedding(inputs)
        self.norm._hidden_token_mask = batch_metadata.token_mask
        capture_final_hidden_z_loss(self.norm, hidden, None, coef=self.hidden_coef)
        return self.head(hidden)


def _cp_dims():
    return SimpleNamespace(
        cp_enabled=True,
        pp_enabled=False,
        dp_enabled=False,
        dp_cp_enabled=False,
        ep_enabled=False,
        tp_enabled=False,
        get_mesh=lambda _axis: object(),
        get_optional_mesh=lambda _axis: None,
    )


def _identity_cp_shard(inputs, labels, extra_kwargs, *_args, **_kwargs):
    return inputs, labels, extra_kwargs


def _identity_cp_prefix_shard(_mesh, tensors, attention_masks, *_args, **_kwargs):
    return tensors, attention_masks


def test_hf_text_cp_trainer_supplies_final_count_and_router_prefix(monkeypatch):
    from torchtitan.components import batch
    from torchtitan.distributed import context_parallel

    monkeypatch.setattr(batch, "prepare_context_parallel_input", _identity_cp_shard)
    monkeypatch.setattr(context_parallel, "cp_shard", _identity_cp_prefix_shard)
    input_dict, labels = _hf_text_batch(monkeypatch)
    model = _HFCountConsumer()
    loss = CrossEntropyLoss.Config().build()
    trainer = Trainer.__new__(Trainer)
    trainer.parallel_dims = _cp_dims()
    trainer.config = SimpleNamespace(
        dataloader=HuggingFaceTextDataLoaderConfig(),
        parallelism=ParallelismConfig(
            context_parallel_degree=2,
            context_parallel_load_balancer="disable",
        ),
    )
    trainer.model_parts = [model]
    trainer.device = torch.device("cpu")
    trainer.loss_fn = loss
    trainer.gradient_accumulation_steps = 1
    trainer.train_context = nullcontext
    trainer.aux_loss = AuxLossTracker(
        [model],
        parallel_dims=trainer.parallel_dims,
        device=trainer.device,
        loss_fn=loss,
    )

    trainer.forward_backward_step(
        input_dict=input_dict,
        labels=labels,
    )

    torch.testing.assert_close(
        model.norm.pre_shift_target_counts,
        torch.full((2,), 4, dtype=torch.int64),
    )
    assert input_dict.get("token_mask") is None
    assert model.routing_metadata.token_mask is None
    assert model.routing_metadata.token_labels_mask is None
    assert model.norm.final_hidden_z_loss_value is None


def test_hf_text_cp_validator_supplies_final_count_and_router_prefix(monkeypatch):
    from torchtitan.components import batch, validate
    from torchtitan.distributed import context_parallel

    monkeypatch.setattr(batch, "prepare_context_parallel_input", _identity_cp_shard)
    monkeypatch.setattr(context_parallel, "cp_shard", _identity_cp_prefix_shard)
    monkeypatch.setattr(validate.utils, "device_type", "cpu")
    input_dict, labels = _hf_text_batch(monkeypatch)
    model = _HFCountConsumer()
    loss = CrossEntropyLoss.Config().build()
    validator = Validator.__new__(Validator)
    validator.aux_loss = None
    validator.parallel_dims = _cp_dims()
    validator.parallelism = ParallelismConfig(
        context_parallel_degree=2,
        context_parallel_load_balancer="disable",
    )
    validator.config = SimpleNamespace(steps=1)
    validator.loss_fn = loss
    validator._builtin_loss = loss
    validator.dl_config = HuggingFaceTextDataLoaderConfig()
    validator._validation_dataloader = [(input_dict, labels)]
    validator.validation_context = nullcontext
    validator.metrics_processor = SimpleNamespace(log_validation=Mock())

    validator.validate([model], step=1)

    torch.testing.assert_close(
        model.norm.pre_shift_target_counts,
        torch.full((2,), 4, dtype=torch.int64),
    )
    assert input_dict.get("token_mask") is None
    assert model.routing_metadata.token_mask is None
    assert model.routing_metadata.token_labels_mask is None
    validator.metrics_processor.log_validation.assert_called_once()


@pytest.mark.parametrize("has_global_metadata", [False, True])
def test_generic_hidden_hook_uses_global_rows_once(has_global_metadata):
    torch.manual_seed(318)
    batch_rows, global_rows = 2, 4
    mask = torch.tensor([[True, True, False, False], [True, False, True, False]])

    class Owner(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(3, 3, bias=False)
            attach_hidden_z_loss(HiddenZLoss(coef=0.03), self.projection)
            bind_hidden_token_mask(self)

        def forward(self, values, *, batch_metadata):
            return self.projection(values)

    model = Owner()
    state = wire_aux_loss(model, device=torch.device("cpu"))
    state.execution_scale.fill_(batch_rows / global_rows)
    values = torch.randn((batch_rows, 4, 3), requires_grad=True)
    expected_values = values.detach().clone().requires_grad_()
    reference = nn.Linear(3, 3, bias=False)
    reference.load_state_dict(model.projection.state_dict())

    metadata = BatchMetadata(
        token_mask=mask,
    )
    output = model(values, batch_metadata=metadata)
    assert model.projection._hidden_token_mask is None
    output.sum().backward()

    reference_hidden = reference(expected_values)
    (
        reference_hidden.sum()
        + (
            hidden_z_loss(
                reference_hidden,
                coef=0.03,
                token_mask=mask,
            )
            * (reference_hidden.shape[0] / torch.tensor(global_rows))
        )
    ).backward()

    torch.testing.assert_close(values.grad, expected_values.grad, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        model.projection.weight.grad, reference.weight.grad, rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(
        state.totals.sum(),
        (
            hidden_z_loss(
                reference_hidden.detach(),
                coef=0.03,
                token_mask=mask,
            )
            * (reference_hidden.detach().shape[0] / torch.tensor(global_rows))
        ),
        rtol=1e-6,
        atol=1e-7,
    )


def test_hidden_aux_args_keep_mla_fallback_and_expert_invocation_weight():
    model = nn.Module()
    mla = nn.Linear(2, 2)
    expert = nn.Linear(2, 2)
    model.add_module("mla", mla)
    model.add_module("expert", expert)
    declare_aux_loss(mla, "hidden_z_loss.q_latent")
    declare_aux_loss(expert, "hidden_z_loss.w1")
    state = wire_aux_loss(model, device=torch.device("cpu"))
    state.execution_scale.fill_(0.25)

    mla_scale, _ = aux_loss_args(mla, "hidden_z_loss.q_latent")
    assert mla_scale is state.execution_scale
    expert_scale, _ = aux_loss_args(expert, "hidden_z_loss.w1")
    assert expert_scale is state.execution_scale


def _gloo_cp_prepare_worker(rank: int, init_method: str):
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2)
    try:
        from torch.distributed.device_mesh import DeviceMesh

        mesh = DeviceMesh("cpu", torch.arange(2), mesh_dim_names=("cp",))
        mask = torch.ones((1, 8), dtype=torch.bool)
        inputs, labels, _, kwargs = _prepare_context(nn.Identity(), mask, cp_mesh=mesh)

        assert (
            inputs.shape
            == labels.shape
            == kwargs["batch_metadata"].positions.shape
            == mask[:, :4].shape
        )
        assert "batch_metadata" in kwargs
        torch.testing.assert_close(labels, inputs + 100)
        torch.testing.assert_close(kwargs["batch_metadata"].positions, inputs + 200)
        assert kwargs["batch_metadata"].token_mask.all()

        gathered = [torch.empty_like(inputs) for _ in range(2)]
        dist.all_gather(gathered, inputs)
        torch.testing.assert_close(
            torch.cat(gathered, dim=1), torch.arange(8).unsqueeze(0)
        )

        full_inputs = torch.arange(16, dtype=torch.int64).reshape(2, 8)
        full_labels = (full_inputs + 1) % 32
        raw_counts = torch.full((2,), 8, dtype=torch.int64)
        producer_batch = {
            "input": full_inputs,
            "positions": torch.arange(8, dtype=torch.int32).repeat(2, 1),
            "token_mask": torch.ones((2, 8), dtype=torch.bool),
            "pre_shift_target_counts": raw_counts,
        }
        local_inputs, local_labels, _, _ = prepare_decoder_batch(
            producer_batch,
            full_labels,
            [nn.Identity()],
            parallel_dims=SimpleNamespace(cp_enabled=True, get_mesh=lambda _axis: mesh),
            parallelism=ParallelismConfig(
                context_parallel_degree=2,
                context_parallel_load_balancer="disable",
            ),
            device=torch.device("cpu"),
        )
        assert producer_batch["pre_shift_target_counts"] is raw_counts
        torch.testing.assert_close(
            producer_batch["pre_shift_target_counts"],
            torch.full((2,), 8, dtype=torch.int64),
        )

        class TinyLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(32, 4)
                self.head = nn.Linear(4, 32)

            def forward(self, token_ids):
                return self.head(self.embedding(token_ids))

        torch.manual_seed(51)
        local_model = TinyLM()
        reference_model = TinyLM()
        reference_model.load_state_dict(local_model.state_dict())
        local_loss_fn = CrossEntropyLoss.Config().build()
        local_targets = local_loss_fn.pack_targets(
            local_labels, pre_shift_target_counts=raw_counts
        )
        local_loss = local_loss_fn(
            local_model(local_inputs),
            local_targets,
        )
        local_loss.backward()
        reduced_loss = local_loss.detach().clone()
        dist.all_reduce(reduced_loss, op=dist.ReduceOp.SUM)
        for parameter in local_model.parameters():
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)

        reference_loss_fn = CrossEntropyLoss.Config().build()
        reference_targets = reference_loss_fn.pack_targets(
            full_labels, pre_shift_target_counts=raw_counts
        )
        reference_loss = reference_loss_fn(
            reference_model(full_inputs),
            reference_targets,
        )
        reference_loss.backward()
        torch.testing.assert_close(reduced_loss, reference_loss, rtol=1e-6, atol=1e-7)
        for local_parameter, reference_parameter in zip(
            local_model.parameters(), reference_model.parameters(), strict=True
        ):
            torch.testing.assert_close(
                local_parameter.grad,
                reference_parameter.grad,
                rtol=1e-6,
                atol=1e-7,
            )

        class TinyLMWithFinalHidden(TinyLM):
            def __init__(self):
                super().__init__()
                self.norm = nn.Identity()
                self.hidden_coef = 0.013
                attach_final_hidden_z_loss(
                    self.norm,
                    coef=self.hidden_coef,
                    use_forward_hook=False,
                )

            def forward(self, token_ids, token_mask):
                hidden = self.embedding(token_ids)
                self.norm._hidden_token_mask = token_mask
                capture_final_hidden_z_loss(
                    self.norm, hidden, None, coef=self.hidden_coef
                )
                return self.head(hidden)

        torch.manual_seed(91)
        local_model = TinyLMWithFinalHidden()
        reference_model = TinyLMWithFinalHidden()
        reference_model.load_state_dict(local_model.state_dict())
        final_loss_fn = CrossEntropyLoss.Config().build()
        dims = SimpleNamespace(
            pp_enabled=False,
            dp_cp_enabled=False,
            ep_enabled=False,
            tp_enabled=False,
        )
        tracker = AuxLossTracker(
            [local_model],
            parallel_dims=dims,
            device=torch.device("cpu"),
            loss_fn=final_loss_fn,
        )
        tracker.set_execution_scale(1.0)
        tracker.set_target_counts(raw_counts)
        local_targets = final_loss_fn.pack_targets(
            local_labels, pre_shift_target_counts=raw_counts
        )
        local_total = final_loss_fn(
            local_model(local_inputs, None),
            local_targets,
        )
        local_total.backward()
        reduced_total = local_total.detach().clone()
        dist.all_reduce(reduced_total, op=dist.ReduceOp.SUM)
        for parameter in local_model.parameters():
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)

        reference_hidden = reference_model.embedding(full_inputs)
        reference_logits = reference_model.head(reference_hidden)
        reference_ce = F.cross_entropy(
            reference_logits.flatten(0, 1),
            full_labels.flatten(),
            reduction="none",
        ).view_as(full_labels)
        reference_penalty = final_hidden_z_loss(
            reference_hidden,
            raw_counts,
            coef=reference_model.hidden_coef,
            token_mask=torch.ones_like(full_inputs, dtype=torch.bool),
        )
        reference_total = (reference_ce.sum(-1) / raw_counts).sum() / 2
        reference_total = reference_total + reference_penalty
        reference_total.backward()
        torch.testing.assert_close(reduced_total, reference_total, rtol=1e-6, atol=1e-7)
        for local_parameter, reference_parameter in zip(
            local_model.parameters(), reference_model.parameters(), strict=True
        ):
            torch.testing.assert_close(
                local_parameter.grad,
                reference_parameter.grad,
                rtol=1e-6,
                atol=1e-7,
            )
    finally:
        dist.destroy_process_group()


def test_default_all_true_text_batch_is_sharded_on_cpu_gloo(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("CPU Gloo is unavailable")
    mp.spawn(
        _gloo_cp_prepare_worker,
        args=(f"file://{tmp_path / 'cp-init'}",),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("has_global_metadata", [False, True])
def test_final_hidden_capture_tracker_loss_and_gradients_apply_global_rows_once(
    has_global_metadata,
):
    torch.manual_seed(907)
    coef = 0.017
    global_rows = 4
    counts = torch.full((2,), 4, dtype=torch.int64)
    labels = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    mask = torch.ones_like(labels, dtype=torch.bool)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.Identity()
            self.head = nn.Linear(3, 11, bias=False)

    model = Model()
    attach_final_hidden_z_loss(model.norm, coef=coef, use_forward_hook=False)
    loss = CrossEntropyLoss.Config().build()
    tracker = AuxLossTracker(
        [model],
        parallel_dims=SimpleNamespace(
            pp_enabled=False,
            dp_cp_enabled=False,
            ep_enabled=False,
            tp_enabled=False,
        ),
        device=torch.device("cpu"),
        loss_fn=loss,
    )
    tracker.set_execution_scale(2 / global_rows)
    torch.testing.assert_close(
        tracker._states[0].execution_scale, torch.tensor(2 / global_rows)
    )

    hidden = torch.randn((2, 4, 3), requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_head = nn.Linear(3, 11, bias=False)
    reference_head.load_state_dict(model.head.state_dict())
    if has_global_metadata:
        metadata = BatchMetadata(
            token_mask=mask,
            pre_shift_target_counts=counts,
        )
    else:
        model.norm.pre_shift_target_counts = counts
        model.norm._hidden_token_mask = mask
        metadata = None

    capture_final_hidden_z_loss(model.norm, hidden, metadata, coef=coef)
    logits = model.head(hidden)
    actual = loss(
        logits,
        labels,
        batch_metadata=metadata,
    )
    actual.backward()

    reference_logits = reference_head(reference_hidden)
    token_ce = F.cross_entropy(
        reference_logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    ce = (token_ce.sum(dim=-1) / counts).sum() / global_rows
    token_penalty = (
        coef * torch.logsumexp(reference_hidden.float().abs(), dim=-1).square()
    )
    expected_penalty = (token_penalty * mask).sum(dim=-1).div(
        counts
    ).sum() / global_rows
    expected = ce + expected_penalty
    expected.backward()

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        model.head.weight.grad, reference_head.weight.grad, rtol=1e-6, atol=1e-7
    )
    assert model.norm.final_hidden_z_loss_value is None
    with pytest.raises(RuntimeError, match="already consumed"):
        tracker._consume_final_hidden_z_loss()


def test_attached_final_hidden_hook_records_local_mean():
    class Owner(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.Identity()
            attach_final_hidden_z_loss(self.norm, coef=0.02)
            self.norm.pre_shift_target_counts = torch.tensor([3], dtype=torch.int64)
            bind_hidden_token_mask(self)

        def forward(self, hidden, *, batch_metadata):
            return self.norm(hidden)

    owner = Owner()
    hidden = torch.tensor([[[1.0, -2.0], [2.0, 3.0], [-1.0, 2.0]]])
    mask = torch.ones((1, 3), dtype=torch.bool)
    metadata = BatchMetadata(
        token_mask=mask,
    )
    output = owner(hidden, batch_metadata=metadata)
    expected = (0.02 * hidden.float().abs().logsumexp(-1).square()).sum() / 3
    torch.testing.assert_close(output, hidden, rtol=0, atol=0)
    torch.testing.assert_close(
        owner.norm.final_hidden_z_loss_value, expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("initial", [None, 0.0, 2.0])
@pytest.mark.parametrize("fail", [False, True])
def test_validation_restores_deferred_final_hidden_penalty(initial, fail):
    model = nn.Linear(2, 2)
    original = torch.tensor(initial) if initial is not None else None
    model.final_hidden_z_loss_value = original
    loss = CrossEntropyLoss.Config().build()
    context = preserve_sft_validation_state([model], loss)
    if fail:
        with pytest.raises(RuntimeError, match="validation penalty failure"):
            with context:
                model.final_hidden_z_loss_value = torch.tensor(-1.0)
                raise RuntimeError("validation penalty failure")
    else:
        with context:
            model.final_hidden_z_loss_value = torch.tensor(-1.0)
    assert model.final_hidden_z_loss_value is original
    if original is not None:
        torch.testing.assert_close(original, torch.tensor(initial), rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["disable", "headtail"])
@pytest.mark.parametrize("decoder", [False, True])
def test_sft_context_parallel_is_rejected(monkeypatch, layout, decoder):
    from torchtitan.components import batch

    with pytest.raises(ValueError, match="context_parallel_degree=1"):
        batch.prepare_decoder_batch(
            {},
            torch.zeros((2, 8), dtype=torch.long),
            [nn.Identity()],
            parallel_dims=_cp_dims(),
            parallelism=ParallelismConfig(),
            device=torch.device("cpu"),
            sft_mode=True,
        )


def test_no_cp_routing_metadata_preserves_full_masks_and_counts():
    from torchtitan.components import batch

    model = nn.Identity()
    model.router_balance_without_prefix = True
    rows = torch.arange(8).reshape(2, 4)
    labels = torch.tensor([[-100, 2, 3, 4], [5, 6, -100, -100]])
    physical = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
    supervision = torch.tensor([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=torch.bool)
    counts = torch.tensor([3, 2], dtype=torch.int64)
    inputs, targets, _, kwargs = batch.prepare_decoder_batch(
        {
            "input": rows,
            "positions": rows,
            "token_mask": physical,
            "token_labels_mask": supervision,
            "pre_shift_target_counts": counts,
        },
        labels,
        [model],
        parallel_dims=SimpleNamespace(cp_enabled=False),
        parallelism=ParallelismConfig(),
        device=torch.device("cpu"),
        sft_mode=True,
    )
    metadata = kwargs["batch_metadata"]
    assert inputs is rows
    assert targets is labels
    assert metadata.token_mask is physical
    assert metadata.pre_shift_target_counts is counts
    assert metadata.positions is rows
    assert metadata.token_labels_mask is supervision
    assert metadata.token_labels_mask.tolist() == [
        [True, False, True, True],
        [False, True, True, False],
    ]
    assert metadata.mtp_heads == ()
    assert metadata.input_horizon_mask is physical
