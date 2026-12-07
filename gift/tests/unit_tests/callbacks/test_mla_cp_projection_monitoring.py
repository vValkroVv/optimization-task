from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.checkpoint import checkpoint

from torchtitan.callbacks.base import ObserverState
from torchtitan.callbacks.metrics.reducers import ParallelReducer
from torchtitan.callbacks.sources.modelling_source import ModellingSource
from torchtitan.config.schema.callbacks.metrics.sample import (
    MetricConfig,
    ReduceConfig,
    ReduceStageConfig,
    StatOpConfig,
)
from torchtitan.distributed.context_parallel import _apply_ulysses_to_forward
from torchtitan.distributed.embedding import apply_embedding_window
from torchtitan.models.common.attention.linear.sharding import apply_gdn_cp
from torchtitan.models.common.attention.softmax.sharding import apply_mla_latent_cp
from torchtitan.models.common.decoder_blocks.mtp import MTP
from torchtitan.models.common.moe import GroupedExperts
from torchtitan.models.common.nn_modules import Linear
from torchtitan.protocols.batch import (
    BatchMetadata,
    SequenceShard,
    batch_metadata_scope,
    microbatch_metadata_scope,
)


class _MLAProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads = 2
        self.wkv_b = Linear.Config(in_features=3, out_features=4).build()
        generator = torch.Generator().manual_seed(42)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator))

    def forward_latents(self, q, kv_latent, k_pe, *, attention_masks):
        return self.wkv_b(kv_latent)

    def forward(self, x, metadata):
        with batch_metadata_scope(metadata):
            return self.forward_latents(None, x, x[..., :1], attention_masks=None)


def _reference(projection, x, coefficients, *, backward, token_mask):
    out = torch.nn.functional.linear(x, projection.weight, projection.bias)
    values = {"activations_amean/wkv_b_output.0": out}
    if backward:
        grad_x, grad_out = torch.autograd.grad((out * coefficients).sum(), (x, out))
        values["activations_amean/wkv_b_input.0"] = x
        values["activations_gradients_amean/wkv_b_grad_input.0"] = grad_x
        values["activations_gradients_amean/wkv_b_grad_output.0"] = grad_out
    return {
        name: value.detach().abs()[token_mask].flatten()
        for name, value in values.items()
    }


def _check_projection_captures(rank, path, with_mask):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=f"file://{path}",
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        dims = SimpleNamespace(
            get_mesh=lambda _: mesh,
            get_optional_mesh=lambda name: mesh if name == "cp" else None,
        )
        model = _MLAProjection()
        reference = _MLAProjection()
        apply_mla_latent_cp(model, cp_mesh=mesh)
        coefficients = torch.tensor([1.0, -3.0, 2.0, 4.0])
        local_coefficients = coefficients[rank * 2 : (rank + 1) * 2]
        for backward in (False, True):
            source = ModellingSource(
                ModellingSource.Config(
                    include_patterns=["wkv_b"],
                    capture_inputs=backward,
                    capture_backward=backward,
                    capture_grad_inputs=backward,
                    metrics=[
                        MetricConfig(
                            name="amean",
                            pipeline=[StatOpConfig(op="abs"), StatOpConfig(op="mean")],
                            reduce=ReduceConfig(stages=[ReduceStageConfig(op="mean")]),
                        )
                    ],
                )
            )
            source.reducer = ParallelReducer(dims)
            source.active = True
            state = ObserverState(
                event=None,
                step=2,
                model_parts=(model,),
                parallel_dims=dims,
                device=torch.device("cpu"),
                config=None,
            )
            source.fit_start(state)
            source.batch_start(state)
            expected: dict[str, list[torch.Tensor]] = {}
            losses = []
            inputs = []
            for rows, width in ((1, 3), (2, 2)):
                num_tokens = rows * width
                flat = (
                    torch.arange(12, dtype=torch.float32).reshape(1, 4, 3) / num_tokens
                )
                x = flat[:, rank * 2 : (rank + 1) * 2].clone().requires_grad_()
                mask = torch.arange(4) < num_tokens
                local_mask = full_mask = None
                if with_mask:
                    mask[1 if rows == 1 else 2] = False
                    full_mask = mask.view(1, -1)
                    local_mask = full_mask[:, rank * 2 : (rank + 1) * 2]
                metadata = BatchMetadata(
                    token_mask=local_mask,
                    cp_full_token_mask=full_mask,
                    num_valid_tokens=int(mask.sum()) if with_mask else None,
                    sequence_shape=(rows, width),
                    sequence_shard=SequenceShard(
                        rank * 2, 2, min(2, num_tokens - rank * 2)
                    ),
                )
                y = (
                    checkpoint(model, x, metadata, use_reentrant=False)
                    if backward
                    else model(x, metadata)
                )
                losses.append((y * local_coefficients).sum() + 7 * x.sum())
                inputs.append(x)
                original = (
                    flat[:, :num_tokens]
                    .reshape(rows, width, 3)
                    .clone()
                    .requires_grad_()
                )
                for name, value in _reference(
                    reference.wkv_b,
                    original,
                    coefficients,
                    backward=backward,
                    token_mask=mask[:num_tokens].view(rows, width),
                ).items():
                    expected.setdefault(name, []).append(value)

            if backward:
                # The executor scope is deliberately unrelated to both forward calls.
                with microbatch_metadata_scope(BatchMetadata(sequence_shape=(5, 5))):
                    sum(losses).backward()
                grad = coefficients @ reference.wkv_b.weight + 7
                for x in inputs:
                    torch.testing.assert_close(x.grad, grad.expand_as(x))
            source.batch_end(state)
            actual = {record.name: record.value for record in source.drain()}
            assert actual.keys() == expected.keys()
            for name, values in expected.items():
                torch.testing.assert_close(
                    actual[name], torch.cat(values).mean(), msg=name
                )
            source.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("with_mask", [False, True])
def test_mla_cp_uses_projection_layout_for_forward_and_delayed_backward(
    tmp_path, with_mask
):
    mp.spawn(
        _check_projection_captures, args=(str(tmp_path / "c10d"), with_mask), nprocs=2
    )


def test_attention_adapters_declare_layout_used_by_monitor(monkeypatch):
    mesh = SimpleNamespace(
        ndim=1,
        mesh_dim_names=("cp",),
        size=lambda: 2,
        get_local_rank=lambda: 0,
        get_group=lambda: SimpleNamespace(group_name="cp"),
    )
    attention = nn.Identity()
    _apply_ulysses_to_forward(attention, mesh, use_latent=True)
    gdn = SimpleNamespace(
        qkv=nn.Identity(), scan=nn.Identity(), num_k_heads=4, num_v_heads=4
    )
    gdn.qkv.convolve = lambda *args: None
    apply_gdn_cp(gdn, cp_mesh=mesh, mode="fla")
    assert not hasattr(gdn.qkv, "_cp_activation_layout")
    apply_gdn_cp(gdn, cp_mesh=mesh, mode="a2a")

    source = ModellingSource(ModellingSource.Config(output="all_tensors"))
    source.active = True
    source.reducer = ParallelReducer(SimpleNamespace(get_optional_mesh=lambda _: mesh))
    samples = []
    monkeypatch.setattr(source, "_record", lambda sample, **_: samples.append(sample))
    local = torch.zeros(1, 2, 4, 8)
    heads = torch.zeros(1, 4, 2, 8)
    metadata = BatchMetadata(
        sequence_shape=(1, 3), sequence_shard=SequenceShard(0, 2, 2)
    )
    with microbatch_metadata_scope(metadata):
        source._capture(
            attention,
            "inner_attention",
            (local, heads, heads),
            role="input",
            metadata=metadata,
        )
        source._capture(
            gdn.qkv, "qkv", (heads, heads, heads), role="grad_output", metadata=metadata
        )

    assert len(samples) == 6
    assert samples[0].cp_shard.batch_dim == 0
    assert samples[0].cp_shard.dim == 1
    for sample in samples[1:]:
        assert sample.cp_shard.dim == 2
        assert sample.cp_shard.logical_shape == (1, 3, 4, 8)
        assert sample.value.shape == (1, 3, 2, 8)


@pytest.mark.parametrize("separate_tail", [False, True])
def test_mtp_declares_window_and_head_axis_for_monitor(monkeypatch, separate_tail):
    from torchtitan.callbacks.sources import modelling_source

    mesh = SimpleNamespace(size=lambda: 2)
    source = ModellingSource(ModellingSource.Config(output="all_tensors"))
    source.active = True
    source.reducer = ParallelReducer(SimpleNamespace(get_optional_mesh=lambda _: mesh))
    samples = []
    monkeypatch.setattr(source, "_record", lambda sample, **_: samples.append(sample))
    mtp = MTP.__new__(MTP)
    nn.Module.__init__(mtp)

    local = torch.ones(1, 2, 4)
    tail = torch.ones(1, 2, 4) * 2
    window = local if separate_tail else torch.cat((local, tail), dim=1)
    rope = torch.zeros(8, 2)
    inputs = (local, window, rope, None, tail if separate_tail else None)

    def fold(grad, lookahead, reducer):
        torch.testing.assert_close(grad, local)
        torch.testing.assert_close(lookahead, tail)
        return grad + lookahead

    monkeypatch.setattr(modelling_source, "fold_mtp_grad", fold)
    metadata = BatchMetadata(
        sequence_shape=(1, 3), sequence_shard=SequenceShard(0, 2, 2)
    )
    with microbatch_metadata_scope(metadata):
        source._capture(mtp, "mtp", inputs, role="input", metadata=metadata)
        source._capture(mtp, "mtp", inputs, role="grad_input", metadata=metadata)
        source._capture(
            mtp, "mtp", torch.zeros(3, 1, 2, 4), role="output", metadata=metadata
        )

    assert len(samples) == 7
    torch.testing.assert_close(samples[1].value, local)
    assert samples[2].replica_group == "cp"
    torch.testing.assert_close(samples[4].value, local + tail)
    assert samples[5].replica_group == "cp"
    assert samples[6].axes.names == ("head", "batch", "sequence", "hidden")
    assert samples[6].cp_shard.batch_dim == 1
    assert samples[6].cp_shard.dim == 2


def test_embedding_window_declares_local_reference(monkeypatch):
    from torchtitan.callbacks.sources import modelling_source

    mesh = SimpleNamespace(size=lambda: 2)
    source = ModellingSource(
        ModellingSource.Config(capture_inputs=True, capture_backward=True)
    )
    source.active = True
    source.reducer = ParallelReducer(SimpleNamespace(get_optional_mesh=lambda _: mesh))
    samples = []
    monkeypatch.setattr(source, "_record", lambda sample, **_: samples.append(sample))
    monkeypatch.setattr(
        modelling_source, "fold_mtp_grad", lambda local, tail, _: local + tail
    )
    embedding = nn.Embedding(8, 4)
    apply_embedding_window(embedding)
    source._targets = [("embedding", embedding)]
    source._attach_hooks()

    ids = torch.tensor([[1, 2, 3]])
    reference = ids[:, :2]
    output = embedding(ids, reference=reference, output_length=4)
    output.sum().backward()
    source.close()

    assert len(samples) == 3
    torch.testing.assert_close(samples[0].value, reference)
    torch.testing.assert_close(samples[1].value, output[:, :2])
    torch.testing.assert_close(samples[2].value, torch.full((1, 2, 4), 2.0))


def test_experts_declare_additive_counts(monkeypatch):
    from torchtitan.callbacks.sources import modelling_source

    mesh = SimpleNamespace(size=lambda: 2)
    source = ModellingSource(ModellingSource.Config(output="all_tensors"))
    source.active = True
    source.reducer = ParallelReducer(SimpleNamespace(get_optional_mesh=lambda _: mesh))
    samples = []
    monkeypatch.setattr(source, "_record", lambda sample, **_: samples.append(sample))
    monkeypatch.setattr(
        modelling_source, "sum_cp_values", lambda values, _: (2 * values[0],)
    )
    experts = GroupedExperts.__new__(GroupedExperts)
    nn.Module.__init__(experts)
    tokens = torch.zeros(1, 2, 4)
    counts = torch.tensor([2, 3])
    source._capture(
        experts, "experts", (tokens, None, None, counts), role="input", metadata=None
    )
    assert len(samples) == 1
    assert samples[0].cp_shard.dim == 1
    source._flush_captures()
    assert len(samples) == 2
    assert samples[1].replica_group == "cp"
    torch.testing.assert_close(samples[1].value, 2 * counts)
