"""Check the packed Decoder boundary with actual CPU context-parallel ranks."""

from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from torchtitan.components.aux_loss import AuxLossTracker
from torchtitan.components.batch import prepare_decoder_batch
from torchtitan.components.loss import CrossEntropyLoss, IGNORE_INDEX
from torchtitan.components.sft_state import preserve_sft_validation_state
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.config import CPConfig, ParallelismConfig
from torchtitan.config.schema.models.common.attention.softmax.mla import MLAConfig
from torchtitan.config.schema.models.common.cross_section import model_fits_parallelism
from torchtitan.config.schema.models.common.moe.moe import MoEConfig
from torchtitan.distributed.mtp_sequence import shift_sequence
from torchtitan.distributed.mtp_sequence_p2p import (
    finish_sequence_p2p,
    start_sequence_p2p,
)
from torchtitan.models.common.attention import AttentionMaskKind, MaskType
from torchtitan.models.common.final_hidden_z_loss import attach_final_hidden_z_loss
from torchtitan.models.common.regularization import HiddenZLoss, attach_hidden_z_loss
from torchtitan.protocols.batch import SequenceShard, batch_metadata_scope

from tests.unit_tests.sft_config_helpers import _load_experiment


@pytest.mark.parametrize(
    "recipe", ["llama3_debug_varlen_attn", "gift_3_5_debug_varlen"]
)
def test_packed_decoder_configs_accept_cp_with_hidden_losses(recipe):
    parallelism = ParallelismConfig(
        context_parallel=CPConfig(degree=2, attention_mode="a2a")
    )
    model = _load_experiment(recipe).model_spec.model
    model.tok_embeddings.padding_idx = 0
    model.hidden_z_loss_eps = 0.01
    if recipe == "gift_3_5_debug_varlen":
        assert list(model.traverse(MoEConfig))
        mla_modules = [config for _, config, _, _ in model.traverse(MLAConfig)]
        assert mla_modules
        mla_modules[0].kv_latent_hidden_z_loss_coef = 0.01

    assert not model_fits_parallelism(model, parallelism)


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


def test_hf_text_produces_row_counts_without_a_physical_mask(monkeypatch):
    inputs, labels = _hf_text_batch(monkeypatch)

    assert inputs.get("token_mask") is None
    torch.testing.assert_close(
        inputs["pre_shift_target_counts"],
        torch.full((2,), labels.shape[1], dtype=torch.int64),
    )


class _BoundaryDecoder(nn.Module):
    attention_config = SimpleNamespace(
        mask_type=MaskType.BLOCK_CAUSAL,
        attention_mask_kind=AttentionMaskKind.VARLEN,
    )
    _needs_token_labels_mask = True
    _needs_mtp_horizons = True

    def __init__(self, *, num_mtp_heads=0):
        super().__init__()
        self._num_mtp_heads = num_mtp_heads
        self.embedding = nn.Embedding(32, 4)
        self.norm = nn.Identity()
        self.head = nn.Linear(4, 32)
        self.hidden_coef = 0.013
        attach_final_hidden_z_loss(self.norm, coef=self.hidden_coef)

    def forward(self, tokens, *, batch_metadata):
        with batch_metadata_scope(batch_metadata):
            return self.head(self.norm(self.embedding(tokens)))


def _prepare(batch, labels, model, mesh, *, sft_mode, mtp_mode="extra_tokens"):
    degree = mesh.size() if mesh is not None else 1
    return prepare_decoder_batch(
        batch,
        labels,
        [model],
        parallel_dims=SimpleNamespace(
            cp_enabled=degree > 1, cp=degree, get_mesh=lambda _axis: mesh
        ),
        parallelism=ParallelismConfig(
            context_parallel=CPConfig(
                degree=degree, attention_mode="a2a", mtp_mode=mtp_mode
            ),
        ),
        needs_hidden_z_weights=True,
        needs_final_hidden_z_weights=True,
        sft_mode=sft_mode,
        pad_token_id=0,
    )


@pytest.mark.parametrize("counts", [torch.tensor([2]), torch.tensor([2.0, 3.0])])
def test_cp_checks_malformed_row_counts_before_sharding(counts):
    mesh = SimpleNamespace(size=lambda: 2)
    tokens = torch.arange(8).view(2, 4)
    with pytest.raises(ValueError, match="pre_shift_target_counts must be int64"):
        _prepare(
            {"input": tokens, "positions": tokens, "pre_shift_target_counts": counts},
            tokens + 1,
            _BoundaryDecoder(),
            mesh,
            sft_mode=False,
        )


def _check_packed_loss(mesh, *, sft_mode):
    tokens = torch.arange(1, 9).view(2, 4)
    positions = torch.tensor([[0, 1, 2, 3], [0, 1, 0, 1]], dtype=torch.int32)
    labels = tokens + 1
    physical = torch.ones_like(tokens, dtype=torch.bool)
    counts = torch.tensor([4, 4])
    batch = {"input": tokens, "positions": positions}
    if sft_mode:
        physical[1, 3] = False
        labels[0, :2] = IGNORE_INDEX
        labels[1, 2:] = IGNORE_INDEX
        counts = torch.tensor([2, 1])
        batch.update(token_mask=physical, token_labels_mask=labels != IGNORE_INDEX)
    batch["pre_shift_target_counts"] = counts

    torch.manual_seed(51)
    model = _BoundaryDecoder()
    reference = deepcopy(model)
    intermediate_coef = 0.021
    attach_hidden_z_loss(HiddenZLoss(coef=intermediate_coef), model.embedding)
    loss = CrossEntropyLoss.Config().build()
    tracker = AuxLossTracker(
        [model],
        parallel_dims=SimpleNamespace(pp_enabled=False),
        device=torch.device("cpu"),
        loss_fn=loss,
    )
    execution_scale = 0.5
    tracker.set_execution_scale(execution_scale)
    local_tokens, local_labels, extra, kwargs = _prepare(
        batch, labels, model, mesh, sft_mode=sft_mode
    )
    assert not extra
    assert batch["pre_shift_target_counts"] is counts
    metadata = kwargs["batch_metadata"]
    padding = -tokens.numel() % mesh.size()
    length = (tokens.numel() + padding) // mesh.size()
    offset = mesh.get_local_rank() * length
    assert metadata.sequence_shape == tokens.shape
    assert metadata.sequence_shard == SequenceShard(
        offset=offset, length=length, valid_length=min(length, tokens.numel() - offset)
    )
    assert kwargs["attention_masks"].cu_seq_q_cpu.tolist() == [0, 4, 6, 8 + padding]

    def local(field, pad_value):
        return F.pad(field.reshape(1, -1), (0, padding), value=pad_value)[
            :, offset : offset + length
        ]

    torch.testing.assert_close(local_tokens, local(tokens, 0))
    torch.testing.assert_close(local_labels, local(labels, IGNORE_INDEX))
    torch.testing.assert_close(metadata.positions, local(positions, 0))
    if sft_mode or padding:
        torch.testing.assert_close(metadata.token_mask, local(physical, False))
    else:
        assert metadata.token_mask is None
    if sft_mode:
        torch.testing.assert_close(
            metadata.token_labels_mask, local(labels != IGNORE_INDEX, False)
        )
    denominator = counts[:, None] * tokens.size(0)
    torch.testing.assert_close(
        metadata.ce_weights, local((labels != IGNORE_INDEX) / denominator, 0.0)
    )
    intermediate_weights = physical / (physical.sum(-1, keepdim=True) * tokens.size(0))
    torch.testing.assert_close(
        metadata.hidden_z_weights.intermediate, local(intermediate_weights, 0.0)
    )

    actual = loss(
        model(local_tokens, batch_metadata=metadata),
        local_labels,
        batch_metadata=metadata,
    )
    assert model.norm.final_hidden_z_loss_value is None
    actual.backward()
    total = actual.detach().clone()
    dist.all_reduce(total)
    for param in model.parameters():
        dist.all_reduce(param.grad)

    hidden = reference.embedding(tokens)
    logits = reference.head(hidden)
    ce = F.cross_entropy(
        logits.flatten(0, 1), labels.flatten(), reduction="none"
    ).view_as(labels)
    hidden_z = hidden.abs().logsumexp(-1).square()
    penalty = reference.hidden_coef * hidden_z
    expected = ((ce + penalty * physical) / denominator).sum() * execution_scale
    torch.testing.assert_close(total, expected)
    intermediate = intermediate_coef * (hidden_z * intermediate_weights).sum()
    (expected + intermediate * execution_scale).backward()
    for param, expected_param in zip(
        model.parameters(), reference.parameters(), strict=True
    ):
        torch.testing.assert_close(param.grad, expected_param.grad)


def _check_mtp_modes(mesh):
    # The first document crosses a shard boundary at CP2 and CP3. The second
    # document starts mid-row and ends with a physical padding token.
    tokens = torch.arange(1, 11).unsqueeze(0)
    positions = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3]], dtype=torch.int32)
    physical = torch.ones_like(tokens, dtype=torch.bool)
    physical[0, -1] = False
    labels = (tokens + 1).masked_fill(~physical, IGNORE_INDEX)
    batch = {
        "input": tokens,
        "positions": positions,
        "token_mask": physical,
        "pre_shift_target_counts": torch.tensor([9]),
    }

    model = _BoundaryDecoder(num_mtp_heads=2)
    _, _, _, unsharded = _prepare(batch, labels, model, None, sft_mode=False)
    reference = unsharded["batch_metadata"]

    for mode in ("extra_tokens", "p2p"):
        local_tokens, _, _, kwargs = _prepare(
            batch, labels, model, mesh, sft_mode=False, mtp_mode=mode
        )
        metadata = kwargs["batch_metadata"]
        shard = metadata.sequence_shard
        lookahead = kwargs["mtp_batch"]
        assert lookahead.non_mtp_seq_length == shard.length
        assert lookahead.positions.shape == (1, shard.length + 2)
        assert metadata.mtp_loss is not None
        padding = -tokens.numel() % mesh.size()
        indices = slice(shard.offset, shard.offset + shard.length)

        for actual, expected, pad_value in (
            (metadata.mtp_loss.targets, reference.mtp_loss.targets, IGNORE_INDEX),
            (metadata.mtp_loss.ce_weights, reference.mtp_loss.ce_weights, 0.0),
        ):
            padded = F.pad(
                expected.reshape(1, -1, 3), (0, 0, 0, padding), value=pad_value
            )
            torch.testing.assert_close(actual, padded[:, indices])
        for local_head, full_head in zip(
            metadata.mtp_heads, reference.mtp_heads, strict=True
        ):
            padded = F.pad(full_head.input_horizon_mask.reshape(1, -1), (0, padding))
            torch.testing.assert_close(
                local_head.input_horizon_mask, padded[:, indices]
            )

        # Treat token IDs as scalar embeddings so cross-rank transfers have an
        # exact document-aware shift oracle.
        if mode == "extra_tokens":
            assert lookahead.input_ids is not None
            window = F.pad(
                lookahead.input_ids,
                (0, lookahead.positions.size(1) - lookahead.input_ids.size(1)),
            )
        else:
            assert lookahead.input_ids is None
            base, pending = start_sequence_p2p(
                local_tokens.float().unsqueeze(-1).requires_grad_(),
                lookahead,
                cp_mesh=mesh,
            )
            base, tail = finish_sequence_p2p(base, pending)
            window = torch.cat((base, tail), dim=1).squeeze(-1).to(tokens.dtype)

        for head in (1, 2):
            shifted = shift_sequence(window, head, positions=lookahead.positions)
            actual = shifted[:, : shard.length].masked_fill(
                lookahead.positions[:, : shard.length] == -1, 0
            )
            expected = torch.cat(
                [
                    F.pad(document[:, head:], (0, head))
                    for document in tokens.masked_fill(~physical, 0).split(
                        (6, 4), dim=1
                    )
                ],
                dim=1,
            )
            padded = F.pad(expected.reshape(1, -1), (0, padding))
            torch.testing.assert_close(actual, padded[:, indices], rtol=0, atol=0)


def _check_packed_decoder(rank, world_size, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("cp",))
        _check_packed_loss(mesh, sft_mode=False)
        _check_packed_loss(mesh, sft_mode=True)
        _check_mtp_modes(mesh)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("world_size", [2, 3], ids=["cp2", "cp3"])
def test_packed_decoder_loss_and_mtp_across_cp_shards(tmp_path, world_size):
    mp.spawn(
        _check_packed_decoder,
        args=(world_size, str(tmp_path / "rendezvous")),
        nprocs=world_size,
        join=True,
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
