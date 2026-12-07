"""Trainer model metadata survives real pipeline module partitioning."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("pp_rank", [0, 1], ids=["first_nonlast", "last"])
@pytest.mark.usefixtures("gated_rmsnorm_build")
def test_trainer_init_keeps_mtp_head_count_after_real_pipeline_split(
    monkeypatch, pp_rank
):
    from torchtitan import trainer as trainer_module
    from torchtitan.distributed.pipeline_parallel import (
        _generate_fqn_per_model_part,
        _partition_segments,
        _split_module,
    )
    from torchtitan.models.common.decoder_blocks import Decoder

    from tests.unit_tests.sft_config_helpers import gift_3_5_debugmodel_sft_packed

    config = gift_3_5_debugmodel_sft_packed(num_mtp=2)
    config.parallelism = replace(config.parallelism, pipeline_parallel_degree=2)
    config.training = replace(config.training, seq_len=8)
    config.dataloader.packed_sft = False
    model_config = config.model_spec.model

    def pipeline_split(model, *, parallel_dims, **kwargs):
        rank = parallel_dims.get_mesh("pp").get_local_rank()
        stem, body, output, _ = _partition_segments(model)
        stage_names = _generate_fqn_per_model_part(
            2,
            body,
            input_module_fqns=stem,
            output_module_fqns=output,
        )
        return (
            SimpleNamespace(),
            [_split_module(model, stage_names[rank])],
            rank == 0,
            rank == 1,
        )

    config.model_spec = replace(
        config.model_spec,
        model=model_config,
        pipelining_fn=pipeline_split,
        parallelize_fn=lambda model, **kwargs: model,
    )

    pp_mesh = SimpleNamespace(get_local_rank=lambda: pp_rank, size=lambda: 2)
    parallel_dims = SimpleNamespace(
        dp_enabled=False,
        cp_enabled=False,
        pp_enabled=True,
        ep_enabled=False,
        get_mesh=lambda name: pp_mesh,
        get_optional_mesh=lambda name: None,
    )
    metrics = SimpleNamespace(
        color=SimpleNamespace(blue="", red="", reset=""),
        peak_flops=1.0,
        fp8_flops_fraction=0.0,
    )
    reached_aux_tracker = []

    class ReachedAuxTrackerError(Exception):
        pass

    class InspectAuxLossTracker:
        def __init__(self, model_parts, **kwargs):
            assert len(model_parts) == 1
            part = model_parts[0]
            assert isinstance(part, Decoder)
            assert part._num_mtp_heads == 2
            if pp_rank == 0:
                assert part.lm_head is None
            else:
                assert part.lm_head is not None
            reached_aux_tracker.append(part)
            raise ReachedAuxTrackerError("auxiliary tracker reached")

    backend = SimpleNamespace(weight_init_context=lambda module: nullcontext())
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(trainer_module.utils, "device_type", "cpu")
    monkeypatch.setattr(
        trainer_module.utils,
        "device_module",
        SimpleNamespace(set_device=lambda device: None),
    )
    monkeypatch.setattr(
        trainer_module.utils, "GarbageCollection", lambda **kwargs: None
    )
    monkeypatch.setattr(
        trainer_module.dist_utils, "set_determinism", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        trainer_module.Trainer,
        "init_distributed",
        lambda self: parallel_dims,
        raising=False,
    )
    monkeypatch.setattr(
        trainer_module, "build_sharding_backend", lambda *args, **kwargs: backend
    )
    monkeypatch.setattr(trainer_module, "has_quantization", lambda model_config: False)
    monkeypatch.setattr(trainer_module, "fp8_flops_fraction", lambda *args: 0.0)
    monkeypatch.setattr(trainer_module, "device_capacity_report", lambda: (0, 0.0))
    monkeypatch.setattr(trainer_module, "ensure_pp_loss_visible", lambda **kwargs: None)
    monkeypatch.setattr(
        Decoder,
        "get_nparams_and_flops",
        classmethod(lambda cls, *args: (1, 1)),
    )
    monkeypatch.setattr(
        type(config.metrics),
        "build",
        lambda self, **kwargs: metrics,
    )
    monkeypatch.setattr(trainer_module, "AuxLossTracker", InspectAuxLossTracker)

    with pytest.raises(ReachedAuxTrackerError, match="auxiliary tracker reached"):
        trainer_module.Trainer(config)
    assert len(reached_aux_tracker) == 1
