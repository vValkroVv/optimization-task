"""Training-mode restrictions and SFT topology limits at the config boundary."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

import torchtitan.trainer as trainer_module
from tests.integration_tests.features import build_features_test_list
from tests.integration_tests.h100 import build_h100_tests_list
from torchtitan.config import load_document
from torchtitan.config.build import build_trainer_config
from torchtitan.config.configs import ParallelismConfig
from torchtitan.config.pre_submit import run_pre_submit
from torchtitan.config.schema.distributed.parallelism import (
    resolve_data_parallel_shard_degree,
)
from torchtitan.config.validation import ValidationContext, validate_config_tree
from torchtitan.trainer import Trainer

FULL_DTENSOR_ERROR = (
    "Training requires full_dtensor=False; full_dtensor=True is unsupported."
)


_NON_SFT_PARALLELISM = (
    ("llama3_debug.yaml", (("parallelism.tensor_parallel_degree", "2"),)),
    (
        "llama3_debug_varlen_attn.yaml",
        (
            ("parallelism.context_parallel.degree", "2"),
            ("parallelism.context_parallel.attention_mode", "a2a"),
        ),
    ),
)


@pytest.mark.parametrize("experiment,overrides", _NON_SFT_PARALLELISM)
def test_non_sft_config_and_pre_submit_accept_parallel_degrees(experiment, overrides):
    result = run_pre_submit(
        "configs/experiments/" + experiment,
        list(overrides),
        world_size=2,
    )
    assert result.ok, result.report.errors


@pytest.mark.parametrize("axis", ["tp", "cp"])
def test_shared_geometry_resolves_non_sft_degree(axis):
    degrees = dict(dp_replicate=1, dp_shard=-1, tp=1, cp=1, pp=1, ep=1)
    degrees[axis] = 2
    assert resolve_data_parallel_shard_degree(**degrees, world_size=4) == 2


@pytest.mark.parametrize("producer", ["dataloader", "validator.dataloader"])
@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("tensor_parallel_degree", "2", "tensor_parallel_degree=1"),
        (
            "context_parallel.degree",
            "2",
            "SFT CP requires padding_multiple divisible by 2",
        ),
        ("full_dtensor", "true", "full_dtensor=True is unsupported"),
    ],
)
def test_sft_training_and_validation_reject_unsupported_topology(
    producer, field, value, expected
):
    overrides = [
        (producer, "{type: streaming_text, sft_mode: true}"),
        (producer + ".dataset", "{}"),
        (producer + ".padding_multiple", "1"),
        ("validator.enable", "true"),
        ("model.config.tok_embeddings.zero_padded_inputs", "true"),
    ]
    if producer == "dataloader":
        overrides.extend(
            [
                ("validator.dataloader.type", "streaming_text"),
                ("validator.dataloader.sft_mode", "true"),
                ("validator.dataloader.dataset", "{}"),
            ]
        )
    supported = run_pre_submit("configs/experiments/llama3_debug.yaml", overrides)
    assert supported.ok, supported.report.errors
    rejected = run_pre_submit(
        "configs/experiments/llama3_debug.yaml",
        [*overrides, ("parallelism." + field, value)],
    )
    assert not rejected.ok
    expected_detail = {
        "full_dtensor": FULL_DTENSOR_ERROR,
        "context_parallel.degree": expected,
    }.get(field, f"SFT data requires {expected}")
    # TrainerConfig.__post_init__ rejects this during decode; pre-submit keeps
    # its top-level type prefix as an empty-path issue message.
    expected_message = f"TrainerConfig: {expected_detail}"
    assert ("", expected_message) in {
        (error.path, error.message) for error in rejected.report.errors
    }


@pytest.mark.parametrize("producer", ["dataloader", "validator.dataloader"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("tensor_parallel_degree", 2),
        ("context_parallel.degree", 2),
        ("full_dtensor", True),
    ],
)
def test_validation_rechecks_sft_topology_after_mutation(producer, field, value):
    document, _ = load_document(
        "configs/experiments/llama3_debug.yaml",
        [
            (producer, "{type: streaming_text, sft_mode: true}"),
            (producer + ".dataset", "{}"),
            (producer + ".padding_multiple", "1"),
            ("validator.enable", "true"),
            ("model.config.tok_embeddings.zero_padded_inputs", "true"),
        ],
    )
    config = build_trainer_config(document, with_model_spec=False)
    if field == "context_parallel.degree":
        config.parallelism.context_parallel.degree = value
        expected = "SFT CP requires padding_multiple divisible by 2"
    else:
        setattr(config.parallelism, field, value)
        expected = (
            FULL_DTENSOR_ERROR
            if field == "full_dtensor"
            else f"SFT data requires {field}=1"
        )
    with pytest.raises(ValueError, match=expected):
        config.validate_parallelism()
    report = validate_config_tree(config, ValidationContext(stage="pre_submit"))
    assert any(expected in error.message for error in report.errors)


def test_parallelism_config_true_remains_constructible_for_internal_dtensor():
    assert ParallelismConfig(full_dtensor=True).full_dtensor


def test_pretraining_full_dtensor_true_is_rejected_by_pre_submit():
    assert ParallelismConfig(full_dtensor=True).full_dtensor
    result = run_pre_submit(
        "configs/experiments/llama3_debug.yaml",
        [
            ("parallelism.full_dtensor", "true"),
        ],
    )
    assert not result.ok
    assert any(FULL_DTENSOR_ERROR in error.message for error in result.report.errors)


def test_validation_rejects_mutated_pretraining_full_dtensor_true():
    document, _ = load_document("configs/experiments/llama3_debug.yaml")
    config = build_trainer_config(document, with_model_spec=False)
    config.parallelism.full_dtensor = True

    report = validate_config_tree(config, ValidationContext(stage="pre_submit"))

    assert any(FULL_DTENSOR_ERROR in error.message for error in report.errors)


def test_trainer_rejects_mutated_pretraining_full_dtensor_before_device_setup(
    monkeypatch,
):
    document, _ = load_document("configs/experiments/llama3_debug.yaml")
    config = build_trainer_config(document, with_model_spec=False)
    config.parallelism.full_dtensor = True
    config.model_spec = SimpleNamespace(model=object(), name="unused", flavor="unused")

    class DeviceModule:
        @staticmethod
        def set_device(device):
            pytest.fail(
                "Trainer reached device setup before rejecting full_dtensor=True"
            )

    monkeypatch.setattr(trainer_module.utils, "device_module", DeviceModule())
    monkeypatch.setattr(trainer_module.utils, "device_type", "cpu")
    monkeypatch.setattr(
        trainer_module, "build_sharding_backend", lambda *args, **kwargs: None
    )
    monkeypatch.setenv("LOCAL_RANK", "0")

    with pytest.raises(
        ValueError,
        match=FULL_DTENSOR_ERROR,
    ):
        Trainer(config)


@pytest.mark.parametrize("experiment,overrides", _NON_SFT_PARALLELISM)
def test_config_check_cli_accepts_non_sft_topology(experiment, overrides):
    result = subprocess.run(
        [
            sys.executable,
            "scripts/config_check.py",
            "configs/experiments/" + experiment,
            *[arg for path, value in overrides for arg in (f"--{path}", value)],
            "--parallelism.full_dtensor",
            "false",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_config_check_cli_rejects_pretraining_full_dtensor_true():
    result = subprocess.run(
        [
            sys.executable,
            "scripts/config_check.py",
            "configs/experiments/llama3_debug.yaml",
            "--parallelism.full_dtensor",
            "true",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0, result.stdout
    assert FULL_DTENSOR_ERROR in result.stdout + result.stderr


def test_features_builder_selects_varlen_a2a_for_cp():
    rows = build_features_test_list()
    context_parallel_variants = [
        variant
        for row in rows
        for variant in row.override_args
        if any(
            arg.startswith("--parallelism.context_parallel.degree") for arg in variant
        )
    ]

    assert context_parallel_variants
    assert all(
        not any(arg.startswith("--parallelism.full_dtensor") for arg in variant)
        for row in rows
        for variant in row.override_args
    )
    assert all(
        variant[0] == "--config-file configs/experiments/llama3_debug_varlen_attn.yaml"
        and "--parallelism.context_parallel.attention_mode a2a" in variant
        for variant in context_parallel_variants
    )


def test_cp_training_and_validation_accept_aligned_sft_padding():
    result = run_pre_submit(
        "configs/experiments/llama3_debug_varlen_attn.yaml",
        [
            ("parallelism.context_parallel.degree", "2"),
            ("parallelism.context_parallel.attention_mode", "a2a"),
            ("model.config.tok_embeddings.zero_padded_inputs", "true"),
            ("validator.enable", "true"),
            *[
                (
                    section,
                    "{type: streaming_text, sft_mode: true, padding_multiple: 2, dataset: {}}",
                )
                for section in ("dataloader", "validator.dataloader")
            ],
        ],
        world_size=2,
    )
    assert result.ok, result.report.errors


def test_h100_symmetric_memory_builder_keeps_symmetric_memory_override():
    row = next(
        test for test in build_h100_tests_list() if test.test_name == "fsdp_symm_mem"
    )

    assert row.override_args == [
        ["--parallelism.enable_fsdp_symm_mem"],
    ]
    assert all(
        not any(arg.startswith("--parallelism.full_dtensor") for arg in variant)
        for test in build_h100_tests_list()
        for variant in test.override_args
    )


def test_pre_submit_accepts_dp_pp_ep():
    result = run_pre_submit(
        "configs/experiments/gift_moe_debug.yaml",
        [
            ("parallelism.data_parallel_replicate_degree", "2"),
            ("parallelism.data_parallel_shard_degree", "4"),
            ("parallelism.pipeline_parallel_degree", "2"),
            ("parallelism.expert_parallel_degree", "4"),
        ],
        world_size=16,
    )
    assert result.ok, result.report.errors
