# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import dataclasses
import os

from tests.integration_tests import OverrideDefinitions


def _use_varlen_attention_for_context_parallel(
    t: OverrideDefinitions,
) -> OverrideDefinitions:
    """Run decoder CP variants with the packed VARLEN a2a adapter."""
    new_args = []
    uses_cp = False
    for variant in t.override_args:
        prefix: list[str] = []
        if any(
            arg.startswith("--parallelism.context_parallel.degree") for arg in variant
        ):
            uses_cp = True
            prefix.extend(
                (
                    "--config-file configs/experiments/llama3_debug_varlen_attn.yaml",
                    "--parallelism.context_parallel.attention_mode a2a",
                )
            )
        new_args.append(tuple(prefix) + tuple(variant))
    return dataclasses.replace(
        t, override_args=tuple(new_args), skip_rocm_test=t.skip_rocm_test or uses_cp
    )


def _checkpoint_path(output_dir: str) -> str:
    # RUNNER_TEMP is a GitHub Actions variable; CI passes a relative output_dir.
    if not os.path.isabs(output_dir) and (runner_temp := os.getenv("RUNNER_TEMP")):
        output_dir = os.path.join(runner_temp, output_dir)
    return os.path.join(
        output_dir,
        "model_only_hf_checkpoint",
        "hf_checkpoint",
        "step-10",
    )


def build_features_test_list(
    output_dir: str = "artifacts-to-be-uploaded",
) -> list[OverrideDefinitions]:
    """
    key is the config file name and value is a list of OverrideDefinitions
    that is used to generate variations of integration tests based on the
    same root config file.
    """
    integration_tests_flavors = [
        # Both variants share a dump folder: the second loads the first full DCP.
        OverrideDefinitions(
            [
                [
                    "--config-file configs/experiments/gift_moe_debug_muon_ep.yaml",
                    "--parallelism.fsdp_backend fsdp2",
                    "--parallelism.data_parallel_shard_degree 4",
                    "--parallelism.expert_parallel_degree 2",
                    "--optimizer.use_normuon",
                    "--checkpoint.enable",
                    "--checkpoint.interval 10",
                    "--lr_scheduler.total_steps 20",
                    "--training.steps 10",
                ],
                [
                    "--config-file configs/experiments/gift_moe_debug_muon_ep.yaml",
                    "--parallelism.fsdp_backend fsdp2",
                    "--parallelism.data_parallel_shard_degree 4",
                    "--parallelism.expert_parallel_degree 2",
                    "--optimizer.use_normuon",
                    "--checkpoint.enable",
                    "--checkpoint.interval 10",
                    "--checkpoint.load_step 10",
                    "--lr_scheduler.total_steps 20",
                    "--training.steps 20",
                ],
            ],
            "gift_moe Muon/NorMuon FSDP+EP full checkpoint resume",
            "gift_moe_muon_checkpoint_resume",
            ngpu=4,
        ),
        # Both variants share a dump folder: the second loads the first full DCP.
        OverrideDefinitions(
            [
                [
                    "--config-file configs/experiments/gift_moe_debug_muon_ep.yaml",
                    "--parallelism.fsdp_backend gfsdp2",
                    "--parallelism.data_parallel_shard_degree 4",
                    "--parallelism.expert_parallel_degree 2",
                    "--optimizer.use_normuon",
                    "--checkpoint.enable",
                    "--checkpoint.interval 10",
                    "--lr_scheduler.total_steps 20",
                    "--training.steps 10",
                ],
                [
                    "--config-file configs/experiments/gift_moe_debug_muon_ep.yaml",
                    "--parallelism.fsdp_backend gfsdp2",
                    "--parallelism.data_parallel_shard_degree 4",
                    "--parallelism.expert_parallel_degree 2",
                    "--optimizer.use_normuon",
                    "--checkpoint.enable",
                    "--checkpoint.interval 10",
                    "--checkpoint.load_step 10",
                    "--lr_scheduler.total_steps 20",
                    "--training.steps 20",
                ],
            ],
            "gift_moe Muon/NorMuon ragged GFSDP2+EP checkpoint resume",
            "gift_moe_muon_gfsdp_checkpoint_resume",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--profiler.enable_profiling",
                    "--metrics.enable_tensorboard",
                ],
            ],
            "default",
            "default",
        ),
        OverrideDefinitions(
            [
                [
                    "--compile.enable",
                ],
            ],
            "1D compile",
            "1d_compile",
        ),
        OverrideDefinitions(
            [
                [
                    "--compile.enable",
                    "--activation_checkpoint.mode selective",
                ],
            ],
            "1D compile with selective op AC",
            "1d_compile_sac_op",
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.tensor_parallel_degree 1",
                ],
                [
                    "--config-file configs/experiments/llama3_debug_ce_loss.yaml",
                    "--parallelism.tensor_parallel_degree 1",
                ],
            ],
            "FSDP eager (ChunkedCELoss + standard CE loss)",
            "fsdp_eager",
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.tensor_parallel_degree 1",
                    "--parallelism.enable_sequence_parallel false",
                ],
            ],
            "FSDP eager (SP disabled)",
            "fsdp_eager_no_sp",
        ),
        OverrideDefinitions(
            [
                [
                    "--compile.enable",
                    "--parallelism.tensor_parallel_degree 1",
                ],
            ],
            "FSDP compile",
            "fsdp_compile",
        ),
        OverrideDefinitions(
            [
                [
                    "--checkpoint.enable",
                ],
                [
                    "--checkpoint.enable",
                    "--training.steps 20",
                ],
            ],
            "Checkpoint Integration Test - Save Load Full Checkpoint",
            "full_checkpoint",
        ),
        OverrideDefinitions(
            [
                [
                    "--checkpoint.enable",
                    "--checkpoint.folder hf_checkpoint",
                    "--checkpoint.last_save_model_only",
                    "--checkpoint.last_save_in_hf",
                ],
                [
                    "--checkpoint.enable",
                    f"--checkpoint.initial_load_path {_checkpoint_path(output_dir)}",
                    "--checkpoint.initial_load_model_only",
                    "--checkpoint.initial_load_in_hf",
                ],
            ],
            "Checkpoint Integration Test - save load model only checkpoint in HF definition and format",
            "model_only_hf_checkpoint",
        ),
        OverrideDefinitions(
            [
                [
                    "--checkpoint.enable",
                    "--checkpoint.last_save_model_only",
                ],
            ],
            "Checkpoint Integration Test - Save Model Only fp32",
            "last_save_model_only_fp32",
        ),
        OverrideDefinitions(
            [
                [
                    "--checkpoint.enable",
                    "--checkpoint.last_save_model_only",
                    "--checkpoint.export_dtype bfloat16",
                ],
            ],
            "Checkpoint Integration Test - Save Model Only bf16",
            "last_save_model_only_bf16",
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 4",
                    "--parallelism.pipeline_parallel_schedule InterleavedZeroBubble",
                    "--activation_checkpoint.mode full",
                ],
            ],
            "PP looped zero bubble test",
            "pp_looped_zero_bubble",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.pipeline_parallel_schedule ZBVZeroBubble",
                    "--activation_checkpoint.mode full",
                ],
            ],
            "PP zero bubble test (v shaped)",
            "pp_zbv",
            ngpu=2,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.pipeline_parallel_schedule 1F1B",
                    "--parallelism.data_parallel_shard_degree 1",
                ],
            ],
            "PP 1D test 1F1B",
            "pp_1f1b",
            ngpu=2,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.pipeline_parallel_schedule GPipe",
                    "--parallelism.data_parallel_shard_degree 1",
                ],
            ],
            "PP 1D test GPipe",
            "pp_gpipe",
            ngpu=2,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.pipeline_parallel_schedule 1F1B",
                    "--parallelism.data_parallel_shard_degree 2",
                ],
                [
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.pipeline_parallel_schedule 1F1B",
                    "--parallelism.pipeline_parallel_layers_per_stage 4",
                    "--parallelism.data_parallel_shard_degree 2",
                ],
            ],
            "PP+DP 1F1B 2D test",
            "pp_dp_1f1b",
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.pipeline_parallel_schedule GPipe",
                    "--parallelism.data_parallel_shard_degree 2",
                ],
            ],
            "PP+DP GPipe 2D test",
            "pp_dp_gpipe",
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.tensor_parallel_degree 1",
                ],
            ],
            "PP+FSDP 2D test",
            "pp_fsdp",
        ),
        OverrideDefinitions(
            [
                [
                    "--checkpoint.enable",
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.data_parallel_shard_degree 4",
                    "--parallelism.tensor_parallel_degree 1",
                ],
                [
                    "--training.steps 20",
                    "--checkpoint.enable",
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.data_parallel_shard_degree 4",
                    "--parallelism.tensor_parallel_degree 1",
                ],
            ],
            "PP+DP 2D test with save/load resume ckpt",
            "pp_dp_checkpoint",
            ngpu=8,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.data_parallel_shard_degree 4",
                    "--parallelism.tensor_parallel_degree 1",
                    "--compile.enable",
                ],
            ],
            "PP+DP 2D test with torch.compile",
            "pp_dp_compile",
            ngpu=8,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 4",
                    "--parallelism.pipeline_parallel_schedule Interleaved1F1B",
                ],
                [
                    "--parallelism.pipeline_parallel_degree 4",
                    "--parallelism.pipeline_parallel_schedule Interleaved1F1B",
                    "--parallelism.pipeline_parallel_layers_per_stage 1",
                ],
            ],
            "PP looped 1F1B test",
            "pp_looped_1f1b",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.pipeline_parallel_degree 2",
                    "--parallelism.pipeline_parallel_schedule PipelineScheduleMulti",
                    "--parallelism.pipeline_parallel_schedule_csv ./tests/assets/custom_schedule.csv",
                    "--activation_checkpoint.mode full",
                ],
            ],
            "PP with custom pipeline schedule loaded from CSV file",
            "pp_custom_csv",
            ngpu=2,
        ),
        OverrideDefinitions(
            [
                [
                    "--optimizer.name AdamW --optimizer.implementation foreach",
                ]
            ],
            "Foreach Optimizer Test",
            "optimizer_foreach",
            ngpu=2,
        ),
        OverrideDefinitions(
            [
                [
                    "--optimizer.name AdamW --optimizer.implementation fused_opt_states_bf16",
                ]
            ],
            "BF16 Optimizer States Test",
            "optimizer_bf16_states",
            ngpu=2,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.data_parallel_shard_degree=1",
                    "--parallelism.data_parallel_replicate_degree=4",
                ]
            ],
            "DDP",
            "ddp",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.data_parallel_shard_degree=2",
                    "--parallelism.data_parallel_replicate_degree=2",
                ]
            ],
            "HSDP",
            "hsdp",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.context_parallel.degree=4",
                ]
            ],
            "CP",
            "cp",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.data_parallel_shard_degree=4",
                    "--parallelism.data_parallel_replicate_degree=2",
                    "--parallelism.tensor_parallel_degree=1",
                ]
            ],
            "HSDP",
            "hsdp_8gpu",
            ngpu=8,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.data_parallel_shard_degree=2",
                    "--parallelism.context_parallel.degree=2",
                ]
            ],
            "FSDP+CP",
            "fsdp+cp",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.data_parallel_shard_degree=1",
                    "--parallelism.data_parallel_replicate_degree=2",
                    "--parallelism.context_parallel.degree=2",
                ]
            ],
            "HSDP+CP (without dp_shard)",
            "hsdp+cp_without_dp_shard",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.data_parallel_shard_degree=2",
                    "--parallelism.data_parallel_replicate_degree=2",
                    "--parallelism.context_parallel.degree=2",
                ]
            ],
            "HSDP+CP (with dp_shard)",
            "hsdp+cp_with_dp_shard",
            ngpu=8,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.data_parallel_shard_degree=4",
                    "--parallelism.tensor_parallel_degree=1",
                    "--parallelism.context_parallel.degree=2",
                ]
            ],
            "FSDP+CP (8 GPUs)",
            "fsdp+cp_8gpu",
            ngpu=8,
        ),
        OverrideDefinitions(
            [
                [
                    "--checkpoint.enable",
                ],
                [
                    # placeholder for the generation script's generate step
                ],
            ],
            "Generation script test",
            "test_generate",
            ngpu=2,
        ),
        OverrideDefinitions(
            [
                [
                    "--parallelism.fsdp_reshard_after_forward always",
                ],
            ],
            "Test always resharding after forward pass",
            "fsdp_reshard_always",
            ngpu=2,
        ),
        OverrideDefinitions(
            [
                [
                    "--checkpoint.enable",
                    "--training.steps 10",
                ],
                # Exercise selective state loading with the same DP layout.
                [
                    "--checkpoint.enable",
                    "--checkpoint.exclude_from_loading lr_scheduler,dataloader,optimizer",
                    "--parallelism.tensor_parallel_degree 1",
                    "--training.steps 20",
                ],
            ],
            "Optional checkpoint",
            "optional_checkpoint",
        ),
        OverrideDefinitions(
            [
                [
                    # Local batch size = 8, and `ngpu=2`, so default
                    # global batch size = 8 * 2 = 16.
                    # To achieve 2 gradient accumulation steps, multiply
                    # default global batch size by 2. 16 * 2 = 32.
                    "--training.local_batch_size 8",
                    "--training.global_batch_size 32",
                ],
            ],
            "Gradient accumulation",
            "gradient_accumulation",
            ngpu=2,
        ),
        OverrideDefinitions(
            [
                [
                    "--validator.enable",
                    "--validator.dataloader.type hf_text",
                    "--validator.dataloader.dataset c4_test",
                    "--validator.dataloader.infinite false",
                    "--parallelism.tensor_parallel_degree=1",
                    "--parallelism.context_parallel.degree=2",
                    "--parallelism.pipeline_parallel_degree=2",
                    "--parallelism.pipeline_parallel_schedule Interleaved1F1B",
                ],
            ],
            "Validation test with dp, cp, pp",
            "validation_dp_cp_pp",
            ngpu=8,
        ),
        OverrideDefinitions(
            [
                [
                    "--dataloader.num_workers",
                    "2",
                    "--dataloader.pin_memory",
                    "--dataloader.persistent_workers",
                    "--dataloader.prefetch_factor",
                    "4",
                ],
            ],
            "Dataloader kwargs (via CLI args)",
            "dataloader_kwargs",
            ngpu=2,
        ),
        # NOTE: below are tests which require config change that cannot be done
        #       via CLI overrides, so remain llama3 specific
        OverrideDefinitions(
            [
                [
                    "--config-file configs/experiments/llama3_debug_flex_attn.yaml",
                    "--parallelism.data_parallel_shard_degree=4",
                    "--activation_checkpoint.mode='full'",
                ]
            ],
            "FSDP+FLEX_ATTN",
            "fsdp+flex_attn",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--config-file configs/experiments/llama3_debug_flex_attn.yaml",
                    "--parallelism.data_parallel_shard_degree=4",
                    "--activation_checkpoint.mode=selective",
                ]
            ],
            "FSDP + FLEX + per op SAC",
            "fsdp+flex_attn+per_op_sac",
            ngpu=4,
        ),
        OverrideDefinitions(
            [
                [
                    "--config-file configs/experiments/llama3_debug_varlen_attn.yaml",
                    "--parallelism.data_parallel_shard_degree=4",
                    "--activation_checkpoint.mode=selective",
                ]
            ],
            "FSDP+VARLEN_ATTN + per op SAC",
            "fsdp+varlen_attn+per_op_sac",
            ngpu=4,
            skip_rocm_test=True,
        ),
        OverrideDefinitions(
            [
                [
                    "--comm.mode torchcomms",
                    "--parallelism.context_parallel.degree 2",
                    "--parallelism.pipeline_parallel_degree 2",
                    "--compile.enable",
                ],
            ],
            "FSDP+CP+PP+compile with torchcomms",
            "torchcomms_3d_dp+cp+pp+compile",
            ngpu=8,
            skip_rocm_test=True,
        ),
        OverrideDefinitions(
            [
                [
                    "--config-file configs/experiments/llama3_debug_ce_loss.yaml",
                    "--comm.mode torchcomms",
                    "--parallelism.tensor_parallel_degree 1",
                    "--parallelism.pipeline_parallel_degree 2",
                    "--compile.enable",
                ],
            ],
            "FSDP+PP+compile with torchcomms",
            "torchcomms_2d_dp+pp+compile",
            ngpu=8,
            skip_rocm_test=True,
        ),
        OverrideDefinitions(
            [
                [
                    "--checkpoint.enable",
                    "--checkpoint.create_seed_checkpoint",
                ],
            ],
            "Seed checkpoint creation",
            "seed_checkpoint",
            ngpu=1,
            timeout=30,
        ),
    ]

    return [
        _use_varlen_attention_for_context_parallel(t) for t in integration_tests_flavors
    ]
