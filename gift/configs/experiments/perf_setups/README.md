# Performance setups

Choose the model and setup below. Archive paths are relative to `/workspace-SR008.nfs2/perf_setups/` on SR008. Each run directory contains its resolved config and artifacts.

| Model | Setup and config | Archive directory | GPUs | EP | Local batch | Global batch |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 9B Long, 24 layers + MTP, law | [9b_long_nopp.yaml](9b_long/9b_long_nopp.yaml) | `9b_long/nopp/` | 8 | 2 | 4 | 32 |
| 9B Long, 24 layers + MTP, Wikiquote (SR008) | [9b_long_nopp_sr008.yaml](9b_long/9b_long_nopp_sr008.yaml) | `9b_long_sr008/nopp/` | 8 | 2 | 4 | 32 |
| 9B Long, 24 layers + MTP, law | [9b_long_pp4.yaml](9b_long/9b_long_pp4.yaml) | `9b_long/pp4v3/` | 8 | 2 | 16 | 32 |
| 9B Long, 24 layers + MTP, Wikiquote (SR008) | [9b_long_pp4_sr008.yaml](9b_long/9b_long_pp4_sr008.yaml) | `9b_long_sr008/pp4v3/` | 8 | 2 | 16 | 32 |
| 100B crop, 30 layers + MTP | [noPP](100b_crop/100b_crop_nopp.yaml) | `100b_crop/nopp/` | 64 | 8 | 4 | 512 |
| 700B crop, 10 layers + MTP | [noPP, GFSDP2](700b_crop/700b_crop_nopp_ep16_gfsdp2.yaml) | `700b_crop/nopp_ep16_gfsdp2/` | 64 | 16 | 3 | 384 |
| 100B crop, 30 layers + MTP | [PP4, interleaved 1F1B](100b_crop/100b_crop_pp4.yaml) | `100b_crop/pp4/` | 64 | 8 | 32 | 512 |

**For every 9B Long run on SR008, use the matching SR008 config.** Use `9b_long_nopp_sr008.yaml` for noPP or `9b_long_pp4_sr008.yaml` for PP4. For a feature test, import that file in the candidate config. Compare the result only with the SR008 baseline in the same table row.

The unsuffixed configs select the parallelism mode and use law. Each `_sr008.yaml` config imports the matching base config and [SR008 data settings](9b_long/sr008_data.yaml) for Wikiquote.

Both 9B Long setups run on **one node with 8 GPUs**. They import the same [BF16 model with CuTe gated norms](9b_long/9b_long_common.yaml). The noPP setup uses one microbatch per optimizer step.

All setups use sequence length 4096, full activation checkpointing and forced load-balanced routing for 100 steps. The 100B entries import a [common config](100b_crop/100b_crop_common.yaml). PP4 uses three virtual stages per pipeline rank and a pipeline microbatch of two sequences. The 700B crop retains the full GOIDA layer width and all 256 routed experts.

Use the [benchmark skill](../../../.claude/skills/analyze-perf-setups/SKILL.md) to compare a candidate with the baseline runs in the selected archive directory. All noPP setups use the same procedure. For PP, the skill also covers stage and microbatch attribution.

## Archive contents

**Model-level files, where available**

| File | Contents |
| --- | --- |
| `README.md` | Overview of the archive layout, original job IDs and profiler coverage. |
| `dispersion.csv` | Baseline statistics by setup and metric, including sample count, variance, standard deviation, median and range. Includes step, loss, gradient and memory metrics. |
| `run_spread.png` | Throughput and loss across individual runs. |
| `SHA256SUMS` | Relative paths and SHA-256 checksums for verifying the archived files from the model directory. |

**Run directory** `<model>/<setup>/<run_id>/`

| File or pattern | Contents |
| --- | --- |
| `profiling/config/resolved_config.yaml` | Effective training configuration, including defaults and PP stage assignments when applicable. |
| `profiling/config/metadata.yaml` | Recorded provenance, including the invocation, working directory and code revision. |
| `profiling/traces/iteration_7/rank*_trace.json` | Chrome traces for step 7. PP4 captures ranks 0, 2, 4 and 6 on 8 GPUs, or 0, 16, 32 and 48 on 64 GPUs. noPP captures rank 0. |
| `profiling/memory_snapshot/step_000000000005/*.pickle` | PyTorch CUDA allocator snapshots recorded at step 5 for the same profiled ranks. |
| `steps.log` | Optional console metrics by training step, including throughput, gradient norm and memory. |
| `tb/events.out.tfevents.*` | TensorBoard scalar events, including training loss, cross-entropy and MTP loss. Use the loss-owning stage's metrics for PP. |
| `structured_logs/*.jsonl` | Timestamped training events from all ranks, including host, step boundaries and phase durations. |

**Precomputed statistics, where available** (`<model>/<setup>/analysis/`)

| File | Contents |
| --- | --- |
| `REPORT.md` | Findings on layer timing variability and possible slow runs. |
| `microbatches.csv` | One layer and phase per microbatch, with non-NCCL GPU kernel busy time in ms and kernel count. PP4 also records rank and stage. |
| `per_run.csv` | Mean microbatch time in ms for each job, layer and phase. Each job contributes one observation per layer and phase. |
| `dispersion.csv` | Across-run distribution for each layer and phase, including variance, coefficient of variation, slowest job and outlier flags. |
| `layer_table.md` | Readable layer-by-layer timing and variability summary. |
| `layers.png` | Plot of forward and backward layer timings across runs. |
| `run_health.csv` | Per-job throughput, median and p95 step time, NCCL-only and idle time, layer timing totals and slow-run flags. |
| `placement.json` | Slurm node allocation for each job, useful for checking whether slow runs shared hosts. |

**PP4 only** — `pp4/analysis/`

| File | Contents |
| --- | --- |
| `METHOD.md` | Measurement windows, layer and stage attribution, aggregation and outlier rules. |
| `stage_times.csv` | Per-job median forward and backward non-NCCL GPU busy time in ms per microbatch, for each logical stage and its profiled rank. Includes work outside compiled layer blocks, such as loss. |
| `rank_health.csv` | NCCL-only and idle time in ms on each profiled rank during the captured step. |
| `rank_step_times.csv` | Median and p95 step duration in ms for each job, rank and host, derived from the structured logs. |
| `hosts.csv` | Per-job host timing and excess over the median rank on the same step, summarized as median and p95 in ms. |
