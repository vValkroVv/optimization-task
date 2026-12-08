# CUDA CE and native GIFT LM-head comparison

## GIFT main rebase on 8 December 2026

GIFT MR !254 was rebased onto `4705dc420`. The new base prepares the token weights before CP partitioning and passes MTP logits as `[batch, sequence, heads, vocabulary]`. CUDA CE consumes those weights and logits in place. The TP loss retains the baseline MAX/SUM/SUM sequence per head. The TP backward releases each chunk’s consumed logits before the next projection. The GFSDP2 writer adds gradients into the backend’s FP32 slot until its scheduled reduction.

The comparison uses the same rebased GIFT source with `loss.use_cuda_ce=false` and `true`. Direct weight-gradient writes use the default setting. All GPU checks ran on a single SR008 node with eight 80 GiB H100 GPUs, PyTorch `2.15.0.dev20260822+cu130` at `8b353065`, CUDA 13.0 and NCCL 2.30.7. Raw per-rank logs, scripts, rank JSON, native TensorBoard files and resolved configs are under `/workspace-SR008.nfs2/vkropotin/optimization-task/.tmp/lm-ce-rebase-4705/`.

The isolated-head results below use ten warmup calls and ten measured calls per arm. Each time is the median of the slowest rank at each call. Memory is the maximum GIFT peak over ranks and measured calls. The inputs use real token targets and seeded activations and weights with a 128,256-token vocabulary and sequence length 4,096. The pure TP comparisons omit DP and the optimizer step. For TP1, native FSDP2 runs one projection on eight shard ranks. GFSDP2 runs four microbatches on a PP2/DP4 schedule. The repeated 100B TP2 pair reversed the order and measured 351.1 ms and 225.0 ms.

| Isolated head | Native CE, ms | CUDA CE, ms | Time saved | Native peak, GiB | CUDA peak, GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100B, TP2, MTP1 | 351.5 | 225.2 | 35.9% | 10.70 | 9.47 |
| 100B, TP4, MTP1 | 186.7 | 122.3 | 34.5% | 6.87 | 6.26 |
| 100B, TP8, MTP1 | 108.0 | 89.8 | 16.9% | 5.18 | 5.09 |
| 700B, TP2, MTP1 | 721.1 | 544.7 | 24.5% | 17.10 | 15.27 |
| 700B, TP8, MTP10 | 984.4 | 746.7 | 24.1% | 17.88 | 13.94 |
| 700B, TP1, FSDP2, MTP1 | 268.9 | 251.3 | 6.6% | 20.09 | 16.28 |
| 700B, TP1, PP2/GFSDP2, MTP1 | 1317.7 | 908.1 | 31.1% | 21.36 | 15.38 |
| 700B, TP1, FSDP2, MTP10 | 1264.1 | 1165.7 | 7.8% | 34.88 | 22.91 |
| 700B, TP1, PP2/GFSDP2, MTP10 | 6658.6 | 4583.8 | 31.2% | 53.45 | 23.78 |

Full Trainer checks used the cropped 100B preset with monitoring on every update and a smaller pipeline model. All eight monitored ranks emitted the expected top-20 IDs and modelling payload. Top-1/5/20, loss and all 52 main-head metric tags were checked against stock CE. The cold all-rank peaks were 52.04 → 50.89 GiB for FSDP2 and 63.57 → 63.57 GiB for GFSDP2. Full Trainer timings from the one-update runs include compilation. The paired warmed Trainer campaign was stopped at the owner’s time limit. The FSDP2 PP8 and GFSDP2 PP4/DP2 full Trainer pairs each completed an optimizer step. Stock GFSDP2 PP8/DP1 failed during DTensor RNG setup before reaching the loss.

Pure TP2/4/8 and PP2/TP2 on both backends preserved the ordered c10d and NCCL traces. The packed-SFT CP2 test runs the real decoder batch preparation and compares loss, hidden gradients and weight gradients to a dense CP1 reference. A separate four-rank pretraining head comparison passed with sequence CP2, TP2 and MTP2. The CUDA operator also passed the 1,000,000-class comparison for one and three heads at softcap 0 and 30. The GFSDP2 direct writer accumulates into FP32. The native backward rounds each BF16 contribution before accumulating. At AdamW epsilon `1e-20`, one head coordinate round-tripped to zero on the ordinary path and retained a gradient of about `-7.73e-6` on the direct path. Independently reconstructed FP64 operands matched the direct slot to within `3.11e-8`. Fused AdamW reproduced each route’s own updated weights and moments exactly. Full-run convergence was outside this validation.

[Head timing samples, revisions and validation commands](evidence/rebase-4705-head.json) · [Full Trainer measurements](evidence/rebase-4705-trainer.json) · [AdamW controls and reconstruction](evidence/rebase-4705-adamw.json)

The three routes are GIFT CE compiled with Inductor, GIFT's consuming CUDA CE with native direct FP32 weight-gradient writes, and Kindulov's pinned Triton CE at `b983803337dfcc34fdd571b38aaf5e01df583bbe`. The two reference routes use the ordinary native GFSDP head. The Kindulov adapter calls the sum-reduced donor CE once per original row of each head, which lets it apply GIFT's distinct per-row normalization counts. The compiled baseline keeps the GIFT BF16 rounding boundary between softcap and CE.

The primary matrix uses vocabulary 128,256 and sequence length 4,096. The 100B shape has local batch 2, width 4,096, and two or eight sequence chunks. The 700B shape has local batch 3, width 7,168, and eight chunks. Both include main and MTP1 losses. The 100B replay also includes its hidden z-loss. Caps 0 and 30 run in both scopes. Deterministic synthetic BF16 tensors and packed targets are the default. Supply `--fixtures DIR` to use recorded `100b.pt` and `700b.pt` inputs when available.

From the task root, use the existing H100 image setup and integrated GIFT source.

```sh
source /etc/profile.d/wm.sh
/opt/torchtitan-venv/bin/python -Bu runs/lm-head-ce-speedup/campaign.py \
  --source /workspace-SR008.nfs2/vkropotin/gift \
  --out runs/lm-head-ce-speedup/primary
```

Use `--plan-only` to print the exact commands without running them. For the first GPU check, add `--cases 100b-c2 --caps 30 --warmup 1 --samples 2 --repeats 1` and a separate output directory. For edge coverage, select `--cases 100b-tail 700b-tail odd`. The tail cases use `S4097` with C4 and C16, respectively. Their ready-logits measurements cover the first and last physical chunks. The odd-vocabulary CE case compares row losses and gradients at vocabulary 128,253.

On an idle eight-H100 SR008 node, `run_sr008.sh GIFT_SOURCE OUTPUT_DIR` runs the ready-logits groups on separate GPUs, then runs the full-head comparisons on all eight. It records the source revision, hashes of the modified training files, and GPU status with the per-rank receipts.

Ready-logits timing uses one GPU and includes CE, per-head FP32 sums, weighted normalization, and BF16 gradient production. Projection and restoring a retained copy of the input logits are outside the timer. Total memory includes the retained and working input allocations. The head timing uses eight GPUs and includes native target folding, a BF16 weight all-gather, projection, weighted main and MTP1 CE, dHidden and dW, and an FP32 SUM reduce-scatter. Per-iteration wall time is the slowest rank. The absolute GIFT total peak is the maximum over measured iterations, ranks, and repeats.

Each arm runs in a fresh process. The second repeat reverses the order. The receipts distinguish synchronized wall time, host submission, and final wait. The optional `--device-profile` adds a separate measurement with device events after timing. Its kernel duration sums can overlap and are only diagnostic. Activations, tensor digests, and elementwise difference summaries are saved per rank. Full-head parity checks the accumulated weight gradient after two microbatches. These are isolated operation measurements.

## Native FSDP2 and interleaved GFSDP2

`run_sharded_head.sh test` runs the sharding correctness checks on the existing
SR008 image. The FSDP2 integration test exercises the actual shared embedding
and projection parameter, loss gradients, and optimizer updates. The GFSDP2
test uses the GIFT interleaved schedule with two pipeline ranks. It verifies
that the last stage's native `REDUCE_GRAD` action consumes the pending gradient.

```sh
bash runs/lm-head-ce-speedup/run_sharded_head.sh test
bash runs/lm-head-ce-speedup/run_sharded_head.sh pilot
bash runs/lm-head-ce-speedup/run_sharded_head.sh compare
```

The comparison uses eight H100s, compiled loss, and stored fixtures with real
token targets and seeded synthetic activations and weights. Both shapes use
sequence length 4,096, vocabulary 128,256, eight chunks, softcap 30 and MTP1.
`default` uses ordinary CE and the backend's ordinary gradient path. `ce`
enables CUDA CE and disables the specialized weight-gradient path in the
benchmark. `optimized` additionally reuses the FP32 reduce-scatter input for
native FSDP2 or writes the weight gradient directly for GFSDP2. Current runs
use the default CE's sync and reshard rules in every arm. The historical
GFSDP2 measurements below used a version that deferred reduction in both
CUDA CE arms.

FSDP2 measures one independent projection on a shard mesh of size eight.
GFSDP2 measures one PP2/DP4 schedule step with four virtual stages and four
microbatches. Its elementwise stage body exercises the pipeline actions with
a production-shaped head. The tied FSDP2 case is covered by the correctness
test. Each comparison arm runs twice in opposite order with ten timed calls
per repeat. The timer measures the wall time to CUDA completion on the
slowest rank. The memory figure is the maximum GIFT peak over all ranks and
calls. CUDA profiles run separately from timing. Per-rank receipts and exit
statuses are stored under `.tmp/sharded-head/<revision>/` in the task checkout.

SR008 completed all 54 targeted unit tests and four NCCL cases at `3c5d33ecc`.
The NCCL cases compared losses, gradients, and SGD updates with ordinary CE.
The tied case also checked the sum of the embedding and projection gradients
against separate dense leaves. The interleaved PP2 case verified one head
buffer across chunks and microbatches and a single head reduction scheduled
by `REDUCE_GRAD`. [NCCL regressions](../../gift/tests/integration_tests/test_lm_head_sharding_gpu.py)

| Replay | Default ms / GiB | CUDA CE ms / GiB | Optimized ms / GiB |
| --- | ---: | ---: | ---: |
| FSDP2 100B shape | 114.42 / 12.679 | 104.72 / 10.716 | 103.28 / 10.716 |
| FSDP2 700B shape | 266.07 / 20.005 | 255.30 / 16.700 | 251.82 / 16.700 |
| GFSDP2 PP2 100B shape | 623.43 / 15.259 | 405.10 / 12.577 | 355.37 / 11.112 |
| GFSDP2 PP2 700B shape | 1,318.34 / 25.604 | 986.10 / 21.932 | 901.98 / 20.220 |

The native FSDP2 profile kept one NCCL reduce-scatter per rank and dropped the
FP32 packing kernel in both shapes. The removed staging inputs were 1.96 and
3.42 GiB per rank. Peak allocated and reserved memory matched CUDA CE alone.
The measured time improvement over CUDA CE alone was 1.37% in both shapes.
The two default repeats differed by 1.94% for 100B and 0.37% for 700B.

On GFSDP2 PP2, the direct write saved a further 12.28% and 1.465 GiB for 100B,
and 8.53% and 1.713 GiB for 700B. The profile recorded 32 direct writes on each
head rank, one per chunk in each of four microbatches. The two default repeats
differed by at most 0.04%. [Measurements and activation counts](sharded-head-results.json)


## CUDA CE through MTP10

These measurements predate the restoration of GFSDP2's default CE
communication schedule. They include the effect of deferring its head
reduction to the pipeline schedule.

The CUDA path uses one FP32 gradient scale per head and batch row. The main
head uses its original target count. Each MTP head uses its loss weight and
the valid count for its shifted labels. The shared head projects once per chunk.

The SR008 replay uses eight H100s, compiled loss, real token targets, seeded
BF16 fixtures, S4096, V128256 and softcap 30. Set `--mtp-depth` on
`sharded_head.py` to choose the number of auxiliary heads. The GFSDP2 arm is
PP2/DP4 with four microbatches and a bias-only trunk. P2P carries a fixed-size
trunk tensor and the last stage builds all head features. The FSDP2 arm is
one standalone head on eight shards. The default route uses GIFT's regular
compiled CE and sharded backward. The optimized route uses CUDA CE with dW
written to the GFSDP2 buffer or input reuse for native FSDP2.

Each arm was run twice in reverse order with ten warmups, one untimed
primer and ten timed calls. Wall time is the median of per-repeat medians of
the slowest rank per call, through CUDA completion. Peak memory is the max
GIFT estimate over ranks, timed calls and repeats. Per-rank profiles were
collected separately. The earlier attempts with all MTP features in P2P
oversized the pipeline traffic and are excluded from this table.

| Backend / head shape | MTP | Chunks | Default ms / GiB | Optimized ms / GiB | Wall change |
| --- | ---: | ---: | ---: | ---: | ---: |
| gfsdp2-pp / 100b | 1 | 8 | 620.28 / 13.72 | 350.63 / 9.80 | -43.5% |
| gfsdp2-pp / 100b | 2 | 8 | 879.54 / 16.35 | 509.42 / 10.48 | -42.1% |
| gfsdp2-pp / 100b | 5 | 8 | 1681.48 / 24.85 | 980.74 / 13.11 | -41.7% |
| gfsdp2-pp / 100b | 10 | 8 | 3083.22 / 38.32 | 1812.73 / 16.27 | -41.2% |
| gfsdp2-pp / 700b | 1 | 8 | 1306.04 / 21.94 | 890.69 / 16.27 | -31.8% |
| gfsdp2-pp / 700b | 2 | 8 | 1875.28 / 28.42 | 1294.55 / 20.71 | -31.0% |
| gfsdp2-pp / 700b | 5 | 8 | 3639.53 / 36.62 | 2533.67 / 21.20 | -30.4% |
| gfsdp2-pp / 700b | 10 | 8 | 6545.09 / 62.09 | 4520.19 / 28.45 | -30.9% |
| fsdp2 / 700b | 1 | 8 | 265.12 / 20.00 | 250.57 / 16.70 | -5.5% |
| fsdp2 / 700b | 10 | 8 | 1230.19 / 41.08 | 1156.93 / 27.91 | -6.0% |

The CUDA path matched reference loss and gradients through MTP10 in the
targeted configurations. MTP1 loss, metrics, dH and dW matched the previous
CUDA implementation byte for byte. The H100 checks covered stock accuracy
and modelling, real-Decoder training and evaluation, native FSDP2 ties and
padding, and PP2 under both sharding backends. GFSDP2 kept one scheduled head
reduction, including the native hook fallback. FSDP2 PP2 kept one reduction
per microbatch and reused the input without a pack.

[Matched results and validation evidence](mtp-depth-results.json)


## Baseline communication parity

The last loss chunk applies the incoming head group's sync and reshard rules
in every CE arm. The GFSDP2 direct writer uses the existing gradient buffer
and chooses immediate or pending handoff from that sync flag.

The PP2/DP2 NCCL checks used four microbatches. GFSDP2 matched default CE
all-gathers, reduce-scatters and scheduled tensor P2P in order, group, shape
and dtype at MTP0 and MTP10, including hook fallback. In the warmed replay
the head reduced once in the first loss call and once at `REDUCE_GRAD`.
Native FSDP2 at MTP10 matched all warmed NCCL entries on every rank. Its head
used four reduce-scatters and two all-gathers in both arms. Gradient input
packs fell from four to zero. Both backends passed loss, gradient and SGD
update checks. The GFSDP2 communication regression fails on the previous
version at the first missing head reduce-scatter.

| 700B MTP depth | Default ms | Optimized ms | Wall change | Default peak GiB | Optimized peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1305.24 | 904.04 | -30.7% | 21.94 | 16.27 |
| 10 | 6541.85 | 4525.43 | -30.8% | 62.09 | 28.45 |

The GFSDP2 replay used PP2/DP4, eight H100s, the production head shape, eight
sequence chunks, softcap 30 and compiled loss. Each depth used two repeats
in opposite order, five warmup calls, a primer and seven timed calls per
repeat. The timings are median wall time on the slowest rank. Memory is the
maximum GIFT total peak. The per-rank NCCL counts match in both arms.

The focused CPU loss and buffer suite passed. The optional native
per-microbatch reduction CPU suite hit the test timeout. The PP2 NCCL
checks above completed in both backends.

Raw SR008 receipts are under `.tmp/lm-head-baseline-comms.S7vyS1/bench`,
`.tmp/lm-head-baseline-comms.S7vyS1/gfsdp2-pp2.log` and `.tmp/native-fsdp2-comm.lmy_5hgn/run.log`.

## Vocabulary-sharded CUDA CE

The head keeps its local BF16 vocabulary shard and overwrites it with local
`dLogits`. Each chunk and each head run the same TP collectives as PyTorch loss
parallelism. All three send one FP32 value per token in MAX, SUM, SUM order.
The last SUM pools target loss contributions. The native DTensor graph still
owns the sum of input gradients. GFSDP2 writes local weight gradients to its
existing FP32 slot. Native FSDP2 reuses its local FP32 accumulator as the
reduce-scatter input for an eligible single-weight group.

The correctness replay uses `TP2`, `TP4`, and `TP8`, plus `TP2 × DP2` with
FSDP2 or GFSDP2 and `TP2 × DP2 × PP2` with both backends. PP2 uses GIFT's
`Interleaved1F1B`, four virtual stages, and four microbatches. Both warmed
steps match the collective order, groups, shapes, and dtypes on every rank.
The head runs four reduce-scatters with FSDP2 and two with GFSDP2 in each
PP2 arm. The accuracy monitor uses the existing top-k exchanges and stitches
main-head rows in microbatch order. The sequence-parallel main head also
passes on TP2.

The 100B and 700B labels and positions come from the stored `data-002`
fixtures with the production 128,256-token tokenizer. Hidden states and
weights are seeded replay inputs. Timing uses Inductor, AdamW, cap 30, S4096,
eight chunks, five warmup iterations, and seven samples per arm. Each time
reports the median of the slowest rank. Memory is the highest GIFT device
peak across samples and ranks. The TP2 control repeats both arms in reverse
order. The results describe a head and pipeline-schedule replay on the same
SR008 H100 node. The replay carries the folded MTP activations through
the pipeline stubs.

| Shape | H100s | Parallelism | MTP | Default ms / GiB | Optimized ms / GiB | Wall change |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 100B | 2 | TP2 | 1 | 351.22 / 13.32 | 222.01 / 12.34 | -36.8% |
| 100B | 4 | TP4 | 1 | 188.19 / 8.19 | 121.12 / 7.70 | -35.6% |
| 100B | 8 | TP8 | 1 | 120.85 / 5.86 | 93.82 / 5.63 | -22.4% |
| 100B | 4 | TP2 × DP2 × PP1, FSDP2 | 1 | 355.89 / 11.57 | 225.92 / 9.86 | -36.5% |
| 100B | 4 | TP2 × DP2 × PP1, GFSDP2 | 1 | 348.69 / 10.33 | 199.12 / 8.85 | -42.9% |
| 700B | 8 | TP2 × DP2 × PP2, FSDP2 | 1 | 733.71 / 27.76 | 551.26 / 26.09 | -24.9% |
| 700B | 8 | TP2 × DP2 × PP2, GFSDP2 | 1 | 722.29 / 23.47 | 504.68 / 21.00 | -30.1% |
| 100B | 8 | TP2 × DP2 × PP2, FSDP2 | 10 | 1,758.33 / 43.93 | 1,096.25 / 35.84 | -37.7% |
| 100B | 8 | TP2 × DP2 × PP2, GFSDP2 | 10 | 1,748.49 / 40.83 | 1,067.90 / 32.13 | -38.9% |
| 700B | 8 | TP2 × DP2 × PP2, FSDP2 | 10 | OOM | 2,636.36 / 70.45 | — |
| 700B | 8 | TP2 × DP2 × PP2, GFSDP2 | 10 | OOM | 2,605.85 / 66.87 | — |

The GFSDP2 writer validates the alignment of the hidden operand against
its cuBLASLt plan. The 100B PP1 CUDA route fell from 378.82 ms to 199.12 ms
when the heuristic could plan for normal CUDA allocation alignment. The
first figure is the earlier, conservative-alignment diagnostic. Both
700B MTP10 default arms ran out of device memory during the schedule.

A three-arm GFSDP2 check reset each measured call to the same weights and
AdamW state. Reference CE and CUDA CE with native dW had identical head
gradients and AdamW updates. Direct FP32 accumulation matched its FP64
reference within 3.17e-8 on the PP2 MTP10 replay. One BF16 accumulation
rounded to zero where direct accumulation retained -7.73e-6. The two
updates were zero and approximately 2.2e-4, respectively. All three
updates and optimizer states matched their fused local AdamW replays bit
for bit. [Same-state replay](../../.tmp/tp-vocab/oracle-verified/pp2-mtp10/adam-oracle-rank-4.json)

Active distributed top-k preserves the existing exchanges. Its PP2
regression checks all four microbatches after the main-head targets are
stitched. The current TP modelling hook uses the reference CE on steps
when it observes the head.

[GPU replay runner](tp_vocab.py) · [Per-arm timings](../../.tmp/tp-vocab/timings.json) · [Unit check](../../.tmp/tp-vocab/post-1/pytest.log)

## TP chunk lifetime and PP accuracy hook

Two targeted eager H100/NCCL checks reproduced both issues at `8ef7f8b4b` and exercised the fixes on the same pair of GPUs. The earlier speed runs did not check either the lifetime of the previous shard at the next projection or CUDA CE selection with the PP2/TP1 stock accuracy hook installed.

* **TP2, PP1.** With the 100B head fixture (B2, S4096, H4096, V128256, MTP1, eight chunks, softcap 30), each previous gradient shard still owned 262,668,288 bytes when the next projection began. After the fix, a weak reference to its backing storage had expired before projections 2 through 8 on both ranks. Loss, sampled hidden and weight gradient hashes, and TP collective counts matched before and after.
* **PP2, TP1.** A four-stage interleaved GFSDP2 schedule ran four microbatches with two loss chunks each. With stock token accuracy configured, the head rank previously made zero consuming CE calls on ordinary and monitored steps. After the fix it made eight plain calls on the ordinary step and eight observed calls on the monitored step. Main-head top-k IDs and counts matched the reference, as did loss and local parameter gradients on this fixture. The callback regression also exercises the monitoring interval and fallback with an additional user hook.

The TP allocation samples describe live storage at the next projection boundary. Full-training peak memory and step time were outside these checks. The pure-TP replay's `--mode verify` checks this lifetime on subsequent runs. [Per-rank measurements and source hashes](evidence/tp-chunk-lifetime-pp-accuracy.json) · [TP replay](tp_vocab.py) · [Callback regression](../../gift/tests/unit_tests/callbacks/test_lm_head_observation.py)
