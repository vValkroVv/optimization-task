# CUDA CE and native GIFT LM-head comparison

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
benchmark. Both CUDA CE arms of the GFSDP2 replay defer reduction to the
pipeline schedule. `optimized` additionally reuses the FP32 reduce-scatter
input for native FSDP2 or writes the weight gradient directly for GFSDP2.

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
for bit. [Same-state replay](evidence/tp-adam-oracle-rank-4.json)

Active distributed top-k preserves the existing exchanges. Its PP2
regression checks all four microbatches after the main-head targets are
stitched. The current TP modelling hook uses the reference CE on steps
when it observes the head.

[GPU replay runner](tp_vocab.py) · [Per-arm timings](evidence/tp-vocab-timings.json) · [Unit check](evidence/tp-vocab-pytest.log)

## Full-step monitoring and PP4/PP8 validation

The SR008 runs used eight H100s and the training-source delta in `068fd1455`.
The 13 modified or added files under `gift/` matched their local SHA256
hashes. The remote checkout used `da74feccb` with that source delta applied
in the working tree. Each suite verified the source manifest before launch.
The image used PyTorch `8b353065ce260336c5fdfa74d754e8bd9b91b062`,
CUDA 13.0 and NCCL 2.30.7. Run directories and rank logs are under
`.tmp/lm-head-pp8-validation/` in the SR008 task checkout.
[Tested source manifest](evidence/pp-validation-source.sha256) · [GIFT MR revision](https://gitlab.ai.cloud.ru/gigallms/torchtitan/-/tree/fd0bc3163)

### Monitored AdamW step

All four arms completed a GIFT Trainer step on an eight-layer 100B crop with
19.0B parameters, PP1 × DP8 × EP8, BF16, full activation checkpointing, MTP1,
cap 30 and eight CE chunks. Each arm used seed 2048 and the same 512 samples
of length 4096 from `data-002`. The config enabled model and loss compilation.
The standard `monitored.yaml` logging interval was set to one, so the callback
ran the monitored model blocks in eager mode on the captured step.

| Backend | Loss, CE off / on | Gradient norm, CE off / on | First step, s, CE off / on | Rank 0 peak, GiB, CE off / on |
| --- | ---: | ---: | ---: | ---: |
| FSDP2 | 15.38872051 / 15.38872051 | 2.567940 / 2.568028 | 203.43 / 183.24 | 50.99 / 50.98 |
| GFSDP2 | 15.37538815 / 15.37538815 | 2.500205 / 2.500530 | 201.18 / 279.81 | 63.64 / 64.91 |

Within each pair, the logged loss, top-1/5/20 accuracy, and 2,096,640 valid
tokens matched exactly. All 52 LM-head statistics were finite. The largest
absolute difference among the logged head statistics was `6.94e-18` in
both pairs. Per rank, both CUDA arms recorded 256 observed CE calls with
top-20 and modelling. FSDP2 reused the FP32 reduce-scatter input 32 times.
GFSDP2 made 256 direct writes to the FP32 head gradient slot. The cold
step times include compilation and use the slowest rank. The rank 0
memory peak is the Trainer's `memory/train/total_peak_mem` metric.

On the GFSDP2 pair, rank 0's 1.264 GiB total increase consists of 1,292 MiB
of additional peak PyTorch reservation and 2 MiB of non-PyTorch memory
at reporting time. Step-1 TensorBoard also shows peak allocated memory
rising from 60.924 to 62.020 GiB and allocated memory at batch end from
57.137 to 58.233 GiB. The startup model footprint was 32.72 GiB in both
arms. The original run saved step scalars. Matched allocator snapshots below
identify the source of the increase. [GIFT total peak calculation](../../gift/torchtitan/tools/utils.py#L278)

The SR008 run directory is `monitored-v3/`. [Trial config](evidence/monitored.yaml) · [Rank counters and TensorBoard scalars](evidence/monitored-summary.jsonl)

#### GFSDP2 memory attribution

The original CUDA arm ran first and populated the compiler caches. The
repeat used the same eight-GPU job with rank 0 native allocator snapshots.
Both warm arms used the populated caches. The cold arm kept CUDA CE enabled
and used empty Triton and TorchInductor cache directories.

| Cache | CUDA CE | Peak allocated through backward, GiB | Full-step peak allocated, GiB | Trainer total peak, GiB |
| --- | --- | ---: | ---: | ---: |
| Warm | Off | 45.793 | 60.924 | 63.640 |
| Warm | On | 43.773 | 60.926 | 63.640 |
| Cold | On | 44.867 | 62.020 | 64.907 |

With the same cache, CUDA CE saved 2.020 GiB through backward. The peak
of the full step occurred during batch-end monitoring after AdamW. The
Trainer total peak matched to the byte. The warm CUDA arm retained an
extra 8 MiB at batch end, split between the 4 MiB direct-write workspace
and 32 BF16 softcap tables of 128 KiB each.

Both CUDA arms began the step with identical allocated bytes. After the
first cold microbatch, 24 additional live allocations from Flash Linear
Attention occupied 1,091 MiB. The allocation stacks identify GDN's
forward `h`, backward `dh` (128 MiB each), QKV and other intermediate
tensors. All 24 addresses were still live after AdamW and batch-end
monitoring. The cold arm reproduced the original 62.020 GiB allocated
peak and 64.91 GiB total peak. PyTorch's reported peak reservation rose
from 61.098 to 62.363 GiB between the matched warm and cold CUDA arms.
[GDN call site](../../gift/torchtitan/models/common/attention/linear/fla_custom_ops.py#L178)

The cold Triton timing cache records one rejected `dhu` autotune candidate.
It requested 255,500 bytes of shared memory per block and exceeded the
H100 limit of 232,448 bytes. A CPU reproduction with the installed Triton
code showed how the first rejection creates a traceback cycle that holds
caller tensors until cyclic GC runs. GIFT disables automatic cyclic GC.
The GPU snapshots establish the live bytes and allocation sites. The
reference chain is an inference from the timing cache and CPU reproduction.
[Triton failure path](https://github.com/triton-lang/triton/blob/3f6e41132b5edf639bfb872ad73d4688765e08b8/python/triton/compiler/compiler.py#L448-L468) · [H100 shared-memory limit](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#unified-shared-memory-l1-texture-cache) · [GIFT garbage collection](../../gift/torchtitan/tools/utils.py#L53)

The SR008 run directories are `monitored-alloc-ab/` and
`monitored-alloc-cold/`. Both contain native snapshots and all rank
receipts. [Warm allocation diff](evidence/allocator-warm-deltas.jsonl) · [Cold allocation diff](evidence/allocator-cold-deltas.jsonl) · [Warm CE off phases](evidence/allocator-warm-off-phases.json) · [Warm CE on phases](evidence/allocator-warm-on-phases.json) · [Cold CE on phases](evidence/allocator-cold-on-phases.json)

### PP schedule and collective replay

The replay used the actual GIFT `Interleaved1F1B` schedule and parallelized
100B head with a bias-only stage body. It used the stored 100B fixture,
width 4096, vocabulary 128,256, 64-token slices, MTP1, cap 30, BF16 and
two CE chunks. Each arm ran two warmup schedule steps and one recorded
forward/backward step across two virtual stages per rank. Loss matched
exactly in all four cases. The maximum absolute input-gradient difference
was `2.98e-8`. The maximum FP32 parameter-gradient differences were
`4.77e-7` for FSDP2 and `3.67e-5` for GFSDP2.

| Backend | Layout | Microbatches | Head reduce-scatters per head rank, CE off / on | CUDA-path activity per head rank |
| --- | --- | ---: | ---: | --- |
| FSDP2 | PP4 × DP2 | 8 | 8 / 8 | 16 CE calls, 8 FP32 input reuses |
| GFSDP2 | PP4 × DP2 | 8 | 2 / 2 | 16 CE calls, 16 direct dW writes |
| FSDP2 | PP8 × DP1 | 16 | 0 / 0 | 32 CE calls |
| GFSDP2 | PP8 × DP1 | 16 | 2 / 2 on the singleton DP group | 32 CE calls, 32 direct dW writes |

Both warmed arms matched the c10d and NCCL collective order, groups, sizes,
and dtypes on all ranks, including pipeline P2P. The head counts select
reduce-scatter operations over the 525,336,576-element weight gradient.
PP4 exercised real two-rank sharding. PP8 used size-one DP groups on the
eight available GPUs. PP8 × DP2 requires 16 GPUs.

The SR008 run directory is `pp-retry/`. [Replay runner](pp_replay.py) · [Collective and parity summaries](evidence/pp-replay-summary.jsonl)

### Full PP Trainer steps

The GIFT 3.5 debug model used 15 decoder blocks, MTP1, cap 30, BF16 and eight
CE chunks. Both pipeline layouts processed 16 global rows from `data-002`
at sequence length 4096. Every successful arm completed one AdamW update
on all ranks at learning rate 0.0008 and logged 65,520 valid tokens.
Within each pair, the largest loss difference was `9.54e-7` and the
largest relative gradient-norm difference was 0.044%.

| Backend and layout | First step, s, CE off / on | Logging-rank peak, GiB, CE off / on | CUDA-path activity per head rank |
| --- | ---: | ---: | --- |
| FSDP2 PP4 × DP2 | 16.97 / 16.82 | 9.17 / 8.52 | 64 CE calls, 8 FP32 input reuses |
| GFSDP2 PP4 × DP2 | 16.73 / 16.50 | 8.85 / 8.56 | 64 CE calls, 64 direct dW writes |
| FSDP2 PP8 × DP1 | 22.50 / 72.92 | 7.32 / 6.65 | 128 CE calls |
| GFSDP2 PP8 × DP1 with diagnostic seeding | 21.74 / 21.72 | 7.34 / 6.93 | 128 CE calls, 128 direct dW writes |

Timing includes first-call setup and uses the slowest rank. The memory
column uses the last-stage logging rank, rank 6 at PP4 and rank 7 at PP8.

The native GFSDP2 PP8 × DP1 arms stopped before the first loss call with
the same weight-initialization error with CE off and on. GIFT's seed helper
skips the DTensor RNG tracker when world size equals PP degree, while
ragged weight initialization requires the tracker. The diagnostic created
that tracker for the singleton FSDP mesh using GIFT's seed for each PP
rank. The step then passed in both CE modes. The native startup issue
remains open. [Seed helper](../../gift/torchtitan/distributed/utils.py#L223) · [Ragged initializer](../../gift/torchtitan/distributed/gfsdp/_random.py#L114)

The SR008 logs are in `pp4-training-first/`, `pp8-training-first/`,
`pp8-training-baseline/`, and `pp8-training-rng-diagnostic/`.
Earlier launch failures are recorded in `monitored-first/`,
`monitored-v2/`, and `pp-first/`.
[PP4 config](evidence/pp4_training.yaml) · [PP8 config](evidence/pp8_training.yaml) · [Diagnostic seeding](pp_only_gfsdp_probe.py) · [Rank counters and TensorBoard scalars](evidence/pp-training-summary.jsonl)
