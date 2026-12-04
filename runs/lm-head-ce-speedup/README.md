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
