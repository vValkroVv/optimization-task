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

The timing replays use compiled loss and the stored production-tokenizer
fixtures. `default` uses ordinary CE and the backend's ordinary gradient path.
`ce` enables CUDA CE and isolates its effect by disabling the specialized `dW`
path in the benchmark. `optimized` also enables FP32 input reuse for FSDP2 or
the schedule-owned direct gradient write for GFSDP2. The GFSDP2 replay uses
four virtual stages and four microbatches. An elementwise stage body exercises
the real pipeline actions with a production-shaped head. CUDA profiles run
after the unprofiled measurements. Per-rank receipts and logs are stored under
`.tmp/lm-head-ce-sharding/<revision>/` in the task checkout.
