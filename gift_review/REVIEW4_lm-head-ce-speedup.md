# Ignored-target gradients in consuming head CE

The head must pass the same gradient to the decoder and optimizer as native CE when a masked target coincides with invalid log-softmax normalization. The previous revision produced a finite loss and zero gradients in a case where native GIFT produced NaNs across a weight gradient. [Original H100 reproduction](REVIEW3_lm-head-ce-speedup.md)

## Design and runtime

The generic and ordered operators now distinguish a well-defined ignored row from an invalid one. An ignored loss remains zero. For an eligible head, softcap and BF16 rounding are monotone, so applying them to a NaN-propagating row maximum also captures saturation. A finite maximum gives a zero gradient. A NaN or infinite public maximum gives a NaN gradient. One negative infinity among finite scores leaves the gradient zero. When cap is positive, an infinite raw score may saturate to a finite public value. Both the consumed buffer and the modelling observer use the resulting public gradient. TP uses the already reduced maximum and exponential sum, so an invalid normalization on a different shard affects all ranks. [Generic](../gift/torchtitan/ops/_cuda_ce.cu) · [Ordered](../gift/torchtitan/ops/_cuda_ce_ordered.cuh) · [TP](../gift/torchtitan/ops/_cuda_ce_sharded.cuh)

This trades the previous unconditional zero fill for a scan on ignored rows. At vocabulary 128256 the ordered path reads 256512 bytes per ignored row, from existing shared memory if the output/top-k observer has staged the row. It performs two cluster barriers. Its usual cap-zero and cap-30 plain kernels keep the same register and stack counts and use 32 more static shared bytes per CTA. The correction adds no tensor, kernel launch, collective or host synchronization. The supervised-row arithmetic, optimizer, loss configuration and checkpoint representations are unchanged. The supported GIFT cap guard excludes standalone subnormal-cap behavior. [Resource listing](../.tmp/head-ce-f7/resources-pinned.txt) · [Supported loss dispatch](../gift/torchtitan/components/loss.py#L879)

## Comparison conditions

Measurements use the local task copy of GIFT recorded at fd0bc3163 plus the prior integration fixes. The immediate before-fix source diff was c18e455672c96524e182ae4de9408e4756473fcae003484fa4eeccd5e4b2aebe. Both extension builds targeted SM90 with the same build.ninja and the pinned PyTorch 2.15.0.dev20260822+cu130 revision 8b353065. The before/after library SHA-256 values are 53bcce2f50b37e79ebd7e28e8b1c2196ce9a9ab5bdcedcb2f50a17330dfc880c and e9e3fbffa28856ed099ae3b628f4e4502a8a12320db0c6819c6ef2d2b40abe1d. The requested allocation was physical H100s 4–7 on job 348aeee9-9f89-4259-90f7-d29556197642. Input fixtures use production-tokenizer data-002 targets and positions, with replayed seeded activations and weights. [Pinned build](../.tmp/head-ce-f7/compile-pinned.log) · [Data contract](../docs/baseline.md#selected-production-tokenizer-and-real-data-inputs)

## Correctness

All 11 new cases failed against the pre-fix SM90 binary and passed against the fixed binary on physical GPUs 6 and 7. The local tests compare native PyTorch autograd with the consuming operator at vocabularies 513 and 128256 and caps 0 and 30. The rows cover finite values plus one negative infinity, all negative infinity, positive infinity and a NaN in the last vocabulary column. They exercise plain, gradient-only observed and staged output/gradient observed calls. The full Unembedding/ChunkedCELoss test verifies fast-path activation and compares actual dH and dW. The two-rank NCCL test puts a NaN on just the last shard of uneven vocabulary 515 with an ignored label, then checks the loss and both local gradients against dense native CE. [Tests](../gift/tests/unit_tests/test_cuda_ce.py) · [Local failures before repair](../.tmp/head-ce-f7/red.log) · [TP failure before repair](../.tmp/head-ce-f7/red-tp.log) · [Post-fix results](../.tmp/head-ce-f7/green.log)

The callback and direct-write suites passed 32 cases. The additional GIFT loss-compile probe captured three graphs and compared eager and compiled MTP loss, hidden/weight gradients and emitted statistics in output-only, gradient-only and combined modes. The allocation probe still saw zero logits-shaped gradient scratch allocations for forward-only generic CE and one for the two capped cases that requested the public gradient. Independent review checked cluster synchronization, padding, signed label offsets, capped infinities and the sharded normalization. [Integration output](../.tmp/head-ce-f7/observation-direct-dw.log) · [Allocation and compile results](../.tmp/head-ce-f7/compile-alloc.log)

The ten existing CUDA CE numerical/directional cases passed with the rebuilt binary. The native FSDP2 and interleaved PP2 × DP2 NCCL suite also passed all six scenarios on every rank, including loss, gradient and optimizer-step comparisons with MTP0 and MTP10. The changed Python tests passed Ruff and formatting, and the GIFT diff passed whitespace checks. [CUDA CE results](../.tmp/head-ce-f7/finite-ce.log) · [Four-rank NCCL results](../.tmp/head-ce-f7/nccl-integration.log)

## Isolated CE cost

One additional alternating before/after pair was repeated twice on GPU 4 for the final C8 chunk of the same 100B fixture. Input shape was [4,512,128256], with eight ignored rows out of 2048. Logits were restored outside the timed interval. Each arm ran ten warmups and twenty measured calls. No foreign CUDA processes were sampled during these runs. With a prepared per-call LUT, the ordered top-20 test requested statistics in both directions. The table gives the median of the two per-run medians and the maximum GIFT total memory estimate across samples.

| Operation | Before, ms | After, ms | Change | Before / after, GiB |
|---|---:|---:|---:|---:|
| Plain CE | 0.7591 | 0.7664 | +0.95% | 2.173 / 2.173 |
| Top-20 and both modelling directions | 4.9152 | 4.9397 | +0.50% | 2.173 / 2.173 |

These small increases were observed on this chunk. The added work scales with the count of ignored rows. A heavily masked SFT batch may behave differently. [Probe](../.tmp/head-ce-f7/observation-perf.py) · [Paired measurement driver](../.tmp/head-ce-f7/measure_observer.py)

## Four-rank head forward/backward

The before-fix and after-fix consuming arms and a native CE control were all rerun on the same physical H100s. Each uses the 100B LM-head fixture with B2/S4096/H4096, vocabulary 128256, eight CE chunks, MTP1 and cap 30. The TP4 replay retained its historical five warmups and seven measured calls. The FSDP2 and interleaved PP2 × DP2 replays used ten warmups and ten measured calls. PP replays four pipeline microbatches per measured call. Observed main and MTP targets included 20 ignored positions out of 16384 folded positions. Input hashes, valid counts, and per-rank route information are recorded with the results. Times are the median of two run medians, each computed from the slowest rank at each measured call. Memory is the maximum native GIFT total GPU memory estimate across ranks and measured calls. Profiling for route verification followed the timed window.

| Head configuration | Native CE, ms / GiB | Pre-fix optimized, ms / GiB | Fixed optimized, ms / GiB | Fixed time vs pre-fix | Fixed time / memory change vs native |
|---|---:|---:|---:|---:|---:|
| TP4 | 187.131 / 8.194 | 122.338 / 7.702 | 122.343 / 7.702 | +0.004% | −34.62% / −0.492 GiB |
| FSDP2 on four ranks | 113.443 / 13.288 | 102.794 / 11.325 | 103.284 / 11.325 | +0.48% | −8.96% / −1.963 GiB |
| GFSDP2, PP2 × DP2 | 621.990 / 14.942 | 359.206 / 10.778 | 356.326 / 10.778 | −0.80% | −42.71% / −4.164 GiB |

All 18 accepted runs had zero allocation retries. TP4 had 64 consuming CE calls on every rank. Native FSDP2 had eight consuming CE calls per rank, skipped the identity pack, and retained its reduce-scatter. With PP, the two ranks owning the head each recorded 32 consuming calls and 32 direct dW writes in both optimized arms. The CE-off and optimized arms had the same per-rank NCCL kernel counts. Native control medians differed between repeats by 0.075%, 0.038%, and 0.481% respectively. PRE and POST order was reversed on the repeat. The two clean PP native controls ran after the optimized arms because earlier attempts overlapped another job.

Five attempts overlapped foreign GPU processes during warmup or measurement and were discarded. Preliminary TP runs without continuous process accounting were also excluded. For the accepted windows, the launcher sampled the four GPUs every 0.5 seconds and checked process ownership. The optimized head retains the memory savings on all three fixtures. Measured end-to-end head latency is within 0.81% of the pre-fix version across these three workloads. The FSDP2 run shows a small increase and the PP run a small decrease. Two repeats do not establish sub-percent equivalence on other workloads. The four-rank scope excludes full-model throughput and the separate eight-GPU EP8/EP4 release measurements. [Portable result and samples](../runs/lm-head-ce-speedup/evidence/ignored-targets-f7.json) · [Per-rank receipts and activation](../.tmp/head-ce-f7/local-perf/summary.json)
