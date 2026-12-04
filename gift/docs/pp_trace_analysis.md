# Reading TorchTitan pipeline-parallel traces

Use the trace to identify which rank, stage and microbatch changed, measure the cost, and explain how it affected step time. Measure local work at the level of one schedule action on one rank. Use a completed run as the unit of an A/B performance comparison.

**Start with two short scripts.**

1. Print one row per trace file with the global rank, pipeline-parallel (PP) rank, logical stages, step window, and count of each action type. Check whether you have traces from both sides of the stage boundary you want to investigate.
2. Print one row per PP rank with step duration, compute busy time, communication time outside compute, and the start and end of pipeline work on the GPU. If a stage takes longer, inspect its forward (F) and backward (B) actions. If the gap between actions grows, check when the neighboring rank was ready. If the extra time falls after the pipeline finishes, inspect gradient clipping, collectives and the optimizer step.

## 1. Map the stages and choose a window

Read the schedule, PP degree, number of virtual stages, modules assigned to each stage, microbatch size (MBS), local batch size (LBS), global batch size (GBS) and sequence length from the saved run configuration. Use the stage construction log or schedule annotations to map global ranks to PP ranks and logical stages. With interleaving, one GPU hosts multiple stages. If the partition changes between runs, match layers by fully qualified module name (FQN). A layer can move to another rank.

Read the `traceEvents` array in each torch.profiler file. A complete event (`ph = X`) spans `[ts, ts + dur)`. Torch profiler Chrome traces express both fields in microseconds. Choose a fully captured `ProfilerStep#N` and record its boundaries. Compare the same phase of training in A and B. Compare whole-step times at equal token counts. When token counts differ, use tokens per second per GPU (TPS/GPU). Check input shapes when comparing individual operations. If MBS changes, report both ms/microbatch and ms/token. Microbatch numbering can restart when the schedule repeats within an optimizer step. Include the repetition index in the action key.

Use training logs to obtain median step time or TPS/GPU after warmup. Report the step numbers and exclude profiler capture and trace export. A profiled step gives the timing breakdown. Use independent runs to estimate run-to-run variation.

## 2. Attribute GPU work to schedule actions

1. Find CPU events in the `user_annotation` category. For example, `PP:14B3` is the backward pass of logical stage 14 for microbatch 3. Record rank, stage, phase, microbatch, start and end. Check action types against the schedule. If backward is split into input-gradient and weight-gradient actions, track them separately.
2. Within each CPU action interval, collect kernel launches and asynchronous copies from `cuda_runtime` and `cuda_driver` in the same process. Search all CPU threads, including autograd worker threads. Match each launch's `args.correlation` to GPU events in the same process/device trace. A launch can produce multiple events. Count each GPU event once.
3. Attribute a kernel to the action that launched it even if GPU execution starts after the CPU annotation ends. When actions overlap on different threads, use the enclosing CPU operation, a flow event or an external ID to resolve ownership. Keep ambiguous events in a separate group. Account separately for launches outside PP actions, including optimizer work.
4. Keep GPU intervals for compute, communication and copies. Identify NCCL kernels by name and verify the collective using the CPU operation, process group and message size. HybridEP can communicate through its own kernels. If those kernels cannot be separated reliably, label the metric “non-NCCL kernels, including HybridEP.” Use graph annotations to locate operations inside a graph. Their spans include gaps, and the same graph can appear on several streams.

**Check the script in Perfetto.** Open one F and one B. For each, verify the first and last GPU kernels, their streams, and at least one CPU launch → correlation ID → GPU kernel match against the script's output. Check that each attributed kernel has one owner and that merged busy time fits within the measurement window.

## 3. Measure time and check coverage

**Cost per action.** For each class, sort intervals from all GPU streams by start time, merge overlaps and sum the merged durations. Kernels spanning 0–8 and 5–10 ms on two streams give 10 ms busy and 3 ms of overlap. Record CPU annotation duration and call count separately. For each stage and schedule repetition, report the first F, the median and range of ordinary F and B actions separately, and the final B with any following `REDUCE_GRAD`. A once-per-step reduction can disappear from the median. Mark visible `UNSHARD` and `RESHARD` actions. Check that the first and last microbatches are present and exclude truncated actions from the statistics.

**Overlap per rank.** Within one step window, form the union of compute intervals C and the union of communication intervals K. The duration of their intersection is overlap time. The part of K outside C is communication with no concurrent compute. To measure GPU idle time, subtract the union of all observed kernels, copies and memsets from the window. A gap on one compute stream can coincide with work on another. For rank-level totals, merge the original intervals across all virtual stages on the rank.

**Coverage.** On each rank, check F/B counts per stage against the expected microbatch count in each schedule repetition. For a given kernel class, divide the duration of the union of attributed intervals by the duration of the union of all intervals in that class. Clip both to the same step window. Report coverage, ambiguous match count and the largest unattributed intervals. Distinguish a missing annotation, an unmatched launch and a measured zero. If only four of 64 ranks were traced, specify which PP positions they represent.

## 4. Explain the change in step time

Start with all observed stages. Compare F/B time per microbatch, call counts and the operations each stage executes. Trace the dependency for the next microbatch: which rank sends the activation or gradient, when the buffer becomes ready, and when the peer can proceed. For one prominent gap, identify the GPU actions immediately before and after it. If a reduce-scatter continues after B, check both the start of that microbatch's `SEND_B` and the start of the next local computation. These are separate dependencies. If the trace shows only coincident timing, report the cause as a hypothesis. Across ranks, match microbatch IDs and send/receive pairs. Verify clock synchronization before subtracting timestamps from different hosts.

- **Suspected CPU synchronization.** Follow one microbatch through the CPU call (such as `aten::item`), any device-to-host copy or CUDA synchronization, the end of the wait, the next CPU launch and its GPU kernel start. Measure the wait and how much of it left the GPU idle. Count occurrences per step and check the same sequence in A. Previously queued GPU work can hide a CPU wait.
- **Long SendRecv or collective.** Check message size, process group, overlap and peer readiness. A rank that enters NCCL early can spend much of the kernel duration waiting for its peer. If the peer trace is missing, describe the observed wait and identify the dependency that needs verification. Count idle time as a PP bubble when a schedule dependency explains it, such as waiting for an input activation. Account for pipeline fill and drain separately.
- **Change on the final stage.** Check the placement of multi-token prediction (MTP), the output projection and the loss implementation. With chunked loss, some output-head gradients are computed inside F. To test for recomputation, look for repeated calls to specific operators and changes in the kernel mix during B. The B/F ratio alone cannot establish the cause.

## 5. Report the result

Lead with the change in TPS/GPU or step time. Give one line per material difference with A, B, the absolute delta, units, rank, stage, phase, window and trace file. For a local cause, identify one microbatch the reader can inspect and count similar occurrences. Compare the delta with baseline variation. State which dependencies the trace establishes and which events merely overlap in time. Overlap and waits prevent individual stage speedups from adding directly to a step speedup. [A/B report format](../.claude/skills/analyze-perf-setups/SKILL.md)

**L32 example.** At step 7 in runs 1125775 and 1131848, median GPU busy time for non-NCCL kernels inside S15 F fell from 211.9 to 195.9 ms per microbatch. On rank 48, S15 B fell from 41.3 to 0.0 ms, rounded to one decimal place. On rank 32, S14 B rose from 40.4 to 99.8 ms. The new S14 contained four decoder layers, norm and MTP. S15 held the output projection with chunked loss. Report both stages together to show where the work moved. The 0.0 ms figure covers only kernels inside S15 B. Median ordinary step time over steps 9–13 fell from 25.16 to 20.93 s. This pair measures the effect of the entire repartitioning.
