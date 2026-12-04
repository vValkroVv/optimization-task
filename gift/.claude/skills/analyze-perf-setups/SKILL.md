---
name: analyze-perf-setups
description: Benchmark a TorchTitan feature against an archived model baseline on SR008. Prepare the candidate config, run the requested setups, and compare traces, CUDA memory snapshots and training metrics. Also use to analyze existing runs.
---

# Benchmark a feature against a model baseline

## Select the baseline and run the candidate

1. Use the [setup index](../../../configs/experiments/perf_setups/README.md) to select the config and baseline directory. For a 9B Long candidate run on SR008, select the matching setup under `9b_long_sr008/` and use that directory alone for A.
2. Use the archived runs in that directory as A. Identify run directories by `profiling/config/resolved_config.yaml`. Record the paths, run IDs and number of comparable completed runs. Use precomputed statistics when available.
3. Create a candidate YAML that imports the selected entry point and overrides the feature settings and output directory. For a code-only feature, use the same settings on the feature revision. Give each run a separate output directory outside the baseline archive. Validate the config for the setup’s GPU count and compare its resolved settings with A before submission.
4. For a feature-test request, submit B on the benchmark cluster with the selected GPU type, topology and profiling settings. Run each requested setup, record job IDs and revisions, and follow the jobs to completion. Collect the resolved config, metadata, step logs, TensorBoard events, traces and memory snapshots. Check the completed step count and captured ranks and steps. If B fails, report the failing step and error with its artifact. If the user supplies completed B runs for analysis, start with those artifacts.
5. Compare B with the archived A runs for that same model and setup using the procedure below.

## Establish the comparison

Identify the baseline A, the candidate B, the completed run count for each, and the artifact locations. Record the feature MR or commit when supplied. For a blind comparison, keep the supplied run labels. Compare the saved resolved configs and metadata. Call out changes in batch size, sequence length, routing, parallelism, stage placement or hardware that affect interpretation. Analyze PP and noPP separately. Check the expert-bias update strategy as well as the debug routing flag. If settings differ beyond the feature, report the difference. A feature-only measurement needs controls with matching settings.

## Measure what changed

- **Training logs.** Compare step time and tokens/s/GPU over the same steady-state steps. For the indexed 100-step runs, use steps 9–100 after warmup and profile export. For other capture schedules, select and report a common steady-state window. Check loss (including CE and MTP when available) and gradient norm at matching steps. For PP use loss from the loss-owning stage. Reduce each run to one observation before calculating run-to-run spread.
- **Traces.** Compare the full captured step at matching ranks, phases and microbatches, including work outside the modified code. Match CPU threads and GPU streams by role across runs. Check added, removed or moved operations, call counts, launch order, durations, compute/communication overlap and idle intervals. Merge overlapping GPU intervals when measuring busy time. For PP, map ranks to stages and attribute GPU kernels to schedule actions using the [PP trace guide](../../../docs/pp_trace_analysis.md).
- **Memory snapshots.** Compare equivalent ranks and capture windows. Distinguish allocated or active bytes from reserved bytes and whole-device usage. For a changed peak, identify the allocations, sizes and lifetimes that account for it. State which ranks and steps were captured.
- **Follow the dependency.** For example, to investigate a CPU synchronization, locate the wait, the preceding GPU work, the next CPU launch and the start of its GPU kernel. Measure how much of the wait coincides with GPU idle time and count repetitions. Report independent stream changes separately when the trace does not establish a dependency.

## Report the evidence

Write one compact table per experiment and setup. Lead with the step-level result and the largest local change. Identify the runs, counts and artifacts in the opening line. Give each material deviation its own row.

| Metric and scope | A median [min–max] | B | Δ from A median | Artifact and window |
| --- | ---: | ---: | ---: | --- |
| Step time (s) or throughput (tokens/s/GPU) | | | | Log, steady-state steps |
| Local change (operation, rank, stage or stream role, units) | | | | Trace, action or microbatch |
| Overlap, memory or numerical change, if observed | | | | Trace, snapshot or log, rank and step |

For repeated B runs, show the median and range just as for A. For a new operation, give counts in both variants and the absolute difference. For a single run, give its measured value and state the sample size. Summarize metrics within the observed baseline range in a short note.

Finish with up to three comments tying differences to specific events or allocations, stating the evidence coverage and any unresolved cause. Leave the feature decision to the developer.
