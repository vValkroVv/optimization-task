"""Summarize the measured top-k microbenchmarks without importing Torch."""

import json
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text())


def series(samples):
    return {
        "wall_median_ms": median(s["wall_ms"] for s in samples),
        "peak_total_gib": max(s["gift_total_peak_gib"] for s in samples),
        "peak_allocated_gib": max(s["allocated_peak_bytes"] for s in samples) / (1 << 30),
        "allocator_retries": sum(s["allocator_retries"] for s in samples),
    }


def head_series(ranks):
    assert [rank["rank"] for rank in ranks] == list(range(4))
    assert all(rank["world_size"] == 4 for rank in ranks)
    aligned = zip(*(rank["samples"] for rank in ranks), strict=True)
    stats = series([sample for rank in ranks for sample in rank["samples"]])
    stats["wall_median_ms"] = median(max(s["wall_ms"] for s in row) for row in aligned)
    return stats


def summarize(probe):
    ce_dir = probe / "ce-results"
    head_dir = probe / "head-results-v2"
    assert (ce_dir / "ce-status").read_text().strip() == "0"
    assert (head_dir / "complete").is_file()
    assert (head_dir / "main-complete").is_file()
    grouped = [load(p) for p in sorted((probe / "head-results" / "grouped").glob("rank-*.json"))]
    assert len(grouped) == 4 and all(rank == grouped[0] for rank in grouped)
    ties_text = (head_dir / "topk-ties.log").read_text()
    ties = json.JSONDecoder().raw_decode(ties_text[ties_text.index("{"):])[0]
    assert ties["30.0"]["raw_ranking_differs_on_rows"]

    ce = {}
    ready = {}
    for cap in (0, 30):
        for arm in ("compiled-native", "cuda-none", "cuda-native", "cuda-main-native"):
            records = [load(ce_dir / f"cap{cap}-r{r}-{arm}" / "rank-0.json") for r in range(2)]
            assert all(record["ce_parity_pass"] for record in records)
            assert all(record.get("top20", {}).get("exact_index_differences", 0) == 0 for record in records)
            ready[cap, arm] = records
            ce[f"{cap}:{arm}"] = [series(record["samples"]) for record in records]
        plain, folded, main = (ready[cap, arm] for arm in ("cuda-none", "cuda-native", "cuda-main-native"))
        for gold, all_rows, main_rows in zip(plain, folded, main, strict=True):
            for field in ("input_sha256_sample", "target_sha256_sample", "weighted_loss", "gradient_sha256_sample", "ce_parity"):
                assert gold[field] == all_rows[field] == main_rows[field], field

    runs = {folder.name: [load(p) for p in sorted(folder.glob("rank-*.json"))] for folder in head_dir.iterdir() if folder.is_dir()}
    head = {}
    head_checks = {}
    for cap in (0, 30):
        current = runs[f"cap{cap}-a-current"]
        no_observer = runs["no-hook-control"] if cap == 30 else runs[f"cap{cap}-a-observer"]
        for tag in ("idle", "current", "observer", "main"):
            measured = [runs[f"cap{cap}-{r}-{tag}"] for r in ("a", "b")]
            head[f"{cap}:{tag}"] = [head_series(ranks) for ranks in measured]
            for ranks in measured:
                for actual, stock, plain in zip(ranks, current, no_observer, strict=True):
                    assert actual["collectives"] == {"gather": 1, "scatter": 1}
                    slots = 8 if tag in ("main", "observer") else 0
                    assert actual["cuda_ce_calls"] == slots == actual["direct_head_dw_calls"]
                    assert actual["loss"] == stock["loss"]
                    if tag != "idle":
                        assert actual["hits_at_1_5_20_and_valid"] == stock["hits_at_1_5_20_and_valid"]
                        assert actual["top20_digest"] == stock["top20_digest"], (tag, cap, actual["rank"])
                    if tag in ("observer", "main"):
                        assert actual["dhidden_digest"] == plain["dhidden_digest"]
                        assert actual["dw_sample_digest"] == plain["dw_sample_digest"]
            head_checks[f"{cap}:{tag}"] = {
                "loss": True, "top20_ids": tag != "idle",
                "dhidden_and_dw_samples_equal_cuda": tag in ("observer", "main"),
            }
    head["30:no_hook"] = [head_series(runs[name]) for name in ("no-hook-control", "no-hook-control-repeat")]
    data = {"grouped_hooks": grouped[0], "ties": ties, "ready_logits": ce, "head": head, "head_checks": head_checks}
    (probe / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    for group in ("ready_logits", "head"):
        print(group)
        for tag, values in data[group].items():
            center = median(x["wall_median_ms"] for x in values)
            peak = max(x["peak_total_gib"] for x in values)
            retries = sum(x["allocator_retries"] for x in values)
            bracket = ", ".join(f'{x["wall_median_ms"]:.3f}' for x in values)
            print(f"{tag:25s} {center:8.3f} / {peak:.3f} ({bracket}) retries={retries}")
    print("ties:", {cap: {k: v for k, v in data.items() if not k.endswith("_ids")} for cap, data in ties.items()})


if __name__ == "__main__":
    summarize(Path(__file__).parent)
