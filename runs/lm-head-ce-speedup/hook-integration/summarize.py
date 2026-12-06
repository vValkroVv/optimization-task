"""Summarize repeated GFSDP head runs with the worst-rank memory and time."""

import argparse
import json
from pathlib import Path
from statistics import median


def describe_run(folder):
    records = [json.loads(path.read_text()) for path in sorted(folder.glob("rank-*.json"))]
    assert records and len(records) == records[0]["world_size"], folder
    samples = list(zip(*(rank["samples"] for rank in records), strict=True))
    signatures = [
        {
            field: rank.get(field)
            for field in ("ids_digest", "topk_counts", "loss", "dhidden_digest", "dw_sample_digest")
        }
        for rank in records
    ]
    profile = [
        {
            "cuda_ce": rank["profile"]["cuda_ce_calls"],
            "fused_topk": rank["fused_topk_calls"],
            "direct_dw": rank["profile"]["direct_head_dw_calls"],
            **rank["collectives"],
        }
        for rank in records
    ]
    assert all(value == profile[0] for value in profile), folder
    return {
        "cap": records[0]["config"]["cap"],
        "route": records[0]["config"]["route"],
        "wall_ms": median(max(rank["wall_ms"] for rank in step) for step in samples),
        "total_gib": max(rank["gift_total_peak_gib"] for step in samples for rank in step),
        "max_allocator_retries": max(
            rank["allocator_retries"] for step in samples for rank in step
        ),
        "timed_steps": len(samples),
        "calls_per_rank": profile[0],
        "ranks": signatures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    runs = {
        child.name: describe_run(child)
        for child in args.folder.iterdir()
        if child.is_dir()
    }
    print(json.dumps(runs, indent=2, sort_keys=True))
