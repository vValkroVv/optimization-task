"""Audit top-k IDs at the BF16 softcap tie boundary on native H100 geometry."""

import json

import torch

from benchmark import compiled_softcap
from torchtitan.models.common.regularization import apply_softcap


def main():
    device = torch.device("cuda")
    logits = torch.zeros((4, 512, 128256), dtype=torch.bfloat16, device=device)
    high = torch.arange(80, 120, dtype=torch.float32, device=device)
    logits[0, 0, 90043:90083] = high
    logits[0, 1, 90043:90083] = high.flip(0)
    logits[1, 0, 56000:56040:2] = high[:20]
    logits[1, 0, 94080:94120:2] = high[20:]
    results = {}
    for cap in (0.0, 30.0):
        with torch.no_grad():
            native = apply_softcap(logits, cap)
            expected = native.topk(20, dim=-1).indices[:2]
            tied_row = native[0, 0, 90043:90083].unique().numel()
            del native
            observed = logits[:2] if cap == 0 else compiled_softcap()(logits[:2], cap)
            actual = observed.topk(20, dim=-1).indices
            raw = logits[:2].topk(20, dim=-1).indices
        boundary = (raw != expected).flatten(0, 1).any(-1)
        results[str(cap)] = {
            "rows": expected.shape[0] * expected.shape[1],
            "unequal_geometry_indices": int((expected != actual).sum()),
            "unequal_geometry_rows": int((expected != actual).any(-1).sum()),
            "raw_ranking_differs_on_rows": int(boundary.sum()),
            "capped_unique_values_among_40_high_logits": tied_row,
            "saturated_example_reference_ids": expected[0, 0].tolist(),
            "saturated_example_raw_ids": raw[0, 0].tolist(),
        }
    print(json.dumps(results, indent=2))
    assert results["30.0"]["raw_ranking_differs_on_rows"] > 0


if __name__ == "__main__":
    main()
