"""Run the real GIFT trainer and record successful head paths per train step."""

from collections import Counter
from functools import wraps
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import torch
import torchtitan
from torchtitan.components import _lm_head_observation, loss
from torchtitan.distributed._fsdp2_head_reduce import _ReuseHeadReduceScatter
from torchtitan.distributed.gfsdp._direct_head_dw import DirectHeadDw
from torchtitan.train import main
from torchtitan.trainer import Trainer


def run(receipts: Path, train_args: list[str]) -> None:
    counts = Counter()
    steps = []

    def counted(fn, key):
        @wraps(fn)
        def call(*args, **kwargs):
            result = fn(*args, **kwargs)
            counts[key] += 1
            return result

        return call

    observed_ce = _lm_head_observation.cuda_ce_observed

    @wraps(observed_ce)
    def observed(*args, **kwargs):
        result = observed_ce(*args, **kwargs)
        if result is not None:
            counts["observed_ce"] += 1
            _, topk, output, grad_output = result
            if kwargs["topk"] == 20 and topk is not None:
                counts["top20"] += 1
            if kwargs["stats"] and output is not None and grad_output is not None:
                counts["modelling"] += 1
        return result

    native_scatter = _ReuseHeadReduceScatter.__call__

    @wraps(native_scatter)
    def reused(self, *args, **kwargs):
        result = native_scatter(self, *args, **kwargs)
        if self.copy_skipped:
            counts["fsdp2_input_reuse"] += 1
        return result

    train_step = Trainer.train_step

    @wraps(train_step)
    def step(self, *args, **kwargs):
        before = counts.copy()
        start = perf_counter()
        result = train_step(self, *args, **kwargs)
        steps.append(
            {
                "step": self.step,
                "optimizer_step_wall_ms": (perf_counter() - start) * 1000,
                "gas": self.gradient_accumulation_steps,
                "paths": dict(counts - before),
            }
        )
        return result

    try:
        with (
            patch.object(_lm_head_observation, "cuda_ce_observed", observed),
            patch.object(loss, "cuda_ce", counted(loss.cuda_ce, "plain_ce")),
            patch.object(DirectHeadDw, "write", counted(DirectHeadDw.write, "gfsdp2_dw")),
            patch.object(_ReuseHeadReduceScatter, "__call__", reused),
            patch.object(Trainer, "train_step", step),
        ):
            main(train_args)
    finally:
        rank = int(os.environ["RANK"])
        record = {
            "rank": rank,
            "torch": torch.__version__,
            "torch_commit": torch.version.git_version,
            "torchtitan": torchtitan.__file__,
            "steps": steps,
        }
        (receipts / f"monitor-rank-{rank}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:])
