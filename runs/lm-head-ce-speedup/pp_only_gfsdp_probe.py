"""Exercise the PP-only GFSDP2 trainer after creating its missing DTensor tracker."""

from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.distributed.tensor import _random as dtensor_random

from monitored_probe import run
from torchtitan.distributed import utils


set_determinism = utils.set_determinism


def seed_tracker(parallel_dims, device, debug_config, distinct_seed_mesh_dims):
    set_determinism(parallel_dims, device, debug_config, distinct_seed_mesh_dims)
    assert parallel_dims.world_size == parallel_dims.pp == 8
    assert dtensor_random._rng_tracker is None
    dtensor_random.manual_seed(torch.initial_seed(), parallel_dims.get_mesh("fsdp"))
    assert dtensor_random._rng_tracker is not None


if __name__ == "__main__":
    with patch.object(utils, "set_determinism", seed_tracker):
        run(Path(sys.argv[1]), sys.argv[2:])
