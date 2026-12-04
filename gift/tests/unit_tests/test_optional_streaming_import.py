"""The common Trainer and HF loader must not require optional Mosaic streaming."""

import os
from pathlib import Path
import subprocess
import sys


def _offline_environment(tmp_path):
    environment = os.environ.copy()
    environment.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(tmp_path / "hf"),
        HF_DATASETS_CACHE=str(tmp_path / "datasets"),
    )
    return environment


def test_trainer_and_offline_hf_without_streaming(tmp_path):
    script = r"""
import importlib.abc
import runpy
import sys
# Preserve the repository's genuinely-missing Triton shim in this fresh process.
runpy.run_path('tests/unit_tests/conftest.py')
class WithoutStreaming(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'streaming' or fullname.startswith('streaming.'):
            raise ModuleNotFoundError('optional streaming dependency is unavailable', name=fullname)
        return None
assert 'streaming' not in sys.modules
sys.meta_path.insert(0, WithoutStreaming())
from torchtitan.trainer import Trainer
from torchtitan.components.tokenizer import HuggingFaceTokenizer
from torchtitan.datasets.hf.text_datasets import HuggingFaceTextDataLoader
from torchtitan.config.schema.datasets.streaming.text.dataloader import StreamingTextDataLoaderConfig
import torch
loader = HuggingFaceTextDataLoader.Config(dataset='c4_test', infinite=False).build(
    dp_world_size=1, dp_rank=0, seq_len=8, local_batch_size=1,
    tokenizer=HuggingFaceTokenizer.Config().build(tokenizer_path=sys.argv[1]))
inputs, targets = next(iter(loader))
assert targets.shape == inputs['input'].shape == (1,8)
assert targets.dtype == torch.int64
try:
    StreamingTextDataLoaderConfig().build(dp_world_size=1, dp_rank=0,
        seq_len=8, local_batch_size=1, tokenizer=None)
except ModuleNotFoundError as error:
    assert error.name == 'streaming', (error.name, str(error))
else:
    raise AssertionError('Selected unavailable streaming loader must report its dependency')
print('Trainer import, actual offline HF iteration, selected streaming dependency error: PASS')
"""
    tokenizer = os.environ.get("TEST_TOKENIZER_PATH")
    if tokenizer is None:
        # Existing repository tiny tokenizer keeps this test portable and offline.
        tokenizer = str(Path("tests/assets/tokenizer").resolve())
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, tokenizer],
        env=_offline_environment(tmp_path),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
