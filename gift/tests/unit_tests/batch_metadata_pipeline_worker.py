"""Spawn entrypoint retaining repository import fixtures for CPU-only tests."""

import importlib
import importlib.util


def run(rank, rendezvous, kind, cp_degree):
    # Spawn does not inherit pytest's import-time conftest setup. Reuse that
    # exact optional-dependency fixture on platforms without Triton; no GPU
    # kernel is exercised by this CPU/gloo worker.
    if importlib.util.find_spec("triton") is None:
        importlib.import_module("tests.unit_tests.conftest")
    from tests.unit_tests.test_batch_metadata_pipeline import _two_stage_metadata

    _two_stage_metadata(rank, rendezvous, kind, cp_degree)
