"""Load the stdlib CI inventory without relying on a global scripts package."""

import importlib.util
from pathlib import Path
import sys

_SOURCE = Path(__file__).resolve().parents[2] / "scripts/ci/muon_module_inventory.py"
_SPEC = importlib.util.spec_from_file_location("_muon_ci_inventory", _SOURCE)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
discover_module_classes = _MODULE.discover_module_classes
check_coverage_manifest = _MODULE.check_coverage_manifest
