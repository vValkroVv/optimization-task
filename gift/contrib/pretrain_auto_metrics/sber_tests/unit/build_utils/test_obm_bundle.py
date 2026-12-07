import re
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_obm_bundle_preserves_new_dataset_versions(tmp_path):
    old = tmp_path / "one-button-metrics" / "data"
    new = tmp_path / "new_obm" / "data"
    for directory in (old, new):
        directory.mkdir(parents=True)
        (directory / "shared.dvc").write_text("same revision\n")
        (directory / "shared").write_text("shared data\n")
    (old / "changed.dvc").write_text("old revision\n")
    (old / "changed").write_text("old data\n")
    (new / "changed.dvc").write_text("new revision\n")
    (new / "changed").write_text("new data\n")
    (new / "only_new.dvc").write_text("new benchmark\n")
    (new / "only_new").write_text("new benchmark data\n")

    dockerfile = Path(__file__).resolve().parents[3] / "Dockerfile"
    source = dockerfile.read_text().replace("\\\n", "\n")
    script = re.search(r'(find one-button-metrics -name.*?done) &&', source, re.S)
    assert script is not None
    subprocess.run(["bash", "-c", script.group(1)], cwd=tmp_path, check=True)

    assert (new / "changed").read_text() == "new data\n"
    assert (old / "changed").read_text() == "old data\n"
    assert (new / "only_new").read_text() == "new benchmark data\n"
    assert (old / "shared").stat().st_ino == (new / "shared").stat().st_ino
