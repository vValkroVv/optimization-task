import os
import select
import subprocess
import sys
from unittest.mock import patch

import pytest
from filelock import Timeout

from bfcl_eval import utils
from bfcl_eval.constants.category_mapping import ALL_CATEGORIES


@pytest.mark.parametrize("category", ALL_CATEGORIES)
def test_package_data_does_not_require_writable_locks(category):
    with patch.object(utils, "_get_file_lock", side_effect=PermissionError):
        assert utils.load_dataset_entry(category)
        if not utils.is_relevance_or_irrelevance(category):
            assert utils.load_ground_truth_entry(category)


def test_result_operations_ignore_unwritable_project_locks(tmp_path):
    project = tmp_path / "shared_project"
    locks = project / ".file_locks"
    locks.mkdir(parents=True)
    locks.chmod(0o500)
    result = tmp_path / "BFCL_v4_simple_python_result.json"
    script = """
import sys
from pathlib import Path
from bfcl_eval.utils import (
    clean_invalid_json_lines_in_file, load_file, sort_file_content_by_id,
    write_list_of_dicts_to_file,
)
path = Path(sys.argv[1])
entries = [{"id": "simple_python_1"}, {"id": "simple_python_0"}]
write_list_of_dicts_to_file(path, entries)
assert load_file(path) == entries
with path.open("a") as stream:
    stream.write("invalid json\\n")
assert clean_invalid_json_lines_in_file(path) == 1
sort_file_content_by_id(path)
assert load_file(path) == entries[::-1]
"""
    try:
        subprocess.run(
            [sys.executable, "-c", script, str(result)], check=True, timeout=10,
            env={**os.environ, "BFCL_PROJECT_ROOT": str(project)},
        )
        assert list(locks.iterdir()) == []
    finally:
        locks.chmod(0o700)


def test_result_lock_excludes_other_process_and_releases_after_exit(tmp_path):
    target = tmp_path / "result.json"
    script = """
import sys
from bfcl_eval.utils import _get_file_lock
with _get_file_lock(sys.argv[1]):
    print("locked", flush=True)
    sys.stdin.read()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(target)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert select.select([process.stdout], [], [], 5)[0]
        assert process.stdout.readline().strip() == "locked"
        with pytest.raises(Timeout):
            utils._get_file_lock(target).acquire(timeout=0.05)
        with utils._get_file_lock(tmp_path / "another_result.json").acquire(timeout=0.05):
            pass
    finally:
        process.kill()
        process.wait(timeout=5)
        process.stdin.close()
        process.stdout.close()
    with utils._get_file_lock(target).acquire(timeout=1):
        pass
