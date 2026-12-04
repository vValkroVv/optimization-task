import json
import runpy
import sys
import time
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from job_submitter.integrations import gitlab
from job_submitter.integrations.gitlab.constants import (
    CI_DIRECTORY,
    STATE_PATH,
    RETENTION_PATH,
    PHASE_ENV,
    STATE_ENV,
    REMOTE_DIR_ENV,
)
from job_submitter.integrations.gitlab.state import PipelineState
from job_submitter.jobs.base import BaseJob

pytestmark = pytest.mark.unit

REFERENCE = {"job_id": "task-42", "region": "SR008", "api": "public"}
IDENTITY = {"CI_PROJECT_ID": "1", "CI_PIPELINE_ID": "2", "CI_COMMIT_SHA": "abc"}


@pytest.fixture(autouse=True)
def ci_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, value in IDENTITY.items():
        monkeypatch.setenv(name, value)
    for name in (STATE_ENV, PHASE_ENV, REMOTE_DIR_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def job():
    job = Mock(spec=BaseJob)
    job.submission_state.return_value = REFERENCE
    return job


@pytest.fixture
def result_state(tmp_path, monkeypatch):
    state = {
        "version": 1,
        "identity": IDENTITY,
        "source_dir": str(tmp_path / "submit"),
        "jobs": {"job": REFERENCE},
    }
    path = tmp_path / "jobs.json"
    path.write_text(json.dumps(state))
    monkeypatch.setenv(STATE_ENV, str(path))
    monkeypatch.setenv(PHASE_ENV, "result")
    return path


@pytest.fixture
def result_pipeline(result_state):
    return gitlab.GitLabPipeline()


def test_default_phase_runs_synchronously(job):
    pipeline = gitlab.GitLabPipeline()
    assert pipeline.submit_or_attach(job)
    pipeline.collect_artifacts()
    job.submit.assert_called_once_with()
    assert not CI_DIRECTORY.exists()


def test_unknown_phase_fails_before_submit(monkeypatch, job):
    monkeypatch.setenv(PHASE_ENV, "typo")
    with pytest.raises(ValueError, match="Invalid MLSPACE_CI_PHASE"):
        gitlab.GitLabPipeline().submit_or_attach(job)
    job.submit.assert_not_called()


def test_submit_records_reference_and_result_retries_attach(monkeypatch, tmp_path, job):
    monkeypatch.setenv(PHASE_ENV, "submit")
    submit = gitlab.GitLabPipeline()
    assert not submit.submit_or_attach(job, "suite")
    with pytest.raises(RuntimeError, match="already submitted"):
        submit.submit_or_attach(job, "suite")

    assert json.loads(STATE_PATH.read_text()) == {
        "version": 1,
        "identity": IDENTITY,
        "source_dir": str(tmp_path),
        "jobs": {"suite": REFERENCE},
    }
    lease = RETENTION_PATH
    assert int(lease.read_text()) > time.time()
    lease.write_text("0")
    monkeypatch.setenv(PHASE_ENV, "result")
    for _ in range(2):
        assert gitlab.GitLabPipeline().submit_or_attach(job, "suite")
    job.submit.assert_called_once_with()
    assert job.attach.call_args_list == [call(**REFERENCE), call(**REFERENCE)]
    assert int(lease.read_text()) > time.time()


def test_remote_submit_and_result_without_local_checkout(monkeypatch, job):
    monkeypatch.setenv(PHASE_ENV, "submit")
    monkeypatch.setenv(REMOTE_DIR_ENV, "/sr008/nonlocal/checkout")
    submit = gitlab.GitLabPipeline()
    assert not submit.submit_or_attach(job)
    assert submit.source_dir == Path("/sr008/nonlocal/checkout")
    assert not RETENTION_PATH.exists()
    monkeypatch.setenv(PHASE_ENV, "result")
    assert gitlab.GitLabPipeline().submit_or_attach(job)
    job.attach.assert_called_once_with(**REFERENCE)


def test_result_requires_submit_artifact(monkeypatch, job):
    monkeypatch.setenv(PHASE_ENV, "result")
    with pytest.raises(RuntimeError, match="Missing submit artifact"):
        gitlab.GitLabPipeline().submit_or_attach(job)
    assert not job.mock_calls


def test_result_rejects_unknown_artifact_version(result_state, job):
    state = json.loads(result_state.read_text())
    state["version"] = 99
    result_state.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="version"):
        gitlab.GitLabPipeline().submit_or_attach(job)
    assert not job.mock_calls


@pytest.mark.parametrize("field", IDENTITY)
def test_result_rejects_foreign_artifact(result_state, monkeypatch, job, field):
    monkeypatch.setenv(field, "different")
    with pytest.raises(ValueError, match="another pipeline/commit"):
        gitlab.GitLabPipeline().submit_or_attach(job)
    assert not job.mock_calls


def test_result_can_attach_when_lease_cannot_be_renewed(result_pipeline, job, caplog):
    result_pipeline.source_dir.mkdir()
    (result_pipeline.source_dir / CI_DIRECTORY).touch()
    assert result_pipeline.submit_or_attach(job)
    job.attach.assert_called_once_with(**REFERENCE)
    assert "Cannot retain submit checkout" in caplog.text


def test_cli_prints_submit_checkout(result_state, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gitlab", "--source-dir"])
    runpy.run_module(gitlab.__name__, run_name="__main__")
    assert capsys.readouterr().out.strip() == str(tmp_path / "submit")


def test_cli_collects_only_regular_logs(result_state, tmp_path, monkeypatch):
    run = tmp_path / "submit" / "run"
    run.mkdir(parents=True)
    (run / "stdout.log").write_text("training output")
    (run / "config.yaml").touch()
    (run / "stderr.log").symlink_to(run / "config.yaml")
    monkeypatch.setattr(sys, "argv", ["gitlab"])
    runpy.run_module(gitlab.__name__, run_name="__main__")
    assert list(Path("run").iterdir()) == [Path("run/stdout.log")]
    assert Path("run/stdout.log").read_text() == "training output"


def test_collect_skips_external_run_directory(result_pipeline, tmp_path):
    result_pipeline.source_dir.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (external / "stdout.log").write_text("private")
    (result_pipeline.source_dir / "run").symlink_to(external, target_is_directory=True)
    result_pipeline.collect_artifacts()
    assert not Path("run").exists()


def test_collect_in_submit_checkout_preserves_logs(result_pipeline, monkeypatch):
    result_pipeline.source_dir.mkdir()
    monkeypatch.chdir(result_pipeline.source_dir)
    Path("run").mkdir()
    Path("run/stdout.log").write_text("local")
    result_pipeline.collect_artifacts()
    assert Path("run/stdout.log").read_text() == "local"


def test_collect_warns_if_submit_checkout_is_missing(result_pipeline, caplog):
    result_pipeline.collect_artifacts()
    assert "unavailable for file logs" in caplog.text


def test_collect_warns_if_logs_cannot_be_copied(result_pipeline, caplog):
    run = result_pipeline.source_dir / "run"
    run.mkdir(parents=True)
    (run / "stdout.log").touch()
    Path("run").touch()
    result_pipeline.collect_artifacts()
    assert "Cannot collect file logs" in caplog.text


def test_failed_save_preserves_previous_artifact(result_state, monkeypatch):
    state = PipelineState.load(result_state, IDENTITY)
    original = result_state.read_bytes()
    state.jobs["other"] = REFERENCE
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", Mock(side_effect=OSError("replace failed")))
        with pytest.raises(OSError, match="replace failed"):
            state.save()
    assert result_state.read_bytes() == original
    assert list(result_state.parent.iterdir()) == [result_state]
