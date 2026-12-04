import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import job_submitter.jobs.base as base_module
from job_submitter.core.cloud_api import CloudApi, CloudJobReference
from job_submitter.core.job_config import JobTemplate
from sber_tests.factories import DummyJob


@pytest.mark.unit
class TestBaseJobStatics:
    def test_get_instance_type_by_region(self) -> None:
        assert DummyJob._get_instance_type("SR004", 8) == "a100.8gpu"
        assert DummyJob._get_instance_type("SR006", 2) == "a100.2gpu.16C.486G"
        assert DummyJob._get_instance_type("SR008", 4) == "a100plus.4gpu.80vG.48C.728G"

    def test_get_instance_type_raises_for_unknown_region(self) -> None:
        with pytest.raises(ValueError):
            DummyJob._get_instance_type("UNKNOWN", 8)

    def test_parse_helpers(self) -> None:
        raw = (
            "ClusterName = my_cluster\nSlurmctldHost[0]=host1\nSlurmctldHost[1]=host2\n"
        )
        urls = DummyJob._parse_url(raw)
        assert urls == ["http://host1:6820", "http://host2:6820"]
        assert DummyJob._parse_cluster_name(raw) == "mycluster"

    def test_llm_f_root_returns_parent_workspace(self) -> None:
        job = DummyJob(user_login="u", exp_name="e")
        expected = (
            Path(base_module.__file__).absolute().parent.parent.parent.parent.parent
        )
        assert job.llm_f_root == expected


@pytest.mark.unit
class TestBaseJobResolvers:
    def test_resolve_queue_name_priority(self, monkeypatch) -> None:
        job = DummyJob(
            user_login="u", exp_name="e", region="SR008", submission_type="cloud"
        )
        assert job._resolve_queue_name() == "shared"

        job.queue_name = None
        monkeypatch.setenv("PAM_QUEUE_NAME", "giga-prod")
        assert job._resolve_queue_name() == "giga-prod"

    def test_resolve_priority_class_for_shared_queue(self, monkeypatch) -> None:
        job = DummyJob(
            user_login="u",
            exp_name="e",
            region="SR008",
            submission_type="cloud",
            queue_name="shared",
        )
        monkeypatch.delenv("PAM_PRIORITY_CLASS", raising=False)
        assert job._resolve_priority_class() is None

    def test_to_config_builds_job_template(self, monkeypatch) -> None:
        job = DummyJob(
            user_login="u", exp_name="e", region="SR008", submission_type="cloud"
        )
        monkeypatch.setattr(job, "_get_current_region", lambda: ("SR008", "cloud"))

        cfg = job.to_config()
        assert isinstance(cfg, JobTemplate)
        assert cfg.job_desc == "u | e"
        assert cfg.script == "echo test"
        assert cfg.region == "SR008"


@pytest.mark.unit
class TestBaseJobRestoration:
    @pytest.mark.parametrize("api", ["public", "gateway"])
    def test_attach_restores_monitoring_without_resubmitting(self, monkeypatch, api):
        state = {"job_id": "existing-job", "region": "SR006", "api": api}
        handle = SimpleNamespace(
            job_name="existing-job",
            status=Mock(return_value="Job status=Completed"),
            logs=Mock(return_value="restored job logs\n"),
        )
        attach = Mock(return_value=handle)
        submit = Mock()
        before_submit = Mock()
        monkeypatch.setattr(base_module.CloudBackend, "attach", attach)
        monkeypatch.setattr(base_module.CloudBackend, "submit", submit)
        monkeypatch.setattr(DummyJob, "_before_submit", before_submit)
        job = DummyJob(user_login="u", exp_name="e", submission_type="slurm")

        restored = job.attach(**json.loads(json.dumps(state)))
        result = restored.monitor(
            initial_wait_seconds=0,
            poll_interval_seconds=0,
            post_completion_wait_seconds=0,
            logs_retry_attempts=1,
        )

        assert restored is job
        assert job.submission_state() == state
        assert job.region == "SR006"
        assert job.submission_type == "cloud"
        assert result.final_status == "Job status=Completed"
        assert result.logs == "restored job logs\n"
        attach.assert_called_once_with(
            CloudJobReference("existing-job", "SR006", CloudApi(api))
        )
        submit.assert_not_called()
        before_submit.assert_not_called()

    @pytest.mark.parametrize(
        ("job_id", "region", "api", "error"),
        [
            ("", "SR008", "public", "ML Space job ID must not be empty"),
            ("   ", "SR008", "public", "ML Space job ID must not be empty"),
            ("existing-job", "UNKNOWN", "public", "Unsupported cloud region"),
            ("existing-job", "SR008", "unknown", "is not a valid CloudApi"),
        ],
    )
    def test_attach_rejects_invalid_reference_before_connecting(
        self, monkeypatch, dummy_job, job_id, region, api, error
    ):
        attach = Mock()
        monkeypatch.setattr(base_module.CloudBackend, "attach", attach)

        with pytest.raises(ValueError, match=error):
            dummy_job.attach(job_id, region=region, api=api)

        attach.assert_not_called()

    def test_submission_state_requires_submitted_job(self, dummy_job):
        with pytest.raises(RuntimeError, match="No submitted ML Space job to save"):
            dummy_job.submission_state()
