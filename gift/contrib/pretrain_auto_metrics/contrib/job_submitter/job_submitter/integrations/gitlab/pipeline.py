from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING

from .artifacts import collect_logs
from .constants import (
    IDENTITY_VARIABLES,
    PHASE_ENV,
    REMOTE_DIR_ENV,
    STATE_ENV,
    STATE_PATH,
)
from .retention import renew_checkout, retain_checkout
from .state import PipelineState

if TYPE_CHECKING:
    from job_submitter.jobs.base import BaseJob


class GitLabPipeline:
    def __init__(self) -> None:
        self.phase = os.environ.get(PHASE_ENV, "run")
        self._state_path = Path(os.environ.get(STATE_ENV, STATE_PATH))
        self._identity = {name: os.environ.get(name, "") for name in IDENTITY_VARIABLES}

    def _load_state(self) -> PipelineState:
        return PipelineState.load(self._state_path, self._identity)

    @property
    def source_dir(self) -> Path:
        return self._load_state().source_dir

    def submit_or_attach(self, job: BaseJob, key: str = "job") -> bool:
        if self.phase == "run":
            job.submit()
            return True
        if self.phase == "submit":
            self._submit(job, key)
            return False
        if self.phase == "result":
            self._attach(job, key)
            return True
        raise ValueError(f"Invalid MLSPACE_CI_PHASE: {self.phase!r}")

    def _submit(self, job: BaseJob, key: str) -> None:
        submission_state = job.submission_state
        path = self._state_path
        remote_dir = os.environ.get(REMOTE_DIR_ENV)
        if path.exists():
            state = self._load_state()
        else:
            state = PipelineState(path, self._identity, Path(remote_dir or Path.cwd()))
        if key in state.jobs:
            raise RuntimeError(
                f"Job {key!r} already submitted; retry the result job instead"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryFile(dir=path.parent) as probe:
            probe.write(b"{}")
        if not remote_dir:
            retain_checkout(state.source_dir)
        job.submit()
        reference = submission_state()
        state.jobs[key] = reference
        state.save()
        print(f"Saved ML Space job {key}: {reference['job_id']} in {path}", flush=True)

    def _attach(self, job: BaseJob, key: str) -> None:
        state = self._load_state()
        reference = state.jobs[key]
        job.attach(**reference)
        renew_checkout(state.source_dir)
        print(f"Resuming ML Space job {key}: {reference['job_id']}", flush=True)

    def collect_artifacts(self) -> None:
        if self.phase == "result":
            collect_logs(self.source_dir)
