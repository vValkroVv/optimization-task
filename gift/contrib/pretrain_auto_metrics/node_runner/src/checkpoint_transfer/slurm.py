import os
from dataclasses import dataclass
from pathlib import Path

from contrib.job_submitter.job_submitter.jobs.transfers.rclone_copy import RcloneCopyJob

from ..config_model import GigaFSDPCheckpointTransferConfig
from .metadata import build_metadata_callback


@dataclass
class SlurmCheckpointTransfer:
    source: Path
    destination: str
    config: GigaFSDPCheckpointTransferConfig
    pam_run_id: str

    def submit(self) -> str:
        cluster = os.getenv("SLURM_CLUSTER_NAME")
        user = os.getenv("SLURM_JOB_USER") or os.getenv("USER")
        if not cluster or not user:
            raise ValueError("Slurm transfer requires cluster and user")

        job = RcloneCopyJob(
            user_login=user,
            exp_name=f"checkpoint-transfer-{self.pam_run_id}",
            region=cluster.strip().lower(),
            source_path=str(self.source),
            destination_path=self.destination,
            exclude=["/artifacts/**"],
            delete_on_success=self.config.delete_from_nfs,
            on_success_callback=build_metadata_callback(self.source, self.destination),
            time_limit="1-00:00:00",
            enable_auto_track=False,
        )
        job.submit()
        if job.submitted_job_id is None:
            raise RuntimeError(
                f"Slurm did not return a checkpoint transfer job ID for {self.source}"
            )

        return job.submitted_job_id
