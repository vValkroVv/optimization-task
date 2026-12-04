import os
from dataclasses import dataclass
from pathlib import Path

import requests

from contrib.job_submitter.job_submitter.core.job_templates.region_configs import (
    DEFAULT_JOB_DISPATCHER_BASE_URL,
    DEFAULT_JOB_DISPATCHER_TOKEN,
    JOB_DISPATCHER_BASE_URL_ENV,
    JOB_DISPATCHER_TOKEN_ENV,
)

from ..config_model import GigaFSDPCheckpointTransferConfig
from .metadata import build_metadata_callback


@dataclass
class CloudCheckpointTransfer:
    source: Path
    destination: str
    config: GigaFSDPCheckpointTransferConfig
    pam_run_id: str

    def submit(self) -> int:
        body = {
            "directory": str(self.source),
            "s3_path": self.destination,
            "exclude": ["/artifacts/**"],
            "delete_on_success": self.config.delete_from_nfs,
            "size_only": True,
            "on_success_callback": build_metadata_callback(
                self.source, self.destination
            ),
            "job_desc": f"checkpoint-transfer-{self.pam_run_id}",
            "workspace_name": os.getenv("MLS_NTB_WORKSPACE_NAME") or "wm-train",
            "queue_name": os.getenv("PAM_QUEUE_NAME") or "shared",
        }
        if priority_class := os.getenv("PAM_PRIORITY_CLASS"):
            body["priority_class"] = priority_class

        url = os.getenv(JOB_DISPATCHER_BASE_URL_ENV, DEFAULT_JOB_DISPATCHER_BASE_URL)
        response = requests.post(
            f"{url.rstrip('/')}/single_job/s3_send",
            json=body,
            timeout=30,
            headers={
                "Authorization": os.getenv(
                    JOB_DISPATCHER_TOKEN_ENV, DEFAULT_JOB_DISPATCHER_TOKEN
                )
            },
            verify=False,
        )
        response.raise_for_status()

        pipeline_id = response.json().get("pipeline_id")
        if not isinstance(pipeline_id, int):
            raise ValueError("JD did not return a checkpoint transfer pipeline ID")

        return pipeline_id
