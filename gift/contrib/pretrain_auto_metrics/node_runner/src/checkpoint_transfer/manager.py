import hashlib
from pathlib import Path

from ..config_model import GigaFSDPCheckpointTransferConfig
from ..logger import Logger
from .cloud import CloudCheckpointTransfer
from .slurm import SlurmCheckpointTransfer


class GigaFSDPCheckpointTransfer:
    def start(
        self,
        source: Path,
        config: GigaFSDPCheckpointTransferConfig,
        run_uuid: str,
        *,
        is_slurm: bool = False,
    ) -> None:
        if not config.upload_to_s3:
            return

        source = source.absolute()
        try:
            experiment_path = source.resolve().parent
            experiment_hash = hashlib.sha256(str(experiment_path).encode()).hexdigest()[
                :32
            ]
            destination = f"{config.get_s3_destination(is_slurm).rstrip('/')}/{experiment_path.name}_{experiment_hash}/{source.name}"
            if is_slurm:
                job_id = SlurmCheckpointTransfer(
                    source, destination, config, run_uuid
                ).submit()
                Logger.info(f"Checkpoint transfer submitted to Slurm: job={job_id}")
                return

            pipeline_id = CloudCheckpointTransfer(
                source, destination, config, run_uuid
            ).submit()
            Logger.info(f"Checkpoint transfer submitted to JD: pipeline={pipeline_id}")
        except (OSError, ValueError, RuntimeError) as error:
            Logger.error(
                f"Checkpoint operation was not confirmed as submitted: {error}"
            )
