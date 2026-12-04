from pathlib import Path
from typing import Iterable, Optional

from .base import CacheScoresBuilder, CacheScoresSpec


class LmmsEvalMetricsDirCacheBuilder(CacheScoresBuilder):
    """PAM S3 upload for lmms-eval without a local cache_scores rebuild.

    Bootstrap CI (``cache_scores.jsonl.zst``) is still produced and published by
    gigavision-eval; this builder only drives ``JD.upload_metrics_and_cache_scores``
    so ``cache_dir_s3_path`` uses the same rclone path as other shooters.
    """

    cache_subdir = None

    def __init__(
        self,
        metrics_dir: Path,
        run_files: Optional[set[Path]] = None,
    ) -> None:
        super().__init__(
            metrics_dir,
            CacheScoresSpec(merge_keys=()),
            run_files,
        )

    def iter_source_files(self) -> Iterable[Path]:
        return ()

    def derived_fields(self, _source_file: Path) -> dict:
        return {}
