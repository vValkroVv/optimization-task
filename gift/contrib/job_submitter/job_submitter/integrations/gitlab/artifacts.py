import logging
import shutil
from pathlib import Path

from .constants import LOG_FILENAMES

logger = logging.getLogger(__name__)


def collect_logs(source: Path) -> None:
    target = Path.cwd().resolve()
    try:
        source = source.resolve()
        if source == target:
            return
        if not source.is_dir():
            logger.warning("Submit checkout is unavailable for file logs: %s", source)
            return
        for path in source.glob("run/**/*"):
            if path.name not in LOG_FILENAMES:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            if not path.resolve().is_relative_to(source):
                continue
            destination = target / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    except OSError as error:
        logger.warning("Cannot collect file logs from %s: %s", source, error)
