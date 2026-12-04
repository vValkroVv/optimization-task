import logging
import time
from pathlib import Path

from .constants import RETENTION_PATH, RETENTION_SECONDS
from .files import atomic_write

logger = logging.getLogger(__name__)


def retain_checkout(source: Path) -> None:
    atomic_write(source / RETENTION_PATH, str(int(time.time()) + RETENTION_SECONDS))


def renew_checkout(source: Path) -> None:
    try:
        if source.is_dir():
            retain_checkout(source)
    except OSError as error:
        logger.warning("Cannot retain submit checkout %s: %s", source, error)
