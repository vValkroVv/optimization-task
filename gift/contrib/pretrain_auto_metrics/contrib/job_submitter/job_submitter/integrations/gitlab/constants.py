from pathlib import Path

CI_DIRECTORY = Path(".mlspace-ci")
STATE_PATH = CI_DIRECTORY / "jobs.json"
RETENTION_PATH = CI_DIRECTORY / "retain-until"
RETENTION_SECONDS = 7 * 24 * 60 * 60
STATE_VERSION = 1
IDENTITY_VARIABLES = ("CI_PROJECT_ID", "CI_PIPELINE_ID", "CI_COMMIT_SHA")
STATE_ENV = "MLSPACE_CI_STATE"
PHASE_ENV = "MLSPACE_CI_PHASE"
REMOTE_DIR_ENV = "SR008_REMOTE_DIR"
LOG_FILENAMES = frozenset(
    {"pytest_log.txt", "stdout.txt", "stderr.txt", "stdout.log", "stderr.log"}
)
