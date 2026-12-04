import os
import signal
import subprocess
import time
from base64 import b64decode
from collections import deque
from pathlib import Path
from typing import Optional, TextIO

from .logger import Logger

SHOOTER_TIMEOUT_SECONDS = 24 * 60 * 60


class SubprocessManagerError(Exception):
    pass


class SubprocessManager:
    def __init__(
        self,
        bash_cmd: list[str],
        log_file: Optional[Path],
        cwd: Optional[str],
        run_name: str = "",
        env: Optional[dict[str, str]] = None,
        timeout: Optional[float] = None,
    ):
        self.bash_cmd = bash_cmd
        self.process: Optional[subprocess.Popen] = None
        self.log_file = log_file
        self.cwd = cwd
        self.exit_code: Optional[int] = None
        self.run_name = run_name
        self._log_fp: Optional[TextIO] = None
        self.env = env
        self.timeout = timeout
        self._started_at: Optional[float] = None
        self._group_stopped = False

    def _return_last_lines_of_log_file(self, filepath: Optional[Path], n: int = 100):
        if not filepath:
            return "No log file specified"

        path = Path(filepath)
        if path.exists():
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                last_lines = deque[str](f, maxlen=n)
            joined_lines = "\n".join(last_lines)
            joined_lines = joined_lines.lower().replace(
                b64decode(b"c2Jlcg==").decode("utf-8"), "papaya"
            )
            return joined_lines
        else:
            return f"Log file {filepath} does not exist"

    def start(self):
        self._group_stopped = False
        if self.log_file:
            self._log_fp = self.log_file.open("a", encoding="utf-8", errors="ignore")
            self.process = subprocess.Popen(
                self.bash_cmd,
                stdout=self._log_fp,
                stderr=self._log_fp,
                cwd=self.cwd,
                env=self.env,
                start_new_session=True,
            )
        else:
            self.process = subprocess.Popen(
                self.bash_cmd,
                cwd=self.cwd,
                env=self.env,
                start_new_session=True,
            )
        self._started_at = time.monotonic()

    def _format_runtime(self) -> str:
        if self._started_at is None:
            return "unknown"
        elapsed = max(0.0, time.monotonic() - self._started_at)
        return f"{elapsed:.2f}s"

    def _cleanup(self):
        if self._log_fp and not self._log_fp.closed:
            self._log_fp.close()
        self._log_fp = None

    def _signal_process_group(self, sig: signal.Signals) -> None:
        if not self.process:
            return
        try:
            process_group_id = os.getpgid(self.process.pid)
            os.killpg(process_group_id, sig)
        except (AttributeError, ProcessLookupError):
            if sig == signal.SIGTERM:
                self.process.terminate()
            else:
                self.process.kill()

    def graceful_stop(self):
        if not self.process or self.process.poll() is not None:
            return

        try:
            self._signal_process_group(signal.SIGTERM)
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self._signal_process_group(signal.SIGKILL)
            self.process.wait(timeout=20)
        finally:
            self.exit_code = self.process.returncode
            self._cleanup()

    def kill(self):
        if not self.process or self.process.poll() is not None:
            return
        self._signal_process_group(signal.SIGKILL)
        self.process.wait(timeout=20)
        self.exit_code = self.process.returncode
        self._cleanup()

    def terminate_parent(self, timeout: float) -> None:
        if self.process is None:
            return
        if self.process.returncode is not None:
            self.process_group_stopped()
            return
        os.kill(self.process.pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout
        # Keep the PID reserved until coordinated group cleanup can reap the launcher.
        while (
            os.waitid(os.P_PID, self.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            is None
        ):
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.bash_cmd, timeout)
            time.sleep(0.1)

    def process_group_stopped(self) -> bool:
        if self.process is None or self._group_stopped:
            return True
        if self.process.poll() is None:
            return False
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            self._group_stopped = True
            self.exit_code = self.process.returncode
            self._cleanup()
            return True
        return False

    def kill_process_group(self) -> None:
        if self.process is None or self._group_stopped:
            return
        if self.process.returncode is not None:
            if self.process_group_stopped():
                return
            raise SubprocessManagerError(
                f"Cannot signal process group {self.process.pid}: launcher already reaped"
            )
        # Do not reap the launcher until after the last signal to its group.
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.exit_code = self.process.wait(timeout=20)
        deadline = time.monotonic() + 20
        while not self.process_group_stopped():
            if time.monotonic() >= deadline:
                raise SubprocessManagerError(
                    f"Process group {self.process.pid} did not exit"
                )
            time.sleep(0.1)

    def wait_for_completion(self):
        if not self.process:
            return

        try:
            self.process.wait(timeout=self._remaining_timeout())
        except subprocess.TimeoutExpired:
            self._stop_on_timeout()
        else:
            if self.exit_code is None:
                self.exit_code = self.process.returncode
        finally:
            self._cleanup()

        Logger.info(
            f"Process {self.run_name} completed with exit code {self.exit_code} in {self._format_runtime()}"
        )

    def is_successful(self):
        return self.exit_code == 0

    def raise_for_exit_code(self):
        if not self.is_successful():
            if self.log_file:
                log_tail = self._return_last_lines_of_log_file(self.log_file, 100)
                Logger.error(
                    f"Process {self.run_name} failed with log tail: {log_tail}"
                )
                raise SubprocessManagerError(log_tail)
            else:
                raise SubprocessManagerError(f"Process {self.run_name} failed")

    def log_error(self):
        if not self.is_successful():
            Logger.error(self._return_last_lines_of_log_file(self.log_file, 100))
            Logger.error(f"Process {self.run_name} failed")
        else:
            Logger.info(f"Process {self.run_name} completed successfully")

    def is_alive(self):
        if not self.process or self.process.poll() is not None:
            return False
        remaining = self._remaining_timeout()
        if remaining is not None and remaining <= 0:
            self._stop_on_timeout()
            return False
        return True

    def _remaining_timeout(self) -> Optional[float]:
        if self.timeout is None or self._started_at is None:
            return self.timeout
        return max(0.0, self.timeout - (time.monotonic() - self._started_at))

    def _stop_on_timeout(self) -> None:
        Logger.error(
            f"Process {self.run_name or self.bash_cmd} timed out after {self.timeout}s"
        )
        self.kill()
        self.exit_code = 124
        self._cleanup()
