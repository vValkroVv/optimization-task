import json
import os
import tempfile
from dataclasses import asdict
from ipaddress import IPv4Address
from pathlib import Path
from typing import Any, Optional

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from ..config_model import ObmProxyConfig
from ..logger import Logger
from ..subprocess_manager import SubprocessManager
from .proxy.config import EgressTarget


class ObmProxyStartError(Exception):
    pass


class ObmProxyManager:
    def __init__(self) -> None:
        self.sglang_port: int | None = None
        self.api_port: int | None = None
        self.chat_template: str | None = None
        self.chat_template_kwargs: dict[str, Any] | None = None
        self.reasoning_token_budget = 0
        self.sampling_params: dict[str, Any] = {}
        self.use_default_sampling_params = False
        self.template_version: str | None = None
        self.bash_cmd: list[str] | None = None
        self.subprocess_manager: Optional[SubprocessManager] = None
        self.chat_handlers_mode: str | None = None
        self.tokenizer_path: Path | None = None
        self.chat_completions_url: str | None = None
        self.completions_url: str | None = None
        self.generate_url: str | None = None
        self.logging_level = "info"
        self.proxy_envs: dict[str, str] = {}
        self.egress_targets: dict[str, dict[str, EgressTarget]] = {}
        self.metrics_dir = ""

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"

    def add_egress_targets(
        self, shooter: str, targets: dict[str, str], verify: bool | str
    ) -> dict[str, str]:
        # Loopback virtual hosts provide root URLs; 127.0.0.1 keeps the model API.
        host = IPv4Address("127.0.0.2") + sum(map(len, self.egress_targets.values()))
        self.egress_targets[shooter] = {}
        root_urls = {}
        for target, url in targets.items():
            self.egress_targets[shooter][target] = EgressTarget(url, verify, str(host))
            root_urls[target] = f"http://{host}:{self.api_port}"
            host += 1
        return root_urls

    def _build_envs(self) -> dict[str, str]:
        assert self.tokenizer_path is not None
        assert self.chat_completions_url is not None
        assert self.completions_url is not None
        assert self.generate_url is not None
        envs = {
            "OBM_PROXY_TOKENIZER_PATH": self.tokenizer_path.absolute().as_posix(),
            "OBM_PROXY_CHAT_HANDLERS_MODE": self.chat_handlers_mode or "pretrain",
            "OBM_PROXY_CHAT_TEMPLATE_KWARGS": json.dumps(
                self.chat_template_kwargs or {}
            ),
            "OBM_PROXY_SGLANG_PORT": str(self.sglang_port),
            "OBM_PROXY_CHAT_COMPLETIONS_URL": self.chat_completions_url,
            "OBM_PROXY_COMPLETIONS_URL": self.completions_url,
            "OBM_PROXY_GENERATE_URL": self.generate_url,
            "OBM_PROXY_REASONING_TOKEN_BUDGET": str(self.reasoning_token_budget),
            "OBM_PROXY_LOGGING_LEVEL": self.logging_level,
            "OBM_PROXY_SAMPLING_PARAMS": json.dumps(self.sampling_params),
            "OBM_PROXY_USE_DEFAULT_SAMPLING_PARAMS": str(
                self.use_default_sampling_params
            ),
        }
        if self.chat_template:
            envs["OBM_PROXY_CHAT_TEMPLATE"] = self.chat_template
        if self.template_version:
            envs["OBM_PROXY_TEMPLATE_VERSION"] = self.template_version
        return envs

    def _subprocess_env(self) -> dict[str, str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("OBM_PROXY_")
        }
        env.update(self.proxy_envs)
        env["OBM_PROXY_EGRESS_TARGETS"] = json.dumps(
            {
                shooter: {target: asdict(spec) for target, spec in targets.items()}
                for shooter, targets in self.egress_targets.items()
            }
        )
        return env

    def setup(
        self,
        config: ObmProxyConfig,
        hf_checkpoint_path: Path,
        *,
        chat_completions_url: str,
        completions_url: str,
        generate_url: str,
    ) -> None:
        self.sglang_port = config.sglang_port
        self.api_port = config.api_port
        self.chat_template = config.chat_template
        self.chat_template_kwargs = config.chat_template_kwargs
        self.reasoning_token_budget = config.reasoning_token_budget
        self.use_default_sampling_params = config.use_default_sampling_params
        self.sampling_params = config.sampling_params.model_dump(exclude_unset=True)
        self.template_version = config.template_version
        self.workers = config.workers
        self.logging_level = config.logging_level
        self.chat_handlers_mode = config.chat_handlers_mode
        self.tokenizer_path = (
            Path(config.tokenizer_path)
            if config.tokenizer_path is not None
            else hf_checkpoint_path
        )
        self.chat_completions_url = chat_completions_url
        self.completions_url = completions_url
        self.generate_url = generate_url
        self.proxy_envs = self._build_envs()
        self.bash_cmd = [
            "python3",
            "-m",
            "uvicorn",
            "obm_proxy.proxy.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            str(self.api_port),
            "--log-level",
            self.logging_level,
            "--workers",
            str(self.workers),
        ]
        Logger.info(
            f"OBM proxy initialized successfully with config: {config} and command: {self.bash_cmd}"
            f"with chat_handlers_mode: {config.chat_handlers_mode} and chat_template: {config.chat_template}"
        )

    @retry(
        stop=stop_after_attempt(60),
        wait=wait_fixed(5),
        reraise=True,
        retry=retry_if_exception_type(
            (ObmProxyStartError, requests.exceptions.RequestException)
        ),
    )
    def wait_for_obm_proxy_to_initialize(self) -> bool:
        response = requests.get(f"http://localhost:{self.api_port}/ready", timeout=10)
        if response.status_code == 200:
            return True
        raise ObmProxyStartError("OBM proxy did not start in 5 minutes")

    def start(self) -> None:
        assert self.bash_cmd is not None
        Logger.info(f"Starting OBM proxy with command: {self.bash_cmd}")
        obm_proxy_path = Path(__file__).resolve().parent.parent.as_posix()
        env = self._subprocess_env()
        self.metrics_dir = tempfile.mkdtemp(prefix="obm_proxy_metrics_")
        env["PROMETHEUS_MULTIPROC_DIR"] = self.metrics_dir
        self.subprocess_manager = SubprocessManager(
            self.bash_cmd,
            Logger.obm_proxy_log_file,
            obm_proxy_path,
            env=env,
        )
        self.subprocess_manager.start()
        self.wait_for_obm_proxy_to_initialize()
        Logger.info("OBM proxy started successfully")

    def stop(self) -> None:
        if self.subprocess_manager is None:
            return
        self.subprocess_manager.graceful_stop()
        self.subprocess_manager = None
