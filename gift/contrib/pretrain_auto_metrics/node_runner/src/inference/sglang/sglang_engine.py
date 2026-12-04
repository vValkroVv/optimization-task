from math import ceil
from pathlib import Path
from typing import Optional, cast

import requests

from ...config_model import (
    InferenceConfig,
    ObmProxyConfig,
    RouterConfig,
    SglangInferenceConfig,
)
from ...logger import Logger
from ...trace import MetricsScraper, ScrapeTarget
from ..engine import EngineLoad, EngineUnit, InferenceEngine, _worker_urls
from .sglang_inference import SglangInference
from .sglang_router_manager import SglangRouter

WORKER_PORT_OFFSET = 1
# DPA uses dist-init offsets through 13. Keep NCCL at the end of each block.
DPA_PORT_BLOCK_SIZE = 16


class SglangEngine(InferenceEngine):
    def __init__(
        self,
        hf_checkpoint_path: Path,
        nodes: dict[int, str],
        inference_config: InferenceConfig,
        global_node_rank: int,
        gpus_per_node: int,
        router_config: RouterConfig,
        obm_proxy_config: ObmProxyConfig | None = None,
        log_profile: str = "evaluated",
        model_name: Optional[str] = None,
        record_generations_dir: str | None = None,
    ):
        super().__init__(
            router_port=router_config.port,
            log_profile=log_profile,
            model_name=model_name,
        )
        self.gpus_per_node = gpus_per_node
        self.sides = self._sides(nodes, inference_config)
        side_nodes, side_config = next(
            (nodes, config) for nodes, config in self.sides if global_node_rank in nodes
        )
        self.inference_config = side_config
        self.global_node_rank = global_node_rank
        self.router_config = router_config
        self.router = self._make_router()
        self.scraper: Optional[MetricsScraper] = None
        self.router_scraper: Optional[MetricsScraper] = None
        self.unit = next(
            unit
            for unit in self._side_units(side_nodes, side_config)
            if global_node_rank in unit.ranks
        )
        self.group_node_rank = self.unit.ranks.index(global_node_rank)
        group_head_host = side_nodes[self.unit.ranks[0]]
        self.inferences: list[SglangInference] = []
        packed = len(self.unit.worker_urls) > 1
        for replica, worker_url in enumerate(self.unit.worker_urls):
            dist_port = side_config.sglang_communication_port
            config = side_config
            base_gpu_id = None
            if packed:
                dist_port += replica * DPA_PORT_BLOCK_SIZE
                config = side_config.model_copy(
                    update={"nccl-port": dist_port + DPA_PORT_BLOCK_SIZE - 1}
                )
                base_gpu_id = replica * side_config.tp * side_config.pp
            self.inferences.append(
                SglangInference(
                    hf_checkpoint_path=hf_checkpoint_path,
                    inference_config=config,
                    log_profile=log_profile,
                    port=self._worker_port + replica,
                    url=worker_url,
                    nnodes=len(self.unit.ranks),
                    node_rank=self.group_node_rank,
                    dist_init_address=f"{group_head_host}:{dist_port}",
                    base_gpu_id=base_gpu_id,
                )
            )
        self._setup_recorder(record_generations_dir)
        self._setup_obm_proxy(obm_proxy_config, hf_checkpoint_path)

    @property
    def inference(self) -> SglangInference:
        return self.inferences[0]

    @property
    def _worker_port(self) -> int:
        return self.router_config.port + WORKER_PORT_OFFSET

    @property
    def inference_instances(self) -> int:
        instances = 0
        for side_nodes, side_config in self.sides:
            replicas = side_config.local_dpa_replicas(self.gpus_per_node)
            if self.model_name is None and replicas > 1:
                instances += len(side_nodes) * replicas
                continue
            side_gpus = len(side_nodes) * self.gpus_per_node
            gpus_per_instance = side_config.tp * side_config.pp
            instances += side_gpus // gpus_per_instance
        return instances

    def _sides(
        self, nodes: dict[int, str], inference_config: InferenceConfig
    ) -> list[tuple[dict[int, str], SglangInferenceConfig]]:
        return [(nodes, cast(SglangInferenceConfig, inference_config))]

    def _make_router(self) -> SglangRouter:
        return SglangRouter(self.router_config, log_profile=self.log_profile)

    def units(self, from_tail: bool = False) -> list[EngineUnit]:
        ((side_nodes, side_config),) = self.sides
        units = self._side_units(side_nodes, side_config)
        if from_tail:
            units.reverse()
        return units

    def _side_units(
        self, side_nodes: dict[int, str], side_config: SglangInferenceConfig
    ) -> list[EngineUnit]:
        group_nnodes = _group_nnodes(side_config, self.gpus_per_node)
        if len(side_nodes) % group_nnodes != 0:
            raise ValueError("Nnodes must be divisible by nodes per group")
        ranks = sorted(side_nodes)
        replicas = 1
        if self.model_name is None:
            replicas = side_config.local_dpa_replicas(self.gpus_per_node)
        units = []
        for start in range(0, len(ranks), group_nnodes):
            group_ranks = tuple(ranks[start : start + group_nnodes])
            head_host = side_nodes[group_ranks[0]]
            units.append(
                EngineUnit(
                    ranks=group_ranks,
                    worker_urls=tuple(
                        f"http://{head_host}:{self._worker_port + replica}"
                        for replica in range(replicas)
                    ),
                    prefill_instances=int(side_config.disaggregation_mode == "prefill"),
                    decode_instances=int(side_config.disaggregation_mode == "decode"),
                )
            )
        return units

    def load(self, units: list[EngineUnit]) -> EngineLoad | None:
        running = waiting = capacity = kv_in_transfer = 0
        token_usage = 0.0
        for worker_url in _worker_urls(units):
            try:
                response = requests.get(
                    f"{worker_url}/v1/loads",
                    params={"include": "core,disagg"},
                    timeout=15,
                )
                response.raise_for_status()
                for dp_load in response.json()["loads"]:
                    disaggregation = dp_load.get("disaggregation") or {}
                    running += dp_load["num_running_reqs"]
                    if disaggregation.get("mode") == "prefill":
                        waiting += dp_load["num_waiting_reqs"]
                        kv_in_transfer += disaggregation.get(
                            "prefill_inflight_queue_reqs", 0
                        )
                        continue
                    in_transfer = disaggregation.get("decode_transfer_queue_reqs", 0)
                    waiting += dp_load["num_waiting_reqs"] - in_transfer
                    kv_in_transfer += in_transfer
                    capacity += dp_load["max_running_requests"]
                    token_usage = max(token_usage, dp_load["token_usage"])
            except (requests.RequestException, ValueError, KeyError, TypeError):
                return None
        return EngineLoad(
            running=running,
            waiting=waiting,
            capacity=capacity,
            token_usage=token_usage,
            kv_in_transfer=kv_in_transfer,
        )

    def attach(self, units: list[EngineUnit]) -> None:
        worker_urls = set(_worker_urls(units))
        router_serves_workers = bool(self.router.worker_urls)
        if router_serves_workers:
            self.router.add_workers(worker_urls)
            return
        Logger.info(
            f"Starting {self.log_profile} SGLang router on "
            f"global_node_rank={self.global_node_rank}, "
            f"port={self.router_config.port}, "
            f"worker_urls={sorted(worker_urls)}"
        )
        self.router.start_router(worker_urls)
        self._start_proxies()
        prometheus_port = self.router_config.prometheus_port
        self.router_scraper = self._start_scraper(
            [
                ScrapeTarget(
                    source="router",
                    endpoint=f":{prometheus_port}",
                    url=f"http://127.0.0.1:{prometheus_port}/metrics",
                )
            ]
        )

    def detach(self, units: list[EngineUnit]) -> None:
        worker_urls = set(_worker_urls(units))
        detaches_every_router_worker = worker_urls.issuperset(self.router.worker_urls)
        if detaches_every_router_worker:
            self._stop_router()
            return
        self.router.remove_workers(worker_urls)

    def start(self) -> None:
        Logger.info(
            f"Starting {self.log_profile} SGLang inference on "
            f"global_node_rank={self.global_node_rank}, "
            f"disaggregation_mode={self.inference_config.disaggregation_mode}, "
            f"group_node_rank={self.group_node_rank}, "
            f"group_nnodes={len(self.unit.ranks)}, "
            f"sglang_url={self.inference.url}"
        )
        for inference in self.inferences:
            inference.start_inference()
        for inference in self.inferences:
            inference.wait_for_inference_to_initialize()
            if self.group_node_rank == 0:
                inference.copy_dg_cache_to_nfs()
        if self.inference_config.enable_metrics:
            ports = range(self._worker_port, self._worker_port + len(self.inferences))
            self.scraper = self._start_scraper(
                [
                    ScrapeTarget(
                        source="engine",
                        endpoint=f":{port}",
                        url=f"http://127.0.0.1:{port}/metrics",
                    )
                    for port in ports
                ]
            )

    def prepare_stop(self) -> None:
        if self.group_node_rank != 0:
            return
        for inference in self.inferences:
            process = inference.subprocess_manager
            if process is not None:
                process.terminate_parent(timeout=30 * 60)

    def is_stopped(self) -> bool:
        for inference in self.inferences:
            process = inference.subprocess_manager
            if process is not None and not process.process_group_stopped():
                return False
        return True

    def stop(self) -> None:
        if self.scraper is not None:
            self.scraper.stop()
            self.scraper = None
        for inference in self.inferences:
            inference.stop()

    def close(self) -> None:
        self._stop_obm_proxy()
        self._stop_router()
        self.stop()

    def _stop_router(self) -> None:
        if self.router_scraper is not None:
            self.router_scraper.stop()
            self.router_scraper = None
        self._stop_proxies()
        self.router.stop_router()


def _group_nnodes(config: SglangInferenceConfig, gpus_per_node: int) -> int:
    return ceil(config.tp * config.pp / gpus_per_node)
