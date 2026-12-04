# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A controller that dispatches requests to multiple data parallel workers."""

import faulthandler
import hashlib
import logging
import multiprocessing as mp
import signal
import threading
import time
from enum import Enum, auto
from typing import Callable, List, Optional

import psutil
import setproctitle
import zmq

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import compute_dp_attention_world_info
from sglang.srt.managers.io_struct import (
    ActiveRanksOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    BlockReqInput,
    ProfileReq,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.load_snapshot import (
    create_load_snapshot_reader,
    is_load_aware_method,
    should_use_zmq,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.observability.cpu_monitor import start_cpu_monitor_thread
from sglang.srt.observability.req_time_stats import DPControllerReqTimeStats
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.server_args import (
    DP_ATTENTION_HANDSHAKE_PORT_DELTA,
    PortArgs,
    ServerArgs,
)
from sglang.srt.utils import numa_utils
from sglang.srt.utils.common import (
    configure_logger,
    kill_itself_when_parent_died,
    maybe_reindex_device_id,
)
from sglang.srt.utils.network import (
    NetworkAddress,
    bind_port,
    get_zmq_socket,
    get_zmq_socket_on_host,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.watchdog import Watchdog
from sglang.utils import TypeBasedDispatcher, get_exception_traceback

logger = logging.getLogger(__name__)

SCHEDULER_PIDS_ARG = "scheduler_pids"


class LoadBalanceMethod(Enum):
    """Load balance method."""

    ROUND_ROBIN = auto()
    FOLLOW_BOOTSTRAP_ROOM = auto()
    TOTAL_REQUESTS = auto()
    TOTAL_TOKENS = auto()
    PREFIX_AFFINITY = auto()
    STICKY_LEAST_LOADED = auto()

    @classmethod
    def from_str(cls, method: str):
        method = method.upper()
        try:
            return cls[method]
        except KeyError as exc:
            raise ValueError(f"Invalid load balance method: {method}") from exc


class DPBudget:
    LOAD_TTL = 10.0

    def __init__(self, dp_size: int):
        self.dp_size = dp_size
        self.total_requests = [0] * dp_size
        self.total_tokens = [0] * dp_size
        self.last_timestamp = [0.0] * dp_size
        self.last_update = [0.0] * dp_size
        self.last_report_seq = [0] * dp_size
        self.sent_requests = [0] * dp_size
        self.sent_tokens = [0] * dp_size
        self.receiver_id = [""] * dp_size
        self.retired_receiver_ids = [set() for _ in range(dp_size)]
        self.next_rank = 0

    def update_budget(self, loads):
        for load in loads:
            rank = load.dp_rank
            if not 0 <= rank < self.dp_size or load.timestamp <= 0:
                continue
            if load.dp_receiver_id in self.retired_receiver_ids[rank]:
                continue
            if load.dp_receiver_id != self.receiver_id[rank]:
                if self.receiver_id[rank]:
                    self.retired_receiver_ids[rank].add(self.receiver_id[rank])
                # Old-generation messages cannot acknowledge new-generation reservations.
                self.sent_requests[rank] = 0
                self.sent_tokens[rank] = 0
                self.last_timestamp[rank] = 0.0
                self.last_report_seq[rank] = 0
                self.receiver_id[rank] = load.dp_receiver_id
            if load.dp_report_seq:
                if load.dp_report_seq <= self.last_report_seq[rank]:
                    continue
            elif load.timestamp <= self.last_timestamp[rank]:
                continue
            self.last_report_seq[rank] = load.dp_report_seq
            self.last_timestamp[rank] = load.timestamp
            self.last_update[rank] = time.monotonic()
            self.total_requests[rank] = (
                load.num_running_reqs
                + load.num_waiting_reqs
                + load.dp_pending_requests
                + max(0, self.sent_requests[rank] - load.dp_received_requests)
            )
            self.total_tokens[rank] = (
                load.num_total_tokens
                + load.dp_pending_tokens
                + max(0, self.sent_tokens[rank] - load.dp_received_tokens)
            )

    def reserve(self, rank: int, tokens: int):
        self.sent_requests[rank] += 1
        self.sent_tokens[rank] += tokens
        self.total_requests[rank] += 1
        self.total_tokens[rank] += tokens

    def dispatch(
        self, method: LoadBalanceMethod, estimated_tokens: int = 0, active=None
    ):
        if method not in (
            LoadBalanceMethod.TOTAL_REQUESTS,
            LoadBalanceMethod.TOTAL_TOKENS,
        ):
            return None
        # Preserve the existing all-ranks fallback during a complete elastic outage.
        if active is not None and not any(active):
            active = None
        all_active = active is None or all(active)
        ranks = (
            range(self.dp_size)
            if all_active
            else [rank for rank in range(self.dp_size) if active[rank]]
        )
        if not ranks:
            return None
        oldest = (
            min(self.last_update)
            if all_active
            else min(self.last_update[rank] for rank in ranks)
        )
        if oldest <= 0 or time.monotonic() - oldest > self.LOAD_TTL:
            target_rank = (
                self.next_rank
                if all_active
                else next((rank for rank in ranks if rank >= self.next_rank), ranks[0])
            )
        elif all_active and method == LoadBalanceMethod.TOTAL_REQUESTS:
            least = min(self.total_requests)
            try:
                target_rank = self.total_requests.index(least, self.next_rank)
            except ValueError:
                target_rank = self.total_requests.index(least, 0, self.next_rank)
        else:
            loads = (
                self.total_tokens
                if method == LoadBalanceMethod.TOTAL_TOKENS
                else self.total_requests
            )
            target_rank = ranks[0]
            best = loads[target_rank]
            best_requests = self.total_requests[target_rank]
            for rank in ranks:
                load = loads[rank]
                requests = self.total_requests[rank]
                if load < best or (
                    load == best
                    and (
                        requests < best_requests
                        or (
                            requests == best_requests
                            and target_rank < self.next_rank <= rank
                        )
                    )
                ):
                    target_rank, best, best_requests = rank, load, requests
        self.next_rank = target_rank + 1
        if self.next_rank == self.dp_size:
            self.next_rank = 0
        self.reserve(target_rank, estimated_tokens)
        return target_rank


class DataParallelController:
    """A controller that dispatches requests to multiple data parallel workers."""

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        run_scheduler_process_func: Callable,
    ) -> None:
        # Parse args
        self.server_args = server_args
        self.port_args = port_args
        self.load_balance_method = LoadBalanceMethod.from_str(
            server_args.load_balance_method
        )
        self.run_scheduler_process_func = run_scheduler_process_func

        # Init inter-process communication
        self.context = zmq.Context(1 + server_args.dp_size)
        if server_args.node_rank == 0:
            self.recv_from_tokenizer = get_zmq_socket(
                self.context, zmq.PULL, port_args.scheduler_input_ipc_name, False
            )

        # Dispatch method
        self.round_robin_counter = 0
        dispatch_lookup = {
            LoadBalanceMethod.ROUND_ROBIN: self.round_robin_scheduler,
            LoadBalanceMethod.FOLLOW_BOOTSTRAP_ROOM: self.follow_bootstrap_room_scheduler,
            LoadBalanceMethod.TOTAL_REQUESTS: self.total_requests_scheduler,
            LoadBalanceMethod.TOTAL_TOKENS: self.total_tokens_scheduler,
            LoadBalanceMethod.PREFIX_AFFINITY: self.prefix_affinity_scheduler,
            LoadBalanceMethod.STICKY_LEAST_LOADED: self.sticky_least_loaded_scheduler,
        }
        self.dispatching = dispatch_lookup[self.load_balance_method]
        self.refresh_load_budget_on_dispatch = is_load_aware_method(
            self.load_balance_method.name
        )

        # prefix_affinity routing config (only consulted when that method is active).
        self._affinity_fallback = LoadBalanceMethod.from_str(
            server_args.prefix_affinity_fallback
        )
        self._affinity_max_load_skew = server_args.prefix_affinity_max_load_skew
        self._affinity_hash_tokens = server_args.prefix_affinity_hash_tokens
        self._affinity_disable_token_fallback = (
            server_args.prefix_affinity_disable_token_fallback
        )

        # Load balance budget
        self.dp_budget = DPBudget(server_args.dp_size)
        self._sticky_dp_ranks: dict[str, int] = {}
        self.load_snapshot_reader = create_load_snapshot_reader(
            server_args,
            port_args,
            caller="DataParallelController",
        )
        self._last_refresh_time = 0.0
        self.poll_loads_on_idle = (
            self.refresh_load_budget_on_dispatch and should_use_zmq(server_args)
        )

        # To protect changing env vars to set CUDA_VISIBLE_DEVICES.
        self.env_lock = threading.Lock()

        # Launch data parallel workers
        self.scheduler_procs = []
        self.workers: List[zmq.Socket] = [None] * server_args.dp_size
        self.status: List[bool] = [True] * server_args.dp_size

        if server_args.enable_dp_attention:
            self.launch_dp_attention_schedulers(server_args, port_args)
            # When local control broadcast is enabled, send control messages to
            # every DP group leader (attn_tp_rank=0) so each leader broadcasts
            # within its own attn_tp_group instead of the full tp_group.
            # Otherwise fall back to the original behaviour: send to only the
            # first leader, which then broadcasts over the full tp_group.
            local_ctrl = server_args.enable_dp_attention_local_control_broadcast
            self.control_message_step = 1 if local_ctrl else server_args.tp_size
        else:
            self.launch_dp_schedulers(server_args, port_args)
            self.control_message_step = 1

        self.init_dispatcher()

        self.soft_watchdog = Watchdog.create(
            debug_name="DataParallelController",
            watchdog_timeout=server_args.soft_watchdog_timeout,
            soft=True,
            test_stuck_time=envs.SGLANG_TEST_STUCK_DP_CONTROLLER.get(),
        )

        if server_args.enable_metrics:
            start_cpu_monitor_thread("data_parallel_controller")

    def send_to_all_workers(self, obj):
        for i, worker in enumerate(self.workers):
            if self.status[i]:
                worker.send_pyobj(obj)

    def send_control_message(self, obj):
        # Send control messages to first worker of tp group
        for worker in self.workers[:: self.control_message_step]:
            worker.send_pyobj(obj)

    def update_active_ranks(self, ranks: ActiveRanksOutput):
        self.status = ranks.status

    def refresh_load_budget(self):
        # Read shared snapshots at most once per 20ms; reservations survive until acknowledged.
        now = time.perf_counter()
        if now - self._last_refresh_time < 0.02:
            return
        self._last_refresh_time = now
        self.dp_budget.update_budget(self.load_snapshot_reader.read_all())

    def dispatching_with_trace(self, req: Req, refresh_load_budget: bool = True):
        if refresh_load_budget and self.refresh_load_budget_on_dispatch:
            self.refresh_load_budget()

        req.time_stats = DPControllerReqTimeStats.new_from_obj(req.time_stats)

        req.time_stats.set_dp_dispatch_time()
        self.dispatching(req)
        req.time_stats.set_dp_dispatch_finish_time()

    def dispatch_batch_generate(self, batch_req: BatchTokenizedGenerateReqInput):
        if self.refresh_load_budget_on_dispatch:
            self.refresh_load_budget()
        for req in batch_req:
            self.dispatching_with_trace(req, refresh_load_budget=False)

    def dispatch_batch_embedding(self, batch_req: BatchTokenizedEmbeddingReqInput):
        if self.refresh_load_budget_on_dispatch:
            self.refresh_load_budget()
        for req in batch_req:
            self.dispatching_with_trace(req, refresh_load_budget=False)

    def init_dispatcher(self):
        self._request_dispatcher = TypeBasedDispatcher(
            [
                (TokenizedGenerateReqInput, self.dispatching_with_trace),
                (TokenizedEmbeddingReqInput, self.dispatching_with_trace),
                (BatchTokenizedGenerateReqInput, self.dispatch_batch_generate),
                (BatchTokenizedEmbeddingReqInput, self.dispatch_batch_embedding),
                (BlockReqInput, self.send_to_all_workers),
                (ProfileReq, self.send_to_all_workers),
                (ActiveRanksOutput, self.update_active_ranks),
            ]
        )
        self._request_dispatcher.add_fallback_fn(self.send_control_message)

    def launch_dp_schedulers(self, server_args, port_args):
        base_gpu_id = 0

        threads = []
        sockets = []
        ready_events = []
        for dp_rank in range(server_args.dp_size):
            tmp_port_args = PortArgs.init_new(server_args)
            tmp_port_args.tokenizer_ipc_name = port_args.tokenizer_ipc_name
            tmp_port_args.detokenizer_ipc_name = port_args.detokenizer_ipc_name
            tmp_port_args.instance_id = port_args.instance_id

            # This port is checked free in PortArgs.init_new.
            # We hold it first so that the next dp worker gets a different port
            sockets.append(bind_port(tmp_port_args.nccl_port))

            ready_event = threading.Event()
            ready_events.append(ready_event)

            # Create a thread for each worker
            thread = threading.Thread(
                target=self.launch_tensor_parallel_group_thread,
                args=(server_args, tmp_port_args, base_gpu_id, dp_rank, ready_event),
            )
            threads.append(thread)
            base_gpu_id += (
                server_args.tp_size * server_args.pp_size * server_args.gpu_id_step
            )

            if server_args.node_rank == 0:
                self.workers[dp_rank] = get_zmq_socket(
                    self.context,
                    zmq.PUSH,
                    tmp_port_args.scheduler_input_ipc_name,
                    True,
                )

        # Free all sockets before starting the threads to launch TP workers
        for sock in sockets:
            sock.close()

        # Start all threads
        for thread in threads:
            thread.start()
        for event in ready_events:
            event.wait()

    def launch_tensor_parallel_group_thread(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: int,
        ready_event: threading.Event,
    ):
        self.launch_tensor_parallel_group(server_args, port_args, base_gpu_id, dp_rank)
        ready_event.set()

        # This thread cannot be closed because otherwise the `kill_itself_when_parent_died`
        # function in scheduler.py will kill the scheduler.
        while True:
            time.sleep(30 * 24 * 3600)

    def _broadcast_worker_ports(
        self, server_args: ServerArgs, worker_ports: Optional[List[int]] = None
    ) -> List[int]:
        """Broadcast worker ports from node 0 to all other nodes.

        Node 0 acts as the server, waiting for all other nodes to connect and
        sending them the pre-allocated worker ports. Other nodes act as clients,
        connecting to node 0 to receive their copy of the worker ports.

        Args:
            server_args: Server arguments containing node configuration.
            worker_ports: Pre-allocated worker ports to broadcast.

        Returns:
            List of worker ports (same on all nodes after broadcast).
        """
        # Determine the endpoint for inter-node communication
        if server_args.dist_init_addr is None:
            na = NetworkAddress(
                server_args.host or "127.0.0.1",
                server_args.port + DP_ATTENTION_HANDSHAKE_PORT_DELTA,
            )
        else:
            na = NetworkAddress.parse(server_args.dist_init_addr)
            na = NetworkAddress(na.host, na.port + DP_ATTENTION_HANDSHAKE_PORT_DELTA)
        endpoint = na.to_tcp()

        if server_args.node_rank == 0:
            # Node 0: Broadcast worker ports to all other nodes
            return self._broadcast_ports_as_server(
                endpoint, server_args.nnodes - 1, worker_ports
            )
        else:
            # Other nodes: Receive worker ports from node 0
            return self._receive_ports_as_client(endpoint, server_args.node_rank)

    def _broadcast_ports_as_server(
        self, endpoint: str, expected_clients: int, worker_ports: List[int]
    ) -> List[int]:
        """Broadcast worker ports to all client nodes."""
        logger.debug(f"Broadcasting worker ports to {expected_clients} client nodes")
        logger.debug(f"Worker ports: {worker_ports}")

        rep_socket = get_zmq_socket(self.context, zmq.REP, endpoint, True)

        try:
            connected_clients = 0
            while connected_clients < expected_clients:
                # Wait for client handshake
                client_rank = rep_socket.recv().decode()
                logger.debug(f"Received handshake from node {client_rank}")

                # Send worker ports to client
                rep_socket.send_pyobj(worker_ports)
                connected_clients += 1
                logger.debug(
                    f"Sent worker ports to {connected_clients}/{expected_clients} nodes"
                )

            logger.debug("Worker port broadcast completed")
            return worker_ports
        finally:
            if self.server_args.elastic_ep_backend is None:
                rep_socket.close()
            else:
                threading.Thread(
                    target=self._reply_ports_as_server,
                    args=(rep_socket, worker_ports),
                    daemon=True,
                ).start()

    def _reply_ports_as_server(self, rep_socket: zmq.Socket, worker_ports: List[int]):
        """
        Runs as a background thread to broadcast worker ports for recovered EP ranks
        """
        while True:
            # Wait for client handshake
            try:
                client_rank = rep_socket.recv().decode()
            except Exception:
                logger.exception(
                    "Failed to recv/decode handshake in reply thread; continue"
                )
                continue
            logger.debug(f"Received handshake from node {client_rank}")

            # Send worker ports to client
            rep_socket.send_pyobj(worker_ports)
            logger.debug(f"Sent worker ports to node {client_rank}")

    def _receive_ports_as_client(self, endpoint: str, node_rank: int) -> List[int]:
        """Receive worker ports from the server node."""
        logger.debug(f"Connecting to node 0 to receive worker ports")

        req_socket = get_zmq_socket(self.context, zmq.REQ, endpoint, False)
        req_socket.setsockopt(zmq.RCVTIMEO, 600 * 1000)  # 10 minute timeout
        req_socket.setsockopt(zmq.SNDTIMEO, 600 * 1000)

        try:
            # Send handshake with our node rank
            req_socket.send(str(node_rank).encode())

            # Receive worker ports
            worker_ports = req_socket.recv_pyobj()
            logger.debug(f"Received {len(worker_ports)} worker ports from node 0")
            return worker_ports
        except zmq.Again:
            logger.error("Timeout waiting for worker ports from node 0")
            raise RuntimeError(
                "Failed to receive worker ports from node 0 within timeout"
            )
        finally:
            req_socket.close()

    def launch_dp_attention_schedulers(
        self, server_args: ServerArgs, port_args: PortArgs
    ):
        if server_args.dist_init_addr is None:
            bind_host = "127.0.0.1"
        else:
            bind_host = NetworkAddress.parse(server_args.dist_init_addr).host

        # Pre-allocate worker ports on node 0 to avoid conflicts
        worker_ports = []
        if server_args.node_rank == 0:
            for dp_rank in range(server_args.dp_size):
                worker_port, worker_socket = get_zmq_socket_on_host(
                    self.context, zmq.PUSH, host=bind_host
                )
                worker_ports.append(worker_port)
                self.workers[dp_rank] = worker_socket
                logger.debug(
                    "Assigned port %s to worker %s on host %s",
                    worker_port,
                    dp_rank,
                    bind_host,
                )

        broadcasted_ports = self._broadcast_worker_ports(
            server_args, worker_ports if worker_ports else None
        )
        self.launch_tensor_parallel_group(
            server_args, port_args, 0, None, broadcasted_ports
        )

    def launch_tensor_parallel_group(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        base_gpu_id: int,
        dp_rank: Optional[int],
        worker_ports: Optional[List[int]] = None,
    ):
        if not server_args.enable_dp_attention:
            logger.info(f"Launch DP{dp_rank} starting at GPU #{base_gpu_id}.")

        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=server_args.enable_memory_saver
        )

        scheduler_pipe_readers = []

        pp_size_per_node = max(server_args.pp_size // server_args.nnodes, 1)
        nnodes_per_pp_rank = max(server_args.nnodes // server_args.pp_size, 1)
        pp_rank_range = range(
            pp_size_per_node * (server_args.node_rank // nnodes_per_pp_rank),
            pp_size_per_node * (server_args.node_rank // nnodes_per_pp_rank + 1),
        )

        nnodes_per_tp_group = nnodes_per_pp_rank
        tp_size_per_node = server_args.tp_size // nnodes_per_tp_group
        tp_rank_range = range(
            tp_size_per_node * (server_args.node_rank % nnodes_per_tp_group),
            tp_size_per_node * (server_args.node_rank % nnodes_per_tp_group + 1),
        )

        attn_cp_rank = 0
        moe_dp_rank = 0
        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                rank_port_args = port_args

                if server_args.enable_dp_attention:
                    # dp attention has different sharding logic
                    _, _, dp_rank, _ = compute_dp_attention_world_info(
                        server_args.enable_dp_attention,
                        tp_rank,
                        server_args.tp_size,
                        server_args.dp_size,
                        server_args.attn_cp_size,
                    )
                    # compute zmq ports for this dp rank
                    rank_port_args = PortArgs.init_new(
                        server_args, dp_rank, worker_ports
                    )
                    # Data parallelism reuses the tensor parallelism group,
                    # so all dp ranks should use the same nccl port.
                    rank_port_args.nccl_port = port_args.nccl_port
                    rank_port_args.instance_id = port_args.instance_id

                reader, writer = mp.Pipe(duplex=False)
                gpu_id = (
                    server_args.base_gpu_id
                    + base_gpu_id
                    + ((pp_rank % pp_size_per_node) * tp_size_per_node)
                    + (tp_rank % tp_size_per_node) * server_args.gpu_id_step
                )
                attn_dp_size = (
                    server_args.dp_size if server_args.enable_dp_attention else 1
                )

                # Parallelism hierarchy (outermost to innermost):
                # - Attention: Global(TP) -> DP -> ATTN_CP -> ATTN_TP (innermost)
                # - MoE: Global(TP) -> MOE_DP -> EP -> MOE_TP (innermost)
                attn_tp_size = (
                    server_args.tp_size // attn_dp_size // server_args.attn_cp_size
                )
                attn_cp_rank = (tp_rank // attn_tp_size) % server_args.attn_cp_size
                moe_dp_rank = tp_rank // (
                    server_args.tp_size // server_args.moe_dp_size
                )
                moe_ep_rank = (
                    tp_rank
                    % (server_args.tp_size // server_args.moe_dp_size)
                    // (
                        server_args.tp_size
                        // server_args.moe_dp_size
                        // server_args.ep_size
                    )
                )

                with self.env_lock, maybe_reindex_device_id(gpu_id) as gpu_id:
                    proc = mp.Process(
                        target=self.run_scheduler_process_func,
                        args=(
                            server_args,
                            rank_port_args,
                            gpu_id,
                            tp_rank,
                            attn_cp_rank,
                            moe_dp_rank,
                            moe_ep_rank,
                            pp_rank,
                            dp_rank,
                            writer,
                        ),
                    )
                    with (
                        memory_saver_adapter.configure_subprocess(),
                        numa_utils.configure_subprocess(server_args, gpu_id),
                    ):
                        proc.start()
                self.scheduler_procs.append(proc)
                scheduler_pipe_readers.append(reader)

        # Wait for model to finish loading
        scheduler_info = []
        for i in range(len(scheduler_pipe_readers)):
            scheduler_info.append(scheduler_pipe_readers[i].recv())

        self.max_total_num_tokens = scheduler_info[0]["max_total_num_tokens"]
        self.max_req_input_len = scheduler_info[0]["max_req_input_len"]

    def maybe_external_dp_rank_routing(self, req: Req):
        if req.routed_dp_rank is not None:
            logger.debug(f"Direct routing to DP rank {req.routed_dp_rank}")
            self.workers[req.routed_dp_rank].send_pyobj(req)
            return True
        return False

    def round_robin_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        while True:
            if self.status[self.round_robin_counter]:
                logger.debug(f"Choose worker {self.round_robin_counter}")
                self.workers[self.round_robin_counter].send_pyobj(req)
                self.round_robin_counter = (self.round_robin_counter + 1) % len(
                    self.workers
                )
                break
            self.round_robin_counter = (self.round_robin_counter + 1) % len(
                self.workers
            )

    def follow_bootstrap_room_scheduler(self, req: Req):
        if self.maybe_external_dp_rank_routing(req):
            return

        assert req.bootstrap_room is not None, (
            "req.bootstrap_room should not be None. Do not send requests directly to "
            "prefill or decode instances; send to the router instead."
        )
        target_rank = req.bootstrap_room % len(self.workers)
        self.workers[target_rank].send_pyobj(req)

    def total_requests_scheduler(self, req: Req):
        self._dispatch_by_load(req, LoadBalanceMethod.TOTAL_REQUESTS)

    def total_tokens_scheduler(self, req: Req):
        self._dispatch_by_load(req, LoadBalanceMethod.TOTAL_TOKENS)

    def _dispatch_by_load(self, req: Req, method: LoadBalanceMethod):
        if req.routed_dp_rank is not None:
            self._increment_rank_budget(req.routed_dp_rank, req)
            self.maybe_external_dp_rank_routing(req)
            return
        tokens = self._estimated_tokens(req)
        rank = self.dp_budget.dispatch(
            method, estimated_tokens=tokens, active=self.status
        )
        req.dp_budget_tokens = tokens
        req.dp_budget_receiver_id = self.dp_budget.receiver_id[rank]
        self.workers[rank].send_pyobj(req)

    def prefix_affinity_scheduler(self, req: Req):
        """Routing-key/session-affinity routing for single-instance DP attention.

        Routes requests that share a routing key to the same DP rank so the radix
        cache is reused, while a load guard prevents any one rank from becoming
        a hotspot. The routing key is, in priority order:

          1. ``req.routing_key`` (set by the caller, e.g. the ``x-smg-routing-key``
             header) -- the intended per-agent/session/project affinity key.
          2. a hash of the first N input tokens, as a fallback when no explicit
             key is provided (disable-able via config).

        Unlike a plain ``hash(key) % dp_size`` scheme, we use rendezvous (HRW)
        hashing over the *live* ranks: when a rank drops or ``dp_size`` changes,
        only the keys that mapped to the affected rank move, so everyone else
        keeps their cache affinity. The load guard walks the HRW-ranked
        candidates and picks the best rank that is not overloaded, preserving
        affinity under load instead of collapsing onto a single rank.
        """
        if self.maybe_external_dp_rank_routing(req):
            return

        # ``routing_key`` is declared on TokenizedGenerateReqInput but not on
        # TokenizedEmbeddingReqInput, which also reaches this scheduler via
        # dispatching_with_trace. Use getattr so a request that doesn't carry
        # the attribute falls through to the token/load fallback instead of
        # raising AttributeError in the dispatcher.
        route_key = getattr(req, "routing_key", None)
        if not route_key and not self._affinity_disable_token_fallback:
            route_key = self._token_prefix_key(req, self._affinity_hash_tokens)

        if not route_key:
            # No usable key (e.g. empty input and no routing_key): defer to a
            # pure load-balancing method rather than pinning arbitrarily.
            self._affinity_fallback_dispatch(req)
            return

        live = self._live_ranks()
        ranked = self._rendezvous_ranked(route_key, live)

        if len(live) <= 1:
            # A single live rank can never be "overloaded" relative to itself.
            rank = ranked[0]
            self._increment_rank_budget(rank, req)
            self.workers[rank].send_pyobj(req)
            return

        # Compute the overload ceiling once per dispatch rather than on every
        # candidate: a rank is skipped if its load exceeds ``max_load_skew``
        # times the live-rank average load.
        loads = [self._rank_load(r) for r in live]
        threshold = self._affinity_max_load_skew * max(sum(loads) / len(loads), 1.0)
        for rank in ranked:
            if self._rank_load(rank) <= threshold:
                self._increment_rank_budget(rank, req)
                self.workers[rank].send_pyobj(req)
                return

        pos = {r: i for i, r in enumerate(ranked)}
        rank = min(live, key=lambda r: (self._rank_load(r), pos[r]))
        self._increment_rank_budget(rank, req)
        self.workers[rank].send_pyobj(req)

        # Defensive: the least-loaded live rank can never exceed the skew
        # threshold (its load is <= the average), so the loop above always
        # dispatches. This guards the critical path against future changes to
        # the overload heuristic so a request is never silently dropped.
        self._affinity_fallback_dispatch(req)

    def sticky_least_loaded_scheduler(self, req: Req):
        """Assign new routing keys by load and retain them for this process lifetime."""
        if self.maybe_external_dp_rank_routing(req):
            return

        route_key = (
            None if isinstance(req, TokenizedEmbeddingReqInput) else req.routing_key
        )
        live = self._live_ranks()
        rank = self._sticky_dp_ranks.get(route_key) if route_key else None
        if rank not in live:
            rank = min(
                live,
                key=lambda r: (
                    self.dp_budget.total_requests[r],
                    self.dp_budget.total_tokens[r],
                ),
            )
            if route_key:
                self._sticky_dp_ranks[route_key] = rank

        self._increment_rank_budget(rank, req)
        self.workers[rank].send_pyobj(req)

    def _affinity_fallback_dispatch(self, req: Req):
        """Dispatch via the configured load-aware fallback method.

        Reuses the existing schedulers so budget accounting and status handling
        stay identical to those methods.
        """
        if self._affinity_fallback == LoadBalanceMethod.TOTAL_REQUESTS:
            self.total_requests_scheduler(req)
        elif self._affinity_fallback == LoadBalanceMethod.ROUND_ROBIN:
            self.round_robin_scheduler(req)
        else:
            self.total_tokens_scheduler(req)

    def _live_ranks(self) -> List[int]:
        """Ranks currently marked active; fall back to all ranks if none are."""
        ranks = [i for i in range(len(self.workers)) if self.status[i]]
        return ranks or list(range(len(self.workers)))

    @staticmethod
    def _hash64(data: bytes) -> int:
        return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")

    def _rendezvous_ranked(self, key: str, ranks: List[int]) -> List[int]:
        """Rendezvous (HRW) order of ``ranks`` for ``key``, best score first."""
        key_b = key.encode("utf-8", errors="surrogatepass")
        scores = {
            rank: self._hash64(key_b + b"\x00" + str(rank).encode("ascii"))
            for rank in ranks
        }
        return sorted(ranks, key=scores.__getitem__, reverse=True)

    @staticmethod
    def _token_prefix_key(req: Req, prefix_len: int) -> Optional[str]:
        """Stable key from the first ``prefix_len`` input tokens (or None)."""
        if prefix_len <= 0:
            return None
        input_ids = getattr(req, "input_ids", None)
        if input_ids is None or len(input_ids) == 0:
            return None
        h = hashlib.blake2b(digest_size=16)
        sliced = input_ids[:prefix_len]
        tobytes = getattr(sliced, "tobytes", None)
        if callable(tobytes):
            # Fast path for array-like input_ids (e.g. numpy arrays): hash the
            # raw buffer in one shot instead of per-token int conversions.
            h.update(tobytes())
        else:
            for token in sliced:
                h.update(int(token).to_bytes(8, "little", signed=True))
        return "token-prefix:" + h.hexdigest()

    @staticmethod
    def _estimated_tokens(req: Req) -> int:
        input_ids = getattr(req, "input_ids", None)
        if input_ids is not None:
            return len(input_ids)
        input_embeds = getattr(req, "input_embeds", None)
        return 0 if input_embeds is None else len(input_embeds)

    def _increment_rank_budget(self, rank: int, req: Req):
        """Speculatively record the dispatch, mirroring ``DPBudget.dispatch``.

        The affinity scheduler picks the rank itself instead of going through
        ``DPBudget.dispatch``, so it must apply the same +1 request / +tokens
        increment to keep the load estimate accurate between snapshot refreshes.
        """
        req.dp_budget_tokens = self._estimated_tokens(req)
        req.dp_budget_receiver_id = self.dp_budget.receiver_id[rank]
        self.dp_budget.reserve(rank, req.dp_budget_tokens)

    def _rank_load(self, rank: int) -> float:
        # Request count, not resident KV tokens: a rank decoding one long
        # context looks "overloaded" by token footprint but has headroom, and
        # rerouting it evicts the very radix-cache prefix we're preserving.
        return float(self.dp_budget.total_requests[rank])

    def event_loop(self):
        while True:
            if self.poll_loads_on_idle:
                self.refresh_load_budget()
            while True:
                self.soft_watchdog.feed()
                try:
                    recv_req = self.recv_from_tokenizer.recv_pyobj(zmq.NOBLOCK)
                except zmq.ZMQError:
                    break
                self._request_dispatcher(recv_req)
            if self.poll_loads_on_idle:
                # Keep the API mirror fresh even when routing sends this node no work.
                self.recv_from_tokenizer.poll(timeout=20)


def run_data_parallel_controller_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    pipe_writer,
    run_scheduler_process_func: Callable = run_scheduler_process,
):
    setproctitle.setproctitle("sglang::data_parallel_controller")
    faulthandler.enable()
    kill_itself_when_parent_died()
    parent_process = psutil.Process().parent()

    configure_logger(server_args)
    if server_args.enable_trace:
        process_tracing_init(
            server_args.otlp_traces_endpoint,
            "sglang",
            trace_modules=server_args.trace_modules,
        )
        thread_label = "DP Controller"
        if server_args.disaggregation_mode == "prefill":
            thread_label = "Prefill DP Controller"
        elif server_args.disaggregation_mode == "decode":
            thread_label = "Decode DP Controller"
        trace_set_thread_info(thread_label)

    try:
        controller = DataParallelController(
            server_args, port_args, run_scheduler_process_func
        )
        scheduler_pids = [
            proc.pid for proc in controller.scheduler_procs if proc is not None
        ]
        pipe_writer.send(
            {
                "status": "ready",
                "max_total_num_tokens": controller.max_total_num_tokens,
                "max_req_input_len": controller.max_req_input_len,
                SCHEDULER_PIDS_ARG: scheduler_pids,
            }
        )
        if server_args.node_rank == 0:
            controller.event_loop()
        for proc in controller.scheduler_procs:
            proc.join()
            logger.error(
                f"Scheduler or DataParallelController {proc.pid} terminated with {proc.exitcode}"
            )
    except Exception:
        traceback = get_exception_traceback()
        logger.error(f"DataParallelController hit an exception: {traceback}")
        parent_process.send_signal(signal.SIGQUIT)
