from ..metrics.model import (
    ENGINE_METRICS,
    NVIDIA_SMI_METRICS,
    ROUTER_METRICS,
    MetricKind,
)


class MetricCatalog:
    MEAN_GAUGES = frozenset(
        {
            "sglang:token_usage",
            "sglang:full_token_usage",
            "sglang:pending_prealloc_token_usage",
            "sglang:swa_token_usage",
            "sglang:mamba_usage",
            "sglang:utilization",
            "sglang:fwd_occupancy",
            "sglang:cache_hit_rate",
            "sglang:new_token_ratio",
            "sglang:spec_accept_length",
            "sglang:spec_accept_rate",
            "sglang:lora_pool_utilization",
            "sglang:is_cuda_graph",
            "sglang:context_len",
            "sglang:page_size",
            "sglang:engine_startup_time",
            "sglang:engine_load_weights_time",
            "sglang:weight_load_duration_seconds",
            "sglang:startup_latency_breakdown_seconds_max",
            "sglang:startup_available_gpu_memory_gb",
            "sglang:max_running_requests_under_SLO",
            "smg_worker_health",
            "smg_worker_cb_state",
        }
    )

    FRACTION_METRICS = frozenset(
        {
            "sglang:token_usage",
            "sglang:full_token_usage",
            "sglang:pending_prealloc_token_usage",
            "sglang:swa_token_usage",
            "sglang:mamba_usage",
            "sglang:utilization",
            "sglang:fwd_occupancy",
            "sglang:cache_hit_rate",
            "sglang:spec_accept_rate",
            "sglang:lora_pool_utilization",
            "sglang:eplb_balancedness",
        }
    )

    ENGINE = "engine"
    ROUTER = "router"
    OBM_PROXY = "obm_proxy"
    NVIDIA_SMI = "nvidia_smi"

    PROCESS_SOURCES = (ENGINE, ROUTER)

    KNOWN_METRICS: dict[str, dict[str, MetricKind]] = {
        ENGINE: ENGINE_METRICS,
        ROUTER: ROUTER_METRICS,
        NVIDIA_SMI: {name: "gauge" for name in NVIDIA_SMI_METRICS.values()},
    }

    UTILIZATION_GPU = NVIDIA_SMI_METRICS["utilization.gpu"]
    UTILIZATION_MEMORY = NVIDIA_SMI_METRICS["utilization.memory"]
    MEMORY_USED = NVIDIA_SMI_METRICS["memory.used"]
    MEMORY_TOTAL = NVIDIA_SMI_METRICS["memory.total"]
    TEMPERATURE = NVIDIA_SMI_METRICS["temperature.gpu"]
    POWER_USAGE = NVIDIA_SMI_METRICS["power.draw"]
    POWER_LIMIT = NVIDIA_SMI_METRICS["enforced.power.limit"]
    CLOCK_SM = NVIDIA_SMI_METRICS["clocks.sm"]
    THROTTLE_REASONS = NVIDIA_SMI_METRICS["clocks_throttle_reasons.active"]

    GPU_PANELS = (
        (UTILIZATION_GPU, "GPU utilization, %"),
        (MEMORY_USED, "GPU memory used, MiB"),
        (POWER_USAGE, "GPU power draw, W"),
        (TEMPERATURE, "GPU temperature, °C"),
        (CLOCK_SM, "SM clock, MHz"),
        (UTILIZATION_MEMORY, "memory controller utilization, %"),
        (THROTTLE_REASONS, "clocks throttle reasons (bitmask)"),
    )

    THROTTLE_BITS = (
        (0x0000000000000001, "gpu idle"),
        (0x0000000000000002, "applications clocks setting"),
        (0x0000000000000004, "sw power cap"),
        (0x0000000000000008, "hw slowdown"),
        (0x0000000000000010, "sync boost"),
        (0x0000000000000020, "sw thermal slowdown"),
        (0x0000000000000040, "hw thermal slowdown"),
        (0x0000000000000080, "hw power brake slowdown"),
        (0x0000000000000100, "display clock setting"),
    )

    BENIGN_THROTTLE_BITS = 0x0000000000000001 | 0x0000000000000002

    PERCENT_GAUGES = frozenset({UTILIZATION_GPU, UTILIZATION_MEMORY})

    METRIC_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "Load and queue",
            (
                "num_running_reqs",
                "num_queue_reqs",
                "num_paused_reqs",
                "num_requests_total",
                "num_so_requests_total",
                "http_requests_active",
                "http_requests_total",
                "http_responses_total",
                "http_connections_active",
                "http_inflight_request_age_count",
                "http_rate_limit_total",
                "router_requests_total",
                "router_upstream_responses_total",
                "max_running_requests_under_SLO",
                "decode_sum_seq_lens",
                "new_token_ratio",
                "num_streaming_sessions",
                "streaming_session_held_tokens",
            ),
        ),
        (
            "Throughput",
            (
                "gen_throughput",
                "prompt_tokens_total",
                "uncached_prompt_tokens_histogram",
                "prompt_tokens_histogram",
                "generation_tokens_total",
                "generation_tokens_histogram",
                "cached_tokens_total",
                "sglang:realtime_tokens_total",
                "router_tokens_total",
                "sglang:utilization",
                "fwd_occupancy",
                "sglang:forward_execution_seconds_total",
                "cuda_graph",
                "estimated_flops",
                "estimated_read_bytes",
                "estimated_write_bytes",
                "process_cpu_seconds",
            ),
        ),
        (
            "Latency",
            (
                "time_to_first_token",
                "inter_token_latency",
                "e2e_request_latency",
                "queue_time_seconds",
                "per_stage_req_latency",
                "func_latency",
                "ttft_seconds",
                "tpot_seconds",
                "http_request_duration",
                "router_request_duration",
                "router_stage_duration",
                "generation_duration",
                "get_loads_duration",
            ),
        ),
        (
            "KV-cache and memory",
            (
                "kv_used_tokens",
                "kv_available_tokens",
                "kv_evictable_tokens",
                "num_used_tokens",
                "max_total_num_tokens",
                "token_usage",
                "cache_hit_rate",
                "evicted_tokens_total",
                "eviction_duration",
                "load_back",
                "page_size",
                "num_pages",
                "context_len",
                "swa_",
                "mamba_",
            ),
        ),
        (
            "Retractions and errors",
            (
                "retracted",
                "num_aborted_requests_total",
                "router_request_errors_total",
            ),
        ),
        ("Speculative decoding", ("spec_",)),
        ("Grammar", ("grammar",)),
        (
            "HiCache and prefetch",
            ("hicache", "prefetch", "backup"),
        ),
        (
            "PD disaggregation",
            (
                "bootstrap",
                "kv_transfer",
                "num_decode_prealloc",
                "transfer_queue",
                "transfer_failed",
                "prefill_delayer",
                "prefill_inflight",
                "num_prefill_retries_total",
                "failed_session_recoveries_total",
            ),
        ),
        ("LoRA", ("lora",)),
        (
            "EPLB and routing",
            (
                "eplb",
                "sglang:routing_key",
                "unique_running_routing_keys",
                "dp_cooperation",
            ),
        ),
        (
            "Engine startup",
            ("startup", "load_weights", "weight_load"),
        ),
        (
            "Router workers",
            ("worker_", "discovery_", "policy_"),
        ),
        ("Router MCP and DB", ("mcp_", "db_")),
    )

    OTHER_GROUP = "Other"

    _UNIT_SUFFIXES = (
        ("_seconds", "s"),
        ("_celsius", "°C"),
        ("_watts", "W"),
        ("_mib", "MiB"),
        ("_mhz", "MHz"),
        ("_gb_s", "GB/s"),
        ("_ms", "ms"),
        ("_mb", "MB"),
        ("_gb", "GB"),
        ("_bytes", "B"),
        ("_tokens", "tok"),
    )

    @classmethod
    def is_mean_gauge(cls, metric: str) -> bool:
        return metric in cls.MEAN_GAUGES

    @classmethod
    def is_fraction(cls, metric: str) -> bool:
        return metric in cls.FRACTION_METRICS

    @classmethod
    def combines_mean(cls, source: str, metric: str, kind: str) -> bool:
        return (
            source == cls.NVIDIA_SMI or kind == "histogram" or cls.is_mean_gauge(metric)
        )

    @classmethod
    def unit_of(cls, metric: str, kind: str) -> str:
        if kind != "histogram" and (
            cls.is_fraction(metric) or metric in cls.PERCENT_GAUGES
        ):
            return "%"
        if kind == "counter":
            return "/s"
        for suffix, unit in cls._UNIT_SUFFIXES:
            if metric.endswith(suffix):
                return unit
        return ""

    @classmethod
    def group_of(cls, metric: str) -> str:
        for title, needles in cls.METRIC_GROUPS:
            if any(needle in metric for needle in needles):
                return title
        return cls.OTHER_GROUP

    @classmethod
    def group_order(cls) -> list[str]:
        return [title for title, _ in cls.METRIC_GROUPS] + [cls.OTHER_GROUP]

    @classmethod
    def throttle_labels(cls, mask: int) -> list[str]:
        return [name for bit, name in cls.THROTTLE_BITS if mask & bit]

    @classmethod
    def throttle_causes(cls, mask: int) -> list[str]:
        return cls.throttle_labels(mask & ~cls.BENIGN_THROTTLE_BITS)

    @classmethod
    def is_throttled(cls, mask: int) -> bool:
        return bool(mask & ~cls.BENIGN_THROTTLE_BITS)
