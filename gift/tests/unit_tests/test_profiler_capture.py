"""Real Kineto scheduling with an injected CUDA-memory backend for CPU checks."""

import json

import pytest
import torch

from torchtitan.config.schema.tools.profiler import ProfilerConfig
from torchtitan.tools import profiler as module


@pytest.fixture(autouse=True)
def cuda_memory_api(monkeypatch):
    monkeypatch.setattr(module, "device_module", torch.cuda)


@pytest.mark.parametrize(
    "fields",
    [
        {"enable_memory_snapshot": True, "memory_start_step": 0},
        {"enable_memory_snapshot": True, "memory_start_step": 6, "memory_end_step": 5},
        {"enable_profiling": True, "profiler_active": 0},
        {"enable_profiling": True, "profile_freq": 2},
        {"enable_profiling": True, "profiler_repeat": -1},
        {"enable_profiling": True, "profiler_skip_first": -1},
        {
            "enable_profiling": True,
            "enable_memory_snapshot": True,
            "memory_end_step": 7,
        },
        {
            "enable_profiling": True,
            "enable_memory_snapshot": True,
            "profiler_skip_first_wait": 1,
        },
    ],
)
def test_invalid_capture_windows_fail_before_runtime(fields):
    with pytest.raises(ValueError):
        ProfilerConfig(**fields)


@pytest.mark.parametrize("loaded_step", [0, 41])
@pytest.mark.parametrize("memory,trace", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("start,end", [(1, 1), (2, 3)])
def test_real_trace_window_and_memory_lifecycle(
    tmp_path, monkeypatch, loaded_step, memory, trace, start, end
):
    history = {"active": False, "events": []}

    def record(**kwargs):
        history["active"] = kwargs.get("enabled", "all") is not None
        history["events"].append(history["active"])

    def snapshot():
        assert history["active"]
        return {"segments": [], "device_traces": []}

    monkeypatch.setattr(module.device_module.memory, "_record_memory_history", record)
    monkeypatch.setattr(module.device_module.memory, "_snapshot", snapshot)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = ProfilerConfig(
        enable_profiling=trace,
        enable_memory_snapshot=memory,
        memory_start_step=start,
        memory_end_step=end,
        profile_freq=7,
        profiler_warmup=2,
        profiler_active=1,
        profiler_repeat=1,
    )
    x = torch.ones(4, requires_grad=True)
    with cfg.build(global_step=loaded_step, base_folder=str(tmp_path)) as prof:
        for step in range(1, 10):
            assert history["active"] is (memory and start <= step <= end)
            if memory and step <= end:
                assert prof.torch_profiler is None
            with torch.profiler.record_function(f"capture_step_{step}"):
                x.square().sum().backward()
            prof.step()
        assert prof.torch_profiler is None
        assert prof.memory_profiler is None
    snapshots = list(tmp_path.rglob("*.pickle"))
    traces = list(tmp_path.rglob("*_trace.json"))
    assert len(snapshots) == int(memory)
    assert len(traces) == int(trace)
    if memory:
        assert history["events"] == [True, False]
        assert snapshots[0].name == f"000000_step_{loaded_step + end}.pickle"
    if trace:
        assert traces[0].parent.name == f"iteration_{loaded_step + 7}"
        events = json.loads(traces[0].read_text())["traceEvents"]
        names = {e["name"] for e in events}
        assert "capture_step_7" in names
        assert "capture_step_6" not in names
        assert "capture_step_8" not in names


@pytest.mark.parametrize(
    "error", [None, RuntimeError("training"), torch.OutOfMemoryError("oom")]
)
def test_memory_cleanup_on_early_exit(tmp_path, monkeypatch, error):
    calls = []
    monkeypatch.setattr(
        module.device_module.memory,
        "_record_memory_history",
        lambda **kw: calls.append(kw),
    )
    monkeypatch.setattr(module.device_module.memory, "_snapshot", lambda: {})
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    cfg = ProfilerConfig(enable_memory_snapshot=True)
    try:
        with cfg.build(global_step=40, base_folder=str(tmp_path)) as prof:
            prof.step()
            if error is not None:
                raise error
    except Exception as caught:
        assert caught is error
    assert calls[-1] == {"enabled": None}
    snapshots = list(tmp_path.rglob("*.pickle"))
    assert len(snapshots) == int(isinstance(error, torch.OutOfMemoryError))
    if snapshots:
        assert snapshots[0].name == "000000_step_42.pickle"


def test_unselected_rank_never_starts_recorders(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    cfg = ProfilerConfig(enable_profiling=True, enable_memory_snapshot=True)
    prof = cfg.build()
    monkeypatch.setattr(
        prof, "build_memory_profiler", lambda **kw: pytest.fail("memory on rank1")
    )
    monkeypatch.setattr(
        prof, "build_torch_profiler", lambda **kw: pytest.fail("trace on rank1")
    )
    with prof:
        prof.step()


def test_all_ranks_enables_nonzero_rank(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    cfg = ProfilerConfig(enable_profiling=True, profile_all_ranks=True)
    prof = cfg.build()
    started = []
    monkeypatch.setattr(prof, "build_torch_profiler", lambda **kw: started.append(True))
    with prof:
        pass
    assert started == [True]


def test_skip_first_wait_and_repeated_trace_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = ProfilerConfig(
        enable_profiling=True,
        profile_freq=3,
        profiler_warmup=1,
        profiler_active=1,
        profiler_skip_first=2,
        profiler_skip_first_wait=1,
        profiler_repeat=2,
    )
    with cfg.build(global_step=41, base_folder=str(tmp_path)) as prof:
        for step in range(1, 10):
            with torch.profiler.record_function(f"capture_step_{step}"):
                torch.ones(4).sum()
            prof.step()
        assert prof.torch_profiler is None
    traces = sorted(tmp_path.rglob("*_trace.json"))
    assert [p.parent.name for p in traces] == ["iteration_45", "iteration_48"]
    for path, expected in zip(traces, [4, 7]):
        names = {e["name"] for e in json.loads(path.read_text())["traceEvents"]}
        assert f"capture_step_{expected}" in names
        assert f"capture_step_{expected - 1}" not in names


def test_failed_snapshot_still_disables_history(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        module.device_module.memory,
        "_record_memory_history",
        lambda **kw: calls.append(kw),
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    def fail():
        raise OSError("snapshot failed")

    monkeypatch.setattr(module.device_module.memory, "_snapshot", fail)
    cfg = ProfilerConfig(enable_memory_snapshot=True, memory_end_step=1)
    with pytest.raises(OSError, match="snapshot failed"):
        with cfg.build(base_folder=str(tmp_path)) as prof:
            prof.step()
    assert calls[-1] == {"enabled": None}
