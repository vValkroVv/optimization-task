import ast
import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

_SOURCE = Path(__file__).parents[3] / "python/sglang/srt/models/deepseek_v2.py"


@pytest.mark.parametrize("method", ["forward_normal", "forward_normal_dual_stream"])
@pytest.mark.parametrize("tp_size", [1, 2, 8])
@pytest.mark.parametrize("reduction", ["all_reduce", "reduce_scatter", "dp_scatter"])
@pytest.mark.parametrize("replicated", [True, False])
def test_shared_expert_contributes_once_after_tp_sum(
    method, tp_size, reduction, replicated
):
    tree = ast.parse(_SOURCE.read_text())
    moe_class = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV2MoE"
    )
    forward = next(
        n for n in moe_class.body if isinstance(n, ast.FunctionDef) and n.name == method
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            forward,
        ],
        type_ignores=[],
    )
    deferred = reduction != "all_reduce"
    stream = SimpleNamespace(wait_stream=lambda other: None)
    cuda = SimpleNamespace(
        current_stream=lambda: stream, stream=lambda other: contextlib.nullcontext()
    )

    class Experts:
        quant_method = None
        moe_runner_config = SimpleNamespace(inplace=True)
        supports_deferred_finalize = False

        def __call__(self, hidden_states, topk_output):
            return 2.0

    shared = 3.0 if replicated else 3.0 / tp_size
    moe = SimpleNamespace(
        tp_size=tp_size,
        layer_id=0,
        alt_stream=stream,
        experts=Experts(),
        _shared_expert_tp1=replicated,
        _fuse_shared_experts_inside_sbo=False,
        _forward_shared_experts=lambda *args: shared,
        gate=lambda *args: None,
        topk=lambda *args, **kwargs: SimpleNamespace(format="standard"),
        routed_scaling_factor=1.0,
    )
    namespace = {
        "torch": SimpleNamespace(cuda=cuda),
        "get_global_server_args": lambda: SimpleNamespace(enable_eplb=False),
        "should_skip_post_experts_all_reduce": lambda **kwargs: deferred,
        "should_use_dp_reduce_scatterv": lambda: reduction == "dp_scatter",
        "tensor_model_parallel_all_reduce": lambda value: value * tp_size,
        "maybe_fuse_routed_scale_and_shared_add": lambda experts, routed, shared, scale: (
            routed + (shared or 0.0)
        ),
        "TopKOutputFormat": SimpleNamespace(BYPASSED="bypassed"),
        "KTEPWrapperMethod": type("KTEPWrapperMethod", (), {}),
        "_is_cuda": True,
        "_is_musa": False,
        "_is_xpu": False,
        "_use_aiter": False,
    }
    exec(compile(ast.fix_missing_locations(module), str(_SOURCE), "exec"), namespace)  # noqa: S102
    result = namespace[method](
        moe,
        SimpleNamespace(shape=(1, 4)),
        use_reduce_scatter=reduction == "reduce_scatter",
    )
    if deferred:
        result *= tp_size
    assert result == pytest.approx(2.0 * tp_size + 3.0)
