"""Exercise model dispatch without importing the distributed inference runtime."""

import ast
import sys
from enum import IntEnum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_ROOT = Path(__file__).parents[3] / "python/sglang/srt"
_MODEL_PATH = _ROOT / "models/gigachat35.py"


def _load_source(path, namespace, class_name=None, methods=()):
    tree = ast.parse(path.read_text(), filename=str(path))
    if class_name is None:
        body = [
            node
            for node in tree.body
            if not isinstance(node, (ast.Import, ast.ImportFrom))
        ]
    else:
        source_class = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        body = [
            ast.ClassDef(
                name=class_name,
                bases=(
                    source_class.bases if class_name == "Gigachat35AttentionMLA" else []
                ),
                keywords=[],
                body=[
                    node
                    for node in source_class.body
                    if isinstance(node, ast.FunctionDef) and node.name in methods
                ],
                decorator_list=[],
            )
        ]
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    subset = ast.fix_missing_locations(
        ast.Module(body=[future, *body], type_ignores=[])
    )
    exec(  # noqa: S102 -- compile local repo definitions
        compile(subset, str(path), "exec"), namespace
    )


class _Mode:
    def __init__(self, mode):
        self.mode = mode

    def is_decode_or_idle(self):
        return self.mode == "decode"

    def is_extend_without_speculative(self):
        return self.mode == "extend"

    def is_target_verify(self):
        return self.mode == "verify"

    def is_draft_extend_v2(self):
        return self.mode == "draft_extend"


def _batch(mode="extend", prefix=0):
    return SimpleNamespace(
        forward_mode=_Mode(mode),
        extend_prefix_lens_cpu=[prefix],
        seq_lens_cpu=[prefix + 64],
        get_max_chunk_capacity=lambda: 1024,
    )


@pytest.fixture
def dispatch(monkeypatch):
    state = SimpleNamespace(
        backend=SimpleNamespace(
            prefill_attention_backend_str=None,
            decode_attention_backend_str=None,
        ),
        prefill="triton",
        decode="triton",
    )
    args = SimpleNamespace(
        get_attention_backends=lambda: (state.prefill, state.decode),
        enable_deterministic_inference=False,
        speculative_attention_mode="prefill",
    )
    namespace = {
        "IntEnum": IntEnum,
        "auto": auto,
        "get_attn_backend": lambda: state.backend,
        "get_global_server_args": lambda: args,
        "is_in_tc_piecewise_cuda_graph": lambda: False,
        "mla_use_prefill_cp": lambda batch: False,
        "use_intel_amx_backend": lambda attn: False,
        "_is_hip": False,
        "TboAttnBackend": type("TboAttnBackend", (), {}),
    }
    _load_source(
        _ROOT / "models/deepseek_common/attention_forward_methods/forward_methods.py",
        namespace,
    )
    handler_name = "sglang.srt.models.deepseek_common.attention_backend_handler"
    handlers = ModuleType(handler_name)
    handlers.__dict__.update(namespace)
    _load_source(
        _ROOT / "models/deepseek_common/attention_backend_handler.py", handlers.__dict__
    )
    monkeypatch.setitem(sys.modules, handler_name, handlers)
    namespace.update(handlers.__dict__)
    _load_source(
        _ROOT / "models/deepseek_v2.py",
        namespace,
        "DeepseekV2AttentionMLA",
        ("dispatch_attn_forward_method",),
    )
    namespace["deepseek_v2"] = SimpleNamespace(
        DeepseekV2AttentionMLA=namespace["DeepseekV2AttentionMLA"],
        AttnForwardMethod=namespace["AttnForwardMethod"],
    )
    _load_source(
        _MODEL_PATH,
        namespace,
        "Gigachat35AttentionMLA",
        (
            "dispatch_attn_forward_method",
            "_dense_layer_backend",
        ),
    )
    attn = namespace["Gigachat35AttentionMLA"]()
    attn.use_dsa = False
    attn.attn_mha = SimpleNamespace(layer_id=3)
    attn.kv_cache_dtype = "auto"
    attn.chunked_prefix_cache_threshold = 128
    attn.disable_chunked_prefix_cache = False
    attn._norm_type = "LlamaRMSNorm"
    attn._needs_custom_prepare = False
    return SimpleNamespace(attn=attn, state=state, args=args)


@pytest.mark.unit
@pytest.mark.parametrize(
    "backend,mode,prefix,expected",
    [
        ("triton", "extend", 0, "MHA"),
        ("triton", "extend", 8, "MLA"),
        ("triton", "extend", 4096, "MLA"),
        ("triton", "decode", 0, "MLA"),
        ("triton", "verify", 8, "MLA"),
        ("triton", "draft_extend", 8, "MLA"),
        ("fa3", "extend", 0, "MHA_ONE_SHOT"),
        ("fa3", "extend", 8, "MLA"),
        ("fa3", "extend", 4096, "MHA_CHUNKED_KV"),
        ("fa3", "decode", 0, "MLA"),
    ],
)
def test_plain_mla_uses_server_backend(dispatch, backend, mode, prefix, expected):
    dispatch.state.prefill = dispatch.state.decode = backend

    method = dispatch.attn.dispatch_attn_forward_method(_batch(mode, prefix))

    assert method.name == expected
    assert dispatch.attn.current_attention_backend == backend


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["extend", "decode", "verify"])
def test_runner_backend_override_is_respected(dispatch, mode):
    dispatch.state.prefill = dispatch.state.decode = "fa3"
    dispatch.state.backend.prefill_attention_backend_str = "triton"
    dispatch.state.backend.decode_attention_backend_str = "triton"

    method = dispatch.attn.dispatch_attn_forward_method(_batch(mode, prefix=8))

    assert method.name == "MLA"
    assert dispatch.attn.current_attention_backend == "triton"


@pytest.mark.unit
def test_separate_prefill_and_decode_backends(dispatch):
    dispatch.state.prefill, dispatch.state.decode = "fa3", "triton"

    assert dispatch.attn.dispatch_attn_forward_method(_batch()).name == "MHA_ONE_SHOT"
    assert dispatch.attn.current_attention_backend == "fa3"
    assert dispatch.attn.dispatch_attn_forward_method(_batch("decode")).name == "MLA"
    assert dispatch.attn.current_attention_backend == "triton"


@pytest.mark.unit
def test_deterministic_triton_prefill_uses_absorbed_mla(dispatch):
    dispatch.args.enable_deterministic_inference = True

    assert dispatch.attn.dispatch_attn_forward_method(_batch()).name == "MLA"
    assert dispatch.attn.current_attention_backend == "triton"


@pytest.mark.unit
@pytest.mark.parametrize("router", ["hybrid", "non_hybrid", "tbo_hybrid"])
@pytest.mark.parametrize(
    "chunk_kv,expected", [(True, "MHA_CHUNKED_KV"), (False, "MLA")]
)
def test_split_dense_backend_keeps_its_prefix_path(
    dispatch, router, chunk_kv, expected
):
    dense = SimpleNamespace(enable_chunk_kv=chunk_kv)
    if router == "non_hybrid":
        backend = SimpleNamespace(
            dense_backend=dense,
            dense_layer_ids={3},
            dense_backend_for=lambda layer_id: dense if layer_id == 3 else None,
        )
    else:
        backend = SimpleNamespace(
            dense_full_attn_backend=dense,
            dense_full_layers={3},
            dense_backend_for=lambda layer_id: dense if layer_id == 3 else None,
        )
    if router == "tbo_hybrid":
        backend = SimpleNamespace(primary=backend)
    dispatch.state.backend = backend
    dispatch.state.prefill = dispatch.state.decode = "dsa"

    method = dispatch.attn.dispatch_attn_forward_method(_batch(prefix=4096))

    assert method.name == expected
    assert dispatch.attn.current_attention_backend == (
        "flashmla" if chunk_kv else "fa3"
    )


@pytest.mark.unit
@pytest.mark.parametrize("chunk_kv,expected", [(True, "MHA_ONE_SHOT"), (False, "MLA")])
def test_plain_fp8_split_keeps_its_dense_backend(dispatch, chunk_kv, expected):
    dispatch.attn.kv_cache_dtype = "fp8_e4m3"
    dense = SimpleNamespace(enable_chunk_kv=chunk_kv)
    dispatch.state.backend = SimpleNamespace(
        dense_full_attn_backend=dense,
        dense_full_layers={3},
        dense_backend_for=lambda layer_id: dense if layer_id == 3 else None,
    )

    assert dispatch.attn.dispatch_attn_forward_method(_batch(prefix=8)).name == expected


@pytest.mark.unit
def test_dense_override_for_another_layer_does_not_replace_triton(dispatch):
    dense = SimpleNamespace(enable_chunk_kv=True)
    dispatch.state.backend.dense_backend_for = lambda layer_id: (
        dense if layer_id == 7 else None
    )

    assert dispatch.attn.dispatch_attn_forward_method(_batch(prefix=8)).name == "MLA"
    assert dispatch.attn.current_attention_backend == "triton"


@pytest.mark.unit
def test_sparse_layer_keeps_dsa_dispatch(dispatch):
    dispatch.attn.use_dsa = True
    dispatch.state.prefill = dispatch.state.decode = "dsa"
    dispatch.state.backend.use_mha = True

    assert dispatch.attn.dispatch_attn_forward_method(_batch()).name == "MHA_ONE_SHOT"
    assert dispatch.attn.current_attention_backend == "dsa"


@pytest.mark.unit
@pytest.mark.parametrize(
    "server_backend,runner_backend,resolved_backend",
    [
        ("fa3", None, "fa3"),
        ("triton", None, "triton"),
        ("triton", "fa3", "fa3"),
        ("fa3", "triton", "triton"),
    ],
)
@pytest.mark.parametrize(
    "capacity,fa3_method", [(1024, "MHA_ONE_SHOT"), (64, "MHA_CHUNKED_KV")]
)
def test_plain_fp8_prefix_hit_uses_resolved_backend(
    dispatch, server_backend, runner_backend, resolved_backend, capacity, fa3_method
):
    dispatch.attn.kv_cache_dtype = "fp8_e4m3"
    dispatch.state.prefill = dispatch.state.decode = server_backend
    dispatch.state.backend.prefill_attention_backend_str = runner_backend
    batch = _batch(prefix=8)
    batch.get_max_chunk_capacity = lambda: capacity

    method = dispatch.attn.dispatch_attn_forward_method(batch)

    assert method.name == (fa3_method if resolved_backend == "fa3" else "MLA")
    assert dispatch.attn.current_attention_backend == resolved_backend


@pytest.mark.unit
@pytest.mark.parametrize("capacity,expected", [(1024, "MHA_ONE_SHOT"), (64, "MLA")])
def test_plain_fp8_fa3_respects_disabled_chunked_prefix_cache(
    dispatch, capacity, expected
):
    dispatch.attn.kv_cache_dtype = "fp8_e4m3"
    dispatch.attn.disable_chunked_prefix_cache = True
    dispatch.state.prefill = dispatch.state.decode = "fa3"
    batch = _batch(prefix=8)
    batch.get_max_chunk_capacity = lambda: capacity

    assert dispatch.attn.dispatch_attn_forward_method(batch).name == expected


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["decode", "verify", "draft_extend"])
def test_plain_fp8_fa3_keeps_non_prefill_mla(dispatch, mode):
    dispatch.attn.kv_cache_dtype = "fp8_e4m3"
    dispatch.state.prefill = dispatch.state.decode = "fa3"

    assert (
        dispatch.attn.dispatch_attn_forward_method(_batch(mode, prefix=8)).name == "MLA"
    )


@pytest.mark.unit
def test_plain_fp8_fa3_keeps_piecewise_graph_mla(dispatch, monkeypatch):
    dispatch.attn.kv_cache_dtype = "fp8_e4m3"
    dispatch.state.prefill = dispatch.state.decode = "fa3"
    monkeypatch.setitem(
        dispatch.attn.dispatch_attn_forward_method.__globals__,
        "is_in_tc_piecewise_cuda_graph",
        lambda: True,
    )

    assert dispatch.attn.dispatch_attn_forward_method(_batch(prefix=8)).name == "MLA"
