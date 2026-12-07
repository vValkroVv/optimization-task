"""cuBLAS plans for BF16-input GEMMs into GFSDP's FP32 gradient buffer."""

import ctypes as c
import logging
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass

import torch

logger = logging.getLogger("gfsdp")

_Ptr, _Int, _U64, _Size = c.c_void_p, c.c_int, c.c_uint64, c.c_size_t
_BF16, _FP32, _COMPUTE_32F = 14, 0, 68
_OP_N, _OP_T = 0, 1
_GEMM_DEFAULT = -1
_MATMUL_TRANS_B = 4
_PREF_MAX_WORKSPACE = 1
_PREF_REDUCTION_SCHEME_MASK = 3
_PREF_MIN_ALIGNMENT_A = 5
# Allow in-place and compute-type split-K reduction, both FP32 here.
_FP32_REDUCTION_SCHEMES = 3
_ARCH_MISMATCH, _NOT_SUPPORTED = 8, 15
_ALPHA = c.c_float(1)
_BETA = (c.c_float(0), c.c_float(1))
_Algo = _U64 * 8
_WORKSPACE_LIMIT = 4 << 20
_PLAN_CACHE_LIMIT = 64
GRAD_ALIGNMENT = 256


class _HeuristicResult(c.Structure):
    _fields_ = [
        ("algo", _Algo),
        ("workspace_bytes", _Size),
        ("state", _Int),
        ("waves", c.c_float),
        ("reserved", _Int * 4),
    ]


def _bind(library, name, *argtypes, result=_Int):
    fn = getattr(library, name)
    fn.argtypes = list(argtypes)
    fn.restype = result
    return fn


def _check(fn, *args) -> None:
    if status := fn(*args):
        raise RuntimeError(f"{fn.__name__} returned cuBLAS status {status}")


def _attribute(fn, target, attribute, value) -> None:
    _check(fn, target, attribute, c.byref(value), c.sizeof(value))


def _alignment(tensor: torch.Tensor) -> int:
    ptr = tensor.data_ptr()
    return min(GRAD_ALIGNMENT, ptr & -ptr)


# Column-major [H, K] @ [V, K].T -> [H, V] views the row-major [V, H] slot.
# Strides and dtypes are fixed by these descriptors. Device and stream are
# fixed for the writer. Different actual K or pointer guarantees need new plans.
_PlanKey = tuple[int, int, int, int, int, bool]


@dataclass
class _LtPlan:
    operation: _Ptr
    a: _Ptr
    b: _Ptr
    cd: _Ptr
    algorithm: _Algo
    workspace_bytes: int
    hidden_alignment: int


class _Lt:
    def __init__(self, library):
        def bind(name, *args, **kwargs):
            return _bind(library, "cublasLt" + name, *args, **kwargs)

        self.version = bind("GetVersion", result=_Size)()
        create = bind("Create", _Ptr)
        destroy = bind("Destroy", _Ptr)
        self.desc_create = bind("MatmulDescCreate", _Ptr, _Int, _Int)
        self.desc_destroy = bind("MatmulDescDestroy", _Ptr)
        self.desc_attr = bind("MatmulDescSetAttribute", _Ptr, _Int, _Ptr, _Size)
        self.layout_create = bind(
            "MatrixLayoutCreate", _Ptr, _Int, _U64, _U64, c.c_int64
        )
        self.layout_destroy = bind("MatrixLayoutDestroy", _Ptr)
        self.pref_create = bind("MatmulPreferenceCreate", _Ptr)
        self.pref_destroy = bind("MatmulPreferenceDestroy", _Ptr)
        self.pref_attr = bind("MatmulPreferenceSetAttribute", _Ptr, _Int, _Ptr, _Size)
        self.heuristic = bind("MatmulAlgoGetHeuristic", *([_Ptr] * 7), _Int, _Ptr, _Ptr)
        self.algo_check = bind("MatmulAlgoCheck", *([_Ptr] * 8))
        self.matmul = bind("Matmul", *([_Ptr] * 14), _Size, _Ptr)
        self.handle = _Ptr()
        _check(create, c.byref(self.handle))
        weakref.finalize(self, destroy, self.handle)

    def plan(self, key: _PlanKey) -> _LtPlan | None:
        rows, vocab, width, hidden_alignment, output_alignment, _ = key
        with ExitStack() as descriptors, ExitStack() as preferences:
            operation = _Ptr()
            _check(self.desc_create, c.byref(operation), _COMPUTE_32F, _FP32)
            descriptors.callback(self.desc_destroy, operation)
            _attribute(self.desc_attr, operation, _MATMUL_TRANS_B, _Int(_OP_T))

            def layout(dtype, m, n):
                handle = _Ptr()
                _check(self.layout_create, c.byref(handle), dtype, m, n, m)
                descriptors.callback(self.layout_destroy, handle)
                return handle

            a = layout(_BF16, width, rows)
            b = layout(_BF16, vocab, rows)
            cd = layout(_FP32, width, vocab)
            preference = _Ptr()
            _check(self.pref_create, c.byref(preference))
            preferences.callback(self.pref_destroy, preference)
            _attribute(
                self.pref_attr, preference, _PREF_MAX_WORKSPACE, _U64(_WORKSPACE_LIMIT)
            )
            _attribute(
                self.pref_attr,
                preference,
                _PREF_REDUCTION_SCHEME_MASK,
                c.c_uint32(_FP32_REDUCTION_SCHEMES),
            )
            for i, alignment in enumerate(
                (hidden_alignment, GRAD_ALIGNMENT, output_alignment, output_alignment)
            ):
                _attribute(
                    self.pref_attr,
                    preference,
                    _PREF_MIN_ALIGNMENT_A + i,
                    c.c_uint32(alignment),
                )

            candidates = (_HeuristicResult * 8)()
            count = _Int()
            status = self.heuristic(
                self.handle,
                operation,
                a,
                b,
                cd,
                cd,
                preference,
                len(candidates),
                candidates,
                c.byref(count),
            )
            if status in (_ARCH_MISMATCH, _NOT_SUPPORTED):
                return None
            if status:
                raise RuntimeError(
                    f"cuBLASLt heuristic search returned status {status}"
                )
            for candidate in candidates[: count.value]:
                if candidate.state or candidate.workspace_bytes > _WORKSPACE_LIMIT:
                    continue
                checked = _HeuristicResult()
                status = self.algo_check(
                    self.handle,
                    operation,
                    a,
                    b,
                    cd,
                    cd,
                    c.byref(candidate.algo),
                    c.byref(checked),
                )
                if (
                    status
                    or checked.state
                    or checked.workspace_bytes > _WORKSPACE_LIMIT
                ):
                    continue
                # The heuristic does not receive beta. Cache each beta separately
                # so the first and subsequent writes never share mutable plan state.
                plan = _LtPlan(
                    operation,
                    a,
                    b,
                    cd,
                    _Algo.from_buffer_copy(candidate.algo),
                    checked.workspace_bytes,
                    hidden_alignment,
                )
                weakref.finalize(plan, descriptors.pop_all().close)
                return plan
            return None


class HeadDwWriter:
    """Prepare all physical chunk plans before the leased buffer is written."""

    def __init__(self, stream: torch.cuda.Stream):
        self.stream = stream
        version = torch.version.cuda
        assert version is not None
        self._cuda_major = version.split(".", 1)[0]
        self._lt: _Lt | None = None
        with torch.cuda.stream(stream):
            try:
                self._lt = _Lt(c.CDLL(f"libcublasLt.so.{self._cuda_major}"))
            except (OSError, AttributeError):
                pass
        self._gemm = None
        self._get_pointer_mode = None
        self._workspace: torch.Tensor | None = None
        self._plans: OrderedDict[_PlanKey, _LtPlan | None] = OrderedDict()

    def prepare(
        self,
        chunks: Sequence[torch.Tensor],
        slot: torch.Tensor,
        *,
        has_prior_grad: bool = False,
        hidden_alignment: int | None = None,
    ) -> list[_LtPlan | None] | None:
        vocab, width = slot.shape
        output_alignment = _alignment(slot)
        plans = []
        with torch.cuda.stream(self.stream):
            for i, hidden in enumerate(chunks):
                rows = hidden.numel() // width
                add = has_prior_grad or i > 0
                # The loss materializes noncontiguous views one at a time.
                # Plan for their eventual allocation without taking it here.
                alignment = hidden_alignment
                if alignment is None:
                    alignment = (
                        _alignment(hidden) if hidden.is_contiguous() else GRAD_ALIGNMENT
                    )
                key = (rows, vocab, width, alignment, output_alignment, add)
                if key not in self._plans:
                    self._plans[key] = (
                        self._lt.plan(key) if self._lt is not None else None
                    )
                    if len(self._plans) > _PLAN_CACHE_LIMIT:
                        self._plans.popitem(last=False)
                    if logger.isEnabledFor(logging.INFO):
                        plan = self._plans[key]
                        logger.info(
                            "LM_HEAD_DW_PLAN device=%s rows=%d vocab=%d width=%d "
                            "beta=%d route=%s workspace_bytes=%d cublas_lt_version=%s",
                            self.stream.device,
                            rows,
                            vocab,
                            width,
                            add,
                            "cublasLtMatmul" if plan is not None else "cublasGemmEx",
                            plan.workspace_bytes if plan is not None else 0,
                            self._lt.version if self._lt is not None else None,
                        )
                else:
                    self._plans.move_to_end(key)
                plans.append(self._plans[key])

            if any(plan is None for plan in plans) and not self._prepare_gemm_ex():
                return None
            if self._workspace is None and any(
                plan is not None and plan.workspace_bytes for plan in plans
            ):
                self._workspace = torch.empty(
                    _WORKSPACE_LIMIT, device=self.stream.device, dtype=torch.uint8
                )
        return plans

    def _prepare_gemm_ex(self) -> bool:
        if self._gemm is None:
            try:
                lib = c.CDLL(f"libcublas.so.{self._cuda_major}")
                get_pointer_mode = _bind(lib, "cublasGetPointerMode_v2", _Ptr, _Ptr)
                self._gemm = _bind(
                    lib,
                    "cublasGemmEx",
                    _Ptr,
                    *([_Int] * 5),
                    _Ptr,
                    _Ptr,
                    _Int,
                    _Int,
                    _Ptr,
                    _Int,
                    _Int,
                    _Ptr,
                    _Ptr,
                    *([_Int] * 4),
                )
                self._get_pointer_mode = get_pointer_mode
            except (OSError, AttributeError):
                return False
        mode = _Int()
        _check(self._get_pointer_mode, torch.cuda.current_blas_handle(), c.byref(mode))
        return mode.value == 0  # Host pointer mode for alpha and beta.

    def write(
        self,
        grad: torch.Tensor,
        hidden: torch.Tensor,
        slot: torch.Tensor,
        add: bool,
        plan: _LtPlan | None,
    ) -> None:
        if plan is None:
            rows, vocab = grad.shape
            width = hidden.size(1)
            _check(
                self._gemm,
                torch.cuda.current_blas_handle(),
                _OP_N,
                _OP_T,
                width,
                vocab,
                rows,
                c.byref(_ALPHA),
                hidden.data_ptr(),
                _BF16,
                width,
                grad.data_ptr(),
                _BF16,
                vocab,
                c.byref(_BETA[add]),
                slot.data_ptr(),
                _FP32,
                width,
                _COMPUTE_32F,
                _GEMM_DEFAULT,
            )
            return

        # A TP placement change can replace the planned hidden allocation.
        if _alignment(hidden) < plan.hidden_alignment:
            hidden = hidden.clone(memory_format=torch.contiguous_format)
            if _alignment(hidden) < plan.hidden_alignment:
                raise RuntimeError("The direct LM-head input is not CUDA aligned")
        # Put the exceptional unaligned gradient in a standard CUDA allocation.
        if _alignment(grad) < GRAD_ALIGNMENT:
            grad = grad.clone(memory_format=torch.contiguous_format)
            if _alignment(grad) < GRAD_ALIGNMENT:
                raise RuntimeError("The direct LM-head dW gradient is not CUDA aligned")
        lt = self._lt
        assert lt is not None
        workspace = self._workspace
        assert not plan.workspace_bytes or workspace is not None
        _check(
            lt.matmul,
            lt.handle,
            plan.operation,
            c.byref(_ALPHA),
            hidden.data_ptr(),
            plan.a,
            grad.data_ptr(),
            plan.b,
            c.byref(_BETA[add]),
            slot.data_ptr(),
            plan.cd,
            slot.data_ptr(),
            plan.cd,
            c.byref(plan.algorithm),
            workspace.data_ptr()
            if plan.workspace_bytes and workspace is not None
            else None,
            plan.workspace_bytes,
            self.stream.cuda_stream,
        )
