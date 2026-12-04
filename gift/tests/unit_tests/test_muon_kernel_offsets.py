"""Lower production kernels with narrow runtime arguments and verify address widths."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from triton.runtime.jit import JITFunction

import inspect

import pytest

from torchtitan.components.muon import kernels


@pytest.mark.parametrize(
    "kernel",
    [
        kernels._cautious_parameter_update_kernel,
        kernels.gram_matrix_kernel,
        kernels.matrix_polynomial_kernel,
    ],
)
def test_triton_address_offsets_are_int64(kernel: JITFunction) -> None:
    triton = pytest.importorskip("triton")
    if triton.__version__ == "0.0.0":
        pytest.skip("requires the Triton compiler")

    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler.compiler import make_backend

    target = GPUTarget("cuda", 90, 32)
    backend = make_backend(target)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)

    block_options = {
        "BLOCK_SIZE": 256,
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 8,
        "LOWER_UPPER": 1,
    }
    constants = {k: v for k, v in block_options.items() if k in kernel.arg_names}
    # Dimensions and strides can each fit int32 even when their product exceeds it.
    signature = dict.fromkeys(kernel.arg_names, "i32")
    for name in kernel.arg_names:
        if name in constants:
            signature[name] = "constexpr"
        elif name.endswith("_ptr"):
            signature[name] = "*bf16"
        elif name in {"alpha", "beta", "step_size", "weight_decay"}:
            signature[name] = "fp32"
    source = ASTSource(kernel, signature, constants)
    options = backend.parse_options({})
    arguments = {
        "options": options,
        "codegen_fns": backend.get_codegen_implementation(options),
        "module_map": backend.get_module_map(),
        "context": context,
    }
    if "target" in inspect.signature(source.make_ir).parameters:
        arguments["target"] = target
    module = source.make_ir(**arguments)
    pointers = [line for line in str(module).splitlines() if "tt.addptr" in line]
    assert pointers and all("i64" in line for line in pointers), pointers
