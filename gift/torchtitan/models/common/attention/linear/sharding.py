"""GDN context parallelism: Ulysses wrapping and native FLA kernel adapters."""

from functools import partial
from typing import Literal, TYPE_CHECKING

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.distributed_c10d import _resolve_process_group
from torch.distributed.tensor.placement_types import Shard

from torchtitan.models.common.attention.linear.fla_custom_ops import (
    fla_vjp,
    register_fla_recompute,
    vjp_via_recompute,
)
from torchtitan.models.common.attention.varlen_meta import (
    flatten_varlen_batch,
    unflatten_varlen_batch,
)
from torchtitan.protocols.cp_layout import CPModuleLayout

if TYPE_CHECKING:
    from torchtitan.models.common.attention.linear.gdn import GatedDeltaNet


def apply_gdn_cp(
    module: "GatedDeltaNet",
    *,
    cp_mesh: DeviceMesh,
    mode: Literal["a2a", "fla"] = "a2a",
    save_received_qkv: bool = False,
) -> None:
    """Bind either head exchanges or native FLA context to convolution/scan."""
    from torchtitan.distributed.context_parallel import sequence_to_heads

    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",):
        raise ValueError("GDN CP requires a one-dimensional mesh with axis 'cp'")
    size, group = cp_mesh.size(), cp_mesh.get_group()
    if size == 1:
        return
    if mode == "fla":
        group_name = group.group_name
        module.qkv.convolve = partial(
            _convolve_with_history if save_received_qkv else qkv_conv1d_cp_op,
            cu_seqlens_cpu=None,
            cp_group=group_name,
        )
        module.scan = partial(
            _scan_with_saved_h0 if save_received_qkv else gdn_chunk_cp_op,
            cu_seqlens_cpu=None,
            cp_group=group_name,
        )
        return
    if module.num_k_heads % size or module.num_v_heads % size:
        raise ValueError(
            f"GDN a2a requires key/value head counts divisible by CP={size}; "
            f"got {module.num_k_heads} key heads and {module.num_v_heads} value heads"
        )
    rank = cp_mesh.get_local_rank()
    convolve, scan = module.qkv.convolve, module.scan

    def cp_convolve(
        qkv,
        weight,
        num_heads,
        num_v_heads,
        head_dim,
        head_v_dim,
        cu_seqlens,
        normalize_qk,
        eps,
        cu_seqlens_cpu=None,
    ):
        qkv = sequence_to_heads(qkv, group=group)
        # FLA packs Q, K and the associated value heads per key head. Each
        # contiguous channel shard therefore contains complete head groups.
        width = qkv.shape[-1]
        return convolve(
            qkv,
            weight.narrow(0, rank * width, width),
            num_heads // size,
            num_v_heads // size,
            head_dim,
            head_v_dim,
            cu_seqlens,
            normalize_qk,
            eps,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )

    def cp_scan(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, cu_seqlens_cpu=None):
        g = sequence_to_heads(g, group=group)
        beta = sequence_to_heads(beta, group=group)
        num_heads = v.shape[2]
        start = rank * num_heads
        output = scan(
            q,
            k,
            v,
            g,
            beta,
            A_log.narrow(0, start, num_heads),
            dt_bias.narrow(0, start, num_heads),
            cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )
        return sequence_to_heads(output, group=group, scatter_dim=1, gather_dim=2)

    module.qkv.convolve = cp_convolve
    module.scan = cp_scan
    module.qkv._cp_activation_layout = CPModuleLayout(
        outputs={index: Shard(2) for index in range(3)}
    )


def _build_cp_context(cu_seqlens, cu_seqlens_cpu, *, cp_group, reference):
    """Require global boundaries for equally sized, contiguous local segments."""
    group = _resolve_process_group(cp_group)
    host_offsets = (
        cu_seqlens.to(device="cpu", dtype=torch.int64)
        if cu_seqlens_cpu is None
        else cu_seqlens_cpu
    )
    num_global_tokens = int(host_offsets[-1])
    num_local_tokens = reference.shape[0] * reference.shape[1]
    if num_local_tokens < 1 or num_global_tokens != num_local_tokens * group.size():
        raise ValueError(
            "Native GDN CP global boundaries must cover equal contiguous local segments"
        )
    from fla.ops.cp import build_cp_context

    return build_cp_context(cu_seqlens, group, cu_seqlens_cpu=host_offsets)


@torch.library.custom_op("torchtitan::gdn_conv_history", mutates_args=())
def _gdn_conv_history(tail: torch.Tensor, cp_group: str) -> torch.Tensor:
    from fla.ops.cp import conv_cp_send_recv_fwd

    return conv_cp_send_recv_fwd(tail.contiguous(), _resolve_process_group(cp_group))


@_gdn_conv_history.register_fake
def _(tail, cp_group):
    return torch.empty_like(tail, memory_format=torch.contiguous_format)


def _convolve_with_history(qkv, weight, *args, cp_group, **kwargs):
    width = weight.shape[-1] - 1
    # The convolution VJP sends the tail's gradient back to its owning rank.
    tokens = qkv.detach().flatten(0, 1)
    if width > tokens.size(0):
        raise ValueError("GDN CP convolution history exceeds the local shard length")
    tail = tokens.narrow(0, tokens.size(0) - width, width)
    history = _gdn_conv_history(tail, cp_group) if width else tail
    return qkv_conv1d_cp_op(
        qkv, weight, *args, cp_group=cp_group, history=history, **kwargs
    )


def _cp_conv_kernel(
    qkv,
    weight,
    num_heads,
    num_v_heads,
    head_dim,
    head_v_dim,
    cu_seqlens,
    normalize_qk,
    eps,
    cu_seqlens_cpu,
    cp_group,
    history,
):
    context = _build_cp_context(
        cu_seqlens, cu_seqlens_cpu, cp_group=cp_group, reference=qkv
    )
    from fla.ops.common.fused_conv_qkv import fused_qkv_conv1d_unpack

    leaves = [qkv, weight]
    if history is not None:
        cu_seqlens, cu_seqlens_cpu = context.cu_seqlens, context.cu_seqlens_cpu
        if not context.is_first_rank and history.size(0):
            # Only the first local document can continue from the previous rank.
            state = qkv.new_zeros(
                (cu_seqlens.numel() - 1, qkv.shape[-1], weight.shape[-1])
            )
            valid = min(history.size(0), context.pre_num_conv_tokens)
            if valid:
                state[0, :, -valid:] = history[-valid:].T
            leaves.append(state)

    def convolve(x, w, initial_state=None):
        return fused_qkv_conv1d_unpack(
            x,
            w,
            num_heads=num_heads,
            num_v_heads=num_v_heads,
            head_dim=head_dim,
            head_v_dim=head_v_dim,
            cp_context=context if history is None else None,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            normalize_qk=normalize_qk,
            eps=eps,
        )

    return convolve, leaves, context


@torch.library.custom_op("torchtitan::qkv_conv1d_cp", mutates_args=())
def qkv_conv1d_cp_op(
    qkv: torch.Tensor,
    weight: torch.Tensor,
    num_heads: int,
    num_v_heads: int,
    head_dim: int,
    head_v_dim: int,
    cu_seqlens: torch.Tensor | None,
    normalize_qk: bool,
    eps: float,
    cu_seqlens_cpu: torch.Tensor | None,
    cp_group: str,
    history: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run FLA CP convolution and preserve the caller's local batch layout."""
    batch_size, seq_len = qkv.shape[:2]
    needs_flatten = cu_seqlens is not None and batch_size > 1
    if needs_flatten:
        qkv = flatten_varlen_batch(qkv)
    convolve, leaves, _ = _cp_conv_kernel(
        qkv,
        weight,
        num_heads,
        num_v_heads,
        head_dim,
        head_v_dim,
        cu_seqlens,
        normalize_qk,
        eps,
        cu_seqlens_cpu,
        cp_group,
        history,
    )
    outputs = convolve(*leaves)
    if needs_flatten:
        outputs = tuple(unflatten_varlen_batch(t, batch_size, seq_len) for t in outputs)
    return tuple(t.contiguous() for t in outputs)


@qkv_conv1d_cp_op.register_fake
def _(
    qkv,
    weight,
    num_heads,
    num_v_heads,
    head_dim,
    head_v_dim,
    cu_seqlens,
    normalize_qk,
    eps,
    cu_seqlens_cpu,
    cp_group,
    history=None,
):
    batch_size, seq_len = qkv.shape[:2]
    return (
        qkv.new_empty(batch_size, seq_len, num_heads, head_dim),
        qkv.new_empty(batch_size, seq_len, num_heads, head_dim),
        qkv.new_empty(batch_size, seq_len, num_v_heads, head_v_dim),
    )


def _qkv_conv_cp_setup(ctx, inputs, output):
    qkv, weight, *args, history = inputs
    ctx.save_for_backward(qkv, weight, history)
    ctx.fwd_args = args
    ctx.needs_flatten = qkv.shape[0] > 1 and inputs[6] is not None


@torch.library.custom_op("torchtitan::qkv_conv1d_cp_vjp", mutates_args=())
def _qkv_conv_cp_vjp(
    qkv: torch.Tensor,
    weight: torch.Tensor,
    history: torch.Tensor | None,
    grads: list[torch.Tensor],
    num_heads: int,
    num_v_heads: int,
    head_dim: int,
    head_v_dim: int,
    cu_seqlens: torch.Tensor | None,
    normalize_qk: bool,
    eps: float,
    cu_seqlens_cpu: torch.Tensor | None,
    cp_group: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    convolve, leaves, context = _cp_conv_kernel(
        qkv,
        weight,
        num_heads,
        num_v_heads,
        head_dim,
        head_v_dim,
        cu_seqlens,
        normalize_qk,
        eps,
        cu_seqlens_cpu,
        cp_group,
        history,
    )
    dx, dw, *dstate = vjp_via_recompute(convolve, leaves, grads)
    if history is not None and history.size(0):
        from fla.modules.conv.cp.ops import CausalConv1dFunctionCP

        # The local FLA invocation returned the gradient of the explicit state.
        # Every rank participates, including ranks starting a fresh document.
        CausalConv1dFunctionCP._correct_dx_for_cp(
            dx,
            dstate[0] if dstate else None,
            weight.shape[-1],
            context.group,
            context.is_first_rank,
            context.pre_num_conv_tokens,
        )
    return dx, dw


@_qkv_conv_cp_vjp.register_fake
def _(qkv, weight, *args):
    return torch.empty_like(qkv), torch.empty_like(weight)


def _qkv_conv_cp_backward(ctx, grad_q, grad_k, grad_v):
    qkv, weight, history = ctx.saved_tensors
    original_shape = qkv.shape
    # Keep layout operations outside the opaque VJP's below-autograd dispatch.
    if ctx.needs_flatten:
        qkv = flatten_varlen_batch(qkv)
        grad_q, grad_k, grad_v = (
            flatten_varlen_batch(t) for t in (grad_q, grad_k, grad_v)
        )
    d_qkv, d_weight = _qkv_conv_cp_vjp(
        qkv, weight, history, [grad_q, grad_k, grad_v], *ctx.fwd_args
    )
    if ctx.needs_flatten:
        d_qkv = d_qkv.reshape(original_shape)
    return d_qkv, d_weight, *(None,) * (len(ctx.fwd_args) + 1)


qkv_conv1d_cp_op.register_autograd(
    _qkv_conv_cp_backward, setup_context=_qkv_conv_cp_setup
)


def _gdn_chunk_cp(
    q, k, v, g, beta, A_log, dt_bias, cu_seqlens, cu_seqlens_cpu, cp_group
):
    context = _build_cp_context(
        cu_seqlens, cu_seqlens_cpu, cp_group=cp_group, reference=v
    )
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    output, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        cp_context=context,
    )
    return output


@torch.library.custom_op("torchtitan::gdn_chunk_cp", mutates_args=())
def gdn_chunk_cp_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    cp_group: str,
) -> torch.Tensor:
    """Run FLA CP recurrence with native cross-rank state propagation."""
    batch_size, seq_len = v.shape[:2]
    needs_flatten = cu_seqlens is not None and batch_size > 1
    if needs_flatten:
        q, k, v, g, beta = (flatten_varlen_batch(t) for t in (q, k, v, g, beta))
    output = _gdn_chunk_cp(
        q, k, v, g, beta, A_log, dt_bias, cu_seqlens, cu_seqlens_cpu, cp_group
    )
    if needs_flatten:
        output = unflatten_varlen_batch(output, batch_size, seq_len)
    return output.contiguous()


@gdn_chunk_cp_op.register_fake
def _(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, cu_seqlens_cpu, cp_group):
    return torch.empty_like(v)


def _gdn_chunk_cp_setup(ctx, inputs, output):
    q, k, v, g, beta, A_log, dt_bias, cu_seqlens, cu_seqlens_cpu, cp_group = inputs
    ctx.save_for_backward(q, k, v, g, beta, A_log, dt_bias)
    ctx.cu_seqlens = cu_seqlens
    ctx.cu_seqlens_cpu = cu_seqlens_cpu
    ctx.cp_group = cp_group


def _gdn_chunk_cp_recompute(static, scalars, text):
    cu_seqlens, cu_seqlens_cpu = static
    return partial(
        _gdn_chunk_cp,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        cp_group=text,
    )


register_fla_recompute("gdn_chunk_cp", _gdn_chunk_cp_recompute)


def _gdn_chunk_cp_backward(ctx, grad_o):
    # Checkpoint hooks allow saved tensors to be unpacked only once.
    saved_tensors = ctx.saved_tensors
    leaves = list(saved_tensors)
    needs_flatten = ctx.cu_seqlens is not None and leaves[0].shape[0] > 1
    if needs_flatten:
        leaves[:5] = [flatten_varlen_batch(t) for t in leaves[:5]]
        grad_o = flatten_varlen_batch(grad_o)
    grads = fla_vjp(
        "gdn_chunk_cp",
        leaves,
        [grad_o],
        [ctx.cu_seqlens, ctx.cu_seqlens_cpu],
        [],
        ctx.cp_group,
    )
    if needs_flatten:
        grads = [g.reshape_as(t) for g, t in zip(grads, saved_tensors, strict=True)]
    return (*grads, None, None, None)


gdn_chunk_cp_op.register_autograd(
    _gdn_chunk_cp_backward, setup_context=_gdn_chunk_cp_setup
)


def _scan_with_saved_h0(
    q, k, v, g, beta, A_log, dt_bias, cu_seqlens, *, cu_seqlens_cpu, cp_group
):
    batch_size, seq_len = v.shape[:2]
    inputs = [flatten_varlen_batch(t) for t in (q, k, v, g, beta)]
    output, _ = _gdn_chunk_cp_with_h0(
        [*inputs, A_log, dt_bias], cu_seqlens, cu_seqlens_cpu, cp_group
    )
    return unflatten_varlen_batch(output, batch_size, seq_len)


@torch.library.custom_op("torchtitan::gdn_chunk_cp_with_h0", mutates_args=())
def _gdn_chunk_cp_with_h0(
    inputs: list[torch.Tensor],
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
    cp_group: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    from torchtitan.models.common.attention.linear import fla_cp_scan

    context = _build_cp_context(
        cu_seqlens, cu_seqlens_cpu, cp_group=cp_group, reference=inputs[2]
    )
    return fla_cp_scan.forward(*inputs, context=context)


@_gdn_chunk_cp_with_h0.register_fake
def _(inputs, cu_seqlens, cu_seqlens_cpu, cp_group):
    q, k, v = inputs[:3]
    h0 = k.new_empty((1, v.size(2), k.size(-1), v.size(-1)), dtype=torch.float32)
    return q.new_empty(v.shape), h0


def _save_gdn_h0(ctx, inputs, output):
    tensors, cu_seqlens, cu_seqlens_cpu, cp_group = inputs
    _, h0 = output
    ctx.cp_group = cp_group
    ctx.mark_non_differentiable(h0)
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*tensors, h0, cu_seqlens, cu_seqlens_cpu)


@torch.library.custom_op("torchtitan::gdn_chunk_cp_with_h0_backward", mutates_args=())
def _gdn_chunk_cp_with_h0_backward(
    inputs: list[torch.Tensor],
    h0: torch.Tensor,
    grad_output: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
    cp_group: str,
) -> list[torch.Tensor]:
    from torchtitan.models.common.attention.linear import fla_cp_scan

    context = _build_cp_context(
        cu_seqlens, cu_seqlens_cpu, cp_group=cp_group, reference=inputs[2]
    )
    return fla_cp_scan.backward(*inputs, h0, grad_output, context=context)


@_gdn_chunk_cp_with_h0_backward.register_fake
def _(inputs, *args):
    return [t.new_empty(t.shape) for t in inputs]


def _backward_with_saved_h0(ctx, grad_output, _grad_h0):
    *inputs, h0, cu_seqlens, cu_seqlens_cpu = ctx.saved_tensors
    grads = _gdn_chunk_cp_with_h0_backward(
        inputs, h0, grad_output, cu_seqlens, cu_seqlens_cpu, ctx.cp_group
    )
    return grads, None, None, None


_gdn_chunk_cp_with_h0.register_autograd(
    _backward_with_saved_h0, setup_context=_save_gdn_h0
)
