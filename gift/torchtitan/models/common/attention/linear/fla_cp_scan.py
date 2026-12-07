"""Native FLA scan kernels for the TorchTitan path that retains the CP initial state."""

from fla.ops.gated_delta_rule.chunk import (
    chunk_gated_delta_rule_bwd,
    chunk_gated_delta_rule_fwd,
)
from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
from fla.ops.gated_delta_rule.gate import gdn_gate_chunk_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import input_guard


def _chunks(context):
    # Match chunk_gated_delta_rule's default and use this rank's document offsets.
    chunk_size = 64
    return dict(
        cu_seqlens=context.cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=prepare_chunk_indices(
            context.cu_seqlens, chunk_size, cu_seqlens_cpu=context.cu_seqlens_cpu
        ),
    )


@input_guard
def forward(q, k, v, g, beta, A_log, dt_bias, *, context):
    _, output, _, _, h0, _ = chunk_gated_delta_rule_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=k.size(-1) ** -0.5,
        initial_state=None,
        output_final_state=False,
        cp_context=context,
        use_gate_in_kernel=True,
        A_log=A_log,
        dt_bias=dt_bias,
        **_chunks(context),
    )
    return output.to(q.dtype), h0


@input_guard
def backward(q, k, v, g, beta, A_log, dt_bias, h0, grad_output, *, context):
    chunks = _chunks(context)
    # Recompute the local gate and WY matrix. FLA expands h0 and exchanges dhm.
    log_gate = gdn_gate_chunk_cumsum(g, A_log, scale=RCP_LN2, dt_bias=dt_bias, **chunks)
    A = chunk_gated_delta_rule_fwd_intra(k, v, g=log_gate, beta=beta, **chunks)[2]
    dq, dk, dv, db, dg, _, dA_log, ddt_bias = chunk_gated_delta_rule_bwd(
        q=q,
        k=k,
        v=v,
        g=log_gate,
        beta=beta,
        A=A,
        scale=k.size(-1) ** -0.5,
        initial_state=h0,
        do=grad_output,
        dht=None,
        cp_context=context,
        use_gate_in_kernel=True,
        g_input=g,
        A_log=A_log,
        dt_bias=dt_bias,
        **chunks,
    )
    return [dq.to(q), dk.to(k), dv.to(v), dg.to(g), db.to(beta), dA_log, ddt_bias]
