"""MTP embedding P2P exchanges with waits deferred across the local decoder trunk."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from torchtitan.protocols.mtp import MTPBatch


class _P2PExchange:
    """Own one forward's buffers and the matching reverse gradient exchange."""

    def __init__(self, local: torch.Tensor, cp_mesh, lookahead: MTPBatch):
        self.group = cp_mesh.get_group()
        self.shape = local.shape
        self.num_p2p_tokens = (
            lookahead.positions.shape[1] - lookahead.non_mtp_seq_length
        )
        self.requires_grad = local.requires_grad
        if lookahead.p2p_sends is None or lookahead.p2p_receives is None:
            raise ValueError("Prepare the P2P transfer plan before embedding forward.")
        self.send_transfers = lookahead.p2p_sends
        self.receive_transfers = lookahead.p2p_receives
        self.forward_buffer = None
        self.forward_sends = []
        self.forward_work = []
        self.backward_receives = []
        self.backward_sends = []
        self.backward_work = []

    def _op(self, operation, tensor, peer):
        return dist.P2POp(
            operation,
            tensor,
            dist.get_global_rank(self.group, peer),
            group=self.group,
        )

    def start_forward(self, local):
        # Unreceived slots cross a document or the end of the sequence.
        self.forward_buffer = local.new_zeros(
            (self.shape[0], self.num_p2p_tokens, *self.shape[2:])
        )
        ops = []
        for transfer in self.send_transfers:
            buffer = (
                local[transfer.batch_index, : transfer.num_tokens].detach().contiguous()
            )
            self.forward_sends.append(buffer)
            ops.append(self._op(dist.isend, buffer, transfer.peer))
        for transfer in self.receive_transfers:
            start = transfer.mtp_offset
            buffer = self.forward_buffer[
                transfer.batch_index, start : start + transfer.num_tokens
            ]
            ops.append(self._op(dist.irecv, buffer, transfer.peer))
        self.forward_work = dist.batch_isend_irecv(ops) if ops else []

    def wait_forward(self):
        for work in self.forward_work:
            work.wait()
        assert self.forward_buffer is not None
        result = self.forward_buffer
        self.forward_buffer = None
        self.forward_work.clear()
        self.forward_sends.clear()
        return result

    def start_backward(self, grad_p2p, reference):
        ops = []
        for transfer in self.receive_transfers:
            buffer = (
                grad_p2p[
                    transfer.batch_index,
                    transfer.mtp_offset : transfer.mtp_offset + transfer.num_tokens,
                ].contiguous()
                if grad_p2p is not None
                else reference.new_zeros((transfer.num_tokens, *self.shape[2:]))
            )
            self.backward_sends.append(buffer)
            ops.append(self._op(dist.isend, buffer, transfer.peer))
        for transfer in self.send_transfers:
            buffer = reference.new_empty((transfer.num_tokens, *self.shape[2:]))
            self.backward_receives.append(buffer)
            ops.append(self._op(dist.irecv, buffer, transfer.peer))
        self.backward_work = dist.batch_isend_irecv(ops) if ops else []

    def wait_backward(self, grad_base, reference):
        for work in self.backward_work:
            work.wait()
        result = grad_base
        if result is None:
            result = reference.new_zeros(self.shape)
        elif self.backward_receives:
            # Incoming contributions modify the prefix; otherwise reuse the gradient.
            result = result.clone()
        accumulator = result
        prefix_length = 0
        transfers = self.send_transfers
        # Every incoming contribution starts at token zero of its row.
        if (
            len(self.backward_receives) > 1
            and result.dtype in (torch.float16, torch.bfloat16)
            and len({transfer.batch_index for transfer in transfers}) < len(transfers)
        ):
            prefix_length = max(transfer.num_tokens for transfer in transfers)
            accumulator = result[:, :prefix_length].float()
        for transfer, buffer in zip(transfers, self.backward_receives, strict=True):
            accumulator[transfer.batch_index, : transfer.num_tokens].add_(buffer)
        if prefix_length:
            result[:, :prefix_length].copy_(accumulator)
        self.backward_work.clear()
        self.backward_receives.clear()
        self.backward_sends.clear()
        return result


class _StartP2P(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local, exchange):
        ctx.exchange = exchange
        ctx.set_materialize_grads(False)
        ticket = local.new_zeros(())
        ctx.save_for_backward(ticket)
        exchange.start_forward(local)
        return local, ticket

    @staticmethod
    def backward(ctx, grad_base, grad_ticket):
        # Both the trunk and MTP's local embedding branch have completed here.
        (ticket,) = ctx.saved_tensors
        return ctx.exchange.wait_backward(grad_base, ticket), None


class _FinishP2P(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, ticket, exchange):
        ctx.exchange = exchange
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(ticket)
        return hidden_states, exchange.wait_forward()

    @staticmethod
    def backward(ctx, grad_hidden, grad_p2p):
        (ticket,) = ctx.saved_tensors
        # The hidden-state edge starts trunk backward only after this launch.
        if ctx.exchange.requires_grad:
            ctx.exchange.start_backward(grad_p2p, ticket)
        return grad_hidden, None, None


@dataclass
class PendingSequenceP2P:
    """State of the embedding exchange for one forward pass."""

    ticket: torch.Tensor
    exchange: _P2PExchange


def start_sequence_p2p(
    embeddings: torch.Tensor, lookahead: MTPBatch, *, cp_mesh: DeviceMesh
) -> tuple[torch.Tensor, PendingSequenceP2P]:
    """Launch prefix transfers from local embeddings; return the trunk input."""
    if embeddings.ndim < 3:
        raise ValueError("Embedding P2P requires shape [B, S, ...].")
    if cp_mesh.ndim != 1 or cp_mesh.mesh_dim_names != ("cp",):
        raise ValueError("Embedding P2P requires the one-dimensional named CP mesh.")
    if (
        lookahead.positions.ndim != 2
        or lookahead.positions.shape[1] <= lookahead.non_mtp_seq_length
    ):
        raise ValueError("Embedding P2P requires valid P2P lookahead metadata.")
    if embeddings.shape[:2] != (
        lookahead.positions.shape[0],
        lookahead.non_mtp_seq_length,
    ):
        raise ValueError("Embedding P2P must start from an unextended CP shard.")
    exchange = _P2PExchange(embeddings, cp_mesh, lookahead)
    base, ticket = _StartP2P.apply(embeddings, exchange)
    return base, PendingSequenceP2P(ticket, exchange)


def finish_sequence_p2p(
    hidden_states: torch.Tensor, pending: PendingSequenceP2P
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wait after the trunk and return the hidden states and received embeddings."""
    return _FinishP2P.apply(hidden_states, pending.ticket, pending.exchange)
