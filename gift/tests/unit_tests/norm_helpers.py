"""CPU reference for tests that do not exercise native FLA kernels."""

import torch
import torch.nn.functional as F

from torchtitan.protocols.module import Module


class CPUReferenceGatedRMSNorm(Module):
    def __init__(self, config):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(config.hidden_size))
        self.eps = config.eps
        self.activation = config.activation
        self.zero_centered = config.zero_centered

    def forward(self, value, gate):
        # Formula from pinned fla/modules/fused_norm_gate.py fwd kernel.
        normalized = value.float() * torch.rsqrt(
            value.float().square().mean(-1, keepdim=True) + self.eps
        )
        weight = self.weight.float() + int(self.zero_centered)
        activation = gate.sigmoid() if self.activation == "sigmoid" else F.silu(gate)
        return (normalized * weight * activation.float()).to(value.dtype)
