"""Lightweight configuration for the Muon optimizer."""

import math
from typing import ClassVar, Literal

from torchtitan.config.configurable import config
from torchtitan.config.schema.components.optimizer import OptimizersContainerConfig
from torchtitan.protocols.optim import MatrixSplitOptions


@config(type="muon")
class MuonOptimizersContainerConfig(OptimizersContainerConfig):
    _owner_spec: ClassVar[str] = (
        "torchtitan.components.muon.container:MuonOptimizersContainer"
    )

    supported_names: ClassVar[tuple[str, ...]] = ("Muon",)
    name: str = "Muon"
    init_from_adam: bool = False
    """Import an Adam checkpoint once, preserving target parameter groups."""

    muon_momentum: float = 0.95
    """Muon's first-moment decay, decoupled from AdamW's beta1 (0.95 canonical)."""

    cautious_weight_decay: bool = False
    """Apply decay only where the parameter and its update agree in sign."""

    use_normuon: bool = False
    """Per-row/col second-moment normalization of the orthogonalized update."""

    normuon_row_only: bool = False
    """Force per-row NorMuon statistics instead of choosing rows or columns."""

    renorm_update_rms: bool = False
    """Rescale the update to a fixed RMS regardless of Newton-Schulz convergence.

    Default off. Forcing a full-magnitude step when the momentum is low-rank noise
    is the MoE failure mode: a rarely-routed expert gets a full 0.2*lr kick in a
    meaningless direction every step, which random-walks its weights outward until
    a forward overflows. Off keeps the update signal-proportional.
    """

    renorm_max_scale: float = 1.5
    """Maximum amplification when update RMS renormalization is enabled."""

    num_iters: int = 5
    """Newton-Schulz iteration count, from 5 through 8."""

    num_waves: int = 4
    """Positive routing wave count controlling communication buffer sizes."""

    head_split_grouping: str | None = None
    """``None`` disables head split; ``'adjacent'`` groups consecutive heads."""

    head_split_group_size: int = 1
    """Heads per orthogonalization block when head split is on."""

    head_split_output_projection: bool = True
    """Include ``wo``, whose heads run along columns. Separately ablatable: the
    published recommendations cover only the input-side projections."""

    split_kv_up_projection: bool = True
    """For MLA's fused ``wkv_b``, orthogonalize K and V separately, as in
    llm-foundry. Without head splitting these are two whole projections;
    with head splitting each head's K and V are independent blocks."""

    adamw_patterns: list[str] | None = None
    """Removed name-based override; declare policies on modules instead."""

    unsupported_module_policy: Literal["error", "adam"] = "error"
    """Reject uncovered parameters, or explicitly assign them to AdamW."""

    router_weight_norm_scale: float | None = None
    """Pin each MoE router gate's ``||W||_F`` after every step, in units of
    ``sqrt(num_experts)`` (1.0 == the row-normalized init norm, ``None`` = off).

    Equivalent to rescaling the gate input in the forward pass, but as a projection
    in the optimizer: nothing is added to the forward or the autograd graph, and it
    costs one scalar reduction per router per step rather than one per microbatch.
    Set only one of the two. Weight decay on the router becomes a no-op.
    Projection supports FP16, BF16 and FP32 weights. A zero gate stays zero
    until an optimizer update gives it a direction."""

    ortho_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    """Newton-Schulz body dtype. ``bfloat16`` is the production default to
    avoid fp16 subnormal flushing on GPU. Kernels accumulate in fp32.

    ``float16`` and ``float32`` are explicit numerical overrides. Changing
    the body dtype changes the numerics, so runs using different values
    are not directly comparable."""

    nonfinite_policy: Literal["raise", "warn", "zero"] = "raise"
    """What to do when an update contains non-finite entries.

    The update is always zeroed before it reaches the weights; this decides what
    happens next. ``raise`` stops the run and names the parameters, because
    training on through a numerical failure costs more than the restart does --
    especially on a run that cannot be repeated. ``zero`` is silent."""

    nonfinite_input_policy: Literal["inherit", "repair", "error"] = "inherit"
    """By default, follow nonfinite_policy: raise before updating, warn and
    sanitize, or silently sanitize. ``repair`` explicitly substitutes bad
    gradients with repaired first moments and reports repairs; ``error``
    rejects nonfinite inputs before updating regardless of output policy."""

    nonfinite_check_every: int = 1
    """Steps between tripwire checks. Each check is one collective and one host
    sync for the whole optimizer, not per parameter. ``0`` checks only when
    diagnostics flush."""

    diag_log_every: int = 0
    """Log per-parameter update RMS and orthogonality ratio every N steps (0 = off)."""

    diag_first_n: int = 0
    """Also log for the first N steps, so an early failure is captured."""

    diag_max_logs: int = 200
    """Cap on the number of diagnostic flushes over a run."""

    wire_dtype: Literal["float32", "bfloat16"] = "bfloat16"
    """Dtype for momentum and update pieces on the all-to-all wire.

    ``bfloat16`` halves the dominant Muon traffic. Use ``float32`` for bitwise
    comparisons against the unrouted FP32 reference; BF16 communication introduces
    rounding and requires convergence validation for a new training setup."""

    def __post_init__(self) -> None:
        if (
            type(self.muon_momentum) not in (int, float)
            or not math.isfinite(self.muon_momentum)
            or not 0 <= self.muon_momentum < 1
        ):
            raise ValueError("muon_momentum must be finite and in [0, 1)")
        if type(self.num_waves) is not int or self.num_waves < 1:
            raise ValueError("num_waves must be a positive integer")
        if type(self.num_iters) is not int or not 5 <= self.num_iters <= 8:
            raise ValueError("num_iters must be an integer between 5 and 8 inclusive")
        if (
            type(self.renorm_max_scale) not in (int, float)
            or not math.isfinite(self.renorm_max_scale)
            or self.renorm_max_scale < 1
        ):
            raise ValueError("renorm_max_scale must be finite and at least 1")
        if self.ortho_dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError("ortho_dtype must be 'bfloat16', 'float16', or 'float32'")
        if self.adamw_patterns is not None:
            raise ValueError(
                "adamw_patterns is no longer supported; use IOptimSpecProvider policies"
            )
        if self.nonfinite_input_policy not in ("inherit", "repair", "error"):
            raise ValueError(
                "nonfinite_input_policy must be 'inherit', 'repair' or 'error'"
            )
        if self.nonfinite_policy not in ("raise", "warn", "zero"):
            raise ValueError("nonfinite_policy must be 'raise', 'warn', or 'zero'")
        for name in (
            "nonfinite_check_every",
            "diag_log_every",
            "diag_first_n",
            "diag_max_logs",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "use_normuon",
            "normuon_row_only",
            "renorm_update_rms",
            "cautious_weight_decay",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.router_weight_norm_scale is not None and (
            type(self.router_weight_norm_scale) not in (int, float)
            or not math.isfinite(self.router_weight_norm_scale)
            or self.router_weight_norm_scale <= 0
        ):
            raise ValueError("router_weight_norm_scale must be finite and positive")
        if self.unsupported_module_policy not in ("error", "adam"):
            raise ValueError("unsupported_module_policy must be 'error' or 'adam'")
        MatrixSplitOptions(
            head_split_grouping=self.head_split_grouping,
            head_split_group_size=self.head_split_group_size,
            head_split_output_projection=self.head_split_output_projection,
            split_kv_up_projection=self.split_kv_up_projection,
        )
        # Checked before the parent, whose message is about Adam/AdamW and would
        # be confusing here.
        if self.implementation == "fused_opt_states_bf16":
            raise ValueError(
                "implementation='fused_opt_states_bf16' is not supported with Muon; "
                "it targets the fused Adam CUDA kernel."
            )
        if self.wire_dtype not in ("float32", "bfloat16"):
            raise ValueError(
                f"wire_dtype must be 'float32' or 'bfloat16', got {self.wire_dtype!r}"
            )
        # slots=True breaks super(); call the parent explicitly.
        if type(self.init_from_adam) is not bool:
            raise ValueError("init_from_adam must be a boolean")
        OptimizersContainerConfig.__post_init__(self)
