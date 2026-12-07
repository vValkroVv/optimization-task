from typing import TYPE_CHECKING, ClassVar

from torchtitan.config.configurable import config, Derived, type_name_of
from torchtitan.config.schema.models.common.attention.const import (
    AttentionMaskKind,
    MaskType,
)
from torchtitan.config.schema.protocols.module import ModuleConfig
from torchtitan.config.validation import Issue, issue_for_field

if TYPE_CHECKING:
    from torchtitan.config.cp_config import CPConfig
    from torchtitan.config.schema.models.common.embeddings.rope.rope import RoPEConfig


@config(family="attention")
class BaseAttentionConfig(ModuleConfig):
    supports_context_parallel: ClassVar[bool] = False
    """Whether the runtime's Context Parallel wraps this attention."""

    mask_type: Derived[MaskType] = None

    def validate_context_parallel(self, cp: "CPConfig", *, path: str) -> list[Issue]:
        """Check this layer's adapter for the decoder's CP token layout."""
        if self.supports_context_parallel:
            return []
        name = type_name_of(type(self)) or type(self).__name__
        return [
            Issue(
                path="parallelism.context_parallel.degree",
                message=f"Context Parallel does not support {name!r}.",
            )
        ]

    def _validate_cp_head_exchange(
        self, cp: "CPConfig", *, path: str, head_fields: tuple[str, ...]
    ) -> list[Issue]:
        issues = []
        for key in head_fields:
            heads = getattr(self, key)
            if heads is not None and heads % cp.degree:
                issues.append(
                    issue_for_field(
                        self,
                        key=key,
                        path=f"{path}.{key}",
                        message=f"{heads} must be divisible by context_parallel.degree {cp.degree} for a2a CP",
                    )
                )
        return issues

    def fwd_flops_per_token(self, seq_len: int) -> int:
        """Forward matmul FLOPs per token (projections + attention core).

        Raises rather than returning 0 so an unaccounted variant cannot
        silently under-report MFU.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement fwd_flops_per_token; "
            "implement it to enable analytical FLOP/MFU accounting."
        )

    def accept_rope(self, rope: "RoPEConfig") -> None:
        """Take what this family needs from the decoder's RoPE.

        Check what ``forward`` depends on, fill only what cannot be read at
        runtime. Non-rotating families override with an empty body.
        """
        raise NotImplementedError(
            f"{type(self).__qualname__} does not declare accept_rope; every "
            "attention family must say what it takes from the decoder's RoPE, "
            "or override with an empty body to declare that it does not rotate."
        )

    @property
    def attention_mask_kind(self) -> AttentionMaskKind:
        """How ``mask_type`` must be represented: a flex ``BlockMask``,
        varlen ``cu_seqlens``, or nothing at all."""
        raise NotImplementedError(
            f"{type(self).__name__} does not declare attention_mask_kind; "
            "every attention family must report one so the decoder knows "
            "which mask object to build."
        )
