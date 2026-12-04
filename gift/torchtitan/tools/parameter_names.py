"""Stable logical parameter names across transparent framework wrappers."""

_WRAPPER_FQN_PARTS = frozenset(
    {"_checkpoint_wrapped_module", "_fsdp_wrapped_module", "_orig_mod"}
)


def canonical_fqn(name: str) -> str:
    """Return a stable user-facing FQN by stripping framework wrapper segments."""
    return ".".join(
        part for part in name.split(".") if part and part not in _WRAPPER_FQN_PARTS
    )
