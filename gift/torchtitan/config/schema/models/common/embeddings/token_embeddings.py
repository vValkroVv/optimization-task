from dataclasses import field
from typing import ClassVar

from torchtitan.config.configurable import config, OwnerFilled
from torchtitan.config.errors import ConfigFieldError
from torchtitan.config.schema.protocols.module import ModuleConfig
from torchtitan.config.schema.models.common.validation import require_completed
from torchtitan.config.validation import Issue


@config
class EmbeddingConfig(ModuleConfig):
    _owner_spec: ClassVar[str] = (
        "torchtitan.models.common.embeddings.token_embeddings:Embedding"
    )
    default_init_role: ClassVar[str] = "embedding"

    # Filled by the owning model when unset.
    num_embeddings: OwnerFilled[int] = None
    embedding_dim: OwnerFilled[int] = None
    padding_idx: int | None = None
    zero_padded_inputs: bool = False
    _tokenizer_eos_id: int | None = field(
        default=None, init=False, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if type(self.zero_padded_inputs) is not bool:
            raise ValueError("Embedding.zero_padded_inputs must be a bool")
        self.normalized_padding_idx()

    def normalized_padding_idx(self) -> int | None:
        """Validate padding and normalize its index once the owner fills the size."""
        padding_idx = self.padding_idx
        if padding_idx is None:
            return None
        if type(padding_idx) is not int:
            raise ConfigFieldError(
                "padding_idx", "Embedding.padding_idx must be an integer or None"
            )
        num_embeddings = self.num_embeddings
        if type(num_embeddings) is not int:
            return None
        if not -num_embeddings <= padding_idx < num_embeddings:
            raise ConfigFieldError(
                "padding_idx",
                f"Embedding.padding_idx={padding_idx} is outside the valid range "
                f"[-{num_embeddings}, {num_embeddings - 1}]",
            )
        return padding_idx % num_embeddings

    def validate(self, ctx):
        # A complete config may have been mutated without going through _copy.
        try:
            self.normalized_padding_idx()
        except ConfigFieldError as error:
            yield Issue(path=error.field, message=str(error))

    def require_dimensions(self) -> tuple[int, int]:
        return (
            require_completed(self.num_embeddings, "Embedding.num_embeddings"),
            require_completed(self.embedding_dim, "Embedding.embedding_dim"),
        )

    def fwd_flops_per_token(self, seq_len: int) -> int:
        return 0
