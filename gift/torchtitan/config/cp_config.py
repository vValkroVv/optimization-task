# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass
from typing import Literal

AttentionCPMode = Literal["sequence", "a2a", "a2a_ag"]


@dataclass(kw_only=True, slots=True)
class CPConfig:
    """Context-parallel input layout and per-component algorithms."""

    degree: int = 1
    """Context parallelism degree. 1 means disabled."""

    load_balancer: Literal["headtail", "ptrr"] | None = None
    """Contiguous shards by default. HeadTail is for SDPA and PTRR for FlexAttention."""

    sdpa_rotate_method: Literal["allgather", "alltoall"] = "allgather"
    """KV exchange algorithm for sequence-mode SDPA."""

    attention_mode: AttentionCPMode = "sequence"
    """Default for softmax attention: sequence dispatcher, Ulysses, or MLA latent gather."""

    gdn_mode: Literal["fla", "a2a"] = "fla"
    """Native FLA state exchange or head exchange for GDN."""

    mtp_mode: Literal["extra_tokens", "p2p"] = "extra_tokens"
    """MTP lookahead via token lookup or deferred embedding and gradient exchange."""

    save_gdn_received_qkv: bool = False
    """Save received convolution QKV and the compact scan initial state for GDN backward."""

    def __post_init__(self) -> None:
        if type(self.degree) is not int or self.degree < 1:
            raise ValueError("context_parallel.degree must be a positive integer")
        if self.load_balancer not in (None, "headtail", "ptrr"):
            raise ValueError(
                "context_parallel.load_balancer must be 'headtail', 'ptrr' or null"
            )
        if self.attention_mode not in ("sequence", "a2a", "a2a_ag"):
            raise ValueError(
                "context_parallel.attention_mode must be 'sequence', 'a2a' or 'a2a_ag'"
            )
        if self.gdn_mode not in ("fla", "a2a"):
            raise ValueError("context_parallel.gdn_mode must be 'fla' or 'a2a'")
        if self.save_gdn_received_qkv and (self.degree == 1 or self.gdn_mode != "fla"):
            raise ValueError("save_gdn_received_qkv requires CP > 1 and gdn_mode='fla'")
        if self.mtp_mode not in ("extra_tokens", "p2p"):
            raise ValueError(
                "context_parallel.mtp_mode must be 'extra_tokens' or 'p2p'"
            )
        if self.sdpa_rotate_method not in ("allgather", "alltoall"):
            raise ValueError(
                "context_parallel.sdpa_rotate_method must be 'allgather' or 'alltoall'"
            )
        if (
            self.degree > 1
            and self.attention_mode in ("a2a", "a2a_ag")
            and self.load_balancer is not None
        ):
            raise ValueError("a2a CP requires context_parallel.load_balancer=null")
