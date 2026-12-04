"""Preserve training-time muP forward reparameterizations during export."""

from collections.abc import Mapping
from functools import wraps
import math
import re


def _get(config, key, default=None):
    if config is None:
        return default
    return (
        config.get(key, default)
        if isinstance(config, Mapping)
        else getattr(config, key, default)
    )


class MuPNormExport:
    """Fold representable muP scales into tensors and finalize export config."""

    _KNOWN_NORM = re.compile(
        r"^model\.(?:norm|layers\.\d+\.(?:input_layernorm|post_attention_layernorm|"
        r"post_self_attn_layernorm|post_feedforward_layernorm|enorm|hnorm|"
        r"shared_head\.norm|self_attn\.(?:q_a_layernorm|kv_a_layernorm)))$"
    )
    _NORM_SUFFIXES = (
        ".weight",
        ".gate_up_projection.weight",
        ".gate_down_projection.weight",
    )
    _POST_NORM = re.compile(
        r"^model\.layers\.(\d+)\.(post_self_attn_layernorm|post_feedforward_layernorm)$"
    )
    _GDN_OUTPUT = re.compile(
        r"^model\.layers\.(\d+)\.(?:self_attn|linear_attn)\.out_proj\.(weight|bias)$"
    )

    def __init__(self, config=None):
        self.embed_scale = float(_get(config, "embed_scale", 1.0))
        self.alpha_output = float(_get(config, "alpha_output", 1.0))
        self.branch_multiplier = float(_get(config, "branch_multiplier", 1.0))
        self.linear_attn_output_mult = float(
            _get(config, "linear_attn_output_mult", 1.0)
        )
        self.gain = float(_get(config, "gated_norm_gain_mult", 1.0))
        self.down = float(_get(config, "gated_norm_gate_down_mult", 1.0))
        self.norm_type = _get(config, "norm_type")
        self.num_layers = int(_get(config, "num_hidden_layers", 0))
        self.mtp_block_type = _get(config, "mtp_block_type")
        if self.mtp_block_type is None:
            sparse = _get(config, "nextn_is_sparse")
            if sparse is not None:
                self.mtp_block_type = "moe" if sparse else "dense"
        self._branch_active = self.branch_multiplier != 1.0
        self._linear_active = self.linear_attn_output_mult != 1.0
        factors = {
            "embed_scale": self.embed_scale,
            "alpha_output": self.alpha_output,
            "branch_multiplier": self.branch_multiplier,
            "linear_attn_output_mult": self.linear_attn_output_mult,
            "gated_norm_gain_mult": self.gain,
            "gated_norm_gate_down_mult": self.down,
        }
        invalid = [name for name, value in factors.items() if not math.isfinite(value)]
        if invalid:
            raise ValueError(f"muP export factors must be finite; invalid: {invalid}")
        if self.gain <= 0 or self.down <= 0:
            raise ValueError("muP GatedNorm export factors must be positive.")
        if self._branch_active:
            if self.branch_multiplier <= 0:
                raise ValueError("Folded branch_multiplier must be positive.")
            if _get(config, "layernorm_type") not in ("pre_post", "post"):
                raise ValueError("Folding branch_multiplier requires post norms (pre_post or post).")
            if self.num_layers <= 0:
                raise ValueError("Folding branch_multiplier requires num_hidden_layers.")
            post_norm = _get(config, "post_norm_type") or self.norm_type
            if post_norm != self.norm_type or post_norm not in ("GatedNorm", "ZeroCenteredGatedNorm"):
                raise ValueError("Folding branch_multiplier supports uniform GatedNorm or ZeroCenteredGatedNorm post norms.")
        if self._linear_active and _get(config, "linear_attention_type") != "Qwen3NextGatedDeltaNet":
            raise ValueError("Folding linear_attn_output_mult is supported only for Qwen3NextGatedDeltaNet.")
        self._norm_active = self.gain != 1.0 or self.down != 1.0
        if self._norm_active and _get(config, "norm_type") not in (
            "GatedNorm",
            "ZeroCenteredGatedNorm",
        ):
            raise ValueError(
                "Non-unit muP GatedNorm factors require a supported GatedNorm norm_type."
            )
        self._tensor_active = (
            self.embed_scale != 1.0 or self.alpha_output != 1.0 or self._norm_active
            or self._branch_active or self._linear_active
        )

    def _post_norm_branch_scale(self, prefix):
        match = self._POST_NORM.fullmatch(prefix)
        if not self._branch_active or match is None:
            return 1.0
        if int(match[1]) < self.num_layers:
            return self.branch_multiplier
        # Dense MTP uses LlamaDecoderLayer, which has no branch multiplier.
        # Sparse MTP uses LlamaMixDecoderLayer and does apply it.
        if self.mtp_block_type not in ("dense", "moe"):
            raise ValueError("Folding MTP post norms requires mtp_block_type or nextn_is_sparse.")
        return self.branch_multiplier if self.mtp_block_type == "moe" else 1.0

    def apply(self, tensors):
        if not self._tensor_active:
            return tensors
        result = dict(tensors)
        if self.embed_scale != 1.0:
            for key, tensor in tensors.items():
                if key.endswith("embed_tokens.weight"):
                    result[key] = tensor * self.embed_scale
        if self.alpha_output != 1.0:
            for key, tensor in tensors.items():
                if (
                    key == "lm_head.weight"
                    or key.endswith(".lm_head.weight")
                    or key.endswith(".shared_head.head.weight")
                ):
                    result[key] = tensor * self.alpha_output
        if self._linear_active:
            for key, tensor in tensors.items():
                # MLA keeps o_proj; mapped GDN projections use out_proj.
                # This includes linear-attention MTP and distillation modules.
                if self._GDN_OUTPUT.fullmatch(key):
                    result[key] = tensor * self.linear_attn_output_mult
        if self._norm_active or self._branch_active:
            prefixes = set()
            for key in tensors:
                for suffix in self._NORM_SUFFIXES[1:]:
                    if key.endswith(suffix):
                        prefixes.add(key[: -len(suffix)])
                if key.endswith(".weight") and self._KNOWN_NORM.fullmatch(key[:-7]):
                    prefixes.add(key[:-7])
            for prefix in sorted(prefixes):
                branch = self._post_norm_branch_scale(prefix)
                if not self._norm_active and branch == 1.0:
                    continue
                names = [prefix + suffix for suffix in self._NORM_SUFFIXES]
                missing = [key for key in names if key not in tensors]
                if missing:
                    raise ValueError(
                        f"Incomplete GatedNorm export group {prefix}: missing {missing}. "
                        "Keep its tensors in one mapper chunk."
                    )
                gain, up, down = (tensors[key] for key in names)
                if not (
                    gain.ndim == 1
                    and up.ndim == 2
                    and down.ndim == 2
                    and up.shape[1] == gain.shape[0]
                    and tuple(down.shape) == (gain.shape[0], up.shape[0])
                ):
                    raise ValueError(
                        f"Incompatible GatedNorm tensor shapes for {prefix}."
                    )
                if branch != 1.0:
                    # The gate MLP reads the normalized, gain-scaled activation.
                    # Compensate its first matrix so scaling the norm output
                    # leaves the nonlinear gate unchanged. Work in FP32 before
                    # rounding back to the source dtype.
                    folded_gain = gain.float() * self.gain
                    if self.norm_type == "ZeroCenteredGatedNorm":
                        folded_gain = branch * (1.0 + folded_gain) - 1.0
                    else:
                        folded_gain = branch * folded_gain
                    result[names[0]] = folded_gain.to(gain.dtype)
                    result[names[1]] = (up.float() / branch).to(up.dtype)
                else:
                    result[names[0]] = gain * self.gain
                result[names[2]] = down * self.down
        return result

    def finish_config(self, config):
        if not self._tensor_active:
            return config
        updates = {
            "embed_scale": 1.0,
            "alpha_output": 1.0,
            "gated_norm_gain_mult": 1.0,
            "gated_norm_gate_down_mult": 1.0,
            "branch_multiplier": 1.0,
            "linear_attn_output_mult": 1.0,
            "mup_norm_export": {
                "version": 1,
                "folded_gain_mult": self.gain,
                "folded_gate_down_mult": self.down,
            },
            "mup_export": {
                "version": 2,
                "folded_embed_scale": self.embed_scale,
                "folded_alpha_output": self.alpha_output,
                "folded_gated_norm_gain_mult": self.gain,
                "folded_gated_norm_gate_down_mult": self.down,
                "folded_branch_multiplier": self.branch_multiplier,
                "folded_linear_attn_output_mult": self.linear_attn_output_mult,
            },
        }
        for key, value in updates.items():
            if isinstance(config, dict):
                config[key] = value
            else:
                setattr(config, key, value)
        return config


def mup_export_config(build_config):
    @wraps(build_config)
    def wrapped(self, ckpt_cfg, args):
        transform = MuPNormExport(ckpt_cfg)
        return transform.finish_config(build_config(self, ckpt_cfg, args))

    return wrapped
