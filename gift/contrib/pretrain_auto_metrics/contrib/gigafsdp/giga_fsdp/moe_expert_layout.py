"""MoE expert-weight layout conversion between the grouped-GEMM kernel
(``DeepseekGMMMoeBlock`` / ``ScMoEBlock``) and SonicMoE (``SonicGMMMoeBlock``).

Layouts (E experts, H hidden, I expert intermediate)::

    ggemm    weight1 (H, 2*I*E) == memory (E, H, 2*I), last dim [gate(I) | up(I)]
             weight2 (I*E, H)   == memory (E, I, H)
    ggemm3d  weight1 (E, 2*I, H), weight2 (E, H, I)          (use_new_expert_weight_layout)
    sonic    weight1 (H, 2*I*E) == memory (E, 2*I, H), rows interleaved [g0, u0, g1, u1, ...]
             weight2 (I*E, H)   == memory (E, H, I)

Pure permutations; Adam moments follow them. ``E`` is derived from the tensor.

Which of the three a checkpoint holds is data, not a guess: every producer writes
``expert_weight_layout`` into the model config, and ``resolve_expert_weight_layout`` reads it.
The ggemm and sonic 2D forms have identical shapes, so a config that records neither the layout
nor a layout flag is refused rather than guessed at.
"""
import logging
import typing as tp

import torch

from .common import EMA_SUFFIX

logger = logging.getLogger(__name__)

GGEMM = "ggemm"
GGEMM3D = "ggemm3d"
SONIC = "sonic"
EXPERT_WEIGHT_LAYOUTS = (GGEMM, GGEMM3D, SONIC)
# Config key every producer of expert tensors writes; the only unambiguous record of their order.
LAYOUT_KEY = "expert_weight_layout"


def _check_layout(layout: str) -> None:
    if layout not in EXPERT_WEIGHT_LAYOUTS:
        raise ValueError(f"unknown expert weight layout {layout!r}, expected one of {EXPERT_WEIGHT_LAYOUTS}")


ADAM_MOMENT_KEYS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
ELEMENTWISE_MOMENT_KEYS = ADAM_MOMENT_KEYS + ("muon_ea",)
PASSTHROUGH_OPTIMIZER_KEYS = ("muon_eas",)


class AmbiguousExpertLayoutError(ValueError):
    """The stored layout cannot be read off the config, and guessing it would corrupt the weights."""


def layout_family(layout: str) -> str:
    """Kernel family of a layout name: both grouped-GEMM layouts are ``"ggemm"``."""
    _check_layout(layout)
    return SONIC if layout == SONIC else GGEMM


def declared_expert_weight_layout(content: tp.Any) -> tp.Optional[str]:
    """The layout recorded by whoever wrote the tensors, or ``None`` for older checkpoints."""
    lm = language_model_config_content(content)
    if lm is None:
        return None
    layout = lm.get(LAYOUT_KEY) or None
    if layout is None:
        return None
    _check_layout(str(layout))
    return str(layout)


def resolve_expert_weight_layout(
    moe_impl: tp.Optional[str],
    *,
    use_new_expert_weight_layout: bool = False,
    use_native_sonic_layout: bool = False,
    declared_layout: tp.Optional[str] = None,
    assume_legacy_sonic_2d: bool = False,
    what: str = "checkpoint",
) -> tp.Optional[str]:
    """Which of the three layouts the expert tensors are stored in.

    A declared ``expert_weight_layout`` wins; otherwise the layout comes from the flags, and the 2D
    sonic order is chosen only for an explicit ``use_native_sonic_layout``. That order predates the
    3D default, and since ggemm 2D and sonic 2D have identical shapes, inferring it from a sonic
    ``moe_impl`` alone permutes already-normalized weights a second time with nothing to catch it.
    Such a config raises unless the caller vouches for it with ``assume_legacy_sonic_2d``.
    """
    if declared_layout is not None:
        _check_layout(str(declared_layout))
        return str(declared_layout)
    if not moe_impl:
        return None
    is_sonic_impl = "sonic" in str(moe_impl).lower()
    if use_native_sonic_layout:
        if not is_sonic_impl:
            raise ValueError(
                f"{what}: use_native_sonic_layout is set with moe_impl={moe_impl!r}, which is not a SonicMoE block")
        return SONIC
    if use_new_expert_weight_layout:
        return GGEMM3D
    if is_sonic_impl and not assume_legacy_sonic_2d:
        raise AmbiguousExpertLayoutError(
            f"{what}: moe_impl={moe_impl!r} carries neither {LAYOUT_KEY} nor use_new_expert_weight_layout "
            f"nor use_native_sonic_layout. The ggemm and sonic 2D layouts have the same shapes, so the "
            f"stored order cannot be told from this config. Add {LAYOUT_KEY}: {GGEMM}|{SONIC} to it "
            f"(anything written by a current export or conversion already carries it), or pass "
            f"assume_legacy_sonic_2d for a checkpoint that really predates the 3D layout.")
    return SONIC if is_sonic_impl else GGEMM


def config_expert_weight_layout(
    content: tp.Any, *, assume_legacy_sonic_2d: bool = False, what: str = "checkpoint",
) -> tp.Optional[str]:
    """Stored layout of a checkpoint HF config content."""
    lm = language_model_config_content(content)
    if lm is None:
        return None
    return resolve_expert_weight_layout(
        lm.get("moe_impl"),
        use_new_expert_weight_layout=bool(lm.get("use_new_expert_weight_layout", False)),
        use_native_sonic_layout=bool(lm.get("use_native_sonic_layout", False)),
        declared_layout=declared_expert_weight_layout(lm),
        assume_legacy_sonic_2d=assume_legacy_sonic_2d,
        what=what)


def expert_kernel_family(
    moe_impl: tp.Optional[str],
    use_native_sonic_layout: bool = False,
    use_new_expert_weight_layout: bool = False,
    declared_layout: tp.Optional[str] = None,
    assume_legacy_sonic_2d: bool = False,
) -> tp.Optional[str]:
    """``"sonic"`` / ``"ggemm"`` / ``None``: which kernel's order the weights are in."""
    layout = resolve_expert_weight_layout(
        moe_impl, use_new_expert_weight_layout=use_new_expert_weight_layout,
        use_native_sonic_layout=use_native_sonic_layout, declared_layout=declared_layout,
        assume_legacy_sonic_2d=assume_legacy_sonic_2d)
    return None if layout is None else layout_family(layout)


def config_expert_family(content: tp.Any, *, assume_legacy_sonic_2d: bool = False) -> tp.Optional[str]:
    """Layout family recorded in a checkpoint HF config content."""
    layout = config_expert_weight_layout(content, assume_legacy_sonic_2d=assume_legacy_sonic_2d)
    return None if layout is None else layout_family(layout)


def language_model_config_content(content: tp.Any) -> tp.Optional[tp.Mapping[str, tp.Any]]:
    """Language-model part of the HF config ``content`` stored in a composer checkpoint."""
    if not isinstance(content, tp.Mapping):
        return None
    model_type = content.get("model_type")
    if model_type == "gigaomni" and isinstance(content.get("language_model"), tp.Mapping):
        return content["language_model"]
    if model_type == "giga_tts" and isinstance(content.get("llm_config"), tp.Mapping):
        inner = content["llm_config"].get("config", content["llm_config"])
        return inner if isinstance(inner, tp.Mapping) else None
    return content


def moe_impl_from_hf_config_content(content: tp.Any) -> tp.Optional[str]:
    lm = language_model_config_content(content)
    return (lm.get("moe_impl") or None) if lm is not None else None


def expert_dims_from_config(content: tp.Mapping[str, tp.Any]) -> tp.Tuple[int, int]:
    """``(hidden_size, intermediate_size)`` of the experts from the HF config content."""
    hidden_size = content.get("hidden_size")
    intermediate_size = content.get("intermediate_size") or content.get("moe_intermediate_size")
    if not hidden_size or not intermediate_size:
        raise ValueError(
            "MoE expert kernel conversion needs hidden_size and intermediate_size in the model config, "
            f"got hidden_size={hidden_size} intermediate_size={intermediate_size}")
    return int(hidden_size), int(intermediate_size)


def plan_expert_kernel_conversion(
    ckpt_moe_impl: tp.Optional[str],
    model_moe_impl: tp.Optional[str],
    *,
    ckpt_use_new_expert_weight_layout: bool = False,
    model_use_new_expert_weight_layout: bool = False,
    ckpt_use_native_sonic_layout: bool = False,
    model_use_native_sonic_layout: bool = False,
    ckpt_declared_layout: tp.Optional[str] = None,
    model_declared_layout: tp.Optional[str] = None,
    assume_legacy_sonic_2d: bool = False,
) -> tp.Optional[tp.Tuple[str, str]]:
    """``(src_layout, dst_layout)`` when the checkpoint and the model store the experts differently
    (another layout family, or 2D vs 3D grouped-GEMM), else ``None``."""
    src_layout = resolve_expert_weight_layout(
        ckpt_moe_impl, use_new_expert_weight_layout=ckpt_use_new_expert_weight_layout,
        use_native_sonic_layout=ckpt_use_native_sonic_layout, declared_layout=ckpt_declared_layout,
        assume_legacy_sonic_2d=assume_legacy_sonic_2d, what="checkpoint")
    dst_layout = resolve_expert_weight_layout(
        model_moe_impl, use_new_expert_weight_layout=model_use_new_expert_weight_layout,
        use_native_sonic_layout=model_use_native_sonic_layout, declared_layout=model_declared_layout,
        assume_legacy_sonic_2d=assume_legacy_sonic_2d, what="model config")
    if src_layout is None or dst_layout is None:
        return None
    return None if src_layout == dst_layout else (src_layout, dst_layout)


def _strip_ema(fqn: str) -> str:
    return fqn[:-len(EMA_SUFFIX)] if fqn.endswith(EMA_SUFFIX) else fqn


def expert_weight_index(fqn: str) -> tp.Optional[int]:
    """``1``/``2`` for ``<...>.experts[.base_layer].weight1|weight2[_ema]``, else ``None``.
    Anchored on FQN segments so ``shared_experts.weight1`` (dense) is not matched."""
    parts = _strip_ema(fqn).split(".")
    if len(parts) < 2 or parts[-1] not in ("weight1", "weight2"):
        return None
    owner = parts[-2]
    if owner == "base_layer":
        if len(parts) < 3:
            return None
        owner = parts[-3]
    if owner != "experts":
        return None
    return 1 if parts[-1] == "weight1" else 2


def _num_experts(numel: int, per_expert: int, what: str) -> int:
    if numel % per_expert != 0:
        raise ValueError(f"{what}: numel {numel} is not a multiple of the per-expert size {per_expert}")
    return numel // per_expert


# canonical forms: w1 (E, H, 2I) chunked [gate | up], w2 (E, I, H)

def _w1_to_canonical(w: torch.Tensor, layout: str, E: int, H: int, I: int) -> torch.Tensor:
    if layout == GGEMM:
        return w.reshape(E, H, 2 * I)
    if layout == GGEMM3D:
        return w.reshape(E, 2 * I, H).mT
    v = w.reshape(E, I, 2, H)
    return torch.cat([v[:, :, 0, :], v[:, :, 1, :]], dim=1).mT


def _w1_from_canonical(c: torch.Tensor, layout: str, E: int, H: int, I: int) -> torch.Tensor:
    if layout == GGEMM:
        return c.contiguous().view(H, 2 * I * E)
    if layout == GGEMM3D:
        return c.mT.contiguous()
    rows = c.mT  # (E, 2I, H) [gate ; up]
    return torch.stack([rows[:, :I, :], rows[:, I:, :]], dim=2).reshape(E, 2 * I, H).contiguous().view(H, 2 * I * E)


def _w2_to_canonical(w: torch.Tensor, layout: str, E: int, H: int, I: int) -> torch.Tensor:
    if layout == GGEMM:
        return w.reshape(E, I, H)
    return w.reshape(E, H, I).mT


def _w2_from_canonical(c: torch.Tensor, layout: str, E: int, H: int, I: int) -> torch.Tensor:
    if layout == GGEMM:
        return c.contiguous().view(I * E, H)
    if layout == GGEMM3D:
        return c.mT.contiguous()
    return c.mT.contiguous().view(I * E, H)


def convert_expert_weight(
    w: torch.Tensor, weight_index: int, src_layout: str, dst_layout: str, *,
    hidden_size: int, intermediate_size: int,
) -> torch.Tensor:
    """Permute ``weight1`` (``weight_index=1``) or ``weight2`` between layouts."""
    _check_layout(src_layout)
    _check_layout(dst_layout)
    if src_layout == dst_layout:
        return w
    H, I = hidden_size, intermediate_size
    if weight_index == 1:
        E = _num_experts(w.numel(), 2 * I * H, "weight1")
        return _w1_from_canonical(_w1_to_canonical(w, src_layout, E, H, I), dst_layout, E, H, I)
    E = _num_experts(w.numel(), I * H, "weight2")
    return _w2_from_canonical(_w2_to_canonical(w, src_layout, E, H, I), dst_layout, E, H, I)


def convert_expert_weight1(w, src_layout, dst_layout, *, hidden_size, intermediate_size):
    return convert_expert_weight(w, 1, src_layout, dst_layout,
                                 hidden_size=hidden_size, intermediate_size=intermediate_size)


def convert_expert_weight2(w, src_layout, dst_layout, *, hidden_size, intermediate_size):
    return convert_expert_weight(w, 2, src_layout, dst_layout,
                                 hidden_size=hidden_size, intermediate_size=intermediate_size)


def expert_weight_shape(
    numel: int, weight_index: int, layout: str, *, hidden_size: int, intermediate_size: int,
) -> tp.Tuple[int, ...]:
    """Tensor shape of an expert weight with ``numel`` elements in ``layout``."""
    H, I = hidden_size, intermediate_size
    if weight_index == 1:
        E = _num_experts(numel, 2 * I * H, "weight1")
        return (E, 2 * I, H) if layout == GGEMM3D else (H, 2 * I * E)
    E = _num_experts(numel, I * H, "weight2")
    return (E, H, I) if layout == GGEMM3D else (I * E, H)


# --- monolith state dicts (one full tensor per FQN) ---------------------------

def convert_expert_weights_in_state(
    model_state: tp.MutableMapping[str, torch.Tensor], src_layout: str, dst_layout: str, *,
    hidden_size: int, intermediate_size: int,
) -> tp.List[str]:
    converted = []
    for key in list(model_state.keys()):
        idx = expert_weight_index(key)
        if idx is None or not torch.is_tensor(model_state[key]):
            continue
        model_state[key] = convert_expert_weight(
            model_state[key], idx, src_layout, dst_layout,
            hidden_size=hidden_size, intermediate_size=intermediate_size)
        converted.append(key)
    return converted


def convert_expert_optimizer_param_state(
    param_state: tp.MutableMapping[str, tp.Any], fqn: str, weight_index: int,
    src_layout: str, dst_layout: str, *, hidden_size: int, intermediate_size: int,
    param_shape: tp.Optional[tp.Sequence[int]] = None,
) -> tp.List[str]:
    """Permute the element-wise moments (Adam, Muon momentum) of one expert parameter in place;
    ``step`` and the NorMuon buffer are left untouched. Any other tensor state raises."""
    converted = []
    for name, value in list(param_state.items()):
        if not torch.is_tensor(value) or value.ndim == 0 or name in PASSTHROUGH_OPTIMIZER_KEYS:
            continue
        if name not in ELEMENTWISE_MOMENT_KEYS:
            raise NotImplementedError(
                f"optimizer state {name!r} of {fqn} is not one of {ELEMENTWISE_MOMENT_KEYS}; "
                "only Adam-family and Muon optimizers can be converted between MoE expert layouts")
        moment, stored_flat = value, False
        if param_shape is not None and tuple(moment.shape) != tuple(param_shape):
            if moment.numel() != int(torch.Size(param_shape).numel()):
                raise ValueError(f"{fqn}.{name}: moment numel {moment.numel()} != parameter numel of {tuple(param_shape)}")
            stored_flat = moment.ndim == 1
            moment = moment.reshape(param_shape)
        out = convert_expert_weight(moment, weight_index, src_layout, dst_layout,
                                    hidden_size=hidden_size, intermediate_size=intermediate_size)
        param_state[name] = out.reshape(-1) if stored_flat else out
        converted.append(name)
    return converted


def convert_expert_optimizer_states(
    optimizers_state: tp.Mapping[str, tp.Mapping[str, tp.Any]], src_layout: str, dst_layout: str, *,
    hidden_size: int, intermediate_size: int,
    model_state: tp.Optional[tp.Mapping[str, torch.Tensor]] = None,
) -> tp.List[str]:
    """In-place permutation of Adam moments in a monolith ``state['optimizers']``
    (``{name: {'state': {fqn: {...}}, 'param_groups': [...]}}``)."""
    converted = []
    converted_shapes = {
        fqn: expert_weight_shape(weight.numel(), expert_weight_index(fqn), dst_layout,
                                  hidden_size=hidden_size, intermediate_size=intermediate_size)
        for fqn, weight in (model_state or {}).items() if expert_weight_index(fqn) is not None
    }
    for opt_name, opt_sd in optimizers_state.items():
        if opt_name == 'Muon' and 'muon_meta' not in opt_sd:
            raise ValueError('Legacy Muon checkpoint without a version-1 manifest; load weights only')
        convert_muon_checkpoint_layout(opt_sd, converted_shapes, src_layout, dst_layout)
        state = opt_sd.get("state", {}) if isinstance(opt_sd, tp.Mapping) else {}
        for fqn, param_state in state.items():
            if not isinstance(fqn, str):
                raise ValueError(
                    f"optimizer {opt_name!r} state is keyed by {type(fqn).__name__}, not by parameter FQN; "
                    "convert gigafsdp shards to a monolith first")
            idx = expert_weight_index(fqn)
            if idx is None or not isinstance(param_state, tp.MutableMapping):
                continue
            param_shape = None
            if model_state is not None and torch.is_tensor(model_state.get(fqn)):
                param_shape = tuple(model_state[fqn].shape)
            names = convert_expert_optimizer_param_state(
                param_state, fqn, idx, src_layout, dst_layout,
                hidden_size=hidden_size, intermediate_size=intermediate_size, param_shape=param_shape)
            converted.extend(f"{opt_name}:{fqn}.{n}" for n in names)
    return converted


def convert_monolith_state_for_expert_kernel(
    model_state: tp.MutableMapping[str, torch.Tensor],
    optimizers_state: tp.Optional[tp.Mapping[str, tp.Mapping[str, tp.Any]]],
    src_layout: str, dst_layout: str, *, hidden_size: int, intermediate_size: int,
) -> tp.Tuple[tp.List[str], tp.List[str]]:
    """Convert weights (incl. ``_ema``) and, if given, Adam moments of a monolith in place."""
    opt_keys: tp.List[str] = []
    if optimizers_state:
        opt_keys = convert_expert_optimizer_states(
            optimizers_state, src_layout, dst_layout,
            hidden_size=hidden_size, intermediate_size=intermediate_size, model_state=model_state)
    weight_keys = convert_expert_weights_in_state(
        model_state, src_layout, dst_layout, hidden_size=hidden_size, intermediate_size=intermediate_size)
    logger.info("MoE expert kernel layout %s -> %s: %d weight tensors, %d optimizer moments",
                src_layout, dst_layout, len(weight_keys), len(opt_keys))
    return weight_keys, opt_keys


# --- gigafsdp flat layer shards -----------------------------------------------

def convert_expert_layer_flat_shards(
    shards: tp.Sequence[torch.Tensor],
    fqns: tp.Sequence[str],
    numels: tp.Sequence[int],
    shapes: tp.Sequence[tp.Sequence[int]],
    src_layout: str, dst_layout: str, *, hidden_size: int, intermediate_size: int,
) -> tp.Tuple[tp.List[torch.Tensor], tp.List[tp.List[int]]]:
    """Permute the expert parameters of one gigafsdp layer stored as per-rank flat
    shards (weights, EMA or Adam moments alike).  Returns the new shards, split
    exactly as the input, and the parameter shapes in ``dst_layout``."""
    flat = torch.cat(list(shards))
    new_shapes = [list(s) for s in shapes]
    offset = 0
    for j, (fqn, numel, shape) in enumerate(zip(fqns, numels, shapes)):
        idx = expert_weight_index(fqn)
        if idx is not None:
            chunk = flat[offset:offset + numel].view(*shape)
            flat[offset:offset + numel] = convert_expert_weight(
                chunk, idx, src_layout, dst_layout,
                hidden_size=hidden_size, intermediate_size=intermediate_size).reshape(-1)
            new_shapes[j] = list(expert_weight_shape(
                numel, idx, dst_layout, hidden_size=hidden_size, intermediate_size=intermediate_size))
        offset += numel
    return list(torch.split(flat, [s.numel() for s in shards])), new_shapes


def convert_muon_checkpoint_layout(optimizer, converted_shapes, src_layout, dst_layout):
    metadata = optimizer.get("muon_meta")
    if metadata is None:
        return
    manifest = metadata.get("manifest")
    if not manifest or manifest.get("version") != 1:
        raise ValueError("Legacy Muon checkpoint without a version-1 manifest cannot be converted; drop optimizer state")
    if src_layout == dst_layout:
        return
    if {src_layout, dst_layout} != {"ggemm", "ggemm3d"}:
        raise ValueError("Muon optimizer conversion supports only ggemm <-> ggemm3d; drop optimizer state for native Sonic")
    import copy
    manifest = copy.deepcopy(manifest)
    settings = manifest["settings"]
    for group in manifest["groups"]:
        for chunks in group:
            for chunk in chunks:
                shape = _converted_muon_shape(chunk["fqn"], converted_shapes)
                if shape is None:
                    continue
                if chunk["kind"] == "muon":
                    decomposition = chunk["decomposition"]
                    experts = shape[0] if dst_layout == "ggemm3d" else chunk["shape"][0]
                    if decomposition is None or decomposition[0] != 0 or len(decomposition[1]) != experts:
                        raise ValueError("Muon checkpoint must have one orthogonalization block per expert before conversion")
                    blocks = decomposition[1]
                    source_block = tuple(reversed(shape[1:])) if dst_layout == "ggemm3d" else tuple(chunk["shape"][1:])
                    if any(tuple(block) != source_block for block in blocks):
                        raise ValueError("Muon checkpoint decomposition does not match the source expert layout")
                    if settings["use_normuon"] and (settings["normuon_row_only"] or any(m == n for m, n in blocks)):
                        raise ValueError("NorMuon reduced axis changes under transpose for row-only or square blocks; drop optimizer state")
                    chunk["decomposition"] = [0, [[n, m] for m, n in blocks]]
                chunk["shape"] = list(shape)
    groups = copy.deepcopy(optimizer.get("param_groups", []))
    for group in groups:
        for prefix in ("layernorm", "main"):
            for fqns, shapes in zip(group.get(f"{prefix}_shards_fqns", []),
                                    group.get(f"{prefix}_parameter_orig_shapes", [])):
                for index, fqn in enumerate(fqns):
                    shape = _converted_muon_shape(fqn, converted_shapes)
                    if shape is not None:
                        shapes[index] = list(shape)
    optimizer["param_groups"] = groups
    metadata["manifest"] = manifest


def _converted_muon_shape(fqn, converted_shapes):
    return next((shape for name, shape in converted_shapes.items()
                 if fqn == name or fqn.endswith("." + name) or name.endswith("." + fqn)), None)

