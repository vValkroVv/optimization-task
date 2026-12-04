import torch
import re
from typing import Callable, Dict, Any, List, Tuple, Optional, TYPE_CHECKING
from collections import defaultdict

from .common import ParamBufferPrefix, MetaInfoKeys
from .logger import logger

if TYPE_CHECKING:
    from .giga_fsdp import GigaFSDP


def validate_checkpoint_version(
        meta_info_loaded : Dict[str, Any], 
        meta_info_current : Dict[str, Any]
    ) -> None:
    """ 
    Validate checkpoint version.
    """
    if MetaInfoKeys.PARAMS_MAPPING in meta_info_loaded:
        raise ValueError(
            "Your checkpoint has outdated format of optimizer state. "
            "It can't be loaded with current version of GigaFSDP. "
            "Please convert your checkpoint to monolith format and try load again. "
            "Or you can disable loading optimizer by setting load_weights_only=True."
        )


def fill_optimizer_meta_info(
        model : "GigaFSDP", 
        special_process_group_fn: Optional[Callable] = None,
    ) -> None:
    """ Add to model._meta_info mappings for convertation optimizer to/from monolith checkpoint.
    Mappings:
        - str: layer_name -> int: it's meta info idx (only for trainable layers)
        - str: param_name -> str: layer_name
        - int: optimizer_state_idx -> str: layer_name

    Args:
        model (GigaFSDP): The model to fill the optimizer meta info.
    """
    from .giga_fsdp import SuperTensorModule

    # mapping from layer_name to it's meta info idx (only for trainable layers)
    model._meta_info[MetaInfoKeys.LAYER_NAME_TO_META_INFO_IDX] = {}
    for idx, (n, _) in enumerate(np for np in model._module.named_parameters(remove_duplicate=False) if np[1].requires_grad):
        model._meta_info[MetaInfoKeys.LAYER_NAME_TO_META_INFO_IDX][f"_module.{n}"] = idx

    model._meta_info[MetaInfoKeys.FREEZED_LAYER_NAME_TO_META_INFO_IDX] = {}
    for idx, (n, _) in enumerate(np for np in model._module.named_parameters(remove_duplicate=False) if not np[1].requires_grad):
        model._meta_info[MetaInfoKeys.FREEZED_LAYER_NAME_TO_META_INFO_IDX][f"_module.{n}"] = idx

    # mapping from param_name to layer_name
    model._meta_info[MetaInfoKeys.PARAM_NAME_TO_LAYER_NAME] = {}
    model._meta_info[MetaInfoKeys.PARAM_NAME_TO_FSDP_GROUP] = {}
    model._meta_info[MetaInfoKeys.TIED_SECONDARY_LAYER_NAMES] = []
    tied_secondary_sts = getattr(model, "_tied_secondary_to_primary", {})
    model._meta_info[MetaInfoKeys.TIED_PARAM_ALIASES] = {
        secondary.fqn: primary.fqn
        for secondary_st, primary_st in tied_secondary_sts.items()
        for secondary, primary in zip(secondary_st.params, primary_st.params)
    }
    for n, module in model.named_modules():
        if isinstance(module, SuperTensorModule):
            for param in module.super_tensor.params:
                model._meta_info[MetaInfoKeys.PARAM_NAME_TO_LAYER_NAME][param.fqn] = f"{n}.flatten"
                model._meta_info[MetaInfoKeys.PARAM_NAME_TO_FSDP_GROUP][param.fqn] = model._get_pg_kit_for_module(
                    module.root_module, model.pg_manager, special_process_group_fn
                ).fsdp_process_group
            for param in module.super_tensor.params_freezed:
                model._meta_info[MetaInfoKeys.PARAM_NAME_TO_LAYER_NAME][param.fqn] = f"{n}.flatten_freezed"
            if module.super_tensor in tied_secondary_sts:
                model._meta_info[MetaInfoKeys.TIED_SECONDARY_LAYER_NAMES].append(f"{n}.flatten")

    # add params from separate buffer (layernorms)
    separate_module_names = []
    if model._separate_layer_norm_enabled:
        for param in model._layernorm_supertensor.params:
            model._meta_info[MetaInfoKeys.PARAM_NAME_TO_LAYER_NAME][param.fqn] = \
                f"_{ParamBufferPrefix.SEPARATE}_parameter"
        for param in model._layernorm_supertensor.params_freezed:
            # all layernorms are freezed
            if len(model._layernorm_supertensor.params) == 0:
                buffer_name = f"_{ParamBufferPrefix.SEPARATE}_parameter"
            else:
                buffer_name = f"_{ParamBufferPrefix.SEPARATE_FREEZED}_parameter"
            model._meta_info[MetaInfoKeys.PARAM_NAME_TO_LAYER_NAME][param.fqn] = buffer_name

        # add names of separate modules (layernorms)
        for fqn, submodule in model._module.named_modules():
            if isinstance(submodule, model._layer_norm_module_cls):
                separate_module_names.append(fqn)
    model._meta_info[MetaInfoKeys.SEPARATE_MODULE_NAMES] = separate_module_names

    # mapping from optimizer_state_idx to layer_name (default 1 param group case)
    set_optimizer_state_idx_to_layer_name(model)


def set_optimizer_state_idx_to_layer_name(
        model : "GigaFSDP", 
        updated_mapping : Optional[dict[int, str]] = None
    ):
    """ 
    Set mapping from optimizer_state_idx (key in optimizer.state_dict()['state']) to layer_name. 
    If updated_mapping is provided, it will be used instead of creating default mapping.
    default mapping correspond to 1 param group in optimizer.
    """
    if updated_mapping is not None:
        model._meta_info[MetaInfoKeys.OPTIMIZER_STATE_IDX_TO_LAYER_NAME] = updated_mapping
        return

    model._meta_info[MetaInfoKeys.OPTIMIZER_STATE_IDX_TO_LAYER_NAME] = dict()
    for idx, (name, _) in enumerate(np for np in model.named_parameters() if np[1].requires_grad):
        model._meta_info[MetaInfoKeys.OPTIMIZER_STATE_IDX_TO_LAYER_NAME][idx] = name


def get_layer_meta_info_idx(layer_name : str, meta : Dict[str, Any]) -> Tuple[int, str]:
    if layer_name.endswith(f"flatten"):
        meta_info_idx = meta[MetaInfoKeys.LAYER_NAME_TO_META_INFO_IDX][layer_name]
        param_group = ParamBufferPrefix.TRAINABLE
    elif layer_name.endswith(f"flatten_freezed"):
        meta_info_idx = meta[MetaInfoKeys.FREEZED_LAYER_NAME_TO_META_INFO_IDX][layer_name]
        param_group = ParamBufferPrefix.FREEZED
    elif layer_name.endswith(f"{ParamBufferPrefix.SEPARATE_FREEZED}_parameter"):
        meta_info_idx = 0
        param_group = ParamBufferPrefix.SEPARATE_FREEZED
    else:
        meta_info_idx = 0
        param_group = ParamBufferPrefix.SEPARATE

    return meta_info_idx, param_group


def optimizer_layout(meta: Dict[str, Any]) -> Dict[str, Any]:
    layout = {key: value for key, value in meta.items()
              if key.startswith(("main_", "layernorm_"))}
    if not meta.get(MetaInfoKeys.TIED_SECONDARY_LAYER_NAMES):
        return layout
    indices = {"main": [], "layernorm": []}
    order = []
    layers = meta[MetaInfoKeys.OPTIMIZER_STATE_IDX_TO_LAYER_NAME]
    for state_index in sorted(layers):
        index, prefix = get_layer_meta_info_idx(layers[state_index], meta)
        prefix = str(prefix)
        if prefix not in indices:
            raise ValueError(f"Unexpected trainable optimizer buffer {prefix}")
        indices[prefix].append(index)
        order.append(prefix)
    if order != sorted(order, key=lambda prefix: prefix != "layernorm"):
        raise ValueError("Optimizer layout requires layernorm parameters before main parameters")
    for key, rows in layout.items():
        prefix = key.split("_", 1)[0]
        if len(rows) != len(meta[f"{prefix}_shards_fqns"]):
            raise ValueError(f"Inconsistent optimizer layout rows in {key}")
        layout[key] = [rows[index] for index in indices[prefix]]
    return layout


def recreate_giga_fsdp_param_groups(
        model: torch.nn.Module,
        non_wrapped_param_names_to_group_num: Dict[str, int],
        group_num_to_optimizer_info: Dict[int, Dict[str, Any]]
        ) -> List[Dict[str, Any]]:
    """Helper function to recreate optimizer groups for GigaFSDP wrapped modules."""
    from .giga_fsdp import GigaFSDP, SuperTensorModule

    def get_group_num_for_prefix(prefix: str, param_group_mapping: Dict[str, int]) -> int:
        """Find the group number for all parameters under a prefix."""
        prefix = f"{prefix}."
        matching_keys = [key for key in param_group_mapping.keys() if key.startswith(prefix)]
        
        if not matching_keys:
            raise ValueError(f"No parameters found matching prefix: {prefix}")
        
        logger.info(f"layer prefix: {prefix}, matching_keys: {matching_keys}")
        # Remove matched keys and get their values
        values = [param_group_mapping.pop(key) for key in matching_keys]
        
        # Verify all parameters belong to same group
        if len(set(values)) != 1:
            raise ValueError(f"Parameters under {prefix} belong to different groups")
            
        return values[0]
    
    def normalize_param_name(name: str) -> str:
        """Normalize parameter names by removing common prefixes/suffixes."""
        name = re.sub(r"\._module|\.root_module", "", name)
        name = re.sub(r"\.flatten(_freezed)?$", "", name)
        return name

    def find_tied_group_for_prefix(prefix: str) -> Optional[List[str]]:
        """Member prefixes of the tied group whose primary matches `prefix`."""
        for model_name, module in model.named_children():
            if not isinstance(module, GigaFSDP):
                continue
            stm_to_prefix = {
                m: normalize_param_name(f"{model_name}.{n}")
                for n, m in module.named_modules()
                if isinstance(m, SuperTensorModule)
            }
            for group in getattr(module, "_tied_groups", []):
                if stm_to_prefix.get(group[0]) == prefix:
                    return [stm_to_prefix[m] for m in group]
        return None

    def process_separate_parameters(
        module: GigaFSDP,
        model_name: str,
        param_group_mapping: Dict[str, int]
    ) -> Tuple[int, List[torch.nn.Parameter], List[str]]:
        """Process separate parameters (e.g. layer norms) for a GigaFSDP module."""
        sep_module_names = [
            f"{model_name}.{normalize_param_name(name)}"
            for name in module._meta_info[MetaInfoKeys.SEPARATE_MODULE_NAMES]
        ]
        
        group_nums = [
            get_group_num_for_prefix(name, param_group_mapping)
            for name in sep_module_names
        ]
        
        if len(set(group_nums)) != 1:
            raise ValueError("All separate parameters must belong to the same group")
            
        return group_nums[0]

    def create_state_idx_to_layer_name_mapping(group_num_to_layer_name: Dict[int, List[str]]) -> Dict[int, str]:
        """Create mapping from optimizer state index to layer name"""
        state_idx_to_layer_name = {}
        current_idx = 0
        for group_idx in sorted(group_num_to_layer_name):
            for layer_name in group_num_to_layer_name[group_idx]:
                state_idx_to_layer_name[current_idx] = layer_name
                current_idx += 1
        return state_idx_to_layer_name

    def create_filtered_mapping(model_name: str, state_idx_to_layer_name: Dict[int, str]) -> Dict[int, str]:
        """Creates filtered mapping for a specific model by removing the model name prefix.
        
        Args:
            model_name: Name of the model component to filter for
            state_idx_to_layer_name: Full mapping of state indices to layer names
            
        Returns:
            Filtered mapping containing only entries for the specified model with shortened names
        """
        prefix = f"{model_name}."
        return {
            state_idx: layer_name[len(prefix):]
            for state_idx, layer_name in state_idx_to_layer_name.items()
            if layer_name.startswith(prefix)
        }
    
    group_num_to_layer_name = defaultdict(list)
    for group_num in group_num_to_optimizer_info.keys():
        group_num_to_optimizer_info[group_num]['params'] = []
    
    for model_name, module in model.named_children():
        if not isinstance(module, GigaFSDP):
            continue
        for param_name, param in module.named_parameters(recurse=False):
            if param_name.endswith(f"{ParamBufferPrefix.SEPARATE}_parameter"):
                group_num = process_separate_parameters(
                    module, model_name, non_wrapped_param_names_to_group_num
                )
                if param.requires_grad:
                    group_num_to_optimizer_info[group_num]['params'].append(param)
                    group_num_to_layer_name[group_num].append(f"{model_name}.{param_name}")

    visited_layer_names = dict()
    # iterating over layerwise buffer params
    for layer_name, param in model.named_parameters():
        # Skip already processed separate parameters
        if any(layer_name.endswith(f"{suffix}_parameter") 
               for suffix in (ParamBufferPrefix.SEPARATE, ParamBufferPrefix.SEPARATE_FREEZED)):
            continue

        normalized_name = normalize_param_name(layer_name)
        # find the group of params in this layer
        if normalized_name in visited_layer_names:
            group_num = visited_layer_names[normalized_name]
        else:
            try:
                group_num = get_group_num_for_prefix(normalized_name, non_wrapped_param_names_to_group_num)
            except ValueError as e:
                tied_members = find_tied_group_for_prefix(normalized_name)
                if tied_members is None:
                    raise
                raise ValueError(
                    f"{e} Configure all tied members {tied_members} in the same "
                    f"optimizer param group (primary: {normalized_name})."
                ) from None
            visited_layer_names[normalized_name] = group_num

        # add layerwise buffer to the param group
        if param.requires_grad:
            group_num_to_optimizer_info[group_num]['params'].append(param)
            group_num_to_layer_name[group_num].append(layer_name)

    def normalize_raw_param_name(name: str) -> str:
        return re.sub(r"\._orig_mod|\._module|\.root_module", "", name)

    for model_name, module in model.named_children():
        if not isinstance(module, GigaFSDP):
            continue
        tied_layer_names = set(module._meta_info.get(MetaInfoKeys.TIED_SECONDARY_LAYER_NAMES, []))
        if not tied_layer_names:
            continue
        for fqn, tied_layer_name in module._meta_info[MetaInfoKeys.PARAM_NAME_TO_LAYER_NAME].items():
            if tied_layer_name not in tied_layer_names:
                continue
            key = f"{model_name}.{fqn}"
            if key in non_wrapped_param_names_to_group_num:
                matched_keys = [key]
            else:
                normalized_key = normalize_raw_param_name(key)
                matched_keys = [
                    k for k in non_wrapped_param_names_to_group_num
                    if normalize_raw_param_name(k) == normalized_key
                ]
            if not matched_keys:
                raise ValueError(
                    f"Tied secondary {key} is missing from the optimizer config; "
                    f"add it to the primary's param group."
                )
            configured_groups = {non_wrapped_param_names_to_group_num.pop(k) for k in matched_keys}

            shared_param = module.get_parameter(tied_layer_name)
            primary_group = next(
                (group_num for group_num, info in group_num_to_optimizer_info.items()
                 if any(p is shared_param for p in info['params'])),
                None,
            )
            if primary_group is not None and configured_groups != {primary_group}:
                raise ValueError(
                    f"Tied secondary {key} is in optimizer groups {sorted(configured_groups)}; "
                    f"it must share group {primary_group} with its primary."
                )
            logger.info(f"{key} shares its primary's parameter and optimizer group.")

    # Create mapping from layer name to optimizer state index
    state_idx_to_layer_name = create_state_idx_to_layer_name_mapping(group_num_to_layer_name)

    # Update GigaFSDP modules with mapping
    for model_name, module in model.named_children():
        if not isinstance(module, GigaFSDP):
            continue
        filtered_mapping = create_filtered_mapping(model_name, state_idx_to_layer_name)
        set_optimizer_state_idx_to_layer_name(module, filtered_mapping)

    # check that all params are in some group after our deleting process
    if non_wrapped_param_names_to_group_num:
        raise ValueError(
            f"Optimizer config entries matched no parameters: {sorted(non_wrapped_param_names_to_group_num)}."
        )

    return group_num_to_optimizer_info.values()
