import copy
import math
import re

import torch

from .optimizer_utils import optimizer_layout


LAYOUT_KEYS = tuple(f'{prefix}_{field}' for prefix in ('layernorm', 'main')
                    for field in ('parameter_orig_shapes', 'shards_fqns', 'shards_numels', 'parameter_padded_numels'))


def checkpoint_manifest(optimizer):
    manifest = optimizer.get('muon_meta', {}).get('manifest')
    if not manifest or manifest.get('version') != 1:
        raise ValueError('Legacy Muon checkpoint without a version-1 manifest; load weights only')
    if len(manifest['groups']) != 1 or len(optimizer['param_groups']) != 1:
        raise ValueError('Muon checkpoint conversion requires one parameter group')
    return manifest


def reduced_numel(chunk, settings):
    if chunk['kind'] != 'muon' or not settings['use_normuon']:
        return 0
    decomposition = chunk['decomposition']
    shapes = decomposition[1] if decomposition is not None else [chunk['shape']]
    return sum(math.prod(shape[:-2]) * (shape[-2] if settings['normuon_row_only'] else max(shape[-2:]))
               for shape in shapes)


def _match(name, names):
    matches = [key for key in names if key == name or key.endswith('.' + name) or name.endswith('.' + key)]
    if len(matches) != 1:
        raise ValueError(f'Missing or ambiguous Muon checkpoint parameter {name!r}')
    return matches[0]


def unshard_muon_optimizer(optimizers, meta, unshard_layer):
    optimizer = optimizers[0]
    manifest = copy.deepcopy(checkpoint_manifest(optimizer))
    if any(checkpoint_manifest(other) != manifest for other in optimizers[1:]):
        raise ValueError('Muon checkpoint shards disagree on their semantic manifest')
    result = copy.deepcopy(optimizer)
    result['state'] = {}
    chunks_out = []
    for index, chunks in enumerate(manifest['groups'][0]):
        states = [opt['state'][index] for opt in optimizers]
        if set(states[0]) - {'step', 'muon_ea', 'muon_eas', 'exp_avg', 'exp_avg_sq'}:
            raise ValueError('Unsupported Muon checkpoint moment keys')
        if any(set(state) != set(states[0]) for state in states):
            raise ValueError('Muon checkpoint shards have different moment keys')
        moments = {}
        for key in ('muon_ea', 'exp_avg', 'exp_avg_sq'):
            if key in states[0]:
                pieces = unshard_layer([state[key] for state in states], meta, state_idx=index)
                if len(pieces) != 1:
                    raise ValueError('Mixed-TP Muon optimizer conversion is unsupported; load weights only')
                moments[key] = pieces[0]
        reduced = states[0].get('muon_eas')
        if reduced is not None and any(not torch.equal(reduced, state['muon_eas']) for state in states[1:]):
            raise ValueError('Muon checkpoint reduced moments are not canonical across shards')
        offset = 0
        for chunk in chunks:
            keys = ('muon_ea',) if chunk['kind'] == 'muon' else ('exp_avg', 'exp_avg_sq')
            if any(key not in moments for key in keys):
                raise ValueError(f'Missing optimizer moments for {chunk["fqn"]}')
            fqn = _match(chunk['fqn'], moments[keys[0]])
            if fqn in result['state'] or any(tuple(moments[key][fqn].shape) != tuple(chunk['shape']) for key in keys):
                raise ValueError(f'Muon checkpoint layout disagrees with the manifest for {fqn}')
            state = {'step': states[0]['step']}
            if any(other['step'] != state['step'] for other in states):
                raise ValueError('Muon checkpoint shards have different step counters')
            for key in keys:
                state[key] = moments[key][fqn]
            count = reduced_numel(chunk, manifest['settings'])
            if count:
                if reduced is None or offset + count > reduced.numel():
                    raise ValueError('Missing or truncated NorMuon reduced moments')
                state['muon_eas'] = reduced[offset:offset + count].clone()
                offset += count
            result['state'][fqn] = state
            chunks_out.append([chunk])
        if reduced is not None and offset != reduced.numel():
            raise ValueError('NorMuon reduced moments do not match the manifest')
    manifest['groups'] = [chunks_out]
    result['muon_meta'] = {'manifest': manifest}
    result['param_groups'] = [{key: value for key, value in optimizer['param_groups'][0].items()
                               if key not in LAYOUT_KEYS and key != 'params'}]
    result['param_groups'][0]['params'] = list(result['state'])
    return result


def _same_value(left, right):
    if torch.is_tensor(left) or torch.is_tensor(right):
        return (torch.is_tensor(left) and torch.is_tensor(right)
                and left.dtype == right.dtype and torch.equal(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_value(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same_value(a, b) for a, b in zip(left, right))
    return left == right


def _fqn_settings(fqn, settings):
    lr, wd, base = 1.0, 1.0, 1.0
    for rule in settings.get('_per_fqn_overrides') or []:
        if re.search(rule['param_str_match'], fqn):
            lr = float(rule.get('lr_mult', lr))
            wd = float(rule.get('wd_mult', wd))
    for rule in settings.get('_lr_scales_spec') or []:
        if re.search(rule['param_str_match'], fqn):
            base = float(rule['scale'])
    router = (settings.get('router_weight_norm_scale') is not None and
              any(pattern in fqn for pattern in settings.get('router_inclusive_substrings', [])))
    return lr, wd, base, router


def _consume_tied_secondaries(source, states, used, aliases, settings, normalize):
    for secondary, primary in aliases.items():
        secondary_name, primary_name = normalize(secondary), normalize(primary)
        matches = [name for name in source if name == secondary_name
                   or name.endswith('.' + secondary_name) or secondary_name.endswith('.' + name)]
        if not matches:
            continue
        secondary_key = _match(secondary_name, source)
        primary_key = _match(primary_name, source)
        if primary_key not in used or secondary_key in used:
            raise ValueError(f'Invalid tied checkpoint alias {secondary} -> {primary}')
        a, b = source[secondary_key], source[primary_key]
        if (not _same_value({k: v for k, v in a.items() if k != 'fqn'},
                            {k: v for k, v in b.items() if k != 'fqn'})
                or _fqn_settings(a['fqn'], settings) != _fqn_settings(b['fqn'], settings)):
            raise ValueError(f'Conflicting Muon settings for tied weights {secondary} and {primary}')
        astate = states[_match(secondary_name, states)]
        bstate = states[_match(primary_name, states)]
        if not _same_value(astate, bstate):
            raise ValueError(f'Checkpoint optimizer states differ for tied weights {secondary} and {primary}; '
                             'load weights only or explicitly migrate the optimizer state')
        used.add(secondary_key)


def shard_muon_optimizer(optimizer, ranks, meta, shard_layer, layer_meta_index, normalize=lambda name: name):
    manifest = copy.deepcopy(checkpoint_manifest(optimizer))
    source = {normalize(chunk['fqn']): chunk for packed in manifest['groups'][0] for chunk in packed}
    states = {normalize(name): state for name, state in optimizer['state'].items()}
    if len(states) != len(optimizer['state']) or len(source) != sum(map(len, manifest['groups'][0])):
        raise ValueError('Ambiguous normalized Muon checkpoint names')
    layers = meta['optimizer_state_idx_to_layer_name']
    if sorted(layers) != list(range(len(layers))):
        raise ValueError('Muon optimizer state indices must be contiguous')
    groups = []
    output_states = [{} for _ in ranks]
    used = set()
    for index in sorted(layers):
        layer = layers[index]
        meta_index, prefix = layer_meta_index(layer, meta)
        fqns = meta[f'{prefix}_shards_fqns'][meta_index]
        shapes = meta[f'{prefix}_parameter_orig_shapes'][meta_index]
        chunks, parameter_states = [], []
        for fqn, shape in zip(fqns, shapes):
            key = _match(normalize(fqn), source)
            if key in used:
                raise ValueError(f'Duplicate Muon checkpoint parameter {fqn}')
            used.add(key)
            chunk = copy.deepcopy(source[key])
            if tuple(chunk['shape']) != tuple(shape):
                raise ValueError(f'Muon checkpoint shape mismatch for {fqn}')
            chunk['fqn'] = fqn
            state = states[_match(normalize(fqn), states)]
            required = ('muon_ea',) if chunk['kind'] == 'muon' else ('exp_avg', 'exp_avg_sq')
            if any(key not in state or tuple(state[key].shape) != tuple(shape) for key in required):
                raise ValueError(f'Missing or invalid Muon checkpoint moments for {fqn}')
            chunks.append(chunk)
            parameter_states.append(state)
        steps = {float(state['step']) for state in parameter_states}
        if any(not math.isfinite(step) or step < 0 or step != int(step) for step in steps):
            raise ValueError('Invalid Muon checkpoint step counter')
        if len(steps) != 1:
            raise ValueError('Muon checkpoint parameters have different step counters')
        for output in output_states:
            output[index] = {'step': int(next(iter(steps)))}
        for key in ('muon_ea', 'exp_avg', 'exp_avg_sq'):
            example = next((state[key] for state in parameter_states if key in state), None)
            if example is None:
                continue
            tensors = [state[key].reshape(-1) if key in state else example.new_zeros(math.prod(shape))
                       for state, shape in zip(parameter_states, shapes)]
            for output, tensor in zip(output_states, shard_layer(tensors, meta, layer, ranks)):
                output[index][key] = tensor
        reduced = []
        for chunk, state in zip(chunks, parameter_states):
            count = reduced_numel(chunk, manifest['settings'])
            if count:
                value = state.get('muon_eas')
                if value is None or value.ndim != 1 or value.numel() != count:
                    raise ValueError('NorMuon reduced moments do not match the manifest')
                reduced.append(value)
        if reduced:
            packed = torch.cat(reduced)
            for output in output_states:
                output[index]['muon_eas'] = packed.clone()
        groups.append(chunks)
    _consume_tied_secondaries(source, states, used, meta.get('tied_param_aliases', {}),
                              manifest['settings'], normalize)
    if used != set(source):
        raise ValueError('Unused parameters in Muon checkpoint manifest')
    manifest['groups'] = [groups]
    group = copy.deepcopy(optimizer['param_groups'][0])
    layout = optimizer_layout(meta)
    keys = layout if meta.get('tied_secondary_layer_names') else LAYOUT_KEYS
    group.update({key: copy.deepcopy(layout[key]) for key in keys})
    group.pop('param_names', None)
    group.pop('tied_param_aliases', None)
    if meta.get('tied_param_aliases'):
        group['tied_param_aliases'] = dict(meta['tied_param_aliases'])
    group['params'] = list(range(len(layers)))
    return [{'state': state, 'param_groups': [copy.deepcopy(group)],
             'muon_meta': {'manifest': copy.deepcopy(manifest)}} for state in output_states]
