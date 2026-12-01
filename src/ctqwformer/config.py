"""Explicit release defaults and strict configuration validation."""
from copy import deepcopy
from pathlib import Path
import math

import yaml


DEFAULTS = {
    'dataset': {'name': 'MUTAG', 'root': 'data'},
    'model': {
        'hidden_dim': 64, 'num_layers': 2, 'heads': 4, 'dropout': .3,
        'fusion': 'cat', 'use_attention_bias': True, 'use_sequence_model': True,
        'temporal_mode': 'gru', 'dynamics': 'ctqw', 'learnable': True,
        'num_steps': 4, 'delta_t': 1., 'hamiltonian_hidden_dim': 16,
    },
    'training': {
        'epochs': 100, 'folds': 10, 'seed': 42, 'val_fraction': .1,
        'lr': .001, 'weight_decay': 0., 'batch_size': 1, 'patience': 50,
        'device': 'auto', 'threads': 1,
    },
}


def merge_config(config, overrides):
    """Merge only known sections/keys; typos must never silently change a run."""
    result = deepcopy(config)
    if not isinstance(overrides, dict):
        raise ValueError('Configuration must be a mapping')
    for section, values in overrides.items():
        if section not in DEFAULTS:
            raise ValueError(f'Unknown configuration section: {section}')
        if not isinstance(values, dict):
            raise ValueError(f'{section} must be a mapping')
        for key, value in values.items():
            if key not in DEFAULTS[section]:
                raise ValueError(f'Unknown configuration key: {section}.{key}')
            result[section][key] = value
    validate_config(result)
    return result


def validate_config(config):
    for section, values in config.items():
        if section not in DEFAULTS or not isinstance(values, dict):
            raise ValueError(f'Unknown or invalid section: {section}')
        unknown = set(values) - set(DEFAULTS[section])
        if unknown:
            raise ValueError(f'Unknown {section} keys: {sorted(unknown)}')
    if any(set(config.get(s, {})) != set(v) for s, v in DEFAULTS.items()):
        raise ValueError('Missing configuration keys; use load_config to apply defaults')
    m, t = config['model'], config['training']
    for section, keys in ((m, ('hidden_dim', 'num_layers', 'heads', 'num_steps', 'hamiltonian_hidden_dim')),
                          (t, ('epochs', 'folds', 'batch_size', 'patience', 'threads'))):
        for key in keys:
            if type(section[key]) is not int or section[key] < 1:
                raise ValueError(f'{key} must be a positive integer')
    if t['folds'] < 2:
        raise ValueError('folds must be at least 2')
    if type(t['seed']) is not int or not 0 <= t['seed'] < 2**32 - t['folds']:
        raise ValueError('seed must be a nonnegative 32-bit integer with room for fold offsets')
    for section, key in ((m, 'dropout'), (m, 'delta_t'), (t, 'lr'), (t, 'weight_decay'), (t, 'val_fraction')):
        if isinstance(section[key], bool) or not isinstance(section[key], (int, float)) or not math.isfinite(section[key]):
            raise ValueError(f'{key} must be finite and numeric')
    if m['hidden_dim'] % m['heads']:
        raise ValueError('hidden_dim must be divisible by heads')
    if not 0 <= m['dropout'] < 1 or m['delta_t'] <= 0:
        raise ValueError('dropout must be in [0,1); delta_t must be positive')
    if not 0 < t['val_fraction'] < 1 or t['lr'] <= 0 or t['weight_decay'] < 0:
        raise ValueError('Invalid val_fraction, lr or weight_decay')
    for key in ('learnable', 'use_attention_bias', 'use_sequence_model'):
        if type(m[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    for key, allowed in (('fusion', ('cat', 'sum')), ('dynamics', ('ctqw', 'heat', 'rw')),
                         ('temporal_mode', ('gru', 'mlp', 'repeated_final'))):
        if m[key] not in allowed:
            raise ValueError(f'{key} must be one of {allowed}')
    if m['dynamics'] == 'rw' and float(m['delta_t']) != int(m['delta_t']):
        raise ValueError('RW delta_t is a positive integer hop multiplier')
    if not isinstance(t['device'], str) or not isinstance(config['dataset']['name'], str):
        raise ValueError('device and dataset name must be strings')
    if not isinstance(config['dataset']['root'], (str, Path)):
        raise ValueError('dataset.root must be a path')
    return config


def load_config(path=None):
    overrides = {} if path is None else yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    return merge_config(DEFAULTS, {} if overrides is None else overrides)
