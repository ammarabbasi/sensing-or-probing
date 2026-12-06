"""
utils.py
--------
Seeding, device selection and result saving.
"""

import os
import json
import random
import hashlib
import datetime
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer=None):
    """prefer: 'cuda' | 'mps' | 'cpu' | None (auto: cuda > mps > cpu)."""
    if prefer == 'cpu':
        return torch.device('cpu')
    if (prefer in (None, 'cuda')) and torch.cuda.is_available():
        return torch.device('cuda')
    if (prefer in (None, 'mps')) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def config_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=_to_builtin)


def _to_builtin(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def timestamp():
    return datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
