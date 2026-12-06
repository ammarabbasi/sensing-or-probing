"""
runs.py
-------
Reload a trained any-configuration run (scripts/train_anyconfig.py) with its data splits.
"""

import os
import numpy as np
import torch

from j1.config import CKPT_DIR
from j1.features import SiteFeatures
from j1.models.anyconfig import AnyConfigNet
from j1.train.anyconfig_train import GPSNorm


class _Norm(GPSNorm):
    def __init__(self, st):
        self.mu, self.sd = np.asarray(st['mu']), np.asarray(st['sd'])


def load_run(name, device, feats=None):
    ck = torch.load(os.path.join(CKPT_DIR, 'anyconfig', f'{name}.pt'), map_location='cpu', weights_only=False)
    model = AnyConfigNet()
    model.load_state_dict(ck['state'])
    model.ablation = tuple(ck['info'].get('ablation', ()))
    model.to(device).eval()
    feats = feats if feats is not None else {}
    for sid, baz in ck['beam_az'].items():
        if sid not in feats:
            feats[sid] = SiteFeatures(sid)
        if baz is not None:
            feats[sid].set_beam_azimuth(baz)
    return dict(model=model, gnorm=_Norm(ck['gnorm']), feats=feats, splits=ck['splits'], info=ck['info'],
                args=ck['args'], name=name)
