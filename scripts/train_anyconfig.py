"""
train_anyconfig.py
------------------
Train the any-configuration predictor for one protocol run and save it.

Protocols (EXPERIMENT_DESIGN.md sec. 4)
    within : site S, fold f of 5 pass folds; the pool passes are split 85/15 (train/val) by pass;
             the fold's held-out passes are the test set
    loso   : target site T; train on the other main sites (85/15 by pass per site), test on all of T

The beam -> LiDAR-azimuth map of each site is fitted on sweep frames only (every 10th frame of
the passes the run may use: training passes, or for the loso target all its passes, which is
label-free in operation because sweeps happen anyway).

Output: checkpoints/anyconfig/<run>.pt  (model, GPS normalizer, splits, beam maps, info)

Usage
    python scripts/train_anyconfig.py --protocol within --site 31 --fold 0 --seed 0
    python scripts/train_anyconfig.py --protocol loso --site 34 --seed 0
"""

import os
import sys
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import CKPT_DIR, LOGS_DIR  # noqa: E402
from j1.features import SiteFeatures  # noqa: E402
from j1.data.splits import pass_folds, pass_split  # noqa: E402
from j1.train.anyconfig_train import train_anyconfig  # noqa: E402
from j1.utils import set_seed, get_device, timestamp  # noqa: E402

MAIN_SITES = (31, 32, 33, 34)


def run_name(protocol, site, fold, seed):
    return f'{protocol}_s{site}' + (f'_f{fold}' if protocol == 'within' else '') + f'_seed{seed}'


def sweep_frames(Fs, idx, N=10):
    return idx[Fs.pos[idx] % N == 0]


def build_splits(protocol, site, fold, seed, feats):
    """Returns train_sets, val_sets, (target features, test idx)."""
    if protocol == 'within':
        Fs = feats[site]
        pool, test = pass_folds(Fs.seq, 5, seed)[fold]
        a, b, _ = pass_split(Fs.seq[pool], (0.85, 0.15, 0.0), seed)
        tr, va = pool[a], pool[b]
        Fs.fit_beam_azimuth(sweep_frames(Fs, tr)) if Fs.available['lidar'] else None
        return [(Fs, tr)], [(Fs, va)], (Fs, test)
    train_sets, val_sets = [], []
    for s in MAIN_SITES:
        if s == site:
            continue
        Fs = feats[s]
        a, b, _ = pass_split(Fs.seq, (0.85, 0.15, 0.0), seed)
        Fs.fit_beam_azimuth(sweep_frames(Fs, a)) if Fs.available['lidar'] else None
        train_sets.append((Fs, a))
        val_sets.append((Fs, b))
    T = feats[site]
    allT = np.arange(T.n)
    T.fit_beam_azimuth(sweep_frames(T, allT)) if T.available['lidar'] else None
    return train_sets, val_sets, (T, allT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', choices=['within', 'loso'], required=True)
    ap.add_argument('--site', type=int, required=True)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--device', default=None)
    ap.add_argument('--ablation', nargs='*', default=[], help='T8 ablations, see j1/train/anyconfig_train.py')
    args = ap.parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    sites = [args.site] if args.protocol == 'within' else list(MAIN_SITES)
    feats = {s: SiteFeatures(s) for s in sites}
    name = run_name(args.protocol, args.site, args.fold, args.seed) + ''.join(f'_abl-{a}' for a in sorted(args.ablation))
    os.makedirs(LOGS_DIR, exist_ok=True)
    logf = open(os.path.join(LOGS_DIR, f'train_{name}.log'), 'w')

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + '\n')
        logf.flush()

    train_sets, val_sets, (T, test) = build_splits(args.protocol, args.site, args.fold, args.seed, feats)
    log(f'{name}: train {[ (Fs.sid, len(i)) for Fs, i in train_sets]} val {[(Fs.sid, len(i)) for Fs, i in val_sets]} '
        f'test site {T.sid} {len(test)} frames | device {device}')
    model, gnorm, info = train_anyconfig(train_sets, val_sets, device, seed=args.seed, epochs=args.epochs, log=log,
                                         ablation=args.ablation)
    os.makedirs(os.path.join(CKPT_DIR, 'anyconfig'), exist_ok=True)
    torch.save(dict(state=model.state_dict(), gnorm=gnorm.state(), info=info, args=vars(args), created=timestamp(),
                    splits=dict(train={Fs.sid: i for Fs, i in train_sets}, val={Fs.sid: i for Fs, i in val_sets},
                                test={T.sid: test}),
                    beam_az={s: getattr(F_, 'beam_az', None) for s, F_ in feats.items()}),
               os.path.join(CKPT_DIR, 'anyconfig', f'{name}.pt'))
    log(f'{name}: saved (best val CE {info["best_val_ce"]:.3f})')


if __name__ == '__main__':
    main()
