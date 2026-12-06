"""
run_literature.py
-----------------
Literature-comparable runs for table T11: current-beam prediction from the CURRENT sensors only
(no sweep cue, no previous beam, no probing), one model per sensor set (fixed configuration,
ablation 'no_cue'), scored on all test frames with Top-1..5 and DBA, like most published work.

Protocols
    random    : frame-level random split 70/20/10 (TCOM-style; neighbouring frames leak, shown on purpose)
    pass      : the within-site pass split of fold 0 (our protocol)
    challenge : train on Scenarios 32-34 (85/15 by pass), test on all of Scenario 31 (unseen site)

Output: results/literature/<protocol>_s<site>.json
Usage : python scripts/run_literature.py --protocols random pass challenge
"""

import os
import sys
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import RESULTS_DIR  # noqa: E402
from j1.features import SiteFeatures  # noqa: E402
from j1.data.splits import random_split, pass_folds, pass_split  # noqa: E402
from j1.config_space import make  # noqa: E402
from j1.train.anyconfig_train import train_anyconfig, make_batch, fixed_configs  # noqa: E402
from j1.eval.metrics import topk_accuracy, dba_score  # noqa: E402
from j1.utils import get_device, save_json, timestamp, set_seed  # noqa: E402

SENSOR_SETS = [('gps',), ('camera',), ('lidar',), ('radar',), ('gps', 'camera'), ('gps', 'lidar'),
               ('gps', 'lidar', 'camera', 'radar')]


def sweep10(Fs, idx):
    return idx[Fs.pos[idx] % 10 == 0]


@torch.no_grad()
def predict(model, gnorm, Fs, idx, cfg, device, bs=256):
    model.eval()
    rng = np.random.RandomState(0)
    out = []
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        batch, _ = make_batch(Fs, b, fixed_configs(len(b), cfg), rng, gnorm, device, ('no_cue',))
        out.append(model(batch).cpu().numpy())
    return np.concatenate(out)


def run(protocol, site, feats, device, epochs, seed):
    if protocol == 'challenge':
        train_sets, val_sets = [], []
        for s in (32, 33, 34):
            a, b, _ = pass_split(feats[s].seq, (0.85, 0.15, 0.0), seed)
            feats[s].fit_beam_azimuth(sweep10(feats[s], a))
            train_sets.append((feats[s], a))
            val_sets.append((feats[s], b))
        T = feats[31]
        test = np.arange(T.n)
        T.fit_beam_azimuth(sweep10(T, test))
    else:
        T = feats[site]
        if protocol == 'random':
            tr, va, test = random_split(T.n, (0.7, 0.2, 0.1), seed)
        else:
            pool, test = pass_folds(T.seq, 5, seed)[0]
            a, b, _ = pass_split(T.seq[pool], (0.85, 0.15, 0.0), seed)
            tr, va = pool[a], pool[b]
        T.fit_beam_azimuth(sweep10(T, tr))
        train_sets, val_sets = [(T, tr)], [(T, va)]
    test = test[T.finite[test]]
    recs = []
    for sens in SENSOR_SETS:
        if not all(T.available[m] and all(F_.available[m] for F_, _ in train_sets) for m in sens):
            continue
        cfg = make(sens, 0, 10, 'guided')
        set_seed(seed)
        model, gnorm, info = train_anyconfig(train_sets, val_sets, device, seed=seed, epochs=epochs,
                                             log=lambda *_: None, fixed=cfg, ablation=('no_cue',))
        S = predict(model, gnorm, T, test, cfg, device)
        y = T.y[test]
        tk = topk_accuracy(S, y)
        clr = T.clear[test]
        r = dict(protocol=protocol, site=T.sid, sensors='+'.join(sens), n=int(len(y)), dba=dba_score(S, y), **tk,
                 top1_clear=topk_accuracy(S[clr], y[clr])['top1'] if clr.any() else None,
                 train_seconds=sum(h['sec'] for h in info['history']))
        recs.append(r)
        print(f"{protocol:<9} site {T.sid} {r['sensors']:<26} Top-1 {tk['top1']:.1f} Top-3 {tk['top3']:.1f} "
              f"Top-5 {tk['top5']:.1f} DBA {r['dba']:.3f}", flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocols', nargs='+', default=['random', 'pass', 'challenge'])
    ap.add_argument('--sites', type=int, nargs='+', default=[31, 32, 33, 34])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    device = get_device(args.device)
    feats = {}
    for protocol in args.protocols:
        sites = [31] if protocol == 'challenge' else args.sites
        for site in sites:
            path = os.path.join(RESULTS_DIR, 'literature', f'{protocol}_s{site}_seed{args.seed}.json')
            if os.path.exists(path):
                continue
            need = (31, 32, 33, 34) if protocol == 'challenge' else (site,)
            for s in need:
                if s not in feats:
                    feats[s] = SiteFeatures(s)
            recs = run(protocol, site, feats, device, args.epochs, args.seed)
            save_json(dict(created=timestamp(), protocol=protocol, site=site, seed=args.seed, records=recs), path)


if __name__ == '__main__':
    main()
