"""
run_switch.py
-------------
Switching placement 'switchF' (extension family, results finding of 2026-12-02): the sensors guide the
probes only in the first F frames of a vehicle pass (track acquisition), then the BS falls back to
radio-only tracking and the sensors are switched off (duty cycle in the energy model, costs.energy).

For one trained run, a grid is evaluated on the VALIDATION passes (selection) and the TEST passes
(reporting), together with the matching always-guided and radio-only configurations, so the
comparison is self-contained:
    sensors : every available subset that contains GPS (full rate and resolution) + no sensors
    K       : 2, 4, 8, 16      N : 10, 20, 50      F : 5, 10, 20

Adaptive probing family (added 2026-12-02, makes baseline B8 / arXiv 2603.24024 a special case of the
search space): per frame, probe the smallest top-k set of the predictor whose softmax mass reaches tau
(k <= 16), for every subset above x N x tau in TAUS. Costs use the mean number of probes actually used.
Keys of these configurations: '<name>|tau<tau>'.

Output: results/switch/<run>.json
Usage : python scripts/run_switch.py --run within_s31_f0_seed0
"""

import os
import sys
import time
import argparse
import itertools
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import RESULTS_DIR  # noqa: E402
from j1.runs import load_run  # noqa: E402
from j1.select import Evaluator, bootstrap_ci  # noqa: E402
from j1.config_space import make, SENSORS, SWITCH_F  # noqa: E402
from j1.search.moo import ScoreCache  # noqa: E402
from j1.utils import get_device, save_json, timestamp  # noqa: E402

K_GRID = (2, 4, 8, 16)
N_GRID = (10, 20, 50)
TAUS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)


def grid(available):
    others = [m for m in SENSORS if m != 'gps' and available.get(m, False)]
    subsets = [()]
    if available.get('gps', False):
        subsets += [('gps',) + c for r in range(len(others) + 1) for c in itertools.combinations(others, r)]
    out = []
    for K in K_GRID:
        for N in N_GRID:
            out.append(make((), K, N, 'track', available=available))
            for sub in subsets:
                out.append(make(sub, K, N, 'guided', available=available))
                out += [make(sub, K, N, f'switch{F}', available=available) for F in SWITCH_F]
    seen, uniq = set(), []
    for c in out:
        if c.name not in seen:
            seen.add(c.name)
            uniq.append(c)
    return uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    t0 = time.time()
    device = get_device(args.device)
    R = load_run(args.run, device)
    feats, sp = R['feats'], R['splits']
    E_val = [Evaluator(R['model'], R['gnorm'], feats[s], idx, device) for s, idx in sp['val'].items()]
    (tsid, tidx), = sp['test'].items()
    E_test = Evaluator(R['model'], R['gnorm'], feats[tsid], tidx, device)
    available = {m: all(feats[s].available[m] for s in list(sp['val']) + [tsid]) for m in SENSORS}
    cache = ScoreCache(E_val)
    cfgs = grid(available)
    val, test = {}, {}
    for c in cfgs:
        rec = cache.score(c)
        val[c.name] = {k: (v.as_dict() if k == 'cfg' else v) for k, v in rec.items()}
        r = E_test.evaluate(c)
        r['top1_clear_ci'] = bootstrap_ci(r['per_pass'], 0, 1)
        r.pop('loss_hist', None)
        r.pop('dist_hist', None)
        test[c.name] = r
    # adaptive probing (tau): pooled over the validation sites, frame-weighted like ScoreCache
    others = [m for m in SENSORS if m != 'gps' and available.get(m, False)]
    subsets = [()] + ([('gps',) + c for r in range(len(others) + 1) for c in itertools.combinations(others, r)]
                      if available.get('gps', False) else [])
    for sub in subsets:
        for N in N_GRID:
            c = make(sub, 0, N, 'guided', available=available)
            for tau in TAUS:
                key = f'{c.name}|tau{tau}'
                rs = [E.evaluate(c, tau=tau, keep_per_pass=False) for E in E_val]
                wa = np.array([r['n_all'] for r in rs], float)
                wc = np.array([r['n_clear'] if not np.isnan(r['top1_clear']) else 0 for r in rs], float)
                if wc.sum() == 0:
                    wc, tc = wa, [r['top1_all'] for r in rs]
                else:
                    tc = np.nan_to_num([r['top1_clear'] for r in rs])
                val[key] = dict(cfg=rs[0]['cfg'], tau=tau, K_mean=float(np.dot(wa, [r['cfg']['K'] for r in rs]) / wa.sum()),
                                top1_clear=float(np.dot(wc, tc) / wc.sum()),
                                top1_all=float(np.dot(wa, [r['top1_all'] for r in rs]) / wa.sum()),
                                loss_db=float(np.dot(wa, [r['loss_db'] for r in rs]) / wa.sum()),
                                flops=rs[0]['flops'], infer_ms=rs[0]['infer_ms'], duty=1.0)
                r = E_test.evaluate(c, tau=tau)
                r['top1_clear_ci'] = bootstrap_ci(r['per_pass'], 0, 1)
                r['K_mean'] = r['cfg']['K']
                r.pop('loss_hist', None)
                r.pop('dist_hist', None)
                test[key] = r
    out = dict(run=args.run, taus=list(TAUS), created=timestamp(), available=available, n_configs=len(cfgs),
               switch_F=list(SWITCH_F), K_grid=list(K_GRID), N_grid=list(N_GRID), val=val, test=test,
               seconds=time.time() - t0)
    path = os.path.join(RESULTS_DIR, 'switch', f'{args.run}.json')
    save_json(out, path)
    print(f'saved {path}: {len(cfgs)} configurations in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
