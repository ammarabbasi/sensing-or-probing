"""
run_fidelity.py
---------------
Surrogate fidelity check and baseline B9 (EXPERIMENT_DESIGN.md sec. 6C, RQ3, F9).

For one trained run: take up to n_front guided configurations from its NSGA-II front
(U = 1, camera allowed) plus n_random random guided configurations of S0, train ONE MODEL PER
CONFIGURATION from scratch on the same train/val passes, and compare its test Top-1 with the
any-configuration model's test Top-1 for the same configuration.

Reports Kendall tau, Spearman rho, mean |gap| and the training time of both approaches.

Output: results/fidelity/<run>.json
Usage : python scripts/run_fidelity.py --run within_s31_f0_seed0 --n_front 10 --n_random 10
"""

import os
import sys
import json
import time
import argparse
import numpy as np
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import RESULTS_DIR  # noqa: E402
from j1.runs import load_run  # noqa: E402
from j1.select import Evaluator  # noqa: E402
from j1.config_space import restricted_space, SENSORS  # noqa: E402
from j1.train.anyconfig_train import train_anyconfig  # noqa: E402
from j1.utils import get_device, save_json, timestamp, set_seed  # noqa: E402
from scripts.run_search import cfg_from_dict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--n_front', type=int, default=10)
    ap.add_argument('--n_random', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    device = get_device(args.device)
    R = load_run(args.run, device)
    feats, sp = R['feats'], R['splits']
    train_sets = [(feats[s], i) for s, i in sp['train'].items()]
    val_sets = [(feats[s], i) for s, i in sp['val'].items()]
    (tsid, tidx), = sp['test'].items()
    available = {m: all(feats[s].available[m] for s in list(sp['train']) + [tsid]) for m in SENSORS}
    S = json.load(open(os.path.join(RESULTS_DIR, 'search', f'{args.run}.json')))
    srch = [s for s in S['searches'] if s['algo'] == 'nsga2' and s['U'] == 1 and s['allow_camera']] or \
           [s for s in S['searches'] if s['algo'] == 'nsga2' and s['U'] == 1]
    front = [cfg_from_dict(f['cfg']) for f in srch[0]['front'] if f['cfg']['pi'] == 'guided']
    rng = np.random.RandomState(args.seed)
    front = [front[i] for i in rng.permutation(len(front))[:args.n_front]]
    pool = [c for c in restricted_space(available) if c.pi == 'guided' and c.name not in {f.name for f in front}]
    rand = [pool[i] for i in rng.permutation(len(pool))[:args.n_random]]
    E_any = Evaluator(R['model'], R['gnorm'], feats[tsid], tidx, device)
    out = dict(run=args.run, created=timestamp(), records=[], any_train_seconds=sum(
        h['sec'] for h in R['info']['history']))
    for kind, cfgs in (('front', front), ('random', rand)):
        for cfg in cfgs:
            set_seed(args.seed)
            t0 = time.time()
            m, g, info = train_anyconfig(train_sets, val_sets, device, seed=args.seed, epochs=args.epochs,
                                         log=lambda *_: None, fixed=cfg)
            sec = time.time() - t0
            r_fix = Evaluator(m, g, feats[tsid], tidx, device).evaluate(cfg, keep_per_pass=False)
            r_any = E_any.evaluate(cfg, keep_per_pass=False)
            out['records'].append(dict(kind=kind, config=cfg.name, any_top1_clear=r_any['top1_clear'],
                                       fixed_top1_clear=r_fix['top1_clear'], any_top1_all=r_any['top1_all'],
                                       fixed_top1_all=r_fix['top1_all'], fixed_train_seconds=sec))
            print(f"{kind:<6} {cfg.name:<60} any {r_any['top1_clear']:.1f} fixed {r_fix['top1_clear']:.1f} ({sec:.0f}s)",
                  flush=True)
    a = np.array([r['any_top1_clear'] for r in out['records']])
    f = np.array([r['fixed_top1_clear'] for r in out['records']])
    out.update(kendall_tau=float(kendalltau(a, f)[0]), spearman=float(spearmanr(a, f)[0]),
               mean_abs_gap=float(np.abs(a - f).mean()), mean_gap_any_minus_fixed=float((a - f).mean()))
    save_json(out, os.path.join(RESULTS_DIR, 'fidelity', f'{args.run}.json'))
    print(f"Kendall tau {out['kendall_tau']:.3f} | Spearman {out['spearman']:.3f} | mean |gap| {out['mean_abs_gap']:.2f} pts",
          flush=True)


if __name__ == '__main__':
    main()
