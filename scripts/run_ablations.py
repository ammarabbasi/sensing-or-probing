"""
run_ablations.py
----------------
Model ablations (EXPERIMENT_DESIGN.md sec. 10, table T8) on fold 0 / seed 0 of one site.

For each ablation in --ablations: train the ablated any-configuration model (train_anyconfig.py
--ablation X, same split), then score the main and the ablated model on the SAME test
configurations: all guided configurations of S0 plus n_random random guided configurations of
the full space (covers reduced rates/resolutions). Reports per model: mean Top-1 (clear) over the
configuration set, mean paired difference to the main model, a Wilcoxon signed-rank p-value over
configurations, and the test hypervolume of the resulting front (U = 1).

Search-level ablations (placement fixed to track, 3 vs 4 objectives, algorithm swap) are computed
from the exported CSVs by make_paper.py (Table IV).

Output: results/ablations/<run>.json
Usage : python scripts/run_ablations.py --site 31
"""

import os
import sys
import argparse
import subprocess
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from j1.config import RESULTS_DIR, CKPT_DIR  # noqa: E402
from j1.runs import load_run  # noqa: E402
from j1.select import Evaluator  # noqa: E402
from j1.config_space import restricted_space, decode, UPPER, SENSORS  # noqa: E402
from j1.search.moo import objectives, pareto, front_metrics  # noqa: E402
from j1.utils import get_device, save_json, timestamp  # noqa: E402

ABLATIONS = ('no_cfg', 'no_stale', 'no_prev', 'no_userfocus', 'soft')


def config_set(available, n_random, seed=0):
    cfgs = [c for c in restricted_space(available) if c.pi == 'guided']
    names = {c.name for c in cfgs}
    rng = np.random.RandomState(seed)
    xu = UPPER.copy()
    xu[-1] = 1
    while n_random > 0:
        g = rng.randint(0, xu + 1)
        g[-1] = 1                                      # guided
        c = decode(g, available)
        if c.pi == 'guided' and c.name not in names:
            cfgs.append(c)
            names.add(c.name)
            n_random -= 1
    return cfgs


def score(run, cfgs, device):
    R = load_run(run, device)
    (tsid, tidx), = R['splits']['test'].items()
    E = Evaluator(R['model'], R['gnorm'], R['feats'][tsid], tidx, device)
    out = {}
    for c in cfgs:
        r = E.evaluate(c, keep_per_pass=False)
        out[c.name] = dict(cfg=c, top1_clear=r['top1_clear'] if r['n_clear'] else r['top1_all'],
                           top1_all=r['top1_all'], flops=r['flops'], infer_ms=r['infer_ms'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', type=int, required=True)
    ap.add_argument('--ablations', nargs='+', default=list(ABLATIONS))
    ap.add_argument('--n_random', type=int, default=100)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    device = get_device(args.device)
    main_run = f'within_s{args.site}_f0_seed0'
    for a in args.ablations:
        if not os.path.exists(os.path.join(CKPT_DIR, 'anyconfig', f'{main_run}_abl-{a}.pt')):
            subprocess.run([sys.executable, 'scripts/train_anyconfig.py', '--protocol', 'within', '--site',
                            str(args.site), '--fold', '0', '--seed', '0', '--epochs', str(args.epochs),
                            '--ablation', a], cwd=os.path.join(HERE, '..'), check=True)
    R0 = load_run(main_run, device)
    (tsid, _), = R0['splits']['test'].items()
    available = {m: R0['feats'][tsid].available[m] for m in SENSORS}
    cfgs = config_set(available, args.n_random)
    base = score(main_run, cfgs, device)
    track_front = None
    out = dict(site=args.site, created=timestamp(), n_configs=len(cfgs), models={})
    for name, run in [('main', main_run)] + [(a, f'{main_run}_abl-{a}') for a in args.ablations]:
        sc = base if name == 'main' else score(run, cfgs, device)
        keys = list(base)
        a = np.array([sc[k]['top1_clear'] for k in keys])
        b = np.array([base[k]['top1_clear'] for k in keys])
        F = np.stack([objectives(sc[k], 1) for k in keys])
        hv = front_metrics(F[pareto(F)], F[pareto(F)], 1)['hv']
        p = None if name == 'main' else float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
        out['models'][name] = dict(mean_top1_clear=float(a.mean()), mean_diff_vs_main=float((a - b).mean()),
                                   wilcoxon_p=p, test_hv_u1=hv,
                                   per_config={k: sc[k]['top1_clear'] for k in keys})
        print(f"{name:<14} mean Top-1 {a.mean():.2f}  diff {(a - b).mean():+.2f}  p {p}  HV {hv:.4f}", flush=True)
    save_json(out, os.path.join(RESULTS_DIR, 'ablations', f'{main_run}.json'))


if __name__ == '__main__':
    main()
