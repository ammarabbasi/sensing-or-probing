"""
run_search.py
-------------
Multi-objective configuration search for one trained run (EXPERIMENT_DESIGN.md sec. 6B, RQ4/5/8).

1. Search on the VALIDATION passes (within: the site's val passes; loso: val passes of the
   training sites) for every user load U and privacy setting (camera allowed / not).
2. Exhaustive restricted space S0 (sensors x K x N x placement) on validation = reference front (IGD).
3. Re-score every front configuration, the S0 configurations and the knee / operator-rule
   picks on the TEST passes (full metrics + pass-level bootstrap CIs).

Output: results/search/<run>.json

Usage
    python scripts/run_search.py --run within_s31_f0_seed0 --algos nsga2
    python scripts/run_search.py --run within_s31_f0_seed0 --algos nsga2 nsga3 moead smsemoa random wsum --runs 30
"""

import os
import sys
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import RESULTS_DIR  # noqa: E402
from j1.runs import load_run  # noqa: E402
from j1.select import Evaluator, bootstrap_ci  # noqa: E402
from j1.config_space import restricted_space, Config, SENSORS  # noqa: E402
from j1.search.moo import ScoreCache, run_moo, objectives, pareto, front_metrics, knee_point, \
    min_cost_at_accuracy  # noqa: E402
from j1.utils import get_device, save_json, timestamp  # noqa: E402


def cfg_from_dict(d):
    return Config(tuple(d['sensors']), tuple(d['decim']), tuple(d['res']), d['K'], d['N'], d['pi'])


def test_record(E_list, cfg, sigma):
    rs = [E.evaluate(cfg, sigma_db=sigma) for E in E_list]
    r = rs[0]
    if len(rs) > 1:
        raise ValueError('one test site per run')
    r['top1_clear_ci'] = bootstrap_ci(r['per_pass'], 0, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--algos', nargs='+', default=['nsga2'])
    ap.add_argument('--U', type=int, nargs='+', default=[1, 5, 20, 50])
    ap.add_argument('--pop', type=int, default=48)
    ap.add_argument('--gens', type=int, default=60)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--runs', type=int, default=1, help='independent search runs per algorithm (seeds seed..seed+runs-1)')
    ap.add_argument('--sigma', type=float, default=0.0)
    ap.add_argument('--device', default=None)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    device = get_device(args.device)
    R = load_run(args.run, device)
    feats, sp = R['feats'], R['splits']
    E_val = [Evaluator(R['model'], R['gnorm'], feats[s], idx, device) for s, idx in sp['val'].items()]
    (tsid, tidx), = sp['test'].items()
    E_test = [Evaluator(R['model'], R['gnorm'], feats[tsid], tidx, device)]
    available = {m: all(feats[s].available[m] for s in list(sp['val']) + [tsid]) for m in SENSORS}
    cache = ScoreCache(E_val, args.sigma)
    out = dict(run=args.run, created=timestamp(), args=vars(args), available=available, searches=[], test={})

    # exhaustive restricted space on validation (reference) ---------------------------------
    t0 = time.time()
    S0 = restricted_space(available)
    S0_rec = [cache.score(c) for c in S0]
    out['S0_val_seconds'] = time.time() - t0
    print(f'S0: {len(S0)} configs scored on validation in {out["S0_val_seconds"]:.0f}s', flush=True)

    test_cache = {}

    def on_test(cfg):
        if cfg.name not in test_cache:
            test_cache[cfg.name] = test_record(E_test, cfg, args.sigma)
        return test_cache[cfg.name]

    for U in args.U:
        for allow_cam in ([True, False] if available['camera'] else [False]):
            S0_ok = [r for r in S0_rec if allow_cam or not r['cfg'].on('camera')]
            F0 = np.stack([objectives(r, U) for r in S0_ok])
            ref = F0[pareto(F0)]
            for algo, run_i in [(a, i) for a in args.algos for i in range(args.runs)]:
                res = run_moo(cache, available, U, allow_cam, algo, args.pop, args.gens, args.seed + run_i)
                res['run_index'] = run_i
                Ff = np.array([f['F'] for f in res['front']])
                res.update(front_metrics(Ff, ref, U))
                res['S0_hv'] = front_metrics(ref, ref, U)['hv']
                k = knee_point(Ff, U)
                res['knee'] = res['front'][k]['config']
                recs = [cache.score(cfg_from_dict(f['cfg'])) for f in res['front']]
                res['rule_energy'] = res['front'][min_cost_at_accuracy(recs, U, 1.0, 'energy_j')]['config']
                res['rule_overhead'] = res['front'][min_cost_at_accuracy(recs, U, 1.0, 'overhead')]['config']
                if run_i == 0:                         # test-set scoring of the first run's front only
                    for f in res['front']:
                        on_test(cfg_from_dict(f['cfg']))
                out['searches'].append(res)
                print(f"U={U:<3} camera={allow_cam!s:<5} {algo:<8} run {run_i:2d} front {len(res['front']):3d} HV {res['hv']:.4f} "
                      f"(S0 {res['S0_hv']:.4f}) IGD {res['igd']:.4f} evals {res['n_unique_evals']} "
                      f"{res['wall_s']:.0f}s | knee {res['knee']}", flush=True)
    for c in S0:
        on_test(c)
    out['test'] = {k: {kk: vv for kk, vv in v.items()} for k, v in test_cache.items()}
    out['val'] = {k: {kk: (vv.as_dict() if kk == 'cfg' else vv) for kk, vv in v.items()} for k, v in cache.memo.items()}
    path = os.path.join(RESULTS_DIR, 'search', f'{args.run}{args.tag}.json')
    save_json(out, path)
    print(f'saved {path} ({len(cache.memo)} val configs, {len(test_cache)} test configs)', flush=True)


if __name__ == '__main__':
    main()
