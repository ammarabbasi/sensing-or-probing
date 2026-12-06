"""
run_baselines.py
----------------
Baselines B0-B11 (EXPERIMENT_DESIGN.md sec. 8 and sec. 0) on the TEST passes of one trained run,
with the same frames, sweeps and metrics as the searched configurations.

    B0  full 64-beam sweep every frame (analytic: Top-1 = 100, O = U)
    B1  hold the last sweep beam (track, K = 0)
    B2  K beams around the last sweep beam (sweepwin)
    B2t radio-only tracking: K beams around the previously chosen beam (track)
    B3  NR-like refinement: track K = 8, N = 10
    B4  radar-only, B5 GPS-only, B6 camera-only, B7 all sensors (guided; K = 0 is the pure
        prediction setting of the literature)
    B8  adaptive probing with the multimodal prior (arXiv 2603.24024, simplified; tau sweep)
    B11 beam-history model without sensors (guided, no sensors)
B9 (one model per configuration) is in run_fidelity.py; B10 (weighted sum) is run_search --algos wsum.

Output: results/baselines/<run>.json

Usage: python scripts/run_baselines.py --run within_s31_f0_seed0
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import RESULTS_DIR  # noqa: E402
from j1.runs import load_run  # noqa: E402
from j1.select import Evaluator, bootstrap_ci  # noqa: E402
from j1.config_space import make, SENSORS  # noqa: E402
from j1.utils import get_device, save_json, timestamp  # noqa: E402
from j1 import costs  # noqa: E402

K_GRID = (0, 2, 4, 8, 16)
N_GRID = (5, 10, 20, 50)


def baseline_list(available):
    out = []
    for N in N_GRID:
        out.append(('B1', make((), 0, N, 'track')))
        for K in K_GRID[1:]:
            out.append(('B2', make((), K, N, 'sweepwin')))
            out.append(('B2t', make((), K, N, 'track')))
    out.append(('B3', make((), 8, 10, 'track')))
    groups = {'B4': ('radar',), 'B5': ('gps',), 'B6': ('camera',),
              'B7': tuple(m for m in SENSORS if available[m]), 'B11': ()}
    for b, sens in groups.items():
        if not all(available[m] for m in sens):
            continue
        for N in N_GRID:
            for K in K_GRID:
                out.append((b, make(sens, K, N, 'guided')))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--sigmas', type=float, nargs='+', default=[0.0, 0.5, 1.0])
    ap.add_argument('--taus', type=float, nargs='+', default=[0.5, 0.7, 0.8, 0.9, 0.95])
    ap.add_argument('--device', default=None)
    args = ap.parse_args()
    device = get_device(args.device)
    R = load_run(args.run, device)
    (tsid, tidx), = R['splits']['test'].items()
    Fs = R['feats'][tsid]
    available = {m: all(R['feats'][s].available[m] for s in list(R['splits']['train']) + [tsid]) for m in SENSORS}
    E = Evaluator(R['model'], R['gnorm'], Fs, tidx, device)
    recs = []
    for sigma in args.sigmas:
        recs.append(dict(baseline='B0', config='full_sweep_every_frame', sigma_db=sigma, top1_clear=100.0,
                         top1_all=100.0, loss_db=0.0, overhead=1.0, energy_j=costs.c('E_beam') * 64,
                         latency_ms=64 * costs.c('T_sym_ms')))
        for b, cfg in baseline_list(available):
            r = E.evaluate(cfg, sigma_db=sigma)
            r['baseline'] = b
            r['top1_clear_ci'] = bootstrap_ci(r['per_pass'], 0, 1)
            recs.append(r)
        for sens_name, sens in (('B8_all', tuple(m for m in SENSORS if available[m])), ('B8_gps', ('gps',))):
            for N in (10, 50):
                for tau in args.taus:
                    r = E.evaluate(make(sens, 0, N, 'guided'), sigma_db=sigma, tau=tau)
                    r['baseline'] = sens_name
                    r['top1_clear_ci'] = bootstrap_ci(r['per_pass'], 0, 1)
                    recs.append(r)
        print(f'sigma {sigma}: {len(recs)} baseline records', flush=True)
    path = os.path.join(RESULTS_DIR, 'baselines', f'{args.run}.json')
    save_json(dict(run=args.run, created=timestamp(), available=available, records=recs), path)
    print(f'saved {path}', flush=True)


if __name__ == '__main__':
    main()
