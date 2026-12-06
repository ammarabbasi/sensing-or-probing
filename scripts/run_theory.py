"""
run_theory.py
-------------
Site diagnostics and theory checks (EXPERIMENT_DESIGN.md sec. 0 and 7; T2, F4, F5).

Per site (all passes, no model):
    LiDAR calib.    : label-free azimuth offset/sign, occupancy at the GPS cell vs a random offset (31-34)
    label quality   : peak-to-median quantiles, clear-frame fraction at 2/3/4 dB, best-vs-2nd gap
    drift           : distribution of D_t, lag-1 autocorrelation (checks the i.i.d. assumption)
    tracking grid   : empirical radio-only tracking Top-1 (all and clear frames) over K x N
    theory          : Prop. 1 bound and Prop. 1' (Markov drift) prediction over the same grid

Output: results/theory/site<sid>.json

Usage: python scripts/run_theory.py --sites 9 31 32 33 34 35
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import RESULTS_DIR  # noqa: E402
from j1.features import SiteFeatures, R_BIN, A_BIN, NR, NA  # noqa: E402
from j1.config import SCENARIOS  # noqa: E402
from j1.select import Evaluator  # noqa: E402
from j1.config_space import make  # noqa: E402
from j1 import theory  # noqa: E402
from j1.utils import save_json, timestamp  # noqa: E402

K_GRID = (0, 2, 4, 8, 16)
N_GRID = (5, 10, 20, 50)


def radio_only_evaluator(Fs):
    E = Evaluator.__new__(Evaluator)
    E.Fs, E.passes, E.model, E.cache, E._lat, E._flops = Fs, Fs.pass_frames, None, {}, None, {}
    E.idx = np.concatenate(Fs.pass_frames)
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', type=int, nargs='+', default=[9, 31, 32, 33, 34, 35])
    args = ap.parse_args()
    for sid in args.sites:
        Fs = SiteFeatures(sid, load_sensors=False)
        s = np.sort(Fs.power_db[Fs.finite], 1)[:, ::-1]
        out = dict(site=sid, created=timestamp(), n=int(Fs.n), passes=len(Fs.pass_frames),
                   finite=float(Fs.finite.mean()), label_matches_power=Fs.label_matches_power,
                   peak_to_median_q=dict(zip(['p10', 'p25', 'p50', 'p75', 'p90'],
                                             np.percentile(Fs.peak_to_median_db[Fs.finite], [10, 25, 50, 75, 90]).tolist())),
                   clear_frac={str(t): float((Fs.finite & (Fs.peak_to_median_db >= t)).mean()) for t in (2, 3, 4)},
                   best_minus_second_db_median=float(np.median(s[:, 0] - s[:, 1])),
                   majority_top1=float(100 * np.bincount(Fs.y, minlength=64).max() / Fs.n))
        D = theory.drift(Fs)
        out['drift_hist'] = {int(k): int(v) for k, v in zip(*np.unique(np.clip(D, -10, 10), return_counts=True))}
        out['drift_autocorr_lag1'] = theory.drift_autocorr(Fs)
        T, p0 = theory.drift_transition(Fs)
        E = radio_only_evaluator(Fs)
        y, clr, fin = Fs.y[E.idx], Fs.clear[E.idx], Fs.finite[E.idx]
        grid = []
        for K in K_GRID:
            for N in N_GRID:
                ch, _ = E.run(make((), K, N, 'track'))
                hit = ch == y
                grid.append(dict(K=K, N=N, emp_all=100 * float(hit[fin].mean()),
                                 emp_clear=100 * float(hit[clr].mean()) if clr.any() else None,
                                 prop1=100 * theory.prop1_bound(theory.q_window(D, K), N),
                                 prop1_markov=theory.prop1_markov(T, p0, K, N)))
        out['tracking_grid'] = grid
        err = np.array([g['prop1_markov'] - g['emp_all'] for g in grid])
        out['prop1_markov_mae'] = float(np.abs(err).mean())
        out['prop1_is_lower_bound'] = bool(all(g['prop1'] <= g['emp_all'] + 1e-6 for g in grid))
        if SCENARIOS[sid].get('lidar') and sid != 9:          # LiDAR self-calibration (method section)
            Ff = SiteFeatures(sid)
            if Ff.available['lidar']:
                c = Ff.lidar_calib
                sub = np.arange(0, Ff.n, 5)
                ri = np.clip((Ff.gps_dist[sub] / R_BIN).astype(int), 0, NR - 1)
                rng = np.random.RandomState(0)
                base = []
                for _ in range(50):                            # occupancy at a random azimuth offset
                    ai = (((c['sign'] * Ff.gps_bear[sub] + rng.randint(0, 360)) % 360) / A_BIN).astype(int) % NA
                    base.append(float((Ff.lidar[sub, ri, ai] > 0).mean()))
                out['lidar_calibration'] = dict(c, random_offset_occupancy_mean=float(np.mean(base)),
                                                random_offset_occupancy_p95=float(np.percentile(base, 95)))
            del Ff
        save_json(out, os.path.join(RESULTS_DIR, 'theory', f'site{sid}.json'))
        print(f"site {sid}: clear(3dB) {out['clear_frac']['3']:.2f} | autocorr {out['drift_autocorr_lag1']:.2f} | "
              f"Prop1' MAE {out['prop1_markov_mae']:.1f} pts | Prop1 lower bound holds: {out['prop1_is_lower_bound']}",
              flush=True)


if __name__ == '__main__':
    main()
