"""
test_reporting.py
-----------------
End-to-end check of the reporting chain on SYNTHETIC results (light, seconds):
    fake results/*.json  ->  scripts/export_csv.py  ->  results/csv/*.csv  ->  make_paper.py + make_supp.py
Everything is written to a temporary folder; nothing in the real results or manuscript is touched.
Run: python tests/test_reporting.py
"""

import os
import sys
import json
import tempfile
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
SITES = (31, 32, 33, 34)
rng = np.random.RandomState(0)


def cfg(sensors=(), K=0, N=10, pi='guided'):
    s = [int(m in sensors) for m in ('gps', 'lidar', 'camera', 'radar')]
    return dict(sensors=s, decim=[1, 1, 1, 1], res=[0, 0.5, 7, 256], K=K, N=N, pi=pi)


def name(c):
    on = [m for m, v in zip(('gps', 'lidar', 'camera', 'radar'), c['sensors']) if v]
    return '|'.join(['+'.join(on) if on else 'none', f"K{c['K']}", f"N{c['N']}", c['pi']] +
                    [f'{m}:d1q{q}' for m, q, v in zip(('gps', 'lidar', 'camera', 'radar'), c['res'], c['sensors']) if v])


def rec(c, base=None, tau=None, sigma=0.0):
    t1 = float(np.clip(40 + 6 * c['K'] + 10 * sum(c['sensors']) + rng.randn() * 2, 0, 100))
    r = dict(config=name(c), cfg=c, sigma_db=sigma, tau=tau, top1_clear=t1, top1_all=t1 - 3, top1_clear2=t1 - 1,
             top1_clear4=t1 + 1, top1_first10=t1 - 5, loss_db=0.1, loss_db_clear=0.05, outage_1db=1.0, outage_3db=0.2,
             lost_run=1.5, n_clear=100, n_all=300, flops=1e5 * sum(c['sensors']), infer_ms=0.1, latency_ms=10.0,
             overhead=(64 + (c['N'] - 1) * c['K']) / (64 * c['N']), energy_j=0.01, model_top1=30.0, model_top3=60.0,
             model_top5=75.0, model_dba=0.6, loss_hist=list(rng.randint(0, 50, 44)), top1_clear_ci=[t1 - 2, t1 + 2])
    if base:
        r['baseline'] = base
    return r


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, 'w'), default=lambda o: o.item() if hasattr(o, 'item') else list(o))


def make_results(out):
    R = os.path.join(out, 'results')
    pool = [cfg((), K, N, 'track') for K in (0, 2, 4, 8, 16) for N in (5, 10, 20, 50)]
    pool += [cfg(s, K, N) for s in ((), ('gps',), ('gps', 'lidar'), ('lidar',), ('camera',), ('radar',),
                                    ('gps', 'lidar', 'camera', 'radar')) for K in (0, 2, 4, 8, 16) for N in (5, 10, 20, 50)]
    runs = [f'within_s{s}_f{f}_seed0' for s in SITES for f in range(5)] + [f'loso_s{s}_seed0' for s in SITES]
    for run in runs:
        test = {name(c): rec(c) for c in pool}
        val = {k: dict(cfg=v['cfg'], top1_clear=v['top1_clear'], top1_all=v['top1_all'], loss_db=0.1, flops=v['flops'],
                       infer_ms=0.1) for k, v in test.items()}
        picks = list(test)[25:28]
        searches = [dict(algo='nsga2', U=U, allow_camera=True, run_index=0, hv=1.3, igd=0.05, S0_hv=1.31,
                         n_unique_evals=500, n_evals=2880, wall_s=40.0, hv_trace=list(np.linspace(1, 1.3, 60)),
                         knee=picks[0], rule_energy=picks[1], rule_overhead=picks[2],
                         front=[dict(config=k, cfg=test[k]['cfg'], F=[100 - test[k]['top1_clear'], 0.1, 0.01, 10])
                                for k in picks]) for U in (1, 20)]
        write(os.path.join(R, 'search', f'{run}.json'), dict(run=run, searches=searches, test=test, val=val))
        brecs = [dict(baseline='B0', config='full_sweep_every_frame', sigma_db=0.0, top1_clear=100.0, top1_all=100.0,
                      loss_db=0.0, overhead=1.0, energy_j=5e-4, latency_ms=0.6)]
        for sig in (0.0, 0.5, 1.0):
            for N in (10, 50):
                brecs.append(rec(cfg((), 0, N, 'track'), 'B1', sigma=sig))
                for K in (2, 4, 8):
                    brecs.append(rec(cfg((), K, N, 'track'), 'B2t', sigma=sig))
                for b, s in (('B4', ('radar',)), ('B5', ('gps',)), ('B6', ('camera',)), ('B11', ()),
                             ('B7', ('gps', 'lidar', 'camera', 'radar'))):
                    for K in (0, 4):
                        brecs.append(rec(cfg(s, K, N), b, sigma=sig))
                for b, s in (('B8_gps', ('gps',)), ('B8_all', ('gps', 'lidar', 'camera', 'radar'))):
                    brecs.append(rec(cfg(s, 0, N), b, tau=0.9, sigma=sig))
            brecs.append(rec(cfg((), 8, 10, 'track'), 'B3', sigma=sig))
        write(os.path.join(R, 'baselines', f'{run}.json'), dict(run=run, records=brecs))
    for s in SITES:
        searches = []
        for algo in ('nsga2', 'nsga3', 'moead', 'smsemoa', 'random', 'wsum'):
            for i in range(30):
                hv = 1.3 + 0.01 * rng.randn() - (0.03 if algo in ('random', 'wsum') else 0)
                searches.append(dict(algo=algo, U=1, allow_camera=True, run_index=i, hv=hv, igd=0.05, S0_hv=1.31,
                                     n_unique_evals=500, n_evals=2880, wall_s=30.0, knee='a', rule_energy='a',
                                     rule_overhead='a', hv_trace=list(np.linspace(1.0, hv, 60)), front=[]))
        write(os.path.join(R, 'search', f'within_s{s}_f0_seed0_algos.json'), dict(searches=searches, test={}, val={}))
        write(os.path.join(R, 'ablations', f'within_s{s}_f0_seed0.json'), dict(site=s, n_configs=10, models={
            m: dict(mean_top1_clear=70.0 - 5 * k, mean_diff_vs_main=-5.0 * k, wilcoxon_p=None if k == 0 else 0.01,
                    test_hv_u1=1.3, per_config={'x': 70.0}) for k, m in enumerate(['main', 'no_cfg', 'no_stale', 'no_prev',
                                                                                    'no_userfocus', 'soft'])}))
        write(os.path.join(R, 'fidelity', f'within_s{s}_f0_seed0.json'), dict(
            kendall_tau=0.8, spearman=0.9, mean_abs_gap=2.0, any_train_seconds=60.0,
            records=[dict(kind='front', config='gps|K4|N50|guided|gps:d1q0', any_top1_clear=90.0, fixed_top1_clear=88.0,
                          any_top1_all=85.0, fixed_top1_all=84.0, fixed_train_seconds=60.0)]))
        write(os.path.join(R, 'theory', f'site{s}.json'), dict(
            site=s, n=1000, passes=20, finite=0.99, label_matches_power=1.0,
            peak_to_median_q=dict(p10=1, p25=1, p50=2, p75=3, p90=4), clear_frac={'2': 0.4, '3': 0.3, '4': 0.2},
            best_minus_second_db_median=0.05, majority_top1=10.0, drift_autocorr_lag1=-0.45, prop1_markov_mae=3.0,
            prop1_is_lower_bound=True, tracking_grid=[dict(K=K, N=N, emp_all=50.0 + K, emp_clear=55.0 + K, prop1=30.0 + K,
                                                          prop1_markov=49.0 + K)
                                                     for K in (0, 2, 4, 8, 16) for N in (5, 10, 20, 50)]))
    for proto in ('random', 'pass'):
        write(os.path.join(R, 'literature', f'{proto}_s31_seed0.json'), dict(protocol=proto, site=31, seed=0, records=[
            dict(protocol=proto, site=31, sensors='gps', n=100, top1=40.0, top2=55.0, top3=65.0, top4=70.0, top5=75.0,
                 dba=0.6, top1_clear=45.0, train_seconds=30.0)]))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        make_results(tmp)
        env = dict(os.environ, J1_OUT_ROOT=tmp, J1_CSV_DIR=os.path.join(tmp, 'results', 'csv'),
                   J1_MAN_DIR=os.path.join(tmp, 'manuscript'))
        for script in ('scripts/export_csv.py', 'scripts/make_paper.py', 'scripts/make_supp.py'):
            r = subprocess.run([sys.executable, script], cwd=ROOT, env=env, capture_output=True, text=True)
            if r.returncode:
                print(r.stdout[-3000:], r.stderr[-3000:])
                raise SystemExit(f'FAILED: {script}')
            print(f'ok  {script}')
            skipped = [l for l in r.stdout.splitlines() if '[skip]' in l]
            for l in skipped:
                print('   ', l.strip())
        man = os.path.join(tmp, 'manuscript')
        tables = sorted(f for f in os.listdir(os.path.join(man, 'tables')) if f.endswith('.tex'))
        figs = sorted(f for f in os.listdir(os.path.join(man, 'figures')) if f.endswith('.pdf'))
        print('paper tables :', tables)
        print('paper figures:', figs)
        assert tables == ['Table2_setup.tex', 'Table3_main.tex', 'Table4_ablation_search.tex'], tables
        # Fig. 3 (Fig3_answer) needs the merged front of merge_front.py, which these synthetic results do not have
        assert figs == ['Fig2_theory.pdf', 'Fig4_gain.pdf', 'Fig5_search_transfer.pdf'], figs
        print('reporting chain OK')


if __name__ == '__main__':
    main()
