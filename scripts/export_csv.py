"""
export_csv.py
-------------
Step 1 of the reporting pipeline: every saved result (results/**/*.json, checkpoints) -> tidy CSV
files in results/csv/ (one row per observation). Step 2 (make_paper.py, make_supp.py) builds
tables and figures ONLY from these CSVs.

CSV files
    sites.csv            one row per site: label quality, drift, LiDAR self-calibration
    tracking_theory.csv  site x K x N: measured radio-only tracking, Prop. 1, Prop. 1'
    configs_test.csv     run x configuration x sigma: all test metrics + costs at U = 1/5/20/50
    configs_val.csv      run x configuration: validation scores used by the search
    baselines.csv        run x baseline x configuration x sigma (x tau): test metrics + costs
    kang.csv             run x B12/B13 (Kang et al., arXiv 2610.20196): metrics, probes per frame, overhead
    loss_hist.csv        run x baseline record: power-loss histogram (long format)
    search_runs.csv      run x algorithm x U x privacy x repeat: HV, IGD, evaluations, time, picks
    hv_traces.csv        the same keys x generation: hypervolume
    fronts.csv           the same keys x front member: configuration and objectives (validation)
    ablations.csv        site x model variant x configuration: test Top-1
    ablation_summary.csv site x model variant: mean, difference, Wilcoxon p, HV
    fidelity.csv         run x configuration: any-config vs one-model-per-config
    literature.csv       protocol x site x sensors: Top-1..5, DBA (our re-runs)
    reported.csv         published numbers (literature/reported_numbers.json)
    costs.csv            cost constants and sources
    reproduction.csv     TCOM reproduction: split x model x metric
    cross_site.csv       earlier radar-only cross-site matrix: train site x test site x metric
    diagnostics.csv      earlier single-frame diagnostics: site x method x metric
    training.csv         run x epoch: train/val CE and seconds
    complexity.csv       encoder/head parameters, MFLOPs, CPU ms

Usage: python scripts/export_csv.py
"""

import os
import sys
import csv
import glob
import json
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import RESULTS_DIR, CKPT_DIR  # noqa: E402
from j1.config_space import Config, SENSORS  # noqa: E402
from j1 import costs  # noqa: E402

OUT = os.path.join(RESULTS_DIR, 'csv')
U_LIST = (1, 5, 20, 50)
DAYNIGHT = {9: 'day', 31: 'day', 32: 'day', 33: 'night', 34: 'night', 35: 'day'}
METRICS = ('top1_clear', 'top1_all', 'top1_clear2', 'top1_clear4', 'top1_first10', 'loss_db', 'loss_db_clear',
           'outage_1db', 'outage_3db', 'lost_run', 'model_top1', 'model_top3', 'model_top5', 'model_dba',
           'model_top1_clear', 'n_clear', 'n_all', 'flops', 'infer_ms', 'latency_ms')


def write(name, rows, header=None):
    os.makedirs(OUT, exist_ok=True)
    header = header or (list(rows[0]) if rows else [])
    with open(os.path.join(OUT, f'{name}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in header})
    print(f'  {name}.csv: {len(rows)} rows')


def _fmt(v):
    if isinstance(v, float):
        return '' if np.isnan(v) else f'{v:.6g}'
    if isinstance(v, (list, tuple)):
        return ';'.join(str(x) for x in v)
    return '' if v is None else v


def load(pattern):
    return {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(RESULTS_DIR, pattern)))}


def parse_run(name):
    """within_s31_f0_seed0[_tag] / loso_s34_seed0[_tag] -> fields."""
    parts = name.split('_')
    d = dict(run=name, protocol=parts[0], site=int(parts[1][1:]), fold='', seed='', tag='')
    rest = parts[2:]
    for i, p in enumerate(rest):
        if p.startswith('f') and p[1:].isdigit():
            d['fold'] = int(p[1:])
        elif p.startswith('seed'):
            d['seed'] = int(p[4:])
            d['tag'] = '_'.join(rest[i + 1:])
            break
    d['base_run'] = name[:len(name) - len(d['tag']) - 1] if d['tag'] else name
    d['time'] = DAYNIGHT.get(d['site'], '')
    return d


def group_of(c):
    if c['pi'] != 'guided':
        return 'radio-only'
    s = dict(zip(SENSORS, c['sensors']))
    bs = s['lidar'] or s['camera'] or s['radar']
    if s['gps']:
        return 'GPS + BS sensors' if bs else 'GPS'
    return 'BS sensors (no GPS)' if bs else 'radio-only'


def cfg_fields(c):
    out = dict(K=c['K'], N=c['N'], pi=c['pi'], group=group_of(c))
    for i, m in enumerate(SENSORS):
        out[m] = int(c['sensors'][i])
        out[f'd_{m}'] = c['decim'][i]
        out[f'q_{m}'] = c['res'][i]
    return out


def cost_fields(c, flops, infer_ms):
    cfg = Config(tuple(c['sensors']), tuple(c['decim']), tuple(c['res']), c['K'], c['N'], c['pi'])
    out = {}
    for U in U_LIST:
        out[f'overhead_u{U}'] = costs.overhead(cfg, U)
        out[f'energy_u{U}'] = costs.energy(cfg, U, flops or 0.0)
    out['privacy'] = costs.privacy(cfg)
    return out


CFG_COLS = ['K', 'N', 'pi', 'group'] + [x for m in SENSORS for x in (m, f'd_{m}', f'q_{m}')]
COST_COLS = [f'{k}_u{U}' for U in U_LIST for k in ('overhead', 'energy')] + ['privacy']
RUN_COLS = ['run', 'base_run', 'protocol', 'site', 'time', 'fold', 'seed', 'tag']
KANG_COLS = ('top1_clear', 'top1_all', 'loss_db', 'outage_1db', 'outage_3db', 'top1_first10', 'probes_per_frame',
             'probes_per_frame_with_setup', 'overhead', 'model_run_frac', 'n_clear', 'n_all')


def record_row(run_fields, r):
    row = dict(run_fields, config=r['config'], sigma_db=r.get('sigma_db', 0.0), tau=r.get('tau'))
    if r.get('cfg'):
        row.update(cfg_fields(r['cfg']))
        row.update(cost_fields(r['cfg'], r.get('flops'), r.get('infer_ms')))
    for k in METRICS:
        row[k] = r.get(k)
    if r.get('n_clear') == 0 and r.get('top1_all') is not None:       # Sce35: no clear frames
        row['top1_clear'] = r['top1_all']
        row['clear_fallback_all_frames'] = 1
    ci = r.get('top1_clear_ci')
    row['top1_clear_ci_lo'], row['top1_clear_ci_hi'] = (ci if ci else (None, None))
    return row


def main():
    t0 = time.time()
    # ---------------------------------------------------------------- sites / theory
    th = load('theory/site*.json')
    srows, trows = [], []
    for d in th.values():
        c = d.get('lidar_calibration', {})
        srows.append(dict(site=d['site'], time=DAYNIGHT.get(d['site'], ''), frames=d['n'], passes=d['passes'],
                          finite_frac=d['finite'], label_matches_power=d.get('label_matches_power'),
                          peak_to_median_p50=d['peak_to_median_q']['p50'],
                          clear_frac_2db=d['clear_frac']['2'], clear_frac_3db=d['clear_frac']['3'],
                          clear_frac_4db=d['clear_frac']['4'], best_minus_second_db=d['best_minus_second_db_median'],
                          majority_top1=d['majority_top1'], drift_autocorr=d['drift_autocorr_lag1'],
                          prop1_markov_mae=d['prop1_markov_mae'], prop1_lower_bound_holds=int(d['prop1_is_lower_bound']),
                          lidar_occupancy=c.get('occupancy'), lidar_occupancy_random=c.get('random_offset_occupancy_mean'),
                          lidar_offset_deg=c.get('offset_deg'), lidar_sign=c.get('sign')))
        for g in d['tracking_grid']:
            trows.append(dict(site=d['site'], **g))
    write('sites', srows)
    write('tracking_theory', trows, ['site', 'K', 'N', 'emp_all', 'emp_clear', 'prop1', 'prop1_markov'])
    # ---------------------------------------------------------------- search
    test_rows, val_rows, run_rows, hv_rows, front_rows = [], [], [], [], []
    for name, S in load('search/*.json').items():
        rf = parse_run(name)
        for r in S.get('test', {}).values():
            test_rows.append(record_row(rf, r))
        for k, v in S.get('val', {}).items():
            row = dict(rf, config=k, top1_clear=v['top1_clear'], top1_all=v['top1_all'], loss_db=v['loss_db'],
                       flops=v['flops'], infer_ms=v['infer_ms'])
            row.update(cfg_fields(v['cfg']))
            row.update(cost_fields(v['cfg'], v['flops'], v['infer_ms']))
            cfg = Config(tuple(v['cfg']['sensors']), tuple(v['cfg']['decim']), tuple(v['cfg']['res']),
                         v['cfg']['K'], v['cfg']['N'], v['cfg']['pi'])
            row['latency_ms'] = costs.latency(cfg, v['infer_ms'])
            val_rows.append(row)
        for x in S.get('searches', []):
            key = dict(rf, algo=x['algo'], U=x['U'], allow_camera=int(x['allow_camera']), repeat=x.get('run_index', 0))
            run_rows.append(dict(key, hv=x['hv'], igd=x.get('igd'), s0_hv=x.get('S0_hv'), front_size=len(x['front']),
                                 n_unique_evals=x['n_unique_evals'], n_evals=x.get('n_evals'), wall_s=x['wall_s'],
                                 knee=x.get('knee'), rule_energy=x.get('rule_energy'), rule_overhead=x.get('rule_overhead')))
            for g, h in enumerate(x['hv_trace']):
                hv_rows.append(dict(key, generation=g + 1, hv=h))
            for f in x['front']:
                fr = dict(key, config=f['config'], err_top1_clear=f['F'][0], overhead=f['F'][1], energy_j=f['F'][2],
                          latency_ms=f['F'][3])
                fr.update(cfg_fields(f['cfg']))
                front_rows.append(fr)
    base_hdr = RUN_COLS + ['config', 'sigma_db', 'tau'] + CFG_COLS + list(METRICS) + COST_COLS + \
        ['top1_clear_ci_lo', 'top1_clear_ci_hi', 'clear_fallback_all_frames']
    write('configs_test', test_rows, base_hdr)
    write('configs_val', val_rows, RUN_COLS + ['config', 'top1_clear', 'top1_all', 'loss_db', 'flops', 'infer_ms',
                                               'latency_ms'] + CFG_COLS + COST_COLS)
    key_hdr = RUN_COLS + ['algo', 'U', 'allow_camera', 'repeat']
    write('search_runs', run_rows, key_hdr + ['hv', 'igd', 's0_hv', 'front_size', 'n_unique_evals', 'n_evals',
                                              'wall_s', 'knee', 'rule_energy', 'rule_overhead'])
    write('hv_traces', hv_rows, key_hdr + ['generation', 'hv'])
    write('fronts', front_rows, key_hdr + ['config', 'err_top1_clear', 'overhead', 'energy_j', 'latency_ms'] + CFG_COLS)
    # ---------------------------------------------------------------- baselines
    b_rows, h_rows = [], []
    from j1.select import LOSS_BINS
    k_rows = []
    for name, B in load('baselines/*.json').items():
        if name.endswith('_kang'):                     # B12/B13 (arXiv 2610.20196): own CSV, own fields
            rf = parse_run(name[:-5])
            for r in B['records']:
                lo, hi = (r.get('top1_clear_ci') or [None, None])
                k_rows.append(dict(rf, baseline=r['baseline'], config=r['config'], delta=r.get('delta'),
                                   **{k: r.get(k) for k in KANG_COLS}, top1_clear_ci_lo=lo, top1_clear_ci_hi=hi,
                                   **{f'overhead_u{U}': U * r['overhead'] for U in U_LIST}))
            continue
        rf = parse_run(name)
        for r in B['records']:
            row = record_row(rf, r)
            row['baseline'] = r.get('baseline')
            if r.get('cfg') is None:                       # B0: analytic full sweep
                for U in U_LIST:
                    row[f'overhead_u{U}'] = U * r['overhead']
                    row[f'energy_u{U}'] = U * r['energy_j']
                row['latency_ms'] = r.get('latency_ms')
            b_rows.append(row)
            if r.get('loss_hist') and r.get('sigma_db', 0) == 0:
                for lo, hi, n in zip(LOSS_BINS[:-1], LOSS_BINS[1:], r['loss_hist']):
                    h_rows.append(dict(rf, baseline=r.get('baseline'), config=r['config'], tau=r.get('tau'),
                                       bin_lo=float(lo), bin_hi=float(hi), count=n))
    write('baselines', b_rows, ['baseline'] + base_hdr)
    write('kang', k_rows, RUN_COLS + ['baseline', 'config', 'delta'] + list(KANG_COLS) +
          ['top1_clear_ci_lo', 'top1_clear_ci_hi'] + [f'overhead_u{U}' for U in U_LIST])
    write('loss_hist', h_rows, RUN_COLS + ['baseline', 'config', 'tau', 'bin_lo', 'bin_hi', 'count'])
    # ---------------------------------------------------------------- ablations / fidelity / literature
    a_rows, as_rows = [], []
    for d in load('ablations/*.json').values():
        for m, v in d['models'].items():
            as_rows.append(dict(site=d['site'], model=m, n_configs=d['n_configs'], mean_top1_clear=v['mean_top1_clear'],
                                mean_diff_vs_main=v['mean_diff_vs_main'], wilcoxon_p=v['wilcoxon_p'],
                                test_hv_u1=v['test_hv_u1']))
            for k, t in v['per_config'].items():
                a_rows.append(dict(site=d['site'], model=m, config=k, top1_clear=t))
    write('ablations', a_rows, ['site', 'model', 'config', 'top1_clear'])
    write('ablation_summary', as_rows, ['site', 'model', 'n_configs', 'mean_top1_clear', 'mean_diff_vs_main',
                                        'wilcoxon_p', 'test_hv_u1'])
    f_rows = []
    for name, d in load('fidelity/*.json').items():
        rf = parse_run(name)
        for r in d['records']:
            f_rows.append(dict(rf, **r, kendall_tau=d['kendall_tau'], spearman=d['spearman'],
                               any_train_seconds=d['any_train_seconds']))
    write('fidelity', f_rows, RUN_COLS + ['kind', 'config', 'any_top1_clear', 'fixed_top1_clear', 'any_top1_all',
                                          'fixed_top1_all', 'fixed_train_seconds', 'kendall_tau', 'spearman',
                                          'any_train_seconds'])
    l_rows = [dict(r, seed=d.get('seed', 0)) for d in load('literature/*.json').values() for r in d['records']]
    write('literature', l_rows, ['protocol', 'site', 'seed', 'sensors', 'n', 'top1', 'top2', 'top3', 'top4', 'top5',
                                 'dba', 'top1_clear', 'train_seconds'])
    rp = os.path.join(os.path.dirname(__file__), '..', '..', 'literature', 'reported_numbers.json')
    rep = []
    if os.path.exists(rp):
        for e in json.load(open(rp))['entries']:
            rep.append(dict(key=e['key'], cite=e['cite'], level=e['level'], site=e['site'], sensors=e['sensors'],
                            protocol=e['protocol'], top1=e.get('top1'), top3=e.get('top3'), top5=e.get('top5'),
                            dba=e.get('dba'), top1_range=e.get('top1_range'), top5_range=e.get('top5_range')))
    write('reported', rep, ['key', 'cite', 'level', 'site', 'sensors', 'protocol', 'top1', 'top3', 'top5', 'dba',
                            'top1_range', 'top5_range'])
    write('costs', [dict(name=k, **v) for k, v in costs.CONST.items()], ['name', 'value', 'unit', 'verified', 'source'])
    # ---------------------------------------------------------------- earlier stages
    r_rows = []
    for split in ('random', 'pass'):
        p = os.path.join(RESULTS_DIR, 'reproduction', split, 'summary.json')
        if os.path.exists(p):
            d = json.load(open(p))
            for model, mets in d['summary'].items():
                for k, v in mets.items():
                    if isinstance(v, dict) and 'mean' in v:
                        r_rows.append(dict(split=split, model=model, metric=k, mean=v['mean'], std=v.get('std'),
                                           n_seeds=len(v.get('values', []))))
            for k, v in d.get('reported', {}).items():
                if k.startswith('top'):
                    r_rows.append(dict(split=split, model='reported_tcom', metric=k, mean=v, std=None, n_seeds=None))
    write('reproduction', r_rows, ['split', 'model', 'metric', 'mean', 'std', 'n_seeds'])
    x_rows = []
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, 'cross_site', 'norm_*', 'summary.json'))):
        d = json.load(open(p))
        for k, v in d['summary'].items():
            for i, a in enumerate(d['sites']):
                for j, b in enumerate(d['sites']):
                    x_rows.append(dict(norm=d['norm'], train_site=a, test_site=b, metric=k, mean=v['mean'][i][j],
                                       std=(v.get('std') or [[None] * len(d['sites'])] * len(d['sites']))[i][j]))
    write('cross_site', x_rows, ['norm', 'train_site', 'test_site', 'metric', 'mean', 'std'])
    dg = os.path.join(RESULTS_DIR, 'diagnostics', 'within_site.json')
    d_rows = []
    if os.path.exists(dg):
        for sid, methods in json.load(open(dg)).items():
            for m, v in methods.items():
                if isinstance(v, dict):
                    for k, x in v.items():
                        if isinstance(x, (int, float)):
                            d_rows.append(dict(site=sid, method=m, metric=k, value=x))
    write('diagnostics', d_rows, ['site', 'method', 'metric', 'value'])
    # ---------------------------------------------------------------- training / complexity
    import torch
    tr_rows = []
    for f in sorted(glob.glob(os.path.join(CKPT_DIR, 'anyconfig', '*.pt'))):
        ck = torch.load(f, map_location='cpu', weights_only=False)
        rf = parse_run(os.path.basename(f)[:-3].split('_abl-')[0])
        abl = ';'.join(ck['info'].get('ablation', []))
        for h in ck['info']['history']:
            tr_rows.append(dict(rf, ablation=abl, **h))
    write('training', tr_rows, RUN_COLS + ['ablation', 'epoch', 'train_ce', 'val_ce', 'sec'])
    from j1.models.anyconfig import AnyConfigNet, count_flops
    m = AnyConfigNet().eval()
    shapes = {'gps': (1, 5), 'lidar': (1, 2, 120, 41), 'camera': (1, 512, 7), 'radar': (1, 1, 256, 64)}
    c_rows = []
    with torch.no_grad():
        for s_ in SENSORS:
            x = torch.zeros(shapes[s_])
            for _ in range(5):
                m.encode(s_, x)
            t1 = time.perf_counter()
            for _ in range(50):
                m.encode(s_, x)
            c_rows.append(dict(component=f'encoder_{s_}', params=sum(p.numel() for p in m.enc[s_].parameters()),
                               mflops=count_flops(m, (s_,))['encoders'] / 1e6,
                               cpu_ms=(time.perf_counter() - t1) / 50 * 1e3))
    c_rows.append(dict(component='head', params=sum(p.numel() for n, p in m.named_parameters() if not n.startswith('enc.')),
                       mflops=count_flops(m, ())['head'] / 1e6, cpu_ms=None))
    c_rows.append(dict(component='total', params=sum(p.numel() for p in m.parameters()), mflops=None, cpu_ms=None))
    write('complexity', c_rows, ['component', 'params', 'mflops', 'cpu_ms'])
    print(f'done in {time.time() - t0:.0f}s -> {OUT}')


if __name__ == '__main__':
    main()
