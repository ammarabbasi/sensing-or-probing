"""
merge_front.py
--------------
"Ours" = the configuration picked by the framework from the MERGED validation front:
NSGA-II front (results/search, U = 1, camera allowed, repeat 0)  U  adaptive / switched grid (results/switch).
The merged set is Pareto-filtered on the four validation objectives, the operator rules are applied, and the
picked configuration is reported on the test passes.

Rules (all on validation):
    nr_overhead   cheapest overhead with Top-1 >= Top-1 of the NR-like tracker B3 (none|K8|N10|track)
    nr_overhead_ebudget  as nr_overhead, with energy <= 50 mJ/frame
    nr_energy     cheapest energy   with Top-1 >= Top-1 of B3
    rule_overhead cheapest overhead with Top-1 >= best - 1
    rule_energy   cheapest energy   with Top-1 >= best - 1
    knee          closest point to the ideal point after normalization

Output: results/csv/ours_merged.csv (one row per run x rule)
Usage:  python scripts/merge_front.py
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from j1 import costs                                              # noqa: E402
from j1.search.moo import pareto, knee_point                      # noqa: E402
from run_search import cfg_from_dict                              # noqa: E402
from export_csv import parse_run, write                           # noqa: E402

RES = os.path.join(HERE, '..', 'results')
B3 = 'none|K8|N10|track'
U = 1
E_BUDGET = 0.05      # J per frame (50 mJ): GPS (14.8 mJ) allowed, BS sensors (>= 0.19 J/frame) excluded; picks equal for 0.02-0.05


def F_of(v):
    cfg = cfg_from_dict(v['cfg'])
    return np.array([100.0 - v['top1_clear'], costs.overhead(cfg, U),
                     costs.energy(cfg, U, v.get('flops') or 0.0, None, v.get('duty', 1.0)),
                     costs.latency(cfg, v.get('infer_ms') or 0.0)])


def fix_switch(rec, pool):
    """Switched configs were stored with flops = infer_ms = 0; take them from the guided twin."""
    if not str(rec['cfg']['pi']).startswith('switch') or rec.get('flops'):
        return rec
    twin = next((v for k, v in pool.items() if v['cfg']['pi'] == 'guided' and v.get('tau') is None
                 and v['cfg']['sensors'] == rec['cfg']['sensors'] and v['cfg']['decim'] == rec['cfg']['decim']
                 and v['cfg']['res'] == rec['cfg']['res'] and v.get('flops')), None)
    if twin:
        rec = dict(rec, flops=twin['flops'], infer_ms=twin['infer_ms'])
    return rec


def main():
    rows = []
    for sf in sorted(glob.glob(os.path.join(RES, 'switch', '*.json'))):
        name = os.path.basename(sf)[:-5]
        pf = os.path.join(RES, 'search', f'{name}.json')
        if not os.path.exists(pf):
            continue
        S, W = json.load(open(pf)), json.load(open(sf))
        srch = next(x for x in S['searches'] if x['algo'] == 'nsga2' and x['U'] == U and x['allow_camera']
                    and x.get('run_index', 0) == 0)
        cand_val, cand_test = {}, {}
        for f in srch['front']:
            cand_val[f['config']] = S['val'][f['config']]
            cand_test[f['config']] = S['test'][f['config']]
        for k, v in W['val'].items():
            cand_val[k] = fix_switch(v, W['val'])
            cand_test[k] = fix_switch(W['test'][k], W['test'])
        keys = list(cand_val)
        F = np.stack([F_of(cand_val[k]) for k in keys])
        nr_top1 = W['val'][B3]['top1_clear']
        nd = pareto(F)
        Fp, kp = F[nd], [keys[i] for i in nd]
        best = Fp[:, 0].min()
        picks = {}
        for rule, j, thr in (('nr_overhead', 1, 100 - nr_top1), ('nr_energy', 2, 100 - nr_top1),
                             ('rule_overhead', 1, best + 1.0), ('rule_energy', 2, best + 1.0)):
            ok = np.where(Fp[:, 0] <= thr + 1e-9)[0]
            picks[rule] = kp[ok[np.argmin(Fp[ok, j])]] if len(ok) else None
        ok = np.where((Fp[:, 0] <= 100 - nr_top1 + 1e-9) & (Fp[:, 2] <= E_BUDGET))[0]   # energy-budget rule
        picks['nr_overhead_ebudget'] = kp[ok[np.argmin(Fp[ok, 1])]] if len(ok) else None
        picks['knee'] = kp[knee_point(Fp, U)]
        rf = parse_run(name)
        for rule, k in picks.items():
            if k is None:
                continue
            t = cand_test[k]
            cfg = cfg_from_dict(t['cfg'])
            fl, ms = t.get('flops') or 0.0, t.get('infer_ms') or 0.0
            rows.append(dict(rf, rule=rule, config=k, source='search' if k in S['val'] and k in [f['config'] for f in srch['front']] else 'grid',
                             tau=t.get('tau'), K=t['cfg']['K'], N=t['cfg']['N'], pi=t['cfg']['pi'],
                             sensors='+'.join(m for m, s in zip(('gps', 'lidar', 'camera', 'radar'), t['cfg']['sensors']) if s) or 'none',
                             val_top1_clear=cand_val[k]['top1_clear'], top1_clear=t['top1_clear'],
                             top1_all=t['top1_all'], loss_db=t['loss_db'],
                             overhead_u1=costs.overhead(cfg, 1), overhead_u20=costs.overhead(cfg, 20),
                             energy_u1=costs.energy(cfg, 1, fl, None, t.get('duty', 1.0)),
                             latency_ms=costs.latency(cfg, ms), front_size=len(kp)))
    write('ours_merged', rows)
    print(f'ours_merged.csv: {len(rows)} rows')


if __name__ == '__main__':
    main()
