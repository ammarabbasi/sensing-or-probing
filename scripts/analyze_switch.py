"""Summarize results/switch/*.json: overhead needed by each design family at a matched accuracy.

Selection is done on the validation passes (cheapest overhead whose validation Top-1 reaches the target),
and the test Top-1 and the test overhead of the picked configuration are reported (U = 1).
Target = validation Top-1 of the NR-like tracker B3 (track, K=8, N=10), or a fixed level given by --levels.
"""
import argparse, glob, json, os, sys
import numpy as np

M = 64
FAMILIES = {
    'RO fixed (tuned radio-only)': lambda k, v: k.startswith('none|') and k.endswith('|track'),
    'Adaptive, no sensors':         lambda k, v: k.startswith('none|') and '|tau' in k,
    'Adaptive, GPS only (=B8 gps)': lambda k, v: k.startswith('gps|') and '|tau' in k,
    'Adaptive, all sensors (=B8)':  lambda k, v: k.startswith('gps+lidar+camera+radar|') and '|tau' in k,
    'Adaptive, any subset':         lambda k, v: '|tau' in k,
    'Guided fixed K, any subset':   lambda k, v: k.split('|')[3] == 'guided' and '|tau' not in k and not k.startswith('none|'),
    'Switched, any subset':         lambda k, v: k.split('|')[3].startswith('switch') and not k.startswith('none|'),
}


def ovh(cfg):
    return (M + (cfg['N'] - 1) * cfg['K']) / (M * cfg['N'])


def pick(val, test, fam, target):
    cands = [(ovh(v['cfg']), k) for k, v in val.items() if fam(k, v) and v['top1_clear'] >= target - 1e-9]
    if not cands:
        return None
    o, k = min(cands)
    t = test[k]
    return dict(key=k, val_ovh=o, test_ovh=ovh(t['cfg']), test_top1=t['top1_clear'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.join(os.path.dirname(__file__), '..', 'results', 'switch'))
    ap.add_argument('--proto', default='within')
    ap.add_argument('--picks', action='store_true')
    ap.add_argument('--levels', type=float, nargs='*', default=[])
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, f'{a.proto}_*.json')))
    targets = ['B3'] + a.levels
    for tg in targets:
        rows = {f: [] for f in FAMILIES}
        refs = []
        for fn in files:
            d = json.load(open(fn))
            val, test = d['val'], d['test']
            b3 = 'none|K8|N10|track'
            target = val[b3]['top1_clear'] if tg == 'B3' else tg
            refs.append((ovh(test[b3]['cfg']), test[b3]['top1_clear']))
            for f, fam in FAMILIES.items():
                rows[f].append(pick(val, test, fam, target))
        print(f'\n=== {a.proto}: target = {tg} ({len(files)} runs); B3 test Top-1 {np.mean([r[1] for r in refs]):.1f}, ovh {np.mean([r[0] for r in refs]):.3f}')
        ro = rows['RO fixed (tuned radio-only)']
        for f, rs in rows.items():
            ok = [i for i, r in enumerate(rs) if r is not None]
            if not ok:
                print(f'  {f:32s} no feasible config'); continue
            o = np.array([rs[i]['test_ovh'] for i in ok]); t = np.array([rs[i]['test_top1'] for i in ok])
            sv_b3 = np.array([1 - rs[i]['test_ovh'] / refs[i][0] for i in ok])
            both = [i for i in ok if ro[i] is not None]
            sv_ro = np.array([1 - rs[i]['test_ovh'] / ro[i]['test_ovh'] for i in both])
            wins = np.mean(sv_ro > 0) * 100 if len(both) else np.nan
            print(f'  {f:32s} feas {len(ok):2d}/{len(rs)}  ovh {o.mean():.3f}  Top-1 {t.mean():5.1f}  '
                  f'save vs B3 {100*sv_b3.mean():5.1f}%  save vs RO {100*np.mean(sv_ro) if len(both) else np.nan:5.1f}% '
                  f'(median {100*np.median(sv_ro) if len(both) else np.nan:5.1f}%, better in {wins:3.0f}% of runs)')
            if a.picks:
                import collections
                print('      picks:', collections.Counter(rs[i]['key'].split('|')[0] + '|' + rs[i]['key'].split('|')[2] + ('|' + rs[i]['key'].split('|')[-1] if '|tau' in rs[i]['key'] else '') for i in ok).most_common(6))


if __name__ == '__main__':
    main()
