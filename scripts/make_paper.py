"""
make_paper.py
-------------
The ONLY tables and figures of the J1 manuscript (PI limit: 4 tables, 5 figures), built ONLY from
results/csv/*.csv (step 1: scripts/export_csv.py). Supporting outputs: scripts/make_supp.py.

    Table I    related-work comparison                         manual
    Table II   setup: (a) sites and label quality, (b) cost constants
    Table III  (a) methods x sites: within-site Top-1 (clear), new-site mean, loss, O (U=1, 20), E, L;
                   dagger = significant vs ours (paired Wilcoxon over runs, Holm)
               (b) literature-comparable protocols + TCOM reproduction + reported numbers
    Table IV   (a) model ablations + fidelity, (b) search algorithms (30 runs, U = 1): HV best/median/worst/
               mean+-std, IGD, time, Friedman rank, paired Wilcoxon p vs NSGA-II, +/=/- per site,
               (c) configurations selected by NSGA-II: decision variables + objectives per site/U/rule
    Fig. 1     methodology                                     manual (+ input panel, make_examples.py)
    Fig. 2     (a) Prop. 1 / 1' vs measured tracking, (b) sensor gain over tracking vs K (N = 50)
    Fig. 3     Pareto fronts per site (U = 1, fold 0, seed 0)
    Fig. 4     sensor gain over the (K, N) grid
    Fig. 5     (a) HV convergence (mean +- std over runs), (b, c) validation vs new-site fronts

Usage: python scripts/export_csv.py && python scripts/make_paper.py
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ranksums

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_style import (read, note, ms, holm, save_fig, write_panels, staircase, legend_visible, main_runs,  # noqa: E402
                        plt, SITES, DAYNIGHT, INK, INK2, GROUP_STYLE, SITE_COLORS, ALGO_COLORS, ALGO_NAMES)

METHODS = [  # label, baseline id, K, N, tau
    ('Hold last sweep beam (B1)', 'B1', 0, 10, None),
    ('Radio-only tracking, K=4 (B2t)', 'B2t', 4, 10, None),
    ('NR-like tracking, K=8 (B3)', 'B3', 8, 10, None),
    ('Radio-only tracking, K=8, N=50 (B2t)', 'B2t', 8, 50, None),
    ('Beam history, no sensors, K=4, N=50 (B11)', 'B11', 4, 50, None),
    ('Radar only, K=0 (B4, TCOM-style)', 'B4', 0, 10, None),
    ('GPS only, K=0 (B5)', 'B5', 0, 10, None),
    ('GPS-guided, K=4, N=50 (B5)', 'B5', 4, 50, None),
    ('All sensors, K=0 (B7)', 'B7', 0, 10, None),
    ('All sensors, K=4, N=50 (B7)', 'B7', 4, 50, None),
    ('Adaptive probing, GPS prior, N=10 (B8)', 'B8_gps', None, 10, 0.9),
    ('Adaptive probing, GPS prior, N=50 (B8, hindsight)', 'B8_gps', None, 50, 0.9),
    ('Adaptive probing, all-sensor prior, N=50 (B8, hindsight)', 'B8_all', None, 50, 0.9),
]
KANG = [  # label, baseline id, config prefix (Kang et al., arXiv 2610.20196; j1/kang.py)
    ('Feedback-only innovation tracker (B12, Kang et al.)', 'B12', 'innovation_tracker'),
    ('Probe-verified sensing, camera (B13, Kang et al.)', 'B13', 'probe_verified|camera'),
    ('Probe-verified sensing, all sensors (B13, Kang et al.)', 'B13', 'probe_verified|gps+'),
]
OURS = [('Ours: min overhead at NR-like Top-1, E <= 50 mJ', 'nr_overhead_ebudget'),   # first = Wilcoxon reference
        ('Ours: min overhead at NR-like Top-1', 'nr_overhead'),
        ('Ours: min energy at NR-like Top-1', 'nr_energy'),
        ('Ours: knee point', 'knee')]


def baseline_rows(B, b, K, N, tau):
    m = (B['baseline'] == b) & (B['N'] == N)
    m &= (B['tau'] == tau) if tau is not None else ((B['K'] == K) & B['tau'].isna())
    return B[m]


def ours_rows(O, rule):
    """Test rows of the configuration picked by `rule` on the merged validation front (merge_front.py)."""
    if O.empty or 'rule' not in O:                 # merge_front.py not run yet
        return O
    return O[O['rule'] == rule]


# ------------------------------------------------------------------ Table II
def table2():
    S, C = read('sites'), read('costs')
    if S.empty:
        return note('Table II: sites.csv empty')
    S['order'] = S['site'].map({31: 0, 32: 1, 33: 2, 34: 3, 9: 4, 35: 5})
    rows = [[int(r.site), r.time, 'main' if r.site in SITES else 'appendix', int(r.frames), int(r.passes),
             f'{r.peak_to_median_p50:.1f}', f'{100 * r.clear_frac_3db:.0f}', f'{100 * r.label_matches_power:.1f}',
             f'{r.drift_autocorr:.2f}'] for r in S.sort_values('order').itertuples()]
    crow = [[r.name.replace('_', '\\_'), f'{r.value:.3g} {r.unit}', str(r.source).split(';')[0].replace('_', '\\_'),
             'yes' if r.verified else 'to verify'] for r in C.itertuples()]
    write_panels('Table2_setup', 'experimental setup', [
        ('Sites and label quality', ['Site', 'Time', 'Role', 'Frames', 'Passes', 'Peak/median dB', 'Clear %',
                                     'Label=argmax %', 'Drift autocorr.'], rows),
        ('Cost-model constants', ['Constant', 'Value', 'Source', 'Checked'], crow)])


# ------------------------------------------------------------------ Table III
def table3():
    B, T, R = main_runs(read('baselines')), main_runs(read('configs_test')), main_runs(read('search_runs'))
    if B.empty or T.empty or R.empty:
        return note('Table III: baselines/configs_test/search_runs not available yet')
    per = {}
    for lab, b, K, N, tau in METHODS:
        per[lab] = baseline_rows(B, b, K, N, tau)
    Kd = main_runs(read('kang'))
    if not Kd.empty:
        for lab, bid, pref in KANG:
            per[lab] = Kd[(Kd['baseline'] == bid) & Kd['config'].astype(str).str.startswith(pref)]
    O = main_runs(read('ours_merged'))
    for lab, rule in OURS:
        per[lab] = ours_rows(O, rule)
    ref = per[OURS[0][0]]
    rows = []
    for lab in per:
        df = per[lab]
        if df.empty:
            continue
        cells = []
        for sid in SITES:
            w = df[(df['protocol'] == 'within') & (df['site'] == sid)]
            cell = ms(w['top1_clear']) if len(w) else '--'
            if lab not in dict(OURS) and len(w) >= 5 and not ref.empty:
                pair = w[['run', 'top1_clear']].merge(ref[['run', 'top1_clear']], on='run', suffixes=('', '_o'))
                if len(pair) >= 5 and (pair['top1_clear'] != pair['top1_clear_o']).any():
                    p = wilcoxon(pair['top1_clear'], pair['top1_clear_o']).pvalue
                    if p * len(METHODS) < 0.05:                       # Holm-conservative (Bonferroni bound)
                        cell += '$^\\dagger$'
            cells.append(cell)
        w = df[(df['protocol'] == 'within') & (df['site'].isin(SITES))]
        ns = df[(df['protocol'] == 'loso') & (df['site'].isin(SITES))].groupby('site')['top1_clear'].mean()
        col = lambda c, f: (f.format(w[c].mean()) if c in w and w[c].notna().any() else '--')
        rows.append([lab] + cells + [f'{ns.mean():.1f}' if len(ns) else '--', col('loss_db', '{:.2f}'),
                     col('overhead_u1', '{:.3f}'), col('overhead_u20', '{:.2f}'),
                     col('energy_u1', '{:.4f}'), col('latency_ms', '{:.1f}')])
    L, P, Rep = read('literature'), read('reproduction'), read('reported')
    lrows = []
    if not L.empty:
        for (proto, sens), g in L.groupby(['protocol', 'sensors']):
            lrows.append(['ours, re-run', proto, ','.join(str(s) for s in sorted(g['site'].unique())), sens,
                          f"{g['top1'].mean():.1f}", f"{g['top3'].mean():.1f}", f"{g['top5'].mean():.1f}",
                          f"{g['dba'].mean():.3f}"])
    if not P.empty:
        t = P[(P['split'] == 'random') & (P['model'] == 'tcom_cnn')].set_index('metric')['mean']
        r = P[(P['split'] == 'random') & (P['model'] == 'reported_tcom')].set_index('metric')['mean']
        for name, src in (('ours, TCOM reproduction', t), ('reported: Demirhan & Alkhateeb (TCOM)', r)):
            if len(src):
                lrows.append([name, 'random frame split', '9', 'radar'] +
                             [f'{src[k]:.1f}' if k in src else '--' for k in ('top1', 'top3', 'top5')] +
                             [f"{src['dba']:.3f}" if 'dba' in src else '--'])
    for e in Rep.itertuples():
        if e.key == 'tcom2026':
            continue
        t1 = e.top1 if pd.notna(e.top1) else str(e.top1_range).replace(';', '-')
        t5 = e.top5 if pd.notna(e.top5) else str(e.top5_range).replace(';', '-')
        lrows.append([f'reported [{e.level}]: {e.cite.split(",")[0]}', e.protocol.split(',')[0], e.site, e.sensors,
                      t1, e.top3 if pd.notna(e.top3) else '--', t5, e.dba if pd.notna(e.dba) else '--'])
    write_panels('Table3_main', 'main results on test passes; dagger: p < 0.05 vs ours (paired Wilcoxon)', [
        ('Within-site and new-site results', ['Method'] + [f'S{s}' for s in SITES] +
         ['New site', 'Loss dB', 'O (U=1)', 'O (U=20)', 'E J/frame', 'L ms'], rows),
        ('Literature-comparable protocols (current beam, current sensors, no probing)',
         ['Source', 'Protocol', 'Site(s)', 'Sensors', 'Top-1', 'Top-3', 'Top-5', 'DBA'], lrows)])


# ------------------------------------------------------------------ Table IV
def table4():
    A, F, R = read('ablation_summary'), read('fidelity'), read('search_runs')
    labels = {'main': 'Full model (Top-1 clear)', 'no_cfg': 'w/o configuration input',
              'no_stale': 'w/o stale-input training', 'no_prev': 'w/o previous-beam cue',
              'no_userfocus': 'w/o user-focused LiDAR', 'soft': 'soft labels'}
    arows = []
    if not A.empty:
        for m, lab in labels.items():
            cells = []
            for sid in SITES:
                g = A[(A['model'] == m) & (A['site'] == sid)]
                if g.empty:
                    cells.append('--')
                elif m == 'main':
                    cells.append(f"{g['mean_top1_clear'].iloc[0]:.1f}")
                else:
                    star = '$^\\ast$' if g['wilcoxon_p'].iloc[0] < 0.05 else ''
                    cells.append(f"{g['mean_diff_vs_main'].iloc[0]:+.1f}{star}")
            arows.append([lab] + cells)
    if not F.empty:
        cells = []
        for sid in SITES:
            g = F[F['site'] == sid]
            cells.append('--' if g.empty else
                         f"tau {g['kendall_tau'].iloc[0]:.2f}, gap {np.abs(g['any_top1_clear'] - g['fixed_top1_clear']).mean():.1f}")
        arows.append(['One model per configuration (fidelity)'] + cells)
    srows = []
    RA = R[(R['tag'] == 'algos') & (R['allow_camera'] == 1) & (R['U'] == 1)] if not R.empty else R
    if not RA.empty:
        from scipy.stats import wilcoxon as _wx
        blocks = RA.pivot_table(index=['site', 'repeat'], columns='algo', values='hv')      # paired by site + seed
        ranks = blocks.rank(axis=1, ascending=False)
        wtl = {a: [0, 0, 0] for a in ALGO_NAMES}
        for _, g in RA.groupby('site'):
            piv = g.pivot_table(index='repeat', columns='algo', values='hv')
            for a in piv.columns:
                if a != 'nsga2' and 'nsga2' in piv:
                    p = ranksums(piv[a].dropna(), piv['nsga2'].dropna()).pvalue
                    wtl[a][1 if p >= 0.05 else (0 if piv[a].mean() > piv['nsga2'].mean() else 2)] += 1
        for a in ALGO_NAMES:
            if a not in blocks:
                continue
            h = blocks[a].dropna()
            g = RA[RA['algo'] == a]
            p = '--'
            if a != 'nsga2' and 'nsga2' in blocks:
                pair = blocks[[a, 'nsga2']].dropna()
                if len(pair) > 5 and (pair[a] != pair['nsga2']).any():
                    p = f"{_wx(pair[a], pair['nsga2']).pvalue:.1e}"
            srows.append([ALGO_NAMES[a], len(h), f'{h.max():.4f}', f'{h.median():.4f}', f'{h.min():.4f}',
                          f'{h.mean():.4f} $\\pm$ {h.std(ddof=0):.4f}', f"{g['igd'].mean():.4f}",
                          f"{g['wall_s'].mean():.0f}", f'{ranks[a].mean():.2f}', p,
                          '--' if a == 'nsga2' else '/'.join(str(x) for x in wtl[a])])
        s0 = RA[RA['algo'] == 'nsga2']['s0_hv']
        if len(s0):
            srows.append(['Exhaustive S$_0$ (reference)', '--', f'{s0.mean():.4f}', '--', '--', '--', '0', '--', '--', '--', '--'])
    # (c) configurations selected by the optimizer (decision variables), fold 0 / seed 0
    crows = []
    T = main_runs(read('configs_test'))
    RM = main_runs(R) if not R.empty else R
    if not RM.empty and not T.empty:
        sel = RM[(RM['protocol'] == 'within') & (RM['fold'] == 0) & (RM['seed'] == 0) & (RM['algo'] == 'nsga2')
                 & (RM['allow_camera'] == 1) & (RM['repeat'] == 0)]
        allp = RM[(RM['protocol'] == 'within') & (RM['algo'] == 'nsga2') & (RM['allow_camera'] == 1) & (RM['repeat'] == 0)]
        for r in sel.sort_values(['site', 'U']).itertuples():
            for rule, lab in (('rule_overhead', 'min overhead'), ('rule_energy', 'min energy')):
                t = T[(T['run'] == r.run) & (T['config'] == getattr(r, rule))]
                if t.empty:
                    continue
                t = t.iloc[0]
                same = allp[(allp['site'] == r.site) & (allp['U'] == r.U)][rule].str.split('|').str[0]
                freq = 100 * (same == getattr(r, rule).split('|')[0]).mean()
                on = lambda m: 'Y' if t[m] == 1 else '--'                               # noqa: E731
                rate = '/'.join(str(int(t[f'd_{m}'])) if t[m] == 1 else '-' for m in ('gps', 'lidar', 'camera', 'radar'))
                res = '/'.join((f"{t['q_lidar']:g} m" if t['lidar'] == 1 else '-',
                                f"{int(t['q_camera'])} strips" if t['camera'] == 1 else '-',
                                f"{int(t['q_radar'])} bins" if t['radar'] == 1 else '-'))
                crows.append([int(r.site), DAYNIGHT[int(r.site)], int(r.U), lab, on('gps'), on('lidar'), on('camera'),
                              on('radar'), rate, res, int(t['K']), int(t['N']), t['pi'], f"{t['top1_clear']:.1f}",
                              f"{t[f'overhead_u{int(r.U)}']:.3f}", f"{t[f'energy_u{int(r.U)}']:.4f}",
                              f"{t['latency_ms']:.1f}", f'{freq:.0f}'])
    if not arows and not srows and not crows:
        return note('Table IV: no ablation / algorithm results yet')
    write_panels('Table4_ablation_search', 'ablations (change in Top-1, * p < 0.05), search algorithms, selected configurations', [
        ('Model ablations (fold 0)', ['Variant'] + [f'S{s}' for s in SITES], arows),
        ('Search algorithms, U = 1 (30 independent runs x 4 sites)',
         ['Algorithm', 'Runs', 'HV best', 'HV median', 'HV worst', 'HV mean $\\pm$ std', 'IGD', 'Time s',
          'Friedman rank', 'p vs NSGA-II', '+/=/-'], srows),
        ('Configurations selected by NSGA-II (fold 0; last column: % of runs choosing the same sensor set)',
         ['Site', 'Time', 'U', 'Rule', 'GPS', 'LiDAR', 'Camera', 'Radar', 'Rate d (G/L/C/R)', 'Resolution (L/C/R)',
          'K', 'N', 'Placement', 'Top-1 %', 'O', 'E J', 'L ms', 'Same set %'], crows)])


# ------------------------------------------------------------------ figures
def best_by(T, K, N, cond):
    """Per run: best Top-1 among configurations satisfying cond at (K, N); returns Series by run."""
    g = T[(T['K'] == K) & (T['N'] == N) & cond(T)]
    return g.groupby('run')


def fig2():
    TH, T = read('tracking_theory'), main_runs(read('configs_test'), 'within')
    if TH.empty:
        return note('Fig. 2: tracking_theory.csv empty')
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw=dict(width_ratios=[1, 1.25]))
    for sid in SITES:
        g = TH[TH['site'] == sid]
        a.scatter(g['emp_all'], g['prop1_markov'], s=12, color=SITE_COLORS[sid], marker='o', linewidths=0, label=f'S{sid}')
        a.scatter(g['emp_all'], g['prop1'], s=12, facecolors='none', edgecolors=SITE_COLORS[sid], marker='^', linewidths=0.8)
    a.scatter([], [], s=12, color=INK2, marker='o', label='Prop. 2 (Markov)')
    a.scatter([], [], s=12, facecolors='none', edgecolors=INK2, marker='^', label='Prop. 1 (bound)')
    a.plot([0, 100], [0, 100], color=INK2, lw=0.8, ls='--')
    a.set_xlabel('Measured radio-only tracking Top-1 %')
    a.set_ylabel('Theory %')
    a.set_title('(a) Analytical against measured radio-only tracking', fontsize=7.5, loc='left')
    a.legend(fontsize=6, loc='upper left', ncol=2)
    Ks = (0, 2, 4, 8, 16)
    if not T.empty:
        for sid in SITES:
            Ts = T[T['site'] == sid]
            meas, pred = [], []
            for K in Ks:
                se = best_by(Ts, K, 50, lambda d: d['group'] != 'radio-only')['top1_all'].max()
                tr = best_by(Ts, K, 50, lambda d: d['pi'] == 'track')['top1_all'].max()
                both = pd.concat([se, tr], axis=1, keys=['s', 't']).dropna()
                pm = TH[(TH['site'] == sid) & (TH['K'] == K) & (TH['N'] == 50)]['prop1_markov']
                meas.append((both['s'] - both['t']).mean() if len(both) else np.nan)
                pred.append(se.mean() - pm.iloc[0] if len(se) and len(pm) else np.nan)
            b.plot(Ks, meas, color=SITE_COLORS[sid], marker='o', ms=3, label=f'S{sid} measured')
            b.plot(Ks, pred, color=SITE_COLORS[sid], ls='--', lw=1.0, label=f'S{sid} vs Prop. 2')
        b.legend(fontsize=5.5, ncol=2)
    b.axhline(0, color=INK2, lw=0.6)
    b.set_xlabel('Probed beams $K$ ($N$ = 50)')
    b.set_xticks([0, 2, 4, 8, 16])
    b.set_ylabel('Sensor gain over tracking (pts)')
    b.set_title('(b) Value of sensing for a fixed $K$', fontsize=7.5, loc='left')
    save_fig(fig, 'Fig2_theory')


def fig3():
    """Headline figure: (a) probing overhead vs Top-1, (b) probing overhead vs energy (within-site, sites 31-34)."""
    keep = lambda df: df[df['site'].isin(SITES)] if len(df) else df
    B, O = keep(main_runs(read('baselines'), 'within')), keep(main_runs(read('ours_merged'), 'within'))
    Kd = keep(main_runs(read('kang'), 'within'))
    if B.empty or O.empty:
        return note('Fig. 3: baselines / ours_merged empty')
    GREY, BLUE, ORANGE = GROUP_STYLE['radio-only']['color'], GROUP_STYLE['GPS']['color'], GROUP_STYLE['GPS + BS sensors']['color']
    pts = []
    def add(lab, df, col, mk, ours):
        if len(df):
            pts.append(dict(lab=lab, df=df, col=col, mk=mk, ours=ours))
    add('NR-like tracking (B3)', baseline_rows(B, 'B3', 8, 10, None), GREY, 's', False)
    add('Adaptive probing B8, GPS, $N$=10', baseline_rows(B, 'B8_gps', None, 10, 0.9), BLUE, 'o', False)
    add('Adaptive probing B8, GPS, $N$=50 (hindsight)', baseline_rows(B, 'B8_gps', None, 50, 0.9), BLUE, 'D', False)
    add('Adaptive probing B8, all sensors, $N$=50 (hindsight)', baseline_rows(B, 'B8_all', None, 50, 0.9), ORANGE, '^', False)
    add('Ours: min energy (radio-only)', O[O['rule'] == 'nr_energy'], GREY, '*', True)
    add('Ours: min overhead with $E\\leq$50 mJ (GPS)', O[O['rule'] == 'nr_overhead_ebudget'], BLUE, '*', True)
    add('Ours: min overhead (GPS + BS sensors)', O[O['rule'] == 'nr_overhead'], ORANGE, '*', True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw=dict(wspace=0.28))
    for p in pts:
        df = p['df'].groupby('run')[['overhead_u1', 'top1_clear', 'energy_u1']].mean()
        x, y, e = df['overhead_u1'].mean(), df['top1_clear'].mean(), df['energy_u1'].mean()
        ci = 1.96 * df['top1_clear'].std() / np.sqrt(len(df))
        p.update(x=x, y=y, e=e)
        kw = dict(color=p['col'], marker=p['mk'], ms=13 if p['ours'] else 6.5, mec='white' if p['ours'] else p['col'],
                  mfc=p['col'] if p['ours'] else 'white', mew=0.8 if p['ours'] else 1.4, zorder=4 if p['ours'] else 3, ls='none')
        a.errorbar(x, y, yerr=ci, elinewidth=0.8, capsize=0, ecolor=p['col'], label=p['lab'], **kw)
        b.plot(x, e, **kw)
    P = {p['lab']: p for p in pts}
    r, o = P['NR-like tracking (B3)'], P['Ours: min overhead with $E\\leq$50 mJ (GPS)']
    yA = 99.0
    a.annotate('', xy=(o['x'], yA), xytext=(r['x'], yA),
               arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.4, shrinkA=0, shrinkB=0))
    for xx in (o['x'], r['x']):
        a.plot([xx, xx], [yA, P[[k for k in P if P[k]['x'] == xx][0]]['y']], color=BLUE, lw=0.6, ls=':', zorder=1)
    a.text((r['x'] + o['x']) / 2, yA + 0.12, f"{100 * (1 - o['x'] / r['x']):.0f}% less probing, "
           f"{'< 1' if abs(o['y'] - r['y']) < 1 else f'{o[chr(121)] - r[chr(121)]:+.1f}'} pt accuracy loss", color=BLUE, fontsize=7, ha='center', va='bottom', fontweight='bold')
    if not Kd.empty:
        km = [Kd[(Kd['baseline'] == bid) & Kd['config'].astype(str).str.startswith(pref)].groupby('run')[['top1_clear', 'overhead_u1']].mean().mean()
              for _, bid, pref in KANG]
        t1 = [k['top1_clear'] for k in km]
        a.text(0.02, 0.03, f"Kang et al. (B12, B13), below the axis: {min(t1):.0f} to {max(t1):.0f}% "
               f"at $O\\approx${np.mean([k['overhead_u1'] for k in km]):.2f}",
               transform=a.transAxes, fontsize=6.3, color=INK2, ha='left', va='bottom')
    a.set_ylim(92, 99.9)
    for ax in (a, b):
        ax.set_xlim(0.08, 0.235)
        ax.set_xlabel('Probing overhead $O$ (fraction of a full sweep)')
        ax.spines[['top', 'right']].set_visible(False)
    a.set_ylabel('Top-1 accuracy (%)')
    a.set_title('(a) Accuracy against probing (mean, 95% CI)', fontsize=8, loc='left')
    b.set_yscale('log')
    b.set_ylim(3e-5, 5)
    b.set_ylabel('Energy per frame (J)')
    b.set_title('(b) Energy against probing', fontsize=8, loc='left')
    s, g, al = P['Ours: min energy (radio-only)'], o, P['Ours: min overhead (GPS + BS sensors)']
    for lo, hi, x0, txt in ((s['e'], g['e'], s['x'] + 0.012, '+ GPS'), (g['e'], al['e'], g['x'] + 0.012, '+ LiDAR, camera, radar')):
        b.annotate('', xy=(x0, hi * 0.85), xytext=(x0, lo * 1.15), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9))
        b.text(x0 + 0.004, np.sqrt(lo * hi), f'{txt}: $\\times${hi / lo:.0f} energy', fontsize=6.5, color=INK2,
               ha='left', va='center')
    b.text(al['x'] + 0.006, al['e'] * 1.6, f"only {100 * (1 - al['x'] / g['x']):.0f}% less probing than GPS alone",
           fontsize=6.5, color=ORANGE, ha='left', va='bottom', fontweight='bold')
    h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.6, frameon=False,
               columnspacing=1.2, handletextpad=0.4, markerscale=0.8)
    save_fig(fig, 'Fig3_answer')


def fig4():
    T = main_runs(read('configs_test'), 'within')
    if T.empty:
        return note('Fig. 4: configs_test.csv empty')
    Ks, Ns = (0, 2, 4, 8, 16), (5, 10, 20, 50)
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.9), sharey=True)
    im = None
    for ax, sid in zip(axes, SITES):
        Ts = T[T['site'] == sid]
        if Ts.empty:
            ax.set_visible(False)
            continue
        G = np.full((len(Ks), len(Ns)), np.nan)
        for i, K in enumerate(Ks):
            for j, N in enumerate(Ns):
                se = best_by(Ts, K, N, lambda d: d['group'] != 'radio-only')['top1_clear'].max()
                tr = best_by(Ts, K, N, lambda d: d['pi'] == 'track')['top1_clear'].max()
                both = pd.concat([se, tr], axis=1, keys=['s', 't']).dropna()
                if len(both):
                    G[i, j] = (both['s'] - both['t']).mean()
        lim = np.nanmax(np.abs(G)) if np.isfinite(G).any() else 1
        im = ax.imshow(G, cmap='PuOr_r', vmin=-lim, vmax=lim, aspect='auto', origin='lower')
        for i in range(len(Ks)):
            for j in range(len(Ns)):
                if np.isfinite(G[i, j]):
                    ax.text(j, i, f'{G[i, j]:.0f}', ha='center', va='center', fontsize=6)
        ax.set_xticks(range(len(Ns)), Ns)
        ax.set_yticks(range(len(Ks)), Ks)
        ax.set_xlabel('Sweep interval N')
        ax.set_title(f'Scenario {sid}', fontsize=8)
        ax.grid(False)
    axes[0].set_ylabel('Probed beams K')
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.8, label='Sensor gain (Top-1 pts)')
    save_fig(fig, 'Fig4_gain')


def fig5():
    H, V, T = read('hv_traces'), read('configs_val'), main_runs(read('configs_test'), 'loso')
    H = H[(H['tag'] == 'algos') & (H['allow_camera'] == 1) & (H['U'] == 1)] if not H.empty else H
    if H.empty and T.empty:
        return note('Fig. 5: no algorithm or new-site results yet')
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2))
    if not H.empty:
        h = H[H['site'] == (31 if (H['site'] == 31).any() else H['site'].iloc[0])]
        for a, g in h.groupby('algo'):
            st = g.groupby('generation')['hv'].agg(['mean', 'std'])
            ax[0].plot(st.index, st['mean'], color=ALGO_COLORS[a], label=ALGO_NAMES[a])
            ax[0].fill_between(st.index, st['mean'] - st['std'], st['mean'] + st['std'], color=ALGO_COLORS[a],
                               alpha=0.15, lw=0)
        ax[0].set_title(f"(a) S{int(h['site'].iloc[0])}, {h['repeat'].nunique()} runs, mean $\\pm$ std", fontsize=7.5)
        ax[0].set_xlabel('Generation')
        ax[0].set_ylabel('Hypervolume (val.)')
        ax[0].legend(fontsize=5.5, ncol=2)
    else:
        ax[0].set_visible(False)
    for axx, sid, tag in ((ax[1], 31, '(b)'), (ax[2], 34, '(c)')):
        v = V[(V['protocol'] == 'loso') & (V['site'] == sid) & (V['seed'] == 0) & (V['tag'] == '')] if not V.empty else V
        t = T[(T['site'] == sid) & (T['seed'] == 0)] if not T.empty else T
        if v.empty or t.empty:
            axx.set_visible(False)
            continue
        staircase(axx, v['overhead_u1'], v['top1_clear'], color='#2a78d6', label='training sites (val.)')
        staircase(axx, t['overhead_u1'], t['top1_clear'], color='#eb6834', label=f'new site S{sid}')
        axx.set_xscale('log')
        axx.set_xlabel('Probing overhead O')
        axx.set_ylabel('Top-1 % (clear)')
        axx.set_title(f'{tag} new site S{sid} ({DAYNIGHT[sid]})', fontsize=7.5)
        axx.legend(fontsize=6, loc='lower right')
    fig.tight_layout()
    save_fig(fig, 'Fig5_search_transfer')


def main():
    table2()
    table3()
    table4()
    fig2()
    fig3()
    fig4()
    fig5()
    print('  manual: Table I (related work), Fig. 1 (methodology; input panel from make_examples.py)')


if __name__ == '__main__':
    main()
