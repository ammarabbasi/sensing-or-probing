"""
make_supp.py
------------
Supporting tables/figures (quoted as one sentence each in the text, or a supplementary file), built ONLY
from results/csv/*.csv. Output: manuscript/tables/supp/, manuscript/figures/supp/.

    S1 TCOM reproduction (reported vs ours, random and pass split)      reproduction.csv
    S2 radar-only cross-site Top-1 matrix                                cross_site.csv
    S3 prediction without probing (K = 0) per sensor set                 baselines.csv
    S4 single-frame diagnostics                                          diagnostics.csv
    S5 complexity and run times                                          complexity.csv, training.csv, search_runs.csv
    S6 best Top-1 per sensor group at N = 50 (GPS unavailable rows)      configs_test.csv
    S7 cost-constant sensitivity (+-50%, min-energy pick)                configs_val.csv, configs_test.csv
    S8 clear-frame threshold 2/3/4 dB                                    baselines.csv
    S9 user load U = 1/5/20/50: cheapest configuration reaching 90%      configs_test.csv
    S10 fidelity per configuration                                       fidelity.csv
    S11 Scenarios 9 and 35 (fewer sensors)                               configs_test.csv
    S12 hyper-parameters                                                 (static)
    SF1 fidelity scatter, SF2 power-loss CDF, SF3 probe-noise robustness

Usage: python scripts/export_csv.py && python scripts/make_supp.py
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from plot_style import (read, note, ms, save_fig, write_panels, legend_visible, main_runs, plt, SITES,  # noqa: E402
                        DAYNIGHT, INK2, GROUP_STYLE, SITE_COLORS)
from make_paper import baseline_rows  # noqa: E402

SUB = 'supp'


def table(name, caption, header, rows):
    if rows:
        write_panels(name, caption, [('', header, rows)], SUB)
    else:
        note(f'{name}: no data')


def s1_reproduction():
    P = read('reproduction')
    rows = []
    for (split, model), g in (P.groupby(['split', 'model']) if not P.empty else []):
        v = g.set_index('metric')
        rows.append([split, model] + [f"{v.loc[k, 'mean']:.2f}" if k in v.index else '--'
                                      for k in ('top1', 'top2', 'top3', 'top4', 'top5')])
    table('S1_reproduction', 'TCOM reproduction', ['Split', 'Model', 'Top-1', 'Top-2', 'Top-3', 'Top-4', 'Top-5'], rows)


def s2_cross_site():
    X = read('cross_site')
    if X.empty:
        return note('S2: no cross-site results')
    X = X[(X['metric'] == 'top1') & (X['norm'] == X['norm'].iloc[0])]
    piv = X.pivot_table(index='train_site', columns='test_site', values='mean')
    rows = [[int(i)] + [f'{v:.1f}' for v in r] for i, r in piv.iterrows()]
    table('S2_cross_site', 'radar-only Top-1, train (rows) -> test (columns)', ['Train'] + [str(int(c)) for c in piv.columns], rows)


def s3_no_probing():
    B = main_runs(read('baselines'), 'within')
    rows = []
    if not B.empty:
        for b, lab in (('B11', 'no sensors'), ('B5', 'GPS'), ('B4', 'radar'), ('B6', 'camera'), ('B7', 'all sensors')):
            for sid in SITES:
                g = baseline_rows(B[B['site'] == sid], b, 0, 10, None)
                if len(g):
                    rows.append([sid, lab, ms(g['top1_clear']), ms(g['top1_all']), ms(g['model_top1']), ms(g['model_top5']),
                                 ms(g['model_dba'], 3)])
    table('S3_no_probing', 'prediction without probing (K = 0, N = 10)', ['Site', 'Sensors', 'Top-1 clear', 'Top-1 all',
                                                                          'Model Top-1', 'Model Top-5', 'DBA'], rows)


def s4_diagnostics():
    D = read('diagnostics')
    if D.empty:
        return note('S4: no diagnostics')
    piv = D[D['metric'].isin(['top1', 'top5', 'dba'])].pivot_table(index=['site', 'method'], columns='metric', values='value')
    rows = [[s, m] + [f'{r.get(k, np.nan):.2f}' for k in ('top1', 'top5', 'dba')] for (s, m), r in piv.iterrows()]
    table('S4_diagnostics', 'single-frame diagnostics', ['Site', 'Method', 'Top-1', 'Top-5', 'DBA'], rows)


def s5_complexity():
    C, Tr, R = read('complexity'), read('training'), read('search_runs')
    NM = {'encoder_gps': 'GPS encoder', 'encoder_lidar': 'LiDAR encoder', 'encoder_camera': 'camera encoder', 'encoder_radar': 'radar encoder', 'head': 'fusion head', 'total': 'total'}
    rows = [[NM.get(r.component, str(r.component).replace('_', ' ')), int(r.params), '--' if pd.isna(r.mflops) else f'{r.mflops:.3f}',
             '--' if pd.isna(r.cpu_ms) else f'{r.cpu_ms:.3f}'] for r in C.itertuples()] if not C.empty else []
    if not Tr.empty:
        t = Tr[Tr['ablation'].isna()].groupby('run')['sec'].sum()
        rows.append(['training per run (s)', '--', '--', ms(t)])
    if not R.empty:
        rows.append(['NSGA-II search per (U, privacy) (s)', '--', '--', ms(main_runs(R)[lambda d: d['algo'] == 'nsga2']['wall_s'])])
    table('S5_complexity', 'complexity and run times', ['Component', 'Parameters', 'MFLOPs', 'CPU ms'], rows)


def s6_groups():
    T = main_runs(read('configs_test'), 'within')
    rows = []
    for sid in SITES:
        Ts = T[(T['site'] == sid) & (T['N'] == 50)] if not T.empty else T
        for K in (0, 2, 4):
            g = Ts[Ts['K'] == K] if not Ts.empty else Ts
            if g.empty:
                continue
            best = g.groupby(['run', 'group'])['top1_clear'].max().unstack()
            rows.append([sid, DAYNIGHT[sid], K] + [ms(best[c]) if c in best else '--' for c in GROUP_STYLE])
    table('S6_sensor_groups', 'best Top-1 (clear) per sensor group, N = 50', ['Site', 'Time', 'K'] + list(GROUP_STYLE), rows)


def s7_cost_sensitivity():
    from j1 import costs
    from j1.config_space import Config
    V, T = main_runs(read('configs_val'), 'within'), main_runs(read('configs_test'), 'within')
    rows = []
    if V.empty:
        return note('S7: no validation records')
    for sid in SITES:
        v = V[(V['site'] == sid) & (V['fold'] == 0) & (V['seed'] == 0)]
        if v.empty:
            continue
        cfgs = [Config((r.gps, r.lidar, r.camera, r.radar), (r.d_gps, r.d_lidar, r.d_camera, r.d_radar),
                       (r.q_gps, r.q_lidar, r.q_camera, r.q_radar), int(r.K), int(r.N), r.pi) for r in v.itertuples()]

        def pick(scale=None):
            e = np.array([costs.energy(c, 1, f, scale) for c, f in zip(cfgs, v['flops'].fillna(0))])
            ok = v['top1_clear'].values >= v['top1_clear'].max() - 1.0
            return v['config'].values[np.where(ok)[0][np.argmin(e[ok])]]
        base = pick()
        t = T[(T['site'] == sid) & (T['fold'] == 0) & (T['seed'] == 0)].set_index('config')['top1_clear']
        for k, c in costs.CONST.items():
            if c['verified']:
                continue
            for f in (0.5, 1.5):
                p = pick({k: f})
                rows.append([sid, k.replace('_', '\\_'), f, 'same' if p == base else 'CHANGED', p.replace('|', ' '),
                             f'{t[p]:.1f}' if p in t.index else '--'])
    table('S7_cost_sensitivity', 'cost-constant sensitivity (U = 1, fold 0)', ['Site', 'Constant', 'Scale', 'Pick',
                                                                               'Configuration', 'Test Top-1'], rows)


def s8_threshold():
    B = main_runs(read('baselines'), 'within')
    rows = []
    for sid in SITES:
        for lab, b, K, N in (('tracking K4', 'B2t', 4, 10), ('GPS-guided K4 N50', 'B5', 4, 50), ('all sensors K4 N50', 'B7', 4, 50)):
            g = baseline_rows(B[B['site'] == sid], b, K, N, None) if not B.empty else B
            if len(g):
                rows.append([sid, lab, ms(g['top1_clear2']), ms(g['top1_clear']), ms(g['top1_clear4'])])
    table('S8_clear_threshold', 'Top-1 vs clear-frame threshold', ['Site', 'Method', '2 dB', '3 dB (main)', '4 dB'], rows)


def s9_user_load():
    T = main_runs(read('configs_test'), 'within')
    rows = []
    for sid in SITES:
        Ts = T[(T['site'] == sid) & (T['top1_clear'] >= 90)] if not T.empty else T
        if Ts.empty:
            continue
        for U in (1, 5, 20, 50):
            cell = []
            for radio in (True, False):
                g = Ts[(Ts['group'] == 'radio-only') == radio]
                cell += [ms(g.groupby('run')[f'overhead_u{U}'].min(), 3), ms(g.groupby('run')[f'energy_u{U}'].min(), 4)]
            rows.append([sid, U] + cell)
    table('S9_user_load', 'cheapest configuration reaching Top-1 >= 90% (clear)', ['Site', 'U', 'O radio-only', 'E radio-only',
                                                                                   'O with sensors', 'E with sensors'], rows)


def s10_fidelity():
    F = read('fidelity')
    rows = [[r.site, r.kind, r.config.replace('|', ' '), f'{r.any_top1_clear:.1f}', f'{r.fixed_top1_clear:.1f}',
             f'{r.fixed_train_seconds:.0f}'] for r in F.itertuples()] if not F.empty else []
    table('S10_fidelity', 'any-configuration vs one model per configuration', ['Site', 'Kind', 'Configuration', 'Any-config',
                                                                               'Per-config', 'Train s'], rows)


def s11_restricted():
    T = main_runs(read('configs_test'), 'within')
    rows = []
    for sid in (9, 35):
        Ts = T[T['site'] == sid] if not T.empty else T
        for K in (0, 4):
            g = Ts[(Ts['K'] == K) & (Ts['N'] == 50)] if not Ts.empty else Ts
            if g.empty:
                continue
            best = g.groupby(['run', 'group'])['top1_clear'].max().unstack()
            rows.append([sid, K] + [ms(best[c]) if c in best else '--' for c in GROUP_STYLE])
    table('S11_restricted_sites', 'Scenarios 9 and 35 (Sce35: all frames); best Top-1 per group, N = 50',
          ['Site', 'K'] + list(GROUP_STYLE), rows)


def s12_hparams():
    rows = [['Optimizer', 'Adam, lr 1e-3, weight decay 1e-4, StepLR(10, 0.3)'], ['Epochs / batch', '30 / 128'],
            ['Model selection', 'lowest validation CE over fixed random configurations'],
            ['Sensor on-probability (training)', '0.5 each'], ['Previous-beam cue errors', 'exact 0.6, +-1 0.25, +-2..5 0.15'],
            ['NSGA-II', 'pop 48, 60 generations, SBX(0.9, 15), PM(20), integer rounding'],
            ['NSGA-III / MOEA/D', 'Das-Dennis 56 directions; MOEA/D 10 neighbours, p 0.7'],
            ['Independent search runs', '30 per algorithm'], ['Learning runs', '5 pass folds x 3 seeds per site (60 runs on sites 31-34)'],
            ['Clear frame', 'peak-to-median >= 3 dB'], ['Splits', 'test fold 20% of passes; rest 85/15 train/val by pass (68/12/20)'],
            ['LiDAR input', '120 x 41 sector (0.5 m x 2 deg), 2 channels']]
    table('S12_hparams', 'hyper-parameters', ['Setting', 'Value'], rows)


def sf1_fidelity():
    F = read('fidelity')
    if F.empty:
        return note('SF1: no fidelity results')
    fig, ax = plt.subplots(figsize=(3.0, 2.6))
    for sid, g in F.groupby('site'):
        ax.scatter(g['fixed_top1_clear'], g['any_top1_clear'], s=12, color=SITE_COLORS.get(sid, INK2), label=f'S{sid}')
    ax.plot([0, 100], [0, 100], color=INK2, lw=0.8, ls='--')
    ax.set_xlabel('One model per configuration, Top-1 %')
    ax.set_ylabel('Any-configuration model, Top-1 %')
    ax.legend(fontsize=6.5)
    save_fig(fig, 'SF1_fidelity', SUB)


def sf2_loss_cdf():
    H = main_runs(read('loss_hist'), 'within')
    if H.empty:
        return note('SF2: no loss histograms')
    lines = [('B1', 0, 10, 'hold', '#8a8986', ':'), ('B2t', 4, 10, 'tracking K4', '#8a8986', '-'),
             ('B5', 4, 50, 'GPS-guided K4 N50', '#2a78d6', '-'), ('B7', 4, 50, 'all sensors K4 N50', '#eb6834', '-')]
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.0), sharey=True)
    for ax, sid in zip(axes, SITES):
        h = H[(H['site'] == sid) & H['tau'].isna()]
        for b, K, N, lab, c, ls in lines:
            g = h[(h['baseline'] == b) & h['config'].str.contains(f'\\|K{K}\\|N{N}\\|', regex=True)]
            if len(g):
                s = g.groupby('bin_hi')['count'].sum().sort_index()
                ax.plot(s.index, 100 * s.cumsum() / s.sum(), color=c, ls=ls, label=lab)
        ax.set_xlim(0, 4)
        ax.set_title(f'Scenario {sid}', fontsize=8)
        ax.set_xlabel('Power loss (dB)')
    axes[0].set_ylabel('CDF (%)')
    legend_visible(axes, fontsize=5.5, loc='lower right')
    save_fig(fig, 'SF2_loss_cdf', SUB)


def sf3_noise():
    B = read('baselines')
    B = B[(B['protocol'] == 'within') & (B['tag'] == '')] if not B.empty else B
    if B.empty:
        return note('SF3: no baselines')
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for b, K, N, lab, c, mk in (('B2t', 8, 10, 'tracking K8', '#8a8986', 's'), ('B2t', 4, 10, 'tracking K4', '#8a8986', 'v'),
                                ('B5', 4, 10, 'GPS-guided K4', '#2a78d6', 'o'), ('B7', 4, 10, 'all sensors K4', '#eb6834', '^')):
        g = baseline_rows(B, b, K, N, None).groupby('sigma_db')['top1_clear'].mean()
        if len(g):
            ax.plot(g.index, g.values, color=c, marker=mk, ms=4, label=lab)
    ax.set_xlabel('Probe re-measurement noise sigma (dB)')
    ax.set_ylabel('Top-1 % (clear, N = 10)')
    ax.legend(fontsize=6.5)
    save_fig(fig, 'SF3_noise', SUB)


def main():
    for f in (s1_reproduction, s2_cross_site, s3_no_probing, s4_diagnostics, s5_complexity, s6_groups, s7_cost_sensitivity,
              s8_threshold, s9_user_load, s10_fidelity, s11_restricted, s12_hparams, sf1_fidelity, sf2_loss_cdf, sf3_noise):
        f()


if __name__ == '__main__':
    main()
