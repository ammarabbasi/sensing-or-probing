"""
plot_style.py
-------------
Shared style and writers for make_paper.py and make_supp.py (tables and figures are built ONLY from
results/csv/*.csv, written by export_csv.py).

Colours: validated categorical slots (dataviz reference palette, light): blue, orange, aqua (+ yellow as a
4th line colour); gray = radio-only / reference. Identity is never colour-only: markers + legends.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.environ.get('J1_CSV_DIR', os.path.join(HERE, '..', 'results', 'csv'))          # override for tests
_MAN_LOCAL = os.path.join(HERE, '..', '..', 'manuscript')     # working copy; the public repository writes to paper_outputs/
MAN = os.environ.get('J1_MAN_DIR', _MAN_LOCAL if os.path.isdir(_MAN_LOCAL) else os.path.join(HERE, '..', 'paper_outputs'))
SITES = (31, 32, 33, 34)
DAYNIGHT = {9: 'day', 31: 'day', 32: 'day', 33: 'night', 34: 'night', 35: 'day'}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
GROUP_STYLE = {'radio-only': dict(color='#8a8986', marker='s'),
               'GPS': dict(color='#2a78d6', marker='o'),
               'GPS + BS sensors': dict(color='#eb6834', marker='^'),
               'BS sensors (no GPS)': dict(color='#1baf7a', marker='D')}
SITE_COLORS = {31: '#2a78d6', 32: '#eb6834', 33: '#1baf7a', 34: '#eda100'}
ALGO_COLORS = {'nsga2': '#2a78d6', 'nsga3': '#eb6834', 'moead': '#1baf7a', 'smsemoa': '#eda100',
               'random': '#e87ba4', 'wsum': '#008300'}
ALGO_NAMES = {'nsga2': 'NSGA-II', 'nsga3': 'NSGA-III', 'moead': 'MOEA/D', 'smsemoa': 'SMS-EMOA',
              'random': 'random search', 'wsum': 'weighted sum'}

plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'lines.linewidth': 1.5, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def read(name):
    """One exported CSV as a DataFrame (empty frame if missing or empty)."""
    p = os.path.join(CSV, f'{name}.csv')
    if not os.path.exists(p) and os.path.exists(p + '.gz'):     # large CSVs are gzipped in the public repository
        p += '.gz'
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return pd.DataFrame()
    df = pd.read_csv(p, keep_default_na=True)
    if 'tag' in df:
        df['tag'] = df['tag'].fillna('')
    return df


def note(msg):
    print(f'  [skip] {msg}')


def ms(v, digits=1):
    v = pd.Series(v, dtype=float).dropna()
    if v.empty:
        return '--'
    return f'{v.mean():.{digits}f}' + (f' $\\pm$ {v.std(ddof=0):.{digits}f}' if len(v) > 1 else '')


def holm(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def save_fig(fig, name, sub=''):
    d = os.path.join(MAN, 'figures', sub)
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, f'{name}.pdf'))
    fig.savefig(os.path.join(d, f'{name}.png'), dpi=200)
    plt.close(fig)
    print(f'  figure {os.path.join(sub, name)}')


def write_panels(name, caption, panels, sub=''):
    """One LaTeX file with stacked sub-tables + one CSV per panel. panels = [(title, header, rows)]."""
    d = os.path.join(MAN, 'tables', sub)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f'{name}.tex'), 'w') as f:
        f.write(f'% generated from results/csv by scripts/{"make_supp" if sub else "make_paper"}.py -- {caption}\n')
        for k, (title, header, rows) in enumerate(panels):
            if len(panels) > 1:
                f.write(f'\\textbf{{({chr(97 + k)}) {title}}}\\\\[2pt]\n')
            f.write('\\begin{tabular}{' + 'l' * len(header) + '}\n\\toprule\n' + ' & '.join(header) + ' \\\\\n\\midrule\n')
            for r in rows:
                f.write(' & '.join(str(v) for v in r) + ' \\\\\n')
            f.write('\\bottomrule\n\\end{tabular}\\\\[6pt]\n')
            suffix = f'_{chr(97 + k)}' if len(panels) > 1 else ''
            pd.DataFrame(rows, columns=header).to_csv(os.path.join(d, f'{name}{suffix}.csv'), index=False)
    print(f'  table {os.path.join(sub, name)}: ' + ', '.join(f'{len(p[2])} rows' for p in panels))


def staircase(ax, x, y, **kw):
    """Upper-left Pareto staircase (min x, max y)."""
    pts = sorted(zip(x, y))
    best, xs, ys = -np.inf, [], []
    for a, b in pts:
        if b > best:
            xs.append(a)
            ys.append(b)
            best = b
    if xs:
        ax.step(xs, ys, where='post', **kw)


def legend_visible(axes, **kw):
    for ax in reversed(list(np.ravel(axes))):
        if ax.get_visible() and ax.get_legend_handles_labels()[0]:
            ax.legend(**kw)
            return


def main_runs(df, protocol=None, site=None):
    """Main runs only (no algorithm-comparison / noise tags), sigma = 0 when present."""
    if df.empty:
        return df
    m = df['tag'] == '' if 'tag' in df else np.ones(len(df), bool)
    if 'sigma_db' in df:
        m &= df['sigma_db'].fillna(0) == 0
    if protocol:
        m &= df['protocol'] == protocol
    if site is not None:
        m &= df['site'] == site
    return df[m]
