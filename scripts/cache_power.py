"""
cache_power.py
--------------
Read the 64-beam received-power vector of every kept sample and save
processed_multi/scenarioXX/power.npy (aligned with csv_index.npy).
Scenarios 31-35 are read directly from their zips; Scenario 9 from its folder.

Usage: python scripts/cache_power.py [--scenarios 9 31 32 33 34 35]
"""

import os
import io
import sys
import csv
import zipfile
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import PROCESSED_DIR, SCENARIO_DIR, SCENARIOS  # noqa: E402


def read_rows(cfg, zf):
    if zf is None:
        with open(os.path.join(SCENARIO_DIR, cfg['name'], cfg['csv']), encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    with zf.open(cfg['prefix'] + cfg['csv']) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig')))


def read_power(cfg, zf, rel):
    rel = rel.lstrip('./')
    if zf is None:
        txt = open(os.path.join(SCENARIO_DIR, cfg['name'], rel)).read()
    else:
        txt = zf.read(cfg['prefix'] + rel).decode()
    v = np.array([float(t) for t in txt.split()], dtype=np.float32)
    if v.size != 64:
        raise ValueError(f'{rel}: {v.size} values')
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', type=int, nargs='+', default=[9, 31, 32, 33, 34, 35])
    args = ap.parse_args()
    for sid in args.scenarios:
        cfg = SCENARIOS[sid]
        out = os.path.join(PROCESSED_DIR, f'scenario{sid}')
        csv_idx = np.load(os.path.join(out, 'csv_index.npy'))
        zf = zipfile.ZipFile(os.path.join(SCENARIO_DIR, cfg['zip'])) if cfg['zip'] else None
        rows = read_rows(cfg, zf)
        P = np.zeros((len(csv_idx), 64), dtype=np.float32)
        nan_mask = np.zeros(len(csv_idx), dtype=bool)
        nan = 0
        for j, i in enumerate(csv_idx):
            P[j] = read_power(cfg, zf, rows[i][cfg['pwr_col']])
            if not np.all(np.isfinite(P[j])):
                nan += 1
                nan_mask[j] = True
                P[j] = np.nan_to_num(P[j], nan=0.0)   # challenge convention: NaN -> 0
        if zf:
            zf.close()
        y = np.load(os.path.join(out, 'labels.npy'))
        agree = float((P.argmax(1) == y).mean() * 100)
        agree_ok = float((P[~nan_mask].argmax(1) == y[~nan_mask]).mean() * 100)
        np.save(os.path.join(out, 'power.npy'), P)
        np.save(os.path.join(out, 'power_nan.npy'), nan_mask)
        print(f'scenario{sid}: power {P.shape}, rows with NaN: {nan}, argmax(power)==label: {agree:.1f}% (non-NaN rows: {agree_ok:.1f}%)')


if __name__ == '__main__':
    main()
