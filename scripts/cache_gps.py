"""
cache_gps.py
------------
Cache GPS for every kept sample:
    gps_tx.npy   (N, 2) float64  transmitter (unit2) latitude, longitude
    gps_bs.npy   (2,)   float64  base station (unit1) latitude, longitude (static)
    gps_interp.npy (N,) bool     unit2 position was interpolated (if the CSV says so)
and the derived local geometry (East-North relative to the base station):
    tx_en.npy    (N, 2) float64  [east, north] in metres
    tx_dist.npy  (N,)   float64  horizontal distance BS -> Tx [m]
    tx_bearing.npy (N,) float64  bearing BS -> Tx, degrees clockwise from north

Usage: python scripts/cache_gps.py [--scenarios 9 31 32 33 34 35]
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

TX_COL = {9: 'unit2_loc', 31: 'unit2_loc', 32: 'unit2_loc', 33: 'unit2_loc', 34: 'unit2_loc', 35: 'unit2_gps'}
BS_COL = {9: 'unit1_loc', 31: 'unit1_loc', 32: 'unit1_loc', 33: 'unit1_loc', 34: 'unit1_loc', 35: 'unit1_gps'}
EARTH_R = 6371008.8


def latlon_to_en(lat, lon, lat0, lon0):
    """Equirectangular East-North [m] around (lat0, lon0); accurate to cm over < 1 km."""
    e = np.radians(lon - lon0) * EARTH_R * np.cos(np.radians(lat0))
    n = np.radians(lat - lat0) * EARTH_R
    return e, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', type=int, nargs='+', default=[9, 31, 32, 33, 34, 35])
    args = ap.parse_args()
    for sid in args.scenarios:
        cfg = SCENARIOS[sid]
        out = os.path.join(PROCESSED_DIR, f'scenario{sid}')
        csv_idx = np.load(os.path.join(out, 'csv_index.npy'))
        zf = zipfile.ZipFile(os.path.join(SCENARIO_DIR, cfg['zip'])) if cfg['zip'] else None

        def read(rel):
            rel = rel.lstrip('./')
            if zf is None:
                return open(os.path.join(SCENARIO_DIR, cfg['name'], rel)).read()
            return zf.read(cfg['prefix'] + rel).decode()

        if zf is None:
            rows = list(csv.DictReader(open(os.path.join(SCENARIO_DIR, cfg['name'], cfg['csv']), encoding='utf-8-sig')))
        else:
            rows = list(csv.DictReader(io.TextIOWrapper(zf.open(cfg['prefix'] + cfg['csv']), encoding='utf-8-sig')))

        bs = np.array([float(t) for t in read(rows[0][BS_COL[sid]]).split()][:2])
        tx = np.zeros((len(csv_idx), 2))
        interp = np.zeros(len(csv_idx), dtype=bool)
        for j, i in enumerate(csv_idx):
            v = [float(t) for t in read(rows[i][TX_COL[sid]]).split()]
            tx[j] = v[:2]
            flag = rows[i].get('unit2_interpolated_position', '0') or '0'
            interp[j] = float(flag) > 0
        if zf:
            zf.close()
        e, n = latlon_to_en(tx[:, 0], tx[:, 1], bs[0], bs[1])
        dist = np.hypot(e, n)
        bearing = (np.degrees(np.arctan2(e, n)) + 360) % 360
        np.save(os.path.join(out, 'gps_tx.npy'), tx)
        np.save(os.path.join(out, 'gps_bs.npy'), bs)
        np.save(os.path.join(out, 'gps_interp.npy'), interp)
        np.save(os.path.join(out, 'tx_en.npy'), np.stack([e, n], 1))
        np.save(os.path.join(out, 'tx_dist.npy'), dist)
        np.save(os.path.join(out, 'tx_bearing.npy'), bearing)
        print(f'scenario{sid}: BS {bs.round(6)}, Tx distance median {np.median(dist):.1f} m '
              f'[{dist.min():.1f}, {dist.max():.1f}], bearing range [{bearing.min():.0f}, {bearing.max():.0f}] deg, '
              f'interpolated {interp.sum()}')


if __name__ == '__main__':
    main()
