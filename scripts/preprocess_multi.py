"""
preprocess_multi.py
-------------------
Compute range-angle maps (H_RA) for DeepSense Scenarios 31-35 directly from
the downloaded zip archives (no extraction needed).

Same processing as preprocess.py (clutter removal over chirps, 2D FFT over
antenna/range per chirp, magnitude averaged over chirps, angle fftshift),
vectorized over chirps and generalized to the cube shape of each scenario:
    Scenario 9      : (4, 256, 128)  .mat   (handled by preprocess.py)
    Scenarios 31-34 : (4, 256, 250)  .npy
    Scenario 35     : (4, 512, 250)  .npy   -> H_RA is 512 x 64

Output per scenario (in processed_multi/scenarioXX/):
    - H_RA.npy      : (N, Nr, 64) float32
    - labels.npy    : (N,) int64, optimal beam index (0-indexed)
    - csv_index.npy : (N,) int64, row number in the scenario CSV
    - seq_index.npy : (N,) int64, sequence id (for leakage-free splits)

Usage:
    python scripts/preprocess_multi.py                    # all scenarios
    python scripts/preprocess_multi.py --scenarios 32 33  # selected scenarios
    python scripts/preprocess_multi.py --limit 5          # quick test
"""

import os
import io
import csv
import argparse
import zipfile
import numpy as np
from tqdm import tqdm

# ─── Paths ────────────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from j1.config import DATA_ROOT, PROCESSED_DIR  # noqa: E402
ZIP_DIR    = os.path.join(DATA_ROOT, 'scenarios')     # DeepSense 6G scenario zip files
OUTPUT_DIR = PROCESSED_DIR

Na = 64   # angle FFT size (zero-padded from 4 antennas)

# ─── Per-scenario archive layout ──────────────────────────────────────────────
SCENARIOS = {
    31: dict(zip='scenario31_new.zip', prefix='scenario31/', csv='scenario31_dev.csv',
             radar_col='unit1_radar', beam_col='unit1_beam', seq_col='seq_index'),
    32: dict(zip='scenario32.zip',     prefix='',            csv='scenario32_dev.csv',
             radar_col='unit1_radar', beam_col='unit1_beam', seq_col='seq_index'),
    33: dict(zip='scenario33.zip',     prefix='',            csv='scenario33_dev.csv',
             radar_col='unit1_radar', beam_col='unit1_beam', seq_col='seq_index'),
    34: dict(zip='scenario34_new.zip', prefix='scenario34/', csv='scenario34.csv',
             radar_col='unit1_radar', beam_col='unit1_beam', seq_col='seq_index'),
    35: dict(zip='scenario35.zip',     prefix='scenario35/', csv='scenario35.csv',
             radar_col='unit1_radar', beam_col='best_beam',  seq_col='seq_index'),
}


# ─── Preprocessing Function ───────────────────────────────────────────────────
def compute_range_angle_map(X):
    """
    Args:
        X : np.ndarray  shape (Ma, Nr, Mc)  complex64  (antennas, range samples, chirps)
    Returns:
        H_RA : np.ndarray  shape (Nr, Na)  float32
    """
    Nr = X.shape[1]
    X_clean = X - X.mean(axis=2, keepdims=True)                 # clutter removal
    F = np.fft.fft2(X_clean, s=(Na, Nr), axes=(0, 1))          # (Na, Nr, Mc)
    H_RA = np.abs(F).mean(axis=2).T.astype(np.float32)         # (Nr, Na)
    return np.fft.fftshift(H_RA, axes=1)


def process_scenario(num, cfg, limit=None):
    zpath = os.path.join(ZIP_DIR, cfg['zip'])
    out   = os.path.join(OUTPUT_DIR, f'scenario{num}')
    os.makedirs(out, exist_ok=True)

    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        with zf.open(cfg['prefix'] + cfg['csv']) as f:
            rows = list(csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig')))
        if limit:
            rows = rows[:limit]

        maps, labels, csv_idx, seq_idx = [], [], [], []
        missing_radar, missing_beam = 0, 0
        for i, row in enumerate(tqdm(rows, ncols=80, desc=f'Scenario {num}')):
            member = cfg['prefix'] + row[cfg['radar_col']].lstrip('./')
            beam   = row[cfg['beam_col']]
            if member not in names:
                missing_radar += 1
                continue
            if beam in ('', 'nan', 'NaN'):
                missing_beam += 1
                continue
            with zf.open(member) as f:
                X = np.load(io.BytesIO(f.read()), allow_pickle=False)
            maps.append(compute_range_angle_map(X))
            labels.append(int(float(beam)) - 1)
            csv_idx.append(i)
            seq_idx.append(int(float(row[cfg['seq_col']])))

    H_RA = np.stack(maps)
    np.save(os.path.join(out, 'H_RA.npy'),      H_RA)
    np.save(os.path.join(out, 'labels.npy'),    np.array(labels, dtype=np.int64))
    np.save(os.path.join(out, 'csv_index.npy'), np.array(csv_idx, dtype=np.int64))
    np.save(os.path.join(out, 'seq_index.npy'), np.array(seq_idx, dtype=np.int64))

    print(f'  Scenario {num}: kept {len(labels)}/{len(rows)} '
          f'(no radar file: {missing_radar}, no beam label: {missing_beam}), '
          f'H_RA {H_RA.shape}, cube {X.shape}, beams used {len(set(labels))}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenarios', type=int, nargs='+', default=sorted(SCENARIOS))
    parser.add_argument('--limit', type=int, default=None, help='first N rows only (testing)')
    args = parser.parse_args()

    for num in args.scenarios:
        process_scenario(num, SCENARIOS[num], args.limit)
    print('\nDone!')


if __name__ == '__main__':
    main()
