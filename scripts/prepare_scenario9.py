"""
prepare_scenario9.py
--------------------
Write processed_multi/scenario9/ in the same format as the other sites, reusing
the Scenario 9 range-angle maps computed for Paper 1 (Radar/processed/H_RA_all.npy,
same math as preprocess_multi.py) and adding the vehicle-pass index from the CSV.

Usage: python scripts/prepare_scenario9.py
"""

import os
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.config import DATA_ROOT, PROCESSED_DIR, SCENARIOS  # noqa: E402

SRC_MAPS = os.path.join(DATA_ROOT, 'Radar', 'processed', 'H_RA_all.npy')
SRC_LABELS = os.path.join(DATA_ROOT, 'Radar', 'processed', 'labels.npy')
CSV_PATH = os.path.join(DATA_ROOT, 'scenarios', 'scenario9', 'scenario9.csv')


def main():
    cfg = SCENARIOS[9]
    with open(CSV_PATH, encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    X = np.load(SRC_MAPS, mmap_mode='r')
    y_saved = np.load(SRC_LABELS)
    y_csv = np.array([int(float(r[cfg['beam_col']])) - 1 for r in rows], dtype=np.int64)
    seq = np.array([int(float(r[cfg['seq_col']])) for r in rows], dtype=np.int64)
    assert len(X) == len(rows) == len(y_saved), (len(X), len(rows), len(y_saved))
    assert np.array_equal(y_saved, y_csv), 'Paper-1 labels do not match the CSV order'
    out = os.path.join(PROCESSED_DIR, 'scenario9')
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, 'H_RA.npy'), np.asarray(X, dtype=np.float32))
    np.save(os.path.join(out, 'labels.npy'), y_csv)
    np.save(os.path.join(out, 'seq_index.npy'), seq)
    np.save(os.path.join(out, 'csv_index.npy'), np.arange(len(rows), dtype=np.int64))
    print(f'scenario9: {len(rows)} samples, {len(np.unique(seq))} passes, maps {X.shape} -> {out}')


if __name__ == '__main__':
    main()
