"""
config.py
---------
Paths and per-scenario metadata for J1.

Paths default to data/ inside the repository and can be overridden with environment
variables on the HPC:
    J1_DATA_ROOT   folder that contains processed_multi/ and scenarios/
    J1_OUT_ROOT    folder for results/, figures/, logs/, checkpoints/
"""

import os

DATA_ROOT = os.environ.get('J1_DATA_ROOT', os.path.join(os.path.dirname(__file__), '..', 'data'))
OUT_ROOT = os.environ.get('J1_OUT_ROOT', os.path.join(os.path.dirname(__file__), '..'))

PROCESSED_DIR = os.path.join(DATA_ROOT, 'processed_multi')
SCENARIO_DIR = os.path.join(DATA_ROOT, 'scenarios')
RESULTS_DIR = os.path.join(OUT_ROOT, 'results')
FIGURES_DIR = os.path.join(OUT_ROOT, 'figures')
LOGS_DIR = os.path.join(OUT_ROOT, 'logs')
CKPT_DIR = os.path.join(OUT_ROOT, 'checkpoints')

C = 3e8          # speed of light [m/s]
NUM_BEAMS = 64
NA = 64          # angle FFT size used for all range-angle maps


def range_bin_m(slope_hz_per_s, fs_hz, n_fft):
    """Range spacing of one FFT bin: c * fs / (2 * slope * N)."""
    return C * fs_hz / (2.0 * slope_hz_per_s * n_fft)


# Radar settings are taken from the DeepSense scenario pages (read 2026-10-22).
# 'verified' marks values that were checked against data; unverified values must
# not be used for range resampling until scripts/verify_range_bins.py confirms them.
SCENARIOS = {
    9: dict(
        name='scenario9', testbed=1, time='day', lidar=True,
        cube=(4, 256, 128), chirps=128, samples=256,
        slope=15.015e12, fs=5.0e6, verified=False,
        zip=None, prefix='', csv='scenario9.csv',
        beam_col='unit1_beam_index', pwr_col='unit1_pwr_60ghz', seq_col='seq_index',
    ),
    31: dict(
        name='scenario31', testbed=5, time='day', lidar=True,
        cube=(4, 256, 250), chirps=250, samples=256,
        slope=8.014e12, fs=6.2e6, verified=False,   # site lists "62000 Ksps" (likely typo)
        zip='scenario31_new.zip', prefix='scenario31/', csv='scenario31_dev.csv',
        beam_col='unit1_beam', pwr_col='unit1_pwr_60ghz', seq_col='seq_index',
    ),
    32: dict(
        name='scenario32', testbed=5, time='day', lidar=True,
        cube=(4, 256, 250), chirps=250, samples=256,
        slope=8.014e12, fs=6.2e6, verified=False,
        zip='scenario32.zip', prefix='', csv='scenario32_dev.csv',
        beam_col='unit1_beam', pwr_col='unit1_pwr_60ghz', seq_col='seq_index',
    ),
    33: dict(
        name='scenario33', testbed=5, time='night', lidar=True,
        cube=(4, 256, 250), chirps=250, samples=256,
        slope=8.014e12, fs=6.2e6, verified=False,
        zip='scenario33.zip', prefix='', csv='scenario33_dev.csv',
        beam_col='unit1_beam', pwr_col='unit1_pwr_60ghz', seq_col='seq_index',
    ),
    34: dict(
        name='scenario34', testbed=5, time='night', lidar=True,
        cube=(4, 256, 250), chirps=250, samples=256,
        slope=8.014e12, fs=6.2e6, verified=False,
        zip='scenario34_new.zip', prefix='scenario34/', csv='scenario34.csv',
        beam_col='unit1_beam', pwr_col='unit1_pwr_60ghz', seq_col='seq_index',
    ),
    35: dict(
        name='scenario35', testbed=None, time='day', lidar=False,
        cube=(4, 512, 250), chirps=250, samples=512,
        slope=15.015e12, fs=10.0e6, verified=False,  # site parameters contradict the data shape
        zip='scenario35.zip', prefix='scenario35/', csv='scenario35.csv',
        beam_col='best_beam', pwr_col='unit1_pwr', seq_col='seq_index',
    ),
}

for _s in SCENARIOS.values():
    _s['range_bin_m'] = range_bin_m(_s['slope'], _s['fs'], _s['samples'])

# Reported results of the original work (radar range-angle, Scenario 9), used in T3.
TCOM_REPORTED = {
    'source': 'Demirhan & Alkhateeb, GitHub README (WCNC 2022 / TCOM 2026), range-angle (64-pt)',
    'top1': 45.70, 'top2': 65.60, 'top3': 79.60, 'top4': 88.36, 'top5': 93.25,
    'n_samples': 6319, 'split': 'random 70/20/10',
}
