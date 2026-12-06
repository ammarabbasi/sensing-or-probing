"""
test_core.py
------------
Unit tests for metrics, splits, input transforms and models.
Run: python tests/test_core.py   (no pytest needed)
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1.eval.metrics import topk_accuracy, dba_score, power_ratio  # noqa: E402
from j1.data.splits import random_split, pass_split, pass_folds, check_no_leakage  # noqa: E402
from j1.preprocess.radar_maps import to_original, range_resample, normalize  # noqa: E402
from j1.models.nets import build_model, count_params  # noqa: E402


def test_topk():
    s = np.array([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1], [0.2, 0.3, 0.5]])
    y = np.array([1, 2, 0])
    r = topk_accuracy(s, y, kmax=3)
    assert abs(r['top1'] - 100 / 3) < 1e-9          # only sample 0 correct
    assert abs(r['top2'] - 100 / 3) < 1e-9          # sample 1: top2 = [0, 1|2 tie]; sample 2: [2, 1]
    assert abs(r['top3'] - 100.0) < 1e-9


def test_dba_hand():
    # one sample, true beam 10, predictions 10, 12, 30 -> Y1=1, Y2=1, Y3=1 -> DBA = 1
    s = np.zeros((1, 64)); s[0, 10], s[0, 12], s[0, 30] = 3, 2, 1
    assert abs(dba_score(s, np.array([10])) - 1.0) < 1e-12
    # predictions 13, 20, 8 with delta 5: d = 0.6, 1, 0.4 -> running min 0.6, 0.6, 0.4
    # Y = 0.4, 0.4, 0.6 -> DBA = 1.4 / 3
    s = np.zeros((1, 64)); s[0, 13], s[0, 20], s[0, 8] = 3, 2, 1
    assert abs(dba_score(s, np.array([10])) - 1.4 / 3) < 1e-12


def test_power_ratio():
    P = np.array([[1.0, 3.0, 2.0]])
    s = np.array([[0.0, 0.0, 1.0]])               # predicts beam 2 (power 2), best 3, floor 1
    assert abs(power_ratio(s, P, noise_floor=1.0) - 0.5) < 1e-12


def test_pass_split_no_leakage():
    seq = np.repeat(np.arange(20), np.random.RandomState(0).randint(50, 200, 20))
    tr, va, te = pass_split(seq, (0.7, 0.2, 0.1), seed=1)
    assert len(tr) + len(va) + len(te) == len(seq)
    check_no_leakage(seq, tr, va, te)
    folds = pass_folds(seq, k=5, seed=0)
    ev_all = np.concatenate([e for _, e in folds])
    assert np.array_equal(np.sort(ev_all), np.arange(len(seq)))      # every frame evaluated once
    for pool, ev in folds:
        check_no_leakage(seq, pool, ev)


def test_leakage_detected():
    seq = np.array([0, 0, 1, 1])
    try:
        check_no_leakage(seq, np.array([0, 2]), np.array([1, 3]))
        raise RuntimeError('leakage not detected')
    except AssertionError:
        pass


def test_random_split_sizes():
    tr, va, te = random_split(100, (0.7, 0.2, 0.1), 0)
    assert (len(tr), len(va), len(te)) == (70, 20, 10)


def test_to_original_matches_reference():
    """Stored map (mean + fftshift) -> original (sum, no shift) must equal the
    original Demirhan range_angle_map_single on a random cube."""
    rng = np.random.RandomState(0)
    X = (rng.randn(4, 256, 128) + 1j * rng.randn(4, 256, 128)).astype(np.complex64)
    # original code
    d = np.fft.fft(X, axis=1)
    d = d - np.mean(d, axis=2, keepdims=True)
    d = np.fft.fft(d, n=64, axis=0)
    ref = np.abs(d).sum(axis=2).T                          # (256, 64)
    # our stored format (preprocess_multi.compute_range_angle_map)
    Xc = X - X.mean(axis=2, keepdims=True)
    F = np.fft.fft2(Xc, s=(64, 256), axes=(0, 1))
    stored = np.fft.fftshift(np.abs(F).mean(axis=2).T, axes=1)
    ours = to_original(stored, 128)
    assert np.allclose(ours, ref, rtol=1e-4, atol=1e-3), np.abs(ours - ref).max()


def test_resample_identity():
    X = np.random.RandomState(0).rand(2, 100, 64).astype(np.float32)
    Y = range_resample(X, bin_m=0.25, out_bin_m=0.25, max_range_m=25.0)
    assert Y.shape == (2, 100, 64) and np.allclose(X, Y, atol=1e-6)


def test_normalize():
    X = np.random.RandomState(0).rand(3, 8, 8).astype(np.float32) * 100
    Y = normalize(X, 'log_minmax')
    assert np.allclose(Y.min(axis=(1, 2)), 0) and np.allclose(Y.max(axis=(1, 2)), 1)


def test_tcom_model():
    m = build_model('tcom_cnn')
    n = count_params(m)
    assert 170_000 < n < 180_000, n                 # paper: ~175k
    out = m(torch.zeros(2, 1, 256, 64))
    assert out.shape == (2, 64)
    m2 = build_model('tcom_cnn_any')
    assert m2(torch.zeros(2, 1, 240, 64)).shape == (2, 64)


if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_')]
    for t in tests:
        t()
        print('PASS', t.__name__)
    print(f'all {len(tests)} tests passed')
