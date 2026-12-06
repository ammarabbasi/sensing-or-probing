"""
metrics.py
----------
Evaluation metrics for beam prediction. `scores` are logits or probabilities
of shape (N, B); `y` are true beams (N,), 0-indexed.

topk_accuracy  : cumulative Top-k (%), as in the original code's evaluate_predictions
dba_score      : DeepSense challenge 2022 Distance-Based Accuracy (K=3, Delta=5)
power_ratio    : average received-power ratio of the top-1 beam vs the optimal beam
beam_distance  : mean |top-1 - y| (original code) and its distribution
"""

import numpy as np


def _topk_idx(scores, k):
    scores = np.asarray(scores)
    return np.argsort(-scores, axis=1)[:, :k]


def topk_accuracy(scores, y, kmax=5):
    y = np.asarray(y)
    top = _topk_idx(scores, kmax)
    hit = (top == y[:, None])
    cum = np.cumsum(hit.mean(axis=0))
    return {f'top{k}': float(cum[k - 1] * 100) for k in range(1, kmax + 1)}


def dba_score(scores, y, K=3, delta=5):
    """DBA = (1/K) sum_{k=1..K} Y_k,
    Y_k = 1 - (1/N) sum_n min_{k'<=k} min(|yhat_{n,k'} - y_n| / delta, 1).
    """
    y = np.asarray(y)
    top = _topk_idx(scores, K)
    d = np.minimum(np.abs(top - y[:, None]) / float(delta), 1.0)   # (N, K)
    running_min = np.minimum.accumulate(d, axis=1)                  # min over k' <= k
    Yk = 1.0 - running_min.mean(axis=0)                             # (K,)
    return float(Yk.mean())


def power_ratio(scores, power, noise_floor=None):
    """P_R = mean_n (P[n, top1] - Pv) / (P[n, best] - Pv). power: (N, B) linear."""
    power = np.asarray(power, dtype=np.float64)
    top1 = _topk_idx(scores, 1)[:, 0]
    if noise_floor is None:
        noise_floor = float(np.min(power))
    num = power[np.arange(len(power)), top1] - noise_floor
    den = power.max(axis=1) - noise_floor
    ok = den > 0
    return float(np.mean(num[ok] / den[ok]))


def beam_distance(scores, y):
    y = np.asarray(y)
    top1 = _topk_idx(scores, 1)[:, 0]
    d = np.abs(top1 - y)
    return {'beam_dist_mean': float(d.mean()), 'beam_dist_hist': np.bincount(d, minlength=64).tolist()}


def evaluate_scores(scores, y, power=None, noise_floor=None):
    out = topk_accuracy(scores, y)
    out['dba'] = dba_score(scores, y)
    bd = beam_distance(scores, y)
    out['beam_dist_mean'] = bd['beam_dist_mean']
    if power is not None:
        out['power_ratio'] = power_ratio(scores, power, noise_floor)
    out['n'] = int(len(y))
    return out
