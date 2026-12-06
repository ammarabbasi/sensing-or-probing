"""
lookup.py
---------
Classical lookup-table baselines from the original work.

LUT-Full : argmax over the whole range-angle map (flattened index) -> most
           frequent beam for that index in training (original baseline.py).
LUT-AoI  : angle bin = argmax over angles of the range-summed amplitude inside
           an area of interest [r_lo, r_hi] (TCOM eq. 14) -> most frequent beam
           for that angle bin in training (TCOM eqs. 15-16).
Both return score matrices (N, 64) so the standard metrics apply: the k-th
choice is the beam of the k-th distinct strongest cell/angle (as in baseline.py).
"""

import numpy as np


def _fit_table(keys, y, n_keys, num_beams=64):
    table = np.full((n_keys, num_beams), 0, dtype=np.int64)
    np.add.at(table, (keys, y), 1)
    return table


def _scores_from_ranked_keys(ranked_keys, table, kmax=5, num_beams=64):
    """ranked_keys: (N, M) keys ordered by strength. Fill distinct beams in order."""
    best = table.argmax(1)
    has = table.max(1) > 0
    S = np.zeros((len(ranked_keys), num_beams), dtype=np.float32)
    for n, keys in enumerate(ranked_keys):
        chosen = []
        for k in keys:
            if not has[k]:
                continue
            b = best[k]
            if b not in chosen:
                chosen.append(b)
            if len(chosen) == kmax:
                break
        for rank, b in enumerate(chosen):
            S[n, b] = kmax - rank
    return S


class LookupFull:
    def fit(self, X, y):
        X = X.reshape(len(X), -1)
        self.n_keys = X.shape[1]
        self.table = _fit_table(X.argmax(1), y, self.n_keys)
        return self

    def predict(self, X, kmax=5):
        X = X.reshape(len(X), -1)
        ranked = np.argsort(-X, axis=1)[:, :2000]
        return _scores_from_ranked_keys(ranked, self.table, kmax)


class LookupAoI:
    def __init__(self, r_lo=35, r_hi=70):
        self.r_lo, self.r_hi = r_lo, r_hi

    def _angle_profile(self, X):
        X = X[:, 0] if X.ndim == 4 else X          # (N, Nr, Na)
        return X[:, self.r_lo:self.r_hi + 1, :].sum(axis=1)   # (N, Na)

    def fit(self, X, y):
        prof = self._angle_profile(X)
        self.table = _fit_table(prof.argmax(1), y, prof.shape[1])
        return self

    def predict(self, X, kmax=5):
        prof = self._angle_profile(X)
        ranked = np.argsort(-prof, axis=1)
        return _scores_from_ranked_keys(ranked, self.table, kmax)
