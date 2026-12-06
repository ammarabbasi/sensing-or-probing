"""
theory.py
---------
Closed-form results of EXPERIMENT_DESIGN.md sec. 7.

Prop. 1 (probing-only tracking)  window of K beams around the previous chosen beam,
    half-widths w- = (K-1)//2, w+ = K-1-w-, per-frame drift D = b*_t - b*_{t-1} i.i.d.,
    q = P(-w- <= D <= w+). Over one sweep interval (sweep frame included, always correct):
        Top1 >= (1/N) sum_{j=0}^{N-1} q^j = (1 - q^N) / (N (1 - q))
Prop. 2 (sensor-guided window)   Top1 = P(-w- <= b* - c <= w+), c = sensor-predicted centre:
    the beam-distance CDF of the sensor model at the window width.
Corollary (value of sensing)     dV(K, N) = Top1_guided(K, N) - Top1_track(K, N)
Prop. 1' (Markov drift, flicker)  the measured best beam flickers (lag-1 drift autocorrelation
    about -0.5), so Prop. 1 is loose. With a first-order Markov drift P(D_t | D_{t-1}) and a
    unimodal power profile (a beam outside the window is replaced by the window edge nearest to
    it), the tracking error e_t = chosen_t - y_t is a Markov chain on (e, D); its exact expected
    accuracy over a sweep interval is computed by dynamic programming (prop1_markov).
"""

import numpy as np


def half_widths(K):
    wm = (K - 1) // 2
    return wm, K - 1 - wm


def drift(Fs, idx=None):
    """Per-frame beam drift D_t = y_t - y_{t-1} inside passes (optionally restricted to frames idx)."""
    t = np.arange(Fs.n) if idx is None else np.asarray(idx)
    t = t[Fs.prev[t] >= 0]
    return Fs.y[t] - Fs.y[Fs.prev[t]]


def q_window(D, K):
    if K == 0:
        return float(np.mean(D == 0))
    wm, wp = half_widths(K)
    return float(np.mean((D >= -wm) & (D <= wp)))


def prop1_bound(q, N):
    if q >= 1.0:
        return 1.0
    return (1.0 - q ** N) / (N * (1.0 - q))


def prop1_table(D, K_values, N_values):
    return {(K, N): 100 * prop1_bound(q_window(D, K), N) for K in K_values for N in N_values}


def prop2_guided(dist_signed, K):
    """dist_signed = y - c (true beam minus sensor-predicted centre) on non-sweep frames."""
    if K == 0:
        return 100 * float(np.mean(dist_signed == 0))
    wm, wp = half_widths(K)
    return 100 * float(np.mean((dist_signed >= -wm) & (dist_signed <= wp)))


def drift_autocorr(Fs, idx=None, lag=1):
    """Lag-1 autocorrelation of the drift inside passes (checks the i.i.d. assumption)."""
    vals = []
    for p in Fs.pass_frames:
        if idx is not None and p[0] not in set(np.asarray(idx).tolist()):
            continue
        d = np.diff(Fs.y[p]).astype(float)
        if len(d) > lag + 2:
            vals.append((d[:-lag], d[lag:]))
    if not vals:
        return float('nan')
    a = np.concatenate([v[0] for v in vals])
    b = np.concatenate([v[1] for v in vals])
    return float(np.corrcoef(a, b)[0, 1])


def drift_transition(Fs, idx=None, dmax=8):
    """Empirical P(D_t = b | D_{t-1} = a) on drifts clipped to [-dmax, dmax], plus P(D_1)."""
    ev = None if idx is None else set(np.asarray(idx).tolist())
    nd = 2 * dmax + 1
    T = np.ones((nd, nd)) * 1e-3                       # light smoothing
    p0 = np.ones(nd) * 1e-3
    for p in Fs.pass_frames:
        if ev is not None and p[0] not in ev:
            continue
        d = np.clip(np.diff(Fs.y[p]), -dmax, dmax) + dmax
        if len(d):
            p0[d[0]] += 1
        for a, b in zip(d[:-1], d[1:]):
            T[a, b] += 1
    return T / T.sum(1, keepdims=True), p0 / p0.sum()


def prop1_markov(T, p0, K, N, dmax=8, emax=20):
    """Expected Top-1 of probing-only tracking over one sweep interval (sweep frame included).
    State after a frame: (error e = chosen - y clipped to [-emax, emax], last drift index)."""
    nd = 2 * dmax + 1
    ne = 2 * emax + 1
    wm, wp = half_widths(K) if K > 0 else (0, -1)
    # state distribution after the sweep frame: e = 0, drift unknown -> use p0 for the next drift
    P = np.zeros((ne, nd))
    acc = [1.0]
    first = True
    for j in range(1, N):
        Q = np.zeros((ne, nd))
        hit = 0.0
        for e in range(ne):
            for a in range(nd):
                w = P[e, a] if not first else (1.0 if e == emax else 0.0) / nd
                if w == 0:
                    continue
                nxt = p0 if first else T[a]
                for b in range(nd):
                    pb = w * nxt[b]
                    if pb == 0:
                        continue
                    D = b - dmax
                    # previous chosen = y_{t-1} + e_prev; new y_t = y_{t-1} + D
                    off = (e - emax) - D                 # chosen_{t-1} - y_t
                    if K == 0:
                        e_new = off
                    elif -wp <= off <= wm:               # y_t inside the window centred on chosen_{t-1}
                        e_new = 0
                    else:                                # nearest window edge
                        e_new = off - wm if off > wm else off + wp
                    e_new = int(np.clip(e_new, -emax, emax))
                    Q[e_new + emax, b] += pb
                    hit += pb * (e_new == 0)
        P = Q
        first = False
        acc.append(hit)
    return 100 * float(np.mean(acc))
