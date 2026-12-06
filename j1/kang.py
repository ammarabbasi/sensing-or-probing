"""
kang.py
-------
Reimplementation of the two closest baselines of Kang et al., "Sensing-Aided Vehicular Beam Tracking:
System Gain Over Link Feedback and Probe-Verified Sensing Invocation", arXiv 2610.20196 (v3, Oct 2026),
Sec. IV-A, Sec. V and Algorithm 1. Reference code: github.com/jeongwankang95/sensing-aided-beam-tracking (src/replay_core.py, Ctl and RS;
checked line by line on 2026-11-19: same tracker, windows, alarm, escalation, re-sweep, admission and collapse rules).

    B12  feedback-only innovation tracker (no sensors)
    B13  probe-verified sensing controller (track / trial / sense) on top of B12

Adaptation to the J1 replay (stated in the paper's methods):
    * The pass-start full sweep is the link setup (charged in J1, uncharged in Kang; reported both ways).
    * Kang allows one uncharged read of the served-beam power per frame (power alarm); kept here.
    * Sensing proposal pi_t: the J1 any-configuration model for a chosen sensor set, with the cue
      "last acquired beam" and "frames since acquisition" in place of the sweep cue (no periodic sweeps).
    * Beam indices 0..63 and powers in dB: P(a) < p_acq * 10^(-eta/10)  <=>  P_dB(a) < p_acq_dB - eta.
Constants are the paper's values; the slack delta of B12 is chosen per site on the validation passes
(the paper's rule: lowest mean loss), and B13 uses the paper's fixed delta = 0.6.
"""

import numpy as np
import torch

from j1.config_space import SENSORS
from j1.models.anyconfig import cfg_onehot, EMB

PAPER = dict(lam=0.3, sigma_f=0.1, sigma0=1.5, sigma_min=0.2, eta=2.0, T=16, W_max=10, e_max=8,
             theta_on=0.8, theta_off=0.5, margin=0.5, L=2, N_bl=256, K_chk=4, k_rs=3, delta_ctrl=0.6)
DELTA_GRID = (0.4, 0.5, 0.6, 0.8, 1.0, 1.2)          # selection grid; covers the paper's chosen values 0.4-0.8
DELTA_CURVE = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0)   # full probes-vs-loss curve


class _Tracker:
    """Feedback-only innovation tracker state for one pass (Kang Sec. IV-A, Eqs. 3-4)."""

    def __init__(self, b0, p0_db, delta, P=PAPER):
        self.P, self.delta = P, delta
        self.b_acq, self.p_acq = int(b0), float(p0_db)
        self.v, self.sig, self.n, self.e, self.fire = 0.0, P['sigma0'], 0, 1, False

    def predict(self):
        return int(np.clip(round(self.b_acq + self.v * self.n), 0, 63))

    def uncertainty(self):
        return max(self.sig, self.P['sigma_min']) * self.n

    def acquire(self, b, p_db, c):
        P = self.P
        nn = max(self.n, 1)
        self.sig = (1 - P['lam']) * self.sig + P['lam'] * (abs(b - c) / nn + P['sigma_f'])
        self.v = (1 - P['lam']) * self.v + P['lam'] * (b - self.b_acq) / nn
        if p_db < self.p_acq - 2 * P['eta']:          # failed reacquisition: escalate the next window
            self.e, self.fire = min(2 * self.e, P['e_max']), True
        else:
            self.e, self.fire = 1, False
        self.b_acq, self.p_acq, self.n = int(b), float(p_db), 0


def _window(c, W):
    return np.arange(max(0, c - W), min(63, c + W) + 1)


def _nbr(p):
    return np.arange(max(0, p - 1), min(63, p + 1) + 1)


class KangRunner:
    """Runs B12 / B13 on the passes of a J1 Evaluator (same frames, labels and metrics)."""

    def __init__(self, E, sensors=('camera',), d=1, q=1.0):
        self.E, self.Fs, self.sensors = E, E.Fs, tuple(sensors)
        self.d, self.q = d, q
        self._embs = None

    # ------------------------------------------------------------------ sensing proposal
    def _prep(self):
        from j1.config_space import make
        cfg = make(self.sensors, 0, 50, 'guided')
        self.cfg = cfg
        self._embs = {m: self.E._emb(cfg, m) for m in SENSORS if cfg.on(m)}
        self.on_row = torch.tensor([[float(cfg.on(m)) for m in SENSORS]])
        self.cfg_row = torch.from_numpy(cfg_onehot(np.array([[cfg.d(m) for m in SENSORS]]),
                                                   np.array([[cfg.q(m) for m in SENSORS]], float), np.array([cfg.N])))

    def _propose(self, row, b_acq, n, prev):
        if self._embs is None:
            self._prep()
        mdl = self.E.model.to('cpu')
        emb = {m: (self._embs[m][row:row + 1] if m in self._embs else torch.zeros(1, EMB)) for m in SENSORS}
        with torch.no_grad():
            s = mdl.head(emb, self.on_row, self.cfg_row, torch.tensor([b_acq]), torch.tensor([min(n, 49) / 50.0]),
                         torch.tensor([prev])).numpy()[0]
        return int(np.argmax(s))

    # ------------------------------------------------------------------ one pass
    def _pass(self, frames, offset, delta, sensing):
        P, Fs = PAPER, self.Fs
        pdb = Fs.power_db
        n_f = len(frames)
        chosen = np.zeros(n_f, np.int64)
        probes = np.zeros(n_f, np.int64)          # charged probes per frame (setup sweep excluded)
        ran = np.zeros(n_f, bool)
        t0 = frames[0]
        chosen[0] = Fs.y[t0]                       # link setup: one full sweep at pass start
        tr = _Tracker(chosen[0], pdb[t0, chosen[0]], delta)
        mode, k_tr, k_chk, r_bl = 'track', 0, 0, 0
        for j in range(1, n_f):
            t = frames[j]
            tr.n += 1
            r_bl = max(0, r_bl - 1)
            fin = Fs.finite[t]
            c = tr.predict()
            if not fin:                            # no valid measurement: keep the previous beam
                chosen[j] = chosen[j - 1]
                continue
            if sensing and j == P['k_rs']:         # post-setup coarse re-sweep (every 4th beam, then +-2)
                S1 = np.arange(0, 64, 4)
                b1 = int(S1[np.argmax(pdb[t, S1])])
                S2 = np.setdiff1d(np.arange(max(0, b1 - 2), min(63, b1 + 2) + 1), S1)
                S = np.r_[S1, S2]
                b = int(S[np.argmax(pdb[t, S])])
                probes[j] = len(S)
                tr = _Tracker(b, pdb[t, b], delta)
                chosen[j] = b
                mode = 'track'
                continue
            # trial opening is checked at the start of the frame, before any tracker probing
            # (reference code src/replay_core.py, Ctl.step)
            if sensing and mode == 'track' and tr.sig > P['theta_on'] and r_bl == 0:
                mode, k_tr = 'trial', 0
            if mode == 'sense':
                k_chk += 1
                ran[j] = True
                p = self._propose(offset + j, tr.b_acq, tr.n, chosen[j - 1])
                a = p
                if k_chk >= P['K_chk'] or tr.fire:
                    S = _nbr(p)
                    q = int(S[np.argmax(pdb[t, S])])
                    probes[j] = len(S)
                    collapse = pdb[t, q] < tr.p_acq - 2 * P['eta']
                    tr.acquire(q, pdb[t, q], p)
                    a, k_chk = q, 0
                    if collapse:
                        mode, r_bl = 'track', P['N_bl']
                if mode == 'sense' and tr.sig < P['theta_off']:
                    mode = 'track'
                chosen[j] = a
            elif mode == 'trial':
                k_tr += 1
                ran[j] = True
                p = self._propose(offset + j, tr.b_acq, tr.n, chosen[j - 1])
                a = c
                S = _nbr(p)
                q = int(S[np.argmax(pdb[t, S])])
                probes[j] = len(S)
                if pdb[t, q] >= pdb[t, a] + P['margin']:
                    tr.acquire(q, pdb[t, q], c)
                    a, mode, k_chk = q, 'sense', 0
                elif k_tr >= P['L']:
                    mode, r_bl = 'track', P['N_bl']
                chosen[j] = a
            else:                                   # track (feedback-only innovation tracker)
                u = tr.uncertainty()
                if tr.fire or u > tr.delta or tr.n >= P['T']:
                    W = int(np.clip(np.ceil(u) * tr.e, 1, P['W_max']))
                    S = _window(c, W)
                    b = int(S[np.argmax(pdb[t, S])])
                    probes[j] = len(S)
                    tr.acquire(b, pdb[t, b], c)
                    chosen[j] = b
                else:
                    chosen[j] = c
            # power alarm on the served beam (one uncharged read per frame)
            if pdb[t, chosen[j]] < tr.p_acq - P['eta']:
                tr.fire = True
        return chosen, probes, ran

    def run(self, delta, sensing):
        chosen = np.zeros(len(self.E.idx), np.int64)
        probes = np.zeros(len(self.E.idx), np.int64)
        ran = np.zeros(len(self.E.idx), bool)
        o = 0
        for p in self.E.passes:
            c, pr, rn = self._pass(p, o, delta, sensing)
            chosen[o:o + len(p)], probes[o:o + len(p)], ran[o:o + len(p)] = c, pr, rn
            o += len(p)
        self.E.model.to(self.E.device)
        return chosen, probes, ran

    def metrics(self, chosen, probes, ran, U=1):
        Fs, idx = self.Fs, self.E.idx
        y, fin, clr = Fs.y[idx], Fs.finite[idx], Fs.clear[idx]
        hit = chosen == y
        pdb = Fs.power_db[idx]
        loss = pdb.max(1) - pdb[np.arange(len(idx)), chosen]
        pos = Fs.pos[idx]
        n_frames = len(idx)
        n_pass = len(self.E.passes)
        ppf = float(probes.sum() / n_frames)                       # Kang accounting (setup uncounted)
        ppf_setup = float((probes.sum() + 64 * n_pass) / n_frames)   # J1 accounting (setup sweep charged)
        m10 = fin & (pos >= 1) & (pos <= 10)
        pp, o = [], 0
        for p in self.E.passes:
            sl = slice(o, o + len(p))
            pp.append([int((hit[sl] & clr[sl]).sum()), int(clr[sl].sum()), float(loss[sl][fin[sl]].sum()),
                       int(fin[sl].sum())])
            o += len(p)
        return dict(top1_clear=100 * float(hit[clr].mean()) if clr.any() else float('nan'),
                    top1_all=100 * float(hit[fin].mean()), loss_db=float(loss[fin].mean()),
                    outage_1db=100 * float((loss[fin] > 1).mean()), outage_3db=100 * float((loss[fin] > 3).mean()),
                    top1_first10=100 * float(hit[m10].mean()) if m10.any() else float('nan'),
                    probes_per_frame=ppf, probes_per_frame_with_setup=ppf_setup,
                    overhead=U * ppf_setup / 64.0, model_run_frac=float(ran[fin].mean()),
                    n_clear=int(clr.sum()), n_all=int(fin.sum()), per_pass=pp)


def select_delta(val_runners, grid=DELTA_GRID):
    """Kang's rule for B12: the slack with the lowest mean loss on the validation passes."""
    best = None
    for dl in grid:
        losses = []
        for R in val_runners:
            ch, pr, rn = R.run(dl, sensing=False)
            losses.append(R.metrics(ch, pr, rn)['loss_db'])
        v = float(np.mean(losses))
        if best is None or v < best[1]:
            best = (dl, v)
    return best[0]
