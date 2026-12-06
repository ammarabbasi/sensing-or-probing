"""
select.py
---------
Sequential beam selection with sweeps and probing (EXPERIMENT_DESIGN.md sec. 5), and its metrics.

For every evaluation pass, frame by frame:
    pos mod N == 0 : full sweep, chosen beam = argmax of the 64 measured powers (= label)
    otherwise      : probe set S_t
                       track  : K consecutive beams centred on the previously chosen beam
                       sweepwin (baseline B2): K beams centred on the last sweep beam (no tracking)
                       guided : the model's top-K beams (model sees sensors + cue)
                     chosen = argmax over S_t of the measured power (+ optional N(0, sigma^2) dB
                     re-measurement noise); K = 0 -> previous beam (track) or model argmax (guided)
Passes are processed in parallel (one model call per frame position).

Metrics (per configuration)
    top1_clear  Top-1 of the chosen beam on clear-peak frames (MAIN), top1_all on all finite frames
    loss_db     mean 10log10(P_best / P_chosen) over finite frames; outage_1db, outage_3db
    model_top1/3/5, model_dba  model-only ranking on non-sweep frames (guided; literature comparability)
    lost_run    mean length (frames) of runs with loss > 3 dB (track recovery)
    top1_first10 acquisition: Top-1 on pass positions 1..10 (right after the pass-start sweep)
    top1_clear2/4 clear-frame threshold sensitivity; loss_hist / dist_hist for the CDF figure
    per_pass    per-pass counts for pass-level bootstrap CIs
"""

import time
import numpy as np
import torch

from j1.config_space import switch_frames, SENSORS
from j1.models.anyconfig import cfg_onehot, count_flops, EMB, CFG_DIM
from j1.train.anyconfig_train import sensor_inputs
from j1.eval.metrics import topk_accuracy, dba_score
from j1 import costs


LOSS_BINS = np.r_[np.arange(0, 3, 0.1), np.arange(3, 10.01, 0.5)]     # power-loss histogram edges [dB]


def window(centre, K):
    lo = np.clip(centre - (K - 1) // 2, 0, 64 - K)
    return lo[:, None] + np.arange(K)[None, :]


class Evaluator:
    """Scores configurations on fixed evaluation passes of one site. Sensor embeddings are cached
    per (sensor, decimation, resolution, N, GPS state) because they do not depend on the
    sequential beam choice."""

    def __init__(self, model, gnorm, Fs, eval_idx, device, bs=512):
        self.model, self.gnorm, self.Fs, self.device, self.bs = model, gnorm, Fs, device, bs
        self.model.eval()
        ev = set(np.asarray(eval_idx).tolist())
        self.passes = [p for p in Fs.pass_frames if p[0] in ev]
        self.idx = np.concatenate(self.passes) if self.passes else np.zeros(0, int)
        self.loc = {int(t): k for k, t in enumerate(self.idx)}
        self.cache = {}
        self._lat = None
        self._flops = {}

    # ---------------------------------------------------------- embeddings
    def _emb(self, cfg, m):
        gi = SENSORS.index('gps')
        key = (m, cfg.d(m), cfg.q(m), cfg.N) + ((cfg.on('gps'), cfg.d('gps')) if m == 'lidar' else ())
        if key in self.cache:
            return self.cache[key]
        Fs, idx = self.Fs, self.idx
        n = len(idx)
        on = np.zeros((n, len(SENSORS)), np.float32)
        on[:, SENSORS.index(m)] = 1
        if m == 'lidar' and cfg.on('gps'):
            on[:, gi] = 1
        decim = np.array([[cfg.d(s) for s in SENSORS]] * n)
        res = np.array([[cfg.q(s) for s in SENSORS]] * n, dtype=np.float64)
        N = np.full(n, cfg.N)
        b_s = Fs.y[Fs.frame_at(idx, Fs.pos[idx] % cfg.N)]
        out = torch.zeros(n, EMB)
        with torch.no_grad():
            for s in range(0, n, self.bs):
                sl = slice(s, s + self.bs)
                inp = sensor_inputs(Fs, idx[sl], on[sl], decim[sl], res[sl], N[sl], b_s[sl], self.gnorm,
                                    getattr(self.model, 'ablation', ()))
                rows, x = inp[m]
                out[s:s + len(rows)] = self.model.encode(m, torch.from_numpy(np.ascontiguousarray(x))
                                                         .float().to(self.device)).cpu()
        self.cache[key] = out
        return out

    # ---------------------------------------------------------- latency / flops
    def flops(self, cfg):
        on = tuple(m for m in SENSORS if cfg.on(m))
        if cfg.pi != 'guided':
            return 0.0
        if on not in self._flops:
            self._flops[on] = count_flops(self.model, on)['total']
        return float(self._flops[on])

    def infer_ms(self, cfg, reps=30):
        """Measured batch-1 inference time on this machine: encoders that are on + head."""
        if cfg.pi != 'guided':
            return 0.0
        if self._lat is None:
            self._lat = {}
            shapes = {'gps': (1, 5), 'lidar': (1, 2, 120, 41), 'camera': (1, 512, 7), 'radar': (1, 1, 256, 64)}
            dev = 'cpu'
            mdl = self.model.to(dev)
            with torch.no_grad():
                for m in SENSORS:
                    x = torch.zeros(shapes[m])
                    for _ in range(5):
                        mdl.encode(m, x)
                    t0 = time.perf_counter()
                    for _ in range(reps):
                        mdl.encode(m, x)
                    self._lat[m] = (time.perf_counter() - t0) / reps * 1e3
                emb = {m: torch.zeros(1, EMB) for m in SENSORS}
                args = (torch.zeros(1, len(SENSORS)), torch.zeros(1, CFG_DIM),
                        torch.zeros(1, dtype=torch.long), torch.zeros(1), torch.zeros(1, dtype=torch.long))
                t0 = time.perf_counter()
                for _ in range(reps):
                    mdl.head(emb, *args)
                self._lat['head'] = (time.perf_counter() - t0) / reps * 1e3
            self.model.to(self.device)
        return self._lat['head'] + sum(self._lat[m] for m in SENSORS if cfg.on(m))

    # ---------------------------------------------------------- sequential run
    def run(self, cfg, sigma_db=0.0, seed=0, tau=None):
        """tau: adaptive probing (baseline B8, arXiv 2603.24024 simplified): probe the smallest
        top-k set whose softmax mass reaches tau (k <= 16) instead of a fixed K."""
        Fs = self.Fs
        self.k_used = []
        rng = np.random.RandomState(seed)
        n = len(self.idx)
        chosen = np.zeros(n, np.int64)
        scores_all = np.full((n, 64), np.nan, np.float32)
        F_sw = switch_frames(cfg.pi)              # switchF: sensors only in pass frames 1..F, then track
        guided = cfg.pi == 'guided' or F_sw is not None
        if guided:
            emb_full = {m: self._emb(cfg, m) for m in SENSORS if cfg.on(m)}
            on_row = torch.tensor([[float(cfg.on(m)) for m in SENSORS]])
            cfg_row = torch.from_numpy(cfg_onehot(np.array([[cfg.d(m) for m in SENSORS]]),
                                                  np.array([[cfg.q(m) for m in SENSORS]], float),
                                                  np.array([cfg.N])))
            mdl = self.model.to('cpu')
        L = max((len(p) for p in self.passes), default=0)
        offs = np.cumsum([0] + [len(p) for p in self.passes])[:-1]
        lens = np.array([len(p) for p in self.passes])
        last_beam = np.zeros(len(self.passes), np.int64)          # previously chosen beam per pass
        sweep_beam = np.zeros(len(self.passes), np.int64)
        for j in range(L):
            act = np.where(lens > j)[0]
            rows = offs[act] + j
            t = self.idx[rows]
            if j % cfg.N == 0:
                chosen[rows] = Fs.y[t]
                sweep_beam[act] = Fs.y[t]
                last_beam[act] = Fs.y[t]
                continue
            if guided and (F_sw is None or j <= F_sw):
                B = len(act)
                emb = {m: emb_full[m][rows] if m in emb_full else torch.zeros(B, EMB) for m in SENSORS}
                abl = getattr(self.model, 'ablation', ())
                no_cue = 'no_cue' in abl
                prev_in = np.full(B, 64) if (no_cue or 'no_prev' in abl) else last_beam[act]
                with torch.no_grad():
                    s = mdl.head(emb, on_row.expand(B, -1), cfg_row.expand(B, -1) * (0.0 if 'no_cfg' in abl else 1.0),
                                 torch.from_numpy(np.zeros(B, np.int64) if no_cue else sweep_beam[act]),
                                 torch.full((B,), 0.0 if no_cue else (j % cfg.N) / 50.0),
                                 torch.from_numpy(prev_in.astype(np.int64))).numpy()
                scores_all[rows] = s
                if tau is not None:
                    order = np.argsort(-s, 1)
                    p = np.exp(s - s.max(1, keepdims=True))
                    p /= p.sum(1, keepdims=True)
                    cum = np.cumsum(np.take_along_axis(p, order, 1), 1)
                    k = np.minimum((cum < tau).sum(1) + 1, 16)
                    self.k_used += k.tolist()
                    pick = np.empty(B, np.int64)
                    for i in range(B):
                        Si = order[i, :k[i]]
                        mi = Fs.power_db[t[i], Si] + (sigma_db * rng.randn(len(Si)) if sigma_db else 0)
                        pick[i] = Si[np.argmax(mi)]
                    pick = np.where(Fs.finite[t], pick, last_beam[act])
                    chosen[rows] = pick
                    last_beam[act] = pick
                    continue
                S = np.argsort(-s, 1)[:, :max(cfg.K, 1)]
                if cfg.K == 0:
                    pick = S[:, 0]
                else:
                    meas = Fs.power_db[t[:, None], S] + (sigma_db * rng.randn(*S.shape) if sigma_db else 0)
                    pick = S[np.arange(B), meas.argmax(1)]
            else:
                centre = sweep_beam[act] if cfg.pi == 'sweepwin' else last_beam[act]
                if cfg.K == 0:
                    pick = centre
                else:
                    S = window(centre, cfg.K)
                    meas = Fs.power_db[t[:, None], S] + (sigma_db * rng.randn(*S.shape) if sigma_db else 0)
                    pick = S[np.arange(len(act)), meas.argmax(1)]
            miss = ~Fs.finite[t]                       # no valid measurement: keep the previous beam
            if miss.any():
                pick = np.where(miss, last_beam[act], pick)
            chosen[rows] = pick
            last_beam[act] = pick
        if guided:
            self.model.to(self.device)
        return chosen, scores_all

    def evaluate(self, cfg, sigma_db=0.0, seed=0, U=1, cost_scale=None, keep_per_pass=True, tau=None):
        Fs, idx = self.Fs, self.idx
        chosen, scores = self.run(cfg, sigma_db, seed, tau)
        if tau is not None:                       # adaptive probing: costs use the mean K actually probed
            from dataclasses import replace
            k_mean = float(np.mean(self.k_used)) if self.k_used else 0.0
            cfg = replace(cfg, K=k_mean)
        y = Fs.y[idx]
        fin, clr = Fs.finite[idx], Fs.clear[idx]
        hit = chosen == y
        pdb = Fs.power_db[idx]
        loss = pdb.max(1) - pdb[np.arange(len(idx)), chosen]
        r = dict(config=cfg.name + (f'|adaptive_tau{tau}' if tau is not None else ''), cfg=cfg.as_dict(),
                 sigma_db=sigma_db, U=U, tau=tau,
                 top1_clear=100 * float(hit[clr].mean()) if clr.any() else float('nan'),
                 top1_all=100 * float(hit[fin].mean()) if fin.any() else float('nan'),
                 loss_db=float(loss[fin].mean()), loss_db_clear=float(loss[clr].mean()) if clr.any() else float('nan'),
                 outage_1db=100 * float((loss[fin] > 1).mean()), outage_3db=100 * float((loss[fin] > 3).mean()),
                 n_clear=int(clr.sum()), n_all=int(fin.sum()))
        # sensitivity of the clear-frame threshold (main: 3 dB)
        p2m = Fs.peak_to_median_db[idx]
        for thr in (2, 4):
            m = fin & (p2m >= thr)
            r[f'top1_clear{thr}'] = 100 * float(hit[m].mean()) if m.any() else float('nan')
        # acquisition: the first 10 frames after the pass-start sweep (pass positions 1..10)
        pos = Fs.pos[idx]
        m = fin & (pos >= 1) & (pos <= 10)
        r['top1_first10'] = 100 * float(hit[m].mean()) if m.any() else float('nan')
        # distributions for the CDF figure (F11)
        r['loss_hist'] = np.histogram(np.clip(loss[fin], 0, 10), bins=LOSS_BINS)[0].tolist()
        r['dist_hist'] = np.bincount(np.abs(chosen - y)[fin], minlength=64).tolist()
        lost = loss > 3
        runs, cur = [], 0
        for p, o in zip(self.passes, np.cumsum([0] + [len(p) for p in self.passes])[:-1]):
            for v in lost[o:o + len(p)]:
                if v:
                    cur += 1
                elif cur:
                    runs.append(cur)
                    cur = 0
            if cur:
                runs.append(cur)
                cur = 0
        r['lost_run'] = float(np.mean(runs)) if runs else 0.0
        ns = ~np.isnan(scores[:, 0])
        if ns.any():
            tk = topk_accuracy(scores[ns], y[ns])
            r.update(model_top1=tk['top1'], model_top3=tk['top3'], model_top5=tk['top5'],
                     model_dba=dba_score(scores[ns], y[ns]))
            nc = ns & clr
            if nc.any():
                r['model_top1_clear'] = topk_accuracy(scores[nc], y[nc])['top1']
        fl = self.flops(cfg)
        ims = self.infer_ms(cfg)
        F_sw = switch_frames(cfg.pi)
        duty = float(((pos >= 1) & (pos <= F_sw))[fin].mean()) if F_sw is not None and fin.any() else 1.0
        r['duty'] = duty                          # fraction of frames in which the sensors run
        r.update(overhead=costs.overhead(cfg, U), energy_j=costs.energy(cfg, U, fl, cost_scale, duty),
                 latency_ms=costs.latency(cfg, ims, cost_scale), privacy=costs.privacy(cfg),
                 flops=fl, infer_ms=ims)
        if keep_per_pass:
            o = 0
            pp = []
            for p in self.passes:
                sl = slice(o, o + len(p))
                pp.append([int((hit[sl] & clr[sl]).sum()), int(clr[sl].sum()), float(loss[sl][fin[sl]].sum()),
                           int(fin[sl].sum())])
                o += len(p)
            r['per_pass'] = pp
        return r


def bootstrap_ci(per_pass, col_hit=0, col_n=1, B=2000, seed=0, scale=100.0):
    """Pass-level bootstrap 95% CI of a ratio metric sum(hit)/sum(n)."""
    a = np.asarray(per_pass, float)
    rng = np.random.RandomState(seed)
    k = rng.randint(0, len(a), (B, len(a)))
    num, den = a[k, col_hit].sum(1), a[k, col_n].sum(1)
    v = scale * num / np.maximum(den, 1e-9)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
