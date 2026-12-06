"""
anyconfig_train.py
------------------
Configuration-aware training of AnyConfigNet (EXPERIMENT_DESIGN.md sec. 6A).

Every training sample draws its own configuration:
    sensors   : each available sensor on with prob. p_on (all-off allowed = beam-history model)
    decim     : uniform over DECIM (input taken from the frame pos mod d earlier: stale input)
    res       : uniform over RES[m]
    N         : uniform over N_VALUES; sweeps at pass positions 0, N, 2N, ...
    cue       : last sweep beam, frames since that sweep, previously chosen beam, emulated as the
                true previous beam with tracking errors (exact 0.6, +-1 0.25, +-2..5 0.15)
Model selection: lowest validation cross-entropy over a fixed set of random configurations.

Sites are given as a list of (SiteFeatures, frame indices); several sites = pooled training.

Ablations (T8; `ablation` = set of names, stored on the model and applied identically at evaluation)
    no_cfg        configuration one-hots zeroed (plain modality dropout, no config conditioning)
    no_stale      training always uses fresh inputs (d = 1); evaluation still uses stale inputs
    no_prev       the previously chosen beam is hidden (cue = last sweep beam + elapsed frames only)
    no_cue        no cue at all (literature setting: current sensors only), used by run_literature.py
    no_userfocus  LiDAR sector fixed on the road centre, no GPS cell channel
    soft          soft labels: Gaussian over neighbouring beams (sigma = 1 beam)
"""

import copy
import time
import numpy as np
import torch
import torch.nn.functional as F

from j1.config_space import SENSORS, DECIM, RES, N_VALUES
from j1.features import camera_pool, radar_crop, NR, SECTOR
from j1.models.anyconfig import AnyConfigNet, cfg_onehot


class GPSNorm:
    def __init__(self, sets):
        X = np.concatenate([Fs.gps[idx] for Fs, idx in sets])
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6

    def __call__(self, x):
        return ((x - self.mu) / self.sd).astype(np.float32)

    def state(self):
        return dict(mu=self.mu.tolist(), sd=self.sd.tolist())


def prev_beam_with_errors(y_prev, rng):
    u = rng.rand(len(y_prev))
    step = np.where(u < 0.6, 0, np.where(u < 0.85, rng.choice([-1, 1], len(y_prev)),
                                         rng.choice([-5, -4, -3, -2, 2, 3, 4, 5], len(y_prev))))
    return np.clip(y_prev + step, 0, 63)


def sensor_inputs(Fs, idx, on, decim, res, N, b_s, gnorm, ablation=()):
    """Inputs of the sensors that are on, for frames idx with per-row config arrays.
    Returns dict m -> (rows, numpy input)."""
    out = {}
    pos = Fs.pos[idx]
    gps_i = SENSORS.index('gps')
    for i, m in enumerate(SENSORS):
        rows = np.where(on[:, i] > 0)[0]
        if not len(rows):
            continue
        t = idx[rows]
        stale = Fs.frame_at(t, pos[rows] % decim[rows, i])
        if m == 'gps':
            x = gnorm(Fs.gps[stale])
        elif m == 'camera':
            x = np.zeros((len(rows),) + Fs.camera.shape[1:], np.float32)
            for q in set(res[rows, i].tolist()):
                k = np.where(res[rows, i] == q)[0]
                x[k] = camera_pool(Fs.camera[stale[k]], int(q))
        elif m == 'radar':
            x = np.zeros((len(rows), 1) + Fs.radar.shape[1:], np.float32)
            for q in set(res[rows, i].tolist()):
                k = np.where(res[rows, i] == q)[0]
                x[k, 0] = radar_crop(Fs.radar[stale[k]], int(q))
        elif m == 'lidar':
            g_on = on[rows, gps_i] > 0
            g_stale = Fs.frame_at(t, pos[rows] % decim[rows, gps_i])
            centre = np.where(g_on, Fs.gps_azimuth_bin(g_stale), Fs.beam_az[b_s[rows]])
            if 'no_userfocus' in ablation:
                centre = np.full(len(rows), Fs.road_centre)
                g_on = np.zeros(len(rows), bool)
            elif 'no_cue' in ablation:                 # no sweep beam may be used: GPS or the road centre
                centre = np.where(g_on, centre, Fs.road_centre)
            x = np.zeros((len(rows), 2, NR, SECTOR), np.float32)
            for q in set(res[rows, i].tolist()):
                k = np.where(res[rows, i] == q)[0]
                x[k] = Fs.lidar_sector(stale[k], centre[k], g_on[k], res_m=q)
        out[m] = (rows, x)
    return out


def fixed_configs(n, cfg):
    """Per-row arrays for one fixed Config (B9: one model per configuration)."""
    on = np.tile(np.array(cfg.sensors, np.float32), (n, 1))
    decim = np.tile(np.array(cfg.decim, np.int64), (n, 1))
    res = np.tile(np.array(cfg.res, np.float64), (n, 1))
    return on, decim, res, np.full(n, cfg.N)


def sample_configs(n, rng, available, p_on=0.5, fixed=None, ablation=()):
    if fixed is not None:
        return fixed_configs(n, fixed)
    on = np.zeros((n, len(SENSORS)), np.float32)
    decim = np.ones((n, len(SENSORS)), np.int64)
    res = np.zeros((n, len(SENSORS)), np.float64)
    for i, m in enumerate(SENSORS):
        if available.get(m, False):
            on[:, i] = rng.rand(n) < p_on
        decim[:, i] = rng.choice(DECIM, n)
        res[:, i] = rng.choice(RES[m], n)
        res[on[:, i] == 0, i] = RES[m][0]
        decim[on[:, i] == 0, i] = 1
    if 'no_stale' in ablation:
        decim[:] = 1
    N = rng.choice(N_VALUES, n)
    return on, decim, res, N


def make_batch(Fs, idx, cfgs, rng, gnorm, device, ablation=()):
    on, decim, res, N = cfgs
    pos = Fs.pos[idx]
    dt = pos % N
    b_s = Fs.y[Fs.frame_at(idx, dt)]
    prev_ok = pos > 0
    prev = np.full(len(idx), 64, np.int64)
    prev[prev_ok] = prev_beam_with_errors(Fs.y[Fs.prev[idx[prev_ok]]], rng)
    cfg_vec = cfg_onehot(decim, res, N)
    if 'no_cfg' in ablation:
        cfg_vec[:] = 0
    if 'no_prev' in ablation or 'no_cue' in ablation:
        prev[:] = 64
    b_in, dt_in = (np.zeros_like(b_s), np.zeros_like(dt)) if 'no_cue' in ablation else (b_s, dt)
    batch = dict(on=torch.from_numpy(on).to(device),
                 cfg=torch.from_numpy(cfg_vec).to(device),
                 cue_b=torch.from_numpy(b_in).to(device),
                 dt=torch.from_numpy((dt_in / 50.0).astype(np.float32)).to(device),
                 prev=torch.from_numpy(prev).to(device))
    for m, (rows, x) in sensor_inputs(Fs, idx, on, decim, res, N, b_s, gnorm, ablation).items():
        batch[m] = torch.from_numpy(np.ascontiguousarray(x)).float().to(device)
        batch[f'{m}_rows'] = torch.from_numpy(rows).long().to(device)
    return batch, torch.from_numpy(Fs.y[idx]).to(device)


def available_of(sets):
    """Sensors available at ALL training sites."""
    return {m: all(Fs.available[m] for Fs, _ in sets) for m in SENSORS}


@torch.no_grad()
def soft_targets(y, sigma=1.0):
    b = torch.arange(64, device=y.device).float()
    w = torch.exp(-0.5 * ((b[None, :] - y[:, None].float()) / sigma) ** 2)
    return w / w.sum(1, keepdim=True)


def ce_loss(logits, y, ablation, reduction='mean'):
    if 'soft' in ablation:
        l_ = -(soft_targets(y) * F.log_softmax(logits, 1)).sum(1)
        return l_.mean() if reduction == 'mean' else l_.sum()
    return F.cross_entropy(logits, y, reduction=reduction)


def val_loss(model, sets, val_cfg_seed, gnorm, device, available, bs=256, fixed=None, ablation=()):
    model.eval()
    tot, cnt = 0.0, 0
    for k, (Fs, idx) in enumerate(sets):
        rng = np.random.RandomState(val_cfg_seed + k)
        cfgs = sample_configs(len(idx), rng, available, fixed=fixed, ablation=ablation)
        for s in range(0, len(idx), bs):
            sl = slice(s, s + bs)
            b, y = make_batch(Fs, idx[sl], tuple(c[sl] for c in cfgs), rng, gnorm, device, ablation)
            tot += ce_loss(model(b), y, ablation, reduction='sum').item()
            cnt += len(y)
    return tot / max(cnt, 1)


def train_anyconfig(train_sets, val_sets, device, seed=0, epochs=30, bs=128, lr=1e-3, wd=1e-4,
                    p_on=0.5, log=print, fixed=None, ablation=()):
    """fixed: a Config -> train for that configuration only (baseline B9 / fidelity check).
    ablation: set of ablation names (see module docstring)."""
    ablation = tuple(sorted(ablation))
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    available = available_of(train_sets)
    gnorm = GPSNorm(train_sets)
    model = AnyConfigNet().to(device)
    model.ablation = ablation
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, 10, 0.3)
    # one epoch = every training frame once, sites interleaved by batch
    pools = [(Fs, idx) for Fs, idx in train_sets]
    best, state, hist = np.inf, None, []
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        plan = []
        for k, (Fs, idx) in enumerate(pools):
            perm = rng.permutation(idx)
            plan += [(k, perm[s:s + bs]) for s in range(0, len(perm), bs)]
        rng.shuffle(plan)
        tr_loss = 0.0
        for k, b_idx in plan:
            Fs = pools[k][0]
            cfgs = sample_configs(len(b_idx), rng, available, p_on, fixed, ablation)
            batch, y = make_batch(Fs, b_idx, cfgs, rng, gnorm, device, ablation)
            loss = ce_loss(model(batch), y, ablation)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(b_idx)
        sched.step()
        vl = val_loss(model, val_sets, 1000 + seed, gnorm, device, available, fixed=fixed, ablation=ablation)
        n_tr = sum(len(i) for _, i in pools)
        hist.append(dict(epoch=ep, train_ce=tr_loss / n_tr, val_ce=vl, sec=time.time() - t0))
        log(f'  epoch {ep:2d} train CE {tr_loss / n_tr:.3f} val CE {vl:.3f} ({time.time() - t0:.0f}s)')
        if vl < best:
            best, state = vl, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, gnorm, dict(history=hist, best_val_ce=best, available=available, ablation=list(ablation))
