"""
anyconfig.py
------------
Any-configuration beam predictor f_theta (EXPERIMENT_DESIGN.md sec. 6A).

One network scores the 64 beams for ANY sensing configuration:
    encoders (one per sensor) -> embedding, or a learned "absent" token when the sensor is off
    head    : MLP over [embeddings, config one-hots, cue] -> 64 logits
    cue     : last full-sweep beam, frames since that sweep, previously chosen beam (or none)

encode() and head() are separate so evaluation can cache the sensor embeddings
(they do not depend on the sequential beam choice).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from j1.config_space import SENSORS, DECIM, RES, N_VALUES
from j1.features import NR, SECTOR

EMB = 128
CFG_DIM = len(SENSORS) * len(DECIM) + len(SENSORS) * 3 + len(N_VALUES)


class GPSEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, EMB), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class LidarEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                               nn.AdaptiveAvgPool2d((5, 5)))           # (NR/4, SECTOR//4) = (30, 10)
        self.fc = nn.Linear(32 * 25, EMB)
        assert NR % 4 == 0 and (NR // 4) % 5 == 0 and (SECTOR // 4) % 5 == 0   # MPS-safe pooling

    def forward(self, x):
        return F.relu(self.fc(torch.flatten(self.c(x), 1)))


class CameraEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = nn.Conv1d(512, 16, 1)          # keeps the 7 left-to-right positions
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(16 * 7, EMB)

    def forward(self, x):
        return F.relu(self.fc(self.drop(torch.flatten(F.relu(self.reduce(x)), 1))))


class RadarEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
                               nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
                               nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
                               nn.AdaptiveAvgPool2d((8, 4)))           # (32, 8) -> (8, 4)
        self.fc = nn.Linear(16 * 32, EMB)

    def forward(self, x):
        return F.relu(self.fc(torch.flatten(self.c(x), 1)))


ENCODERS = {'gps': GPSEnc, 'lidar': LidarEnc, 'camera': CameraEnc, 'radar': RadarEnc}


class AnyConfigNet(nn.Module):
    def __init__(self, sensors=SENSORS, hidden=256):
        super().__init__()
        self.ablation = ()                  # set by train_anyconfig; applied by the Evaluator
        self.sensors = tuple(sensors)
        self.enc = nn.ModuleDict({m: ENCODERS[m]() for m in self.sensors})
        self.absent = nn.ParameterDict({m: nn.Parameter(torch.zeros(EMB)) for m in self.sensors})
        self.beam_emb = nn.Embedding(64, 32)            # last sweep beam
        self.prev_emb = nn.Embedding(65, 32)            # previously chosen beam, 64 = none
        d_in = EMB * len(self.sensors) + CFG_DIM + 32 + 32 + 1
        self.head_net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 64))

    def encode(self, m, x):
        return self.enc[m](x)

    def head(self, emb, on, cfg_vec, cue_b, dt, prev):
        """emb: dict m -> (B, EMB) (values ignored where off); on: (B, n_sensors) 0/1."""
        z = []
        for i, m in enumerate(self.sensors):
            o = on[:, i:i + 1]
            z.append(o * emb[m] + (1 - o) * self.absent[m].unsqueeze(0))
        z += [cfg_vec, self.beam_emb(cue_b), self.prev_emb(prev), dt.unsqueeze(1)]
        return self.head_net(torch.cat(z, 1))

    def forward(self, batch):
        """batch: inputs per sensor (only rows where the sensor is on), 'on', 'cfg', 'cue_b', 'dt', 'prev'."""
        B = batch['on'].shape[0]
        emb = {}
        for i, m in enumerate(self.sensors):
            e = torch.zeros(B, EMB, device=batch['on'].device)
            rows = batch.get(f'{m}_rows')
            if rows is not None and len(rows):
                e = e.index_copy(0, rows, self.encode(m, batch[m]))
            emb[m] = e
        return self.head(emb, batch['on'], batch['cfg'], batch['cue_b'], batch['dt'], batch['prev'])


def cfg_onehot(decim, res, N):
    """Config one-hot rows. decim/res: (B, n_sensors) value arrays; N: (B,). Returns numpy (B, CFG_DIM)."""
    import numpy as np
    B = len(N)
    out = np.zeros((B, CFG_DIM), np.float32)
    o = 0
    for i in range(len(SENSORS)):
        for j, v in enumerate(DECIM):
            out[:, o + j] = decim[:, i] == v
        o += len(DECIM)
    for i, m in enumerate(SENSORS):
        for j, v in enumerate(RES[m]):
            out[:, o + j] = res[:, i] == v
        o += 3
    for j, v in enumerate(N_VALUES):
        out[:, o + j] = N == v
    return out


def count_flops(model, sensors_on):
    """Approximate multiply-adds x2 of the encoders that are on plus the head (for E and L)."""
    flops = 0
    shapes = {'gps': (1, 5), 'lidar': (1, 2, NR, SECTOR), 'camera': (1, 512, 7), 'radar': (1, 1, 256, 64)}
    hooks, acc = [], [0]

    def conv_hook(mod, inp, out):
        k = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size,)
        kk = 1
        for v in k:
            kk *= v
        acc[0] += 2 * out.numel() * mod.in_channels * kk // mod.groups

    def lin_hook(mod, inp, out):
        acc[0] += 2 * mod.in_features * mod.out_features

    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Conv2d)):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
    dev = next(model.parameters()).device
    was = model.training
    model.eval()
    with torch.no_grad():
        for m in sensors_on:
            model.encode(m, torch.zeros(shapes[m], device=dev))
        acc_enc = acc[0]
        emb = {m: torch.zeros(1, EMB, device=dev) for m in model.sensors}
        model.head(emb, torch.zeros(1, len(model.sensors), device=dev), torch.zeros(1, CFG_DIM, device=dev),
                   torch.zeros(1, dtype=torch.long, device=dev), torch.zeros(1, device=dev),
                   torch.zeros(1, dtype=torch.long, device=dev))
        flops = acc[0]
    for h in hooks:
        h.remove()
    model.train(was)
    return dict(total=flops, encoders=acc_enc, head=flops - acc_enc)
