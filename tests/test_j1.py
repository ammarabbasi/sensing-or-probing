"""
test_j1.py
----------
Unit tests for the J1 v3 modules (costs, selection, theory, configuration space, features).
Run: python tests/test_j1.py   (no pytest needed)
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from j1 import costs, theory  # noqa: E402
from j1.select import window, Evaluator, bootstrap_ci  # noqa: E402
from j1.config_space import make, encode, decode, repair, restricted_space, SENSORS, UPPER  # noqa: E402
from j1.features import camera_pool, radar_crop  # noqa: E402

ALL = {m: True for m in SENSORS}


def test_overhead():
    assert abs(costs.overhead(make((), 0, 10, 'track')) - 64 / 640) < 1e-12
    assert abs(costs.overhead(make((), 8, 10, 'track')) - (64 + 9 * 8) / 640) < 1e-12
    assert abs(costs.overhead(make((), 8, 10, 'track'), U=20) - 20 * (64 + 9 * 8) / 640) < 1e-12


def test_energy_shares_bs_sensors():
    c = make(('lidar',), 2, 10, 'guided')
    e1, e20 = costs.energy(c, 1), costs.energy(c, 20)
    lidar = costs.c('P_lidar') * costs.T_FRAME_S
    radio = costs.c('E_beam') * (64 + 9 * 2) / 10
    assert abs(e1 - (lidar + radio)) < 1e-12 and abs(e20 - (lidar + 20 * radio)) < 1e-12


def test_window():
    w = window(np.array([10, 0, 63]), 4)
    assert w[0].tolist() == [9, 10, 11, 12]          # w- = 1, w+ = 2
    assert w[1].tolist() == [0, 1, 2, 3] and w[2].tolist() == [60, 61, 62, 63]
    assert theory.half_widths(4) == (1, 2) and theory.half_widths(1) == (0, 0)


def test_genome_roundtrip_and_repair():
    rng = np.random.RandomState(0)
    for _ in range(200):
        g = rng.randint(0, UPPER + 1)
        c = decode(g, ALL)
        assert decode(encode(c), ALL) == c
        if c.pi == 'track':
            assert sum(c.sensors) == 0
    c = repair(make(('lidar', 'gps'), 2, 10, 'guided'), {'gps': True, 'lidar': False, 'camera': True, 'radar': True})
    assert c.on('gps') and not c.on('lidar')
    assert len(restricted_space(ALL)) == 5 * 4 * (1 + 16)


def test_prop1_limits():
    assert theory.prop1_bound(1.0, 10) == 1.0
    assert abs(theory.prop1_bound(0.0, 10) - 0.1) < 1e-12      # only the sweep frame is right
    T = np.zeros((17, 17)); T[:, 8] = 1.0                        # zero drift always
    p0 = np.zeros(17); p0[8] = 1.0
    assert abs(theory.prop1_markov(T, p0, 0, 10) - 100.0) < 1e-9


class _SynthSite:
    """Random-walk best beam with a unimodal (Gaussian) power profile around it."""

    def __init__(self, n_pass=40, L=200, seed=0):
        rng = np.random.RandomState(seed)
        ys, frames = [], []
        o = 0
        for _ in range(n_pass):
            y = [rng.randint(20, 44)]
            for _ in range(L - 1):
                y.append(int(np.clip(y[-1] + rng.choice([-2, -1, 0, 1, 2], p=[.1, .2, .4, .2, .1]), 0, 63)))
            ys += y
            frames.append(np.arange(o, o + L))
            o += L
        self.y = np.array(ys)
        self.n = len(self.y)
        b = np.arange(64)
        self.power_db = -0.5 * ((b[None, :] - self.y[:, None]) / 2.0) ** 2
        self.finite = np.ones(self.n, bool)
        self.clear = self.finite
        self.pass_frames = frames
        self.prev = -np.ones(self.n, int)
        for p in frames:
            self.prev[p[1:]] = p[:-1]


def test_prop1_markov_matches_simulation():
    S = _SynthSite()
    E = Evaluator.__new__(Evaluator)
    E.Fs, E.passes, E.model, E.cache, E._lat, E._flops = S, S.pass_frames, None, {}, None, {}
    E.idx = np.concatenate(S.pass_frames)
    T, p0 = theory.drift_transition(S)
    D = theory.drift(S)
    for K, N in ((2, 10), (4, 10), (4, 50), (8, 20)):
        ch, _ = E.run(make((), K, N, 'track'))
        emp = 100 * np.mean(ch == S.y[E.idx])
        pred = theory.prop1_markov(T, p0, K, N)
        bound = 100 * theory.prop1_bound(theory.q_window(D, K), N)
        assert abs(emp - pred) < 3.0, (K, N, emp, pred)
        assert bound <= emp + 1e-9, (K, N, bound, emp)


def test_feature_pooling():
    C = np.random.RandomState(0).rand(3, 512, 7).astype(np.float16)
    assert camera_pool(C, 7).shape == (3, 512, 7)
    g = camera_pool(C, 1)
    assert np.allclose(g[:, :, 0], C.astype(np.float32).mean(2), atol=1e-3) and np.allclose(g[:, :, 0], g[:, :, 6])
    R = np.ones((2, 256, 64), np.float16)
    assert radar_crop(R, 64)[:, 64:].sum() == 0 and radar_crop(R, 64)[:, :64].sum() == 2 * 64 * 64


def test_bootstrap_ci():
    pp = [[5, 10, 0, 10]] * 20
    lo, hi = bootstrap_ci(pp, 0, 1)
    assert abs(lo - 50) < 1e-9 and abs(hi - 50) < 1e-9


if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_')]
    for t in tests:
        t()
        print(f'ok  {t.__name__}')
    print(f'{len(tests)} tests passed')
