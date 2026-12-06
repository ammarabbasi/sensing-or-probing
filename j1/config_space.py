"""
config_space.py
---------------
The J1 sensing configuration x = (s, d, q, K, N, pi) (EXPERIMENT_DESIGN.md sec. 0 and 5).

Genes (all integers, index into the value lists below)
    s_<m>  sensor m on/off                       m in SENSORS
    d_<m>  rate decimation (stale by pos mod d)  DECIM
    q_<m>  resolution level                      RES[m]
    K      beams probed between sweeps           K_VALUES
    N      full-sweep interval (frames)          N_VALUES
    pi     probe placement                       PLACEMENT

Placement
    track  : K beams centred on the previously chosen beam; the model is not used
             (sensors are forced off by `repair`). K = 0 -> hold the beam.
    guided : the model's top-K beams; the model sees the sensors, the last sweep beam,
             the frames since the sweep and the previously chosen beam. K = 0 -> argmax.
"""

from dataclasses import dataclass, asdict
import itertools
import numpy as np

SENSORS = ('gps', 'lidar', 'camera', 'radar')
DECIM = (1, 2, 4)
RES = {'gps': (0,),                 # single level
       'lidar': (0.5, 1.0, 2.0),    # range bin [m]
       'camera': (7, 3, 1),         # horizontal strips
       'radar': (256, 128, 64)}     # range bins kept
K_VALUES = (0, 2, 4, 8, 16)          # K = 1 equals K = 0 (one probed beam = the model's choice)
N_VALUES = (5, 10, 20, 50)
PLACEMENT = ('track', 'guided')
SWITCH_F = (5, 10, 20)               # 'switchF': guided for pass frames 1..F (track start), then track
                                     # (an extension family evaluated on a grid by run_switch.py; not a genome value)


def switch_frames(pi):
    """F of a 'switchF' placement, else None."""
    return int(pi[6:]) if isinstance(pi, str) and pi.startswith('switch') else None


@dataclass(frozen=True)
class Config:
    sensors: tuple            # tuple of 0/1 per SENSORS
    decim: tuple              # decimation value per sensor
    res: tuple                # resolution value per sensor
    K: int
    N: int
    pi: str

    def on(self, m):
        return bool(self.sensors[SENSORS.index(m)])

    def d(self, m):
        return self.decim[SENSORS.index(m)]

    def q(self, m):
        return self.res[SENSORS.index(m)]

    @property
    def name(self):
        on = [m for m in SENSORS if self.on(m)]
        parts = ['+'.join(on) if on else 'none', f'K{self.K}', f'N{self.N}', self.pi]
        parts += [f'{m}:d{self.d(m)}q{self.q(m)}' for m in on]
        return '|'.join(parts)

    def as_dict(self):
        return asdict(self)


def repair(cfg, available):
    """Make a configuration valid: unavailable sensors off; track placement uses no sensors;
    off sensors get default rate/resolution (so equal configurations compare equal)."""
    s = [int(v and available.get(m, False)) for m, v in zip(SENSORS, cfg.sensors)]
    if cfg.pi in ('track', 'sweepwin'):
        s = [0] * len(SENSORS)
    d = tuple(cfg.decim[i] if s[i] else 1 for i in range(len(SENSORS)))
    q = tuple(cfg.res[i] if s[i] else RES[m][0] for i, m in enumerate(SENSORS))
    return Config(tuple(s), d, q, cfg.K, cfg.N, cfg.pi)


# ---------------------------------------------------------------- integer genome
GENES = ([f's_{m}' for m in SENSORS] + [f'd_{m}' for m in SENSORS] + [f'q_{m}' for m in SENSORS]
         + ['K', 'N', 'pi'])
UPPER = np.array([1] * 4 + [len(DECIM) - 1] * 4 + [len(RES[m]) - 1 for m in SENSORS]
                 + [len(K_VALUES) - 1, len(N_VALUES) - 1, len(PLACEMENT) - 1])


def decode(g, available):
    g = np.asarray(np.round(g), int)
    s = tuple(int(v) for v in g[0:4])
    d = tuple(DECIM[v] for v in g[4:8])
    q = tuple(RES[m][v] for m, v in zip(SENSORS, g[8:12]))
    return repair(Config(s, d, q, K_VALUES[g[12]], N_VALUES[g[13]], PLACEMENT[g[14]]), available)


def encode(cfg):
    return np.array(list(cfg.sensors) + [DECIM.index(v) for v in cfg.decim]
                    + [RES[m].index(v) for m, v in zip(SENSORS, cfg.res)]
                    + [K_VALUES.index(cfg.K), N_VALUES.index(cfg.N), PLACEMENT.index(cfg.pi)])


def make(sensors=(), K=0, N=10, pi='guided', decim=None, res=None, available=None):
    """Convenience constructor: make(('gps', 'lidar'), K=2, N=10)."""
    s = tuple(int(m in sensors) for m in SENSORS)
    d = tuple((decim or {}).get(m, 1) for m in SENSORS)
    q = tuple((res or {}).get(m, RES[m][0]) for m in SENSORS)
    cfg = Config(s, d, q, K, N, pi)
    return repair(cfg, available) if available is not None else cfg


def space_size(available):
    """Number of distinct valid configurations."""
    on_m = [m for m in SENSORS if available.get(m, False)]
    per_sensor_on = {m: len(DECIM) * len(RES[m]) for m in on_m}
    guided = 0
    for r in range(len(on_m) + 1):
        for sub in itertools.combinations(on_m, r):
            guided += int(np.prod([per_sensor_on[m] for m in sub])) if sub else 1
    return (guided + 1) * len(K_VALUES) * len(N_VALUES)        # +1: track (no sensors)


def restricted_space(available):
    """S0: sensors x K x N x placement at full rate and resolution (exhaustive reference front)."""
    on_m = [m for m in SENSORS if available.get(m, False)]
    out = []
    for K in K_VALUES:
        for N in N_VALUES:
            out.append(make((), K, N, 'track', available=available))
            for r in range(len(on_m) + 1):
                for sub in itertools.combinations(on_m, r):
                    out.append(make(sub, K, N, 'guided', available=available))
    return out
