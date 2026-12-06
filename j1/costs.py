"""
costs.py
--------
Cost objectives of a configuration (EXPERIMENT_DESIGN.md sec. 0 item 1b and sec. 5), per frame.

    O_U = U * (M + (N-1) K) / (M N)                       probing overhead (1 = full sweep every frame, 1 user)
    E_U = sum_{BS sensors} s_m P_m T_f / d_m
          + U * (s_gps E_gps + E_beam (M + (N-1) K) / N)
          + e_op * FLOPs                                  energy [J / frame]
    L   = max_m s_m (tau_acq_m + tau_tx_m(q_m)) + tau_inf + K T_sym     latency [ms]

Every constant below has a source. 'verified': False means the number was taken from a
datasheet summary or an estimate and MUST be checked before the manuscript (table T5).
The sensitivity analysis (+-50% per constant) is in scripts/run_search.py --sensitivity.
"""

from j1.config_space import SENSORS

M_BEAMS = 64
T_FRAME_S = 0.093            # measured: median CSV time-stamp step, Sce31/34 (~10.8 Hz)

CONST = {
    # sensor power draw [W]
    'P_lidar':  dict(value=6.5,   unit='W', verified=True, source='Livox Mid-360 specs: 6.5 W (average), 10 Hz frame rate'),
    'P_camera': dict(value=2.0,   unit='W', verified=True, source='Stereolabs ZED 2i: USB 5 V / 380 mA = 1.9 W, 1080p at 30 fps'),
    'P_radar':  dict(value=2.5,   unit='W', verified=True, source='TI AWR2243 datasheet Table 7-4: 1.82 W (3TX/4RX, 50% duty) + 0.7 W capture interface (estimate)'),
    # corrected 2026-12-05: the datasheet gives 68 mA at 3.0 V = 0.204 W (was 0.1 W)
    'E_gps':    dict(value=0.068 * 3.0 * T_FRAME_S, unit='J/frame/user', verified=True,
                     source='u-blox ZED-F9P: 68 mA at 3.0 V (continuous) = 0.204 W; uplink report neglected'),
    # radio
    'E_beam':   dict(value=1.0 * 8.92e-6, unit='J/beam', verified=False,
                     source='1 W conducted Tx power x one OFDM symbol at 120 kHz SCS (3GPP TS 38.211: 8.92 us)'),
    'T_sym_ms': dict(value=8.92e-3, unit='ms', verified=True, source='3GPP TS 38.211, numerology mu=3 (120 kHz)'),
    # compute
    'e_op':     dict(value=10e-12, unit='J/FLOP', verified=False,
                     source='conservative edge-GPU value at batch size one; Jetson AGX Orin peak: 43 dense FP16 TFLOPS at up to 60 W = 1.4 pJ/FLOP'),
    # acquisition and transfer latency [ms]
    'tau_acq_lidar':  dict(value=100.0, unit='ms', verified=False, source='Livox Mid-360 10 Hz frame'),
    'tau_acq_camera': dict(value=33.0,  unit='ms', verified=False, source='30 fps camera'),
    'tau_acq_radar':  dict(value=10.0,  unit='ms', verified=False, source='FMCW frame (~250 chirps), TI mmWave studio configs'),
    'tau_acq_gps':    dict(value=100.0, unit='ms', verified=False, source='10 Hz GNSS fix + uplink report'),
    'link_Mbps':      dict(value=1000.0, unit='Mbit/s', verified=False, source='Gigabit Ethernet sensor link'),
}

# raw data per capture [Mbit] at full resolution (scaled by the resolution level)
DATA_MBIT = {'lidar': 200_000 * 16 * 8 / 1e6,       # ~200k points/s at 10 Hz -> 20k pts x 16 B (estimate)
             'camera': 960 * 540 * 3 * 8 / 1e6 / 10, # 960x540 RGB, ~10:1 compression (estimate)
             'radar': 4 * 256 * 250 * 2 * 16 / 1e6,  # 4 Rx x 256 samples x 250 chirps x complex int16
             'gps': 0.001}
BS_SENSORS = ('lidar', 'camera', 'radar')


def c(name, scale=None):
    v = CONST[name]['value']
    if scale and name in scale:
        v *= scale[name]
    return v


def res_factor(m, q):
    """Fraction of the full-resolution data volume at resolution level q."""
    if m == 'lidar':
        return 0.5 / q
    if m == 'camera':
        return q / 7.0
    if m == 'radar':
        return q / 256.0
    return 1.0


def overhead(cfg, U=1):
    return U * (M_BEAMS + (cfg.N - 1) * cfg.K) / (M_BEAMS * cfg.N)


def energy(cfg, U=1, flops=0.0, scale=None, duty=1.0):
    """duty: fraction of a user's frames in which the sensors run (1 except for 'switchF' placements).
    The BS sensors must run whenever at least one of the U users needs them: 1 - (1 - duty)^U."""
    duty_bs = 1.0 - (1.0 - duty) ** U
    e = 0.0
    for m in BS_SENSORS:
        if cfg.on(m):
            e += c(f'P_{m}', scale) * T_FRAME_S / cfg.d(m) * duty_bs
    per_user = c('E_beam', scale) * (M_BEAMS + (cfg.N - 1) * cfg.K) / cfg.N
    if cfg.on('gps'):
        per_user += c('E_gps', scale) / cfg.d('gps') * duty
    return e + U * per_user + c('e_op', scale) * flops * duty_bs


def latency(cfg, infer_ms=0.0, scale=None):
    worst = 0.0
    for m in SENSORS:
        if cfg.on(m):
            tx = DATA_MBIT[m] * res_factor(m, cfg.q(m)) / c('link_Mbps', scale) * 1e3
            worst = max(worst, c(f'tau_acq_{m}', scale) + tx)
    return worst + infer_ms + cfg.K * c('T_sym_ms', scale)


def privacy(cfg):
    """1 if the configuration records identifiable images (camera), else 0 (hard constraint)."""
    return int(cfg.on('camera'))


def table_T5():
    return [dict(name=k, **v) for k, v in CONST.items()]
