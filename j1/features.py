"""
features.py
-----------
All J1 inputs of one site, aligned with the site arrays (load_site order).

Sensors (deployment inputs)
    gps    : (n, 5)  [east, north, distance, sin(bearing), cos(bearing)] of the user car
    lidar  : (n, 120, 180) BEV range-azimuth height map (0.5 m x 2 deg, extract_subset.py);
             the encoder sees a user-focused sector built on the fly (lidar_sector)
    camera : (n, 512, 7) ResNet-18 horizontal strip features
    radar  : (n, 256, 64) range-angle map, original format, log + min-max
Radio
    power  : (n, 64) relative received power per beam (DeepSense, dimensionless)
    y      : (n,) best beam = argmax of power (DeepSense label)

Frame structure (frames ordered by pass and CSV row)
    pos     : position of a frame inside its pass (0 = first frame)
    start   : index of the first frame of the frame's pass
    prev    : index of the previous frame in the pass (-1 at the pass start)
Evaluation masks
    finite  : power vector is complete (no NaN beams; cache_power.py flags them in power_nan.npy)
    clear   : peak-to-median power >= clear_db (default 3 dB); main evaluation frames
"""

import os
import numpy as np

from j1.config import PROCESSED_DIR, SCENARIOS
from j1.data.scenarios import load_site
from j1.data.sweeps import pass_order
from j1.preprocess.radar_maps import build_inputs

R_BIN, A_BIN = 0.5, 2.0              # LiDAR map bins (see scripts/extract_subset.py)
NR, NA = 120, 180
SECTOR = 41                          # LiDAR sector width in azimuth bins (82 deg)
RADAR_NR = 256


class SiteFeatures:
    def __init__(self, sid, clear_db=3.0, load_sensors=True):
        s = load_site(sid, mmap=False, require_power=True)
        d = os.path.join(PROCESSED_DIR, f'scenario{sid}')
        self.sid, self.n = sid, s.n
        self.meta = dict(SCENARIOS[sid])
        self.y, self.seq, self.csv_idx = s.y, s.seq, s.csv_idx
        P = s.power.astype(np.float64)
        pn = os.path.join(d, 'power_nan.npy')          # rows where some beams were NaN (cached as 0)
        self.finite = np.isfinite(P).all(1) & ~(np.load(pn) if os.path.exists(pn) else False)
        self.label_matches_power = float((P.argmax(1) == self.y)[self.finite].mean())
        P[~self.finite] = 0.0
        self.power = P
        self.power_db = 10 * np.log10(np.maximum(P, 1e-12))
        self.peak_to_median_db = self.power_db.max(1) - np.median(self.power_db, 1)
        self.clear = self.finite & (self.peak_to_median_db >= clear_db)
        self._frame_structure()
        self.available = {'gps': True, 'lidar': False, 'camera': False, 'radar': True}
        if not load_sensors:
            return
        en = np.load(os.path.join(d, 'tx_en.npy'))
        dist = np.load(os.path.join(d, 'tx_dist.npy'))
        bear = np.load(os.path.join(d, 'tx_bearing.npy'))
        br = np.radians(bear)
        self.gps = np.stack([en[:, 0], en[:, 1], dist, np.sin(br), np.cos(br)], 1).astype(np.float32)
        self.gps_dist, self.gps_bear = dist.astype(np.float32), bear.astype(np.float32)
        self.radar = build_inputs(s, fmt='original', norm='log_minmax')[:, 0, :RADAR_NR, :].astype(np.float16)   # (n, 256, 64)
        full = os.path.join(d, 'full')
        if os.path.isdir(full):
            rows = np.load(os.path.join(full, 'rows.npy'))
            assert np.array_equal(rows, np.arange(self.n)), f'scenario{sid}: full/ rows not aligned'
            self.camera = np.load(os.path.join(full, 'cam_strip.npy'))            # float16 (n, 512, 7)
            self.available['camera'] = True
            lp = os.path.join(full, 'lidar_map.npy')
            if os.path.exists(lp):
                self.lidar = np.load(lp)                                          # float16 (n, 120, 180)
                self.available['lidar'] = True
                self.lidar_calib = self._lidar_self_calibrate()

    # ------------------------------------------------------------ structure
    def _frame_structure(self):
        order = pass_order(self.seq, self.csv_idx)
        self.order = order
        self.pos = np.zeros(self.n, np.int64)
        self.start = np.zeros(self.n, np.int64)
        self.prev = -np.ones(self.n, np.int64)
        so = self.seq[order]
        b = np.r_[0, np.where(np.diff(so) != 0)[0] + 1, len(order)]
        self.pass_frames = []
        for a, e in zip(b[:-1], b[1:]):
            idx = order[a:e]
            self.pos[idx] = np.arange(len(idx))
            self.start[idx] = idx[0]
            self.prev[idx[1:]] = idx[:-1]
            self.pass_frames.append(idx)
        self.pass_ids = np.array([self.seq[p[0]] for p in self.pass_frames])
        self._order_pos = np.empty(self.n, np.int64)
        self._order_pos[order] = np.arange(self.n)

    def frame_at(self, idx, back):
        """Index of the frame `back` positions earlier in the same pass (vectorized, back <= pos)."""
        return self.order[self._order_pos[idx] - back]

    # ------------------------------------------------------------ LiDAR
    def _lidar_self_calibrate(self):
        """Label-free azimuth offset/sign of the LiDAR w.r.t. the GPS bearing: maximize the
        occupancy of the GPS-predicted cell (same rule as the pilot)."""
        ri = np.clip((self.gps_dist / R_BIN).astype(int), 0, NR - 1)
        sub = np.arange(0, self.n, 5)
        best = (-1.0, 0, 1)
        for sign in (1, -1):
            for off in range(0, 360, 2):
                ai = (((sign * self.gps_bear[sub] + off) % 360) / A_BIN).astype(int) % NA
                occ = float((self.lidar[sub, ri[sub], ai] > 0).mean())
                if occ > best[0]:
                    best = (occ, off, sign)
        return dict(occupancy=best[0], offset_deg=int(best[1]), sign=int(best[2]))

    def gps_azimuth_bin(self, idx):
        c = self.lidar_calib
        return ((((c['sign'] * self.gps_bear[idx] + c['offset_deg']) % 360) / A_BIN).astype(int)) % NA

    def fit_beam_azimuth(self, idx):
        """Beam -> LiDAR azimuth bin map from frames idx (labels + GPS, e.g. sweep frames).
        Circular mean per beam; beams never seen are filled by linear interpolation in the
        unwrapped angle. Returns (64,) int."""
        ang = np.radians(self.gps_azimuth_bin(idx) * A_BIN)
        yb = self.y[idx]
        mean = np.full(64, np.nan)
        for b in range(64):
            m = yb == b
            if m.sum() >= 3:
                mean[b] = np.angle(np.exp(1j * ang[m]).mean())
        ok = ~np.isnan(mean)
        if ok.sum() < 2:
            raise ValueError(f'scenario{self.sid}: too few beams to fit the beam->azimuth map')
        un = np.unwrap(mean[ok])
        full = np.interp(np.arange(64), np.where(ok)[0], un)
        return self.set_beam_azimuth((np.round(np.degrees(full) / A_BIN).astype(int)) % NA)

    def set_beam_azimuth(self, beam_az):
        self.beam_az = np.asarray(beam_az, int)
        c = np.angle(np.exp(1j * np.radians(self.beam_az * A_BIN)).mean())      # road centre (no-user-focus ablation)
        self.road_centre = int(np.round(np.degrees(c) / A_BIN)) % NA
        return self.beam_az

    def lidar_sector(self, idx, centre_bin, gps_on, res_m=0.5):
        """User-focused LiDAR input (B, 2, NR, SECTOR):
        ch0 = height map in an azimuth sector centred on centre_bin (from the GPS when it is on,
              else from the cue beam), pooled to res_m range bins (nearest upsampled back),
        ch1 = GPS cell indicator (zeros when GPS is off)."""
        cols = (centre_bin[:, None] + np.arange(SECTOR)[None, :] - SECTOR // 2) % NA
        X = np.zeros((len(idx), 2, NR, SECTOR), np.float32)
        M = self.lidar[idx].astype(np.float32) / 5.0
        X[:, 0] = np.take_along_axis(M, np.broadcast_to(cols[:, None, :], (len(idx), NR, SECTOR)), 2)
        f = int(round(res_m / R_BIN))
        if f > 1:
            Xr = X[:, 0].reshape(len(idx), NR // f, f, SECTOR).max(2)
            X[:, 0] = np.repeat(Xr, f, axis=1)
        if gps_on is not None and np.any(gps_on):
            ri = np.clip((self.gps_dist[idx] / R_BIN).astype(int), 0, NR - 1)
            ai = (self.gps_azimuth_bin(idx) - centre_bin + SECTOR // 2) % NA
            ok = gps_on & (ai < SECTOR)
            X[np.where(ok)[0], 1, ri[ok], ai[ok]] = 1.0
        return X


def camera_pool(C, level):
    """Camera resolution levels on (B, 512, 7) strips: 7 (full), 3 (pooled), 1 (global).
    The output keeps 7 columns (nearest upsampling) so one encoder serves all levels."""
    C = C.astype(np.float32)
    if level == 7:
        return C
    if level == 1:
        return np.repeat(C.mean(2, keepdims=True), 7, axis=2)
    g = [C[:, :, 0:3].mean(2), C[:, :, 2:5].mean(2), C[:, :, 4:7].mean(2)]
    return np.stack([g[0], g[0], g[1], g[1], g[1], g[2], g[2]], 2)


def radar_crop(R, nbins):
    """Radar range crop (B, 256, 64) -> zeros beyond nbins (shape kept)."""
    R = R.astype(np.float32)
    if nbins < R.shape[1]:
        R = R.copy()
        R[:, nbins:] = 0.0
    return R
