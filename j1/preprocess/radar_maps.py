"""
radar_maps.py
-------------
Transforms applied to stored range-angle maps.

Stored maps (processed_multi) = mean over chirps, angle axis fftshift-ed.
The original Demirhan code uses the SUM over chirps and NO fftshift, so
`to_original` converts exactly: multiply by the chirp count and undo the shift.
"""

import numpy as np
from scipy.interpolate import interp1d


def to_original(X, chirps):
    """Stored map -> map exactly as produced by the original code."""
    X = np.asarray(X, dtype=np.float32) * float(chirps)
    return np.fft.ifftshift(X, axes=-1)


def range_resample(X, bin_m, out_bin_m=0.25, max_range_m=60.0):
    """Resample the range axis (axis -2) onto a common metric grid.

    X       : (..., Nr, Na)
    bin_m   : range spacing of the input bins [m]
    returns : (..., round(max_range_m/out_bin_m), Na); bins beyond the
              input's maximum range are zero.
    """
    X = np.asarray(X, dtype=np.float32)
    nr = X.shape[-2]
    r_in = np.arange(nr) * bin_m
    r_out = np.arange(int(round(max_range_m / out_bin_m))) * out_bin_m
    f = interp1d(r_in, X, axis=-2, kind='linear', bounds_error=False, fill_value=0.0)
    return f(r_out).astype(np.float32)


def normalize(X, mode='none'):
    """Per-map normalization.

    'none'      : unchanged (original code)
    'log'       : log1p
    'log_minmax': log1p then per-map min-max to [0, 1]
    'max'       : divide by the per-map maximum
    """
    X = np.asarray(X, dtype=np.float32)
    if mode == 'none':
        return X
    if mode in ('log', 'log_minmax'):
        X = np.log1p(np.maximum(X, 0))
    if mode in ('log_minmax',):
        lo = X.min(axis=(-2, -1), keepdims=True)
        hi = X.max(axis=(-2, -1), keepdims=True)
        X = (X - lo) / np.maximum(hi - lo, 1e-8)
    if mode == 'max':
        X = X / np.maximum(X.max(axis=(-2, -1), keepdims=True), 1e-8)
    return X.astype(np.float32)


def build_inputs(site, fmt='original', resample=False, out_bin_m=0.25, max_range_m=60.0, norm='none'):
    """Full input pipeline for one site -> float32 array (N, 1, H, W)."""
    X = np.asarray(site.X, dtype=np.float32)
    if fmt == 'original':
        X = to_original(X, site.meta['chirps'])
    elif fmt != 'stored':
        raise ValueError(fmt)
    if resample:
        if not site.meta.get('verified', False):
            raise ValueError(f"range bin size of scenario{site.sid} is not verified; run scripts/verify_range_bins.py")
        X = range_resample(X, site.meta['range_bin_m'], out_bin_m, max_range_m)
    X = normalize(X, norm)
    return X[:, None, :, :]
