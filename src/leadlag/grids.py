"""The two grids of the study.

Sampling grid (step h): times at which prices are resampled, for realised covariance/variance,
previous tick and Granger regressions.
Lag grid: candidate lags vartheta at which the lead-lag contrast is evaluated.
"""

import numpy as np


def sampling_grid(t0: float, t1: float, h: float) -> np.ndarray:
    """Regular grid t0, t0 + h, ..., up to t1 (included when t1 - t0 is a multiple of h)."""
    n = int(np.floor((t1 - t0) / h + 1e-9))
    return t0 + h * np.arange(n + 1)


def lag_grid(segments) -> np.ndarray:
    """Symmetric grid of candidate lags, finer near 0.

    segments: list of (max_abs_lag, step) with increasing max_abs_lag, e.g.
    [(0.2, 1e-3), (2.0, 1e-2), (10.0, 0.1)] gives steps of 1 ms up to 200 ms, 10 ms up to 2 s,
    100 ms up to 10 s.
    """
    pos, start = [0.0], 0.0
    for stop, step in segments:
        k = int(round((stop - start) / step))
        pos.extend(start + step * np.arange(1, k + 1))
        start = stop
    pos = np.round(np.array(pos), 12)
    return np.concatenate((-pos[:0:-1], pos))


def uniform_lag_grid(max_abs_lag: float, step: float) -> np.ndarray:
    """Uniform symmetric grid k * step, |k * step| <= max_abs_lag."""
    k = int(np.floor(max_abs_lag / step + 1e-9))
    return step * np.arange(-k, k + 1)
