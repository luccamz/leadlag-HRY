"""Poisson calibration of observation times and diagnostics of the Poisson assumption.

Under a homogeneous Poisson process of intensity lam on [0, T]: durations are Exp(lam) (coefficient
of variation 1), counts in bins have variance equal to their mean (dispersion index 1), the largest gap
is about log(N) / lam, and the clocks of two independent processes are uncorrelated.
"""

import numpy as np


def poisson_diagnostics(t, T: float, bin_s: float = 1.0) -> dict:
    """lam_hat = N / T and the diagnostics above for one clock on [0, T)."""
    t = np.asarray(t, float)
    n = t.size
    d = np.diff(t)
    counts = np.histogram(t, bins=np.arange(0.0, T + bin_s, bin_s))[0]
    lam = n / T
    return {"n": int(n), "lam_hat": lam, "duration_mean": float(d.mean()), "duration_cv": float(d.std() / d.mean()),
            "dispersion_index": float(counts.var() / counts.mean()), "max_gap": float(d.max()),
            "max_gap_poisson": float(np.log(n) / lam)}


def clock_correlation(t1, t2, T: float, bin_s: float = 1.0) -> float:
    """Correlation of the counts of two clocks in bins of bin_s seconds."""
    bins = np.arange(0.0, T + bin_s, bin_s)
    return float(np.corrcoef(np.histogram(t1, bins)[0], np.histogram(t2, bins)[0])[0, 1])
