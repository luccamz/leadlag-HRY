"""Bursts and the lead-lag contrast, 16-30 Nov 2026, 1 h windows. theta > 0 means that spot leads.

Per window: observation counts of both assets in 10 ms bins; share of occupied bins and run lengths of
occupied bins. Burst bins = the top q of bins by count. The contrast is split into the spot intervals whose
right end falls in a burst bin and the others: theta_hat of each part, and the share of U at the full
theta_hat. Baseline: the same on model (1) with theta = median theta_hat of the period, simulated on the
window's real timestamps (sigma and rho from previous-tick returns at 60 s, rho capped at 0.99).
Writes results/bursts.parquet.
"""

from _mc import RESULTS, pmap, seed  # sets thread variables before numpy loads

import numpy as np
import pandas as pd

from leadlag.bursts import bin_counts, ends_in, run_lengths, top_bins
from leadlag.data import TICK, day_windows, period_days
from leadlag.estimators import argmax_lag, contrast_hy, contrast_hy_split, realised_corr, realised_var
from leadlag.sim import ModelParams, given, simulate_pair

from run_windows import LAGS, MIN_OBS, W

B = 0.01
QS = [0.01, 0.02, 0.05]


def split_features(tX, X, tY, Y, counts) -> dict:
    U = contrast_hy(tX, X, tY, Y, LAGS, TICK)
    k = int(np.argmax(U))
    f = {"theta_hat": argmax_lag(LAGS, U)}
    dX2 = np.diff(X) ** 2
    for q in QS:
        mask = top_bins(counts, q)
        keep = ends_in(tX, mask, B)
        Ub = contrast_hy_split(tX, X, tY, Y, LAGS, keep, TICK)
        f[f"obs_share_{q:g}"] = counts[mask].sum() / counts.sum()
        f[f"rv_share_{q:g}"] = dX2[keep].sum() / dX2.sum()
        f[f"u_share_{q:g}"] = Ub[k] / U[k]
        f[f"theta_burst_{q:g}"] = argmax_lag(LAGS, Ub)
        f[f"theta_rest_{q:g}"] = argmax_lag(LAGS, U - Ub)
    return f


def run_day(job):
    """Rows of the windows of one day (d_i: index of the day in the period, for the seeds)."""
    d_i, day, theta = job
    rows = []
    for h_i, (start, (tX, X), (tY, Y)) in enumerate(day_windows(day)):
        if min(tX.size, tY.size) < MIN_OBS:
            continue
        counts = bin_counts(tX, tY, W, B)
        runs = run_lengths(counts > 0) * B
        row = {"start": start, "occupied": float(np.mean(counts > 0)),
               "run_median": float(np.median(runs)), "run_q90": float(np.quantile(runs, 0.9))}
        row.update(split_features(tX, X, tY, Y, counts))
        s1, s2 = (np.sqrt(realised_var(t, P, 60.0) / W) for t, P in ((tX, X), (tY, Y)))
        rho = float(min(realised_corr(tX, X, tY, Y, 60.0), 0.99))
        tx, x, ty, y = sum(simulate_pair(ModelParams(s1, s2, rho, theta, W), given(tX, tY),
                                         seed=seed(88, d_i, h_i)), ())
        row.update({f"sim_{k}": v for k, v in split_features(tx, x, ty, y, counts).items()})
        row["sim_theta"] = theta
        rows.append(row)
    print(day, flush=True)
    return rows


def main():
    theta = float(pd.read_parquet(RESULTS / "windows_2026-11.parquet")["theta_hat"].median())
    jobs = [(d_i, day, theta) for d_i, day in enumerate(period_days("2026-11"))]
    rows = sum(pmap(run_day, jobs), [])
    pd.DataFrame(rows).to_parquet(RESULTS / "bursts.parquet")


if __name__ == "__main__":
    main()
