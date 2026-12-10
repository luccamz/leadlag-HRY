"""Per-window lead-lag features for one study period: BTCUSDT spot (X) against the USD-M perpetual (Y),
1 h windows. theta > 0 means that spot leads.

For each window: the shifted Hayashi-Yoshida contrast on the real-data lag grid (theta_hat, peak, U(0)),
the peak p-value from circular shifts, theta_hat under the other tie rules, HY correlation, realised
variances, Poisson diagnostics of both clocks, previous-tick realised correlation across h (Epps curve)
and Granger tests across h.

Usage: uv run python scripts/run_windows.py 2026-11 [--no-pvalue] [--force] [--workers N]
Each finished day is saved to results/windows_<period>/<day>.parquet and skipped on a rerun; the days are
then joined into results/windows_<period>.parquet.
"""

import argparse
import time

from _mc import RESULTS, pmap  # sets thread variables before numpy loads

import numpy as np
import pandas as pd

from leadlag.calibrate import clock_correlation, poisson_diagnostics
from leadlag.data import TICK, collapse, load_day, period_days, window
from leadlag.estimators import argmax_lag, contrast_hy, hayashi_yoshida, realised_corr
from leadlag.granger import granger_both, returns_on_grid
from leadlag.grids import lag_grid
from leadlag.significance import peak_pvalue

LAGS = lag_grid([(0.2, 1e-3), (2.0, 1e-2), (10.0, 0.1)])
EPPS_H = [0.001, 0.01, 0.1, 1.0, 10.0, 60.0]
GRANGER_H = [0.01, 0.1, 1.0, 10.0]
P_GRANGER = 5
W = 3600.0
MIN_OBS = 100                          # windows with fewer observations per asset are skipped (outages)


def features(tX, X, tY, Y, pvalue: bool) -> dict:
    U = contrast_hy(tX, X, tY, Y, LAGS, TICK)
    rvX, rvY = np.sum(np.diff(X) ** 2), np.sum(np.diff(Y) ** 2)
    norm = np.sqrt(rvX * rvY)
    i0 = int(np.argmin(np.abs(LAGS)))
    f = {"theta_hat": argmax_lag(LAGS, U), "peak": float(np.max(np.abs(U)) / norm),
         "u0": float(U[i0] / norm), "rho_hy": float(hayashi_yoshida(tX, X, tY, Y) / norm),
         "rv_spot": float(rvX), "rv_perp": float(rvY), "zero_ret_spot": float(np.mean(np.diff(X) == 0)),
         "zero_ret_perp": float(np.mean(np.diff(Y) == 0))}
    if pvalue:
        f["pvalue"] = float(peak_pvalue(tX, X, tY, Y, LAGS, 0.0, W, min_shift=60.0, tick=TICK)[0])
    for name, t in (("spot", tX), ("perp", tY)):
        for k, v in poisson_diagnostics(t, W).items():
            f[f"{k}_{name}"] = v
    f["clock_corr"] = clock_correlation(tX, tY, W)
    for h in EPPS_H:
        f[f"epps_{h:g}"] = float(realised_corr(tX, X, tY, Y, h))
    t0 = max(tX[0], tY[0])                         # grid starts where both prices are observed
    for h in GRANGER_H:
        rX, rY = returns_on_grid(tX, X, h, t0, W), returns_on_grid(tY, Y, h, t0, W)
        g = granger_both(rX, rY, P_GRANGER)
        f[f"granger_xy_wald_{h:g}"], f[f"granger_xy_p_{h:g}"] = g["X->Y"]["wald"], g["X->Y"]["pvalue"]
        f[f"granger_yx_wald_{h:g}"], f[f"granger_yx_p_{h:g}"] = g["Y->X"]["wald"], g["Y->X"]["pvalue"]
    return f


def run_day(job):
    """Features of the 24 windows of one day, saved to `part`."""
    period, day, part, pvalue = job
    t_start = time.time()
    raw = {a: load_day(a, day) for a in ("spot", "perp")}
    obs = {(a, r): collapse(raw[a], r) for a in raw for r in ("last", "first", "vwap")}
    us0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
    rows = []
    for hour in range(24):
        t0, t1 = us0 + hour * 3_600_000_000, us0 + (hour + 1) * 3_600_000_000
        tX, X = window(obs["spot", "last"], t0, t1)
        tY, Y = window(obs["perp", "last"], t0, t1)
        if min(tX.size, tY.size) < MIN_OBS:
            print(day, hour, "skipped:", tX.size, tY.size, "observations", flush=True)
            continue
        row = {"period": period, "start": pd.Timestamp(t0, unit="us", tz="UTC"), "hour": hour}
        for a in raw:
            m = (raw[a]["time_us"] >= t0) & (raw[a]["time_us"] < t1)
            row[f"fills_{a}"] = int(m.sum())
            row[f"merged_{a}"] = 1.0 - len(window(obs[a, "last"], t0, t1)[0]) / max(int(m.sum()), 1)
        row.update(features(tX, X, tY, Y, pvalue))
        for r in ("first", "vwap"):
            row[f"theta_hat_{r}"] = argmax_lag(LAGS, contrast_hy(*window(obs["spot", r], t0, t1),
                                                                 *window(obs["perp", r], t0, t1), LAGS, TICK))
        rows.append(row)
    pd.DataFrame(rows).to_parquet(part)
    print(day, f"theta_hat median {np.median([r['theta_hat'] for r in rows]) * 1e3:.1f} ms",
          f"{time.time() - t_start:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("period")
    ap.add_argument("--no-pvalue", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute days already saved")
    ap.add_argument("--workers", type=int, default=1, help="days processed in parallel")
    args = ap.parse_args()
    parts = RESULTS / f"windows_{args.period}{'_nopvalue' if args.no_pvalue else ''}"
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(args.period, day, parts / f"{day.isoformat()}.parquet", not args.no_pvalue)
            for day in period_days(args.period)]
    jobs = [j for j in jobs if args.force or not j[2].exists()]
    if args.workers > 1:
        pmap(run_day, jobs, args.workers)
    else:
        for j in jobs:
            run_day(j)
    files = sorted(parts.glob("*.parquet"))
    pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(RESULTS / f"windows_{args.period}.parquet")


if __name__ == "__main__":
    main()
