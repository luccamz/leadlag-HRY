"""Previous-tick sampling at step Delta: cross-correlogram of spot and perpetual returns, 16-30 Nov 2026.

For each day (00:00-24:00 UTC) and each step Delta, both log prices are sampled by previous tick on the
grid {i Delta}, and Corr(r^spot_i, r^perp_{i+j}) is computed for |j| <= max(3, 0.5 s / Delta).
The same is done on a placebo: model (1) with theta = 0 simulated on the day's real timestamps
(sigma and rho from previous-tick realised variance and correlation at 60 s, rho capped at 0.99).
Also records the mean staleness of each asset at the grid times, and the lags-only Granger tests of
scripts/run_windows.py on each hour, for the data and the placebo. Writes results/prevtick.json.
"""

import json
import time

from _mc import RESULTS, seed  # sets thread variables before numpy loads

import numpy as np
import pandas as pd

from leadlag.data import collapse, load_day, period_days, window
from leadlag.estimators import previous_tick, realised_corr, realised_var
from leadlag.granger import cross_correlogram, granger_both, returns_on_grid
from leadlag.sim import ModelParams, given, simulate_pair

from run_windows import GRANGER_H, P_GRANGER, W

DELTAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 300.0]
DAY = 86_400.0


def max_lag(delta):
    return max(3, int(round(0.5 / delta)))


def correlograms(tX, X, tY, Y):
    """Correlogram for each Delta, previous-tick prices on a grid from the first time both are observed."""
    out, t0 = {}, max(tX[0], tY[0])
    for d in DELTAS:
        g = np.arange(t0, DAY + d / 2, d)
        rX, rY = np.diff(previous_tick(tX, X, g)), np.diff(previous_tick(tY, Y, g))
        out[d] = cross_correlogram(rX, rY, max_lag(d))[1].tolist()
    return out


def granger_hours(tX, X, tY, Y):
    """Wald statistics of spot->perp and perp->spot for each hour of the day and each step h."""
    out, t0 = {}, max(tX[0], tY[0])
    for h in GRANGER_H:
        rows = []
        for k in range(int(DAY // W)):
            a = max(k * W, t0)
            g = granger_both(returns_on_grid(tX, X, h, a, (k + 1) * W),
                             returns_on_grid(tY, Y, h, a, (k + 1) * W), P_GRANGER)
            rows.append([g["X->Y"]["wald"], g["Y->X"]["wald"]])
        out[h] = rows
    return out


def staleness(t, step=0.01):
    """Mean time since the last observation, at grid times after the first observation."""
    g = np.arange(t[0], DAY, step)
    return float(np.mean(g - t[np.searchsorted(t, g, side="right") - 1]))


def main():
    t_start = time.time()
    out = {"deltas": DELTAS, "lags": {d: list(range(-max_lag(d), max_lag(d) + 1)) for d in DELTAS},
           "granger_h": GRANGER_H, "granger_cols": ["spot->perp", "perp->spot"], "days": {}}
    for k, day in enumerate(period_days("2026-11")):
        obs = {a: collapse(load_day(a, day)) for a in ("spot", "perp")}
        us0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
        (tX, X), (tY, Y) = (window(obs[a], us0, us0 + int(DAY * 1e6)) for a in ("spot", "perp"))
        s1, s2 = (np.sqrt(realised_var(t, P, 60.0, 0.0, DAY) / DAY) for t, P in ((tX, X), (tY, Y)))
        rho = float(min(realised_corr(tX, X, tY, Y, 60.0, t1=DAY), 0.99))
        (sx, x), (sy, y) = simulate_pair(ModelParams(s1, s2, rho, 0.0, DAY), given(tX, tY), seed=seed(77, k))
        out["days"][day.isoformat()] = {
            "data": correlograms(tX, X, tY, Y), "placebo": correlograms(sx, x, sy, y),
            "granger_data": granger_hours(tX, X, tY, Y), "granger_placebo": granger_hours(sx, x, sy, y),
            "staleness_spot": staleness(tX), "staleness_perp": staleness(tY), "rho60": rho}
        print(day, f"staleness spot {out['days'][day.isoformat()]['staleness_spot'] * 1e3:.0f} ms,",
              f"perp {out['days'][day.isoformat()]['staleness_perp'] * 1e3:.0f} ms, {time.time() - t_start:.0f} s",
              flush=True)
    (RESULTS / "prevtick.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
