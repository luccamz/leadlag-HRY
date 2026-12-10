"""E6 variant for the regime hypotheses: model (1) simulated on the real timestamps of each period.

For the 24 windows of the middle day of each period: sigma from previous-tick RV at 60 s, rho from the
previous-tick realised correlation at 60 s (capped at 0.99), theta = the period's median theta_hat over
windows with a significant peak. Each window is simulated 10 times; theta_hat and the normalised peak are
recorded. Writes results/E6_clock.json.
"""

import json
import time

from _mc import RESULTS, seed  # sets thread variables before numpy loads

import numpy as np
import pandas as pd

from leadlag.data import PERIODS, TICK, collapse, load_day, period_days, window
from leadlag.estimators import argmax_lag, contrast_hy, realised_corr, realised_var
from leadlag.sim import ModelParams, given, simulate_pair

from run_windows import LAGS, MIN_OBS, W

PATHS = 10


def main():
    t_start = time.time()
    out = {"params": {"paths": PATHS, "windows": "24 h of the middle day"}, "periods": {}}
    for p_i, period in enumerate(PERIODS):
        f = RESULTS / f"windows_{period}.parquet"
        if not f.exists():
            continue
        dfw = pd.read_parquet(f)
        sig = dfw.loc[dfw["pvalue"] <= 0.05, "theta_hat"]
        if sig.empty:
            print(period, "no significant window, skipped", flush=True)
            continue
        theta = float(sig.median())
        days = period_days(period)
        day = days[len(days) // 2]
        obs = {a: collapse(load_day(a, day)) for a in ("spot", "perp")}
        us0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
        th_hat, peak = [], []
        for hour in range(24):
            t0, t1 = us0 + hour * 3_600_000_000, us0 + (hour + 1) * 3_600_000_000
            (tX, X), (tY, Y) = window(obs["spot"], t0, t1), window(obs["perp"], t0, t1)
            if min(tX.size, tY.size) < MIN_OBS:
                continue
            s1, s2 = (np.sqrt(realised_var(t, P, 60.0) / W) for t, P in ((tX, X), (tY, Y)))
            rho = float(min(realised_corr(tX, X, tY, Y, 60.0), 0.99))
            prm = ModelParams(s1, s2, rho, theta, W)
            for k in range(PATHS):
                tx, x, ty, y = sum(simulate_pair(prm, given(tX, tY), seed=seed(66, p_i, hour, k)), ())
                U = contrast_hy(tx, x, ty, y, LAGS, TICK)
                th_hat.append(argmax_lag(LAGS, U))
                peak.append(float(np.max(np.abs(U)) / np.sqrt(np.sum(np.diff(x) ** 2) * np.sum(np.diff(y) ** 2))))
        if not th_hat:
            continue
        th_hat = np.array(th_hat)
        out["periods"][period] = {"day": day.isoformat(), "theta": theta, "theta_hat": th_hat.tolist(), "peak": peak}
        print(period, f"theta {theta * 1e3:.1f} ms, simulated theta_hat median {np.median(th_hat) * 1e3:.1f} ms,",
              f"IQR {np.subtract(*np.percentile(th_hat, [75, 25])) * 1e3:.1f} ms, {time.time() - t_start:.0f} s", flush=True)
    (RESULTS / "E6_clock.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
