"""Previous-tick realised variance at 60 s per 1 h window and asset, for every period with window results.

A volatility measure free of the tick-level effects in rv_spot / rv_perp. Writes results/rv60.parquet
(columns start, rv60_spot, rv60_perp).
"""

from _mc import RESULTS  # sets thread variables before numpy loads

import pandas as pd

from leadlag.data import PERIODS, collapse, load_day, period_days, window
from leadlag.estimators import realised_var

from run_windows import MIN_OBS, W


def main():
    rows = []
    for period in PERIODS:
        if not (RESULTS / f"windows_{period}.parquet").exists():
            continue
        for day in period_days(period):
            obs = {a: collapse(load_day(a, day)) for a in ("spot", "perp")}
            us0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
            for hour in range(24):
                t0, t1 = us0 + hour * 3_600_000_000, us0 + (hour + 1) * 3_600_000_000
                w = {a: window(o, t0, t1) for a, o in obs.items()}
                if min(w["spot"][0].size, w["perp"][0].size) < MIN_OBS:
                    continue
                rows.append({"start": pd.Timestamp(t0, unit="us", tz="UTC"),
                             **{f"rv60_{a}": realised_var(t, P, 60.0, 0.0, W) for a, (t, P) in w.items()}})
        print(period, len(rows), flush=True)
    pd.DataFrame(rows).to_parquet(RESULTS / "rv60.parquet")


if __name__ == "__main__":
    main()
