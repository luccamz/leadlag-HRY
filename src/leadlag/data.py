"""Loading and cleaning of Binance trades (files written by scripts/fetch_binance.py).

A day file holds one row per fill: trade_id, price, qty, time_us (microseconds since epoch, UTC),
buyer_is_maker. One aggressive order filling several resting orders gives several rows with the same
timestamp; `collapse` keeps one observation per timestamp. Prices are returned as log prices, times in
seconds since the start of the window.
"""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "binance"
MARKETS = {"spot": "spot", "perp": "um"}
TICK = 1e-6                            # resolution of the timestamps, in seconds


def load_day(asset: str, day: dt.date, symbol: str = "BTCUSDT") -> pd.DataFrame:
    """Trades of one UTC day, sorted by trade id, duplicate ids and non-positive prices removed."""
    df = pd.read_parquet(RAW / MARKETS[asset] / symbol / f"{day.isoformat()}.parquet",
                         columns=["trade_id", "price", "qty", "time_us"])
    df = df.drop_duplicates("trade_id").sort_values("trade_id", kind="stable")
    return df[df["price"] > 0].reset_index(drop=True)


def collapse(df: pd.DataFrame, rule: str = "last") -> pd.DataFrame:
    """One observation per timestamp: the last fill (trade-id order), the first fill, or the VWAP.

    Returns columns time_us, price, n_fills (fills merged into the observation), qty.
    """
    g = df.groupby("time_us", sort=True)
    if rule == "last":
        price = g["price"].last()
    elif rule == "first":
        price = g["price"].first()
    elif rule == "vwap":
        price = (df["price"] * df["qty"]).groupby(df["time_us"]).sum() / g["qty"].sum()
    else:
        raise ValueError(rule)
    return pd.DataFrame({"price": price, "n_fills": g.size(), "qty": g["qty"].sum()}).reset_index()


def window(obs: pd.DataFrame, t0_us: int, t1_us: int):
    """Observations with t0 <= time < t1, as (t in seconds since t0, log price)."""
    m = (obs["time_us"].to_numpy() >= t0_us) & (obs["time_us"].to_numpy() < t1_us)
    w = obs[m]
    return (w["time_us"].to_numpy() - t0_us) / 1e6, np.log(w["price"].to_numpy())


def day_windows(day: dt.date, hours: int = 1, rule: str = "last", symbol: str = "BTCUSDT"):
    """Yield (window start as datetime, (t_spot, x_spot), (t_perp, x_perp)) for the windows of one day."""
    obs = {a: collapse(load_day(a, day, symbol), rule) for a in MARKETS}
    start = dt.datetime.combine(day, dt.time(), tzinfo=dt.timezone.utc)
    us0 = int(start.timestamp() * 1e6)
    step = hours * 3_600_000_000
    for k in range(24 // hours):
        t0 = us0 + k * step
        yield (start + dt.timedelta(hours=k * hours),
               window(obs["spot"], t0, t0 + step), window(obs["perp"], t0, t0 + step))


# Study periods (UTC days, inclusive): the main sample and the historical regime windows.
PERIODS = {
    "2026-11": ("2026-11-16", "2026-11-30"),
    "2019-11": ("2019-11-16", "2019-11-30"),
    "2020-03": ("2020-03-09", "2020-03-20"),
    "2021-05": ("2021-05-10", "2021-05-25"),
    "2022-07": ("2022-07-01", "2022-07-15"),
    "2022-11": ("2022-11-02", "2022-11-16"),
    "2023-03": ("2023-03-15", "2023-03-29"),
    "2023-11": ("2023-11-16", "2023-11-30"),
}


def period_days(period: str) -> list[dt.date]:
    a, b = (dt.date.fromisoformat(d) for d in PERIODS[period])
    return [a + dt.timedelta(days=k) for k in range((b - a).days + 1)]
