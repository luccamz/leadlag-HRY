"""Download Binance public trade archives and convert them to parquet.

Source: https://data.binance.vision (daily `trades` archives, spot and USD-M futures).
Each output file holds one symbol-day with columns
    trade_id, price, qty, time_us (int64, microseconds since epoch, UTC), buyer_is_maker.
"""

import argparse
import datetime as dt
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import polars as pl

BASE = "https://data.binance.vision/data"
MARKETS = {"spot": "spot/daily/trades", "um": "futures/um/daily/trades"}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _to_frame(raw_csv: bytes, market: str) -> pl.DataFrame:
    # Spot archives have no header: id, price, qty, quote_qty, time, is_buyer_maker, is_best_match.
    # Futures archives have a header: id, price, qty, quote_qty, time, is_buyer_maker.
    has_header = raw_csv[:2] == b"id"
    df = pl.read_csv(io.BytesIO(raw_csv), has_header=has_header, new_columns=None)
    cols = df.columns
    df = df.select(
        pl.col(cols[0]).cast(pl.Int64).alias("trade_id"),
        pl.col(cols[1]).cast(pl.Float64).alias("price"),
        pl.col(cols[2]).cast(pl.Float64).alias("qty"),
        pl.col(cols[4]).cast(pl.Int64).alias("time_raw"),
        pl.col(cols[5]).cast(pl.Utf8).str.to_lowercase().eq("true").alias("buyer_is_maker"),
    )
    # Spot timestamps switched from milliseconds to microseconds on 2025-01-01; futures stay in ms.
    t = df["time_raw"]
    scale = 1 if t.max() > 10**14 else 1000
    return df.with_columns((pl.col("time_raw") * scale).alias("time_us")).drop("time_raw")


def fetch(market: str, symbol: str, day: dt.date, out_dir: Path) -> Path:
    out = out_dir / market / symbol / f"{day.isoformat()}.parquet"
    if out.exists():
        return out
    name = f"{symbol}-trades-{day.isoformat()}.zip"
    url = f"{BASE}/{MARKETS[market]}/{symbol}/{name}"
    blob = _get(url)
    expected = _get(url + ".CHECKSUM").split()[0].decode()
    if hashlib.sha256(blob).hexdigest() != expected:
        raise RuntimeError(f"checksum mismatch for {url}")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw_csv = z.read(z.namelist()[0])
    df = _to_frame(raw_csv, market).sort("time_us", "trade_id")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", nargs="+", default=["spot:BTCUSDT", "um:BTCUSDT"],
                    help="market:SYMBOL entries, market in {spot, um}")
    ap.add_argument("--start", required=True, type=dt.date.fromisoformat)
    ap.add_argument("--end", required=True, type=dt.date.fromisoformat, help="inclusive")
    ap.add_argument("--out", type=Path, default=Path("data/raw/binance"))
    args = ap.parse_args()

    day = args.start
    while day <= args.end:
        for pair in args.pairs:
            market, symbol = pair.split(":")
            try:
                path = fetch(market, symbol, day, args.out)
                print(f"ok   {pair} {day} -> {path}", flush=True)
            except Exception as e:  # keep going: one missing day must not stop the batch
                print(f"FAIL {pair} {day}: {e}", file=sys.stderr, flush=True)
        day += dt.timedelta(days=1)


if __name__ == "__main__":
    main()
