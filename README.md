# leadlag

Estimation of the lead-lag parameter between two assets from high-frequency data: simulation study and
application to Binance trade data.

Methods: realised covariance, Hayashi–Yoshida estimator, and the lead-lag contrast of
Hoffmann, Rosenbaum and Yoshida (2013).

## Setup

```
uv sync
```

## Data

```
uv run python scripts/fetch_binance.py --pairs spot:BTCUSDT um:BTCUSDT --start 2026-11-16 --end 2026-11-30
```

Downloads daily trade archives from https://data.binance.vision, checks their SHA-256 sums, and writes one
parquet file per symbol-day to `data/raw/binance/<market>/<symbol>/`.

## References

- M. Hoffmann, M. Rosenbaum, N. Yoshida. Estimation of the lead-lag parameter from non-synchronous data.
  Bernoulli, 19(2):426–461, 2013.
- T. Hayashi, N. Yoshida. On covariance estimation of non-synchronously observed diffusion processes.
  Bernoulli, 11(2):359–379, 2005.
