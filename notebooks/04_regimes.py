# %% [markdown]
# # 04 — Regimes: the lead-lag across eight periods (2019–2026)
#
# Same per-window pipeline on every period (`scripts/run_windows.py` → `results/windows_<period>.parquet`).
# 1. Explore: features per period, hour of day, scatter plots.
# 2. Group: by period, and by quartiles of activity and volatility; lag-nonzero test within each group.
# 3. Hypotheses → `results/hypotheses.json`.
#
# $\theta > 0$: spot leads. Zero-fee BTC spot trading on Binance: 2022-07-08 to 2023-03-22.

# %%
import datetime as dt
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from leadlag.data import TICK, collapse, load_day, window
from leadlag.estimators import argmax_lag, contrast_hy
from leadlag.grids import lag_grid
from leadlag.significance import lag_nonzero_windows

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
out = {}

df = pd.concat([pd.read_parquet(p) for p in sorted(RES.glob("windows_*.parquet"))], ignore_index=True)
df["theta_ms"] = 1e3 * df["theta_hat"]
df["rate_ratio"] = df["lam_hat_perp"] / df["lam_hat_spot"]
df["rate_total"] = df["lam_hat_perp"] + df["lam_hat_spot"]
df = df.merge(pd.read_parquet(RES / "rv60.parquet"), on="start", how="left")
df["vol_spot"] = np.sqrt(df["rv60_spot"])          # previous-tick RV at 60 s
day = df["start"].dt.tz_convert(None)
df["zero_fee"] = (day >= "2022-07-08") & (day < "2023-03-23")
periods = sorted(df["period"].unique())
df.groupby("period").size()

# %% [markdown]
# ## 1. Features per period
# The table also gives the median $\hat\theta$ over windows with a significant peak (p ≤ 0.05).

# %%
cols = {"theta_ms": r"$\hat\theta$ (ms)", "peak": "peak / √(RV RV)", "rho_hy": "HY correlation",
        "rate_ratio": "trade rate perp / spot", "lam_hat_spot": "spot rate (1/s)", "zero_ret_spot": "zero returns, spot",
        "merged_spot": "fills merged, spot", "vol_spot": "spot volatility (1 h)", "pvalue": "peak p-value"}
fig, ax = plt.subplots(3, 3, figsize=(13, 10))
for a, (c, lab) in zip(ax.ravel(), cols.items()):
    a.boxplot([df.loc[df["period"] == p, c] for p in periods], showfliers=False)
    a.set_xticks(range(1, len(periods) + 1), periods, rotation=45, fontsize=7)
    a.set_title(lab, fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "04_features_by_period.pdf")
df["significant"] = df["pvalue"] <= 0.05
summary = df.groupby("period").agg(theta_ms=("theta_ms", "median"),
                                   theta_ms_signif=("theta_ms", lambda x: x[df.loc[x.index, "significant"]].median()), theta_iqr=("theta_ms", lambda x: x.quantile(.75) - x.quantile(.25)),
                                   peak=("peak", "median"), rho_hy=("rho_hy", "median"),
                                   share_p05=("pvalue", lambda x: np.mean(x <= 0.05)),
                                   rate_spot=("lam_hat_spot", "median"), rate_perp=("lam_hat_perp", "median"),
                                   zero_ret_spot=("zero_ret_spot", "median"), merged_spot=("merged_spot", "median"))
out["by_period"] = summary.to_dict()
summary.round(3)

# %% [markdown]
# ## 2. Hour of day and scatter plots

# %%
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
for p in periods:
    ax[0].plot(df[df["period"] == p].groupby("hour")["theta_ms"].median(), label=p, lw=1)
ax[0].set(xlabel="hour (UTC)", ylabel=r"median $\hat\theta$ (ms)")
ax[0].legend(fontsize=6)
for a, (x, xl) in zip(ax[1:], (("rate_ratio", "trade rate perp / spot"), ("vol_spot", "spot volatility (1 h)"),
                               ("zero_ret_spot", "zero returns, spot"))):
    for p in periods:
        s = df[df["period"] == p]
        a.plot(s[x], s["theta_ms" if x != "zero_ret_spot" else "peak"], ".", ms=2, label=p)
    a.set(xlabel=xl, ylabel=r"$\hat\theta$ (ms)" if x != "zero_ret_spot" else "peak")
    if x in ("rate_ratio", "vol_spot"):
        a.set_xscale("log")
    a.set_ylim(*np.percentile(df["theta_ms" if x != "zero_ret_spot" else "peak"], [1, 99]))
fig.tight_layout()
fig.savefig(FIG / "04_hour_scatter.pdf")
out["spearman"] = {f"theta vs {c}": float(df["theta_ms"].corr(df[c], method="spearman"))
                   for c in ("rate_ratio", "rate_total", "vol_spot", "zero_ret_spot", "merged_spot")}
out["spearman"]

# %% [markdown]
# ## 3. Groups: period, activity and volatility quartiles (within each period), zero-fee
# Windows with a significant peak only. Within each group: median $\hat\theta$, peak, HY correlation, and the
# HAC t-test and sign test of mean $\hat\theta = 0$. For the quartile groups the series joins windows from
# several periods in time order, so the HAC correction is approximate there.

# %%
def group_table(key):
    rows = {}
    for g, s in df[df["significant"]].sort_values("start").groupby(key, observed=True):
        t = lag_nonzero_windows(s["theta_hat"].to_numpy())
        rows[str(g)] = {"windows": len(s), "theta_ms": s["theta_ms"].median(), "peak": s["peak"].median(),
                        "rho_hy": s["rho_hy"].median(), "mean_ms": 1e3 * t["mean"], "t_hac": t["t"],
                        "p_sign": t["pvalue_sign"]}
    return pd.DataFrame(rows).T


Q = ["Q1 low", "Q2", "Q3", "Q4 high"]


def quartile(x):
    return pd.qcut(x, 4, labels=Q).astype(str) if x.notna().sum() >= 8 else pd.Series("n/a", index=x.index)


df["activity_q"] = df.groupby("period")["rate_total"].transform(quartile)
df["vol_q"] = df.groupby("period")["vol_spot"].transform(quartile)
groups = {k: group_table(k) for k in ("period", "activity_q", "vol_q", "zero_fee")}
out["groups"] = {k: v.to_dict() for k, v in groups.items()}
groups["period"].round(3)

# %%
groups["activity_q"].round(3)

# %%
groups["vol_q"].round(3)

# %%
groups["zero_fee"].round(3)

# %% [markdown]
# ## 4. Clock or price? (from `scripts/run_E6_clock.py`)
# Model (1) simulated on each period's real timestamps (middle day, 24 windows × 10 paths), with $\theta$ set
# to the period's median $\hat\theta$ (significant windows). Real and simulated spreads of $\hat\theta$ are taken
# on the same day and hours.

# %%
E6c = json.loads((RES / "E6_clock.json").read_text())["periods"]
clock = {}
for p in periods:
    if p not in E6c:
        continue
    same_day = df[(df["period"] == p) & (df["start"].dt.date.astype(str) == E6c[p]["day"])]
    real = same_day["theta_ms"]
    sim = 1e3 * np.array(E6c[p]["theta_hat"])
    clock[p] = {"day": E6c[p]["day"], "theta_ms": 1e3 * E6c[p]["theta"],
                "real_iqr_ms": float(real.quantile(.75) - real.quantile(.25)),
                "sim_iqr_ms": float(np.subtract(*np.percentile(sim, [75, 25]))),
                "real_peak": float(same_day["peak"].median()), "sim_peak": float(np.median(E6c[p]["peak"]))}
out["clock_vs_price"] = clock
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(clock))
# An IQR of 0 (below the 1 ms grid step) is drawn at 0.5 ms so it shows on the log scale.
ax.bar(x - 0.2, [max(v["real_iqr_ms"], 0.5) for v in clock.values()], 0.4, label="real")
ax.bar(x + 0.2, [max(v["sim_iqr_ms"], 0.5) for v in clock.values()], 0.4, label="model (1) on the real clock")
ax.set_xticks(x, list(clock), rotation=45)
ax.set(yscale="log", ylim=(0.3, None), ylabel=r"IQR of $\hat\theta$ (ms)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "04_clock_vs_price.pdf")
pd.DataFrame(clock).T.round(3)

# %% [markdown]
# ## 5. Zero-fee switches and timestamp resolution
# Zero-fee spot trading started on 2022-07-08 and ended on 2023-03-22, inside two of the periods: compare the
# lag and spot activity before and after each switch. Spot timestamps are in ms before 2025 and in µs after:
# recompute 8 windows of 23 Nov 2026 with spot times floored to the ms.

# %%
switch = {}
for p, d0 in (("2022-07", "2022-07-08"), ("2023-03", "2023-03-22")):
    s = df[df["period"] == p]
    after = s["start"].dt.tz_convert(None) >= d0
    switch[p] = {k: {"theta_ms": float(g["theta_ms"].median()), "spot_obs_per_h": float(g["n_spot"].median()),
                     "windows": int(len(g))} for k, g in (("before", s[~after]), ("after", s[after]))}
out["zero_fee_switch"] = switch

LAGS = lag_grid([(0.2, 1e-3), (2.0, 1e-2), (10.0, 0.1)])
day = dt.date(2026, 11, 23)
raw = {a: load_day(a, day) for a in ("spot", "perp")}
spot_ms = raw["spot"].assign(time_us=raw["spot"]["time_us"] // 1000 * 1000)
spot = {"us": collapse(raw["spot"]), "ms": collapse(spot_ms)}
perp = collapse(raw["perp"])
us0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
res = {k: [] for k in spot}
for hh in range(0, 24, 3):
    t0, t1 = us0 + hh * 3_600_000_000, us0 + (hh + 1) * 3_600_000_000
    tY, Y = window(perp, t0, t1)
    for k, o in spot.items():
        tX, X = window(o, t0, t1)
        U = contrast_hy(tX, X, tY, Y, LAGS, TICK)
        res[k].append((1e3 * argmax_lag(LAGS, U), np.abs(U).max() / np.sqrt(np.sum(np.diff(X) ** 2) * np.sum(np.diff(Y) ** 2))))
out["timestamp_resolution"] = {k: {"theta_ms_median": float(np.median([r[0] for r in v])),
                                   "peak_median": float(np.median([r[1] for r in v]))} for k, v in res.items()}
switch, out["timestamp_resolution"]

# %% [markdown]
# ## 6. Hypotheses
# Observation → hypothesis → check (simulation or data) → outcome. Outcome numbers are read from `out`.

# %%
bp = out["by_period"]
hyp = [
    {"observation": "Perpetual leads spot from 2020 on, and the median lag shrinks to 2026; in 2019 (perpetual launched months before, thin trading) spot leads in 81 % of windows, with a wide spread",
     "hypothesis": "Price discovery happens on the perpetual; spot catches up faster as markets mature",
     "check": "Per-period medians on significant windows (section 1)",
     "outcome": {p: bp["theta_ms_signif"][p] for p in bp["theta_ms_signif"]}},
    {"observation": "More spot activity, shorter lag (zero-fee switches; activity and volatility quartiles)",
     "hypothesis": "The lag is the spot's reaction time, shorter when spot trades more",
     "check": "Before/after the zero-fee switches (section 5); quartiles within periods (section 3). "
              "E6: intensity changes the precision of theta_hat, not its location, so a location shift is not an estimator effect",
     "outcome": {"zero_fee_switch": out["zero_fee_switch"], "theta_ms_by_vol_q": out["groups"]["vol_q"]["theta_ms"]}},
    {"observation": "Wide or bimodal theta_hat in some periods (2020-03)",
     "hypothesis": "Caused by the observation clocks (batching, thin trading), not by the prices",
     "check": "Model (1) on the real timestamps (section 4, scripts/run_E6_clock.py)",
     "outcome": out.get("clock_vs_price")},
    {"observation": "Peak height 0.08–0.14 from 2019 to 2023-03, 0.31 in 2023-11, 0.40 in 2026",
     "hypothesis": "Spot timestamps in ms (before 2025) blur the contrast",
     "check": "2026 windows with spot times floored to the ms (section 5)",
     "outcome": out["timestamp_resolution"]},
    {"observation": "Contrast spike plus slow rise; RV_1ms / RV_60s ≈ 0.3–0.4 (notebook 03)",
     "hypothesis": "Price moves are co-timed with trades in both markets and spread over several trades",
     "check": "Model (1) on real timestamps cannot produce either (notebook 03, section 4)",
     "outcome": "see 03_real_data.json: real_vs_sim, signature_30nov"},
]
(RES / "hypotheses.json").write_text(json.dumps(hyp, indent=1, default=float))
pd.DataFrame(hyp)[["observation", "hypothesis", "check"]]

# %%
(RES / "04_regimes.json").write_text(json.dumps(out, indent=1, default=float))
