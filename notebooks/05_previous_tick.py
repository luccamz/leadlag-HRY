# %% [markdown]
# # 05 — Previous-tick sampling at step $\Delta$
#
# Both prices are sampled by previous tick on the grid $\{i\Delta\}$ of each day (16–30 Nov 2026), as in a
# standard high-frequency analysis, and we compute the cross-correlogram
# $\rho(j) = \mathrm{Corr}(r^{\text{spot}}_i, r^{\text{perp}}_{i+j})$ (from `scripts/run_prevtick.py`).
# If the perpetual leads, $\rho(-1) > \rho(+1)$.
#
# Previous tick also shifts the apparent lag: the price of the less active asset is older on average
# (staleness), so it looks like it lags even without a lead-lag. The placebo separates the two: model (1)
# with $\theta = 0$ on the same real timestamps, processed in the same way.

# %%
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"savefig.bbox": "tight", "savefig.pad_inches": 0.02})
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
out = {}

P = json.loads((RES / "prevtick.json").read_text())
deltas = P["deltas"]
days = list(P["days"])


def corr(src, d):
    """Correlograms of all days at step d, as an array (days x lags)."""
    return np.array([P["days"][k][src][str(d)] for k in days])


staleness = {a: np.array([P["days"][k][f"staleness_{a}"] for k in days]) for a in ("spot", "perp")}
out["staleness_ms"] = {a: float(1e3 * np.median(v)) for a, v in staleness.items()}
out["staleness_ms"]

# %% [markdown]
# ## 1. Correlograms
# Mean over the 15 days, data against placebo, at three steps.

# %%
fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
for a, d in zip(ax, (0.1, 1.0, 10.0)):
    j = np.array(P["lags"][str(d)])
    keep = np.abs(j) <= 5
    for src, c in (("data", "k"), ("placebo", "C0")):
        a.plot(j[keep], corr(src, d).mean(0)[keep], "o-", color=c, ms=3, label=src)
    a.axvline(0, color="grey", lw=0.5)
    a.set(title=rf"$\Delta$ = {d:g} s", xlabel=r"$j$ (steps of $\Delta$)")
ax[0].set_ylabel(r"$\rho(j)$")
ax[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "05_correlograms.pdf")

# %% [markdown]
# ## 2. Asymmetry and Epps curve against $\Delta$
# Asymmetry $\rho(-1) - \rho(+1)$: positive if the perpetual seems to lead. Band: 10–90 % over the days.
#
# Prediction from the overlap identity, for $\Delta$ larger than the staleness: the previous-tick increment of
# spot over a step ends $D_{\text{spot}}$ before the grid time, that of the perpetual $D_{\text{perp}}$ before it, so
# $\rho(-1) - \rho(+1) \approx \rho\,(\mathbb E D_{\text{spot}} - \mathbb E D_{\text{perp}} + |\theta|)/\Delta$
# ($\theta < 0$: the perpetual leads). Staleness and lag add up and both decay like $1/\Delta$.
# $\rho$: previous-tick correlation at 60 s of each day; $|\theta| = 12$ ms (notebook 03).

# %%
rows = {}
for d in deltas:
    L = len(P["lags"][str(d)]) // 2
    cd, cp = corr("data", d), corr("placebo", d)
    asym_d, asym_p = cd[:, L - 1] - cd[:, L + 1], cp[:, L - 1] - cp[:, L + 1]
    j = np.array(P["lags"][str(d)])
    rows[d] = {"argmax_data_ms": 1e3 * d * j[cd.mean(0).argmax()],
               "argmax_placebo_ms": 1e3 * d * j[cp.mean(0).argmax()],
               "asym_data": asym_d.mean(), "asym_placebo": asym_p.mean(),
               "days_data_above_placebo": int(np.sum(asym_d > asym_p)),
               "epps_data": cd[:, L].mean(), "epps_placebo": cp[:, L].mean(),
               "_asym_d": asym_d, "_asym_p": asym_p}
rho60 = np.array([P["days"][k]["rho60"] for k in days])
dD = staleness["spot"] - staleness["perp"]
theta_abs = abs(json.loads((RES / "03_real_data.json").read_text())["theta_hat"]["median_ms"]) / 1e3
for d in deltas:
    rows[d]["pred_placebo"] = float(np.mean(rho60 * dD / d))
    rows[d]["pred_data"] = float(np.mean(rho60 * (dD + theta_abs) / d))
tab = pd.DataFrame(rows).T
fig, ax = plt.subplots(1, 2, figsize=(8, 2.9))
for src, c in (("d", "k"), ("p", "C0")):
    a = np.array([rows[d][f"_asym_{src}"] for d in deltas])
    ax[0].plot(deltas, a.mean(1), "o-", color=c, label="data" if src == "d" else r"placebo ($\theta=0$)")
    ax[0].fill_between(deltas, *np.percentile(a, [10, 90], axis=1), color=c, alpha=0.15)
big = np.array(deltas) >= 5.0
ax[0].plot(np.array(deltas)[big], tab["pred_placebo"][big], ":", color="C0", label=r"prediction, $\theta=0$")
ax[0].plot(np.array(deltas)[big], tab["pred_data"][big], ":", color="k", label=r"prediction, $|\theta|=12$ ms")
ax[0].axhline(0, color="grey", lw=0.5)
ax[0].set(xscale="log", xlabel=r"$\Delta$ (s)", ylabel=r"$\rho(-1)-\rho(+1)$")
ax[0].legend(fontsize=8)
ax[1].plot(deltas, tab["epps_data"], "o-", color="k", label="data")
ax[1].plot(deltas, tab["epps_placebo"], "o-", color="C0", label=r"placebo ($\theta=0$)")
ax[1].set(xscale="log", xlabel=r"$\Delta$ (s)", ylabel=r"$\rho(0)$", title="Epps curve")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "05_asymmetry_epps.pdf")
tab.drop(columns=["_asym_d", "_asym_p"]).astype(float).round(3)

# %%
out["staleness_gap_ms"] = float(1e3 * np.median(dD))
out["by_delta"] = {str(d): {k: float(v) for k, v in r.items() if not k.startswith("_")} for d, r in rows.items()}
(RES / "05_previous_tick.json").write_text(json.dumps(out, indent=1))

# %% [markdown]
# ## 3. Granger tests on the placebo
# Lags-only Granger tests ($p = 5$, as in notebook 03) on each hour, data against placebo. Rejection at 5 %:
# Wald statistic above the $\chi^2_5$ quantile.

# %%
from scipy import stats

crit = stats.chi2.ppf(0.95, 5)
gr = {}
for h in P["granger_h"]:
    for src in ("data", "placebo"):
        w = np.concatenate([np.array(P["days"][k][f"granger_{src}"][str(h)]) for k in days])
        for c, name in enumerate(P["granger_cols"]):
            gr[(h, src, name)] = {"reject": float(np.mean(w[:, c] > crit)), "median_wald": float(np.median(w[:, c]))}
gtab = pd.DataFrame(gr).T
gtab.index.names = ["h", "source", "direction"]
out["granger"] = {f"{h:g}|{s}|{d}": v for (h, s, d), v in gr.items()}
(RES / "05_previous_tick.json").write_text(json.dumps(out, indent=1))
gtab.round(3)
