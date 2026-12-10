# %% [markdown]
# # 06 — Where does the lag come from? Bursts
#
# Trades come in bursts. If the lag came only from the bursts, the contrast restricted to bursts would hold
# it and the rest would not. Bins of 10 ms; burst bins = the top $q$ of bins by number of observations
# (both assets), $q$ = 1, 2, 5 %. The contrast is split by the bin of the spot trade that ends each spot
# interval: $U = U_{\text{burst}} + U_{\text{rest}}$ (from `scripts/run_bursts.py`).
#
# Baseline: model (1) with the median lag, simulated on the same timestamps. In the model, times carry no
# information on prices, so this shows what the split gives when bursts play no special role.

# %%
import datetime as dt
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from leadlag.bursts import bin_counts
from leadlag.data import day_windows

plt.rcParams.update({"savefig.bbox": "tight", "savefig.pad_inches": 0.02})
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
df = pd.read_parquet(RES / "bursts.parquet")
QS = [0.01, 0.02, 0.05]
q3 = lambda s: [float(v) for v in s.quantile([0.1, 0.5, 0.9])]
out = {"windows": len(df), "sim_theta_ms": 1e3 * float(df["sim_theta"].iloc[0])}

# %% [markdown]
# ## 1. What the bursts look like
# Share of 10 ms bins with at least one observation, and lengths of runs of consecutive occupied bins.

# %%
out["occupied"] = q3(df["occupied"])
out["run_median_ms"] = q3(1e3 * df["run_median"])
out["run_q90_ms"] = q3(1e3 * df["run_q90"])
for q in QS:
    out[f"obs_share_{q:g}"] = q3(df[f"obs_share_{q:g}"])
{k: np.round(v, 3) for k, v in out.items()}

# %% [markdown]
# ## 2. Share of the contrast in bursts, and the lag of each part
# Data against the model baseline. If bursts carried the lag, the data would put more of the contrast in
# bursts than the baseline, and $\hat\theta_{\text{rest}}$ would be near 0.

# %%
tab = {}
for q in QS:
    for src, p in (("data", ""), ("model", "sim_")):
        tab[(q, src)] = {"time": q, "obs": df[f"obs_share_{q:g}"].median(), "rv": df[f"{p}rv_share_{q:g}"].median(),
                         "u": df[f"{p}u_share_{q:g}"].median(),
                         "theta_burst_ms": 1e3 * df[f"{p}theta_burst_{q:g}"].median(),
                         "theta_rest_ms": 1e3 * df[f"{p}theta_rest_{q:g}"].median(),
                         "rest_neg": float((df[f"{p}theta_rest_{q:g}"] < 0).mean()),
                         "burst_neg": float((df[f"{p}theta_burst_{q:g}"] < 0).mean())}
out["split"] = {f"{q:g}|{s}": {k: float(v) for k, v in r.items()} for (q, s), r in tab.items()}
out["theta_all_ms"] = 1e3 * float(df["theta_hat"].median())
pd.DataFrame(tab).T.round(3)

# %%
day, hour = dt.date(2026, 11, 30), 14
for start, (tX, X), (tY, Y) in day_windows(day):
    if start.hour == hour:
        break
c = bin_counts(tX, tY, 3600.0, 0.01)
i0 = 1800 * 100

fig, ax = plt.subplots(1, 3, figsize=(9, 2.7))
ax[0].bar(np.arange(200) * 10, c[i0:i0 + 200], width=10, color="k")
ax[0].set(xlabel="time (ms)", ylabel="observations per 10 ms", title="30 Nov 14:30 UTC, 2 s")
x = np.arange(len(QS))
for j, (key, lab) in enumerate((("time", "time"), ("obs", "observations"), ("rv", "spot RV"),
                                ("u", "contrast at peak"))):
    ax[1].bar(x + (j - 1.5) * 0.2, [tab[(q, "data")][key] for q in QS], 0.2, label=lab, color=f"C{j}")
ax[1].plot(x + 0.3, [tab[(q, "model")]["u"] for q in QS], "kD", ms=5, label="contrast, model")
ax[1].set(xticks=x, xticklabels=[f"top {q:.0%}" for q in QS], ylim=(0, 1.32), yticks=np.linspace(0, 1, 6),
          ylabel="share in burst bins", title="share held by burst bins")
ax[1].legend(fontsize=6, ncol=2, loc="upper left")
for j, (part, col) in enumerate((("burst", "C3"), ("rest", "C0"))):
    for src, mk in (("", "o"), ("sim_", "s")):
        v = 1e3 * np.array([df[f"{src}theta_{part}_{q:g}"].quantile([0.25, 0.5, 0.75]).values for q in QS])
        xx = x + (j - 0.5) * 0.3 + (0.08 if src else -0.08)
        ax[2].errorbar(xx, v[:, 1], yerr=[v[:, 1] - v[:, 0], v[:, 2] - v[:, 1]], fmt=mk, color=col,
                       mfc=col if not src else "white", label=f"{part}, {'model' if src else 'data'}")
ax[2].axhline(0, color="grey", lw=0.5)
ax[2].axhline(out["theta_all_ms"], color="k", ls=":", lw=1, label="all, data")
ax[2].set(xticks=x, xticklabels=[f"top {q:.0%}" for q in QS], ylabel=r"$\hat\theta$ (ms), median and IQR",
          title="lag of each part")
ax[2].set_ylim(bottom=ax[2].get_ylim()[0] - 18)
ax[2].legend(fontsize=6, ncol=3, loc="lower center")
fig.tight_layout()
fig.savefig(FIG / "06_bursts.pdf")
(RES / "06_bursts.json").write_text(json.dumps(out, indent=1))
