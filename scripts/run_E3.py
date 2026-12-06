"""E3: exact recovery of an on-grid lag with the synchronous contrast, and the off-grid case.

Part A: P(theta_hat = theta) against n and rho, theta = 2 s on every grid.
Part B: theta = (k0 + u) Delta off the grid: P(theta_hat = (k0 + 1) Delta) against u, and the errors of
theta_hat and of the interpolated estimator theta_tilde, in units of Delta.
Writes results/E3.json.
"""

import time

from _mc import pmap, save, seed  # sets BLAS threads before numpy loads

import numpy as np
from leadlag.estimators import argmax_lag, contrast_sync, interpolate_lag
from leadlag.sim import ModelParams, daily_vol_to_sigma, regular, simulate_pair

T, THETA, A = 23_400.0, 2.0, 10.0
SIG = daily_vol_to_sigma(0.01, T)
NS = [11_700, 23_400, 46_800, 93_600, 187_200]
RHOS = [0.01, 0.02, 0.03, 0.05, 0.6]
US = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RHOS_B, N_B = [0.03, 0.6], 23_400
PATHS = 500


def estimates(args):
    n, rho, theta, s = args
    Delta = T / n
    (tX, X), (tY, Y) = simulate_pair(ModelParams(SIG, SIG, rho, theta, T), regular(n), seed=s)
    ks = np.arange(-int(round(A / Delta)), int(round(A / Delta)) + 1)
    U = contrast_sync(np.diff(X), np.diff(Y), ks)
    return argmax_lag(ks * Delta, U), interpolate_lag(ks * Delta, U)


def main():
    t0 = time.time()
    out = {"params": {"T": T, "theta": THETA, "A": A, "sigma": SIG, "paths": PATHS, "n": NS, "rho": RHOS,
                      "u": US, "rho_offgrid": RHOS_B, "n_offgrid": N_B}}
    jobs = [(n, rho, THETA, seed(3, i, j, k)) for i, n in enumerate(NS) for j, rho in enumerate(RHOS)
            for k in range(PATHS)]
    res = np.array(pmap(estimates, jobs)).reshape(len(NS), len(RHOS), PATHS, 2)
    out["recovery"] = (res[..., 0] == THETA).mean(axis=2).tolist()
    out["theta_hat_ongrid"] = res[..., 0].tolist()

    Delta = T / N_B
    k0 = int(THETA // Delta)
    jobs = [(N_B, rho, (k0 + u) * Delta, seed(31, j, i, k)) for j, rho in enumerate(RHOS_B)
            for i, u in enumerate(US) for k in range(PATHS)]
    res = np.array(pmap(estimates, jobs)).reshape(len(RHOS_B), len(US), PATHS, 2)
    theta = (k0 + np.array(US))[None, :, None] * Delta
    out["offgrid"] = {"p_upper": (res[..., 0] == (k0 + 1) * Delta).mean(axis=2).tolist(),
                      "err_hat": ((res[..., 0] - theta) / Delta).tolist(),
                      "err_tilde": ((res[..., 1] - theta) / Delta).tolist()}
    out["seconds"] = time.time() - t0
    print("E3 recovery (rows n, cols rho):", np.round(out["recovery"], 3).tolist(), f"{out['seconds']:.0f} s")
    save("E3", out)


if __name__ == "__main__":
    main()
