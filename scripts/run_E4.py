"""E4: detection boundary. Correlation rho_n = rho0 (n / n0)^(-gamma); frequency of exact recovery of an
on-grid lag by the synchronous contrast, on a grid of (n, gamma). Writes results/E4.json.

theta = 8 s lies on every grid (Delta = T / n <= 8 s); candidate lags |vartheta| <= A, so K_n = A / Delta.
n0 is the smallest n, so that rho_n <= rho0 everywhere.
"""

import time

from _mc import pmap, save, seed  # sets BLAS threads before numpy loads

import numpy as np
from leadlag.estimators import argmax_lag, contrast_sync
from leadlag.sim import ModelParams, daily_vol_to_sigma, regular, simulate_pair

T, THETA, A = 23_400.0, 8.0, 20.0
SIG = daily_vol_to_sigma(0.01, T)
NS = [2_925 * 2**j for j in range(8)]
GAMMAS = [round(0.05 * i, 2) for i in range(21)]
RHO0, N0 = 0.1, NS[0]
PATHS = 200


def recovered(args):
    n, rho, s = args
    Delta = T / n
    (tX, X), (tY, Y) = simulate_pair(ModelParams(SIG, SIG, rho, THETA, T), regular(n), seed=s)
    K = int(round(A / Delta))
    ks = np.arange(-K, K + 1)
    return argmax_lag(ks * Delta, contrast_sync(np.diff(X), np.diff(Y), ks)) == THETA


def main():
    t0 = time.time()
    jobs = [(n, RHO0 * (n / N0) ** -g, seed(4, i, j, k)) for i, n in enumerate(NS) for j, g in enumerate(GAMMAS)
            for k in range(PATHS)]
    rec = np.array(pmap(recovered, jobs)).reshape(len(NS), len(GAMMAS), PATHS).mean(axis=2)
    out = {"params": {"T": T, "theta": THETA, "A": A, "sigma": SIG, "rho0": RHO0, "n0": N0, "paths": PATHS,
                      "n": NS, "gamma": GAMMAS},
           "recovery": rec.tolist(), "seconds": time.time() - t0}
    print("E4 recovery (rows n, cols gamma):\n", np.round(rec, 2), f"\n{out['seconds']:.0f} s")
    save("E4", out)


if __name__ == "__main__":
    main()
