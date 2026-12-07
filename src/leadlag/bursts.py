"""Bursts of trading: observation counts in short time bins, the most active bins, and runs of active bins."""

import numpy as np


def bin_counts(t_X, t_Y, T: float, b: float) -> np.ndarray:
    """Number of observations of both assets in each bin [k b, (k + 1) b), k = 0 .. T/b - 1."""
    n = int(round(T / b))
    k = np.concatenate([np.asarray(t_X) // b, np.asarray(t_Y) // b]).astype(int)
    return np.bincount(np.clip(k, 0, n - 1), minlength=n)


def top_bins(counts, q: float) -> np.ndarray:
    """Mask of the int(q n) bins with the most observations; ties go to the earlier bin."""
    mask = np.zeros(counts.size, bool)
    mask[np.argsort(-counts, kind="stable")[:int(q * counts.size)]] = True
    return mask


def run_lengths(mask) -> np.ndarray:
    """Lengths (in bins) of the runs of consecutive True values."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, int), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def ends_in(t, mask, b: float) -> np.ndarray:
    """For each interval (t_{i-1}, t_i], whether the bin of its right end t_i is in mask."""
    return mask[np.clip((np.asarray(t[1:]) // b).astype(int), 0, mask.size - 1)]
