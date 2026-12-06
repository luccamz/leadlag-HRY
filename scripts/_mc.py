"""Shared Monte Carlo helpers for the run_E*.py scripts: seeding, parallel map, result files."""

import json
import os

# One BLAS / numba thread per worker process; parallelism comes from the process pool.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WORKERS = int(os.environ.get("LEADLAG_WORKERS", "6"))


def seed(*keys) -> int:
    """Reproducible seed from integer keys (experiment, cell, path)."""
    return int(np.random.SeedSequence(list(keys)).generate_state(1)[0])


def pmap(fn, args, workers: int = WORKERS):
    """Ordered parallel map over processes."""
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, args, chunksize=max(1, len(args) // (8 * workers))))


def save(name: str, obj) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(obj, indent=1))
    return path
