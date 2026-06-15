"""
hippmtlegrads._parallel_workers
================================
Standalone worker functions for joblib parallel permutation tests.

These functions MUST:
  1. Live in a file that can be imported independently (no hippmtlegrads
     circular imports).
  2. Only import numpy and scipy — no other hippmtlegrads modules.
  3. Accept only picklable arguments (numpy arrays and scalars).

This ensures joblib can pickle and unpickle them in loky worker processes
regardless of how hippmtlegrads was loaded (installed package, sys.path
insert, importlib, etc.).
"""

import numpy as np
from scipy import stats as _stats


def sign_flip_worker(d: np.ndarray, seed: int) -> float:
    """Single sign-flip permutation; returns |t| of the permuted difference."""
    rng   = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1, 1]), size=len(d))
    d_p   = d * signs
    n     = int(np.sum(np.isfinite(d_p)))
    return float(np.nanmean(d_p) / (np.nanstd(d_p) / np.sqrt(max(n, 1)) + 1e-12))


def mannwhitney_perm_worker(c: np.ndarray, n_a: int, n_b: int, seed: int) -> float:
    """Single permutation step for Mann-Whitney; returns U statistic."""
    rng  = np.random.default_rng(int(seed))
    perm = rng.permutation(len(c))
    U, _ = _stats.mannwhitneyu(c[perm[:n_a]], c[perm[n_a:n_a + n_b]],
                                alternative='two-sided')
    return float(U)


def spearman_perm_worker(x: np.ndarray, y: np.ndarray, seed: int) -> float:
    """Single permutation step for Spearman; permutes x, correlates with y."""
    rng = np.random.default_rng(int(seed))
    return float(_stats.spearmanr(rng.permutation(x), y)[0])


def cluster_perm_worker(diffs: np.ndarray, n_subjects: int,
                         threshold: float, seed: int) -> float:
    """Single sign-flip step for cluster permutation; returns cluster stat."""
    rng   = np.random.default_rng(int(seed))
    signs = rng.choice(np.array([-1, 1]), size=(n_subjects, 1))
    d_p   = diffs * signs
    t_p   = np.nanmean(d_p, axis=0) / (
        np.nanstd(d_p, axis=0, ddof=1) / np.sqrt(n_subjects) + 1e-10)
    return float(np.sum(np.abs(t_p[np.abs(t_p) > threshold])))
