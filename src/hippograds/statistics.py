"""
hippmtlegrads.statistics
=========================
All statistical analyses for the MTLE-HS hippocampal gradient paper.

Design principles
-----------------
  * Every comparison is non-parametric by default (permutation tests or
    Wilcoxon signed-rank / Mann–Whitney) because n=125 with a clinical
    population should not be assumed to be normally distributed.
  * Effect sizes (Cohen's d, rank-biserial r) are always reported
    alongside p-values.
  * Multiple comparisons are corrected using Benjamini–Hochberg FDR
    (less conservative than Bonferroni for exploratory neuroimaging).
  * Bootstrap confidence intervals (BCa method) complement p-values
    throughout.
  * Spatial statistics on vertex maps use cluster-extent permutation
    testing, not mass-univariate t-tests, to control FWER.

Tiered-cohort design
--------------------
  The pipeline is designed for a cohort where imaging data are available
  for n=125 subjects but clinical/psychiatric variables (duration, age,
  HADS) are only available for a subset (n=46).  Gradient structure is
  estimated on the full cohort for maximum statistical power; individual
  gradient scores are then correlated with clinical variables using the
  available subset.  All functions accept NaN-containing arrays and
  automatically restrict analyses to finite-valued observations, so the
  caller does not need to pre-filter subjects.

Clinical comparisons implemented
---------------------------------
  ipsi_contra_comparison  — paired comparison of gradient dispersion /
                            subfield profiles on the ipsilateral (HS) vs
                            contralateral hippocampus within each patient.
  hs_side_comparison      — independent-group comparison of HS-L vs HS-R
                            subgroups (after flipping HS-R to a common
                            reference frame).
  correlate_with_duration — Spearman partial correlation between gradient
                            scores and epilepsy duration, controlling for
                            age and HS side (n=46 subset).
  correlate_with_hads     — Spearman partial correlations between gradient
                            scores and HADS-Anxiety / HADS-Depression
                            subscales, controlling for age and duration
                            (n=46 subset).  Runs both subscales jointly and
                            applies FDR across the 2 × K tests.
  gradient_asymmetry_index — lateralisation index (LI) comparing ipsi
                             vs contra gradient magnitude vertex-wise.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import false_discovery_control

try:
    from joblib import Parallel, delayed
    _JOBLIB_AVAILABLE = True
except ImportError:
    _JOBLIB_AVAILABLE = False


# ── Parallel permutation helpers ─────────────────────────────────────────────

def _n_jobs_resolved(n_jobs: int) -> int:
    """
    Resolve n_jobs to a concrete worker count.
    -1  → all physical cores (via os.cpu_count)
     0  → treated as 1 (serial)
    >0  → taken as-is
    """
    import os
    if n_jobs == 0:
        return 1
    if n_jobs == -1:
        return os.cpu_count() or 1
    return max(1, n_jobs)


def _make_seeds(n: int, seed: int) -> np.ndarray:
    """
    Derive n independent 32-bit seeds from a master seed using
    numpy SeedSequence so that each worker has a unique, reproducible
    RNG state regardless of the number of parallel workers used.
    """
    ss    = np.random.SeedSequence(seed)
    seeds = ss.spawn(n)
    return np.array([s.generate_state(1)[0] for s in seeds], dtype=np.uint32)


# Worker functions live at module level so joblib can pickle them.

# Worker functions live in _parallel_workers.py (standalone, no hippmtlegrads
# imports) so joblib can always pickle them correctly in loky worker processes.
try:
    from hippmtlegrads._parallel_workers import (
        sign_flip_worker        as _sign_flip_worker,
        mannwhitney_perm_worker as _mannwhitney_perm_worker,
        spearman_perm_worker    as _spearman_perm_worker,
        cluster_perm_worker     as _cluster_perm_worker,
    )
except ImportError:
    # Fallback: define inline (serial mode only, n_jobs ignored)
    def _sign_flip_worker(d, seed):
        rng = np.random.default_rng(int(seed))
        signs = rng.choice(np.array([-1, 1]), size=len(d))
        d_p = d * signs
        n = np.sum(np.isfinite(d_p))
        return float(np.nanmean(d_p) / (np.nanstd(d_p) / np.sqrt(max(int(n),1)) + 1e-12))

    def _mannwhitney_perm_worker(c, n_a, n_b, seed):
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(len(c))
        U, _ = stats.mannwhitneyu(c[perm[:n_a]], c[perm[n_a:n_a+n_b]], alternative='two-sided')
        return float(U)

    def _spearman_perm_worker(x, y, seed):
        rng = np.random.default_rng(int(seed))
        return float(stats.spearmanr(rng.permutation(x), y)[0])

    def _cluster_perm_worker(diffs, n_subjects, threshold, seed):
        rng = np.random.default_rng(int(seed))
        signs = rng.choice(np.array([-1, 1]), size=(n_subjects, 1))
        d_p = diffs * signs
        t_p = np.nanmean(d_p, axis=0) / (np.nanstd(d_p, axis=0, ddof=1) / np.sqrt(n_subjects) + 1e-10)
        return float(np.sum(np.abs(t_p[np.abs(t_p) > threshold])))


# ── Ipsi vs contralateral comparison ────────────────────────────────────────

def ipsi_contra_comparison(
    ipsi_scores: np.ndarray,
    contra_scores: np.ndarray,
    labels: Optional[List[str]] = None,
    n_permutations: int = 10_000,
    seed: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Paired permutation test comparing ipsilateral (atrophic) vs
    contralateral hippocampal gradient scores.

    For each gradient component (or subfield node), tests the null
    hypothesis that the ipsi–contra difference is zero.  Because this
    is a paired design (same subject, two hippocampi), we flip signs
    randomly to generate the null distribution.

    Parameters
    ----------
    ipsi_scores   : ndarray [n_subjects × n_features]
        Gradient scores (or dispersion values) for the ipsilateral hemi.
    contra_scores : ndarray [n_subjects × n_features]
        Same shape, contralateral hemi.
    labels        : list[str] or None
        Feature names (e.g., ['G1', 'G2', 'G3']).
    n_permutations : int
    seed : int

    Returns
    -------
    DataFrame: feature, mean_ipsi, mean_contra, mean_diff, t_obs,
               p_perm, p_fdr, effect_size_d, CI_lower, CI_upper
    """
    n_subjects, n_features = ipsi_scores.shape
    diffs = ipsi_scores - contra_scores

    if labels is None:
        labels = [f"feature_{i+1}" for i in range(n_features)]

    _workers = _n_jobs_resolved(n_jobs)
    _seeds   = _make_seeds(n_permutations, seed)

    rows = []
    for fi in range(n_features):
        d = diffs[:, fi]
        d_obs = np.nanmean(d)
        se    = np.nanstd(d) / np.sqrt(np.sum(np.isfinite(d)))
        t_obs = d_obs / (se + 1e-12)

        # Parallel sign-flip permutation null
        if _JOBLIB_AVAILABLE and _workers > 1:
            null_t = np.array(Parallel(n_jobs=_workers)(
                delayed(_sign_flip_worker)(d, int(s)) for s in _seeds
            ))
        else:
            rng = np.random.default_rng(seed)
            null_t = np.array([_sign_flip_worker(d, int(s)) for s in _seeds])

        p_perm = np.mean(np.abs(null_t) >= np.abs(t_obs))

        # BCa bootstrap CI on the mean difference
        ci_low, ci_high = _bca_ci(d[np.isfinite(d)], np.nanmean, n_boot=5000)

        rows.append({
            "feature": labels[fi],
            "mean_ipsi":   round(float(np.nanmean(ipsi_scores[:, fi])), 4),
            "mean_contra": round(float(np.nanmean(contra_scores[:, fi])), 4),
            "mean_diff":   round(float(d_obs), 4),
            "t_obs":       round(float(t_obs), 3),
            "p_perm":      round(float(p_perm), 4),
            "effect_size_d": round(float(cohen_d(ipsi_scores[:, fi],
                                                   contra_scores[:, fi],
                                                   paired=True)), 3),
            "CI_lower":    round(float(ci_low), 4),
            "CI_upper":    round(float(ci_high), 4),
        })

    df = pd.DataFrame(rows)
    df["p_fdr"] = fdr_correct(df["p_perm"].values)
    df["p_fdr"] = df["p_fdr"].round(4)
    return df


# ── HS-L vs HS-R group comparison ────────────────────────────────────────────

def hs_side_comparison(
    scores_hs_l: np.ndarray,
    scores_hs_r: np.ndarray,
    labels: Optional[List[str]] = None,
    n_permutations: int = 10_000,
    seed: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Independent-group permutation test comparing HS-Left vs HS-Right
    patients.

    Before calling this function, HS-R patients' hippocampal gradients
    should have been flipped to a common reference frame using
    utils.flip_hemi() so that 'ipsilateral' always refers to the
    same geometric direction.

    Parameters
    ----------
    scores_hs_l : ndarray [n_hs_l × n_features]
    scores_hs_r : ndarray [n_hs_r × n_features]
    labels : list[str] or None
    n_permutations : int
    seed : int

    Returns
    -------
    DataFrame: feature, mean_hs_l, mean_hs_r, U_statistic,
               p_perm, p_fdr, rank_biserial_r
    """
    n_features = scores_hs_l.shape[1]
    if labels is None:
        labels = [f"feature_{i+1}" for i in range(n_features)]

    combined = np.vstack([scores_hs_l, scores_hs_r])
    _workers = _n_jobs_resolved(n_jobs)
    _seeds   = _make_seeds(n_permutations, seed)

    rows = []
    for fi in range(n_features):
        a = scores_hs_l[:, fi]; a = a[np.isfinite(a)]
        b = scores_hs_r[:, fi]; b = b[np.isfinite(b)]

        U_obs, _ = stats.mannwhitneyu(a, b, alternative="two-sided")

        c = combined[:, fi]; c = c[np.isfinite(c)]
        if _JOBLIB_AVAILABLE and _workers > 1:
            null_U = np.array(Parallel(n_jobs=_workers)(
                delayed(_mannwhitney_perm_worker)(c, len(a), len(b), int(s))
                for s in _seeds
            ))
        else:
            null_U = np.array([
                _mannwhitney_perm_worker(c, len(a), len(b), int(s))
                for s in _seeds])

        p_perm = np.mean(null_U <= U_obs)

        # ── Two-sided p-value ─────────────────────────────────────────────
        # Mann-Whitney U under H0 has expected value n_a*n_b/2.  The null
        # distribution is symmetric around that value, so the two-sided p
        # is the fraction of permuted U values whose deviation from the
        # expected value is ≥ the observed deviation.
        expected_U = len(a) * len(b) / 2.0
        p_perm = float(np.mean(
            np.abs(null_U - expected_U) >= np.abs(U_obs - expected_U)
        ))
        p_perm = min(p_perm, 1.0)

        # Rank-biserial correlation (effect size for Mann–Whitney)
        rbc = 1 - (2 * U_obs) / (len(a) * len(b))

        rows.append({
            "feature": labels[fi],
            "mean_hs_l": round(float(np.mean(a)), 4),
            "mean_hs_r": round(float(np.mean(b)), 4),
            "U_statistic": round(float(U_obs), 2),
            "p_perm": round(float(p_perm), 4),
            "rank_biserial_r": round(float(rbc), 3),
            "n_hs_l": len(a),
            "n_hs_r": len(b),
        })

    df = pd.DataFrame(rows)
    df["p_fdr"] = fdr_correct(df["p_perm"].values)
    df["p_fdr"] = df["p_fdr"].round(4)
    return df


# ── Duration correlation ──────────────────────────────────────────────────────

def correlate_with_duration(
    gradient_scores: np.ndarray,
    duration: np.ndarray,
    confounds: Optional[np.ndarray] = None,
    labels: Optional[List[str]] = None,
    n_permutations: int = 10_000,
    seed: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Spearman partial correlation between each gradient score and epilepsy
    duration, optionally controlling for additional confounds.

    Partial correlation is computed by first regressing both the gradient
    scores and the duration out of the confounds, then computing Spearman r
    on the residuals.

    Parameters
    ----------
    gradient_scores : ndarray [n_subjects × n_components]
    duration        : ndarray [n_subjects]  epilepsy duration in years
    confounds       : ndarray [n_subjects × n_cov] or None
        Suggested: age at MRI, HS_side_dummy.
    labels : list[str] or None
    n_permutations : int
    seed : int

    Returns
    -------
    DataFrame: feature, rho, p_perm, p_fdr, CI_lower, CI_upper
    """
    n_subjects, n_features = gradient_scores.shape
    if labels is None:
        labels = [f"feature_{i+1}" for i in range(n_features)]

    _workers = _n_jobs_resolved(n_jobs)
    _seeds   = _make_seeds(n_permutations, seed)

    rows = []
    for fi in range(n_features):
        x = gradient_scores[:, fi]
        y = duration

        # ── Complete-case mask ────────────────────────────────────────────
        # MUST be built before any regression.  Confounds (e.g. age) are
        # only available for the clinical subset (~46/125 subjects); calling
        # _regress_out on the full n=125 array with NaN-rows causes lstsq
        # to crash with LinAlgError("SVD did not converge").
        # We follow the Freedman-Lane procedure: subset first, regress second.
        if confounds is not None:
            conf_finite = np.all(np.isfinite(confounds), axis=1)
            mask = np.isfinite(x) & np.isfinite(y) & conf_finite
        else:
            mask = np.isfinite(x) & np.isfinite(y)

        n_valid = int(mask.sum())
        if n_valid < 10:
            rows.append({
                "feature": labels[fi], "rho": float("nan"),
                "p_perm": float("nan"), "CI_lower": float("nan"),
                "CI_upper": float("nan"), "n": n_valid,
            })
            continue

        x_sub = x[mask].reshape(-1, 1)
        y_sub = y[mask].reshape(-1, 1)

        # Residualise confounds within the complete-case subset
        if confounds is not None:
            from .covariance import _regress_out
            c_sub = confounds[mask]
            x_res = _regress_out(x_sub, c_sub).ravel()
            y_res = _regress_out(y_sub, c_sub).ravel()
        else:
            x_res = x_sub.ravel()
            y_res = y_sub.ravel()

        rho_obs, _ = stats.spearmanr(x_res, y_res)

        # Parallel Spearman permutation null
        if _JOBLIB_AVAILABLE and _workers > 1:
            null_rho = np.array(Parallel(n_jobs=_workers)(
                delayed(_spearman_perm_worker)(x_res, y_res, int(s))
                for s in _seeds
            ))
        else:
            null_rho = np.array([
                _spearman_perm_worker(x_res, y_res, int(s)) for s in _seeds])
        p_perm = float(np.mean(np.abs(null_rho) >= np.abs(rho_obs)))

        # Bootstrap CI on rho
        ci_low, ci_high = _bca_ci(
            np.column_stack([x_res, y_res]),
            lambda xy: stats.spearmanr(xy[:, 0], xy[:, 1])[0],
            n_boot=5000, seed=seed,
        )

        rows.append({
            "feature": labels[fi],
            "rho":      round(float(rho_obs), 4),
            "p_perm":   round(p_perm, 4),
            "CI_lower": round(float(ci_low), 4),
            "CI_upper": round(float(ci_high), 4),
            "n":        n_valid,
        })

    df = pd.DataFrame(rows)
    df["p_fdr"] = fdr_correct(df["p_perm"].values)
    df["p_fdr"] = df["p_fdr"].round(4)
    return df


# ── HADS correlations ─────────────────────────────────────────────────────────

def correlate_with_hads(
    gradient_scores: np.ndarray,
    hads_a: np.ndarray,
    hads_d: np.ndarray,
    confounds: Optional[np.ndarray] = None,
    labels: Optional[List[str]] = None,
    n_permutations: int = 10_000,
    seed: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Spearman partial correlations between per-subject ipsilateral gradient
    scores and HADS-Anxiety (HADS-A) / HADS-Depression (HADS-D) subscale
    scores, optionally controlling for confounds (typically age and/or
    epilepsy duration).

    Both subscales are tested jointly and FDR correction is applied across
    all 2 × K tests (two subscales × K gradient components), where K is the
    number of columns in *gradient_scores*.

    Clinical context
    ----------------
    The Hospital Anxiety and Depression Scale (HADS; Zigmond & Snaith 1983)
    is a 14-item self-report questionnaire with two independent subscales:
    HADS-A (anxiety, 7 items, range 0–21) and HADS-D (depression, 7 items,
    range 0–21).  Scores ≥ 8 suggest clinically significant symptoms.  In
    MTLE-HS, affective comorbidity is present in 30–50% of patients; the
    limbic circuit disruption captured by hippocampal gradients provides a
    plausible structural substrate for these symptoms.

    Partial correlation strategy
    ----------------------------
    Confound regression follows the Freedman–Lane procedure: both the
    gradient scores and the HADS variables are separately regressed on the
    confound matrix, and Spearman r is computed on the residuals.  This
    separates the shared variance between gradients and HADS from any
    shared dependence on age or epilepsy duration.

    Parameters
    ----------
    gradient_scores : ndarray [n_subjects × n_components]
        Per-subject gradient scores extracted by extract_individual_scores().
        May contain NaN for subjects outside the clinical subset.
    hads_a : ndarray [n_subjects]
        HADS-Anxiety total score (0–21).  NaN for subjects without data.
    hads_d : ndarray [n_subjects]
        HADS-Depression total score (0–21).  NaN for subjects without data.
    confounds : ndarray [n_subjects × n_covariates] or None
        Nuisance variables to partial out.  Recommended: age, and
        epilepsy duration if testing HADS independent of disease severity.
        Rows with any NaN in confounds are automatically excluded.
    labels : list[str] or None
        Feature names for the gradient components (e.g. ['G1','G2','G3']).
    n_permutations : int
        Permutations for the null distribution of each Spearman r.
    seed : int

    Returns
    -------
    DataFrame with columns:
        subscale     — 'HADS-A' or 'HADS-D'
        feature      — gradient component label (e.g. 'G1')
        rho          — Spearman rho on confound-residualised data
        p_perm       — permutation p-value (two-tailed)
        p_fdr        — Benjamini–Hochberg FDR-corrected p across all
                       2 × n_components tests
        CI_lower     — BCa bootstrap 95% CI lower bound
        CI_upper     — BCa bootstrap 95% CI upper bound
        n            — number of subjects with complete data for this test
    """
    from .covariance import _regress_out

    n_subjects, n_features = gradient_scores.shape
    if labels is None:
        labels = [f"G{i+1}" for i in range(n_features)]

    _workers = _n_jobs_resolved(n_jobs)
    _seeds   = _make_seeds(n_permutations, seed)

    subscales = [("HADS-A", hads_a), ("HADS-D", hads_d)]
    rows = []

    for subscale_name, hads_vec in subscales:
        # Determine the complete-case mask for this subscale
        base_mask = np.isfinite(hads_vec)
        if confounds is not None:
            conf_finite = np.all(np.isfinite(confounds), axis=1)
            base_mask = base_mask & conf_finite

        for fi in range(n_features):
            grad_col = gradient_scores[:, fi]
            mask = base_mask & np.isfinite(grad_col)
            n_valid = int(mask.sum())

            if n_valid < 10:
                # Not enough data for a meaningful test — report NaN
                rows.append({
                    "subscale": subscale_name,
                    "feature":  labels[fi],
                    "rho":      float("nan"),
                    "p_perm":   float("nan"),
                    "CI_lower": float("nan"),
                    "CI_upper": float("nan"),
                    "n":        n_valid,
                })
                continue

            g_sub = grad_col[mask].reshape(-1, 1)
            h_sub = hads_vec[mask].reshape(-1, 1)

            # Partial out confounds within the subset
            if confounds is not None:
                c_sub = confounds[mask]
                g_res = _regress_out(g_sub, c_sub).ravel()
                h_res = _regress_out(h_sub, c_sub).ravel()
            else:
                g_res = g_sub.ravel()
                h_res = h_sub.ravel()

            rho_obs, _ = stats.spearmanr(g_res, h_res)

            # Permutation null (permute gradient residuals)
            if _JOBLIB_AVAILABLE and _workers > 1:
                null_rho = np.array(Parallel(n_jobs=_workers)(
                    delayed(_spearman_perm_worker)(g_res, h_res, int(s))
                    for s in _seeds
                ))
            else:
                null_rho = np.array([
                    _spearman_perm_worker(g_res, h_res, int(s))
                    for s in _seeds])
            p_perm = float(np.mean(np.abs(null_rho) >= np.abs(rho_obs)))

            # BCa bootstrap CI
            xy = np.column_stack([g_res, h_res])
            ci_low, ci_high = _bca_ci(
                xy,
                lambda xy_: stats.spearmanr(xy_[:, 0], xy_[:, 1])[0],
                n_boot=5000,
                seed=seed,
            )

            rows.append({
                "subscale": subscale_name,
                "feature":  labels[fi],
                "rho":      round(float(rho_obs), 4),
                "p_perm":   round(p_perm, 4),
                "CI_lower": round(float(ci_low), 4),
                "CI_upper": round(float(ci_high), 4),
                "n":        n_valid,
            })

    df = pd.DataFrame(rows)

    # FDR across all 2 × n_features tests together
    finite_p = df["p_perm"].notna()
    q = np.ones(len(df))
    if finite_p.sum() > 0:
        q[finite_p] = fdr_correct(df.loc[finite_p, "p_perm"].values)
    df["p_fdr"] = q.round(4)

    return df

def gradient_asymmetry_index(
    gradient_ipsi: np.ndarray,
    gradient_contra: np.ndarray,
) -> np.ndarray:
    """
    Compute a vertex-wise lateralisation index (LI) for each gradient
    component.  The LI is defined as:

        LI = (contra - ipsi) / (|contra| + |ipsi| + ε)

    Range: [-1, +1].  Positive values mean the contralateral hippocampus
    has larger gradient values; negative values mean ipsilateral is larger.
    In MTLE-HS, we expect ipsilateral gradient dispersion to be reduced,
    leading to a positive LI in those regions.

    Parameters
    ----------
    gradient_ipsi   : ndarray [n_vertices × n_components]
    gradient_contra : ndarray [n_vertices × n_components]

    Returns
    -------
    li : ndarray [n_vertices × n_components]
    """
    eps = 1e-8
    li = (gradient_contra - gradient_ipsi) / (
        np.abs(gradient_contra) + np.abs(gradient_ipsi) + eps
    )
    return li.astype(np.float32)


# ── Utility functions ────────────────────────────────────────────────────────

def bootstrap_ci(
    data: np.ndarray,
    statistic,
    n_boot: int = 5000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Wrapper around _bca_ci for external use."""
    return _bca_ci(data, statistic, n_boot=n_boot, ci=ci, seed=seed)


def _bca_ci(
    data: np.ndarray,
    statistic,
    n_boot: int = 5000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Bias-corrected and accelerated (BCa) bootstrap confidence interval.

    References: Efron & Tibshirani 1993, "An Introduction to the Bootstrap".
    """
    rng = np.random.default_rng(seed)
    n = len(data)
    theta_hat = statistic(data)

    # Bootstrap resamples
    boot_stats = np.array([
        statistic(data[rng.integers(0, n, n)])
        for _ in range(n_boot)
    ])

    # Bias-correction factor z0
    z0 = stats.norm.ppf(np.mean(boot_stats < theta_hat) + 1e-10)

    # Acceleration factor a (jackknife)
    jack_stats = np.array([
        statistic(np.delete(data, i, axis=0))
        for i in range(n)
    ])
    jack_mean = np.mean(jack_stats)
    num   = np.sum((jack_mean - jack_stats) ** 3)
    denom = 6 * (np.sum((jack_mean - jack_stats) ** 2) ** 1.5)
    a = num / (denom + 1e-10)

    alpha = (1 - ci) / 2
    z_alpha_lo = stats.norm.ppf(alpha)
    z_alpha_hi = stats.norm.ppf(1 - alpha)

    def adj_pct(z):
        return stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))

    lo = np.percentile(boot_stats, adj_pct(z_alpha_lo) * 100)
    hi = np.percentile(boot_stats, adj_pct(z_alpha_hi) * 100)
    return float(lo), float(hi)


def cohen_d(
    a: np.ndarray,
    b: Optional[np.ndarray] = None,
    paired: bool = False,
) -> float:
    """
    Cohen's d effect size.

    If paired=True, b must be provided and d is computed on differences.
    If b is None, d is computed as mean(a)/std(a) (one-sample).
    """
    a = a[np.isfinite(a)]
    if b is None:
        return float(np.mean(a) / (np.std(a, ddof=1) + 1e-10))

    b = b[np.isfinite(b)]
    if paired:
        diff = a - b[:len(a)]
        return float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-10))

    pooled_std = np.sqrt(
        ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1))
        / (len(a) + len(b) - 2)
    )
    return float((np.mean(a) - np.mean(b)) / (pooled_std + 1e-10))


def fdr_correct(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """
    Benjamini–Hochberg FDR correction via scipy.stats.false_discovery_control.

    Parameters
    ----------
    p_values : array_like  raw p-values
    alpha    : float       desired FDR level (default 0.05)

    Returns
    -------
    q_values : ndarray  FDR-adjusted p-values (q-values)
    """
    p = np.asarray(p_values, dtype=float)
    finite = np.isfinite(p)
    q = np.ones_like(p)
    if finite.any():
        q[finite] = false_discovery_control(p[finite], method="bh")
    return q


# ── Vertex-wise group t-map with cluster permutation ────────────────────────

def vertex_group_tmap(
    ipsi_thickness: np.ndarray,
    contra_thickness: np.ndarray,
    n_permutations: int = 5000,
    cluster_threshold: float = 2.0,
    seed: int = 42,
    n_jobs: int = -1,
) -> Dict[str, np.ndarray]:
    """
    Compute a paired t-map (ipsi vs contra) at every surface vertex and
    determine cluster-level significance via permutation testing.

    This is the vertex-wise analogue of ipsi_contra_comparison and is
    used to produce Figure 5 (spatial maps of ipsi–contra differences).

    Parameters
    ----------
    ipsi_thickness   : ndarray [n_subjects × n_vertices]
    contra_thickness : ndarray [n_subjects × n_vertices]
    n_permutations   : int
    cluster_threshold : float  t-value threshold for cluster formation
    seed : int

    Returns
    -------
    dict with keys:
        't_map'           : ndarray [n_vertices]   observed t-values
        'p_uncorrected'   : ndarray [n_vertices]   uncorrected p-values
        'cluster_perm_p'  : ndarray [n_vertices]   cluster-corrected p-values
        'significant_mask': ndarray [n_vertices]   bool, p_cluster < 0.05
    """
    n_subjects, n_vertices = ipsi_thickness.shape
    diffs = ipsi_thickness - contra_thickness  # [n_subjects x n_vertices]

    # Observed t-map
    d_mean = np.nanmean(diffs, axis=0)
    d_std  = np.nanstd(diffs,  axis=0, ddof=1)
    d_n    = np.sum(np.isfinite(diffs), axis=0)
    t_obs  = d_mean / (d_std / np.sqrt(d_n) + 1e-10)
    p_param = 2 * stats.t.sf(np.abs(t_obs), df=d_n - 1)

    obs_cluster_stat = np.sum(np.abs(t_obs[np.abs(t_obs) > cluster_threshold]))

    _workers = _n_jobs_resolved(n_jobs)
    _seeds   = _make_seeds(n_permutations, seed)

    if _JOBLIB_AVAILABLE and _workers > 1:
        null_cluster_stats = np.array(Parallel(n_jobs=_workers)(
            delayed(_cluster_perm_worker)(diffs, n_subjects, cluster_threshold, int(s))
            for s in _seeds
        ))
    else:
        null_cluster_stats = np.array([
            _cluster_perm_worker(diffs, n_subjects, cluster_threshold, int(s))
            for s in _seeds])

    p_cluster_global = np.mean(null_cluster_stats >= obs_cluster_stat)

    # Assign vertex-wise cluster p (all suprathreshold vertices share
    # the global cluster p as an approximation)
    cluster_p = np.ones(n_vertices)
    cluster_p[np.abs(t_obs) > cluster_threshold] = p_cluster_global
    sig_mask = cluster_p < 0.05

    return {
        "t_map": t_obs.astype(np.float32),
        "p_uncorrected": p_param.astype(np.float32),
        "cluster_perm_p": cluster_p.astype(np.float32),
        "significant_mask": sig_mask,
    }
