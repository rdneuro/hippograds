"""
hippmtlegrads.covariance
========================
Builds structural covariance matrices at two levels of granularity:

  1. Vertex-level  — [n_vertices × n_vertices] correlating thickness across
                     all subjects at every surface vertex.  This is the
                     high-resolution representation (≈7262 vertices/hemi at
                     den-0p5mm) and requires surface smoothing + optional
                     dimensionality reduction before diffusion mapping.

  2. Subfield-level — [n_subfields × n_subfields] using mean volume or mean
                      thickness per subfield parcel.  Far more parsimonious
                      and statistically robust given n=125.

Both levels produce symmetric, non-negative similarity matrices that are
suitable as inputs to BrainSpace's GradientMaps.

Notes on normalisation
----------------------
TIV (total intracranial volume) normalisation is strongly recommended
for volumetric features.  For surface thickness on the hippocampus, a
per-subject z-score normalisation across vertices is typically sufficient
to remove global scale differences without requiring TIV.

Cohen & D'Esposito (2011) and Bernhardt et al. (2019) both use inter-
individual Pearson correlation of thickness after linear detrending for
age/sex covariates — we follow that convention here.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats


# ── Vertex-level covariance ──────────────────────────────────────────────────

def build_vertex_covariance(
    thickness_matrix: np.ndarray,
    confounds: Optional[np.ndarray] = None,
    normalise: bool = True,
    fisher_z: bool = True,
    threshold_negative: bool = True,
    min_valid_fraction: float = 0.8,
) -> np.ndarray:
    """
    Compute the vertex × vertex structural covariance matrix from a
    [n_subjects × n_vertices] thickness matrix.

    The covariance is estimated as the inter-subject Pearson correlation
    between pairs of vertex columns (i.e., how much do two vertices
    co-vary across subjects?).  This captures the mesoscale co-atrophy
    structure of the hippocampus in the clinical population.

    Parameters
    ----------
    thickness_matrix : ndarray [n_subjects × n_vertices]
        Raw thickness values.  May contain NaNs for missing subjects.
    confounds : ndarray [n_subjects × n_covariates], optional
        Nuisance variables (e.g., age, sex as dummy, ICV) whose linear
        contribution is removed before computing covariance.  Regression
        is performed column-wise on the thickness matrix.
    normalise : bool
        If True, z-score each subject's thickness vector across vertices
        before computing covariance.  This removes between-subject
        differences in mean hippocampal thickness.
    fisher_z : bool
        Apply Fisher r→z transform to the correlation matrix.  This
        stabilises variance and improves the diffusion map kernel.
    threshold_negative : bool
        Set negative correlations to zero.  The diffusion map affinity
        kernel requires non-negative entries (negative structural
        covariance is often noise at n=125).
    min_valid_fraction : float
        Vertices with fewer than this fraction of valid subjects are
        excluded (set to NaN) before computing correlations.

    Returns
    -------
    cov_matrix : ndarray [n_vertices × n_vertices]
        Symmetric, non-negative covariance / similarity matrix.
    """
    X = thickness_matrix.copy().astype(np.float64)
    n_subjects, n_vertices = X.shape

    # ── 1. Mask vertices with too many NaNs ──────────────────────────────────
    valid_frac = np.sum(np.isfinite(X), axis=0) / n_subjects
    bad_cols = valid_frac < min_valid_fraction
    if bad_cols.any():
        warnings.warn(
            f"[covariance] {bad_cols.sum()} vertices have <{min_valid_fraction*100:.0f}% "
            f"valid data and will be NaN-filled in the output."
        )
    # Impute bad entries column-wise with column mean (simple approach)
    col_means = np.nanmean(X, axis=0)
    nan_mask = ~np.isfinite(X)
    X[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    # ── 2. Remove confound variance ───────────────────────────────────────────
    if confounds is not None:
        X = _regress_out(X, confounds)

    # ── 3. Per-subject normalisation across vertices ──────────────────────────
    if normalise:
        # z-score each subject's thickness vector (row-wise)
        row_means = X.mean(axis=1, keepdims=True)
        row_stds  = X.std(axis=1, keepdims=True)
        row_stds[row_stds < 1e-8] = 1.0  # avoid division by zero
        X = (X - row_means) / row_stds

    # ── 4. Pearson correlation matrix (vertex × vertex) ───────────────────────
    # np.corrcoef operates on rows, so we transpose: each vertex is a row
    # with n_subjects observations across subjects
    cov = np.corrcoef(X.T)  # [n_vertices × n_vertices]

    # NaN cleanup (can arise from zero-variance vertices)
    cov = np.nan_to_num(cov, nan=0.0)

    # ── 5. Fisher r→z transform ───────────────────────────────────────────────
    if fisher_z:
        # Clip to avoid atanh(±1) = ±∞
        cov = np.arctanh(np.clip(cov, -0.9999, 0.9999))

    # ── 6. Threshold negatives ────────────────────────────────────────────────
    if threshold_negative:
        cov[cov < 0] = 0.0

    # Restore bad vertices to NaN so downstream code can identify them
    if bad_cols.any():
        cov[bad_cols, :] = np.nan
        cov[:, bad_cols] = np.nan

    return cov.astype(np.float32)


def _regress_out(X: np.ndarray, confounds: np.ndarray) -> np.ndarray:
    """
    Remove variance explained by confounds from each column of X using
    ordinary least-squares regression.

    Parameters
    ----------
    X         : [n_subjects × n_features]
    confounds : [n_subjects × n_covariates]

    Returns
    -------
    residuals : [n_subjects × n_features]  (confound variance removed)
    """
    from numpy.linalg import lstsq

    # Add intercept column
    C = np.hstack([confounds, np.ones((confounds.shape[0], 1))])
    beta, _, _, _ = lstsq(C, X, rcond=None)
    residuals = X - C @ beta
    return residuals


# ── Subfield-level covariance ────────────────────────────────────────────────

def build_subfield_covariance(
    volume_df: pd.DataFrame,
    atlas: str = "bigbrain",
    feature: str = "volume_mm3",
    hemi: Optional[str] = None,
    confounds_df: Optional[pd.DataFrame] = None,
    fisher_z: bool = True,
    threshold_negative: bool = True,
    normalise_by_total: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """
    Build a subfield × subfield structural covariance matrix from the
    HippUnfold volumes TSV outputs.

    The typical use case is: pivot the volume DataFrame so that rows are
    subjects and columns are (hemi, subfield) combinations, then compute
    inter-subject Pearson correlations between columns.

    Parameters
    ----------
    volume_df : DataFrame
        Output of io.load_subfield_volumes().  Expected columns:
        ['subject', 'hemi', 'label', feature, ...].
    atlas : str
        Which atlas to use (selects rows if 'atlas' column is present,
        otherwise operates on whatever is in the DataFrame).
    feature : str
        Which numeric column to use as the feature (default 'volume_mm3').
    hemi : str or None
        'L', 'R', or None (both hemispheres treated as separate nodes).
    confounds_df : DataFrame or None
        DataFrame with index=subject and one column per confound.
    fisher_z, threshold_negative : bool
        Same semantics as build_vertex_covariance.
    normalise_by_total : bool
        If True, express each subfield volume as a fraction of total
        hippocampal volume (per subject, per hemi) before correlating.

    Returns
    -------
    cov_matrix : ndarray [n_subfields × n_subfields]
    node_labels : list[str]  (e.g., ['L_CA1', 'L_CA2', ..., 'R_Sub'])
    """
    df = volume_df.copy()

    # Filter atlas if column exists
    if "atlas" in df.columns:
        df = df[df["atlas"].str.lower() == atlas.lower()]

    # Filter hemisphere
    if hemi is not None:
        df = df[df["hemi"].str.upper() == hemi.upper()]

    # ── Guard: validate feature column before any pandas groupby ─────────────
    if feature not in df.columns:
        available = [c for c in df.columns
                     if c not in ("subject", "hemi", "label", "atlas")]
        raise KeyError(
            f"[build_subfield_covariance] Column '{feature}' not found in "
            f"volume_df after atlas/hemi filtering.  "
            f"Available numeric columns: {available}.  "
            f"This usually means io.load_subfield_volumes() returned a wide-"
            f"format TSV that was not melted — check io.py patch."
        )

    # Normalise by total volume per subject × hemi
    if normalise_by_total:
        total = df.groupby(["subject", "hemi"])[feature].transform("sum")
        df = df.copy()
        df[feature] = df[feature] / total.replace(0, np.nan)

    # Pivot to [n_subjects × n_nodes] where node = hemi_label
    df["node"] = df["hemi"].str.upper() + "_" + df["label"].astype(str)
    pivot = df.pivot_table(
        index="subject", columns="node", values=feature, aggfunc="first"
    )
    pivot = pivot.dropna(axis=1, thresh=int(0.8 * len(pivot)))  # 80% complete
    pivot = pivot.fillna(pivot.mean())

    node_labels = list(pivot.columns)
    X = pivot.values  # [n_subjects × n_nodes]

    # Remove confounds
    if confounds_df is not None:
        # Align on subjects
        common_subs = pivot.index.intersection(confounds_df.index)
        X = pivot.loc[common_subs].values
        C = confounds_df.loc[common_subs].values
        X = _regress_out(X, C)

    # Pearson correlation matrix
    cov = np.corrcoef(X.T)  # [n_nodes × n_nodes]
    cov = np.nan_to_num(cov, nan=0.0)

    if fisher_z:
        cov = np.arctanh(np.clip(cov, -0.9999, 0.9999))
    if threshold_negative:
        cov[cov < 0] = 0.0

    return cov.astype(np.float32), node_labels


# ── Surface smoothing helper ─────────────────────────────────────────────────

def smooth_metric_on_surface(
    metric_gifti_path: str,
    surf_gifti_path: str,
    fwhm: float = 3.0,
    output_path: Optional[str] = None,
) -> np.ndarray:
    """
    Smooth a surface metric using wb_command -metric-smoothing.
    Requires Connectome Workbench to be available in $PATH.

    Parameters
    ----------
    metric_gifti_path : str  path to .shape.gii
    surf_gifti_path   : str  path to midthickness .surf.gii
    fwhm              : float  smoothing kernel in mm
    output_path       : str or None  if None, a temp file is used

    Returns
    -------
    smoothed : ndarray [n_vertices]
    """
    import subprocess, tempfile

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".shape.gii", delete=False)
        output_path = tmp.name
        tmp.close()

    cmd = [
        "wb_command", "-metric-smoothing",
        surf_gifti_path,
        metric_gifti_path,
        str(fwhm),
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"wb_command failed:\n{result.stderr}\n"
            "Ensure Connectome Workbench is installed and in $PATH."
        )

    gii = nib.load(output_path)
    return gii.darrays[0].data.astype(np.float32)


# ── ICV normalisation ────────────────────────────────────────────────────────

def normalise_by_tiv(
    volume_df: pd.DataFrame,
    tiv_series: pd.Series,
    feature: str = "volume_mm3",
) -> pd.DataFrame:
    """
    Normalise subfield volumes by total intracranial volume (TIV/ICV).

    Parameters
    ----------
    volume_df : DataFrame  (must have 'subject' column)
    tiv_series : Series    indexed by subject ID, values in mm³
    feature : str          column name to normalise

    Returns
    -------
    DataFrame with feature column replaced by feature / TIV × 1000
    (multiplied by 1000 for numerical convenience — units become µL/mL).
    """
    df = volume_df.copy()
    df = df.merge(
        tiv_series.rename("tiv").reset_index().rename(columns={"index": "subject"}),
        on="subject",
        how="left",
    )
    df[feature] = df[feature] / df["tiv"] * 1000.0
    df = df.drop(columns=["tiv"])
    return df
