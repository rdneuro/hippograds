"""
hippmtlegrads.gradients
=======================
Thin, opinionated wrapper around BrainSpace's GradientMaps that adds:

  * Procrustes alignment across hemispheres / groups
  * Per-subject gradient score extraction (projecting individual
    thickness maps onto group-level gradient axes)
  * Gradient dispersion metric (how spread out are vertices along an axis?)
  * Variance-explained diagnostics

The mathematical backbone is the diffusion map embedding (Coifman &
Lafon 2006) as adapted for neuroimaging by Margulies et al. (2016) and
Vos de Wael et al. (2020; BrainSpace).  The key hyperparameters are the
kernel ('normalized_angle' is standard for structural covariance) and
the diffusion time α (default 0.5 in BrainSpace's implementation).

All functions accept either raw covariance matrices or pre-computed
GradientMaps objects, making it easy to re-use loaded data.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy.linalg import orthogonal_procrustes


# ── Core gradient computation ─────────────────────────────────────────────────

def compute_gradients(
    cov_matrix: np.ndarray,
    n_components: int = 5,
    approach: str = "dm",
    kernel: str = "normalized_angle",
    sparsity: float = 0.9,
    random_state: int = 42,
    align: Optional[np.ndarray] = None,
) -> "GradientMaps":
    """
    Compute diffusion map gradients from a pre-built structural covariance
    matrix.

    Parameters
    ----------
    cov_matrix : ndarray [n × n]
        Symmetric, non-negative similarity/covariance matrix.  Can contain
        NaN rows/columns (they will be masked before fitting).
    n_components : int
        Number of gradient components to extract.
    approach : str
        BrainSpace embedding approach: 'dm' (diffusion map) or 'le'
        (Laplacian eigenmap) or 'pca'.  'dm' is the standard choice.
    kernel : str
        Affinity kernel applied to cov_matrix before embedding.
        'normalized_angle' is appropriate for correlation / Fisher-z
        matrices.  'gaussian' also works.
    sparsity : float in [0, 1)
        Fraction of weakest affinities zeroed out to make the graph
        sparse before embedding.  0.9 means the bottom 90% of
        non-diagonal entries are set to 0.  Higher sparsity → sharper
        gradients but risk disconnected graph.
    random_state : int
        For reproducibility of eigendecomposition.
    align : ndarray [n_components × n_components] or None
        Optional rotation matrix for Procrustes alignment (apply after
        computing gradients).

    Returns
    -------
    gm : brainspace.gradient.GradientMaps
        Fitted object.  Key attributes:
            .gradients_  — [n × n_components]  the gradient coordinates
            .lambdas_    — [n_components]       eigenvalues (variance explained)
    """
    try:
        from brainspace.gradient import GradientMaps
    except ImportError:
        raise ImportError(
            "BrainSpace is required: pip install brainspace"
        )

    # Mask NaN rows/columns
    nan_rows = np.all(~np.isfinite(cov_matrix), axis=1)
    if nan_rows.any():
        warnings.warn(
            f"[gradients] {nan_rows.sum()} rows/cols are all-NaN and will be "
            "zeroed before fitting.  These correspond to vertices with "
            "insufficient data."
        )
        cov_matrix = cov_matrix.copy()
        cov_matrix[~np.isfinite(cov_matrix)] = 0.0

    gm = GradientMaps(
        n_components=n_components,
        approach=approach,
        kernel=kernel,
        random_state=random_state,
    )
    gm.fit(cov_matrix, sparsity=sparsity, reference=align)
    return gm


# ── Procrustes alignment ──────────────────────────────────────────────────────

def align_gradients(
    gradients_list: List[np.ndarray],
    reference: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """
    Procrustes-align a list of gradient matrices to a common reference.

    This is essential when comparing gradients across groups, hemispheres,
    or atlases, because diffusion map eigenvectors are only defined up to
    sign and orthogonal rotation — the same underlying structure can appear
    with different orientations in different runs.

    Parameters
    ----------
    gradients_list : list of ndarray [n_vertices × n_components]
        Gradient matrices to align.  All must have the same shape.
    reference : ndarray [n_vertices × n_components] or None
        Reference gradient matrix.  If None, the mean of the list is
        used as the reference (group-mean alignment).

    Returns
    -------
    aligned : list of ndarray [n_vertices × n_components]
        Procrustes-aligned gradient matrices.

    Notes
    -----
    Procrustes finds the orthogonal rotation R such that ||X R - Y||_F
    is minimised.  We apply it column-by-column for robustness.
    """
    if reference is None:
        reference = np.nanmean(np.stack(gradients_list, axis=0), axis=0)

    aligned = []
    for G in gradients_list:
        # Use finite entries only for rotation estimation
        mask = np.isfinite(G[:, 0]) & np.isfinite(reference[:, 0])
        if mask.sum() < G.shape[1] + 1:
            warnings.warn("[gradients] Too few finite entries for Procrustes.")
            aligned.append(G)
            continue
        R, _ = orthogonal_procrustes(G[mask], reference[mask])
        G_aligned = G @ R
        aligned.append(G_aligned)

    return aligned


# ── Per-subject gradient scores ───────────────────────────────────────────────

def extract_individual_scores(
    group_gradients: np.ndarray,
    individual_thickness: np.ndarray,
    group_thickness_mean: np.ndarray,
    group_thickness_std: np.ndarray,
) -> np.ndarray:
    """
    Project each individual's thickness deviation onto group-level gradient
    axes to obtain a scalar "gradient score" per subject per component.

    This turns the group-level structural covariance gradients into a
    subject-level feature that can be correlated with clinical variables
    (e.g., duration, laterality).

    The projection is done by:
        1. Normalising the individual's thickness vector using the group mean
           and std (i.e., expressing it as a deviation from the group norm).
        2. Computing the dot product with each gradient axis (weighted
           summation of vertex-wise deviations along the gradient direction).

    Parameters
    ----------
    group_gradients : ndarray [n_vertices × n_components]
        Group-level gradient axes (from compute_gradients).
    individual_thickness : ndarray [n_subjects × n_vertices]
        Raw thickness data for all subjects.
    group_thickness_mean : ndarray [n_vertices]
        Group mean thickness per vertex.
    group_thickness_std : ndarray [n_vertices]
        Group std thickness per vertex (for z-scoring).

    Returns
    -------
    scores : ndarray [n_subjects × n_components]
        Individual gradient scores.
    """
    std_safe = group_thickness_std.copy()
    std_safe[std_safe < 1e-8] = 1.0

    # z-score each subject relative to the group
    Z = (individual_thickness - group_thickness_mean[np.newaxis, :]) / std_safe[np.newaxis, :]
    Z = np.nan_to_num(Z, nan=0.0)

    # Project onto gradient axes
    # [n_subjects × n_vertices] @ [n_vertices × n_components] = [n_subjects × n_components]
    scores = Z @ group_gradients
    return scores


# ── Gradient dispersion ───────────────────────────────────────────────────────

def gradient_dispersion(
    gradients: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute per-gradient-component dispersion as the weighted variance of
    vertex-wise gradient values.

    High dispersion = vertices are spread along the gradient axis (more
    differentiated organisation).  Low dispersion = the axis collapses
    (loss of hippocampal organisation, expected ipsilaterally in MTLE-HS).

    Parameters
    ----------
    gradients : ndarray [n_vertices × n_components]
    weights   : ndarray [n_vertices] or None
        Optional vertex area weights (from surfarea.shape.gii).  If None,
        uniform weights are used.

    Returns
    -------
    dispersion : ndarray [n_components]  (variance along each axis)
    """
    if weights is None:
        weights = np.ones(gradients.shape[0])

    mask = np.isfinite(gradients[:, 0])
    G = gradients[mask]
    W = weights[mask]
    W = W / W.sum()  # normalise

    wmean = (W[:, np.newaxis] * G).sum(axis=0, keepdims=True)
    dispersion = (W[:, np.newaxis] * (G - wmean) ** 2).sum(axis=0)
    return dispersion


# ── Variance explained ────────────────────────────────────────────────────────

def variance_explained(lambdas: np.ndarray) -> np.ndarray:
    """
    Convert diffusion map eigenvalues to proportion of variance explained.

    Diffusion map lambdas are not variance in the PCA sense, but their
    relative magnitude is routinely reported as a proxy for the information
    captured by each component (Vos de Wael et al. 2020).

    Parameters
    ----------
    lambdas : ndarray [n_components]

    Returns
    -------
    ve : ndarray [n_components]  fractions summing to 1.
    """
    lam = np.abs(lambdas)
    return lam / lam.sum()
