"""
hippmtlegrads.validation
========================
Gradient validation suite.  The fundamental question is: do the gradients
we recover from pure structural covariance correspond to the canonical
hippocampal axes known from anatomy?

HippUnfold provides a ground-truth answer in the form of Laplace
coordinates:
  - dir-AP (anterior–posterior / septal–temporal axis)  → should align with G1
  - dir-PD (proximal–distal / transversal axis CA→Sub) → should align with G2
  - dir-IO (inner–outer / radial thickness axis)        → less informative for gradients

The Laplace coordinates are solutions to the Laplace equation on the
hippocampal domain with Dirichlet boundary conditions at the anatomical
poles — they are the "true" intrinsic coordinates of the hippocampus.  If
G1 correlates strongly with dir-AP coordinates and G2 with dir-PD, we have
convergent validation that our gradient pipeline recovers biologically
meaningful axes, not artefactual ones.

Additional validation:
  * Spin tests (phase-randomisation of the surface geometry) provide
    null distributions correcting for spatial autocorrelation.
  * Cross-atlas reliability (ICC across BigBrain / FreeSurfer / Magdeburg)
    tests whether gradients are robust to atlas choice.
  * Subfield gradient profiles show which anatomical subfields define
    the poles of each gradient axis.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats


# ── Laplace coordinate validation ────────────────────────────────────────────

def validate_with_laplace(
    gradients: np.ndarray,
    laplace_ap_surface: np.ndarray,
    laplace_pd_surface: Optional[np.ndarray] = None,
    n_permutations: int = 5000,
    method: str = "spearman",
) -> pd.DataFrame:
    """
    Correlate each gradient component with AP and PD Laplace coordinates,
    and compute a permutation-based null distribution to assess significance
    while accounting for spatial autocorrelation.

    The Laplace coordinates must already be in surface space (same vertex
    ordering as gradients).  If you have volumetric Laplace coordinates
    from io.load_laplace_coords(), you need to first project them onto
    the surface using project_laplace_to_surface() below.

    Parameters
    ----------
    gradients : ndarray [n_vertices × n_components]
        Group-level gradient coordinates.
    laplace_ap_surface : ndarray [n_vertices]
        AP Laplace coordinate sampled at each surface vertex.
    laplace_pd_surface : ndarray [n_vertices] or None
        PD Laplace coordinate.  If None, only AP validation is performed.
    n_permutations : int
        Number of random permutations for the null distribution.
    method : str
        'spearman' (default, robust to outliers) or 'pearson'.

    Returns
    -------
    results : DataFrame
        Columns: gradient_component, laplace_axis, r, p_permutation,
                 p_parametric, |r| (absolute value for ranking).
    """
    n_verts, n_components = gradients.shape
    corr_fn = stats.spearmanr if method == "spearman" else stats.pearsonr

    # Build the list of (axis_name, laplace_vector) pairs
    axes = [("AP", laplace_ap_surface)]
    if laplace_pd_surface is not None:
        axes.append(("PD", laplace_pd_surface))

    rows = []
    for ax_name, lap in axes:
        # Mask to valid vertices
        mask = (
            np.isfinite(gradients[:, 0])
            & np.isfinite(lap)
            & (lap > 0)  # Laplace coords are 0 outside hippocampus
        )
        for comp in range(n_components):
            g = gradients[mask, comp]
            l = lap[mask]

            # Observed correlation
            r_obs, p_param = corr_fn(g, l)

            # Permutation null
            r_null = np.array([
                corr_fn(np.random.permutation(g), l)[0]
                for _ in range(n_permutations)
            ])
            p_perm = np.mean(np.abs(r_null) >= np.abs(r_obs))

            rows.append({
                "gradient_component": f"G{comp + 1}",
                "laplace_axis": ax_name,
                "r": round(float(r_obs), 4),
                "p_parametric": round(float(p_param), 6),
                "p_permutation": round(float(p_perm), 4),
                "|r|": round(float(abs(r_obs)), 4),
            })

    return pd.DataFrame(rows)


def project_laplace_to_surface(
    laplace_volume_path: str,
    surf_gifti_path: str,
    output_path: Optional[str] = None,
) -> np.ndarray:
    """
    Project a volumetric Laplace coordinate map onto the hippocampal
    surface using wb_command -volume-to-surface-mapping (trilinear).

    Requires Connectome Workbench to be in $PATH.

    Returns
    -------
    surface_coords : ndarray [n_vertices]
    """
    import subprocess, tempfile

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".shape.gii", delete=False)
        output_path = tmp.name
        tmp.close()

    cmd = [
        "wb_command", "-volume-to-surface-mapping",
        laplace_volume_path,
        surf_gifti_path,
        output_path,
        "-trilinear",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"wb_command -volume-to-surface-mapping failed:\n{result.stderr}"
        )

    gii = nib.load(output_path)
    return gii.darrays[0].data.astype(np.float32)


# ── Spin test ─────────────────────────────────────────────────────────────────

def spin_test_gradient(
    gradient_vec: np.ndarray,
    target_vec: np.ndarray,
    unfolded_coords_2d: np.ndarray,
    n_spins: int = 5000,
    method: str = "spearman",
    seed: int = 42,
) -> Tuple[float, float, np.ndarray]:
    """
    Spatially-constrained permutation test for gradient–Laplace correlations.

    Rather than permuting vertex labels randomly (which ignores spatial
    autocorrelation), this test performs rotations in the 2D unfolded
    hippocampal space.  The unfolded space is a flat [0,1]×[0,1] grid,
    so a random phase shift wraps around the flat map boundaries.

    This is the hippocampal analogue of the cortical "spin test" (Alexander-
    Bloch et al. 2018).

    Parameters
    ----------
    gradient_vec : ndarray [n_vertices]
        One gradient component to test.
    target_vec : ndarray [n_vertices]
        Target map (e.g., Laplace AP coordinates, or a t-map).
    unfolded_coords_2d : ndarray [n_vertices × 2]
        (u, v) coordinates in the [0,1]² unfolded hippocampal space.
        Obtained from the vertex coordinates of the unfolded surface.
    n_spins : int
        Number of random phase shifts.
    method : str
        'spearman' or 'pearson'.
    seed : int
        RNG seed.

    Returns
    -------
    r_obs : float   observed correlation
    p_spin : float  spin-test p-value
    r_null : ndarray [n_spins]  null distribution of correlations
    """
    rng = np.random.default_rng(seed)
    corr_fn = stats.spearmanr if method == "spearman" else stats.pearsonr

    mask = (
        np.isfinite(gradient_vec)
        & np.isfinite(target_vec)
        & np.all(np.isfinite(unfolded_coords_2d), axis=1)
    )
    g = gradient_vec[mask]
    t = target_vec[mask]
    uv = unfolded_coords_2d[mask]  # [n × 2]

    r_obs, _ = corr_fn(g, t)

    r_null = np.zeros(n_spins)
    for i in range(n_spins):
        # Random phase shift in [0, 1]² with wrap-around
        shift = rng.uniform(0.05, 0.95, size=2)
        uv_shifted = (uv + shift) % 1.0

        # For each shifted coordinate, find the nearest original vertex
        # (wrap-around phase shift + nearest-neighbour resampling)
        diffs = uv_shifted[:, np.newaxis, :] - uv[np.newaxis, :, :]  # [n × n × 2]
        dists = np.sum(diffs ** 2, axis=-1)  # [n × n]
        nn_idx = np.argmin(dists, axis=1)    # [n]

        g_spun = g[nn_idx]
        r_null[i], _ = corr_fn(g_spun, t)

    p_spin = np.mean(np.abs(r_null) >= np.abs(r_obs))
    return float(r_obs), float(p_spin), r_null


# ── Subfield gradient profiles ────────────────────────────────────────────────

def subfield_gradient_profile(
    gradients: np.ndarray,
    subfield_labels: np.ndarray,
    atlas_label_map: Dict[int, str],
    n_components: int = 3,
) -> pd.DataFrame:
    """
    Compute the mean gradient value within each hippocampal subfield.
    This reveals which subfields occupy the "poles" of each gradient axis.

    Parameters
    ----------
    gradients : ndarray [n_vertices × n_components]
    subfield_labels : ndarray [n_vertices]  integer label per vertex
    atlas_label_map : dict {label_int: label_name}
        E.g., {1: 'Sub', 2: 'CA1', 3: 'CA2', 4: 'CA3', 5: 'CA4', 6: 'DG'}
    n_components : int

    Returns
    -------
    DataFrame with rows = subfields, columns = [subfield, G1, G2, ..., Gn,
                                                G1_std, G2_std, ..., Gn_std]
    """
    rows = []
    for label_int, label_name in atlas_label_map.items():
        mask = (subfield_labels == label_int) & np.isfinite(gradients[:, 0])
        if mask.sum() == 0:
            continue
        row = {"subfield": label_name, "n_vertices": int(mask.sum())}
        for comp in range(n_components):
            row[f"G{comp+1}_mean"] = float(np.nanmean(gradients[mask, comp]))
            row[f"G{comp+1}_std"]  = float(np.nanstd(gradients[mask, comp]))
        rows.append(row)

    return pd.DataFrame(rows)


# ── Cross-atlas reliability ───────────────────────────────────────────────────

def cross_atlas_reliability(
    gradients_dict: Dict[str, np.ndarray],
    n_components: int = 3,
    method: str = "pearson",
    labels_dict: Optional[Dict[str, List[str]]] = None,
) -> pd.DataFrame:
    """
    Compute pairwise gradient similarity across atlases using Pearson r
    (or Spearman rho) between corresponding gradient components.

    Because different atlases parcellate different numbers of subfields
    (bigbrain=8×2=16 nodes, freesurfer=6×2=12 nodes, magdeburg=9×2=18 nodes),
    direct element-wise comparison is invalid.  When ``labels_dict`` is
    provided, only the **common node labels** shared by both atlases are
    compared (e.g. L_Sub, L_CA1, … R_DG, which all three atlases share).
    Without ``labels_dict``, the function falls back to comparing only the
    first ``min(n_a, n_b)`` rows — a positional alignment that is only
    correct if both atlases share identical node ordering, so providing
    ``labels_dict`` is strongly recommended.

    Parameters
    ----------
    gradients_dict : dict {atlas_name: ndarray [n_nodes × n_components]}
    n_components : int
    method : str  'pearson' or 'spearman'
    labels_dict : dict {atlas_name: list[str]} or None
        Node label lists corresponding to each gradient matrix row, e.g.
        ['L_Sub', 'L_CA1', ..., 'R_DG'].  Produced by
        ``build_subfield_covariance`` as its second return value.

    Returns
    -------
    DataFrame with columns [atlas_A, atlas_B, component, r, p, n_common].
    """
    corr_fn = stats.pearsonr if method == "pearson" else stats.spearmanr
    atlas_names = list(gradients_dict.keys())
    rows = []

    for i, a in enumerate(atlas_names):
        for j, b in enumerate(atlas_names):
            if j <= i:
                continue

            ga_full = gradients_dict[a]
            gb_full = gradients_dict[b]

            # ── Align rows by common node labels ─────────────────────────
            if labels_dict is not None:
                la = np.array(labels_dict[a])
                lb = np.array(labels_dict[b])
                common = sorted(set(la) & set(lb))
                if len(common) < 4:
                    warnings.warn(
                        f"[validation] Atlases '{a}' and '{b}' share only "
                        f"{len(common)} node labels — skipping pair."
                    )
                    continue
                idx_a = [np.where(la == lbl)[0][0] for lbl in common]
                idx_b = [np.where(lb == lbl)[0][0] for lbl in common]
                ga_full = ga_full[idx_a]
                gb_full = gb_full[idx_b]
                n_common = len(common)
            else:
                # Fallback: truncate to shorter — positional alignment only
                n_min = min(ga_full.shape[0], gb_full.shape[0])
                if ga_full.shape[0] != gb_full.shape[0]:
                    warnings.warn(
                        f"[validation] Atlases '{a}' ({ga_full.shape[0]} nodes) "
                        f"and '{b}' ({gb_full.shape[0]} nodes) have different "
                        f"sizes.  Pass labels_dict for proper label alignment.  "
                        f"Falling back to first {n_min} rows (positional)."
                    )
                ga_full = ga_full[:n_min]
                gb_full = gb_full[:n_min]
                n_common = n_min

            n_comp_actual = min(n_components, ga_full.shape[1], gb_full.shape[1])
            for comp in range(n_comp_actual):
                ga = ga_full[:, comp]
                gb = gb_full[:, comp]
                mask = np.isfinite(ga) & np.isfinite(gb)
                if mask.sum() < 4:
                    continue
                r, p = corr_fn(ga[mask], gb[mask])
                rows.append({
                    "atlas_A":   a,
                    "atlas_B":   b,
                    "component": f"G{comp+1}",
                    "r":         round(float(r), 4),
                    "p":         round(float(p), 6),
                    "n_common":  int(n_common),
                })

    return pd.DataFrame(rows)
