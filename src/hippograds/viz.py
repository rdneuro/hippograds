"""
hippmtlegrads.viz
=================
Publication-quality figures for the MTLE-HS hippocampal gradient paper.

All figures target Nature Neuroscience / Brain aesthetics:
  * Single-column width : 89 mm  (~3.5 in)
  * Double-column width : 183 mm (~7.2 in)
  * Max height per panel: 60-80 mm
  * Font: Helvetica / Arial, 7 pt body text, 8 pt axis labels
  * Line width: 0.75 pt for axes, 1.0 pt for data lines
  * No chartjunk, no unnecessary gridlines
  * Significance stars: * p<0.05, ** p<0.01, *** p<0.001
  * Colormaps: RdBu_r for diverging, viridis for sequential,
               custom hippocampal subfield palette

Flatmap convention
------------------
The HippUnfold 'unfolded' surface coordinates map the hippocampus onto a
[0,1]² rectangle with the anterior pole at u=0 (left in all flatmap
figures), posterior pole at u=1 (right), proximal (CA fields) at v=0
(top), and distal (subiculum) at v=1 (bottom).  All flatmaps in this
module follow this convention with a standardised axis labelling.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage, stats

# ── Aesthetic constants ───────────────────────────────────────────────────────

NATURE_SINGLE_COL  = 3.50   # inches
NATURE_DOUBLE_COL  = 7.20   # inches
BODY_FONT_SIZE     = 7
LABEL_FONT_SIZE    = 8
TITLE_FONT_SIZE    = 8
LINEWIDTH_AXES     = 0.75
LINEWIDTH_DATA     = 1.0
TICK_SIZE          = 3.0
PAD_INCHES         = 0.02

# Hippocampal gradient colourmap — cyan–white–magenta diverging
_GRADIENT_CMAP = LinearSegmentedColormap.from_list(
    "hipp_gradient",
    ["#2E86AB", "#A8DADC", "#FFFFFF", "#F4A261", "#E63946"],
    N=256,
)

# Subfield colour palette (BigBrain / FreeSurfer / Magdeburg consistent)
SUBFIELD_COLORS = {
    "Sub":   "#4E79A7",
    "CA1":   "#F28E2B",
    "CA2":   "#E15759",
    "CA3":   "#76B7B2",
    "CA4":   "#59A14F",
    "DG":    "#EDC948",
    "ML":    "#B07AA1",
    "HATA":  "#FF9DA7",
    "presubiculum": "#9C755F",
    "parasubiculum": "#BAB0AC",
}

# HS-side colours
HS_L_COLOR = "#D62728"
HS_R_COLOR = "#1F77B4"


def _apply_nature_style(ax: plt.Axes) -> None:
    """Apply Nature-style aesthetic to a single Axes."""
    ax.tick_params(
        axis="both",
        which="both",
        length=TICK_SIZE,
        width=LINEWIDTH_AXES,
        labelsize=BODY_FONT_SIZE,
        pad=2,
    )
    for spine in ax.spines.values():
        spine.set_linewidth(LINEWIDTH_AXES)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _style_colorbar(cb: mpl.colorbar.Colorbar, label: str) -> None:
    cb.set_label(label, fontsize=BODY_FONT_SIZE)
    cb.ax.tick_params(labelsize=BODY_FONT_SIZE, length=TICK_SIZE,
                      width=LINEWIDTH_AXES)
    cb.outline.set_linewidth(LINEWIDTH_AXES)


def _sig_stars(p: float) -> str:
    if p < 0.001:  return "***"
    if p < 0.01:   return "**"
    if p < 0.05:   return "*"
    return "n.s."


def _get_unfolded_coords(surf_gii: nib.gifti.GiftiImage) -> np.ndarray:
    """Extract (u, v) vertex coordinates from an unfolded surface GiftiImage."""
    coords = surf_gii.darrays[0].data  # [n_vertices × 3]; z should be ~0
    return coords[:, :2]  # u, v in mm (HippUnfold uses [0,10] mm range)


# ── Low-level building blocks ────────────────────────────────────────────────

def plot_flatmap(
    metric: np.ndarray,
    surf_unfolded: nib.gifti.GiftiImage,
    ax: plt.Axes,
    cmap=_GRADIENT_CMAP,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    vcenter: Optional[float] = None,
    title: str = "",
    label: str = "",
    subfield_boundaries: Optional[np.ndarray] = None,
    subfield_colors: Optional[Dict] = None,
    markersize: float = 1.5,
    rasterized: bool = True,
) -> ScalarMappable:
    """
    Render a per-vertex metric as a 2D scatter flatmap in the HippUnfold
    unfolded coordinate space.

    The unfolded coordinate system maps anterior→left (u=0), posterior→right
    (u=1), CA fields→top (v=0), subiculum→bottom (v=1).

    Parameters
    ----------
    metric         : ndarray [n_vertices]
    surf_unfolded  : GiftiImage  midthickness in space-unfolded
    ax             : Axes to draw on
    cmap           : colourmap
    vmin/vmax      : colour scale limits (auto if None)
    vcenter        : if provided, uses TwoSlopeNorm (for diverging maps)
    title          : panel title
    label          : colourbar label
    subfield_boundaries : ndarray [n_vertices] integer labels (optional overlay)
    markersize     : scatter dot size
    rasterized     : rasterise scatter for smaller PDF files

    Returns
    -------
    sm : ScalarMappable (for attaching a colourbar externally)
    """
    uv = _get_unfolded_coords(surf_unfolded)  # [n_vertices × 2]
    u, v = uv[:, 0], uv[:, 1]

    # Normalize u,v to [0,1] for consistent axis display
    u_min, u_max = u.min(), u.max()
    v_min, v_max = v.min(), v.max()
    u_norm = (u - u_min) / (u_max - u_min + 1e-8)
    v_norm = (v - v_min) / (v_max - v_min + 1e-8)

    mask = np.isfinite(metric)

    if vmin is None: vmin = float(np.nanpercentile(metric[mask], 2))
    if vmax is None: vmax = float(np.nanpercentile(metric[mask], 98))

    if vcenter is not None:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    else:
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    sc = ax.scatter(
        u_norm[mask], v_norm[mask],
        c=metric[mask],
        cmap=cmap,
        norm=norm,
        s=markersize,
        linewidths=0,
        rasterized=rasterized,
        zorder=2,
    )

    # Flip v-axis so CA fields are at the top
    ax.set_ylim(1.05, -0.05)
    ax.set_xlim(-0.05, 1.05)

    # Axis labels (small, anatomical)
    ax.set_xlabel("← Anterior      Posterior →", fontsize=BODY_FONT_SIZE - 1, labelpad=2)
    ax.set_ylabel("CA ← → Sub", fontsize=BODY_FONT_SIZE - 1, labelpad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=LABEL_FONT_SIZE, pad=3, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_linewidth(LINEWIDTH_AXES)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return sm


def plot_bilateral_flatmap(
    metric_L: np.ndarray,
    metric_R: np.ndarray,
    surf_L: nib.gifti.GiftiImage,
    surf_R: nib.gifti.GiftiImage,
    fig: Optional[plt.Figure] = None,
    gs_row: Optional[gridspec.SubplotSpec] = None,
    cmap=_GRADIENT_CMAP,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    vcenter: Optional[float] = None,
    suptitle: str = "",
    label: str = "",
    shared_scale: bool = True,
) -> Tuple[plt.Figure, List[plt.Axes]]:
    """
    Plot left and right hippocampal flatmaps side by side with a shared
    colourbar.  Optionally draws into a pre-existing GridSpec slot.
    """
    if shared_scale:
        all_data = np.concatenate([
            metric_L[np.isfinite(metric_L)],
            metric_R[np.isfinite(metric_R)],
        ])
        if vmin is None: vmin = float(np.percentile(all_data, 2))
        if vmax is None: vmax = float(np.percentile(all_data, 98))

    if fig is None:
        fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 1.8))

    if gs_row is None:
        outer = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.06],
                                  wspace=0.15)
        ax_L  = fig.add_subplot(outer[0])
        ax_R  = fig.add_subplot(outer[1])
        ax_cb = fig.add_subplot(outer[2])
    else:
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 3, subplot_spec=gs_row, width_ratios=[1, 1, 0.06], wspace=0.15
        )
        ax_L  = fig.add_subplot(inner[0])
        ax_R  = fig.add_subplot(inner[1])
        ax_cb = fig.add_subplot(inner[2])

    sm_L = plot_flatmap(metric_L, surf_L, ax_L, cmap=cmap,
                        vmin=vmin, vmax=vmax, vcenter=vcenter,
                        title="Left hippocampus", label=label)
    sm_R = plot_flatmap(metric_R, surf_R, ax_R, cmap=cmap,
                        vmin=vmin, vmax=vmax, vcenter=vcenter,
                        title="Right hippocampus", label=label)

    if suptitle:
        ax_L.annotate(suptitle, xy=(0, 1.12), xycoords="axes fraction",
                      fontsize=LABEL_FONT_SIZE, fontweight="bold")

    cb = fig.colorbar(sm_L, cax=ax_cb)
    _style_colorbar(cb, label)

    return fig, [ax_L, ax_R, ax_cb]


def plot_covariance_matrix(
    cov_matrix: np.ndarray,
    labels: Optional[List[str]] = None,
    ax: Optional[plt.Axes] = None,
    cmap: str = "RdBu_r",
    title: str = "Structural covariance",
    vabs: Optional[float] = None,
    annot_threshold: Optional[float] = None,
) -> plt.Axes:
    """
    Render a structural covariance matrix as an annotated heatmap.
    Works for both vertex-level (shows no tick labels, uses imshow) and
    subfield-level (shows subfield labels, uses annotated grid).
    """
    import matplotlib.colors as mcolors

    if ax is None:
        _, ax = plt.subplots(figsize=(3, 3))

    n = cov_matrix.shape[0]
    C = cov_matrix.copy()
    C[~np.isfinite(C)] = 0.0

    if vabs is None:
        vabs = float(np.nanpercentile(np.abs(C), 98))
    norm = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)

    im = ax.imshow(C, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    if labels is not None and n <= 24:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right",
                           fontsize=BODY_FONT_SIZE - 1)
        ax.set_yticklabels(labels, fontsize=BODY_FONT_SIZE - 1)

        if annot_threshold is not None:
            for i in range(n):
                for j in range(n):
                    v = C[i, j]
                    if abs(v) >= annot_threshold:
                        tc = "white" if abs(v) > vabs * 0.7 else "black"
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                                fontsize=BODY_FONT_SIZE - 2, color=tc)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    ax.set_title(title, fontsize=LABEL_FONT_SIZE, fontweight="bold", pad=3)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="Fisher z (r)" if vabs < 5 else "Correlation r"
                 ).ax.tick_params(labelsize=BODY_FONT_SIZE)
    _apply_nature_style(ax)
    return ax


def plot_scree(
    lambdas_dict: Dict[str, np.ndarray],
    ax: Optional[plt.Axes] = None,
    n_show: int = 10,
    colors: Optional[Dict[str, str]] = None,
) -> plt.Axes:
    """
    Scree plot of variance explained by each gradient component.

    Parameters
    ----------
    lambdas_dict : {label: ndarray[n_components]}
        E.g., {'Vertex-level': lam_v, 'BigBrain subfields': lam_bb, ...}
    n_show : int  number of components to display
    """
    from .gradients import variance_explained

    if ax is None:
        _, ax = plt.subplots(figsize=(NATURE_SINGLE_COL, 2.2))

    _colors = colors or {
        k: c for k, c in zip(lambdas_dict.keys(),
                              ["#2E86AB", "#E63946", "#59A14F", "#F4A261"])
    }

    for label, lam in lambdas_dict.items():
        ve = variance_explained(lam)[:n_show] * 100
        comps = np.arange(1, len(ve) + 1)
        ax.plot(comps, ve, "o-", color=_colors[label], lw=LINEWIDTH_DATA,
                ms=3, label=label, zorder=3)

    ax.set_xlabel("Gradient component", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel("Variance explained (%)", fontsize=LABEL_FONT_SIZE)
    ax.set_xticks(range(1, n_show + 1))
    ax.legend(fontsize=BODY_FONT_SIZE - 1, frameon=False,
              loc="upper right", handlelength=1.5)
    ax.set_xlim(0.5, n_show + 0.5)
    _apply_nature_style(ax)
    return ax


def plot_laplace_validation(
    gradients: np.ndarray,
    laplace_ap: np.ndarray,
    laplace_pd: Optional[np.ndarray] = None,
    validation_df: Optional[pd.DataFrame] = None,
    n_components: int = 3,
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """
    Scatter plots of G1/G2/G3 vs Laplace AP and PD coordinates,
    with Spearman r and spin-test p annotated.

    Arranges plots in a [n_axes × n_components] grid where n_axes is
    the number of Laplace axes provided (1 if only AP, 2 if AP+PD).
    """
    axes_list = [("AP", laplace_ap, "#2E86AB")]
    if laplace_pd is not None:
        axes_list.append(("PD", laplace_pd, "#E63946"))

    n_axes = len(axes_list)
    if fig is None:
        fig = plt.figure(figsize=(NATURE_DOUBLE_COL,
                                   1.8 * n_axes + 0.4))

    gs = gridspec.GridSpec(n_axes, n_components, figure=fig,
                           hspace=0.55, wspace=0.35)

    for row, (ax_name, lap, col) in enumerate(axes_list):
        mask_lap = np.isfinite(lap) & (lap > 0)
        for comp in range(n_components):
            ax = fig.add_subplot(gs[row, comp])
            mask = mask_lap & np.isfinite(gradients[:, comp])
            g = gradients[mask, comp]
            l = lap[mask]

            # Hexbin density plot (avoids overplotting at n≈7000 vertices)
            hb = ax.hexbin(l, g, gridsize=30, cmap="Blues",
                           linewidths=0, bins="log", mincnt=1)

            # Regression line
            m, b = np.polyfit(l, g, 1)
            x_line = np.linspace(l.min(), l.max(), 100)
            ax.plot(x_line, m * x_line + b, color=col, lw=LINEWIDTH_DATA,
                    zorder=4)

            # Annotation
            r, _ = stats.spearmanr(g, l)
            annot = f"ρ = {r:.3f}"
            if validation_df is not None:
                row_q = validation_df[
                    (validation_df["gradient_component"] == f"G{comp+1}")
                    & (validation_df["laplace_axis"] == ax_name)
                ]
                if len(row_q) > 0:
                    p_spin = row_q.iloc[0].get("p_permutation", np.nan)
                    annot += f"\n{_sig_stars(p_spin)}"

            ax.text(0.95, 0.95, annot, transform=ax.transAxes,
                    ha="right", va="top", fontsize=BODY_FONT_SIZE - 1,
                    color=col, fontweight="bold")

            ax.set_xlabel(f"Laplace {ax_name}", fontsize=BODY_FONT_SIZE)
            ax.set_ylabel(f"G{comp+1} value", fontsize=BODY_FONT_SIZE)
            ax.set_title(f"G{comp+1} vs {ax_name}", fontsize=LABEL_FONT_SIZE,
                         fontweight="bold", pad=3)
            _apply_nature_style(ax)

    fig.suptitle("Gradient–Laplace coordinate validation",
                 fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=1.01)
    return fig


def plot_group_comparison_flatmap(
    t_map: np.ndarray,
    surf_unfolded: nib.gifti.GiftiImage,
    sig_mask: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Ipsilateral – Contralateral",
    vabs: Optional[float] = None,
) -> plt.Axes:
    """
    Flatmap of a t-map (or Cohen's d map) with optional significance
    contour overlay.  Significant vertices are shown at full opacity;
    non-significant vertices are desaturated.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(3, 1.6))

    if vabs is None:
        vabs = float(np.nanpercentile(np.abs(t_map), 98))

    uv = _get_unfolded_coords(surf_unfolded)
    u, v = uv[:, 0], uv[:, 1]
    u_norm = (u - u.min()) / (u.max() - u.min() + 1e-8)
    v_norm = (v - v.min()) / (v.max() - v.min() + 1e-8)

    mask = np.isfinite(t_map)

    # Plot non-significant vertices in grey first
    if sig_mask is not None:
        non_sig = mask & ~sig_mask
        ax.scatter(u_norm[non_sig], v_norm[non_sig],
                   c=t_map[non_sig], cmap="RdBu_r",
                   vmin=-vabs, vmax=vabs, s=1.2, linewidths=0,
                   alpha=0.3, rasterized=True, zorder=2)
        sig_pts = mask & sig_mask
        sc = ax.scatter(u_norm[sig_pts], v_norm[sig_pts],
                        c=t_map[sig_pts], cmap="RdBu_r",
                        vmin=-vabs, vmax=vabs, s=1.8, linewidths=0,
                        rasterized=True, zorder=3)
    else:
        sc = ax.scatter(u_norm[mask], v_norm[mask],
                        c=t_map[mask], cmap="RdBu_r",
                        vmin=-vabs, vmax=vabs, s=1.5, linewidths=0,
                        rasterized=True, zorder=2)

    ax.set_ylim(1.05, -0.05)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=LABEL_FONT_SIZE, fontweight="bold", pad=3)
    ax.set_xlabel("← A  P →", fontsize=BODY_FONT_SIZE - 1)

    norm = mpl.colors.TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
    sm = ScalarMappable(norm=norm, cmap="RdBu_r")
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
    _style_colorbar(cb, "t-value")
    _apply_nature_style(ax)
    return ax


def plot_subfield_profiles(
    profile_df: pd.DataFrame,
    n_components: int = 3,
    ax: Optional[plt.Axes] = None,
    atlas: str = "BigBrain",
    hemi: str = "L",
) -> plt.Axes:
    """
    Grouped bar chart of mean gradient value per subfield for each
    gradient component.  Error bars show ±1 SD.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(NATURE_SINGLE_COL, 2.5))

    subfields = profile_df["subfield"].tolist()
    n_subs = len(subfields)
    x = np.arange(n_subs)
    width = 0.25
    colors_comp = ["#2E86AB", "#E63946", "#59A14F"]

    for ci in range(n_components):
        means = profile_df[f"G{ci+1}_mean"].values
        stds  = profile_df[f"G{ci+1}_std"].values
        offset = (ci - 1) * width
        bars = ax.bar(x + offset, means, width,
                      color=colors_comp[ci], alpha=0.85, label=f"G{ci+1}",
                      zorder=3)
        ax.errorbar(x + offset, means, yerr=stds, fmt="none",
                    color="black", lw=LINEWIDTH_AXES, capsize=2, zorder=4)

    ax.axhline(0, color="black", lw=LINEWIDTH_AXES, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(subfields, rotation=35, ha="right",
                       fontsize=BODY_FONT_SIZE)
    ax.set_ylabel("Mean gradient value", fontsize=LABEL_FONT_SIZE)
    ax.set_title(f"Subfield gradient profiles ({atlas}, {hemi})",
                 fontsize=LABEL_FONT_SIZE, fontweight="bold", pad=3)
    ax.legend(fontsize=BODY_FONT_SIZE - 1, frameon=False,
              ncol=n_components, loc="upper right", handlelength=1)
    _apply_nature_style(ax)
    return ax


def plot_duration_scatter(
    gradient_scores: np.ndarray,
    duration: np.ndarray,
    results_df: pd.DataFrame,
    component: int = 0,
    hs_side: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Scatter plot of individual gradient scores vs epilepsy duration with
    regression line, 95% CI band, and Spearman ρ annotation.
    HS-L and HS-R patients are shown in different colours if hs_side is provided.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(NATURE_SINGLE_COL, 2.5))

    x = duration
    y = gradient_scores[:, component]
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if hs_side is not None:
        s = hs_side[mask]
        for side, col, mk in [("L", HS_L_COLOR, "o"), ("R", HS_R_COLOR, "s")]:
            m = s == side
            ax.scatter(x[m], y[m], c=col, marker=mk, s=14,
                       linewidths=0.3, edgecolors="white",
                       alpha=0.8, label=f"HS-{side}", zorder=3)
        ax.legend(fontsize=BODY_FONT_SIZE - 1, frameon=False,
                  handlelength=0.8, markerscale=0.9)
    else:
        ax.scatter(x, y, c="#444444", s=14, linewidths=0,
                   alpha=0.7, zorder=3)

    # Regression line + 95% CI
    from scipy.stats import t as t_dist
    n = len(x)
    m, b = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 200)
    y_line = m * x_line + b

    # Prediction SE
    x_mean = x.mean()
    SSx = np.sum((x - x_mean) ** 2)
    y_hat = m * x + b
    mse = np.sum((y - y_hat) ** 2) / (n - 2)
    se_line = np.sqrt(mse * (1/n + (x_line - x_mean)**2 / SSx))
    t_crit = t_dist.ppf(0.975, df=n - 2)

    ax.plot(x_line, y_line, color="#333333", lw=LINEWIDTH_DATA, zorder=4)
    ax.fill_between(x_line,
                    y_line - t_crit * se_line,
                    y_line + t_crit * se_line,
                    alpha=0.12, color="#333333", zorder=2)

    # Annotation from results_df
    row = results_df[results_df["feature"].str.contains(f"G{component+1}|feature_{component+1}")]
    if len(row) > 0:
        rho = row.iloc[0]["rho"]
        p   = row.iloc[0]["p_fdr"]
        stars = _sig_stars(p)
        ax.text(0.95, 0.95,
                f"ρ = {rho:.3f}  {stars}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=BODY_FONT_SIZE, fontweight="bold",
                color="#333333")

    ax.set_xlabel("Epilepsy duration (years)", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel(f"G{component+1} score (ipsi)", fontsize=LABEL_FONT_SIZE)
    ax.set_title(f"G{component+1} vs disease duration",
                 fontsize=LABEL_FONT_SIZE, fontweight="bold", pad=3)
    _apply_nature_style(ax)
    return ax


def plot_cross_atlas_reliability(
    reliability_df: pd.DataFrame,
    n_components: int = 3,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Heatmap of pairwise atlas reliability (Pearson r between corresponding
    gradient components) for BigBrain, FreeSurfer, and Magdeburg.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(NATURE_SINGLE_COL, 2.5))

    atlases = sorted(set(reliability_df["atlas_A"]) | set(reliability_df["atlas_B"]))
    n_at = len(atlases)
    at_idx = {a: i for i, a in enumerate(atlases)}

    colors_comp = ["#2E86AB", "#E63946", "#59A14F"]
    comp_offset = np.linspace(-0.25, 0.25, n_components)

    for ci, comp in enumerate([f"G{i+1}" for i in range(n_components)]):
        sub = reliability_df[reliability_df["component"] == comp]
        xs, ys, rs = [], [], []
        for _, row in sub.iterrows():
            xa = at_idx[row["atlas_A"]]
            xb = at_idx[row["atlas_B"]]
            xs.append((xa + xb) / 2 + comp_offset[ci])
            ys.append(row["r"])
        ax.plot(xs, ys, "o-", color=colors_comp[ci], ms=4,
                lw=LINEWIDTH_DATA, label=comp, zorder=3)

    # Atlas pair labels
    pairs = [(a, b) for i, a in enumerate(atlases)
             for b in atlases[i+1:]]
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels(
        [f"{a[:2]}\nvs\n{b[:2]}" for a, b in pairs],
        fontsize=BODY_FONT_SIZE - 1,
    )
    ax.set_ylabel("Pearson r", fontsize=LABEL_FONT_SIZE)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.9, ls="--", color="grey", lw=LINEWIDTH_AXES, alpha=0.5,
               label="r=0.9")
    ax.legend(fontsize=BODY_FONT_SIZE - 1, frameon=False,
              ncol=n_components + 1, loc="lower right")
    ax.set_title("Cross-atlas gradient reliability",
                 fontsize=LABEL_FONT_SIZE, fontweight="bold", pad=3)
    _apply_nature_style(ax)
    return ax


def plot_asymmetry_bilateral(
    li_L: np.ndarray,
    li_R: np.ndarray,
    surf_L: nib.gifti.GiftiImage,
    surf_R: nib.gifti.GiftiImage,
    component: int = 0,
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """
    Bilateral asymmetry flatmap: LI for the left hippocampus (HS-L group)
    next to LI for the right hippocampus (HS-R group, flipped).
    """
    if fig is None:
        fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 2.0))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.06],
                           wspace=0.12)
    ax_L  = fig.add_subplot(gs[0])
    ax_R  = fig.add_subplot(gs[1])
    ax_cb = fig.add_subplot(gs[2])

    vabs = float(np.nanpercentile(
        np.abs(np.concatenate([li_L, li_R])), 98
    ))

    sm_L = plot_flatmap(
        li_L, surf_L, ax_L, cmap="RdBu_r",
        vmin=-vabs, vmax=vabs, vcenter=0,
        title=f"HS-L group  G{component+1} LI",
        label="Lateralisation index",
    )
    sm_R = plot_flatmap(
        li_R, surf_R, ax_R, cmap="RdBu_r",
        vmin=-vabs, vmax=vabs, vcenter=0,
        title=f"HS-R group  G{component+1} LI",
        label="Lateralisation index",
    )

    cb = fig.colorbar(sm_L, cax=ax_cb)
    _style_colorbar(cb, "LI (contra – ipsi)")
    return fig


# ── Composite paper figures ──────────────────────────────────────────────────

def make_figure1_overview(
    manifest_df: pd.DataFrame,
    demographics_df: pd.DataFrame,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Figure 1 — Study overview
    ─────────────────────────
    Panel A : Pipeline schematic (text-based diagram)
    Panel B : Subject demographics bar chart (HS-L vs HS-R counts)
    Panel C : Age distribution violin plot by HS side
    Panel D : Duration distribution by HS side
    """
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 4.5))
    gs_outer = gridspec.GridSpec(2, 2, figure=fig,
                                 hspace=0.55, wspace=0.40,
                                 left=0.12, right=0.97,
                                 top=0.93, bottom=0.12)

    # ── Panel A: Pipeline schematic ──────────────────────────────────────────
    ax_A = fig.add_subplot(gs_outer[0, 0])
    ax_A.set_xlim(0, 10); ax_A.set_ylim(0, 10)
    ax_A.set_xticks([]); ax_A.set_yticks([])
    for spine in ax_A.spines.values():
        spine.set_visible(False)

    pipeline_steps = [
        ("T1w MRI\n(1.5T, n=125)", 1.0, 8.5, "#AED6F1"),
        ("HippUnfold\nunfolding", 3.5, 8.5, "#A9DFBF"),
        ("Thickness\nmatrix", 6.5, 8.5, "#FAD7A0"),
        ("Structural\ncovariance", 1.0, 5.5, "#D2B4DE"),
        ("Diffusion\nmap (G1-G5)", 3.5, 5.5, "#FADBD8"),
        ("Clinical\ncorrelations", 6.5, 5.5, "#D5DBDB"),
        ("Laplace\nvalidation", 4.5, 2.5, "#A3E4D7"),
    ]

    box_w, box_h = 2.2, 1.6
    for txt, x, y, col in pipeline_steps:
        rect = mpatches.FancyBboxPatch(
            (x - box_w/2, y - box_h/2), box_w, box_h,
            boxstyle="round,pad=0.15",
            facecolor=col, edgecolor="#888888",
            linewidth=0.6, zorder=2,
        )
        ax_A.add_patch(rect)
        ax_A.text(x, y, txt, ha="center", va="center",
                  fontsize=BODY_FONT_SIZE - 1, zorder=3)

    # Arrows
    arrow_pairs = [
        (2.1, 8.5, 2.4, 8.5), (5.0, 8.5, 5.3, 8.5),   # top row
        (1.0, 7.7, 1.0, 6.3), (3.5, 7.7, 3.5, 6.3),   # down from T1 & HippUnfold
        (6.5, 7.7, 6.5, 6.3), (2.1, 5.5, 2.4, 5.5),   # thickness→cov
        (5.0, 5.5, 5.3, 5.5), (3.5, 4.7, 4.0, 3.3),   # gradients→validation
    ]
    for x1, y1, x2, y2 in arrow_pairs:
        ax_A.annotate("", xy=(x2, y2), xytext=(x1, y1),
                      arrowprops=dict(arrowstyle="-|>", color="#555555",
                                      lw=0.7, mutation_scale=8))
    ax_A.set_title("A  Analysis pipeline",
                   fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)

    # ── Panel B: HS side bar ──────────────────────────────────────────────────
    ax_B = fig.add_subplot(gs_outer[0, 1])
    if "hs_side" in demographics_df.columns:
        counts = demographics_df["hs_side"].value_counts()
        sides = [s for s in ["L", "R"] if s in counts.index]
        bars = ax_B.bar(sides,
                        [counts.get(s, 0) for s in sides],
                        color=[HS_L_COLOR, HS_R_COLOR],
                        width=0.5, edgecolor="white", linewidth=0.5,
                        zorder=3)
        for bar in bars:
            ax_B.text(bar.get_x() + bar.get_width() / 2,
                      bar.get_height() + 1,
                      str(int(bar.get_height())),
                      ha="center", va="bottom",
                      fontsize=BODY_FONT_SIZE, fontweight="bold")
        ax_B.set_xticklabels([f"HS-{s}" for s in sides])
        ax_B.set_ylabel("Number of patients", fontsize=LABEL_FONT_SIZE)
    ax_B.set_title("B  HS lateralisation",
                   fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)
    _apply_nature_style(ax_B)

    # ── Panel C: Age distribution ─────────────────────────────────────────────
    ax_C = fig.add_subplot(gs_outer[1, 0])
    if "age" in demographics_df.columns and "hs_side" in demographics_df.columns:
        for side, col in [("L", HS_L_COLOR), ("R", HS_R_COLOR)]:
            d = demographics_df[demographics_df["hs_side"] == side]["age"].dropna()
            if len(d) > 0:
                vp = ax_C.violinplot(d, positions=[0 if side == "L" else 1],
                                     widths=0.5, showmedians=True)
                for key in ["bodies"]:
                    for pc in vp[key]:
                        pc.set_facecolor(col)
                        pc.set_alpha(0.6)
                vp["cmedians"].set_color("black")
                vp["cmedians"].set_linewidth(LINEWIDTH_DATA)
                vp["cmins"].set_linewidth(LINEWIDTH_AXES)
                vp["cmaxes"].set_linewidth(LINEWIDTH_AXES)
                vp["cbars"].set_linewidth(LINEWIDTH_AXES)
    ax_C.set_xticks([0, 1])
    ax_C.set_xticklabels(["HS-L", "HS-R"])
    ax_C.set_ylabel("Age at MRI (years)", fontsize=LABEL_FONT_SIZE)
    ax_C.set_title("C  Age distribution",
                   fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)
    _apply_nature_style(ax_C)

    # ── Panel D: Duration distribution ───────────────────────────────────────
    ax_D = fig.add_subplot(gs_outer[1, 1])
    if "duration" in demographics_df.columns and "hs_side" in demographics_df.columns:
        for side, col in [("L", HS_L_COLOR), ("R", HS_R_COLOR)]:
            d = demographics_df[demographics_df["hs_side"] == side]["duration"].dropna()
            if len(d) > 0:
                ax_D.hist(d, bins=12, color=col, alpha=0.6,
                          edgecolor="white", linewidth=0.3,
                          label=f"HS-{side}", zorder=3)
    ax_D.set_xlabel("Epilepsy duration (years)", fontsize=LABEL_FONT_SIZE)
    ax_D.set_ylabel("Count", fontsize=LABEL_FONT_SIZE)
    ax_D.legend(fontsize=BODY_FONT_SIZE - 1, frameon=False)
    ax_D.set_title("D  Epilepsy duration",
                   fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)
    _apply_nature_style(ax_D)

    fig.suptitle(
        "Hippocampal gradient analysis in MTLE-HS (n=125)",
        fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=0.98,
    )

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                    facecolor="white", format=Path(output_path).suffix.lstrip("."))
    return fig


def make_figure2_covariance(
    cov_vertex_L: np.ndarray,
    cov_vertex_R: np.ndarray,
    cov_subfield_dict: Dict[str, Tuple[np.ndarray, List[str]]],
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Figure 2 — Structural covariance matrices
    ──────────────────────────────────────────
    Row 1: Vertex-level covariance (L, R) — shown as images
    Row 2: Subfield covariance BigBrain, FreeSurfer, Magdeburg (annotated)
    """
    n_atlases = len(cov_subfield_dict)
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 5.0))
    gs = gridspec.GridSpec(2, max(n_atlases, 2), figure=fig,
                           hspace=0.50, wspace=0.35,
                           left=0.08, right=0.97, top=0.91, bottom=0.08)

    # Row 0: vertex-level
    ax_vL = fig.add_subplot(gs[0, 0])
    ax_vR = fig.add_subplot(gs[0, 1])
    plot_covariance_matrix(cov_vertex_L, ax=ax_vL,
                           title="A  Vertex covariance (L hemi)")
    plot_covariance_matrix(cov_vertex_R, ax=ax_vR,
                           title="B  Vertex covariance (R hemi)")

    # Row 1: subfield-level per atlas
    panel_letters = ["C", "D", "E"]
    for col_i, (atlas, (cov_sf, node_labels)) in enumerate(cov_subfield_dict.items()):
        ax = fig.add_subplot(gs[1, col_i])
        short_labels = [l.split("_", 1)[-1] if "_" in l else l for l in node_labels]
        plot_covariance_matrix(cov_sf, labels=short_labels, ax=ax,
                               title=f"{panel_letters[col_i]}  {atlas.capitalize()} subfields",
                               annot_threshold=0.3)

    fig.suptitle("Hippocampal structural covariance matrices",
                 fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=0.97)

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                    facecolor="white", format=Path(output_path).suffix.lstrip("."))
    return fig


def make_figure3_gradients(
    gradients_vertex_L: np.ndarray,
    gradients_vertex_R: np.ndarray,
    surf_unfolded_L: nib.gifti.GiftiImage,
    surf_unfolded_R: nib.gifti.GiftiImage,
    lambdas_dict: Dict[str, np.ndarray],
    n_components: int = 3,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Figure 3 — Hippocampal gradient maps
    ─────────────────────────────────────
    Grid of flatmaps: rows = components G1–G3, cols = L hemi / R hemi / scree.
    """
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 1.8 * n_components + 0.8))
    n_cols = 3  # L flat, R flat, scree (last row only, others span)
    gs = gridspec.GridSpec(n_components, n_cols, figure=fig,
                           hspace=0.50, wspace=0.30,
                           left=0.08, right=0.97, top=0.93, bottom=0.08)

    panel_letters = list("ABCDEFGHI")
    for ci in range(n_components):
        # L flatmap
        ax_L = fig.add_subplot(gs[ci, 0])
        g_L = gradients_vertex_L[:, ci]
        vabs = float(np.nanpercentile(np.abs(g_L), 98))
        plot_flatmap(g_L, surf_unfolded_L, ax_L,
                     vmin=-vabs, vmax=vabs, vcenter=0.0,
                     title=f"{panel_letters[ci*2]}  G{ci+1}  Left",
                     label=f"G{ci+1}")

        # R flatmap
        ax_R = fig.add_subplot(gs[ci, 1])
        g_R = gradients_vertex_R[:, ci]
        vabs = float(np.nanpercentile(np.abs(g_R), 98))
        sm_R = plot_flatmap(g_R, surf_unfolded_R, ax_R,
                            vmin=-vabs, vmax=vabs, vcenter=0.0,
                            title=f"{panel_letters[ci*2+1]}  G{ci+1}  Right",
                            label=f"G{ci+1}")

    # Scree plot in last column, spanning all rows
    ax_scree = fig.add_subplot(gs[:, 2])
    plot_scree(lambdas_dict, ax=ax_scree, n_show=8)
    ax_scree.set_title(f"{panel_letters[n_components*2]}  Variance explained",
                       fontsize=LABEL_FONT_SIZE, fontweight="bold",
                       loc="left", pad=4)

    fig.suptitle("Hippocampal structural covariance gradients",
                 fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=0.98)

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                    facecolor="white", format=Path(output_path).suffix.lstrip("."))
    return fig


def make_figure4_validation(
    gradients_L: np.ndarray,
    laplace_ap_L: np.ndarray,
    laplace_pd_L: np.ndarray,
    validation_df: pd.DataFrame,
    profile_df_dict: Dict[str, pd.DataFrame],
    n_components: int = 3,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Figure 4 — Gradient validation
    ───────────────────────────────
    Row 1: Laplace AP scatter (G1, G2, G3)
    Row 2: Laplace PD scatter (G1, G2, G3)
    Row 3: Subfield profiles for one atlas per panel (BigBrain, FS, Mag)
    """
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 7.0))
    gs = gridspec.GridSpec(3, n_components, figure=fig,
                           hspace=0.60, wspace=0.38,
                           left=0.10, right=0.97, top=0.94, bottom=0.07)

    # Rows 0 + 1: Laplace validation
    laplace_fig = plot_laplace_validation(
        gradients_L, laplace_ap_L, laplace_pd_L,
        validation_df, n_components=n_components, fig=fig,
    )

    # Row 2: Subfield profiles
    atlases = list(profile_df_dict.keys())[:n_components]
    panel_letters = ["G", "H", "I"]
    for ci, atlas in enumerate(atlases):
        ax = fig.add_subplot(gs[2, ci])
        plot_subfield_profiles(
            profile_df_dict[atlas], n_components=n_components,
            ax=ax, atlas=atlas.capitalize(), hemi="L",
        )
        ax.set_title(f"{panel_letters[ci]}  {atlas.capitalize()} subfield profiles",
                     fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)

    fig.suptitle("Gradient validation against Laplace hippocampal coordinates",
                 fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=0.98)

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                    facecolor="white", format=Path(output_path).suffix.lstrip("."))
    return fig


def make_figure5_group_comparison(
    t_maps: Dict[str, np.ndarray],
    surf_unfolded: nib.gifti.GiftiImage,
    sig_masks: Dict[str, np.ndarray],
    stats_df: pd.DataFrame,
    n_components: int = 3,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Figure 5 — Ipsilateral vs contralateral group comparison
    ──────────────────────────────────────────────────────────
    Row 1: t-maps for G1, G2, G3 (flatmaps, ipsi − contra)
    Row 2: Forest plot of mean differences with 95% CI and effect sizes
    """
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 4.0))
    gs = gridspec.GridSpec(2, n_components, figure=fig,
                           hspace=0.55, wspace=0.32,
                           left=0.10, right=0.97, top=0.93, bottom=0.10)

    panel_letters = list("ABCDEF")
    for ci in range(n_components):
        key = f"G{ci+1}"
        if key in t_maps:
            ax_tm = fig.add_subplot(gs[0, ci])
            sig_m = sig_masks.get(key, None)
            plot_group_comparison_flatmap(
                t_maps[key], surf_unfolded, sig_mask=sig_m,
                ax=ax_tm, title=f"{panel_letters[ci]}  G{ci+1}  ipsi – contra",
            )

    # Forest plot (row 1)
    ax_forest = fig.add_subplot(gs[1, :])
    _plot_forest_row(stats_df, ax_forest,
                     title="D  Mean ipsi − contra differences with 95% CI")

    fig.suptitle("Ipsilateral hippocampal gradient disruption in MTLE-HS",
                 fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=0.98)

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                    facecolor="white", format=Path(output_path).suffix.lstrip("."))
    return fig


def make_figure6_hs_side(
    gradients_hs_l: np.ndarray,
    gradients_hs_r: np.ndarray,
    surf_unfolded: nib.gifti.GiftiImage,
    hs_side_df: pd.DataFrame,
    n_components: int = 3,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Figure 6 — HS-Left vs HS-Right subgroup comparison
    ────────────────────────────────────────────────────
    Row 1: Gradient flatmaps for HS-L mean ipsilateral gradients
    Row 2: Gradient flatmaps for HS-R mean ipsilateral gradients
    Row 3: Box/violin plots of per-component scores by side
    """
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 5.5))
    gs = gridspec.GridSpec(3, n_components, figure=fig,
                           hspace=0.55, wspace=0.32,
                           left=0.10, right=0.97, top=0.93, bottom=0.08)

    panel_letters = list("ABCDEFGHI")
    for ci in range(n_components):
        # HS-L mean gradient flatmap
        ax_L = fig.add_subplot(gs[0, ci])
        g_mean_L = np.nanmean(gradients_hs_l[:, :, ci], axis=0)
        vabs = float(np.nanpercentile(np.abs(g_mean_L), 98))
        plot_flatmap(g_mean_L, surf_unfolded, ax_L,
                     vmin=-vabs, vmax=vabs, vcenter=0,
                     title=f"{panel_letters[ci]}  G{ci+1}  HS-L (ipsi)")

        # HS-R mean gradient flatmap
        ax_R = fig.add_subplot(gs[1, ci])
        g_mean_R = np.nanmean(gradients_hs_r[:, :, ci], axis=0)
        vabs = float(np.nanpercentile(np.abs(g_mean_R), 98))
        plot_flatmap(g_mean_R, surf_unfolded, ax_R,
                     vmin=-vabs, vmax=vabs, vcenter=0,
                     title=f"{panel_letters[n_components + ci]}  G{ci+1}  HS-R (ipsi)")

        # Violin per side
        ax_v = fig.add_subplot(gs[2, ci])
        _plot_side_violin(ax_v, hs_side_df, component=ci,
                          title=f"{panel_letters[2*n_components + ci]}  G{ci+1} score")

    fig.suptitle("HS-Left vs HS-Right hippocampal gradient comparison",
                 fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=0.98)

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                    facecolor="white", format=Path(output_path).suffix.lstrip("."))
    return fig


def make_figure7_duration(
    gradient_scores_ipsi: np.ndarray,
    duration: np.ndarray,
    duration_df: pd.DataFrame,
    hs_side: np.ndarray,
    n_components: int = 3,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Figure 7 — Epilepsy duration correlations
    ──────────────────────────────────────────
    Row 1: Scatter plots G1, G2, G3 vs duration
    Row 2: Summary bar plot of Spearman ρ (FDR-corrected) for all components
    """
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 4.0))
    gs = gridspec.GridSpec(2, n_components, figure=fig,
                           hspace=0.55, wspace=0.38,
                           left=0.10, right=0.97, top=0.93, bottom=0.10)

    panel_letters = list("ABCDEF")
    for ci in range(n_components):
        ax = fig.add_subplot(gs[0, ci])
        ax.set_title(f"{panel_letters[ci]}  G{ci+1}",
                     fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)
        plot_duration_scatter(gradient_scores_ipsi, duration,
                              duration_df, component=ci,
                              hs_side=hs_side, ax=ax)

    # Summary Spearman bar chart
    ax_bar = fig.add_subplot(gs[1, :])
    comps = duration_df["feature"].tolist()[:n_components * 2]
    rhos  = duration_df["rho"].values[:n_components * 2]
    pfdrs = duration_df["p_fdr"].values[:n_components * 2]
    colors_bar = [
        "#2E86AB" if p < 0.05 else "#AAAAAA" for p in pfdrs
    ]
    x_pos = np.arange(len(comps))
    ax_bar.bar(x_pos, rhos, color=colors_bar, width=0.6,
               edgecolor="white", linewidth=0.4, zorder=3)
    ax_bar.axhline(0, color="black", lw=LINEWIDTH_AXES)
    for xi, (rho, p) in enumerate(zip(rhos, pfdrs)):
        if p < 0.05:
            y_pos = rho + 0.02 * np.sign(rho)
            ax_bar.text(xi, y_pos, _sig_stars(p),
                        ha="center", va="bottom", fontsize=BODY_FONT_SIZE,
                        color="#333333")
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(comps, rotation=30, ha="right",
                           fontsize=BODY_FONT_SIZE)
    ax_bar.set_ylabel("Spearman ρ", fontsize=LABEL_FONT_SIZE)
    ax_bar.set_title("D  Duration correlations (FDR-corrected)",
                     fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)
    _apply_nature_style(ax_bar)

    fig.suptitle("Hippocampal gradient disruption scales with epilepsy duration",
                 fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=0.98)

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                    facecolor="white", format=Path(output_path).suffix.lstrip("."))
    return fig


def make_figure8_atlas_robustness(
    gradients_atlas_dict: Dict[str, np.ndarray],
    reliability_df: pd.DataFrame,
    profile_dict: Dict[str, pd.DataFrame],
    surf_unfolded: nib.gifti.GiftiImage,
    n_components: int = 3,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Figure 8 — Cross-atlas gradient robustness
    ───────────────────────────────────────────
    Row 1: G1 flatmaps for each atlas (BigBrain, FreeSurfer, Magdeburg)
    Row 2: Cross-atlas reliability scatter / panel
    Row 3: Subfield profile overlay comparison
    """
    atlases = list(gradients_atlas_dict.keys())
    n_at = len(atlases)
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 5.5))
    gs = gridspec.GridSpec(3, max(n_at, 3), figure=fig,
                           hspace=0.60, wspace=0.35,
                           left=0.08, right=0.97, top=0.93, bottom=0.08)

    # Row 0: G1 flatmaps
    panel_letters = list("ABCDEFGHI")
    for ai, atlas in enumerate(atlases):
        ax = fig.add_subplot(gs[0, ai])
        g1 = gradients_atlas_dict[atlas][:, 0]
        vabs = float(np.nanpercentile(np.abs(g1), 98))
        plot_flatmap(g1, surf_unfolded, ax,
                     vmin=-vabs, vmax=vabs, vcenter=0,
                     title=f"{panel_letters[ai]}  G1  {atlas.capitalize()}")

    # Row 1: reliability
    ax_rel = fig.add_subplot(gs[1, :])
    plot_cross_atlas_reliability(reliability_df,
                                 n_components=n_components, ax=ax_rel)
    ax_rel.set_title(f"{panel_letters[n_at]}  Cross-atlas reliability",
                     fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)

    # Row 2: subfield profile overlay (G1 only, all atlases)
    ax_prof = fig.add_subplot(gs[2, :])
    _plot_profile_overlay(ax_prof, profile_dict, component=0)
    ax_prof.set_title(f"{panel_letters[n_at + 1]}  G1 subfield profiles — atlas comparison",
                      fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)

    fig.suptitle("Gradient robustness across hippocampal subfield atlases",
                 fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=0.98)

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                    facecolor="white", format=Path(output_path).suffix.lstrip("."))
    return fig


# ── Private helpers ──────────────────────────────────────────────────────────

def _plot_forest_row(df: pd.DataFrame, ax: plt.Axes, title: str = "") -> None:
    """Horizontal forest plot of effect sizes with CI bars."""
    features = df["feature"].tolist()
    means    = df["mean_diff"].values if "mean_diff" in df else df["rho"].values
    ci_lo    = df["CI_lower"].values
    ci_hi    = df["CI_upper"].values
    pfdrs    = df.get("p_fdr", pd.Series(np.ones(len(df)))).values

    y = np.arange(len(features))
    colors_bar = [("#2E86AB" if p < 0.05 else "#AAAAAA") for p in pfdrs]

    for yi, (m, lo, hi, col) in enumerate(zip(means, ci_lo, ci_hi, colors_bar)):
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.0, solid_capstyle="butt")
        ax.plot(m, yi, "o", color=col, ms=5, zorder=4)

    ax.axvline(0, color="black", lw=LINEWIDTH_AXES, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(features, fontsize=BODY_FONT_SIZE)
    ax.set_xlabel("Mean difference (ipsi – contra)", fontsize=LABEL_FONT_SIZE)
    ax.set_title(title, fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4)
    _apply_nature_style(ax)


def _plot_side_violin(ax: plt.Axes, df: pd.DataFrame,
                      component: int = 0, title: str = "") -> None:
    """Violin plot comparing HS-L vs HS-R scores for one component."""
    col = f"G{component+1}_score"
    if col not in df.columns:
        col = df.columns[2 + component] if len(df.columns) > 2 + component else df.columns[-1]

    for xi, (side, col_c) in enumerate([("L", HS_L_COLOR), ("R", HS_R_COLOR)]):
        d = df[df["hs_side"] == side][col].dropna().values
        if len(d) < 2:
            continue
        vp = ax.violinplot(d, positions=[xi], widths=0.5, showmedians=True)
        for pc in vp["bodies"]:
            pc.set_facecolor(col_c); pc.set_alpha(0.65)
        vp["cmedians"].set_color("black"); vp["cmedians"].set_lw(LINEWIDTH_DATA)
        vp["cbars"].set_lw(LINEWIDTH_AXES)
        vp["cmins"].set_lw(LINEWIDTH_AXES)
        vp["cmaxes"].set_lw(LINEWIDTH_AXES)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["HS-L", "HS-R"])
    ax.set_ylabel(f"G{component+1} score", fontsize=BODY_FONT_SIZE)
    ax.set_title(title, fontsize=LABEL_FONT_SIZE, fontweight="bold", pad=3)
    _apply_nature_style(ax)


def _plot_profile_overlay(ax: plt.Axes, profile_dict: Dict[str, pd.DataFrame],
                          component: int = 0) -> None:
    """Overlay G1 subfield profiles for all atlases on the same axes."""
    atlas_colors = {"bigbrain": "#2E86AB", "freesurfer": "#E63946",
                    "magdeburg": "#59A14F"}
    atlas_markers = {"bigbrain": "o", "freesurfer": "s", "magdeburg": "^"}

    for atlas, df in profile_dict.items():
        col = f"G{component+1}_mean"
        if col not in df.columns:
            continue
        x = np.arange(len(df))
        ax.plot(x, df[col].values,
                color=atlas_colors.get(atlas, "grey"),
                marker=atlas_markers.get(atlas, "o"),
                ms=4, lw=LINEWIDTH_DATA, label=atlas.capitalize())
        ax.fill_between(
            x,
            df[col].values - df[f"G{component+1}_std"].values,
            df[col].values + df[f"G{component+1}_std"].values,
            alpha=0.12, color=atlas_colors.get(atlas, "grey"),
        )

    # Use the first atlas's subfield names for x-ticks
    first_df = next(iter(profile_dict.values()))
    ax.set_xticks(range(len(first_df)))
    ax.set_xticklabels(first_df["subfield"].tolist(), rotation=30,
                       ha="right", fontsize=BODY_FONT_SIZE)
    ax.axhline(0, color="black", lw=LINEWIDTH_AXES)
    ax.set_ylabel(f"G{component+1} mean value", fontsize=LABEL_FONT_SIZE)
    ax.legend(fontsize=BODY_FONT_SIZE - 1, frameon=False,
              ncol=3, loc="upper right")
    _apply_nature_style(ax)


# ── HADS scatter plots ────────────────────────────────────────────────────────

def plot_hads_scatter(
    gradient_scores: np.ndarray,
    hads_vec: np.ndarray,
    results_df: pd.DataFrame,
    component: int = 0,
    subscale: str = "HADS-A",
    hs_side: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Scatter plot of individual gradient scores vs one HADS subscale,
    with Spearman ρ, FDR-corrected significance, and a regression line
    with 95% confidence band.

    Mirrors the design of plot_duration_scatter() for visual consistency
    across the clinical-correlation figures.

    Parameters
    ----------
    gradient_scores : ndarray [n_subjects × n_components]
    hads_vec        : ndarray [n_subjects]   HADS-A or HADS-D total score
    results_df      : DataFrame              output of correlate_with_hads()
    component       : int                    which gradient component (0-indexed)
    subscale        : str                    'HADS-A' or 'HADS-D' (for labels)
    hs_side         : ndarray [n_subjects] or None  'L'/'R' for colour coding
    ax              : Axes or None
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(NATURE_SINGLE_COL, 2.5))

    x = hads_vec
    y = gradient_scores[:, component]
    mask = np.isfinite(x) & np.isfinite(y)
    x_plot, y_plot = x[mask], y[mask]

    # ── Scatter ──────────────────────────────────────────────────────────────
    if hs_side is not None:
        s_plot = hs_side[mask]
        for side, col, mk in [("L", HS_L_COLOR, "o"), ("R", HS_R_COLOR, "s")]:
            m = s_plot == side
            ax.scatter(x_plot[m], y_plot[m], c=col, marker=mk, s=14,
                       linewidths=0.3, edgecolors="white",
                       alpha=0.8, label=f"HS-{side}", zorder=3)
        ax.legend(fontsize=BODY_FONT_SIZE - 1, frameon=False,
                  handlelength=0.8, markerscale=0.9)
    else:
        ax.scatter(x_plot, y_plot, c="#555555", s=14, linewidths=0,
                   alpha=0.75, zorder=3)

    # ── Regression line + 95% CI ──────────────────────────────────────────────
    if len(x_plot) >= 4:
        from scipy.stats import t as t_dist
        n = len(x_plot)
        m_reg, b_reg = np.polyfit(x_plot, y_plot, 1)
        x_line = np.linspace(x_plot.min(), x_plot.max(), 200)
        y_line = m_reg * x_line + b_reg
        x_mean = x_plot.mean()
        SSx    = np.sum((x_plot - x_mean) ** 2)
        mse    = np.sum((y_plot - (m_reg * x_plot + b_reg)) ** 2) / (n - 2)
        se_line = np.sqrt(mse * (1/n + (x_line - x_mean)**2 / (SSx + 1e-10)))
        t_crit  = t_dist.ppf(0.975, df=n - 2)
        ax.plot(x_line, y_line, color="#333333", lw=LINEWIDTH_DATA, zorder=4)
        ax.fill_between(x_line,
                        y_line - t_crit * se_line,
                        y_line + t_crit * se_line,
                        alpha=0.12, color="#333333", zorder=2)

    # ── Annotation from results_df ────────────────────────────────────────────
    row_q = results_df[
        (results_df["subscale"] == subscale) &
        (results_df["feature"].str.contains(f"G{component+1}"))
    ]
    if len(row_q) > 0:
        rho  = row_q.iloc[0]["rho"]
        p    = row_q.iloc[0]["p_fdr"]
        n_an = row_q.iloc[0].get("n", int(mask.sum()))
        stars = _sig_stars(p)
        ax.text(0.95, 0.95,
                f"ρ = {rho:.3f}  {stars}\nn = {n_an}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=BODY_FONT_SIZE, color="#333333", fontweight="bold")

    # ── HADS clinical cut-off line (score = 8) ────────────────────────────────
    ax.axvline(8, color="#AAAAAA", lw=LINEWIDTH_AXES, ls="--",
               alpha=0.6, zorder=1, label="HADS cut-off (8)")

    ax.set_xlabel(f"{subscale} score", fontsize=LABEL_FONT_SIZE)
    ax.set_ylabel(f"G{component+1} score (ipsi)", fontsize=LABEL_FONT_SIZE)
    ax.set_title(f"G{component+1} vs {subscale}",
                 fontsize=LABEL_FONT_SIZE, fontweight="bold", pad=3)
    _apply_nature_style(ax)
    return ax


def make_figure9_hads(
    gradient_scores_ipsi: np.ndarray,
    hads_a: np.ndarray,
    hads_d: np.ndarray,
    hads_df: pd.DataFrame,
    hs_side: Optional[np.ndarray] = None,
    n_components: int = 3,
    output_path: Optional[str] = None,
) -> plt.Figure:
    """
    Figure 9 — HADS-Anxiety and HADS-Depression correlations
    ──────────────────────────────────────────────────────────
    A two-row grid of scatter plots: the top row shows G1–G3 vs HADS-A
    and the bottom row shows G1–G3 vs HADS-D, with a shared summary bar
    chart (Spearman ρ) as the final panel.

    The dashed vertical line in each scatter marks the HADS clinical
    cut-off of 8 that separates borderline from probable caseness.

    Layout
    ------
    Row 0 (A–C) : G1 vs HADS-A  |  G2 vs HADS-A  |  G3 vs HADS-A
    Row 1 (D–F) : G1 vs HADS-D  |  G2 vs HADS-D  |  G3 vs HADS-D
    Row 2 (G)   : Summary bar   (spans all columns)

    Parameters
    ----------
    gradient_scores_ipsi : ndarray [n_subjects × n_components]
    hads_a               : ndarray [n_subjects]   HADS-Anxiety
    hads_d               : ndarray [n_subjects]   HADS-Depression
    hads_df              : DataFrame  output of correlate_with_hads()
    hs_side              : ndarray [n_subjects] or None
    n_components         : int   columns in the scatter grid
    output_path          : str or None
    """
    fig = plt.figure(figsize=(NATURE_DOUBLE_COL, 5.5))
    gs  = gridspec.GridSpec(
        3, n_components, figure=fig,
        hspace=0.60, wspace=0.38,
        left=0.10, right=0.97, top=0.93, bottom=0.10,
    )

    panel_letters = list("ABCDEFGHI")
    subscale_data = [("HADS-A", hads_a, "#9B59B6"),
                     ("HADS-D", hads_d, "#E67E22")]

    # Rows 0 & 1: scatter grids
    for row_i, (subscale, hads_vec, col_tint) in enumerate(subscale_data):
        for ci in range(n_components):
            ax = fig.add_subplot(gs[row_i, ci])
            plot_hads_scatter(
                gradient_scores_ipsi, hads_vec, hads_df,
                component=ci, subscale=subscale,
                hs_side=hs_side, ax=ax,
            )
            ax.set_title(
                f"{panel_letters[row_i * n_components + ci]}  "
                f"G{ci+1} vs {subscale}",
                fontsize=LABEL_FONT_SIZE, fontweight="bold",
                loc="left", pad=4,
            )

    # Row 2: Summary bar chart  — Spearman ρ for all subscale × component combos
    ax_bar = fig.add_subplot(gs[2, :])
    _plot_hads_summary_bar(ax_bar, hads_df, n_components=n_components,
                           panel_label=panel_letters[2 * n_components])

    fig.suptitle(
        "Hippocampal gradient disruption and psychiatric comorbidity in MTLE-HS",
        fontsize=LABEL_FONT_SIZE + 1, fontweight="bold", y=0.98,
    )

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight",
                    facecolor="white",
                    format=Path(output_path).suffix.lstrip("."))
    return fig


# ── Private helper for Figure 9 ───────────────────────────────────────────────

def _plot_hads_summary_bar(
    ax: plt.Axes,
    hads_df: pd.DataFrame,
    n_components: int = 3,
    panel_label: str = "G",
) -> None:
    """
    Grouped bar chart summarising Spearman ρ for all subscale × component
    combinations.  Bars are coloured by subscale (purple = HADS-A,
    orange = HADS-D) and outlined in black when FDR-significant.
    """
    subscale_colors = {"HADS-A": "#9B59B6", "HADS-D": "#E67E22"}
    subscales  = ["HADS-A", "HADS-D"]
    comp_labels = [f"G{i+1}" for i in range(n_components)]
    x          = np.arange(n_components)
    width      = 0.35

    for si, subscale in enumerate(subscales):
        sub = hads_df[hads_df["subscale"] == subscale].copy()
        sub = sub[sub["feature"].isin(comp_labels)]
        # Align with comp_labels order
        sub = sub.set_index("feature").reindex(comp_labels)
        rhos   = sub["rho"].values.astype(float)
        pfdrs  = sub["p_fdr"].values.astype(float)

        offset = (si - 0.5) * width
        bars = ax.bar(
            x + offset, rhos, width,
            color=subscale_colors[subscale],
            alpha=0.80,
            label=subscale,
            zorder=3,
            edgecolor="none",
        )
        # Black outline for FDR-significant bars
        for bar, p in zip(bars, pfdrs):
            if np.isfinite(p) and p < 0.05:
                bar.set_edgecolor("black")
                bar.set_linewidth(0.8)
            # Significance stars
            ht = bar.get_height()
            if np.isfinite(p) and p < 0.05:
                y_star = ht + 0.02 * np.sign(ht)
                ax.text(bar.get_x() + bar.get_width() / 2, y_star,
                        _sig_stars(p),
                        ha="center", va="bottom" if ht >= 0 else "top",
                        fontsize=BODY_FONT_SIZE, color="#333333")

    ax.axhline(0, color="black", lw=LINEWIDTH_AXES)
    ax.set_xticks(x)
    ax.set_xticklabels(comp_labels, fontsize=BODY_FONT_SIZE)
    ax.set_ylabel("Spearman ρ (partial)", fontsize=LABEL_FONT_SIZE)
    ax.set_title(
        f"{panel_label}  HADS correlations — FDR-corrected summary",
        fontsize=LABEL_FONT_SIZE, fontweight="bold", loc="left", pad=4,
    )
    ax.legend(fontsize=BODY_FONT_SIZE - 1, frameon=False,
              ncol=2, loc="upper right", handlelength=1.0)
    _apply_nature_style(ax)
