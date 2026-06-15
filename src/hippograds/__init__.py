"""
hippmtlegrads — Hippocampal Structural Gradient Analysis for MTLE-HS
=====================================================================
Computes, validates, and visualises structural covariance gradients
from HippUnfold outputs (thickness + subfield parcellations) at both
vertex- and subfield-parcel levels, with full clinical correlation
and cross-atlas robustness comparison.

Designed for 125-subject MTLE-HS cohort with BigBrain / FreeSurfer /
Magdeburg hippocampal atlases, HS side lateralisation, and epilepsy
duration as clinical covariates.

Modules
-------
io          : HippUnfold data loading (shape.gii, label.gii, volumes.tsv,
              Laplace coord volumes)
covariance  : Structural covariance matrix construction at vertex and
              parcel levels
gradients   : BrainSpace diffusion map wrapper, Procrustes alignment,
              dispersion metrics
validation  : Laplace-coordinate validation, spin tests, subfield profiles
statistics  : Group comparisons, Spearman/partial correlations, FDR correction,
              bootstrap CIs, asymmetry indices
viz         : Publication-quality composite figures (flatmaps, heatmaps,
              scree plots, scatter plots, group maps)
utils       : Hemisphere flipping, subfield label registries, surface
              smoothing helpers, export utilities
"""

__version__ = "0.1.0"
__author__  = "hippmtlegrads contributors"

# ── Public API (everything a workscript needs) ──────────────────────────────
from .io import (
    load_thickness_matrix,
    load_metric_matrix,
    load_shape_metric,
    load_subfield_volumes,
    load_subfield_labels,
    load_laplace_coords,
    load_surf_gifti,
    load_surf_geometry,
    load_bilateral_dscalar,
    build_subject_manifest,
    find_hippunfold_file,
)

from . import cohort
from .cache import GradientCache, fingerprint_config

from .covariance import (
    build_vertex_covariance,
    build_subfield_covariance,
    smooth_metric_on_surface,
    normalise_by_tiv,
)

from .gradients import (
    compute_gradients,
    align_gradients,
    gradient_dispersion,
    extract_individual_scores,
)

from .validation import (
    validate_with_laplace,
    spin_test_gradient,
    subfield_gradient_profile,
    cross_atlas_reliability,
)

from .statistics import (
    ipsi_contra_comparison,
    hs_side_comparison,
    correlate_with_duration,
    correlate_with_hads,
    gradient_asymmetry_index,
    bootstrap_ci,
    fdr_correct,
    cohen_d,
)

from .viz import (
    plot_flatmap,
    plot_bilateral_flatmap,
    plot_covariance_matrix,
    plot_scree,
    plot_laplace_validation,
    plot_group_comparison_flatmap,
    plot_subfield_profiles,
    plot_duration_scatter,
    plot_hads_scatter,
    plot_cross_atlas_reliability,
    plot_asymmetry_bilateral,
    make_figure1_overview,
    make_figure2_covariance,
    make_figure3_gradients,
    make_figure4_validation,
    make_figure5_group_comparison,
    make_figure6_hs_side,
    make_figure7_duration,
    make_figure8_atlas_robustness,
    make_figure9_hads,
)

from .utils import (
    flip_hemi,
    get_atlas_labels,
    ATLAS_LABEL_MAPS,
    subfields_to_vertex_map,
    save_gradient_as_gifti,
    export_results_table,
    build_demographics_table,
    load_metadata_csv,
)

from .gradients import variance_explained
from .statistics import vertex_group_tmap
