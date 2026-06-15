"""
hippmtlegrads.utils
===================
Utilities shared across the library.

Hemisphere flipping
-------------------
When patients have HS on different sides, the ipsilateral hippocampus
is anatomically mirrored relative to each other.  Before computing
group-mean gradients or between-group statistics, HS-Right patients'
hippocampal data must be "flipped" so that the ipsilateral side
always appears as if it were the left hippocampus (or vice versa).

In HippUnfold's unfolded space this is straightforward: the AP
(u) axis is mirrored (u → 1 - u).  In vertex space on the original
surface, we use the AP Laplace coordinate to identify and mirror the
vertex ordering.

Atlas label registries
-----------------------
The three HippUnfold-supported atlases each have their own integer
label scheme.  These are captured here in ATLAS_LABEL_MAPS so that
downstream code can work with human-readable strings.

References
----------
DeKraker et al. (2022) HippUnfold: Automated hippocampal unfolding,
  morphometry, and cortical thickness. eLife, 11, e77945.
Iglesias et al. (2015) A computational atlas of the hippocampal
  formation using ex vivo, ultra-high resolution MRI: Application to
  adaptive segmentation of in vivo MRI. NeuroImage, 115, 117–137.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union

import nibabel as nib
import numpy as np
import pandas as pd


# ── Atlas label maps ─────────────────────────────────────────────────────────

# HippUnfold label integers follow the atlas-specific parcellations.
# Integers 0 is always the background / unlabelled class.
# These maps are based on HippUnfold v1.3+ defaults.

ATLAS_LABEL_MAPS: Dict[str, Dict[int, str]] = {
    "bigbrain": {
        # HippUnfold v1.3+ bigbrain atlas (8 labels).
        # Older outputs (≤ 1.2) only had 1–6; SRLM and Cyst were added in v1.3.
        1: "Sub",
        2: "CA1",
        3: "CA2",
        4: "CA3",
        5: "CA4",
        6: "DG",
        7: "SRLM",   # Stratum Radiatum Lacunosum-Moleculare
        8: "Cyst",   # Hippocampal cyst / vestige of fetal sulcus
    },
    "freesurfer": {
        1: "Sub",
        2: "CA1",
        3: "CA2-3",   # CA2 and CA3 merged in FreeSurfer subfield scheme
        4: "CA4",
        5: "GC-ML-DG",  # Granule cell / molecular layer / DG
        6: "ML",
    },
    "magdeburg": {
        1: "Sub",
        2: "CA1",
        3: "CA2",
        4: "CA3",
        5: "CA4",
        6: "DG",
        7: "HATA",   # Hippocampal–amygdaloid transition area
    },
}


def get_atlas_labels(atlas: str) -> Dict[int, str]:
    """
    Return the integer→name label map for a given atlas.

    Parameters
    ----------
    atlas : str  'bigbrain', 'freesurfer', or 'magdeburg' (case-insensitive)

    Returns
    -------
    dict {int: str}

    Raises
    ------
    KeyError if atlas name is not recognised.
    """
    key = atlas.lower()
    if key not in ATLAS_LABEL_MAPS:
        raise KeyError(
            f"Unknown atlas '{atlas}'.  "
            f"Available: {list(ATLAS_LABEL_MAPS.keys())}"
        )
    return ATLAS_LABEL_MAPS[key]


# ── Hemisphere flipping ───────────────────────────────────────────────────────

def flip_hemi(
    thickness_matrix: np.ndarray,
    laplace_ap: Optional[np.ndarray] = None,
    method: str = "simple_reverse",
) -> np.ndarray:
    """Flip hippocampal vertex ordering along the AP axis (anterior↔posterior).
    
    Uses simple index reversal by default, which is always safe for HippUnfold
    surfaces whose vertices are ordered anterior→posterior in the unfolded grid.
    Do NOT pass volumetric Laplace arrays (different space from surface vertices).
    """
    n_vertices = thickness_matrix.shape[-1]
    if laplace_ap is not None and len(laplace_ap) != n_vertices:
        warnings.warn(
            f"[flip_hemi] laplace_ap has {len(laplace_ap)} elements but "
            f"thickness_matrix has {n_vertices} vertices — likely a volumetric "
            "array. Falling back to simple_reverse."
        )
        laplace_ap = None
    if laplace_ap is None:
        method = "simple_reverse"
    if method == "simple_reverse":
        flip_idx = np.arange(n_vertices - 1, -1, -1)
        return thickness_matrix[flip_idx] if thickness_matrix.ndim == 1 else thickness_matrix[:, flip_idx]
    ap = np.nan_to_num(laplace_ap.copy(), nan=0.0)
    if method == "reverse":
        sort_idx = np.argsort(ap)
        unsort_idx = np.argsort(sort_idx)
        flip_idx = sort_idx[n_vertices - 1 - unsort_idx]
        return thickness_matrix[flip_idx] if thickness_matrix.ndim == 1 else thickness_matrix[:, flip_idx]
    elif method == "mirror":
        ap_norm = (ap - ap.min()) / (ap.max() - ap.min() + 1e-8)
        target_ap = 1.0 - ap_norm
        flip_idx = np.argmin(np.abs(ap_norm[np.newaxis,:] - target_ap[:,np.newaxis]), axis=1)
        return thickness_matrix[flip_idx] if thickness_matrix.ndim == 1 else thickness_matrix[:, flip_idx]
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'simple_reverse', 'reverse' or 'mirror'.")


# ── Vertex-to-subfield mapping ────────────────────────────────────────────────

def subfields_to_vertex_map(
    label_array: np.ndarray,
    atlas: str = "bigbrain",
) -> Dict[str, np.ndarray]:
    """
    Build a dict mapping each subfield name to a boolean vertex mask.

    Parameters
    ----------
    label_array : ndarray [n_vertices]  integer subfield labels
    atlas : str

    Returns
    -------
    dict {subfield_name: bool array [n_vertices]}
    """
    label_map = get_atlas_labels(atlas)
    return {
        name: (label_array == int_val)
        for int_val, name in label_map.items()
    }


# ── Save gradient as GiftiImage ───────────────────────────────────────────────

def save_gradient_as_gifti(
    gradient_vec: np.ndarray,
    reference_gifti_path: str,
    output_path: str,
    component: int = 0,
    intent: int = 0,
) -> None:
    """
    Save a [n_vertices] gradient vector as a .shape.gii file, using a
    reference GiftiImage (e.g., the thickness file) to copy metadata.

    The saved file can be loaded directly into Connectome Workbench
    (wb_view) for interactive visualisation.

    Parameters
    ----------
    gradient_vec    : ndarray [n_vertices]
    reference_gifti_path : str  path to an existing shape.gii for metadata
    output_path     : str  path for the new .shape.gii
    component       : int  gradient component index (used in file metadata)
    intent          : int  NIFTI intent code (0 = NONE, 2001 = CONNECTIVITY_DENSE)
    """
    ref = nib.load(reference_gifti_path)

    data = gradient_vec.astype(np.float32)
    darray = nib.gifti.GiftiDataArray(
        data=data,
        intent=intent,
        datatype=16,  # NIFTI_TYPE_FLOAT32
        meta=nib.gifti.GiftiMetaData({
            "Name": f"Structural_Gradient_G{component+1}",
        }),
    )
    gii = nib.gifti.GiftiImage(darrays=[darray])
    # Copy coordinate system from reference if available
    if ref.darrays[0].coordsys is not None:
        darray.coordsys = ref.darrays[0].coordsys

    nib.save(gii, output_path)


# ── Results export ────────────────────────────────────────────────────────────

def export_results_table(
    df: pd.DataFrame,
    output_path: str,
    format: str = "tsv",
    float_fmt: str = "%.4f",
) -> None:
    """
    Save a results DataFrame to disk.

    Parameters
    ----------
    df : DataFrame
    output_path : str
    format : str  'tsv', 'csv', or 'xlsx'
    float_fmt : str  printf-style float format for text outputs
    """
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    if format == "tsv":
        df.to_csv(p, sep="\t", index=False, float_format=float_fmt)
    elif format == "csv":
        df.to_csv(p, index=False, float_format=float_fmt)
    elif format == "xlsx":
        df.to_excel(p, index=False)
    else:
        raise ValueError(f"Unknown format '{format}'. Use 'tsv', 'csv', or 'xlsx'.")

    print(f"[utils] Saved table: {p}")


def build_demographics_table(
    metadata_df: pd.DataFrame,
    clinical_only: bool = False,
) -> pd.DataFrame:
    """
    Build a publication-ready demographics Table 1 from the normalised
    metadata DataFrame (output of load_metadata_csv).

    The table reports three groups: All subjects, HS-Left, and HS-Right.
    Within each group it reports n, sex (F/M), age, scholarity (years),
    epilepsy duration, and HADS subscale scores.  Only the clinical
    subset rows (has_data=True) contribute to the numeric statistics,
    while n counts all subjects (or only clinical, if clinical_only=True).

    Parameters
    ----------
    metadata_df  : DataFrame  output of load_metadata_csv()
    clinical_only: bool  if True, restrict all counts to has_data=True rows
    """
    df = metadata_df.copy()
    if clinical_only and "has_data" in df.columns:
        df = df[df["has_data"] == True]

    # hs_side is already normalised to 'L'/'R' by load_metadata_csv
    groups = {"All": df}
    if "hs_side" in df.columns:
        groups["HS-L"] = df[df["hs_side"] == "L"]
        groups["HS-R"] = df[df["hs_side"] == "R"]

    # Numeric variables to summarise as mean ± SD (range)
    numeric_cols = []
    for candidate in ["age", "duration", "scholarity", "hadsa", "hadsd"]:
        if candidate in df.columns:
            numeric_cols.append(candidate)

    rows = []
    for grp_name, grp_df in groups.items():
        row: dict = {"Group": grp_name, "n_total": len(grp_df)}

        # Clinical subset count within the group
        if "has_data" in grp_df.columns:
            row["n_clinical"] = int(grp_df["has_data"].sum())

        # Sex counts (gender: 'F' / 'M' after normalisation)
        if "gender" in grp_df.columns:
            n_f = (grp_df["gender"] == "F").sum()
            n_m = (grp_df["gender"] == "M").sum()
            row["sex_F_n"] = int(n_f)
            row["sex_M_n"] = int(n_m)

        # Numeric summaries — computed only on finite (non-NaN) observations
        for col in numeric_cols:
            vals = grp_df[col].dropna()
            if len(vals) == 0:
                continue
            label_map = {
                "age":        "age_years",
                "duration":   "duration_years",
                "scholarity": "scholarity_years",
                "hadsa":      "HADS_A",
                "hadsd":      "HADS_D",
            }
            lbl = label_map.get(col, col)
            row[f"{lbl}_n"]     = int(len(vals))
            row[f"{lbl}_mean"]  = round(float(vals.mean()), 1)
            row[f"{lbl}_sd"]    = round(float(vals.std(ddof=1)), 1)
            row[f"{lbl}_range"] = f"{vals.min():.1f}–{vals.max():.1f}"

        # Clinical cut-off counts for HADS
        if "hadsa" in grp_df.columns:
            row["HADS_A_caseness_n"] = int((grp_df["hadsa"] >= 8).sum())
        if "hadsd" in grp_df.columns:
            row["HADS_D_caseness_n"] = int((grp_df["hadsd"] >= 8).sum())

        rows.append(row)

    return pd.DataFrame(rows)


def load_metadata_csv(path: str) -> pd.DataFrame:
    """
    Load and normalise subject metadata from the MTLE-HS CSV file.

    Expected columns
    ----------------
    subject    : subject ID in sub-NNN format (required, all subjects)
    hs_side    : integer 0 = Left / HS-L, 1 = Right / HS-R  (required)
    has_data   : bool — True for subjects with full clinical data (n ≈ 46)
    gender     : integer 0 = Female, 1 = Male
    age        : float, age at MRI in years
    duration   : float, epilepsy duration in years
    scholarity : float, years of formal education
    hadsa      : float, HADS-Anxiety subscale total (0–21)
    hadsd      : float, HADS-Depression subscale total (0–21)
    fias_by_month : float, focal impaired awareness seizures per month

    Normalisation applied
    ---------------------
    * subject  → zero-padded 'sub-NNN' format
    * hs_side  → string 'L' (was 0) or 'R' (was 1)
    * gender   → string 'F' (was 0) or 'M' (was 1)
    * has_data → bool (coerced if stored as string 'True'/'False')

    All other columns are kept as-is.  Missing values remain NaN.
    """
    p = Path(path)
    sep = "\t" if p.suffix in (".tsv", ".txt") else ","
    df = pd.read_csv(p, sep=sep, dtype={"subject": str})

    # ── subject → sub-NNN ────────────────────────────────────────────────────
    if "subject" in df.columns:
        def _norm_sub(s: str) -> str:
            # handles 'sub-001', 'sub-1', '1', '001', etc.
            digits = str(s).lstrip("sub-").lstrip("0") or "0"
            return f"sub-{int(digits):03d}"
        df["subject"] = df["subject"].apply(_norm_sub)

    # ── hs_side: 0 → 'L', 1 → 'R' ────────────────────────────────────────────
    if "hs_side" in df.columns:
        def _side(v) -> str:
            try:
                return "L" if int(v) == 0 else "R"
            except (ValueError, TypeError):
                # Already a string like 'L'/'R' — keep it
                return str(v).upper().strip()
        df["hs_side"] = df["hs_side"].apply(_side)

    # ── gender: 0 → 'F', 1 → 'M' ─────────────────────────────────────────────
    if "gender" in df.columns:
        def _gender(v) -> str:
            if pd.isna(v):
                return np.nan
            try:
                return "F" if int(v) == 0 else "M"
            except (ValueError, TypeError):
                return str(v).upper().strip()
        df["gender"] = df["gender"].apply(_gender)

    # ── has_data: coerce to bool ──────────────────────────────────────────────
    if "has_data" in df.columns:
        df["has_data"] = df["has_data"].apply(
            lambda v: bool(v) if isinstance(v, bool)
            else str(v).strip().lower() in ("true", "1", "yes")
        )

    # ── numeric columns: ensure float (non-numeric → NaN) ────────────────────
    for col in ["age", "duration", "scholarity", "hadsa", "hadsd",
                "fias_by_month"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df
