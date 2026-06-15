"""
hippmtlegrads.io
================
Version-agnostic I/O for HippUnfold outputs (v1.3 **and** v2.0).

Why this module was rewritten
-----------------------------
HippUnfold v2.0 reorganised both the directory layout and the filenames:

==================  =====================================  ==================================
Quantity            HippUnfold v1.x                        HippUnfold v2.0
==================  =====================================  ==================================
density label       ``den-0p5mm`` (7262 hipp vtx)           ``den-8k``  (8192 hipp vtx)
thickness/curv      ``surf/ ..._space-T1w_den-..._X.shape.gii``  ``metric/ ..._den-8k_X.shape.gii`` (no ``space``)
subfield labels     ``surf/ ..._subfields.label.gii``      ``metric/ ..._subfields.label.gii``
volumes table       ``anat/ ..._volumes.tsv``              ``anat/ ..._volumes.tsv`` (wide format)
Laplace AP/PD       ``coords/ ..._coords.nii.gz`` (volume) ``metric/ ..._coords.shape.gii`` (per-vertex!)
unfolded surface    ``space-unfolded``                     ``space-unfold``
default atlas       ``bigbrain``                            ``multihist7``
==================  =====================================  ==================================

Hardcoding paths (the old approach) breaks on every one of these.  Instead we
index every file under a subject directory **once**, parse its BIDS entities,
and resolve requests by entity matching.  This is robust to both versions and
to future minor reshuffles.

A critical scientific consequence of the v2.0 change: the Laplace AP/PD
coordinate fields are now per-vertex ``shape.gii`` arrays defined on the *same*
``den-8k`` mesh as the gradients.  This means ``load_laplace_coords`` returns a
true vertex-aligned array, so G1 vs AP validation becomes a genuine spatial
correlation (no resampling, no destroyed correspondence).

Public API (unchanged signatures, re-exported by ``__init__``)
--------------------------------------------------------------
``load_shape_metric``, ``load_thickness_matrix``, ``load_metric_matrix``,
``load_subfield_labels``, ``load_subfield_volumes``, ``load_laplace_coords``,
``load_surf_gifti``, ``load_surf_geometry``, ``load_bilateral_dscalar``,
``build_subject_manifest``.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

try:
    import nibabel as nib
except ImportError as exc:  # pragma: no cover
    raise ImportError("nibabel is required for hippmtlegrads.io") from exc


# ── BIDS filename grammar ────────────────────────────────────────────────────
# Multi-part extensions must be matched longest-first so ``.shape.gii`` is not
# mistaken for ``.gii``.
_KNOWN_EXTS: Tuple[str, ...] = (
    ".shape.gii", ".surf.gii", ".label.gii", ".func.gii",
    ".dscalar.nii", ".dlabel.nii", ".dtseries.nii",
    ".nii.gz", ".nii", ".gii", ".tsv",
)

# GIFTI intent codes (used when reading darrays)
_INTENT_POINTSET = 1008  # NIFTI_INTENT_POINTSET   (surface vertices)
_INTENT_TRIANGLE = 1009  # NIFTI_INTENT_TRIANGLE   (surface faces)

# Aliases so a caller can ask for the v1 name and still hit the v2 file.
_SPACE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "unfolded": ("unfold", "unfolded"),
    "unfold":   ("unfold", "unfolded"),
    "T1w":      ("T1w",),
    "cropT1w":  ("cropT1w",),
    "corobl":   ("corobl",),
}


def _sub_str(subject_id: Union[int, str]) -> str:
    """Normalise a subject identifier to the ``sub-NNN`` (zero-padded) form.

    Parameters
    ----------
    subject_id : int or str
        Either an integer (``32``), a bare numeric string (``"32"``), or an
        already-formatted ``"sub-032"``.

    Returns
    -------
    str
        ``"sub-032"``.
    """
    if isinstance(subject_id, str) and subject_id.startswith("sub-"):
        tail = subject_id[4:]
        return f"sub-{int(tail):03d}" if tail.isdigit() else subject_id
    return f"sub-{int(subject_id):03d}"


def _parse_bids_name(name: str) -> Tuple[Dict[str, str], str, str]:
    """Parse a BIDS-style filename into (entities, suffix, extension).

    The grammar is ``key-value_key-value_..._suffix.ext``.  Entities always
    precede the suffix; the suffix may itself contain underscores
    (e.g. ``shape_index``).

    Parameters
    ----------
    name : str
        Filename (no directory component).

    Returns
    -------
    entities : dict
        e.g. ``{'sub': '001', 'hemi': 'L', 'den': '8k', 'label': 'hipp'}``.
    suffix : str
        e.g. ``'thickness'`` or ``'shape_index'`` or ``'coords'``.
    extension : str
        e.g. ``'.shape.gii'``.  Empty string if unrecognised.
    """
    ext = ""
    for cand in _KNOWN_EXTS:
        if name.endswith(cand):
            ext = cand
            break
    stem = name[: -len(ext)] if ext else name

    entities: Dict[str, str] = {}
    suffix_parts: List[str] = []
    for tok in stem.split("_"):
        # A token is an entity only if it has a key-value dash AND we have not
        # yet started accumulating the suffix (entities always come first).
        if "-" in tok and not suffix_parts:
            key, val = tok.split("-", 1)
            entities[key] = val
        else:
            suffix_parts.append(tok)
    return entities, "_".join(suffix_parts), ext


@lru_cache(maxsize=256)
def _index_subject(subject_root: str) -> Tuple[Tuple[str, frozenset, str, str], ...]:
    """Recursively index every file under a subject directory (cached).

    Returns a tuple of ``(abspath, frozenset(entities.items()), suffix, ext)``
    so it is hashable / cacheable.  The cache is keyed on the directory string;
    call ``_index_subject.cache_clear()`` if files change on disk mid-session.
    """
    root = Path(subject_root)
    out: List[Tuple[str, frozenset, str, str]] = []
    if not root.exists():
        return tuple()
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        ent, suffix, ext = _parse_bids_name(p.name)
        if not ext:
            continue
        out.append((str(p), frozenset(ent.items()), suffix, ext))
    return tuple(out)


def find_hippunfold_file(
    hippunfold_dir: Union[str, Path],
    subject_id: Union[int, str],
    suffix: str,
    required: Dict[str, str],
    extensions: Tuple[str, ...],
    space: Optional[str] = None,
) -> Optional[Path]:
    """Resolve a single HippUnfold file by BIDS-entity matching.

    Parameters
    ----------
    hippunfold_dir : path
        Root HippUnfold derivatives directory (contains ``sub-XXX`` folders).
    subject_id : int or str
        Subject identifier.
    suffix : str
        The BIDS suffix to match exactly (e.g. ``'thickness'``, ``'coords'``,
        ``'midthickness'``, ``'subfields'``, ``'volumes'``).
    required : dict
        Entities that must all be present and equal (e.g.
        ``{'hemi': 'L', 'den': '8k', 'label': 'hipp'}``).
    extensions : tuple of str
        Acceptable extensions (e.g. ``('.shape.gii',)``).
    space : str or None
        If given, the ``space`` entity must match (after alias expansion).
        If None, files lacking a ``space`` entity are preferred (this is how
        v2.0 metric files look), falling back to the most parsimonious match.

    Returns
    -------
    pathlib.Path or None
        The matching file, or None if nothing matched.
    """
    sub = _sub_str(subject_id)
    subject_root = str(Path(hippunfold_dir) / sub)
    index = _index_subject(subject_root)

    space_ok: Optional[Tuple[str, ...]] = None
    if space is not None:
        space_ok = _SPACE_ALIASES.get(space, (space,))

    matches: List[Tuple[Path, Dict[str, str]]] = []
    for abspath, ent_fs, suf, ext in index:
        if suf != suffix or ext not in extensions:
            continue
        ent = dict(ent_fs)
        if any(ent.get(k) != v for k, v in required.items()):
            continue
        if space_ok is not None and ent.get("space") not in space_ok:
            continue
        matches.append((Path(abspath), ent))

    if not matches:
        return None
    if len(matches) == 1:
        return matches[0][0]

    # Disambiguate deterministically.
    if space is None:
        no_space = [m for m in matches if "space" not in m[1]]
        if len(no_space) == 1:
            return no_space[0][0]
        pool = no_space or matches
    else:
        pool = matches
    pool.sort(key=lambda m: (len(m[1]), m[0].name))
    warnings.warn(
        f"[io] {len(matches)} files match suffix='{suffix}' {required} for {sub}; "
        f"choosing '{pool[0][0].name}'. Pass an explicit `space=` to disambiguate.",
        UserWarning, stacklevel=2,
    )
    return pool[0][0]


# ── GIFTI helpers ────────────────────────────────────────────────────────────

def _read_gifti_darray(path: Path, prefer_intent: Optional[int] = None) -> np.ndarray:
    """Read a single data array from a GIFTI file.

    Parameters
    ----------
    path : Path
    prefer_intent : int or None
        If given, return the first darray whose intent matches; otherwise the
        first darray.

    Returns
    -------
    np.ndarray
    """
    gii = nib.load(str(path))
    if prefer_intent is not None:
        for d in gii.darrays:
            if int(d.intent) == prefer_intent:
                return np.asarray(d.data)
    return np.asarray(gii.darrays[0].data)


# ── Per-vertex scalar metrics (thickness / curvature / gyrification / ...) ────

def load_shape_metric(
    hippunfold_dir: Union[str, Path],
    subject_id: Union[int, str],
    hemi: str,
    density: str = "8k",
    metric: str = "thickness",
    label: str = "hipp",
) -> Optional[np.ndarray]:
    """Load a single per-vertex surface metric (``.shape.gii``).

    Parameters
    ----------
    hippunfold_dir : path
    subject_id : int or str
    hemi : str
        ``'L'`` or ``'R'``.
    density : str
        Mesh density. v2.0 = ``'8k'`` / ``'18k'`` / ``'native'``;
        v1.x = ``'0p5mm'`` / ``'1mm'`` / ``'2mm'``.
    metric : str
        Suffix of the shape file: ``'thickness'``, ``'curvature'``,
        ``'gyrification'``, ``'shape_index'``, ``'curvedness'``.
    label : str
        ``'hipp'`` (hippocampus proper) or ``'dentate'``.

    Returns
    -------
    np.ndarray, shape (n_vertices,) or None
        The per-vertex values, or None if the file is absent.
    """
    p = find_hippunfold_file(
        hippunfold_dir, subject_id, suffix=metric,
        required={"hemi": hemi.upper(), "den": density, "label": label},
        extensions=(".shape.gii",),
    )
    if p is None:
        return None
    arr = _read_gifti_darray(p).astype(np.float64).ravel()
    return arr


def load_metric_matrix(
    hippunfold_dir: Union[str, Path],
    subjects: List[Union[int, str]],
    hemi: str,
    density: str = "8k",
    metric: str = "thickness",
    label: str = "hipp",
    verbose: bool = False,
) -> Tuple[np.ndarray, List[bool]]:
    """Stack a per-vertex metric across subjects into a [n_subjects x n_vtx] matrix.

    Subjects whose file is missing or whose vertex count disagrees with the
    cohort modal count are filled with NaN (and flagged invalid) rather than
    dropped, so row indices stay aligned with the subject list.

    Parameters
    ----------
    hippunfold_dir : path
    subjects : list of int/str
    hemi : str
    density : str
    metric : str
    label : str
    verbose : bool

    Returns
    -------
    matrix : np.ndarray, shape (n_subjects, n_vertices)
        NaN rows for missing/invalid subjects.
    valid : list of bool
        Per-subject validity flag, aligned with ``subjects``.
    """
    vectors: List[Optional[np.ndarray]] = []
    lengths: List[int] = []
    for sid in subjects:
        v = load_shape_metric(hippunfold_dir, sid, hemi, density, metric, label)
        vectors.append(v)
        if v is not None:
            lengths.append(len(v))
        if verbose and v is None:
            print(f"  [io] {_sub_str(sid)} hemi-{hemi} {metric}: MISSING")

    if not lengths:
        raise FileNotFoundError(
            f"[io] No '{metric}' shape.gii found for hemi-{hemi}, den-{density}, "
            f"label-{label} in {hippunfold_dir}. "
            f"Check density (v2.0 uses '8k', not '0p5mm') and that morphometry "
            f"shape.gii files were produced."
        )
    n_vtx = int(np.bincount(lengths).argmax())  # modal vertex count

    matrix = np.full((len(subjects), n_vtx), np.nan, dtype=np.float64)
    valid: List[bool] = []
    for i, v in enumerate(vectors):
        if v is not None and len(v) == n_vtx:
            matrix[i] = v
            valid.append(True)
        else:
            if v is not None and len(v) != n_vtx:
                warnings.warn(
                    f"[io] {_sub_str(subjects[i])} hemi-{hemi}: vertex count "
                    f"{len(v)} != cohort modal {n_vtx}; row set to NaN.",
                    UserWarning, stacklevel=2,
                )
            valid.append(False)
    return matrix, valid


def load_thickness_matrix(
    hippunfold_dir: Union[str, Path],
    subjects: List[Union[int, str]],
    hemi: str,
    density: str = "8k",
    label: str = "hipp",
    verbose: bool = False,
) -> Tuple[np.ndarray, List[bool]]:
    """Back-compatible wrapper: ``load_metric_matrix(..., metric='thickness')``."""
    return load_metric_matrix(
        hippunfold_dir, subjects, hemi, density,
        metric="thickness", label=label, verbose=verbose)


# ── Subfield labels (per-vertex parcellation) ────────────────────────────────

def load_subfield_labels(
    hippunfold_dir: Union[str, Path],
    subject_id: Union[int, str],
    hemi: str,
    density: str = "8k",
    atlas: str = "multihist7",
    label: str = "hipp",
) -> Tuple[Optional[np.ndarray], Dict[int, str]]:
    """Load the per-vertex subfield parcellation (``.label.gii``).

    Parameters
    ----------
    hippunfold_dir : path
    subject_id : int or str
    hemi : str
    density : str
    atlas : str
        ``'multihist7'`` (v2.0 default), ``'bigbrain'``, etc.
    label : str

    Returns
    -------
    labels : np.ndarray, shape (n_vertices,), int or None
        Per-vertex integer subfield key.
    label_names : dict {int: str}
        Mapping from key to subfield name (from the GIFTI label table), e.g.
        ``{0: '???', 1: 'Subiculum', 2: 'CA1', ...}``.
    """
    p = find_hippunfold_file(
        hippunfold_dir, subject_id, suffix="subfields",
        required={"hemi": hemi.upper(), "den": density,
                  "label": label, "atlas": atlas},
        extensions=(".label.gii",),
    )
    if p is None:
        return None, {}
    gii = nib.load(str(p))
    labels = np.asarray(gii.darrays[0].data).astype(np.int64).ravel()
    names: Dict[int, str] = {}
    try:
        for lab in gii.labeltable.labels:
            names[int(lab.key)] = str(lab.label)
    except Exception:  # noqa: BLE001 - labeltable optional
        pass
    return labels, names


# ── Subfield volumes (wide- or long-format TSV) ──────────────────────────────

_TSV_ID_COLS = {"hemi", "subject", "hemisphere"}
_VOL_ALIASES = {"volume_mm3", "vol_mm3", "volume", "vol"}


def load_subfield_volumes(
    hippunfold_dir: Union[str, Path],
    subjects: List[Union[int, str]],
    atlas: str = "multihist7",
    space: str = "cropT1w",
    verbose: bool = False,
) -> pd.DataFrame:
    """Load and concatenate HippUnfold subfield-volume tables into long format.

    HippUnfold >= 1.3 / v2.0 emit a **wide** TSV (one row per hemisphere, one
    column per subfield: ``Sub, CA1, CA2, CA3, CA4, DG, SRLM, Cyst``).  Older
    versions emit a **long** TSV (``label`` + ``volume_mm3`` columns).  Both are
    detected and normalised to the long form expected downstream:

        columns = ['subject', 'hemi', 'label', 'volume_mm3', 'atlas']

    Parameters
    ----------
    hippunfold_dir : path
    subjects : list of int/str
    atlas : str
    space : str
        Volume table space; v2.0 default ``'cropT1w'``.
    verbose : bool

    Returns
    -------
    pd.DataFrame (possibly empty if no tables were found).
    """
    frames: List[pd.DataFrame] = []
    for sid in subjects:
        p = find_hippunfold_file(
            hippunfold_dir, sid, suffix="volumes",
            required={"desc": "subfields", "atlas": atlas},
            extensions=(".tsv",), space=space,
        )
        if p is None:
            # Fall back: ignore space if the space-specific table is absent.
            p = find_hippunfold_file(
                hippunfold_dir, sid, suffix="volumes",
                required={"desc": "subfields", "atlas": atlas},
                extensions=(".tsv",),
            )
        if p is None:
            if verbose:
                print(f"  [io] {_sub_str(sid)}: volumes.tsv MISSING")
            continue

        tmp = pd.read_csv(p, sep=None, engine="python")
        has_label = "label" in tmp.columns
        has_vol = bool(_VOL_ALIASES & {c.lower() for c in tmp.columns})

        if not has_label and not has_vol:
            # Wide-format → melt subfield columns into (label, volume_mm3).
            id_vars = [c for c in tmp.columns if c.lower() in _TSV_ID_COLS]
            value_vars = [c for c in tmp.columns if c.lower() not in _TSV_ID_COLS]
            tmp = tmp.melt(id_vars=id_vars, value_vars=value_vars,
                           var_name="label", value_name="volume_mm3")
        elif not has_vol:
            # Long-format with non-standard volume column name → rename.
            lower = {c.lower(): c for c in tmp.columns}
            for alias in ("volume_mm3", "vol_mm3", "volume", "vol"):
                if alias in lower:
                    tmp = tmp.rename(columns={lower[alias]: "volume_mm3"})
                    break

        if "hemi" not in tmp.columns:
            warnings.warn(
                f"[io] {_sub_str(sid)} volumes.tsv lacks a 'hemi' column; "
                f"columns={list(tmp.columns)}", UserWarning, stacklevel=2)
            continue

        tmp["subject"] = _sub_str(sid)
        tmp["atlas"] = atlas
        tmp["hemi"] = tmp["hemi"].astype(str).str.upper().str[0]
        keep = ["subject", "hemi", "label", "volume_mm3", "atlas"]
        tmp = tmp[[c for c in keep if c in tmp.columns]]
        frames.append(tmp)

    if not frames:
        return pd.DataFrame(columns=["subject", "hemi", "label", "volume_mm3", "atlas"])
    return pd.concat(frames, ignore_index=True)


# ── Laplace AP/PD coordinates (per-vertex in v2.0!) ──────────────────────────

def load_laplace_coords(
    hippunfold_dir: Union[str, Path],
    subject_id: Union[int, str],
    hemi: str,
    density: str = "8k",
    direction: str = "AP",
    label: str = "hipp",
) -> Tuple[Optional[np.ndarray], str]:
    """Load the Laplace AP or PD coordinate field for one hemisphere.

    In **v2.0** these are per-vertex ``.shape.gii`` arrays on the same mesh as
    the gradients — so the returned array is directly vertex-aligned and can be
    correlated with gradient values without any resampling.

    In **v1.x** they were volumetric ``.nii.gz`` fields; we load the in-mask
    voxel values as a fallback but flag that they are *not* vertex-aligned.

    Parameters
    ----------
    hippunfold_dir : path
    subject_id : int or str
    hemi : str
    density : str
    direction : str
        ``'AP'`` (anterior-posterior) or ``'PD'`` (proximal-distal).
    label : str

    Returns
    -------
    coords : np.ndarray or None
        Per-vertex Laplace values (v2.0) or in-mask voxel values (v1.x).
    kind : str
        ``'vertex'`` (v2.0, spatially aligned) or ``'volume'`` (v1.x, NOT
        aligned) or ``'missing'``.
    """
    # v2.0: per-vertex shape.gii
    p = find_hippunfold_file(
        hippunfold_dir, subject_id, suffix="coords",
        required={"dir": direction, "hemi": hemi.upper(),
                  "den": density, "label": label, "desc": "laplace"},
        extensions=(".shape.gii",),
    )
    if p is not None:
        return _read_gifti_darray(p).astype(np.float64).ravel(), "vertex"

    # v1.x: volumetric nii.gz (in-mask voxels only; NOT vertex-aligned)
    p = find_hippunfold_file(
        hippunfold_dir, subject_id, suffix="coords",
        required={"dir": direction, "hemi": hemi.upper(),
                  "label": label, "desc": "laplace"},
        extensions=(".nii.gz",),
    )
    if p is not None:
        warnings.warn(
            "[io] Only volumetric (v1.x) Laplace coords found; values are NOT "
            "vertex-aligned and must not be correlated directly with gradients.",
            UserWarning, stacklevel=2,
        )
        vol = nib.load(str(p)).get_fdata().ravel()
        return vol[vol > 0].astype(np.float64), "volume"

    return None, "missing"


# ── Surfaces ─────────────────────────────────────────────────────────────────

def load_surf_gifti(
    hippunfold_dir: Union[str, Path],
    subject_id: Union[int, str],
    hemi: str,
    density: str = "8k",
    space: str = "T1w",
    label: str = "hipp",
    surf_type: str = "midthickness",
) -> Optional["nib.gifti.GiftiImage"]:
    """Load a surface GIFTI (returns the GiftiImage, as the viz layer expects).

    Parameters
    ----------
    space : str
        ``'T1w'`` (native), ``'unfold'`` / ``'unfolded'`` (flat map),
        ``'corobl'`` (coronal-oblique).
    surf_type : str
        ``'midthickness'``, ``'inner'``, ``'outer'``.
    """
    p = find_hippunfold_file(
        hippunfold_dir, subject_id, suffix=surf_type,
        required={"hemi": hemi.upper(), "den": density, "label": label},
        extensions=(".surf.gii",), space=space,
    )
    if p is None:
        return None
    return nib.load(str(p))


def load_surf_geometry(
    hippunfold_dir: Union[str, Path],
    subject_id: Union[int, str],
    hemi: str,
    density: str = "8k",
    space: str = "T1w",
    label: str = "hipp",
    surf_type: str = "midthickness",
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Load surface geometry as (vertices [V,3], faces [F,3]) arrays.

    Returns
    -------
    (vertices, faces) or None
        ``vertices`` float64 (V, 3); ``faces`` int64 (F, 3).
    """
    gii = load_surf_gifti(hippunfold_dir, subject_id, hemi, density,
                          space, label, surf_type)
    if gii is None:
        return None
    verts = _read_gifti_darray_from(gii, _INTENT_POINTSET)
    faces = _read_gifti_darray_from(gii, _INTENT_TRIANGLE)
    if verts is None or faces is None:
        # Fall back to positional (darray[0]=points, darray[1]=triangles).
        verts = np.asarray(gii.darrays[0].data, dtype=np.float64)
        faces = np.asarray(gii.darrays[1].data, dtype=np.int64)
    return verts.astype(np.float64), faces.astype(np.int64)


def _read_gifti_darray_from(gii, intent: int) -> Optional[np.ndarray]:
    for d in gii.darrays:
        if int(d.intent) == intent:
            return np.asarray(d.data)
    return None


# ── Bilateral CIFTI dscalar (L+R concatenated) ───────────────────────────────

def load_bilateral_dscalar(
    hippunfold_dir: Union[str, Path],
    subject_id: Union[int, str],
    density: str = "8k",
    metric: str = "thickness",
    label: str = "hipp",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load a bilateral CIFTI dscalar and split it into (L, R) per-vertex arrays.

    HippUnfold CIFTI dscalars concatenate the two hemispheres (L then R), so a
    den-8k file has 2 x 8192 = 16384 columns.  We split by the CIFTI brain-model
    axis when available, otherwise fall back to an even halving.

    Returns
    -------
    (left, right) : tuple of np.ndarray or (None, None)
    """
    p = find_hippunfold_file(
        hippunfold_dir, subject_id, suffix=metric,
        required={"den": density, "label": label},
        extensions=(".dscalar.nii",),
    )
    if p is None:
        return None, None

    cif = nib.load(str(p))
    data = np.asarray(cif.get_fdata()).ravel()

    # Try to split using the CIFTI brain-model axis structures.
    try:
        axis = cif.header.get_axis(1)
        left_idx, right_idx = None, None
        for name, idx, _struct in axis.iter_structures():
            if "LEFT" in str(name).upper():
                left_idx = idx
            elif "RIGHT" in str(name).upper():
                right_idx = idx
        if left_idx is not None and right_idx is not None:
            return data[left_idx].astype(np.float64), data[right_idx].astype(np.float64)
    except Exception:  # noqa: BLE001 - axis introspection is best-effort
        pass

    half = data.size // 2
    return data[:half].astype(np.float64), data[half:].astype(np.float64)


# ── QC manifest ──────────────────────────────────────────────────────────────

def build_subject_manifest(
    hippunfold_dir: Union[str, Path],
    subjects: List[Union[int, str]],
    atlases: Optional[List[str]] = None,
    density: str = "8k",
    metrics: Tuple[str, ...] = ("thickness", "curvature", "gyrification"),
    label: str = "hipp",
) -> pd.DataFrame:
    """Build a per-subject x per-hemisphere QC manifest.

    Columns: ``subject, hemi, n_vertices, has_<metric>..., has_subfields_<atlas>...,
    has_laplace_AP, has_midthickness``.

    Parameters
    ----------
    hippunfold_dir : path
    subjects : list of int/str
    atlases : list of str or None
        Subfield atlases to probe (default ``['multihist7']``).
    density : str
    metrics : tuple of str
    label : str
    """
    if atlases is None:
        atlases = ["multihist7"]

    rows: List[Dict] = []
    for sid in subjects:
        for hemi in ("L", "R"):
            row: Dict = {"subject": _sub_str(sid), "hemi": hemi}
            n_vtx = 0
            for m in metrics:
                v = load_shape_metric(hippunfold_dir, sid, hemi, density, m, label)
                row[f"has_{m}"] = v is not None
                if v is not None and m == "thickness":
                    n_vtx = len(v)
            row["n_vertices"] = n_vtx
            for atlas in atlases:
                lbl, _ = load_subfield_labels(hippunfold_dir, sid, hemi,
                                              density, atlas, label)
                row[f"has_subfields_{atlas}"] = lbl is not None
            _, kind = load_laplace_coords(hippunfold_dir, sid, hemi,
                                          density, "AP", label)
            row["has_laplace_AP"] = (kind == "vertex")
            surf = load_surf_gifti(hippunfold_dir, sid, hemi, density,
                                   "T1w", label, "midthickness")
            row["has_midthickness"] = surf is not None
            rows.append(row)
    return pd.DataFrame(rows)
