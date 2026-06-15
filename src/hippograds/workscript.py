# %% ═══════════════════════════════════════════════════════════════════════
#  workscript.py — MTLE-HS Hippocampal Structural Gradients (HippUnfold v2.0)
#  ═══════════════════════════════════════════════════════════════════════════
#
#  SPYDER USAGE
#  ─────────────
#  Each `# %%` cell is one independent step. Run with Ctrl+Enter (stay) or
#  Shift+Enter (advance). Variables persist in the Spyder namespace between
#  cells — a crash in a late cell does not undo an early one. Every heavy step
#  is checkpointed to disk (hippmtlegrads.cache), so re-running a cell is cheap
#  once its inputs are unchanged, and changing a computation-relevant config key
#  automatically invalidates the affected cache entries.
#
#  CELL MAP                              Cache?   Typical runtime
#  ──────────                            ──────   ───────────────
#  Cell 0  Imports & config               —       < 1 s   ← run first after restart
#  Cell 1  Cohort, side (side.txt), meta  —       < 1 s
#  Cell 2  QC manifest                     ✓       5–30 s
#  Cell 3  Load + cache descriptors        ✓       1–4 min  (thick/curv/gyr × L/R)
#  Cell 4  Structural covariance           ✓       2–15 min
#  Cell 5  Gradients (diffusion maps)       ✓      1–5 min
#  Cell 6  Per-subject gradient scores      ✓      < 1 min
#  Cell 7  Ipsi vs contra                   ✓      3–10 min
#  Cell 8  HS-L vs HS-R                      ✓     3–10 min
#  Cell 9  Variance-explained (G1 VE asym)   —     < 1 s
#  Cell 10 Duration / HADS correlations      ✓     3–10 min
#  Cell 11 Vertex t-maps + asymmetry          ✓    5–15 min
#  Cell 12 Laplace spatial validation (v2!)    ✓   2–8 min
#  Cell 13 Multi-metric sensitivity (curv/gyr) ✓   5–20 min
#  Cell 14 Subfield robustness (multihist7)     —  < 1 min
#  Cell 15 Tables                               —  < 1 s
#  Cell 16 Figures  (viz — rewritten separately)—  1–5 min
#  Cell 17 Summary                              —  < 1 s

# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 0  Imports & configuration   ← run first after every restart
# ═══════════════════════════════════════════════════════════════════════════
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Locate the hippmtlegrads package (parent of this file, or its parent).
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent, _here.parent.parent):
    if (_cand / "hippmtlegrads" / "__init__.py").exists():
        sys.path.insert(0, str(_cand)); break
import hippmtlegrads as hg
from hippmtlegrads import cohort, io as hio
from hippmtlegrads.cache import GradientCache

# ── rich progress (graceful fallback if rich is absent) ──────────────────────
try:
    from rich.progress import (Progress, SpinnerColumn, BarColumn, TextColumn,
                               TimeElapsedColumn, MofNCompleteColumn)
    from rich.console import Console
    _RICH = True
    _console = Console()
except ImportError:  # pragma: no cover
    _RICH = False
    _console = None

def progress_iter(iterable, description: str, total: Optional[int] = None):
    """Yield from `iterable` with a rich progress bar (or plain fallback)."""
    items = list(iterable)
    total = total if total is not None else len(items)
    if _RICH:
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                      BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                      console=_console, transient=False) as prog:
            task = prog.add_task(description, total=total)
            for it in items:
                yield it
                prog.advance(task)
    else:
        print(f"{description} (0/{total})", flush=True)
        for i, it in enumerate(items, 1):
            yield it
            if i % max(1, total // 20) == 0 or i == total:
                print(f"  …{i}/{total}", flush=True)

def rule(title: str) -> None:
    if _RICH: _console.rule(f"[bold cyan]{title}")
    else: print("\n" + "=" * 64 + f"\n{title}\n" + "=" * 64)

# ── Edit paths here before running ──────────────────────────────────────────
CFG: dict = {
    # --- data sources ---
    "hippunfold_dir":  "/media/rdx/disk3/hippunfold/hippunfold",
    "side_file":       "/path/to/cepesc_side.txt",   # 0=L-MTLE, 1=R-MTLE (124 vals)
    "metadata_csv":    "/path/to/metadata.csv",      # clinical covars (age/dur/HADS)
    "output_dir":      "/path/to/hippmtlegrads_results",
    # --- cohort ---
    "n_total":         125,        # CEPESC full cohort size before exclusion
    "exclude_subjects": [32],      # sub-032 dropped per protocol
    # --- HippUnfold v2.0 conventions ---
    "hippunfold_version": "2.0",
    "density":         "8k",       # v2.0: 8192 hipp vtx/hemi (≈ v1 0p5mm)
    "label":           "hipp",
    "atlases":         ["multihist7"],   # supplementary subfield analysis
    "exclude_subfield_nodes": ["Cyst"],  # Cyst is a pathology marker, not a subfield
    # --- descriptors ---
    "metric":          "thickness",                   # PRIMARY
    "extra_metrics":   ["curvature", "gyrification"],  # sensitivity (Cell 13)
    # --- gradient embedding ---
    "n_components":    5,
    "kernel":          "normalized_angle",
    "sparsity":        0.9,
    "random_state":    42,
    "fisher_z":        True,
    "threshold_negative": True,
    "normalise":       True,
    # --- confounds ---
    # cov_confounds applied BEFORE covariance → must cover ALL subjects; leave []
    # because age is only available for the clinical subset.
    "cov_confounds":      [],
    "clinical_confounds": ["age"],   # applied within correlate_* (subset-safe)
    # --- inference ---
    "n_permutations":  1_000,        # bump to 10_000 for the final paper run
    "n_spins":         3_000,        # bump to 5_000 for the final paper run
    "smooth_fwhm":     0.0,          # 0 = no smoothing (needs wb_command otherwise)
    "n_jobs":         -1,
    # --- output ---
    "save_formats":   ["pdf", "png"],
    "dpi":             300,
}

Path(CFG["output_dir"]).mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path(CFG["output_dir"]) / "results"; RESULTS_DIR.mkdir(exist_ok=True)
CACHE = GradientCache(Path(CFG["output_dir"]) / "cache", CFG, verbose=True)

def _save_fig(fig, name: str) -> None:
    d = Path(CFG["output_dir"]) / "figures"; d.mkdir(parents=True, exist_ok=True)
    for fmt in CFG["save_formats"]:
        fig.savefig(d / f"{name}.{fmt}", dpi=CFG["dpi"], bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)

print(f"Cell 0 done — config loaded. cache fingerprint = {CACHE.fingerprint}")
print(f"  hippunfold_dir : {CFG['hippunfold_dir']}")
print(f"  output_dir     : {CFG['output_dir']}")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 1  Cohort discovery, side assignment, clinical metadata
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 1 — Cohort & side")

subjects = cohort.discover_subjects(CFG["hippunfold_dir"], exclude=CFG["exclude_subjects"])
side_vals = cohort.load_side_file(CFG["side_file"])
side_map  = cohort.build_side_map(side_vals, exclude=CFG["exclude_subjects"],
                                  n_total=CFG["n_total"])
sides_all, missing = cohort.assign_sides(subjects, side_map)

# Keep only subjects with a known side (side-dependent analyses require it).
keep = sides_all != ""
subjects = [s for s, k in zip(subjects, keep) if k]
hs_sides = sides_all[keep]
sub_strs = [hio._sub_str(s) for s in subjects]

# A stable fingerprint of the exact subject set (for subject-dependent caches).
import hashlib
SUBJ_FP = hashlib.sha1(json.dumps(subjects).encode()).hexdigest()[:8]

# Clinical covariates (age, duration, HADS) — side comes from side.txt above.
metadata_df = hg.load_metadata_csv(CFG["metadata_csv"])
_mi = metadata_df.set_index("subject")

def _load_col(col: str) -> np.ndarray:
    if col not in metadata_df.columns:
        return np.full(len(sub_strs), np.nan)
    return np.array([float(_mi.loc[s, col])
                     if (s in _mi.index and pd.notna(_mi.loc[s, col])) else np.nan
                     for s in sub_strs], dtype=float)

print(f"[cohort] N={len(subjects)}  HS-L={(hs_sides=='L').sum()}  HS-R={(hs_sides=='R').sum()}")
print(f"[cohort] subject-set fingerprint = {SUBJ_FP}")
print("Cell 1 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 2  QC manifest
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 2 — QC manifest")

# The manifest is a quick file-existence probe (the per-subject file index is
# memoised in io), so we just compute and write it — no binary caching needed.
manifest = hio.build_subject_manifest(
    CFG["hippunfold_dir"], subjects, atlases=CFG["atlases"],
    density=CFG["density"], metrics=tuple([CFG["metric"]] + CFG["extra_metrics"]),
    label=CFG["label"])
hg.export_results_table(manifest, RESULTS_DIR / "qc_manifest.tsv")

has_thick_L = manifest[(manifest.hemi == "L")][f"has_{CFG['metric']}"].values
has_thick_R = manifest[(manifest.hemi == "R")][f"has_{CFG['metric']}"].values
valid_mask = has_thick_L & has_thick_R          # require BOTH hemispheres
subjects_v = [s for s, v in zip(subjects, valid_mask) if v]
sub_strs_v = [hio._sub_str(s) for s in subjects_v]
hs_sides_v = hs_sides[valid_mask]
hs_L_v = hs_sides_v == "L"; hs_R_v = hs_sides_v == "R"
SUBJ_FP_V = hashlib.sha1(json.dumps(subjects_v).encode()).hexdigest()[:8]

print(f"[qc] {len(subjects_v)}/{len(subjects)} pass QC (both hemis present) — "
      f"HS-L={hs_L_v.sum()}, HS-R={hs_R_v.sum()}")
print("Cell 2 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 3  Load + cache per-subject descriptors (thickness / curvature / gyr)
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 3 — Descriptors (cached per subject)")

ALL_METRICS = [CFG["metric"]] + CFG["extra_metrics"]

def _load_all_descriptors() -> Dict[str, np.ndarray]:
    """Build {metric: {hemi: [n_subj × n_vtx]}} loading each subject once,
    caching every subject's per-vertex descriptors to disk."""
    # Determine n_vtx from the first available subject/hemi.
    store = {m: {"L": None, "R": None} for m in ALL_METRICS}
    rows = {(m, h): [] for m in ALL_METRICS for h in ("L", "R")}
    for sid in progress_iter(subjects_v, "Loading descriptors", len(subjects_v)):
        sub = hio._sub_str(sid)
        cached = CACHE.load_subject_descriptors(sub) if CACHE.has_subject_descriptors(sub) else None
        subj_pack: Dict[str, np.ndarray] = {}
        for m in ALL_METRICS:
            for h in ("L", "R"):
                key = f"{h}_{m}"
                if cached is not None and key in cached:
                    arr = cached[key]
                else:
                    arr = hio.load_shape_metric(CFG["hippunfold_dir"], sid, h,
                                                CFG["density"], m, CFG["label"])
                subj_pack[key] = arr if arr is not None else np.array([])
                rows[(m, h)].append(arr)
        if cached is None:
            # Only cache complete packs (skip empties to keep cache clean).
            packable = {k: v for k, v in subj_pack.items() if v.size > 0}
            if packable:
                CACHE.save_subject_descriptors(sub, packable, extra_fingerprint=CFG["density"])
    # Stack into matrices (NaN-fill ragged/missing).
    out: Dict[str, np.ndarray] = {}
    for m in ALL_METRICS:
        for h in ("L", "R"):
            lens = [len(a) for a in rows[(m, h)] if a is not None and len(a) > 0]
            n_vtx = int(np.bincount(lens).argmax()) if lens else 0
            M = np.full((len(subjects_v), n_vtx), np.nan)
            for i, a in enumerate(rows[(m, h)]):
                if a is not None and len(a) == n_vtx:
                    M[i] = a
            out[f"{m}_{h}"] = M
    return out

descriptors = _load_all_descriptors()
N_VTX = descriptors[f"{CFG['metric']}_L"].shape[1]
print(f"[descriptors] metrics={ALL_METRICS}, n_vertices/hemi={N_VTX}")
print(f"[descriptors] cached under {Path(CFG['output_dir'])/'cache'/'descriptors'}")
print("Cell 3 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 4  Structural covariance matrices (PRIMARY metric)
# ═══════════════════════════════════════════════════════════════════════════
rule(f"STEP 4 — Structural covariance [{CFG['metric']}]")

PRIMARY = CFG["metric"]
thick_L = descriptors[f"{PRIMARY}_L"]
thick_R = descriptors[f"{PRIMARY}_R"]

# Ipsi/contra: flip HS-R subjects' right hemisphere into HS-L orientation so the
# ipsilateral side is always anatomically comparable across patients.
ipsi_rows, contra_rows = [], []
for si, side in enumerate(hs_sides_v):
    if side == "L":
        ipsi_rows.append(thick_L[si]);  contra_rows.append(thick_R[si])
    else:
        ipsi_rows.append(hg.flip_hemi(thick_R[si], method="simple_reverse"))
        contra_rows.append(thick_L[si])
ipsi_matrix   = np.vstack(ipsi_rows)
contra_matrix = np.vstack(contra_rows)

_cov_kw = dict(normalise=CFG["normalise"], fisher_z=CFG["fisher_z"],
               threshold_negative=CFG["threshold_negative"])

def _cov(mat):
    return {"cov": hg.build_vertex_covariance(mat, confounds=None, **_cov_kw)}

cov_ipsi   = CACHE.checkpoint("cov_ipsi",   lambda: _cov(ipsi_matrix),
                              kind="npz", subdir="embedding", extra_fingerprint=SUBJ_FP_V)["cov"]
cov_contra = CACHE.checkpoint("cov_contra", lambda: _cov(contra_matrix),
                              kind="npz", subdir="embedding", extra_fingerprint=SUBJ_FP_V)["cov"]
cov_L = CACHE.checkpoint("cov_L", lambda: _cov(thick_L),
                         kind="npz", subdir="embedding", extra_fingerprint=SUBJ_FP_V)["cov"]
cov_R = CACHE.checkpoint("cov_R", lambda: _cov(thick_R),
                         kind="npz", subdir="embedding", extra_fingerprint=SUBJ_FP_V)["cov"]
print(f"[cov] ipsi={cov_ipsi.shape} contra={cov_contra.shape}")
print("Cell 4 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 5  Gradients (diffusion-map embedding) + cache eigenpairs
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 5 — Gradients")

_grad_kw = dict(kernel=CFG["kernel"], sparsity=CFG["sparsity"],
                random_state=CFG["random_state"], n_components=CFG["n_components"])

def _embed(cov, ref=None):
    gm = hg.compute_gradients(cov, align=ref, **_grad_kw)
    return {"gradients_": gm.gradients_.astype(np.float32),
            "lambdas_": gm.lambdas_.astype(np.float64)}

emb_ipsi   = CACHE.checkpoint("emb_ipsi",   lambda: _embed(cov_ipsi),
                              kind="npz", subdir="embedding", extra_fingerprint=SUBJ_FP_V)
grad_ipsi  = emb_ipsi["gradients_"]
emb_contra = CACHE.checkpoint("emb_contra", lambda: _embed(cov_contra, grad_ipsi),
                              kind="npz", subdir="embedding", extra_fingerprint=SUBJ_FP_V)
emb_L = CACHE.checkpoint("emb_L", lambda: _embed(cov_L),
                         kind="npz", subdir="embedding", extra_fingerprint=SUBJ_FP_V)
emb_R = CACHE.checkpoint("emb_R", lambda: _embed(cov_R, emb_L["gradients_"]),
                         kind="npz", subdir="embedding", extra_fingerprint=SUBJ_FP_V)

grad_contra = emb_contra["gradients_"]
lambdas_dict = {"Vertex ipsi": emb_ipsi["lambdas_"], "Vertex contra": emb_contra["lambdas_"]}
comp_labels = [f"G{i+1}" for i in range(CFG["n_components"])]
print(f"[gradients] ipsi {grad_ipsi.shape}; λ(ipsi)[:3]={np.round(emb_ipsi['lambdas_'][:3],4)}")
print("Cell 5 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 6  Per-subject gradient scores (single ipsi reference space)
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 6 — Gradient scores")
# Both ipsi and contra are projected onto the SAME (ipsilateral) gradient axes
# and normalised with the SAME mean/std, so scores_ipsi[i]-scores_contra[i] is a
# meaningful within-subject contrast (separate spaces would force trivial p=1).
_mu  = np.nanmean(ipsi_matrix, axis=0)
_std = np.nanstd(ipsi_matrix, axis=0)

def _scores():
    si = hg.extract_individual_scores(grad_ipsi, ipsi_matrix, _mu, _std)
    sc = hg.extract_individual_scores(grad_ipsi, contra_matrix, _mu, _std)
    return {"ipsi": si.astype(np.float64), "contra": sc.astype(np.float64)}

_sc = CACHE.checkpoint("scores", _scores, kind="npz", subdir="scores",
                       extra_fingerprint=SUBJ_FP_V)
scores_ipsi, scores_contra = _sc["ipsi"], _sc["contra"]
print(f"[scores] ipsi={scores_ipsi.shape} contra={scores_contra.shape}")
print("Cell 6 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 7  Ipsi vs contralateral comparison
# ═══════════════════════════════════════════════════════════════════════════
rule(f"STEP 7 — Ipsi vs contra (n={len(subjects_v)})")
ipsi_contra_df = hg.ipsi_contra_comparison(
    scores_ipsi, scores_contra, labels=comp_labels,
    n_permutations=CFG["n_permutations"], seed=CFG["random_state"], n_jobs=CFG["n_jobs"])
hg.export_results_table(ipsi_contra_df, RESULTS_DIR / "ipsi_contra_comparison.tsv")
print(ipsi_contra_df.to_string(index=False))
print("Cell 7 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 8  HS-L vs HS-R comparison
# ═══════════════════════════════════════════════════════════════════════════
rule(f"STEP 8 — HS-L (n={hs_L_v.sum()}) vs HS-R (n={hs_R_v.sum()})")
hs_side_df = hg.hs_side_comparison(
    scores_ipsi[hs_L_v], scores_ipsi[hs_R_v], labels=comp_labels,
    n_permutations=CFG["n_permutations"], seed=CFG["random_state"], n_jobs=CFG["n_jobs"])
hg.export_results_table(hs_side_df, RESULTS_DIR / "hs_side_comparison.tsv")
print(hs_side_df.to_string(index=False))
print("Cell 8 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 9  Variance explained  (the G1 VE-asymmetry headline)
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 9 — Variance explained")
ve_rows = []
for lbl, lam in lambdas_dict.items():
    ve = hg.variance_explained(lam)
    for ci in range(CFG["n_components"]):
        ve_rows.append({"Level": lbl, "Component": f"G{ci+1}",
                        "lambda": round(float(lam[ci]), 5),
                        "VE_%": round(float(ve[ci] * 100), 2),
                        "CumVE_%": round(float(ve[:ci + 1].sum() * 100), 2)})
ve_df = pd.DataFrame(ve_rows)
hg.export_results_table(ve_df, RESULTS_DIR / "variance_explained.tsv")
_g1i = ve_df[(ve_df.Level == "Vertex ipsi") & (ve_df.Component == "G1")]["VE_%"].iloc[0]
_g1c = ve_df[(ve_df.Level == "Vertex contra") & (ve_df.Component == "G1")]["VE_%"].iloc[0]
print(f"[VE] G1 ipsi={_g1i:.1f}%  contra={_g1c:.1f}%  Δ={_g1i-_g1c:+.1f} pp "
      f"(ipsi more unidimensional if Δ>0)")
print("Cell 9 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 10  Duration / HADS correlations (clinical subset)
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 10 — Duration / HADS")
duration_v = _load_col("duration"); age_v = _load_col("age")
hadsa_v = _load_col("hadsa"); hadsd_v = _load_col("hadsd")
n_dur = int(np.isfinite(duration_v).sum())
n_hads = int((np.isfinite(hadsa_v) & np.isfinite(hadsd_v)).sum())

def _conf(cols):
    cols = [c for c in cols if c in metadata_df.columns]
    if not cols: return None
    return np.column_stack([_load_col(c) for c in cols])

duration_df = hads_df = pd.DataFrame()
if n_dur >= 10:
    duration_df = hg.correlate_with_duration(
        scores_ipsi, duration_v, confounds=_conf(CFG["clinical_confounds"]),
        labels=comp_labels, n_permutations=CFG["n_permutations"],
        seed=CFG["random_state"], n_jobs=CFG["n_jobs"])
    hg.export_results_table(duration_df, RESULTS_DIR / "duration_correlations.tsv")
    print(f"[duration] n={n_dur}\n", duration_df.to_string(index=False))
if n_hads >= 10:
    hads_df = hg.correlate_with_hads(
        scores_ipsi, hadsa_v, hadsd_v,
        confounds=_conf(CFG["clinical_confounds"] + ["duration"]),
        labels=comp_labels, n_permutations=CFG["n_permutations"],
        seed=CFG["random_state"], n_jobs=CFG["n_jobs"])
    hg.export_results_table(hads_df, RESULTS_DIR / "hads_correlations.tsv")
    print(f"[HADS] n={n_hads}\n", hads_df.to_string(index=False))
print("Cell 10 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 11  Vertex-wise t-maps + gradient asymmetry index
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 11 — Vertex t-maps + asymmetry")
def _tmap():
    vs = hg.vertex_group_tmap(ipsi_matrix, contra_matrix,
                              n_permutations=min(2000, CFG["n_permutations"]),
                              cluster_threshold=2.0, seed=CFG["random_state"],
                              n_jobs=CFG["n_jobs"])
    return {"t_map": vs["t_map"], "cluster_perm_p": vs["cluster_perm_p"],
            "significant_mask": vs["significant_mask"].astype(np.int8)}
vtx = CACHE.checkpoint("vertex_tmap", _tmap, kind="npz", subdir="arrays",
                       extra_fingerprint=SUBJ_FP_V)
li = hg.gradient_asymmetry_index(grad_ipsi, grad_contra)
CACHE.put_npy("asymmetry_index", li, subdir="arrays", extra_fingerprint=SUBJ_FP_V)
print(f"[vertex] significant vertices: {vtx['significant_mask'].mean()*100:.1f}%")
print("Cell 11 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 12  Laplace SPATIAL validation (v2.0 per-vertex shape.gii)
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 12 — Laplace spatial validation")
# v2.0 Laplace AP/PD are per-vertex on the SAME mesh as the gradients → a true
# spatial correlation, no resampling. We read the first subject that has them.
lap_ap = lap_pd = None
for sid in subjects_v[:10]:
    ap, kap = hio.load_laplace_coords(CFG["hippunfold_dir"], sid, "L",
                                      CFG["density"], "AP", CFG["label"])
    pd_, kpd = hio.load_laplace_coords(CFG["hippunfold_dir"], sid, "L",
                                       CFG["density"], "PD", CFG["label"])
    if kap == "vertex" and ap is not None and len(ap) == grad_ipsi.shape[0]:
        lap_ap, lap_pd = ap, (pd_ if kpd == "vertex" else None); break

if lap_ap is not None:
    validation_df = hg.validate_with_laplace(
        grad_ipsi, lap_ap, lap_pd, n_permutations=CFG["n_spins"], method="spearman")
    hg.export_results_table(validation_df, RESULTS_DIR / "laplace_validation.tsv")
    print(validation_df.to_string(index=False))
else:
    validation_df = pd.DataFrame()
    print("[validation] No vertex-aligned Laplace coords found — skipping.")
print("Cell 12 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 13  Multi-metric sensitivity (curvature, gyrification)
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 13 — Multi-metric sensitivity")
# Same pipeline (covariance → gradients → ipsi/contra + HS-L/R), for each extra
# metric. Results are tabulated for the supplement; publish only if informative.
sens_rows = []
for m in CFG["extra_metrics"]:
    mL, mR = descriptors[f"{m}_L"], descriptors[f"{m}_R"]
    ip, co = [], []
    for si, side in enumerate(hs_sides_v):
        if side == "L": ip.append(mL[si]); co.append(mR[si])
        else: ip.append(hg.flip_hemi(mR[si], method="simple_reverse")); co.append(mL[si])
    ip, co = np.vstack(ip), np.vstack(co)
    cvi = CACHE.checkpoint(f"cov_ipsi_{m}", lambda ip=ip: {"cov": hg.build_vertex_covariance(ip, **_cov_kw)},
                           kind="npz", subdir="embedding", extra_fingerprint=f"{m}+{SUBJ_FP_V}")["cov"]
    gmi = CACHE.checkpoint(f"emb_ipsi_{m}", lambda cvi=cvi: _embed(cvi),
                           kind="npz", subdir="embedding", extra_fingerprint=f"{m}+{SUBJ_FP_V}")
    g = gmi["gradients_"]
    mu, sd = np.nanmean(ip, 0), np.nanstd(ip, 0)
    s_ip = hg.extract_individual_scores(g, ip, mu, sd)
    s_co = hg.extract_individual_scores(g, co, mu, sd)
    icd = hg.ipsi_contra_comparison(s_ip, s_co, labels=comp_labels,
                                    n_permutations=CFG["n_permutations"],
                                    seed=CFG["random_state"], n_jobs=CFG["n_jobs"])
    hsd = hg.hs_side_comparison(s_ip[hs_L_v], s_ip[hs_R_v], labels=comp_labels,
                                n_permutations=CFG["n_permutations"],
                                seed=CFG["random_state"], n_jobs=CFG["n_jobs"])
    r_ic = icd.iloc[0]; r_hs = hsd.iloc[0]
    sens_rows.append({"metric": m,
                      "G1_ipsi_contra_d": round(float(r_ic["effect_size_d"]), 3),
                      "G1_ipsi_contra_pfdr": round(float(r_ic["p_fdr"]), 4),
                      "G1_HSLR_pfdr": round(float(r_hs.get("p_fdr", np.nan)), 4),
                      "VE_G1_%": round(float(hg.variance_explained(gmi["lambdas_"])[0]*100), 2)})
sensitivity_df = pd.DataFrame(sens_rows)
if len(sensitivity_df):
    hg.export_results_table(sensitivity_df, RESULTS_DIR / "multimetric_sensitivity.tsv")
    print(sensitivity_df.to_string(index=False))
print("Cell 13 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 14  Subfield robustness (multihist7, supplementary)
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 14 — Subfield robustness (multihist7)")
subfield_df = pd.DataFrame()
vol_df = hio.load_subfield_volumes(CFG["hippunfold_dir"], subjects_v,
                                   atlas=CFG["atlases"][0])
if len(vol_df):
    vol_df = vol_df[~vol_df["label"].isin(CFG["exclude_subfield_nodes"])]
    cov_sf, node_labels = hg.build_subfield_covariance(
        vol_df, atlas=CFG["atlases"][0], normalise_by_total=True,
        fisher_z=CFG["fisher_z"], threshold_negative=CFG["threshold_negative"])
    gm_sf = hg.compute_gradients(cov_sf, kernel=CFG["kernel"], sparsity=0.0,
                                 random_state=CFG["random_state"],
                                 n_components=min(CFG["n_components"], cov_sf.shape[0]-1))
    subfield_df = pd.DataFrame({"node": node_labels,
                                "G1": gm_sf.gradients_[:, 0],
                                "G2": gm_sf.gradients_[:, 1] if gm_sf.gradients_.shape[1] > 1 else np.nan})
    hg.export_results_table(subfield_df, RESULTS_DIR / "subfield_gradient_multihist7.tsv")
    print(subfield_df.to_string(index=False))
else:
    print("[subfield] No volumes found — skipping.")
print("Cell 14 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 15  Tables
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 15 — Tables")
demo = hg.build_demographics_table(metadata_df, clinical_only=False)
hg.export_results_table(demo, RESULTS_DIR / "table1_demographics.tsv")
print("Table 1 (demographics) written.")
print("Variance-explained table written (Cell 9).")
print("Cell 15 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 16  Figures   (viz.py is being rewritten in the next stage)
# ═══════════════════════════════════════════════════════════════════════════
rule("STEP 16 — Figures")
print("[figures] viz.py rewrite pending (hipplots / neuro-brainplots / vedo).")
print("          Core numerical results above are final and cached.")
print("Cell 16 done.")


# %% ═══════════════════════════════════════════════════════════════════════
#  CELL 17  Summary
# ═══════════════════════════════════════════════════════════════════════════
rule("PIPELINE COMPLETE")
print(f"Outputs → {CFG['output_dir']}")
print(f"Cohort: n={len(subjects_v)} (HS-L={hs_L_v.sum()}, HS-R={hs_R_v.sum()}); "
      f"duration n={n_dur}; HADS n={n_hads}")
if len(ipsi_contra_df):
    r = ipsi_contra_df.iloc[0]
    print(f"G1 ipsi vs contra: Δ={r['mean_diff']:.3f}, d={r['effect_size_d']:.2f}, "
          f"p_fdr={r['p_fdr']:.4f}")
if len(hs_side_df):
    r = hs_side_df.iloc[0]
    print(f"G1 HS-L vs HS-R:   p_fdr={r.get('p_fdr', np.nan):.4f}")
print(f"G1 VE asymmetry:   ipsi {_g1i:.1f}% vs contra {_g1c:.1f}%")
print("\nCached artefacts:")
print(CACHE.summary().to_string(index=False))
print("\nVariables in Variable Explorer: subjects_v, hs_sides_v, descriptors,")
print("  cov_ipsi/contra/L/R, grad_ipsi/contra, scores_ipsi/contra, ipsi_contra_df,")
print("  hs_side_df, ve_df, duration_df, hads_df, vtx, validation_df, sensitivity_df")
print("\nMay your gradients be smooth and your p-values small. \U0001f9d9")
