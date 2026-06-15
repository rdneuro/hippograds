"""
hippmtlegrads.cache
===================
Disk-backed caching layer for the hippocampal gradient pipeline, with an
auditable, self-invalidating manifest.

Motivation
----------
Re-running the full pipeline from scratch (the point of this rebuild) is
expensive: loading 124 subjects x 2 hemispheres x several morphometry metrics,
building vertex x vertex covariance matrices, fitting diffusion-map embeddings,
and running thousands of permutations.  Most of that work is deterministic
given a fixed configuration, so it should be computed once and reused — but
*only while the configuration that produced it is unchanged*.  A stale cache
silently feeding old gradients into a new analysis is exactly the kind of
correctness failure this project is trying to avoid.

Design
------
Every cache entry records a **fingerprint**: a short hash of the configuration
fields that affect its value.  On read, the entry is returned only if its
stored fingerprint matches the current one; otherwise it is treated as a miss
and recomputed.  The mapping of entry -> fingerprint -> file -> shapes ->
timestamp lives in ``manifest.json`` next to the data, so a reviewer (or you,
six months from now) can audit exactly what was cached, under what config, and
when.

What is cached (and the per-subject vs. group distinction)
----------------------------------------------------------
The diffusion-map gradient is a **group-level** embedding of a covariance
matrix, so its eigenvectors/eigenvalues are group-level objects (one set per
ipsi / contra / L / R / atlas).  The genuinely **per-subject** objects are the
morphometry descriptors and the projected gradient scores.  The cache reflects
this:

    cache/
      manifest.json
      descriptors/sub-NNN.npz     # per subject: L_thickness, R_curvature, ...
      embedding/<name>.npz        # group: cov, gradients_, lambdas_ (+ meta)
      scores/<name>.npy           # per subject x component
      arrays/<name>.npy|.npz      # anything else (t-maps, validation, ...)

Layout
------
The class is stateful (root dir, current fingerprint, in-memory manifest) and
its methods must run in sequence relative to one another, so a class is
justified here (per the project's "OOP only when stateful" rule).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd

# Config keys whose values define a cache entry's validity.  If any of these
# change, every entry whose fingerprint depended on them is invalidated.
DEFAULT_FINGERPRINT_KEYS: tuple = (
    "density", "label", "atlases", "n_components", "kernel", "sparsity",
    "random_state", "cov_confounds", "metric", "fisher_z",
    "threshold_negative", "normalise", "hippunfold_version", "exclude_subjects",
)


def _json_default(obj: Any) -> Any:
    """Make numpy scalars / arrays JSON-serialisable for the manifest."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def fingerprint_config(config: Dict[str, Any],
                       keys: tuple = DEFAULT_FINGERPRINT_KEYS) -> str:
    """Return a short, stable hash of the fingerprint-relevant config subset.

    Parameters
    ----------
    config : dict
        The pipeline configuration (e.g. ``CFG``).
    keys : tuple of str
        Which config keys participate in the fingerprint.

    Returns
    -------
    str
        12-character hex digest.  Identical inputs -> identical digest across
        machines and Python sessions (uses sorted JSON, not ``hash()``).
    """
    sub = {k: config.get(k) for k in keys}
    blob = json.dumps(sub, sort_keys=True, default=_json_default)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


class GradientCache:
    """Disk-backed, fingerprint-validated cache for the gradient pipeline.

    Parameters
    ----------
    cache_dir : path
        Root directory for cached artefacts (created if absent).
    config : dict
        Pipeline configuration; the fingerprint-relevant subset is hashed.
    fingerprint_keys : tuple of str, optional
        Override which config keys define cache validity.
    verbose : bool
        Print HIT / MISS / SAVE lines.

    Attributes
    ----------
    root : Path
    fingerprint : str
        Current config fingerprint.
    manifest : dict
        ``{key: {fingerprint, file, kind, shapes, saved_at}}``.
    """

    def __init__(
        self,
        cache_dir: Union[str, Path],
        config: Dict[str, Any],
        fingerprint_keys: tuple = DEFAULT_FINGERPRINT_KEYS,
        verbose: bool = True,
    ) -> None:
        self.root = Path(cache_dir)
        for sub in ("descriptors", "embedding", "scores", "arrays"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.config = config
        self.fingerprint_keys = fingerprint_keys
        self.fingerprint = fingerprint_config(config, fingerprint_keys)
        self.verbose = verbose
        self.manifest_path = self.root / "manifest.json"
        self.manifest: Dict[str, Dict] = self._load_manifest()

    # ── manifest persistence ──────────────────────────────────────────────────
    def _load_manifest(self) -> Dict[str, Dict]:
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path) as fh:
                    return json.load(fh)
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save_manifest(self) -> None:
        tmp = self.manifest_path.with_suffix(".json.tmp")
        with open(tmp, "w") as fh:
            json.dump(self.manifest, fh, indent=2, default=_json_default)
        tmp.replace(self.manifest_path)  # atomic on POSIX

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    # ── validity ──────────────────────────────────────────────────────────────
    def is_valid(self, key: str, extra_fingerprint: Optional[str] = None) -> bool:
        """True iff a cached entry exists, its file is present, and its
        fingerprint matches the current config (+ optional extra)."""
        rec = self.manifest.get(key)
        if rec is None:
            return False
        if not (self.root / rec["file"]).exists():
            return False
        want = self.fingerprint if extra_fingerprint is None \
            else f"{self.fingerprint}+{extra_fingerprint}"
        return rec.get("fingerprint") == want

    def _record(self, key: str, relfile: str, kind: str,
                shapes: Dict[str, Any], extra_fingerprint: Optional[str]) -> None:
        fp = self.fingerprint if extra_fingerprint is None \
            else f"{self.fingerprint}+{extra_fingerprint}"
        self.manifest[key] = {
            "fingerprint": fp,
            "file": relfile,
            "kind": kind,
            "shapes": shapes,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save_manifest()

    # ── low-level put/get ──────────────────────────────────────────────────────
    def put_npz(self, key: str, subdir: str = "arrays",
                extra_fingerprint: Optional[str] = None, **arrays: np.ndarray) -> None:
        """Save several named arrays under ``key`` as a compressed ``.npz``."""
        relfile = f"{subdir}/{key}.npz"
        np.savez_compressed(self.root / relfile, **arrays)
        shapes = {k: list(np.asarray(v).shape) for k, v in arrays.items()}
        self._record(key, relfile, "npz", shapes, extra_fingerprint)
        self._log(f"  [cache] SAVE {key}  ({', '.join(shapes)})")

    def get_npz(self, key: str) -> Dict[str, np.ndarray]:
        """Load all arrays saved under ``key`` (returns a dict)."""
        rec = self.manifest[key]
        with np.load(self.root / rec["file"], allow_pickle=False) as npz:
            return {k: npz[k] for k in npz.files}

    def put_npy(self, key: str, array: np.ndarray, subdir: str = "arrays",
                extra_fingerprint: Optional[str] = None) -> None:
        """Save a single array under ``key`` as ``.npy``."""
        relfile = f"{subdir}/{key}.npy"
        np.save(self.root / relfile, np.asarray(array))
        self._record(key, relfile, "npy",
                     {"array": list(np.asarray(array).shape)}, extra_fingerprint)
        self._log(f"  [cache] SAVE {key}  {np.asarray(array).shape}")

    def get_npy(self, key: str) -> np.ndarray:
        """Load a single array saved under ``key``."""
        return np.load(self.root / self.manifest[key]["file"], allow_pickle=False)

    # ── checkpoint helper (the main entry point) ───────────────────────────────
    def checkpoint(
        self,
        key: str,
        compute_fn: Callable[[], Union[np.ndarray, Dict[str, np.ndarray]]],
        kind: str = "npz",
        subdir: str = "arrays",
        extra_fingerprint: Optional[str] = None,
    ) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """Return cached value if valid, else compute, persist, and return it.

        Parameters
        ----------
        key : str
            Cache key (also the filename stem).
        compute_fn : callable
            Zero-argument callable returning either a single ndarray (``kind=
            'npy'``) or a dict of named ndarrays (``kind='npz'``).
        kind : {'npz', 'npy'}
        subdir : str
            Sub-directory under the cache root.
        extra_fingerprint : str or None
            Extra hash mixed into validity (e.g. a list of subject IDs that the
            entry depends on but that is not in the config fingerprint).

        Returns
        -------
        np.ndarray or dict of np.ndarray
        """
        if self.is_valid(key, extra_fingerprint):
            self._log(f"  [cache] HIT  {key}")
            return self.get_npz(key) if kind == "npz" else self.get_npy(key)

        self._log(f"  [cache] MISS {key} — computing…")
        value = compute_fn()
        if kind == "npz":
            if not isinstance(value, dict):
                raise TypeError(f"checkpoint(kind='npz') expects a dict from "
                                f"compute_fn, got {type(value).__name__}")
            self.put_npz(key, subdir=subdir, extra_fingerprint=extra_fingerprint, **value)
        else:
            self.put_npy(key, np.asarray(value), subdir=subdir,
                         extra_fingerprint=extra_fingerprint)
        return value

    # ── per-subject descriptor convenience ─────────────────────────────────────
    def save_subject_descriptors(
        self, subject: str, descriptors: Dict[str, np.ndarray],
        extra_fingerprint: Optional[str] = None,
    ) -> None:
        """Persist one subject's per-vertex descriptors.

        Parameters
        ----------
        subject : str
            ``'sub-NNN'``.
        descriptors : dict
            e.g. ``{'L_thickness': arr, 'R_thickness': arr, 'L_curvature': ...}``.
        """
        self.put_npz(subject, subdir="descriptors",
                     extra_fingerprint=extra_fingerprint, **descriptors)

    def load_subject_descriptors(self, subject: str) -> Optional[Dict[str, np.ndarray]]:
        """Load one subject's descriptors, or None if absent/invalid."""
        if not self.is_valid(subject):
            return None
        return self.get_npz(subject)

    def has_subject_descriptors(self, subject: str) -> bool:
        return self.is_valid(subject)

    # ── introspection ──────────────────────────────────────────────────────────
    def summary(self) -> pd.DataFrame:
        """Return a tidy table of all cache entries for auditing."""
        rows = []
        for key, rec in sorted(self.manifest.items()):
            rows.append({
                "key": key,
                "kind": rec.get("kind"),
                "valid_now": rec.get("fingerprint", "").startswith(self.fingerprint),
                "file": rec.get("file"),
                "shapes": rec.get("shapes"),
                "saved_at": rec.get("saved_at"),
            })
        return pd.DataFrame(rows)

    def clear(self, subdir: Optional[str] = None) -> int:
        """Delete cached files (optionally only one subdir) and prune manifest.

        Returns the number of files removed.
        """
        removed = 0
        for key in list(self.manifest):
            relfile = self.manifest[key]["file"]
            if subdir is not None and not relfile.startswith(f"{subdir}/"):
                continue
            fpath = self.root / relfile
            if fpath.exists():
                fpath.unlink()
                removed += 1
            del self.manifest[key]
        self._save_manifest()
        self._log(f"  [cache] cleared {removed} files"
                  f"{'' if subdir is None else f' from {subdir}/'}")
        return removed
