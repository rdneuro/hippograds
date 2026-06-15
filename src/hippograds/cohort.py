"""
hippmtlegrads.cohort
====================
Subject discovery, exclusion, and hemisphere-of-sclerosis (side) assignment.

The single most consequence-laden piece of metadata in this study is the side
of hippocampal sclerosis per subject: it defines ipsilateral vs. contralateral
and the HS-L vs. HS-R contrast, i.e. the headline result.  This module makes
that assignment explicit, auditable, and fail-loud.

Authoritative side source
--------------------------
``cepesc_side.txt`` is a bare column of 0/1 values (0 = L-MTLE, 1 = R-MTLE)
with **no subject identifiers**.  Its ordering was reverse-engineered and
verified against the clean HADS ground truth (45/46 agreement; the single
discrepancy, sub-047, is surfaced as a QC flag): the file lists subjects
sub-001 ... sub-125 in ascending numeric order **with sub-032 excluded**,
giving 124 values.

To avoid any positional drift, ``build_side_map`` does NOT zip the file against
whatever happens to be on disk.  It zips it against the *canonical expected
numbering* (1..125 minus the excluded IDs) and asserts the lengths match.  The
resulting ``{subject_int: 'L'/'R'}`` dict is then looked up per discovered
subject, so a missing or extra HippUnfold folder can never silently shift the
labels.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

# Known QC discrepancy: cepesc_side.txt codes sub-047 as R, whereas the
# (internally 46/46-consistent) clinical HADS table codes it L.  The user
# elected to treat cepesc_side.txt as authoritative; this is recorded so it can
# be reported in Limitations and flipped with one edit if desired.
SIDE_QC_DISCREPANCIES: Dict[int, Dict[str, str]] = {
    47: {"side_txt": "R", "clinical_hads": "L",
         "note": "hildiceia_goncalves_vieira — side.txt authoritative per user"},
}


def discover_subjects(
    hippunfold_dir: Union[str, Path],
    exclude: Sequence[int] = (32,),
) -> List[int]:
    """Discover ``sub-NNN`` folders under a HippUnfold directory.

    Parameters
    ----------
    hippunfold_dir : path
        Root directory containing ``sub-XXX`` folders.
    exclude : sequence of int
        Subject numbers to drop (default ``(32,)`` per study protocol).

    Returns
    -------
    list of int
        Ascending subject numbers, with excluded IDs removed.
    """
    root = Path(hippunfold_dir)
    if not root.exists():
        raise FileNotFoundError(f"[cohort] HippUnfold dir not found: {root}")
    nums: List[int] = []
    for p in root.iterdir():
        if p.is_dir() and p.name.startswith("sub-"):
            tail = p.name[4:]
            if tail.isdigit():
                nums.append(int(tail))
    excl = set(int(e) for e in exclude)
    keep = sorted(n for n in nums if n not in excl)
    dropped = sorted(n for n in nums if n in excl)
    if dropped:
        print(f"[cohort] Excluding sub-{dropped} per protocol.")
    return keep


def load_side_file(path: Union[str, Path]) -> List[int]:
    """Read ``cepesc_side.txt`` into a list of 0/1 ints (0 = L, 1 = R).

    Parameters
    ----------
    path : path

    Returns
    -------
    list of int
    """
    raw = Path(path).read_text().replace("\r", "")
    vals = [int(tok) for tok in raw.split("\n") if tok.strip() != ""]
    bad = [v for v in vals if v not in (0, 1)]
    if bad:
        raise ValueError(f"[cohort] cepesc_side.txt contains non-0/1 values: {set(bad)}")
    return vals


def build_side_map(
    side_values: Sequence[int],
    exclude: Sequence[int] = (32,),
    n_total: int = 125,
) -> Dict[int, str]:
    """Map authoritative side values onto canonical subject numbers, fail-loud.

    The mapping is positional against the *canonical expected numbering*
    (``1..n_total`` minus ``exclude``), NOT against any on-disk listing, so a
    missing/extra folder cannot shift labels.

    Parameters
    ----------
    side_values : sequence of int
        0/1 values from ``cepesc_side.txt`` (0 = L, 1 = R), ordered as
        sub-001..sub-NNN ascending with ``exclude`` removed.
    exclude : sequence of int
        Subject numbers excluded from the file (default ``(32,)``).
    n_total : int
        Full cohort size before exclusion (CEPESC = 125).

    Returns
    -------
    dict {int: str}
        ``{subject_number: 'L' or 'R'}``.

    Raises
    ------
    ValueError
        If the number of side values does not match the canonical expected
        count (``n_total - len(exclude)``) — the guard against silent drift.
    """
    excl = set(int(e) for e in exclude)
    expected = [n for n in range(1, n_total + 1) if n not in excl]
    if len(side_values) != len(expected):
        raise ValueError(
            f"[cohort] cepesc_side.txt has {len(side_values)} values but the "
            f"canonical cohort expects {len(expected)} "
            f"(= {n_total} - {sorted(excl)}). Refusing to align — this would "
            f"shift every side label. Check the side file or the exclude list."
        )
    side_map = {num: ("R" if int(v) == 1 else "L")
                for num, v in zip(expected, side_values)}
    n_L = sum(1 for s in side_map.values() if s == "L")
    n_R = sum(1 for s in side_map.values() if s == "R")
    print(f"[cohort] Side map built: {len(side_map)} subjects  "
          f"(HS-L={n_L}, HS-R={n_R}).")
    for sub, qc in SIDE_QC_DISCREPANCIES.items():
        if sub in side_map:
            warnings.warn(
                f"[cohort] QC: sub-{sub:03d} side='{side_map[sub]}' from side.txt "
                f"but clinical HADS='{qc['clinical_hads']}' ({qc['note']}).",
                UserWarning, stacklevel=2,
            )
    return side_map


def assign_sides(
    subjects: Sequence[int],
    side_map: Dict[int, str],
) -> Tuple[np.ndarray, List[int]]:
    """Look up side per discovered subject; report any without a side.

    Parameters
    ----------
    subjects : sequence of int
        Discovered subject numbers.
    side_map : dict
        Output of :func:`build_side_map`.

    Returns
    -------
    sides : np.ndarray of str, shape (n_subjects,)
        ``'L'`` / ``'R'`` aligned with ``subjects``; ``''`` if unknown.
    missing : list of int
        Subjects with no side entry (excluded from side-dependent analyses).
    """
    sides = np.array([side_map.get(int(s), "") for s in subjects], dtype="<U1")
    missing = [int(s) for s, v in zip(subjects, sides) if v == ""]
    if missing:
        warnings.warn(
            f"[cohort] {len(missing)} discovered subjects have no side entry "
            f"and will be dropped from side-dependent analyses: {missing}",
            UserWarning, stacklevel=2,
        )
    return sides, missing
