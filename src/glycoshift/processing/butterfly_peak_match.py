"""Peak-level matching for MS2 butterfly plots."""

from __future__ import annotations

import numpy as np

from glycoshift.processing.feature_pairs import _abundance_ok

MATCH_NONE = 0
MATCH_EXACT = 1
MATCH_SHIFT = 2


def classify_butterfly_peaks(
    mz_light: np.ndarray,
    int_light: np.ndarray,
    mz_heavy: np.ndarray,
    int_heavy: np.ndarray,
    *,
    mz_tol_da: float,
    abundance_ratio_max: float,
    shift_da: float,
    shift_tol_da: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Classify centroid peaks for butterfly coloring.

    Phase 1: exact m/z matches within tolerance and abundance ratio.
    Phase 2: unmatched light peaks paired to heavy at light_mz + shift_da.

    Returns (light_classes, heavy_classes) int arrays with values MATCH_NONE,
    MATCH_EXACT, or MATCH_SHIFT.
    """
    mz_i = np.asarray(mz_light, dtype=float).ravel()
    int_i = np.asarray(int_light, dtype=float).ravel()
    mz_j = np.asarray(mz_heavy, dtype=float).ravel()
    int_j = np.asarray(int_heavy, dtype=float).ravel()

    n_i = int(min(mz_i.size, int_i.size))
    n_j = int(min(mz_j.size, int_j.size))
    mz_i = mz_i[:n_i]
    int_i = int_i[:n_i]
    mz_j = mz_j[:n_j]
    int_j = int_j[:n_j]

    cls_i = np.zeros(n_i, dtype=np.int8)
    cls_j = np.zeros(n_j, dtype=np.int8)
    if n_i == 0 or n_j == 0:
        return cls_i, cls_j

    mz_tol = float(mz_tol_da)
    shift = float(shift_da)
    shift_tol = float(shift_tol_da if shift_tol_da is not None else mz_tol_da)
    ab_max = float(abundance_ratio_max)

    avail_j = set(range(n_j))

    def _best_j(
        i: int,
        *,
        target_mz: float,
        tol: float,
    ) -> int | None:
        best: int | None = None
        best_d = float("inf")
        for j in avail_j:
            if not _abundance_ok(float(int_i[i]), float(int_j[j]), ab_max):
                continue
            d = abs(float(mz_j[j]) - target_mz)
            if d <= tol and d < best_d:
                best_d = d
                best = j
        return best

    order_i = np.argsort(-int_i, kind="stable")
    for i in order_i:
        j = _best_j(int(i), target_mz=float(mz_i[i]), tol=mz_tol)
        if j is None:
            continue
        cls_i[i] = MATCH_EXACT
        cls_j[j] = MATCH_EXACT
        avail_j.remove(j)

    for i in order_i:
        if cls_i[i] != MATCH_NONE:
            continue
        target = float(mz_i[i]) + shift
        j = _best_j(int(i), target_mz=target, tol=shift_tol)
        if j is None:
            continue
        cls_i[i] = MATCH_SHIFT
        cls_j[j] = MATCH_SHIFT
        avail_j.remove(j)

    return cls_i, cls_j
