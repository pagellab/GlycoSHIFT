"""Heatmap RT-column finalize helpers."""

from __future__ import annotations

import numpy as np


def average_rt_columns_by_scan_count(img: np.ndarray, rt_counts: np.ndarray) -> np.ndarray:
    """
    Convert per-RT-column sums into per-MS1-scan means.

    Each RT column j with rt_counts[j] > 0 is divided by the number of MS1 scans
    that contributed peaks to that column.
    """
    out = np.asarray(img, dtype=np.float64)
    counts = np.asarray(rt_counts, dtype=np.float64).ravel()
    if out.ndim != 2 or counts.size == 0:
        return np.asarray(img, dtype=np.float32, copy=False)
    if counts.size != int(out.shape[1]):
        raise ValueError("rt_counts length must match number of RT columns")
    positive = counts > 0
    if not np.any(positive):
        return out.astype(np.float32)
    out = out.copy()
    out[:, positive] /= counts[positive][np.newaxis, :]
    return out.astype(np.float32)
