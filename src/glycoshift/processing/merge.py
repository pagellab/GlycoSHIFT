from __future__ import annotations

from typing import Literal

import numpy as np

from glycoshift.processing.xic import MzTolerance

CentroidMergeMethod = Literal["bin", "greedy"]
DEFAULT_GREEDY_TOLERANCE = MzTolerance(mode="da", value=0.05)


def merge_centroid_peaks_greedy(
    mz: np.ndarray,
    intensity: np.ndarray,
    *,
    tolerance: MzTolerance,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Merge centroid peaks that belong to the same ion using a greedy seed algorithm.

    Peaks are processed from highest to lowest abundance. Each unused peak seeds a
    cluster of all remaining peaks within the tolerance window around the seed m/z.
    Cluster m/z is the intensity-weighted mean; cluster intensity is the sum.
    """
    mz_a = np.asarray(mz, dtype=float).ravel()
    int_a = np.asarray(intensity, dtype=float).ravel()
    n = int(min(mz_a.size, int_a.size))
    if n == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    mz_a = mz_a[:n]
    int_a = int_a[:n]
    ok = np.isfinite(mz_a) & np.isfinite(int_a) & (int_a > 0.0)
    if not np.any(ok):
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    mz_a = mz_a[ok]
    int_a = int_a[ok]
    n = int(mz_a.size)
    used = np.zeros(n, dtype=bool)
    order = np.argsort(-int_a, kind="stable")

    out_mz: list[float] = []
    out_i: list[float] = []
    for idx in order:
        if used[idx]:
            continue
        lo, hi = tolerance.window(float(mz_a[idx]))
        in_cluster = (~used) & (mz_a >= lo) & (mz_a <= hi)
        if not np.any(in_cluster):
            continue
        members = np.flatnonzero(in_cluster)
        used[members] = True
        weights = int_a[members]
        wsum = float(np.sum(weights))
        if wsum <= 0.0:
            continue
        mz_out = float(np.sum(mz_a[members] * weights) / wsum)
        out_mz.append(mz_out)
        out_i.append(wsum)

    if not out_mz:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    mz_out = np.asarray(out_mz, dtype=float)
    i_out = np.asarray(out_i, dtype=float)
    sort_idx = np.argsort(mz_out, kind="stable")
    return mz_out[sort_idx], i_out[sort_idx]


def _sum_centroid_spectra_bin(
    mz_list: list[np.ndarray],
    intensity_list: list[np.ndarray],
    *,
    bin_width_mz: float,
) -> tuple[np.ndarray, np.ndarray]:
    all_mz = np.concatenate([np.asarray(m, dtype=float) for m in mz_list if np.asarray(m).size], axis=0)
    all_i = np.concatenate(
        [np.asarray(i, dtype=float) for i in intensity_list if np.asarray(i).size], axis=0
    )
    if all_mz.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    if bin_width_mz <= 0:
        raise ValueError("bin_width_mz must be > 0")

    binned = np.round(all_mz / bin_width_mz) * bin_width_mz
    order = np.argsort(binned)
    binned = binned[order]
    all_i = all_i[order]

    uniq, idx = np.unique(binned, return_index=True)
    summed = np.add.reduceat(all_i, idx)
    return uniq.astype(float), summed.astype(float)


def sum_centroid_spectra(
    mz_list: list[np.ndarray],
    intensity_list: list[np.ndarray],
    *,
    merge: CentroidMergeMethod = "bin",
    bin_width_mz: float = 0.01,
    tolerance: MzTolerance | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sum multiple centroid spectra onto a common peak list.

    ``merge="bin"`` snaps m/z onto a fixed-width grid (legacy behavior).
    ``merge="greedy"`` pools all peaks and merges ions within ``tolerance``
    using highest-abundance seeds and intensity-weighted mean m/z.
    """
    if not mz_list:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    if len(mz_list) != len(intensity_list):
        raise ValueError("mz_list and intensity_list must have same length")

    if merge == "bin":
        return _sum_centroid_spectra_bin(mz_list, intensity_list, bin_width_mz=float(bin_width_mz))

    if merge != "greedy":
        raise ValueError("merge must be 'bin' or 'greedy'")

    all_mz = np.concatenate([np.asarray(m, dtype=float) for m in mz_list if np.asarray(m).size], axis=0)
    all_i = np.concatenate(
        [np.asarray(i, dtype=float) for i in intensity_list if np.asarray(i).size], axis=0
    )
    tol = tolerance if tolerance is not None else DEFAULT_GREEDY_TOLERANCE
    return merge_centroid_peaks_greedy(all_mz, all_i, tolerance=tol)


def sum_scan_id_spectra(
    reader,
    scan_ids: list[str],
    *,
    merge: CentroidMergeMethod = "bin",
    bin_width_mz: float = 0.01,
    tolerance: MzTolerance | None = None,
    mz_min: float | None = None,
    mz_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sum spectra addressed by scan_id into a single centroid spectrum.

    Uses ``reader.get_spectrum(scan_id)`` and optionally restricts to an m/z
    window before summing.
    """
    if not scan_ids:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    mz_lo = float(mz_min) if mz_min is not None else None
    mz_hi = float(mz_max) if mz_max is not None else None
    if mz_lo is not None and mz_hi is not None and mz_hi < mz_lo:
        mz_lo, mz_hi = mz_hi, mz_lo

    mz_list: list[np.ndarray] = []
    i_list: list[np.ndarray] = []
    for sid in list(scan_ids):
        spec = reader.get_spectrum(str(sid))
        mz = np.asarray(getattr(spec, "mz", []), dtype=float)
        inten = np.asarray(getattr(spec, "intensity", []), dtype=float)
        if mz.size == 0 or inten.size == 0:
            continue
        if mz_lo is not None or mz_hi is not None:
            lo = mz_lo if mz_lo is not None else float(mz[0])
            hi = mz_hi if mz_hi is not None else float(mz[-1])
            left = int(np.searchsorted(mz, lo, side="left"))
            right = int(np.searchsorted(mz, hi, side="right"))
            if right <= left:
                continue
            mz = mz[left:right]
            inten = inten[left:right]
            if mz.size == 0:
                continue
        mz_list.append(mz)
        i_list.append(inten)

    return sum_centroid_spectra(
        mz_list,
        i_list,
        merge=merge,
        bin_width_mz=float(bin_width_mz),
        tolerance=tolerance,
    )
