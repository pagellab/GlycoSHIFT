"""
Fast numpy-only peak detection for 1D XIC chromatograms (RT vs intensity).

Uses local maxima + neighborhood-based prominence and greedy non-maximum suppression
by minimum RT separation. Optional slow-varying baseline removal via a wide rolling mean
(reuses the same O(n) rolling kernel as feature smoothing).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class XicPeakDetectParams:
    """
    Parameters for `detect_xic_peaks`.

    - **prominence_rel**: minimum peak prominence as a fraction of max(working intensity).
      Typical 0.01–0.05 for noisy LC–MS XICs.
    - **prominence_abs**: additive minimum prominence in the same intensity units as *y*.
    - **min_distance_s**: minimum separation between reported apex RTs (greedy NMS).
    - **baseline_smooth_bins**: if >= 3 (odd enforced), subtract a wide rolling mean from *y*
      before picking (high-pass). Use 0 to disable. Try a wide odd window (e.g. 51–201).
    - **neighbor_bins**: half-width (in samples) for the prominence “valley” search on each
      side of a candidate. 0 = auto from `min_distance_s` and median ΔRT.
    - **max_peaks**: hard cap on returned peaks (highest apex first during NMS).
    - **valley_split_frac**: after NMS, merge adjacent apexes when the valley between them
      stays above this fraction of the *shorter* adjacent apex (0 disables merging).
      Prevents splitting one broad elution into shoulder peaks.
    """

    prominence_rel: float = 0.02
    prominence_abs: float = 0.0
    min_distance_s: float = 4.0
    baseline_smooth_bins: int = 0
    neighbor_bins: int = 0
    max_peaks: int = 80
    valley_split_frac: float = 0.5


@dataclass
class XicPeak:
    """One detected chromatographic peak on an XIC."""

    rt_apex_s: float
    apex_height: float
    prominence: float
    rt_left_s: float
    rt_right_s: float


def _odd_ceil(x: int) -> int:
    v = int(max(3, x))
    if v % 2 == 0:
        v += 1
    return v


def _merge_shallow_valley_peak_indices(
    indices: list[int],
    y: np.ndarray,
    *,
    valley_split_frac: float,
) -> list[int]:
    """
    Chain-merge adjacent apex indices when the inter-apex valley is shallow.

    Two consecutive apexes belong to the same chromatographic peak when the minimum
    intensity between them stays at or above ``valley_split_frac`` times the shorter
    apex height. Each merged group keeps its tallest apex for boundary integration.
    """
    if len(indices) <= 1:
        return list(indices)
    frac = float(valley_split_frac)
    if not np.isfinite(frac) or frac <= 0.0:
        return list(indices)
    idx = sorted(int(i) for i in indices)
    groups: list[list[int]] = [[idx[0]]]
    for j in idx[1:]:
        prev = int(groups[-1][-1])
        seg = y[prev : j + 1]
        valley = float(np.min(seg)) if seg.size else float(min(y[prev], y[j]))
        pair_min = float(min(y[prev], y[j]))
        if pair_min > 0.0 and valley >= frac * pair_min:
            groups[-1].append(j)
        else:
            groups.append([j])
    return [max(g, key=lambda i: float(y[i])) for g in groups]


def detect_xic_peaks(
    rt_seconds: np.ndarray,
    intensity: np.ndarray,
    *,
    params: XicPeakDetectParams | None = None,
) -> list[XicPeak]:
    """
    Detect peaks on a single XIC trace. *rt_seconds* and *intensity* must have the same length.

    The algorithm is O(n) in trace length (plus O(k * neighbor_bins) for k local maxima).
    """
    p = params or XicPeakDetectParams()
    rt = np.asarray(rt_seconds, dtype=np.float64).ravel()
    y = np.asarray(intensity, dtype=np.float64).ravel()
    if rt.size != y.size or rt.size < 3:
        return []
    ok = np.isfinite(rt) & np.isfinite(y)
    if not np.any(ok):
        return []
    rt = rt[ok]
    y = y[ok]
    n = int(rt.size)
    if n < 3:
        return []

    dt = float(np.median(np.diff(rt)))
    if not np.isfinite(dt) or dt <= 0:
        dt = 1.0

    y_work = y.astype(np.float64, copy=True)
    bl_w = int(p.baseline_smooth_bins)
    if bl_w >= 3:
        from glycoshift.processing.xic_smooth import _rolling_mean_1d

        bl_w = _odd_ceil(bl_w)
        max_w = n if (n % 2 == 1) else n - 1
        bl_w = min(bl_w, max_w)
        if bl_w >= 3:
            base = _rolling_mean_1d(y_work.astype(np.float32), bl_w).astype(np.float64)
            y_work = y_work - base
            y_work = np.maximum(y_work, 0.0)

    ymax = float(np.max(y_work))
    if ymax <= 0 or not np.isfinite(ymax):
        return []

    prom_min = float(p.prominence_abs) + float(p.prominence_rel) * ymax

    yw = y_work
    cand: list[int] = []
    for i in range(1, n - 1):
        if yw[i] <= 0:
            continue
        if yw[i] >= yw[i - 1] and yw[i] >= yw[i + 1] and (yw[i] > yw[i - 1] or yw[i] > yw[i + 1]):
            cand.append(i)

    nb = int(p.neighbor_bins)
    if nb <= 0:
        nb = int(max(3, round(float(p.min_distance_s) / dt)))
    nb = int(max(3, min(nb, min(400, max(3, n // 2)))))

    scored: list[tuple[int, float, float]] = []
    for i in cand:
        lo = max(0, i - nb)
        hi = min(n, i + nb + 1)
        left_min = float(np.min(yw[lo:i])) if i > lo else float(yw[i])
        right_min = float(np.min(yw[i + 1 : hi])) if i + 1 < hi else float(yw[i])
        floor_v = max(left_min, right_min)
        prom = float(yw[i] - floor_v)
        if prom < prom_min:
            continue
        scored.append((i, float(yw[i]), prom))

    if not scored:
        return []

    scored.sort(key=lambda t: (t[1], t[2]), reverse=True)
    min_d = float(max(0.0, p.min_distance_s))
    kept_idx: list[int] = []
    kept_rt: list[float] = []
    prom_by_i: dict[int, float] = {}
    for i, _h, pr in scored:
        rti = float(rt[i])
        if any(abs(rti - rj) < min_d for rj in kept_rt):
            continue
        kept_idx.append(i)
        kept_rt.append(rti)
        prom_by_i[i] = float(pr)
        if len(kept_idx) >= int(max(1, p.max_peaks)):
            break

    kept_idx = _merge_shallow_valley_peak_indices(
        kept_idx,
        y,
        valley_split_frac=float(p.valley_split_frac),
    )

    half_level = 0.5
    out: list[XicPeak] = []
    kept_sorted = sorted(kept_idx, key=lambda ii: float(rt[ii]))
    # First, compute raw half-height edges.
    edges_by_i: dict[int, tuple[int, int]] = {}
    for i in kept_sorted:
        # Half-height edges on the plotted (raw) trace so widths match what the user sees.
        hm = float(half_level * float(y[i]))
        if hm <= 0:
            continue
        L = i
        while L > 0 and float(y[L - 1]) >= hm:
            L -= 1
        R = i
        while R < n - 1 and float(y[R + 1]) >= hm:
            R += 1
        edges_by_i[int(i)] = (int(L), int(R))

    # Then, separate neighboring peaks at the valley between their apexes to avoid overlapping RT windows.
    # This produces non-overlapping peak extents for downstream feature segmentation.
    for a, b in zip(kept_sorted[:-1], kept_sorted[1:]):
        if int(a) not in edges_by_i or int(b) not in edges_by_i:
            continue
        ia = int(a)
        ib = int(b)
        if ib <= ia + 1:
            continue
        seg = y[ia : ib + 1]
        if seg.size <= 2:
            continue
        valley_rel = int(np.argmin(seg))
        valley = int(ia + valley_rel)
        La, Ra = edges_by_i[ia]
        Lb, Rb = edges_by_i[ib]
        # Clip edges to the valley index so right/left boundaries do not overlap.
        Ra2 = int(min(Ra, valley))
        Lb2 = int(max(Lb, valley))
        edges_by_i[ia] = (int(La), int(Ra2))
        edges_by_i[ib] = (int(Lb2), int(Rb))

    for i in kept_sorted:
        e = edges_by_i.get(int(i))
        if e is None:
            continue
        L, R = map(int, e)
        if R <= L:
            continue
        out.append(
            XicPeak(
                rt_apex_s=float(rt[i]),
                apex_height=float(y[i]),
                prominence=float(prom_by_i.get(i, 0.0)),
                rt_left_s=float(rt[L]),
                rt_right_s=float(rt[R]),
            )
        )
    return out
