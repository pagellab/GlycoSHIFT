from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from glycoshift.processing.denoise import estimate_noise_floor
from glycoshift.processing.xic_peaks import XicPeakDetectParams, detect_xic_peaks
from glycoshift.processing.xic_smooth import _rolling_mean_1d, smooth_xic_for_peak_picking


@dataclass(frozen=True, slots=True)
class Feature:
    mz: float
    mz_min: float
    mz_max: float
    rt_min: float
    rt_max: float
    rt_mean: float
    max_intensity: float
    area: float  # AUC over RT (optionally scaled by bin area)
    snr: float | None = None
    charge: int | None = None


@dataclass(frozen=True, slots=True)
class FeatureDetectParams:
    min_rt_width_s: float = 0.0
    max_rt_width_s: float = 0.0
    smooth_rt_bins: int = 1
    mz_smooth_3bin: bool = False
    mz_min: float | None = None
    mz_max: float | None = None
    rt_min: float | None = None
    rt_max: float | None = None
    apex_clip_percent: float = 10.0
    # If set, 1D peak list uses `detect_xic_peaks` (same as XIC markers) on the smoothed XIC; if None, legacy
    # contiguous-positive-segment pick (`_peak_pick_1d_segments`).
    xic_peak: XicPeakDetectParams | None = None
    # If true, scale area by (mz_bin) as well (i.e. approximate 2D area).
    scale_by_mz_bin: bool = False
    # When set to a list, each integrated candidate peak appends its area here after integration
    # but before RT-width filters (same units as Feature.area). None disables collection.
    auc_distribution_sink: list[float] | None = None
    # If set (e.g. 1.0), keep only the ceil(n * p / 100) largest features by area after detection.
    area_keep_top_percent: float | None = None
    # If set (> 0), drop features whose chromatographic S/N is below this threshold.
    min_snr: float | None = None


def filter_features_keep_top_percent_by_area(feats: list[Feature], top_percent: float) -> list[Feature]:
    """
    Keep the largest ceil(n * top_percent / 100) features by integrated area.

    `top_percent` is in (0, 100]; e.g. 1.0 keeps the top 1% by count. Uses a partial sort for speed.
    """
    p = float(top_percent)
    if not np.isfinite(p) or p <= 0 or p > 100 or not feats:
        return list(feats)
    n = len(feats)
    k = int(min(n, max(1, int(np.ceil(n * (p / 100.0))))))
    if k >= n:
        out = list(feats)
        out.sort(key=lambda f: (float(f.area), float(f.max_intensity)), reverse=True)
        return out
    areas = np.asarray([float(f.area) for f in feats], dtype=np.float64)
    idx = np.argpartition(-areas, k - 1)[:k]
    out = [feats[int(i)] for i in idx]
    out.sort(key=lambda f: (float(f.area), float(f.max_intensity)), reverse=True)
    return out


def _flank_noise_level(samples: np.ndarray) -> float | None:
    """RMS and low-percentile noise from a baseline-like flank sample."""
    s = np.asarray(samples, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    if s.size < 3:
        return None
    med = float(np.median(s))
    dev = np.abs(s - med)
    rms = float(np.sqrt(np.mean(np.square(dev))))
    p20 = float(estimate_noise_floor(dev, percentile=20.0))
    terms = [t for t in (rms, p20) if np.isfinite(t) and t > 0.0]
    return float(max(terms)) if terms else None


def chromatographic_snr(
    sx: np.ndarray,
    *,
    lo: int,
    hi: int,
    apex: int,
    neighbor_bins: int = 0,
    rt_bin_s: float = 1.0,
    min_distance_s: float = 4.0,
    baseline_smooth_bins: int = 0,
) -> float:
    """
    Baseline-corrected chromatographic S/N on a smoothed XIC strip.

    Signal is peak height above the higher of the left/right blank-region medians.
    Noise is estimated from blank samples outside the peak extent ``[lo, hi)``,
    keeping only flank points below 25% of the peak apex so rising/falling limbs
    and elevated tails do not inflate the noise estimate.
    """
    del baseline_smooth_bins  # retained for API compatibility with peak params
    y = np.asarray(sx, dtype=np.float64).ravel()
    n = int(y.size)
    if n <= 0:
        return 0.0
    peak_lo = int(max(0, min(int(lo), n - 1)))
    peak_hi = int(max(peak_lo + 1, min(int(hi), n)))
    apex = int(max(peak_lo, min(int(apex), peak_hi - 1)))

    peak_level = float(np.max(y[peak_lo:peak_hi])) if peak_hi > peak_lo else float(y[apex])
    if peak_level <= 0 or not np.isfinite(peak_level):
        return 0.0

    quiet_thr = 0.25 * peak_level
    left_all = y[:peak_lo]
    right_all = y[peak_hi:]
    left_quiet = left_all[left_all <= quiet_thr] if left_all.size else left_all
    right_quiet = right_all[right_all <= quiet_thr] if right_all.size else right_all

    if left_quiet.size == 0 and left_all.size:
        left_quiet = left_all
    if right_quiet.size == 0 and right_all.size:
        right_quiet = right_all

    medians: list[float] = []
    if left_quiet.size:
        medians.append(float(np.median(left_quiet)))
    if right_quiet.size:
        medians.append(float(np.median(right_quiet)))

    blank_for_noise: np.ndarray | None = None
    if not medians:
        # Peak spans the whole trace (or no external flanks): use in-peak foot points.
        in_peak = y[peak_lo:peak_hi]
        foot = in_peak[in_peak <= quiet_thr] if in_peak.size else in_peak
        if foot.size:
            medians.append(float(np.median(foot)))
            blank_for_noise = foot
        elif in_peak.size:
            medians.append(float(np.min(in_peak)))
            blank_for_noise = in_peak
    if not medians:
        return 0.0
    baseline_ref = float(max(medians))

    signal = max(0.0, peak_level - baseline_ref)

    noise_terms: list[float] = []
    ln = _flank_noise_level(left_quiet)
    rn = _flank_noise_level(right_quiet)
    if ln is not None:
        noise_terms.append(ln)
    if rn is not None:
        noise_terms.append(rn)
    if not noise_terms:
        pooled = blank_for_noise
        if pooled is None:
            pooled = np.concatenate(
                [a for a in (left_quiet, right_quiet) if np.asarray(a).size > 0],
                dtype=np.float64,
            )
        pooled_noise = _flank_noise_level(np.asarray(pooled, dtype=np.float64))
        if pooled_noise is not None:
            noise_terms.append(pooled_noise)

    if signal <= 0:
        return 0.0
    if not noise_terms:
        return float("inf")
    noise = float(min(noise_terms))
    if noise <= 0 or not np.isfinite(noise):
        return float("inf")
    return float(signal / noise)


def filter_features_by_min_snr(feats: list[Feature], min_snr: float | None) -> list[Feature]:
    """Keep features with chromatographic S/N >= min_snr. Disabled when min_snr is None or <= 0."""
    thr = float(min_snr) if min_snr is not None else 0.0
    if not np.isfinite(thr) or thr <= 0 or not feats:
        return list(feats)
    out: list[Feature] = []
    for f in feats:
        v = getattr(f, "snr", None)
        if v is None:
            out.append(f)
            continue
        try:
            x = float(v)
        except Exception:
            continue
        if np.isfinite(x) and x >= thr:
            out.append(f)
    return out


def xic_from_mz_bin(img: np.ndarray, mz_idx: int, *, mz_smooth_3bin: bool) -> np.ndarray:
    """
    Return an XIC for a given m/z bin index.

    If mz_smooth_3bin is True, use a weighted average of [mz_idx-1, mz_idx, mz_idx+1]
    with weights ~33:67:33 (normalized). This helps when signal falls on a bin border
    and toggles between adjacent bins, while still emphasizing the central bin.
    which helps when signal falls on a bin border and toggles between adjacent bins.
    """
    a = np.asarray(img, dtype=np.float32)
    if a.ndim != 2 or a.size == 0:
        return np.asarray([], dtype=np.float32)
    n_mz = int(a.shape[0])
    i = int(mz_idx)
    if i < 0 or i >= n_mz:
        return np.asarray([], dtype=np.float32)
    if not bool(mz_smooth_3bin):
        return a[i, :].astype(np.float32, copy=False)
    # Nominal weights: 33:67:33, normalized.
    w_left = 33.0
    w_mid = 67.0
    w_right = 33.0
    num = a[i, :].astype(np.float32, copy=False) * np.float32(w_mid)
    den = np.float32(w_mid)
    if i > 0:
        num = num + a[i - 1, :].astype(np.float32, copy=False) * np.float32(w_left)
        den = den + np.float32(w_left)
    if i < (n_mz - 1):
        num = num + a[i + 1, :].astype(np.float32, copy=False) * np.float32(w_right)
        den = den + np.float32(w_right)
    return (num / den).astype(np.float32, copy=False)


def dedupe_adjacent_mz_features(
    feats: list[Feature],
    *,
    mz0: float,
    mz_bin: float,
    rt_mean_tol_s: float,
    min_rt_overlap_frac: float = 0.7,
    score: str = "max_intensity",
) -> list[Feature]:
    """
    Remove duplicate features that appear in adjacent m/z bins with the same RT profile.

    Intended as a post-filter when m/z smoothing across bins is enabled, which can cause
    the same chromatographic peak to be detected in neighboring bins.

    Matching rule:
    - adjacent m/z bins (|bin_i - bin_j| <= 1)
    - |rt_mean_i - rt_mean_j| <= rt_mean_tol_s
    - RT overlap fraction >= min_rt_overlap_frac (intersection / min(widths))

    The winner is chosen by `score` ("max_intensity" or "area"), with a secondary
    tiebreaker on the other metric.
    """
    feats_in = list(feats) if feats else []
    if len(feats_in) <= 1:
        return feats_in
    mz0 = float(mz0)
    mz_bin = float(mz_bin)
    if not (np.isfinite(mz0) and np.isfinite(mz_bin)) or mz_bin <= 0:
        return feats_in
    tol = float(rt_mean_tol_s)
    if not np.isfinite(tol) or tol <= 0:
        tol = 2.0
    ov = float(min_rt_overlap_frac)
    if not np.isfinite(ov) or ov <= 0:
        ov = 0.7

    def bin_idx(f: Feature) -> int:
        return int(np.floor((float(f.mz_min) - mz0) / mz_bin))

    def overlap_frac(a: Feature, b: Feature) -> float:
        try:
            lo = max(float(a.rt_min), float(b.rt_min))
            hi = min(float(a.rt_max), float(b.rt_max))
            inter = max(0.0, hi - lo)
            wa = max(1e-9, float(a.rt_max) - float(a.rt_min))
            wb = max(1e-9, float(b.rt_max) - float(b.rt_min))
            return float(inter / min(wa, wb))
        except Exception:
            return 0.0

    def key_for(f: Feature) -> tuple[float, float]:
        a = float(getattr(f, "area", 0.0) or 0.0)
        mi = float(getattr(f, "max_intensity", 0.0) or 0.0)
        if score == "area":
            return (a, mi)
        return (mi, a)

    # Sort by m/z bin then RT mean so we can compare primarily to the previous bin.
    order = list(range(len(feats_in)))
    order.sort(key=lambda i: (bin_idx(feats_in[i]), float(feats_in[i].rt_mean)))

    kept: list[Feature] = []
    kept_by_bin: dict[int, list[int]] = {}

    for idx in order:
        f = feats_in[int(idx)]
        b = bin_idx(f)
        # Try to match against kept features in adjacent bins.
        candidates: list[int] = []
        for bb in (b - 1, b, b + 1):
            candidates.extend(kept_by_bin.get(int(bb), []))

        best_match = None
        for ki in candidates:
            g = kept[int(ki)]
            ovf = overlap_frac(f, g)
            if ovf < ov:
                continue
            drt = abs(float(f.rt_mean) - float(g.rt_mean))
            # Allow strong-overlap merges even if apex RT shifts moderately.
            # This specifically targets bin-border jitter where the same peak toggles bins.
            if drt > tol and ovf < 0.8:
                continue
            best_match = int(ki)
            break
        if best_match is None:
            kept_by_bin.setdefault(int(b), []).append(len(kept))
            kept.append(f)
            continue

        g = kept[int(best_match)]
        if key_for(f) > key_for(g):
            old_b = bin_idx(g)
            new_b = int(b)
            kept[int(best_match)] = f
            if int(old_b) != int(new_b):
                # Remove index from old bin mapping
                try:
                    lst = kept_by_bin.get(int(old_b), [])
                    if int(best_match) in lst:
                        lst.remove(int(best_match))
                    if not lst:
                        kept_by_bin.pop(int(old_b), None)
                except Exception:
                    pass
                # Add index to new bin mapping
                kept_by_bin.setdefault(int(new_b), [])
                if int(best_match) not in kept_by_bin[int(new_b)]:
                    kept_by_bin[int(new_b)].append(int(best_match))
        # else: drop f

    return kept


def dedupe_same_mz_overlapping_rt_features(
    feats: list[Feature],
    *,
    mz0: float,
    mz_bin: float,
    rt_bin_s: float,
    rt_mean_tol_s: float | None = None,
) -> list[Feature]:
    """
    Within a single m/z bin, merge duplicate event detections with highly overlapping RT
    intervals and similar RT apex values.

    When a pair is considered duplicate, the two are merged into a single feature:
    - RT bounds: union
    - area: summed
    - max_intensity: max
    - rt_mean field (used as RT apex in this project): taken from the higher-intensity feature
    - charge: preserved if both agree, else None

    Typical cause: the 1D picker returns two very close chromatographic peaks for one eluting
    component.
    """
    feats_in = list(feats) if feats else []
    if len(feats_in) <= 1:
        return feats_in
    mz0 = float(mz0)
    mz_bin = float(mz_bin)
    drt = float(rt_bin_s)
    if not (np.isfinite(mz0) and np.isfinite(mz_bin)) or mz_bin <= 0:
        return feats_in
    if not np.isfinite(drt) or drt <= 0:
        drt = 1.0
    if rt_mean_tol_s is not None and np.isfinite(float(rt_mean_tol_s)) and float(rt_mean_tol_s) > 0:
        tol = float(rt_mean_tol_s)
    else:
        tol = float(max(0.3, 2.0 * drt))

    def bin_idx(f: Feature) -> int:
        return int(np.floor((float(f.mz_min) - mz0) / mz_bin))

    def overlaps(a: Feature, b: Feature) -> bool:
        try:
            lo = max(float(a.rt_min), float(b.rt_min))
            hi = min(float(a.rt_max), float(b.rt_max))
            return hi > lo
        except Exception:
            return False

    def overlap_frac(a: Feature, b: Feature) -> float:
        try:
            lo = max(float(a.rt_min), float(b.rt_min))
            hi = min(float(a.rt_max), float(b.rt_max))
            inter = max(0.0, hi - lo)
            wa = max(1e-9, float(a.rt_max) - float(a.rt_min))
            wb = max(1e-9, float(b.rt_max) - float(b.rt_min))
            return float(inter / min(wa, wb))
        except Exception:
            return 0.0

    def is_dup_pair(a: Feature, b: Feature) -> bool:
        if bin_idx(a) != bin_idx(b):
            return False
        if not overlaps(a, b):
            return False
        # Require strong overlap so we only merge the same chromatographic event.
        if overlap_frac(a, b) < 0.8:
            return False
        return abs(float(a.rt_mean) - float(b.rt_mean)) <= tol

    def merge(a: Feature, b: Feature) -> Feature:
        # Choose apex source by max intensity (tie-break on area).
        a_key = (float(getattr(a, "max_intensity", 0.0) or 0.0), float(getattr(a, "area", 0.0) or 0.0))
        b_key = (float(getattr(b, "max_intensity", 0.0) or 0.0), float(getattr(b, "area", 0.0) or 0.0))
        apex_src = a if a_key >= b_key else b
        z_a = getattr(a, "charge", None)
        z_b = getattr(b, "charge", None)
        z = z_a if (z_a is not None and z_a == z_b) else None

        def _snr_val(f: Feature) -> float:
            v = getattr(f, "snr", None)
            if v is None:
                return 0.0
            try:
                x = float(v)
            except Exception:
                return 0.0
            return x if np.isfinite(x) else 0.0

        snr_merged = max(_snr_val(a), _snr_val(b))
        return Feature(
            mz=float(apex_src.mz),
            mz_min=float(min(float(a.mz_min), float(b.mz_min))),
            mz_max=float(max(float(a.mz_max), float(b.mz_max))),
            rt_min=float(min(float(a.rt_min), float(b.rt_min))),
            rt_max=float(max(float(a.rt_max), float(b.rt_max))),
            rt_mean=float(apex_src.rt_mean),
            max_intensity=float(max(float(a.max_intensity), float(b.max_intensity))),
            area=float(float(a.area) + float(b.area)),
            snr=float(snr_merged) if snr_merged > 0 else None,
            charge=z,
        )

    # Strongest first within each m/z bin. Duplicates never span bins (see is_dup_pair), so
    # processing bin-by-bin matches global strongest-first order within a bin while avoiding
    # O(n²) scans against an unbounded global kept list (critical for ~1e5+ features).
    by_bin: dict[int, list[Feature]] = {}
    for f in feats_in:
        b = bin_idx(f)
        by_bin.setdefault(int(b), []).append(f)

    out: list[Feature] = []
    for b in sorted(by_bin.keys()):
        work = sorted(
            by_bin[b],
            key=lambda f: (float(f.max_intensity), float(f.area)),
            reverse=True,
        )
        kept: list[Feature] = []
        for f in work:
            merged = False
            for i, g in enumerate(kept):
                if not is_dup_pair(f, g):
                    continue
                kept[i] = merge(g, f)
                merged = True
                break
            if not merged:
                kept.append(f)
        out.extend(kept)
    return out


def _peak_pick_1d(y: np.ndarray) -> list[tuple[int, int, int]]:
    """
    Return peaks as (left_idx, apex_idx, right_idx) in index space.
    Boundaries are where the signal is <= 0 moving outward from apex.
    """
    y = np.asarray(y, dtype=np.float32)
    n = int(y.size)
    if n < 3:
        return []
    peaks: list[tuple[int, int, int]] = []
    for k in range(1, n - 1):
        if y[k] <= 0:
            continue
        if y[k] >= y[k - 1] and y[k] >= y[k + 1] and (y[k] > y[k - 1] or y[k] > y[k + 1]):
            l = k
            while l > 0 and y[l] > 0:
                l -= 1
            r = k
            while r < (n - 1) and y[r] > 0:
                r += 1
            peaks.append((l, k, r))
    return peaks


def _peak_pick_1d_segments(y: np.ndarray) -> list[tuple[int, int, int]]:
    """
    Peak pick by contiguous positive segments.
    For each segment where y>0, return a single peak (left, apex, right) where
    apex is argmax within the segment. Boundaries are indices just outside the segment.
    """
    y = np.asarray(y, dtype=np.float32)
    n = int(y.size)
    if n <= 0:
        return []
    pos = y > 0
    if not np.any(pos):
        return []
    peaks: list[tuple[int, int, int]] = []
    i = 0
    while i < n:
        if not bool(pos[i]):
            i += 1
            continue
        start = i
        while i < n and bool(pos[i]):
            i += 1
        end = i  # exclusive
        seg = y[start:end]
        if seg.size:
            apex = int(start + int(np.argmax(seg)))
            left = int(start - 1)
            right = int(end)
            peaks.append((left, apex, right))
    return peaks


def _neighbors(i: int, j: int, h: int, w: int, conn: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ii = i + di
        jj = j + dj
        if 0 <= ii < h and 0 <= jj < w:
            out.append((ii, jj))
    if conn == 8:
        for di, dj in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            ii = i + di
            jj = j + dj
            if 0 <= ii < h and 0 <= jj < w:
                out.append((ii, jj))
    return out


def detect_features_xic_bins(
    img: np.ndarray,
    *,
    mz0: float,
    mz_bin: float,
    rt_min: float,
    rt_bin_s: float,
    params: FeatureDetectParams,
) -> list[Feature]:
    """
    Feature detection by per-m/z-bin XIC peak picking.

    img shape (n_mz, n_rt). For each m/z row, treat it as an XIC and:
    - smooth it
    - peak-pick in 1D
    - output features assumed to be 1 m/z bin wide
    """
    a = np.asarray(img, dtype=np.float32)
    if a.ndim != 2 or a.size == 0:
        return []
    n_mz, n_rt = map(int, a.shape)
    mz_i0, mz_i1, rt_j0, rt_j1 = compute_roi_indices(
        n_mz=n_mz,
        n_rt=n_rt,
        mz0=float(mz0),
        mz_bin=float(mz_bin),
        rt0=float(rt_min),
        rt_bin_s=float(rt_bin_s),
        params=params,
    )

    feats: list[Feature] = []
    for i in range(int(mz_i0), int(mz_i1)):
        xic_row = xic_from_mz_bin(a, int(i), mz_smooth_3bin=bool(params.mz_smooth_3bin))
        feats.extend(
            detect_features_xic_row(
                xic_row,
                mz_idx=int(i),
                mz0=float(mz0),
                mz_bin=float(mz_bin),
                rt0=float(rt_min),
                rt_bin_s=float(rt_bin_s),
                rt_j0=int(rt_j0),
                rt_j1=int(rt_j1),
                params=params,
            )
        )

    feats = dedupe_same_mz_overlapping_rt_features(
        feats,
        mz0=float(mz0),
        mz_bin=float(mz_bin),
        rt_bin_s=float(rt_bin_s),
    )
    tp = params.area_keep_top_percent
    if tp is not None and np.isfinite(float(tp)) and float(tp) > 0:
        feats = filter_features_keep_top_percent_by_area(feats, float(tp))
    # Sort by AUC (area) desc, then max intensity desc.
    feats.sort(key=lambda f: (float(f.area), float(f.max_intensity)), reverse=True)
    return feats


def compute_roi_indices(
    *,
    n_mz: int,
    n_rt: int,
    mz0: float,
    mz_bin: float,
    rt0: float,
    rt_bin_s: float,
    params: FeatureDetectParams,
) -> tuple[int, int, int, int]:
    mz_i0 = 0
    mz_i1 = int(n_mz)
    if params.mz_min is not None and np.isfinite(float(params.mz_min)):
        mz_i0 = int(max(0, np.floor((float(params.mz_min) - float(mz0)) / float(mz_bin))))
    if params.mz_max is not None and np.isfinite(float(params.mz_max)):
        mz_i1 = int(min(n_mz, np.ceil((float(params.mz_max) - float(mz0)) / float(mz_bin))))
    if mz_i1 < mz_i0:
        mz_i0, mz_i1 = mz_i1, mz_i0
    mz_i0 = int(max(0, min(mz_i0, n_mz)))
    mz_i1 = int(max(0, min(mz_i1, n_mz)))

    rt_j0 = 0
    rt_j1 = int(n_rt)
    if params.rt_min is not None and np.isfinite(float(params.rt_min)):
        rt_j0 = int(max(0, np.floor((float(params.rt_min) - float(rt0)) / float(rt_bin_s))))
    if params.rt_max is not None and np.isfinite(float(params.rt_max)):
        rt_j1 = int(min(n_rt, np.ceil((float(params.rt_max) - float(rt0)) / float(rt_bin_s))))
    if rt_j1 < rt_j0:
        rt_j0, rt_j1 = rt_j1, rt_j0
    rt_j0 = int(max(0, min(rt_j0, n_rt)))
    rt_j1 = int(max(0, min(rt_j1, n_rt)))

    return mz_i0, mz_i1, rt_j0, rt_j1


def _xic_row_segment_to_feature(
    sx: np.ndarray,
    *,
    j0: int,
    lo: int,
    hi: int,
    apex: int,
    params: FeatureDetectParams,
    mz0: float,
    mz_bin: float,
    mz_idx: int,
    rt0: float,
    rt_bin_s: float,
) -> Feature | None:
    """
    One candidate peak on a smoothed XIC strip `sx` (local row slice), with integration bounds [lo, hi) in *sx* indices
    and apex (used for optional apex-clip) in the same index space. `j0` maps local indices to full-row RT columns.
    """
    sx = np.asarray(sx, dtype=np.float32, copy=False)
    n = int(sx.size)
    min_w_s = float(max(params.min_rt_width_s, 0.0))
    max_w_s = float(max(params.max_rt_width_s, 0.0))
    scale_by_mz = bool(params.scale_by_mz_bin)
    if n <= 0 or hi <= lo:
        return None
    lo = int(max(0, min(int(lo), n - 1)))
    hi = int(max(lo + 1, min(int(hi), n)))
    apex = int(max(0, min(int(apex), n - 1)))
    apex = int(max(lo, min(apex, hi - 1)))
    snr_lo = int(lo)
    snr_hi = int(hi)
    # Clip peak boundaries at % of apex (within the candidate segment).
    apex_i = float(sx[apex]) if 0 <= apex < n else 0.0
    p = float(params.apex_clip_percent)
    if not np.isfinite(p) or p <= 0:
        p = 10.0
    thr = (p / 100.0) * apex_i
    if thr > 0 and hi > lo:
        lo2 = int(apex)
        while lo2 > lo and float(sx[lo2]) >= thr:
            lo2 -= 1
        hi2 = int(apex)
        while hi2 < (hi - 1) and float(sx[hi2]) >= thr:
            hi2 += 1
        lo = int(max(lo, lo2))
        hi = int(min(hi, hi2 + 1))
    if hi <= lo:
        return None
    seg = sx[lo:hi]
    if seg.size == 0:
        return None
    area = float(np.sum(seg)) * float(rt_bin_s)
    if scale_by_mz:
        area *= float(mz_bin)
    sink = params.auc_distribution_sink
    if sink is not None:
        sink.append(float(area))
    rt_width_s = float(hi - lo) * float(rt_bin_s)
    if rt_width_s < min_w_s:
        return None
    if max_w_s > 0 and rt_width_s > max_w_s:
        return None

    max_i = float(np.max(seg))
    xic_peak = params.xic_peak
    neighbor_bins = int(getattr(xic_peak, "neighbor_bins", 0) or 0) if xic_peak is not None else 0
    min_distance_s = float(getattr(xic_peak, "min_distance_s", 4.0) or 4.0) if xic_peak is not None else 4.0
    baseline_smooth_bins = (
        int(getattr(xic_peak, "baseline_smooth_bins", 0) or 0) if xic_peak is not None else 0
    )
    snr = chromatographic_snr(
        sx,
        lo=snr_lo,
        hi=snr_hi,
        apex=apex,
        neighbor_bins=neighbor_bins,
        rt_bin_s=float(rt_bin_s),
        min_distance_s=min_distance_s,
        baseline_smooth_bins=baseline_smooth_bins,
    )
    # Record RT at the peak apex (maximum) rather than an intensity-weighted mean.
    rt_apex = float(rt0 + (float(apex + j0) + 0.5) * float(rt_bin_s))

    rt_lo = float(rt0 + float(lo + j0) * float(rt_bin_s))
    rt_hi = float(rt0 + float(hi + j0) * float(rt_bin_s))

    mz_lo = float(mz0 + float(mz_idx) * float(mz_bin))
    mz_hi = float(mz0 + float(mz_idx + 1) * float(mz_bin))
    mz_val = float(mz0 + (float(mz_idx) + 0.5) * float(mz_bin))
    return Feature(
        mz=mz_val,
        mz_min=mz_lo,
        mz_max=mz_hi,
        rt_min=rt_lo,
        rt_max=rt_hi,
        rt_mean=rt_apex,
        max_intensity=max_i,
        area=area,
        snr=float(snr) if np.isfinite(snr) else None,
        charge=None,
    )


def detect_features_xic_row(
    xic_full: np.ndarray,
    *,
    mz_idx: int,
    mz0: float,
    mz_bin: float,
    rt0: float,
    rt_bin_s: float,
    rt_j0: int,
    rt_j1: int,
    params: FeatureDetectParams,
) -> list[Feature]:
    xic_full = np.asarray(xic_full, dtype=np.float32)
    n_rt = int(xic_full.size)
    j0 = int(max(0, min(int(rt_j0), n_rt)))
    j1 = int(max(0, min(int(rt_j1), n_rt)))
    if j1 < j0:
        j0, j1 = j1, j0
    xic = xic_full[j0:j1] if (j0 != 0 or j1 != n_rt) else xic_full
    if xic.size == 0 or not np.any(xic > 0):
        return []

    out: list[Feature] = []
    n = int(xic.size)
    if n <= 0:
        return []

    w = int(max(params.smooth_rt_bins, 1))
    sx = smooth_xic_for_peak_picking(xic, window_bins=w)
    dt = float(rt_bin_s)
    if params.xic_peak is not None:
        rt = (np.arange(n, dtype=np.float64) + 0.5) * dt + float(rt0) + float(j0) * dt
        y64 = np.asarray(sx, dtype=np.float64)
        for pk in detect_xic_peaks(rt, y64, params=params.xic_peak):
            lo = int(np.searchsorted(rt, float(pk.rt_left_s), side="left"))
            hi = int(np.searchsorted(rt, float(pk.rt_right_s), side="right"))
            if hi <= lo or lo >= n:
                continue
            lo = int(max(0, min(lo, n - 1)))
            hi = int(max(lo + 1, min(hi, n)))
            apex = int(np.argmin(np.abs(rt - float(pk.rt_apex_s))))
            f = _xic_row_segment_to_feature(
                sx,
                j0=j0,
                lo=lo,
                hi=hi,
                apex=apex,
                params=params,
                mz0=mz0,
                mz_bin=mz_bin,
                mz_idx=mz_idx,
                rt0=rt0,
                rt_bin_s=rt_bin_s,
            )
            if f is not None:
                out.append(f)
    else:
        for l, apex, r in _peak_pick_1d_segments(sx):
            lo = int(max(l + 1, 0))
            hi = int(min(r, n))
            f = _xic_row_segment_to_feature(
                sx,
                j0=j0,
                lo=lo,
                hi=hi,
                apex=int(apex),
                params=params,
                mz0=mz0,
                mz_bin=mz_bin,
                mz_idx=mz_idx,
                rt0=rt0,
                rt_bin_s=rt_bin_s,
            )
            if f is not None:
                out.append(f)
    return out

