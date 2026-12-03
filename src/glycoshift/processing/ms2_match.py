from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from glycoshift.model.ms2_index import Ms2Index
from glycoshift.processing.feature_pairs import PROTON_MASS, FeaturePair
from glycoshift.processing.features import Feature

DEFAULT_PRECURSOR_PPM = 20.0
DEFAULT_MS2_PRECURSOR_MZ_TOL_DA = 0.05
DEFAULT_ISOTOPE_OFFSETS_DA: tuple[float, ...] = (0.0, 1.0, 2.0)
C13_MZ_SPACING = 1.003355


def precursor_match_targets(
    precursor_mz: float,
    *,
    charge: int | None = None,
    isotope_offsets_da: Sequence[float] = DEFAULT_ISOTOPE_OFFSETS_DA,
) -> list[float]:
    """
    m/z targets to compare against indexed MS2 precursors for a feature.

    Includes observed m/z isotopes and neutral-mass equivalents for files that
    store precursor neutral mass instead of m/z for [M+H]+.
    """
    pmz = float(precursor_mz)
    seen: set[float] = set()
    out: list[float] = []

    def add(value: float) -> None:
        v = float(value)
        if not np.isfinite(v) or v <= 0.0:
            return
        key = round(v, 5)
        if key in seen:
            return
        seen.add(key)
        out.append(v)

    for off in isotope_offsets_da:
        add(pmz + float(off))

    neutral = pmz - PROTON_MASS
    for off in isotope_offsets_da:
        add(neutral + float(off))

    z = int(charge) if charge is not None else 0
    if z > 1:
        step = C13_MZ_SPACING / float(z)
        for k in (1, 2):
            add(pmz + k * step)

    return out


@dataclass(frozen=True, slots=True)
class PairMs2Status:
    scan_ids_i: tuple[str, ...]
    scan_ids_j: tuple[str, ...]

    @property
    def level(self) -> Literal["red", "yellow", "green"]:
        n = int(bool(self.scan_ids_i)) + int(bool(self.scan_ids_j))
        if n >= 2:
            return "green"
        if n == 1:
            return "yellow"
        return "red"

    @property
    def tooltip(self) -> str:
        if self.level == "green":
            return "Both features have MS2 — click to open butterfly plot"
        if self.level == "yellow":
            side = "light" if self.scan_ids_i else "heavy"
            return f"MS2 for {side} feature only"
        return "No MS2 for either feature"


def effective_precursor_mz_tol_da(*, precursor_mz: float, mz_tol_da: float, ppm: float = DEFAULT_PRECURSOR_PPM) -> float:
    """Use at least Da tolerance and a ppm-based window for high m/z precursors."""
    pmz = abs(float(precursor_mz))
    da = float(max(mz_tol_da, 0.0))
    if np.isfinite(ppm) and ppm > 0.0 and np.isfinite(pmz) and pmz > 0.0:
        da = max(da, pmz * float(ppm) / 1_000_000.0)
    return float(da)


def expanded_feature_rt_window(feature: Feature) -> tuple[float, float] | None:
    """
    Feature RT interval expanded by half the chromatographic peak width.

    This captures DDA MS2 scans triggered on the leading/trailing edge of a peak
    without matching unrelated spectra far from the feature.
    """
    try:
        rt_min = float(feature.rt_min)
        rt_max = float(feature.rt_max)
    except Exception:
        return None
    if not (np.isfinite(rt_min) and np.isfinite(rt_max)):
        return None
    if rt_max < rt_min:
        rt_min, rt_max = rt_max, rt_min
    width = float(rt_max - rt_min)
    if width <= 0.0:
        return None
    pad = 0.5 * width
    return float(rt_min - pad), float(rt_max + pad)


def feature_precursor_mz_tol_da(feature: Feature, base_mz_tol_da: float) -> float:
    """
    Feature m/z values are bin centers, so include half the feature m/z width.

    The base tolerance accounts for MS2 precursor mass accuracy; the feature
    half-width accounts for the heatmap/bin uncertainty of the detected feature.
    """
    base = float(max(float(base_mz_tol_da), 0.0))
    try:
        mz_min = float(feature.mz_min)
        mz_max = float(feature.mz_max)
    except Exception:
        return base
    if not (np.isfinite(mz_min) and np.isfinite(mz_max)):
        return base
    width = abs(float(mz_max - mz_min))
    if width <= 0.0:
        return base
    return float(base + 0.5 * width)


def _find_ms2_scan_ids_in_rt_window(
    index: Ms2Index,
    *,
    precursor_mz: float,
    rt_min_s: float,
    rt_max_s: float,
    mz_tol_da: float,
    charge: int | None = None,
    isotope_offsets_da: Sequence[float] = DEFAULT_ISOTOPE_OFFSETS_DA,
) -> list[str]:
    if index.ms2_rt_seconds.size == 0:
        return []
    pmz = float(precursor_mz)
    rt_min = float(rt_min_s)
    rt_max = float(rt_max_s)
    if rt_max < rt_min:
        rt_min, rt_max = rt_max, rt_min
    if not (np.isfinite(pmz) and np.isfinite(rt_min) and np.isfinite(rt_max)):
        return []

    rt_ok = (index.ms2_rt_seconds >= rt_min) & (index.ms2_rt_seconds <= rt_max)
    if not np.any(rt_ok):
        return []

    out: list[str] = []
    seen: set[str] = set()
    targets = precursor_match_targets(
        pmz,
        charge=charge,
        isotope_offsets_da=isotope_offsets_da,
    )
    for target in targets:
        mz_tol = effective_precursor_mz_tol_da(precursor_mz=target, mz_tol_da=float(mz_tol_da))
        mz_ok = np.abs(index.ms2_precursor_mz - target) <= mz_tol
        mask = mz_ok & rt_ok
        if not np.any(mask):
            continue
        for idx in np.flatnonzero(mask):
            sid = str(index.ms2_scan_ids[int(idx)])
            if sid in seen:
                continue
            seen.add(sid)
            out.append(sid)
    return out


def find_ms2_scan_ids_for_feature(
    index: Ms2Index,
    *,
    precursor_mz: float,
    rt_apex_s: float,
    mz_tol_da: float,
    rt_tol_s: float,
    charge: int | None = None,
    isotope_offsets_da: Sequence[float] = DEFAULT_ISOTOPE_OFFSETS_DA,
) -> list[str]:
    """
    Return MS2 scan_ids whose precursor m/z and RT match a feature apex.

    Includes monoisotopic and isotope precursors (+1, +2 Da by default) within
    the same RT window. All matching scans are returned for later summing.
    """
    if index.ms2_rt_seconds.size == 0:
        return []
    pmz = float(precursor_mz)
    rt = float(rt_apex_s)
    rt_tol = float(max(rt_tol_s, 0.0))
    if not (np.isfinite(pmz) and np.isfinite(rt)):
        return []

    rt_ok = np.abs(index.ms2_rt_seconds - rt) <= rt_tol
    if not np.any(rt_ok):
        return []

    out: list[str] = []
    seen: set[str] = set()
    targets = precursor_match_targets(
        pmz,
        charge=charge,
        isotope_offsets_da=isotope_offsets_da,
    )
    for target in targets:
        mz_tol = effective_precursor_mz_tol_da(precursor_mz=target, mz_tol_da=float(mz_tol_da))
        mz_ok = np.abs(index.ms2_precursor_mz - target) <= mz_tol
        mask = mz_ok & rt_ok
        if not np.any(mask):
            continue
        for idx in np.flatnonzero(mask):
            sid = str(index.ms2_scan_ids[int(idx)])
            if sid in seen:
                continue
            seen.add(sid)
            out.append(sid)
    return out


def find_best_ms2_for_feature(
    index: Ms2Index,
    *,
    precursor_mz: float,
    rt_apex_s: float,
    mz_tol_da: float,
    rt_tol_s: float,
) -> str | None:
    """Return the matching MS2 scan whose RT is closest to ``rt_apex_s``."""
    ids = find_ms2_scan_ids_for_feature(
        index,
        precursor_mz=precursor_mz,
        rt_apex_s=rt_apex_s,
        mz_tol_da=mz_tol_da,
        rt_tol_s=rt_tol_s,
    )
    if not ids:
        return None
    if len(ids) == 1:
        return ids[0]
    rt = float(rt_apex_s)
    best_sid = ids[0]
    best_d = float("inf")
    id_to_rt = {str(sid): float(rt_s) for sid, rt_s in zip(index.ms2_scan_ids, index.ms2_rt_seconds)}
    for sid in ids:
        d = abs(id_to_rt.get(sid, float("nan")) - rt)
        if d < best_d:
            best_d = d
            best_sid = sid
    return best_sid


def ms2_scan_ids_for_feature(
    index: Ms2Index | None,
    feature: Feature,
    *,
    mz_tol_da: float,
    rt_tol_s: float,
    isotope_offsets_da: Sequence[float] = DEFAULT_ISOTOPE_OFFSETS_DA,
) -> tuple[str, ...]:
    if index is None or index.ms2_rt_seconds.size == 0:
        return ()
    z = getattr(feature, "charge", None)
    charge = int(z) if z is not None else None
    feature_mz_tol = feature_precursor_mz_tol_da(feature, float(mz_tol_da))
    rt_window = expanded_feature_rt_window(feature)
    if rt_window is not None:
        ids = _find_ms2_scan_ids_in_rt_window(
            index,
            precursor_mz=float(feature.mz),
            rt_min_s=rt_window[0],
            rt_max_s=rt_window[1],
            mz_tol_da=feature_mz_tol,
            charge=charge,
            isotope_offsets_da=isotope_offsets_da,
        )
    else:
        ids = find_ms2_scan_ids_for_feature(
            index,
            precursor_mz=float(feature.mz),
            rt_apex_s=float(feature.rt_mean),
            mz_tol_da=feature_mz_tol,
            rt_tol_s=float(rt_tol_s),
            charge=charge,
            isotope_offsets_da=isotope_offsets_da,
        )
    return tuple(ids)


def pair_ms2_status(
    index: Ms2Index | None,
    pair: FeaturePair,
    *,
    mz_tol_da: float,
    rt_tol_s: float,
    isotope_offsets_da: Sequence[float] = DEFAULT_ISOTOPE_OFFSETS_DA,
) -> PairMs2Status:
    ids_i = ms2_scan_ids_for_feature(
        index,
        pair.i,
        mz_tol_da=mz_tol_da,
        rt_tol_s=rt_tol_s,
        isotope_offsets_da=isotope_offsets_da,
    )
    ids_j = ms2_scan_ids_for_feature(
        index,
        pair.j,
        mz_tol_da=mz_tol_da,
        rt_tol_s=rt_tol_s,
        isotope_offsets_da=isotope_offsets_da,
    )
    return PairMs2Status(scan_ids_i=ids_i, scan_ids_j=ids_j)

