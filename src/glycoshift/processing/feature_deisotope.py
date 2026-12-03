from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from glycoshift.processing.features import Feature


def _rt_overlaps(a: Feature, b: Feature) -> bool:
    try:
        return float(min(a.rt_max, b.rt_max)) > float(max(a.rt_min, b.rt_min))
    except Exception:
        return False


def _mz_bin_index(*, mz0: float, mz_bin: float, mz_center: float) -> int:
    # Features are exactly 1 m/z-bin wide in the current detector. We compute the
    # nearest bin center index.
    return int(np.floor(((float(mz_center) - float(mz0)) / float(mz_bin)) + 0.5))


@dataclass(frozen=True, slots=True)
class FeatureDeisotopeStats:
    input_features: int
    output_features: int
    collapsed_features: int
    max_charge: int
    max_isotopes: int
    merged_groups: int


def deisotope_features(
    feats: list[Feature],
    *,
    mz0: float,
    mz_bin: float,
    max_charge: int = 4,
    max_isotopes: int = 6,
    require_rt_overlap: bool = True,
    rt_merge: Literal["union", "intersection", "keep_mono"] = "union",
    bin_tolerance_bins: float = 0.5,
    rt_mean_tol_s: float | None = None,
    mono_min_ratio_to_next: float = 0.5,
    neighbor_min_ratio: float = 0.10,
) -> tuple[list[Feature], FeatureDeisotopeStats]:
    """
    Deisotope a list of detected features (feature-level deisotoping).

    Charge-first workflow:
    - Iterate charge states from highest to lowest.
    - Walk remaining features in ascending m/z (bin order).
    - Treat each unassigned feature as a candidate monoisotopic peak.
    - Look forward for up to N isotopes at spacing 1.003355/z (C13).
    - If at least one isotope is found, assign charge and collapse the chain into the mono
      by summing area and max_intensity, and merging RT bounds.

    When a chain is found, all members are collapsed into the monoisotopic bin:
    - area: summed
    - max_intensity: summed
    - rt bounds: union / intersection / keep_mono
    - rt_mean: area-weighted mean

    Returns (new_features, stats).
    """
    feats_in = list(feats) if feats else []
    n_in = int(len(feats_in))
    if n_in <= 1:
        stats = FeatureDeisotopeStats(
            input_features=n_in,
            output_features=n_in,
            collapsed_features=0,
            max_charge=int(max(max_charge, 1)),
            max_isotopes=int(max(max_isotopes, 1)),
            merged_groups=0,
        )
        return feats_in, stats

    mz0 = float(mz0)
    mz_bin = float(mz_bin)
    if not (np.isfinite(mz0) and np.isfinite(mz_bin)) or mz_bin <= 0:
        stats = FeatureDeisotopeStats(
            input_features=n_in,
            output_features=n_in,
            collapsed_features=0,
            max_charge=int(max(max_charge, 1)),
            max_isotopes=int(max(max_isotopes, 1)),
            merged_groups=0,
        )
        return feats_in, stats

    max_charge_i = int(max(max_charge, 1))
    max_iso_i = int(max(max_isotopes, 1))
    tol_bins = float(bin_tolerance_bins)
    if not np.isfinite(tol_bins) or tol_bins < 0:
        tol_bins = 0.5
    neighbor_ratio_min = float(neighbor_min_ratio)
    if not np.isfinite(neighbor_ratio_min) or neighbor_ratio_min < 0.0:
        neighbor_ratio_min = 0.10

    # Precompute bin index for each feature (nearest bin center).
    f_bin = np.asarray(
        [_mz_bin_index(mz0=mz0, mz_bin=mz_bin, mz_center=float(f.mz)) for f in feats_in],
        dtype=np.int64,
    )

    # Map bin index -> list of feature indices in that bin.
    by_bin: dict[int, list[int]] = {}
    for idx, b in enumerate(f_bin.tolist()):
        by_bin.setdefault(int(b), []).append(int(idx))

    consumed = np.zeros(n_in, dtype=bool)
    assigned = np.zeros(n_in, dtype=bool)
    merged_groups = 0

    # C13 spacing in m/z.
    c13 = 1.003355

    def _tol_rt_for(mono: Feature) -> float:
        if rt_mean_tol_s is not None and np.isfinite(float(rt_mean_tol_s)) and float(rt_mean_tol_s) > 0:
            return float(rt_mean_tol_s)
        try:
            w = float(mono.rt_max) - float(mono.rt_min)
        except Exception:
            w = 0.0
        return float(np.clip(0.10 * max(w, 0.0), 2.0, 30.0))

    def _rt_ok(mono: Feature, cand: Feature, tol_rt: float) -> bool:
        if require_rt_overlap and not _rt_overlaps(mono, cand):
            return False
        try:
            return abs(float(mono.rt_mean) - float(cand.rt_mean)) <= float(tol_rt)
        except Exception:
            return False

    def _pick_best_candidate(cands: list[int], *, mono: Feature, tol_rt: float) -> int | None:
        pick = None
        pick_key = None
        for ii in cands:
            if bool(consumed[ii]):
                continue
            if not _rt_ok(mono, feats_in[ii], tol_rt):
                continue
            key = (float(feats_in[ii].area), float(feats_in[ii].max_intensity))
            if pick_key is None or key > pick_key:
                pick_key = key
                pick = int(ii)
        return pick

    def _merge_chain(chain: list[int], *, z: int) -> Feature:
        mono = feats_in[int(chain[0])]
        chain_feats = [feats_in[int(ii)] for ii in chain]
        area_sum = float(sum(float(f.area) for f in chain_feats))
        max_i_sum = float(sum(float(f.max_intensity) for f in chain_feats))

        # RT merge
        if rt_merge == "keep_mono":
            rt_lo = float(mono.rt_min)
            rt_hi = float(mono.rt_max)
        elif rt_merge == "intersection":
            rt_lo = float(max(float(f.rt_min) for f in chain_feats))
            rt_hi = float(min(float(f.rt_max) for f in chain_feats))
            if rt_hi < rt_lo:
                rt_lo, rt_hi = float(mono.rt_min), float(mono.rt_max)
        else:  # union
            rt_lo = float(min(float(f.rt_min) for f in chain_feats))
            rt_hi = float(max(float(f.rt_max) for f in chain_feats))

        # Area-weighted RT mean (fallback to mono).
        if area_sum > 0 and np.isfinite(area_sum):
            rt_mean = float(sum(float(f.rt_mean) * float(f.area) for f in chain_feats) / area_sum)
        else:
            rt_mean = float(mono.rt_mean)

        return Feature(
            mz=float(mono.mz),
            mz_min=float(mono.mz_min),
            mz_max=float(mono.mz_max),
            rt_min=float(rt_lo),
            rt_max=float(rt_hi),
            rt_mean=float(rt_mean),
            max_intensity=float(max_i_sum),
            area=float(area_sum),
            snr=getattr(mono, "snr", None),
            charge=int(z),
        )

    def _neighbor_intensity_ratios_ok(chain: list[int]) -> bool:
        for a_idx, b_idx in zip(chain, chain[1:]):
            try:
                a = float(feats_in[int(a_idx)].max_intensity)
                b = float(feats_in[int(b_idx)].max_intensity)
            except Exception:
                return False
            hi = max(a, b)
            lo = min(a, b)
            if hi <= 0.0 or not np.isfinite(hi) or not np.isfinite(lo):
                return False
            if (lo / hi) < neighbor_ratio_min:
                return False
        return True

    # Stable order: ascending bin, then RT mean.
    order = list(range(n_in))
    order.sort(key=lambda i: (int(f_bin[int(i)]), float(getattr(feats_in[int(i)], "rt_mean", 0.0) or 0.0)))

    out: list[Feature] = []

    for z in range(int(max_charge_i), 0, -1):
        dm = float(c13) / float(z)
        step_bins_f = float(dm) / float(mz_bin)
        if not np.isfinite(step_bins_f) or step_bins_f <= 0:
            continue

        for idx in order:
            if bool(consumed[int(idx)]) or bool(assigned[int(idx)]):
                continue

            mono_idx = int(idx)
            mono = feats_in[int(mono_idx)]
            b_mono = int(f_bin[int(mono_idx)])
            tol_rt = _tol_rt_for(mono)

            chain: list[int] = [int(mono_idx)]
            for k in range(1, max_iso_i + 1):
                exp_bin_f = float(b_mono) + float(k) * float(step_bins_f)
                b_exp = int(np.floor(exp_bin_f + 0.5))
                if abs(float(b_exp) - exp_bin_f) > tol_bins:
                    break
                cands = by_bin.get(int(b_exp), [])
                if not cands:
                    break
                pick = _pick_best_candidate(cands, mono=mono, tol_rt=tol_rt)
                if pick is None:
                    break
                # Avoid duplicates in the chain.
                if int(pick) in set(chain):
                    break
                chain.append(int(pick))

            if len(chain) < 2:
                continue

            # Mono ratio check vs M+1.
            try:
                mono_i = float(mono.max_intensity)
                next_i = float(feats_in[int(chain[1])].max_intensity)
            except Exception:
                continue
            if next_i > 0 and mono_i < float(mono_min_ratio_to_next) * next_i:
                continue

            if not _neighbor_intensity_ratios_ok(chain):
                continue

            merged = _merge_chain(chain, z=int(z))
            out.append(merged)
            merged_groups += 1
            assigned[int(mono_idx)] = True
            # Consume isotopes (but not the mono itself).
            for ii in chain[1:]:
                consumed[int(ii)] = True
                assigned[int(ii)] = True

    # Add remaining unconsumed, unassigned features.
    for idx in order:
        if bool(consumed[int(idx)]):
            continue
        if bool(assigned[int(idx)]):
            continue
        out.append(feats_in[int(idx)])

    # Keep output sorted like feature list is typically shown (area desc, maxI desc).
    out.sort(key=lambda f: (float(f.area), float(f.max_intensity)), reverse=True)

    stats = FeatureDeisotopeStats(
        input_features=n_in,
        output_features=int(len(out)),
        collapsed_features=int(n_in - len(out)),
        max_charge=int(max_charge_i),
        max_isotopes=int(max_iso_i),
        merged_groups=int(merged_groups),
    )
    return out, stats

