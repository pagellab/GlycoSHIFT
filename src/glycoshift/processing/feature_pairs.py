from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from glycoshift.processing.features import Feature

PROTON_MASS = 1.007276466812

AbundanceMetric = Literal["max_i", "auc"]


def feature_mass(*, mz: float, z: int | None) -> float:
    """
    Compute a feature mass from m/z and charge using the project's convention:

        mass = m/z * abs(z) + PROTON_MASS * z

    If z is missing/invalid, fall back to m/z.
    """
    if z is None:
        return float(mz)
    try:
        zi = int(z)
    except Exception:
        return float(mz)
    if zi == 0:
        return float(mz)
    return float(mz) * float(abs(zi)) + float(PROTON_MASS) * float(zi)


def _abundance(f: Feature, metric: AbundanceMetric) -> float:
    if metric == "auc":
        return float(getattr(f, "area", 0.0) or 0.0)
    return float(getattr(f, "max_intensity", 0.0) or 0.0)


def _abundance_ok(a: float, b: float, max_ratio: float) -> bool:
    if a <= 0 or b <= 0:
        return False
    lo, hi = (a, b) if a <= b else (b, a)
    return (hi / lo) <= float(max_ratio)


@dataclass(frozen=True, slots=True)
class FeaturePair:
    # Lower-mass feature
    i: Feature
    # Higher-mass feature
    j: Feature
    mass_i: float
    mass_j: float
    delta_mass: float
    delta_rt_mean_s: float  # signed: rt_j - rt_i
    abundance_i: float
    abundance_j: float
    abundance_ratio: float  # abundance_j / abundance_i


def find_feature_pairs(
    feats: Iterable[Feature],
    *,
    delta_mass: float = 14.0,
    delta_mass_tol: float = 0.02,
    rt_mean_max_s: float = 60.0,
    abundance_metric: AbundanceMetric = "max_i",
    abundance_ratio_max: float = 3.0,
) -> list[FeaturePair]:
    """
    Find pairs whose mass difference is within tolerance, whose RT mean is close,
    and whose abundance ratio is not too extreme.

    Direction is normalized: i is always the lower-mass feature, j the higher-mass.
    """
    work = list(feats or [])
    out: list[FeaturePair] = []

    dm_t = float(delta_mass)
    dm_eps = float(delta_mass_tol)
    lo_d = abs(dm_t) - dm_eps
    hi_d = abs(dm_t) + dm_eps
    if lo_d < 0:
        lo_d = 0.0
    rt_max = float(rt_mean_max_s)

    masses: list[float] = []
    abuns: list[float] = []
    for f in work:
        z = getattr(f, "charge", None)
        masses.append(feature_mass(mz=float(getattr(f, "mz", 0.0)), z=z))
        abuns.append(_abundance(f, abundance_metric))

    n = len(work)
    for a_idx in range(n):
        fa = work[a_idx]
        ma = float(masses[a_idx])
        ra = float(getattr(fa, "rt_mean", 0.0) or 0.0)
        aa = float(abuns[a_idx])
        for b_idx in range(a_idx + 1, n):
            fb = work[b_idx]
            mb = float(masses[b_idx])
            dmass = abs(ma - mb)
            if not (lo_d <= dmass <= hi_d):
                continue
            rb = float(getattr(fb, "rt_mean", 0.0) or 0.0)
            drt_signed = float(rb - ra)
            drt_abs = abs(float(drt_signed))
            if drt_abs > rt_max:
                continue
            ab = float(abuns[b_idx])
            if not _abundance_ok(aa, ab, float(abundance_ratio_max)):
                continue

            # Normalize direction by (mass, mz, rt_mean) for stability.
            fi, fj = fa, fb
            mi, mj = ma, mb
            ai, aj = aa, ab
            if (mj, float(getattr(fj, "mz", 0.0) or 0.0), rb) < (
                mi,
                float(getattr(fi, "mz", 0.0) or 0.0),
                ra,
            ):
                fi, fj = fj, fi
                mi, mj = mj, mi
                ai, aj = aj, ai
                ra, rb = rb, ra
                drt_signed = -float(drt_signed)

            ratio = (aj / ai) if ai > 0 else float("nan")
            out.append(
                FeaturePair(
                    i=fi,
                    j=fj,
                    mass_i=float(mi),
                    mass_j=float(mj),
                    delta_mass=float(dmass),
                    delta_rt_mean_s=float(drt_signed),
                    abundance_i=float(ai),
                    abundance_j=float(aj),
                    abundance_ratio=float(ratio),
                )
            )

    # Stable ordering: by (mass_i, mass_j, rt_mean_i, rt_mean_j)
    out.sort(
        key=lambda p: (
            float(p.mass_i),
            float(p.mass_j),
            float(getattr(p.i, "rt_mean", 0.0) or 0.0),
            float(getattr(p.j, "rt_mean", 0.0) or 0.0),
        )
    )
    return out

