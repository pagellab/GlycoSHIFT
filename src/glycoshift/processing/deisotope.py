from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_C13_MASS_DIFF = 1.0033548378


@dataclass(frozen=True, slots=True)
class MzTol:
    mode: str = "ppm"  # "ppm" or "da"
    value: float = 10.0

    def window(self, mz: float) -> tuple[float, float]:
        v = float(self.value)
        if v <= 0:
            raise ValueError("MzTol.value must be > 0")
        if self.mode == "ppm":
            d = mz * (v * 1e-6)
            return mz - d, mz + d
        if self.mode == "da":
            return mz - v, mz + v
        raise ValueError("MzTol.mode must be 'ppm' or 'da'")


@dataclass(frozen=True, slots=True)
class DeisotopeParams:
    charges: tuple[int, ...] = (1, 2)
    mz_tol: MzTol = MzTol(mode="ppm", value=10.0)
    # Number of isotope steps (+1, +2, ...) to consider (Java logic effectively uses 3).
    max_isotopes: int = 3
    min_mono_intensity: float = 0.0
    # Java-style gate: require candidate isotope intensity >= min_isotope_ratio * last_intensity.
    min_isotope_ratio: float = 0.1
    # Java: exclude first-isotope matches where isotope/mono >= 2.5 (likely neutral loss etc.)
    max_first_iso_over_mono: float = 2.5
    # Java: subsequent isotope must not increase too much vs previous isotope.
    max_next_iso_over_prev: float = 1.2
    # Java: only scan forward within this m/z window from mono.
    search_window_mz: float = 5.0


def deisotope_centroid(
    mz: np.ndarray, intensity: np.ndarray, *, params: DeisotopeParams
) -> tuple[np.ndarray, np.ndarray]:
    """
    Collapse 13C isotope peaks into the monoisotopic peak for centroid MS1 spectra.

    This implementation follows the provided Java strategy:
    - Scan forward from each monoisotopic peak within a small m/z window (default 5 Da)
    - For iso=+1, try charge hypotheses (descending) to match expected m/z at ppm tolerance
    - Accept isotopes only if intensity is plausible (gated vs last intensity; extra checks)
    - Sum accepted isotope intensities into the monoisotopic peak and remove isotope peaks.
    """
    mz = np.asarray(mz, dtype=float)
    inten = np.asarray(intensity, dtype=float)
    n = int(min(mz.size, inten.size))
    if n == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    mz = mz[:n]
    inten = inten[:n]

    ok = np.isfinite(mz) & np.isfinite(inten)
    mz = mz[ok]
    inten = inten[ok]
    if mz.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)

    # Ensure mz is sorted ascending; keep intensities aligned.
    order_mz = np.argsort(mz)
    mz = mz[order_mz]
    inten = inten[order_mz]

    if params.min_mono_intensity > 0:
        # Don’t drop anything yet; just skip as mono candidates.
        pass

    charges = tuple(sorted({int(z) for z in params.charges if int(z) > 0}, reverse=True))
    if not charges:
        return mz.astype(float), inten.astype(float)
    max_iso = int(max(params.max_isotopes, 0))
    if max_iso <= 0:
        return mz.astype(float), inten.astype(float)

    dev_ppm = float(params.mz_tol.value) if params.mz_tol.mode == "ppm" else None
    dev_da = float(params.mz_tol.value) if params.mz_tol.mode == "da" else None
    search_window = float(max(params.search_window_mz, 0.0))
    min_ratio = float(max(params.min_isotope_ratio, 0.0))
    max_first = float(max(params.max_first_iso_over_mono, 0.0))
    max_next = float(max(params.max_next_iso_over_prev, 0.0))

    # Work on a mutable copy of intensities.
    out_i = inten.astype(float).copy()

    n = int(mz.size)
    for i in range(n - 1):
        mono_int = float(out_i[i])
        if mono_int <= 0:
            continue
        if params.min_mono_intensity > 0 and mono_int < float(params.min_mono_intensity):
            continue

        mono_mz = float(mz[i])
        last_int = mono_int
        z_chosen: int | None = None
        iso_sum = mono_int
        iso = 1

        j = i + 1
        # Scan forward like Java: always advance j; stop when mass too large or iso limit reached.
        while j < n and float(mz[j]) < (mono_mz + search_window) and iso <= max_iso:
            mass = float(mz[j])
            inten_j = float(out_i[j])

            if inten_j > 0 and (min_ratio <= 0 or inten_j > (min_ratio * last_int)):
                if iso == 1:
                    # Try charge hypotheses from max to 1.
                    for z in charges:
                        expected = mono_mz + (iso * _C13_MASS_DIFF) / float(z)
                        ok = False
                        if dev_ppm is not None:
                            ok = (abs((expected - mass) / mono_mz) * 1e6) < dev_ppm
                        else:
                            ok = abs(expected - mass) < float(dev_da)
                        if not ok:
                            continue
                        # Exclude unlikely matches (loss of 1 etc.)
                        if (inten_j / mono_int) >= max_first:
                            continue
                        z_chosen = int(z)
                        last_int = inten_j
                        iso_sum += inten_j
                        out_i[j] = 0.0
                        iso += 1
                        break
                else:
                    if z_chosen is not None:
                        expected = mono_mz + (iso * _C13_MASS_DIFF) / float(z_chosen)
                        ok = False
                        if dev_ppm is not None:
                            ok = (abs((expected - mass) / mono_mz) * 1e6) < dev_ppm
                        else:
                            ok = abs(expected - mass) < float(dev_da)
                        if ok and (inten_j <= (last_int * max_next)):
                            last_int = inten_j
                            iso_sum += inten_j
                            out_i[j] = 0.0
                            iso += 1
            j += 1

        out_i[i] = iso_sum

    keep = out_i > 0
    return mz[keep].astype(float), out_i[keep].astype(float)

