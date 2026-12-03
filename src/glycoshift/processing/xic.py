from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from glycoshift.io.base import MsDataReader
from glycoshift.model.types import Chromatogram


@dataclass(frozen=True, slots=True)
class MzTolerance:
    mode: str  # "ppm" or "da"
    value: float

    def window(self, mz: float) -> tuple[float, float]:
        if self.value <= 0:
            raise ValueError("tolerance must be > 0")
        if self.mode == "ppm":
            delta = mz * (self.value * 1e-6)
            return mz - delta, mz + delta
        if self.mode == "da":
            return mz - self.value, mz + self.value
        raise ValueError("mode must be 'ppm' or 'da'")


def extract_xic(
    reader: MsDataReader,
    scan_ids: list[str],
    rt_seconds: np.ndarray,
    *,
    mz_target: float,
    tolerance: MzTolerance,
) -> Chromatogram:
    lo, hi = tolerance.window(mz_target)
    out = np.zeros(len(scan_ids), dtype=float)

    for k, scan_id in enumerate(scan_ids):
        spec = reader.get_spectrum(scan_id)
        mz = spec.mz
        inten = spec.intensity
        if mz.size == 0:
            continue
        left = int(np.searchsorted(mz, lo, side="left"))
        right = int(np.searchsorted(mz, hi, side="right"))
        if right > left:
            out[k] = float(np.sum(inten[left:right]))

    return Chromatogram(rt_seconds=np.asarray(rt_seconds, dtype=float), intensity=out)


def extract_xic_range(
    reader: MsDataReader,
    scan_ids: list[str],
    rt_seconds: np.ndarray,
    *,
    mz_min: float,
    mz_max: float,
) -> Chromatogram:
    if mz_max < mz_min:
        mz_min, mz_max = mz_max, mz_min
    if not np.isfinite(mz_min) or not np.isfinite(mz_max):
        raise ValueError("mz_min/mz_max must be finite")

    out = np.zeros(len(scan_ids), dtype=float)
    for k, scan_id in enumerate(scan_ids):
        spec = reader.get_spectrum(scan_id)
        mz = spec.mz
        inten = spec.intensity
        if mz.size == 0:
            continue
        left = int(np.searchsorted(mz, mz_min, side="left"))
        right = int(np.searchsorted(mz, mz_max, side="right"))
        if right > left:
            out[k] = float(np.sum(inten[left:right]))

    return Chromatogram(rt_seconds=np.asarray(rt_seconds, dtype=float), intensity=out)

