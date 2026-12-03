from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Spectrum:
    scan_id: str
    ms_level: int
    rt_seconds: float
    mz: np.ndarray
    intensity: np.ndarray


@dataclass(frozen=True, slots=True)
class Chromatogram:
    rt_seconds: np.ndarray
    intensity: np.ndarray

