from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import numpy as np

from glycoshift.model.types import Spectrum


@dataclass(frozen=True, slots=True)
class ScanMeta:
    scan_id: str
    ms_level: int
    rt_seconds: float
    tic: float
    precursor_mz: float | None = None


class MsDataReader(Protocol):
    def iter_scans(self) -> Iterable[ScanMeta]:
        ...

    def get_spectrum(self, scan_id: str) -> Spectrum:
        ...

    def close(self) -> None:
        ...

