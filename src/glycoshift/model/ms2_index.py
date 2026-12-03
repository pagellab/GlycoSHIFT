from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Ms2Index:
    """Indexed MS2 scans with precursor m/z and retention time."""

    ms2_scan_ids: list[str]
    ms2_rt_seconds: np.ndarray
    ms2_precursor_mz: np.ndarray
    ms2_tic: np.ndarray

    @staticmethod
    def empty() -> "Ms2Index":
        return Ms2Index(
            ms2_scan_ids=[],
            ms2_rt_seconds=np.zeros(0, dtype=float),
            ms2_precursor_mz=np.zeros(0, dtype=float),
            ms2_tic=np.zeros(0, dtype=float),
        )

    @staticmethod
    def from_lists(
        *,
        scan_ids: list[str],
        rt_seconds: list[float],
        precursor_mz: list[float],
        tic: list[float],
    ) -> "Ms2Index":
        if not scan_ids:
            return Ms2Index.empty()
        rt_arr = np.asarray(rt_seconds, dtype=float)
        sort_idx = np.argsort(rt_arr)
        rt_arr = rt_arr[sort_idx]
        mz_arr = np.asarray(precursor_mz, dtype=float)[sort_idx]
        tic_arr = np.asarray(tic, dtype=float)[sort_idx]
        ids = [scan_ids[int(i)] for i in sort_idx]
        return Ms2Index(
            ms2_scan_ids=ids,
            ms2_rt_seconds=rt_arr,
            ms2_precursor_mz=mz_arr,
            ms2_tic=tic_arr,
        )
