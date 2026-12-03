from __future__ import annotations

from dataclasses import dataclass
import logging
import time

import numpy as np

from glycoshift.io.base import MsDataReader, ScanMeta
from glycoshift.model.ms2_index import Ms2Index

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ScanIndex:
    ms1_scan_ids: list[str]
    ms1_rt_seconds: np.ndarray
    ms1_tic: np.ndarray

    @staticmethod
    def build(reader: MsDataReader) -> "ScanIndex":
        ms1_index, _ms2 = ScanIndex.build_with_ms2(reader)
        return ms1_index

    @staticmethod
    def build_with_ms2(reader: MsDataReader) -> tuple["ScanIndex", Ms2Index]:
        t0 = time.perf_counter()
        ms1_ids: list[str] = []
        ms1_rt: list[float] = []
        ms1_tic: list[float] = []
        ms2_ids: list[str] = []
        ms2_rt: list[float] = []
        ms2_precursor: list[float] = []
        ms2_tic: list[float] = []

        n = 0
        last_log = t0
        for meta in reader.iter_scans():
            n += 1
            if meta.ms_level == 1:
                ms1_ids.append(meta.scan_id)
                ms1_rt.append(meta.rt_seconds)
                ms1_tic.append(meta.tic)
            elif meta.ms_level == 2 and meta.precursor_mz is not None:
                ms2_ids.append(meta.scan_id)
                ms2_rt.append(meta.rt_seconds)
                ms2_precursor.append(float(meta.precursor_mz))
                ms2_tic.append(meta.tic)

            now = time.perf_counter()
            if n == 1 or (n % 2000 == 0) or (now - last_log) >= 2.0:
                logger.info(
                    "Building scan index… %d total (ms1=%d, ms2=%d) (%.1fs)",
                    n,
                    len(ms1_ids),
                    len(ms2_ids),
                    now - t0,
                )
                last_log = now

        ms1_rt_arr = np.asarray(ms1_rt, dtype=float)
        ms1_tic_arr = np.asarray(ms1_tic, dtype=float)

        if ms1_rt_arr.size:
            sort_idx = np.argsort(ms1_rt_arr)
            ms1_rt_arr = ms1_rt_arr[sort_idx]
            ms1_tic_arr = ms1_tic_arr[sort_idx]
            ms1_ids = [ms1_ids[i] for i in sort_idx]

        ms1_index = ScanIndex(
            ms1_scan_ids=ms1_ids,
            ms1_rt_seconds=ms1_rt_arr,
            ms1_tic=ms1_tic_arr,
        )
        ms2_index = Ms2Index.from_lists(
            scan_ids=ms2_ids,
            rt_seconds=ms2_rt,
            precursor_mz=ms2_precursor,
            tic=ms2_tic,
        )
        logger.info(
            "Scan index ready: %d MS1, %d MS2 (%.2fs)",
            len(ms1_ids),
            len(ms2_ids),
            time.perf_counter() - t0,
        )
        return ms1_index, ms2_index

    def nearest_ms1_scan_id(self, rt_seconds: float) -> str | None:
        if self.ms1_rt_seconds.size == 0:
            return None
        idx = int(np.searchsorted(self.ms1_rt_seconds, rt_seconds))
        if idx <= 0:
            return self.ms1_scan_ids[0]
        if idx >= self.ms1_rt_seconds.size:
            return self.ms1_scan_ids[-1]

        left = idx - 1
        right = idx
        if abs(self.ms1_rt_seconds[right] - rt_seconds) < abs(self.ms1_rt_seconds[left] - rt_seconds):
            return self.ms1_scan_ids[right]
        return self.ms1_scan_ids[left]

    def ms1_scan_ids_in_range(self, rt_min: float, rt_max: float) -> list[str]:
        if self.ms1_rt_seconds.size == 0:
            return []
        lo = int(np.searchsorted(self.ms1_rt_seconds, rt_min, side="left"))
        hi = int(np.searchsorted(self.ms1_rt_seconds, rt_max, side="right"))
        return self.ms1_scan_ids[lo:hi]

