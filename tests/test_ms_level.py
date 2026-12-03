"""
This file is primarily a standalone script for local exploration.

It is also discovered by pytest (because of the `test_*.py` naming), but it
depends on `pymzml`, which may not be installed in all environments.
"""

import pytest

pytest.importorskip("pymzml")

import numpy as np
from glycoshift.io.mzml_reader import MzmlReader

if __name__ == "__main__":
    path = r".\data\VB250820_008_PGC_BSMCaHRpH9VB_MS_NEG.mzML"
    rt_bin_s = 1.0

    r = MzmlReader(path)
    rt_ms1 = []
    rt_ms2 = []

    for spec in r.iter_spectra_streaming():
        lvl = int(getattr(spec, "ms_level", 0) or 0)
        rt_min = spec.scan_time_in_minutes()
        if rt_min is None:
            continue
        rt_s = float(rt_min) * 60.0
        if lvl == 1:
            rt_ms1.append(rt_s)
        elif lvl == 2:
            rt_ms2.append(rt_s)

    rt_ms1 = np.asarray(rt_ms1)
    rt_ms2 = np.asarray(rt_ms2)

    rt0 = min(np.nanmin(rt_ms1), np.nanmin(rt_ms2))
    rt1 = max(np.nanmax(rt_ms1), np.nanmax(rt_ms2))
    edges = np.arange(rt0, rt1 + rt_bin_s, rt_bin_s)

    c1, _ = np.histogram(rt_ms1, bins=edges)
    c2, _ = np.histogram(rt_ms2, bins=edges)

    gap_bins = np.where(c1 == 0)[0]
    print("MS1:", len(rt_ms1))
    print("MS2:", len(rt_ms2))
    print("RT bins with zero MS1:", len(gap_bins))
    print("Of those, bins with MS2 present:", int(np.sum((c1 == 0) & (c2 > 0))))