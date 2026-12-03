import math

import pytest

from glycoshift.processing.feature_deisotope import deisotope_features
from glycoshift.processing.features import Feature


def _f(*, mz: float, rt_min: float, rt_max: float, area: float, max_i: float, mz0: float, mz_bin: float) -> Feature:
    # 1-bin wide feature around the nearest bin center.
    idx = int(math.floor(((mz - mz0) / mz_bin) + 0.5))
    mz_min = mz0 + idx * mz_bin
    mz_max = mz0 + (idx + 1) * mz_bin
    mz_center = mz0 + (idx + 0.5) * mz_bin
    return Feature(
        mz=float(mz_center),
        mz_min=float(mz_min),
        mz_max=float(mz_max),
        rt_min=float(rt_min),
        rt_max=float(rt_max),
        rt_mean=float(0.5 * (rt_min + rt_max)),
        max_intensity=float(max_i),
        area=float(area),
        charge=None,
    )


def test_deisotope_merges_overlapping_chain_z1_union_rt_and_sums_intensity():
    mz0 = 100.0
    mz_bin = 0.10
    c13 = 1.003355
    dm = c13 / 1.0

    mono = _f(mz=200.0, rt_min=10.0, rt_max=20.0, area=100.0, max_i=50.0, mz0=mz0, mz_bin=mz_bin)
    iso1 = _f(
        mz=200.0 + dm,
        rt_min=12.0,
        rt_max=22.0,
        area=60.0,
        max_i=30.0,
        mz0=mz0,
        mz_bin=mz_bin,
    )
    iso2 = _f(
        mz=200.0 + 2.0 * dm,
        rt_min=11.0,
        rt_max=19.0,
        area=30.0,
        max_i=15.0,
        mz0=mz0,
        mz_bin=mz_bin,
    )

    out, stats = deisotope_features(
        [mono, iso1, iso2],
        mz0=mz0,
        mz_bin=mz_bin,
        max_charge=4,
        max_isotopes=6,
        require_rt_overlap=True,
        rt_merge="union",
        bin_tolerance_bins=0.5,
    )

    assert stats.input_features == 3
    assert stats.output_features == 1
    assert stats.collapsed_features == 2
    assert len(out) == 1
    merged = out[0]
    assert pytest.approx(merged.mz, rel=0, abs=1e-9) == mono.mz
    assert merged.mz_min == mono.mz_min
    assert merged.mz_max == mono.mz_max
    assert merged.rt_min == pytest.approx(10.0)
    assert merged.rt_max == pytest.approx(22.0)  # union
    assert merged.area == pytest.approx(190.0)
    assert merged.max_intensity == pytest.approx(95.0)
    assert merged.charge == 1


def test_deisotope_does_not_merge_without_rt_overlap():
    mz0 = 100.0
    mz_bin = 0.10
    c13 = 1.003355
    dm = c13 / 1.0

    mono = _f(mz=300.0, rt_min=10.0, rt_max=20.0, area=100.0, max_i=50.0, mz0=mz0, mz_bin=mz_bin)
    # Non-overlapping isotope in RT
    iso1 = _f(
        mz=300.0 + dm,
        rt_min=21.0,
        rt_max=30.0,
        area=60.0,
        max_i=30.0,
        mz0=mz0,
        mz_bin=mz_bin,
    )

    out, stats = deisotope_features(
        [mono, iso1],
        mz0=mz0,
        mz_bin=mz_bin,
        max_charge=4,
        max_isotopes=6,
        require_rt_overlap=True,
        rt_merge="union",
        bin_tolerance_bins=0.5,
    )

    assert stats.input_features == 2
    assert stats.output_features == 2
    assert stats.collapsed_features == 0
    assert len(out) == 2


def test_deisotope_prefers_matching_charge_state():
    mz0 = 100.0
    mz_bin = 0.10
    c13 = 1.003355
    dm_z2 = c13 / 2.0

    mono = _f(mz=400.0, rt_min=10.0, rt_max=20.0, area=100.0, max_i=50.0, mz0=mz0, mz_bin=mz_bin)
    # z=2 isotope spacing match
    iso1 = _f(
        mz=400.0 + dm_z2,
        rt_min=11.0,
        rt_max=19.0,
        area=80.0,
        max_i=40.0,
        mz0=mz0,
        mz_bin=mz_bin,
    )

    out, stats = deisotope_features(
        [mono, iso1],
        mz0=mz0,
        mz_bin=mz_bin,
        max_charge=4,
        max_isotopes=6,
        require_rt_overlap=True,
        rt_merge="union",
        bin_tolerance_bins=0.5,
    )

    assert stats.output_features == 1
    assert len(out) == 1
    merged = out[0]
    assert merged.area == pytest.approx(180.0)
    assert merged.max_intensity == pytest.approx(90.0)
    assert merged.charge == 2


def test_deisotope_lowest_mz_is_mono_even_if_m_plus_1_is_more_intense():
    mz0 = 100.0
    mz_bin = 0.10
    c13 = 1.003355
    dm = c13 / 1.0

    # Simulate higher-mass behavior where M+1 can be more intense than M,
    # but mono is still at least 50% of M+1 (required by deisotoping rule).
    mono = _f(mz=800.0, rt_min=10.0, rt_max=20.0, area=50.0, max_i=130.0, mz0=mz0, mz_bin=mz_bin)
    iso1 = _f(
        mz=800.0 + dm,
        rt_min=11.0,
        rt_max=19.0,
        area=120.0,
        max_i=250.0,  # more intense than mono
        mz0=mz0,
        mz_bin=mz_bin,
    )

    out, stats = deisotope_features(
        [iso1, mono],  # order intentionally not sorted
        mz0=mz0,
        mz_bin=mz_bin,
        max_charge=4,
        max_isotopes=6,
        require_rt_overlap=True,
        rt_merge="union",
        bin_tolerance_bins=0.5,
    )

    assert stats.output_features == 1
    merged = out[0]
    # Must collapse into the lowest-m/z bin (mono), not the most intense feature.
    assert merged.mz_min == mono.mz_min
    assert merged.mz_max == mono.mz_max
    assert merged.area == pytest.approx(mono.area + iso1.area)
    assert merged.max_intensity == pytest.approx(mono.max_intensity + iso1.max_intensity)


def test_deisotope_does_not_merge_if_mono_too_small_vs_m_plus_1():
    mz0 = 100.0
    mz_bin = 0.10
    c13 = 1.003355
    dm = c13 / 1.0

    mono = _f(mz=800.0, rt_min=10.0, rt_max=20.0, area=50.0, max_i=100.0, mz0=mz0, mz_bin=mz_bin)
    iso1 = _f(
        mz=800.0 + dm,
        rt_min=11.0,
        rt_max=19.0,
        area=120.0,
        max_i=250.0,  # mono is <50% of this => should not merge
        mz0=mz0,
        mz_bin=mz_bin,
    )

    out, stats = deisotope_features(
        [iso1, mono],
        mz0=mz0,
        mz_bin=mz_bin,
        max_charge=4,
        max_isotopes=6,
        require_rt_overlap=True,
        rt_merge="union",
        bin_tolerance_bins=0.5,
    )

    assert stats.output_features == 2
    assert stats.collapsed_features == 0


def test_deisotope_does_not_merge_if_neighbor_intensity_too_small():
    mz0 = 100.0
    mz_bin = 0.10
    c13 = 1.003355
    dm_z2 = c13 / 2.0

    mono = _f(mz=731.29, rt_min=10.0, rt_max=20.0, area=1000.0, max_i=100000.0, mz0=mz0, mz_bin=mz_bin)
    iso1 = _f(
        mz=731.29 + dm_z2,
        rt_min=10.0,
        rt_max=20.0,
        area=10.0,
        max_i=100.0,  # 0.1% of mono, too small to be a sensible neighbor
        mz0=mz0,
        mz_bin=mz_bin,
    )
    out, stats = deisotope_features(
        [mono, iso1],
        mz0=mz0,
        mz_bin=mz_bin,
        max_charge=4,
        max_isotopes=6,
        require_rt_overlap=True,
        rt_merge="union",
        bin_tolerance_bins=0.5,
        neighbor_min_ratio=0.10,
    )

    assert stats.output_features == 2
    assert stats.collapsed_features == 0
    assert [f.charge for f in out] == [None, None]

