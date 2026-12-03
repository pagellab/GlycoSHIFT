import numpy as np

from glycoshift.model.ms2_index import Ms2Index
from glycoshift.processing.features import Feature
from glycoshift.processing.feature_pairs import FeaturePair
from glycoshift.processing.ms2_match import (
    PairMs2Status,
    expanded_feature_rt_window,
    feature_precursor_mz_tol_da,
    find_best_ms2_for_feature,
    find_ms2_scan_ids_for_feature,
    ms2_scan_ids_for_feature,
    pair_ms2_status,
)


def _feature(mz: float, rt: float) -> Feature:
    return Feature(
        mz=mz,
        mz_min=mz - 0.01,
        mz_max=mz + 0.01,
        rt_min=rt - 1.0,
        rt_max=rt + 1.0,
        rt_mean=rt,
        max_intensity=100.0,
        area=50.0,
    )


def _feature_with_bounds(mz: float, rt_min: float, rt_max: float, rt_mean: float) -> Feature:
    return Feature(
        mz=mz,
        mz_min=mz - 0.01,
        mz_max=mz + 0.01,
        rt_min=rt_min,
        rt_max=rt_max,
        rt_mean=rt_mean,
        max_intensity=100.0,
        area=50.0,
    )


def _index() -> Ms2Index:
    return Ms2Index.from_lists(
        scan_ids=["s1", "s2", "s3"],
        rt_seconds=[100.0, 105.0, 200.0],
        precursor_mz=[500.0, 500.01, 600.0],
        tic=[10.0, 20.0, 30.0],
    )


def test_find_ms2_scan_ids_returns_all_rt_matches() -> None:
    idx = _index()
    ids = find_ms2_scan_ids_for_feature(
        idx,
        precursor_mz=500.0,
        rt_apex_s=104.0,
        mz_tol_da=0.02,
        rt_tol_s=10.0,
    )
    assert ids == ["s1", "s2"]


def test_find_best_ms2_closest_rt() -> None:
    idx = _index()
    sid = find_best_ms2_for_feature(
        idx,
        precursor_mz=500.0,
        rt_apex_s=104.0,
        mz_tol_da=0.02,
        rt_tol_s=10.0,
    )
    assert sid == "s2"


def test_find_ms2_includes_isotope_precursors() -> None:
    idx = Ms2Index.from_lists(
        scan_ids=["mono", "m1", "m2", "other"],
        rt_seconds=[100.0, 100.5, 101.0, 100.0],
        precursor_mz=[500.0, 501.0, 502.0, 520.0],
        tic=[1.0, 1.0, 1.0, 1.0],
    )
    ids = find_ms2_scan_ids_for_feature(
        idx,
        precursor_mz=500.0,
        rt_apex_s=100.0,
        mz_tol_da=0.02,
        rt_tol_s=2.0,
    )
    assert ids == ["mono", "m1", "m2"]


def test_find_ms2_isotope_outside_rt_window_excluded() -> None:
    idx = Ms2Index.from_lists(
        scan_ids=["mono", "m1_far"],
        rt_seconds=[100.0, 200.0],
        precursor_mz=[500.0, 501.0],
        tic=[1.0, 1.0],
    )
    ids = find_ms2_scan_ids_for_feature(
        idx,
        precursor_mz=500.0,
        rt_apex_s=100.0,
        mz_tol_da=0.02,
        rt_tol_s=5.0,
    )
    assert ids == ["mono"]


def test_find_best_ms2_no_match() -> None:
    idx = _index()
    assert (
        find_best_ms2_for_feature(
            idx,
            precursor_mz=510.0,
            rt_apex_s=104.0,
            mz_tol_da=0.001,
            rt_tol_s=10.0,
        )
        is None
    )


def test_effective_precursor_mz_tol_uses_ppm_floor() -> None:
    from glycoshift.processing.ms2_match import effective_precursor_mz_tol_da

    tol = effective_precursor_mz_tol_da(precursor_mz=1000.0, mz_tol_da=0.02, ppm=20.0)
    assert tol >= 0.02
    assert tol >= 1000.0 * 20.0 / 1_000_000.0


def test_find_ms2_matches_indexed_neutral_mass() -> None:
    idx = Ms2Index.from_lists(
        scan_ids=["s1"],
        rt_seconds=[100.0],
        precursor_mz=[302.082708533188],  # neutral mass for [M+H]+ at ~303.09
        tic=[1.0],
    )
    feat = _feature(303.09, 100.0)
    ids = ms2_scan_ids_for_feature(idx, feat, mz_tol_da=0.05, rt_tol_s=10.0)
    assert ids == ("s1",)


def test_expanded_feature_rt_window_adds_half_width_padding() -> None:
    feat = _feature_with_bounds(500.0, 90.0, 110.0, 100.0)
    assert expanded_feature_rt_window(feat) == (80.0, 120.0)


def test_ms2_feature_match_uses_expanded_rt_bounds() -> None:
    idx = Ms2Index.from_lists(
        scan_ids=["early_edge", "late_edge", "outside"],
        rt_seconds=[82.0, 118.0, 125.0],
        precursor_mz=[500.0, 500.0, 500.0],
        tic=[1.0, 1.0, 1.0],
    )
    feat = _feature_with_bounds(500.0, 90.0, 110.0, 100.0)
    ids = ms2_scan_ids_for_feature(idx, feat, mz_tol_da=0.02, rt_tol_s=1.0)
    assert ids == ("early_edge", "late_edge")


def test_ms2_feature_match_includes_feature_mz_half_width() -> None:
    idx = Ms2Index.from_lists(
        scan_ids=["edge_mz"],
        rt_seconds=[912.0],
        precursor_mz=[440.128],
        tic=[1.0],
    )
    feat = Feature(
        mz=440.1925849914551,
        mz_min=440.1425849914551,
        mz_max=440.2425849914551,
        rt_min=910.0,
        rt_max=924.0,
        rt_mean=917.0,
        max_intensity=100.0,
        area=50.0,
        charge=1,
    )
    assert np.isclose(feature_precursor_mz_tol_da(feat, 0.05), 0.1)
    ids = ms2_scan_ids_for_feature(idx, feat, mz_tol_da=0.05, rt_tol_s=1.0)
    assert ids == ("edge_mz",)


def test_pair_ms2_status_levels() -> None:
    idx = _index()
    pair = FeaturePair(
        i=_feature(500.0, 100.0),
        j=_feature(600.0, 250.0),
        mass_i=500.0,
        mass_j=600.0,
        delta_mass=100.0,
        delta_rt_mean_s=150.0,
        abundance_i=1.0,
        abundance_j=1.0,
        abundance_ratio=1.0,
    )
    st = pair_ms2_status(idx, pair, mz_tol_da=0.02, rt_tol_s=10.0)
    assert st.level == "yellow"
    assert st.scan_ids_i == ("s1",)
    assert st.scan_ids_j == ()

    pair2 = FeaturePair(
        i=_feature(500.0, 100.0),
        j=_feature(600.0, 200.0),
        mass_i=500.0,
        mass_j=600.0,
        delta_mass=100.0,
        delta_rt_mean_s=100.0,
        abundance_i=1.0,
        abundance_j=1.0,
        abundance_ratio=1.0,
    )
    st2 = pair_ms2_status(idx, pair2, mz_tol_da=0.02, rt_tol_s=120.0)
    assert st2.level == "green"

    empty = pair_ms2_status(Ms2Index.empty(), pair, mz_tol_da=0.02, rt_tol_s=10.0)
    assert empty.level == "red"
    assert PairMs2Status((), ()).level == "red"
