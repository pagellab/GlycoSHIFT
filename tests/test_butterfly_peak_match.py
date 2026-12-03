import numpy as np

from glycoshift.processing.butterfly_peak_match import (
    MATCH_EXACT,
    MATCH_NONE,
    MATCH_SHIFT,
    classify_butterfly_peaks,
)


def test_exact_mz_and_abundance_match() -> None:
    mz_i = np.array([100.0, 200.0], dtype=float)
    int_i = np.array([100.0, 50.0], dtype=float)
    mz_j = np.array([100.01, 300.0], dtype=float)
    int_j = np.array([110.0, 10.0], dtype=float)
    cls_i, cls_j = classify_butterfly_peaks(
        mz_i,
        int_i,
        mz_j,
        int_j,
        mz_tol_da=0.02,
        abundance_ratio_max=3.0,
        shift_da=14.0,
    )
    assert cls_i[0] == MATCH_EXACT
    assert cls_j[0] == MATCH_EXACT
    assert cls_i[1] == MATCH_NONE
    assert cls_j[1] == MATCH_NONE


def test_abundance_ratio_rejects_match() -> None:
    mz_i = np.array([100.0], dtype=float)
    int_i = np.array([100.0], dtype=float)
    mz_j = np.array([100.0], dtype=float)
    int_j = np.array([400.0], dtype=float)
    cls_i, cls_j = classify_butterfly_peaks(
        mz_i,
        int_i,
        mz_j,
        int_j,
        mz_tol_da=0.02,
        abundance_ratio_max=3.0,
        shift_da=14.0,
    )
    assert cls_i[0] == MATCH_NONE
    assert cls_j[0] == MATCH_NONE


def test_shifted_match_after_exact_phase() -> None:
    mz_i = np.array([100.0, 250.0], dtype=float)
    int_i = np.array([80.0, 60.0], dtype=float)
    mz_j = np.array([114.0, 250.0], dtype=float)
    int_j = np.array([90.0, 5.0], dtype=float)
    cls_i, cls_j = classify_butterfly_peaks(
        mz_i,
        int_i,
        mz_j,
        int_j,
        mz_tol_da=0.02,
        abundance_ratio_max=3.0,
        shift_da=14.0,
    )
    assert cls_i[0] == MATCH_SHIFT
    assert cls_j[0] == MATCH_SHIFT
    assert cls_i[1] == MATCH_NONE
    assert cls_j[1] == MATCH_NONE


def test_one_to_one_matching() -> None:
    mz_i = np.array([100.0, 100.005], dtype=float)
    int_i = np.array([200.0, 100.0], dtype=float)
    mz_j = np.array([100.0], dtype=float)
    int_j = np.array([180.0], dtype=float)
    cls_i, cls_j = classify_butterfly_peaks(
        mz_i,
        int_i,
        mz_j,
        int_j,
        mz_tol_da=0.02,
        abundance_ratio_max=3.0,
        shift_da=14.0,
    )
    assert int(cls_j[0] == MATCH_EXACT)
    assert int(np.sum(cls_i == MATCH_EXACT)) == 1
    assert int(np.sum(cls_i == MATCH_NONE)) == 1
