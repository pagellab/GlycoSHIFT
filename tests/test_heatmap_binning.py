import numpy as np

from glycoshift.processing.heatmap_binning import average_rt_columns_by_scan_count


def test_average_two_scans_same_rt_bin() -> None:
    img = np.zeros((3, 4), dtype=np.float32)
    img[1, 2] = 200.0
    rt_counts = np.array([0, 0, 2, 0], dtype=np.int32)
    out = average_rt_columns_by_scan_count(img, rt_counts)
    assert float(out[1, 2]) == 100.0
    assert float(out[0, 2]) == 0.0


def test_average_single_scan_unchanged() -> None:
    img = np.array([[0.0, 50.0], [0.0, 0.0]], dtype=np.float32)
    rt_counts = np.array([0, 1], dtype=np.int32)
    out = average_rt_columns_by_scan_count(img, rt_counts)
    assert float(out[0, 1]) == 50.0


def test_zero_count_column_stays_zero() -> None:
    img = np.array([[10.0, 0.0, 30.0]], dtype=np.float32)
    rt_counts = np.array([1, 0, 3], dtype=np.int32)
    out = average_rt_columns_by_scan_count(img, rt_counts)
    assert float(out[0, 0]) == 10.0
    assert float(out[0, 1]) == 0.0
    assert float(out[0, 2]) == 10.0
