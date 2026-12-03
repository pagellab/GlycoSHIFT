import numpy as np

from glycoshift.gui.feature_xic_export import slice_feature_xic_from_heatmap


def test_slice_feature_xic_from_heatmap_window() -> None:
    img = np.zeros((5, 100), dtype=np.float32)
    img[2, 40:51] = 10.0
    rt, y, y_raw = slice_feature_xic_from_heatmap(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt0=0.0,
        rt_bin_s=1.0,
        mz_idx=2,
        rt_lo=35.0,
        rt_hi=55.0,
        mz_smooth_3bin=False,
    )
    assert y_raw is None
    assert rt.size == y.size
    assert rt.size >= 10
    assert float(np.max(y)) == 10.0
    assert float(rt[0]) >= 35.0
    assert float(rt[-1]) <= 55.5


def test_slice_respects_mz_smooth_3bin() -> None:
    img = np.zeros((3, 20), dtype=np.float32)
    img[0, 10] = 1.0
    img[1, 10] = 3.0
    img[2, 10] = 1.0
    _rt, y_plain, _ = slice_feature_xic_from_heatmap(
        img,
        mz0=100.0,
        mz_bin=1.0,
        rt0=0.0,
        rt_bin_s=1.0,
        mz_idx=1,
        rt_lo=0.0,
        rt_hi=20.0,
        mz_smooth_3bin=False,
    )
    _rt2, y_smooth, _ = slice_feature_xic_from_heatmap(
        img,
        mz0=100.0,
        mz_bin=1.0,
        rt0=0.0,
        rt_bin_s=1.0,
        mz_idx=1,
        rt_lo=0.0,
        rt_hi=20.0,
        mz_smooth_3bin=True,
    )
    assert float(y_plain[10]) == 3.0
    assert float(y_smooth[10]) < 3.0
    assert float(y_smooth[10]) > 1.0


def test_slice_applies_sg_on_full_row_before_window() -> None:
    img = np.zeros((1, 50), dtype=np.float32)
    img[0, 20:31] = np.array([0, 1, 3, 6, 10, 6, 3, 1, 0, 0, 0], dtype=np.float32)
    rt, y_sg, y_raw = slice_feature_xic_from_heatmap(
        img,
        mz0=100.0,
        mz_bin=1.0,
        rt0=0.0,
        rt_bin_s=1.0,
        mz_idx=0,
        rt_lo=18.0,
        rt_hi=32.0,
        smooth_rt_bins=5,
    )
    assert y_raw is not None
    assert rt.size == y_sg.size == y_raw.size
    assert float(np.max(y_sg)) > float(np.max(y_raw)) * 0.5
    assert float(np.max(y_sg)) <= float(np.max(y_raw)) + 1e-6
    assert float(y_sg[7]) > float(y_raw[7])
