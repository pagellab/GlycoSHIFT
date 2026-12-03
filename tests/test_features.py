from dataclasses import replace

import numpy as np
import pytest

from glycoshift.processing.features import (
    Feature,
    FeatureDetectParams,
    chromatographic_snr,
    dedupe_adjacent_mz_features,
    dedupe_same_mz_overlapping_rt_features,
    detect_features_xic_bins,
    filter_features_by_min_snr,
    filter_features_keep_top_percent_by_area,
)
from glycoshift.processing.xic_smooth import _rolling_mean_1d, smooth_xic_for_peak_picking
from glycoshift.processing.xic_peaks import XicPeakDetectParams


def test_rolling_mean_1d_same_length_as_input() -> None:
    """Regression: rolling mean must match x length for pyqtgraph setData(rt, y)."""
    y = np.linspace(0.0, 1.0, 8735, dtype=np.float32)
    out = _rolling_mean_1d(y, 5)
    assert out.shape == y.shape


def test_filter_features_keep_top_percent_by_area() -> None:
    feats = [
        Feature(
            mz=500.0,
            mz_min=499.9,
            mz_max=500.1,
            rt_min=0.0,
            rt_max=1.0,
            rt_mean=0.5,
            max_intensity=100.0,
            area=float(100 - i),
            charge=None,
        )
        for i in range(100)
    ]
    # areas 100..1 — top 10% ⇒ ceil(10) = 10 largest (100..91)
    out = filter_features_keep_top_percent_by_area(feats, 10.0)
    assert len(out) == 10
    assert {round(float(f.area)) for f in out} == set(range(91, 101))


def test_auc_distribution_sink_collects_candidate_areas() -> None:
    """Candidate areas are appended before RT-width filtering (sink gets areas even if peak is rejected)."""
    img = np.zeros((5, 50), dtype=float)
    img[2, 10:21] = np.array([0, 1, 2, 4, 7, 9, 7, 4, 2, 1, 0], dtype=float)
    sink: list[float] = []
    feats = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=replace(
            FeatureDetectParams(
                min_rt_width_s=1.0,
                smooth_rt_bins=1,
                max_rt_width_s=0.01,
            ),
            auc_distribution_sink=sink,
        ),
    )
    assert feats == []
    assert len(sink) >= 1
    assert all(float(a) > 0 for a in sink)


def test_detect_features_xic_bins_single_peak() -> None:
    img = np.zeros((5, 50), dtype=float)
    # One m/z bin has a simple peak over RT bins 10..20
    img[2, 10:21] = np.array([0, 1, 2, 4, 7, 9, 7, 4, 2, 1, 0], dtype=float)

    feats = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=FeatureDetectParams(min_rt_width_s=1.0, smooth_rt_bins=1),
    )
    assert len(feats) == 1
    f = feats[0]
    assert abs(f.mz - (100.0 + (2.5 * 0.1))) < 1e-6
    assert f.mz_min < f.mz_max
    # With 10% apex clipping, bounds should be inside the >0 region.
    assert 10.0 <= f.rt_min <= 15.0
    assert 15.0 <= f.rt_max <= 21.0
    assert f.rt_min <= f.rt_mean <= f.rt_max
    assert f.max_intensity >= 1.0
    assert f.area > 0


def test_savgol_smoothing_reduces_shoulder_peak_on_asymmetric_trace() -> None:
    """SG before picking should not split a broad tail into a second apex like boxcar can."""
    n = 71
    xic = np.zeros(n, dtype=np.float32)
    apex = 28
    for i in range(n):
        if i <= apex:
            xic[i] = 8000.0 * (i / float(apex))
        else:
            xic[i] = max(2500.0, 8000.0 - 1500.0 * (i - apex))
    xic[34] += 250.0  # small shoulder bump ~6 s after main apex

    img = np.zeros((1, n), dtype=np.float32)
    img[0] = xic
    peak_params = XicPeakDetectParams(prominence_rel=0.02, min_distance_s=4.0)
    params = FeatureDetectParams(
        min_rt_width_s=1.0,
        smooth_rt_bins=9,
        xic_peak=peak_params,
    )
    feats = detect_features_xic_bins(
        img,
        mz0=732.0,
        mz_bin=0.01,
        rt_min=1035.0,
        rt_bin_s=1.0,
        params=params,
    )
    assert len(feats) == 1
    assert float(feats[0].rt_mean) < 1065.0

    boxcar = _rolling_mean_1d(xic, 9)
    assert len([i for i in range(1, n - 1) if boxcar[i] >= boxcar[i - 1] and boxcar[i] >= boxcar[i + 1]]) >= 2


def test_filter_features_by_min_snr() -> None:
    def _feat(snr: float | None) -> Feature:
        return Feature(
            mz=500.0,
            mz_min=499.9,
            mz_max=500.1,
            rt_min=0.0,
            rt_max=1.0,
            rt_mean=0.5,
            max_intensity=10.0,
            area=5.0,
            snr=snr,
        )

    feats = [_feat(2.0), _feat(3.0), _feat(5.0), _feat(None)]
    assert len(filter_features_by_min_snr(feats, 3.0)) == 3
    assert len(filter_features_by_min_snr(feats, 0.0)) == 4
    assert len(filter_features_by_min_snr(feats, None)) == 4


def test_chromatographic_snr_rejects_flat_noise_bump() -> None:
    """A small bump on a wiggling baseline should not get a high S/N."""
    wiggle = (np.sin(np.linspace(0.0, 40.0 * np.pi, 100)) * 10.0).astype(np.float32)
    sx = np.full(100, 100.0, dtype=np.float32) + wiggle
    sx[48:53] += 5.0
    snr = chromatographic_snr(sx, lo=45, hi=55, apex=50)
    assert snr < 2.0


def test_chromatographic_snr_sloping_baseline_with_scatter() -> None:
    """Noise should be estimated from blank flank scatter, not peak slopes."""
    t = np.linspace(0.0, 1.0, 120, dtype=np.float64)
    y = 50.0 + 100.0 * t + 12.0 * np.sin(24.0 * np.pi * t)
    y[58:63] += 8.0
    snr = chromatographic_snr(y.astype(np.float32), lo=55, hi=65, apex=60)
    assert snr < 3.0


def test_chromatographic_snr_isolated_peak_above_blank() -> None:
    """A clear apex on a low blank should not be penalized by in-peak baseline subtraction."""
    rt = np.linspace(1405.0, 1485.0, 81, dtype=np.float64)
    y = np.full(rt.size, 3.0, dtype=np.float64)
    y[:15] = np.linspace(2.0, 4.0, 15)
    y += 127.0 * np.exp(-0.5 * ((rt - 1446.8) / 8.0) ** 2)
    y[75:] = 10.0
    sx = smooth_xic_for_peak_picking(y.astype(np.float32), window_bins=13)
    apex = int(np.argmax(sx))
    hmv = 0.5 * float(sx[apex])
    lo = apex
    while lo > 0 and float(sx[lo - 1]) >= hmv:
        lo -= 1
    hi = apex + 1
    while hi < sx.size and float(sx[hi]) >= hmv:
        hi += 1
    snr = chromatographic_snr(sx, lo=lo, hi=hi, apex=apex, rt_bin_s=1.0)
    assert snr > 10.0


def test_feature_snr_uses_local_baseline() -> None:
    """S/N uses apex above local valley baseline, not raw apex / flank floor."""
    img = np.zeros((5, 50), dtype=float)
    img[2, :10] = 1.0
    img[2, 21:] = 1.0
    img[2, 10:21] = np.array([1, 2, 3, 5, 8, 10, 8, 5, 3, 2, 1], dtype=float)

    feats = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=FeatureDetectParams(min_rt_width_s=1.0, smooth_rt_bins=1),
    )
    assert len(feats) == 1
    f = feats[0]
    assert f.snr is not None
    assert f.snr > 3.0
    assert float(f.snr) < float(f.max_intensity)


def test_detect_features_xic_bins_with_xic_peak_params() -> None:
    """1D prominence-based list is used when xic_peak is set (heatmap / UI path)."""
    img = np.zeros((5, 50), dtype=float)
    img[2, 10:21] = np.array([0, 1, 2, 4, 7, 9, 7, 4, 2, 1, 0], dtype=float)

    feats = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=FeatureDetectParams(
            min_rt_width_s=1.0,
            smooth_rt_bins=1,
            xic_peak=XicPeakDetectParams(
                prominence_rel=0.02,
                prominence_abs=0.0,
                min_distance_s=0.0,
            ),
        ),
    )
    assert len(feats) == 1
    f = feats[0]
    assert 10.0 <= f.rt_min <= 20.0
    assert 10.0 <= f.rt_max <= 25.0


def test_detect_features_xic_bins_max_rt_width_filter() -> None:
    img = np.zeros((5, 50), dtype=float)
    # A wide peak over RT bins 5..35 (width ~30s)
    img[2, 5:36] = 5.0

    # With a max width smaller than the peak, it should be filtered out.
    feats0 = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=FeatureDetectParams(
            min_rt_width_s=1.0,
            max_rt_width_s=10.0,
            smooth_rt_bins=1,
        ),
    )
    assert feats0 == []

    # With a max width larger than the peak, it should pass.
    feats1 = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=FeatureDetectParams(
            min_rt_width_s=1.0,
            max_rt_width_s=60.0,
            smooth_rt_bins=1,
        ),
    )
    assert len(feats1) == 1


def test_detect_features_xic_bins_mz_smoothing_3bin_increases_area() -> None:
    img = np.zeros((5, 50), dtype=float)
    # Signal alternates between mz bin 2 and 3 across RT, simulating bin-edge toggling.
    for j in range(10, 21):
        if (j % 2) == 0:
            img[2, j] = 10.0
        else:
            img[3, j] = 10.0

    feats0 = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=FeatureDetectParams(
            min_rt_width_s=1.0,
            smooth_rt_bins=1,
            mz_smooth_3bin=False,
        ),
    )
    feats1 = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=FeatureDetectParams(
            min_rt_width_s=1.0,
            smooth_rt_bins=1,
            mz_smooth_3bin=True,
        ),
    )
    # With mz smoothing enabled, the feature in mz bin 2 should pick up neighbor signal,
    # yielding a larger AUC for that mz bin's detected peak.
    a0 = max([f.area for f in feats0 if abs(f.mz - (100.0 + (2.5 * 0.1))) < 1e-6] or [0.0])
    a1 = max([f.area for f in feats1 if abs(f.mz - (100.0 + (2.5 * 0.1))) < 1e-6] or [0.0])
    assert a1 >= a0


def test_dedupe_same_mz_overlapping_rt_drops_weaker() -> None:
    mz0 = 100.0
    mz_bin = 0.1
    f_hi = Feature(
        mz=100.25,
        mz_min=100.2,
        mz_max=100.3,
        rt_min=12.0,
        rt_max=22.0,
        rt_mean=17.0,
        max_intensity=200.0,
        area=800.0,
    )
    f_lo = Feature(
        mz=100.25,
        mz_min=100.2,
        mz_max=100.3,
        rt_min=13.0,
        rt_max=21.0,
        rt_mean=17.2,
        max_intensity=100.0,
        area=900.0,  # would sort first if by area, but we keep by max I
    )
    out = dedupe_same_mz_overlapping_rt_features(
        [f_lo, f_hi], mz0=mz0, mz_bin=mz_bin, rt_bin_s=1.0, rt_mean_tol_s=1.0
    )
    assert len(out) == 1
    assert out[0].max_intensity == pytest.approx(200.0)


def test_dedupe_adjacent_mz_features_keeps_stronger_duplicate() -> None:
    # Two features in adjacent m/z bins with the same RT bounds/mean.
    mz0 = 100.0
    mz_bin = 0.1
    f_hi = Feature(
        mz=100.25,
        mz_min=100.2,
        mz_max=100.3,
        rt_min=10.0,
        rt_max=20.0,
        rt_mean=15.0,
        max_intensity=100.0,
        area=500.0,
    )
    f_lo = Feature(
        mz=100.35,
        mz_min=100.3,
        mz_max=100.4,
        rt_min=10.5,
        rt_max=19.5,
        rt_mean=15.0,
        max_intensity=60.0,
        area=450.0,
    )
    out = dedupe_adjacent_mz_features(
        [f_lo, f_hi],
        mz0=mz0,
        mz_bin=mz_bin,
        rt_mean_tol_s=2.0,
        min_rt_overlap_frac=0.7,
        score="max_intensity",
    )
    assert len(out) == 1
    assert out[0].max_intensity == pytest.approx(100.0)


def test_detect_features_xic_bins_limits() -> None:
    img = np.zeros((5, 50), dtype=float)
    img[2, 10:21] = np.array([0, 1, 2, 4, 7, 9, 7, 4, 2, 1, 0], dtype=float)
    # Limits that exclude mz bin 2 (mz ~100.25)
    feats0 = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=FeatureDetectParams(min_rt_width_s=1.0, smooth_rt_bins=1, mz_min=100.4),
    )
    assert feats0 == []

    # Limits that include mz bin 2 but exclude RT range containing the peak
    feats1 = detect_features_xic_bins(
        img,
        mz0=100.0,
        mz_bin=0.1,
        rt_min=0.0,
        rt_bin_s=1.0,
        params=FeatureDetectParams(min_rt_width_s=1.0, smooth_rt_bins=1, rt_max=5.0),
    )
    assert feats1 == []

