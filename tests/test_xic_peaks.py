import numpy as np

from glycoshift.processing.xic_peaks import XicPeakDetectParams, detect_xic_peaks


def _gaussian(rt: np.ndarray, center: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((rt - center) / sigma) ** 2)


def test_detect_xic_peaks_two_resolved_gaussians() -> None:
    rt = np.linspace(0.0, 300.0, 600, dtype=float)
    y = _gaussian(rt, 100.0, 4.0, 5000.0) + _gaussian(rt, 180.0, 5.0, 3000.0)
    y += np.random.default_rng(0).normal(0.0, 15.0, rt.size)
    y = np.maximum(y, 0.0)
    peaks = detect_xic_peaks(
        rt,
        y,
        params=XicPeakDetectParams(
            prominence_rel=0.03,
            prominence_abs=50.0,
            min_distance_s=8.0,
            baseline_smooth_bins=0,
            max_peaks=20,
        ),
    )
    assert len(peaks) == 2
    peaks_rt = sorted(p.rt_apex_s for p in peaks)
    assert 90.0 < peaks_rt[0] < 110.0
    assert 170.0 < peaks_rt[1] < 195.0


def test_detect_xic_peaks_respects_max_peaks() -> None:
    rt = np.linspace(0.0, 500.0, 1000, dtype=float)
    y = np.zeros_like(rt)
    for c in (50.0, 120.0, 200.0, 280.0, 360.0):
        y += _gaussian(rt, c, 3.0, 2000.0)
    peaks = detect_xic_peaks(rt, y, params=XicPeakDetectParams(min_distance_s=15.0, max_peaks=2))
    assert len(peaks) <= 2


def test_detect_xic_peaks_empty_on_flat() -> None:
    rt = np.linspace(0.0, 100.0, 200, dtype=float)
    y = np.ones_like(rt) * 1.0
    peaks = detect_xic_peaks(rt, y, params=XicPeakDetectParams(prominence_rel=0.5))
    assert peaks == []


def test_detect_xic_peaks_merges_shallow_shoulder_apexes() -> None:
    """One broad asymmetric peak with multiple shoulders should report a single apex."""
    rt = np.linspace(1040.0, 1100.0, 61, dtype=float)
    y = np.zeros_like(rt)
    apex_main = 22
    for i in range(rt.size):
        if i <= apex_main:
            y[i] = 11000.0 * (i / float(apex_main))
        else:
            y[i] = max(1200.0, 11000.0 - 420.0 * (i - apex_main))
    y[apex_main + 5] += 400.0
    y[apex_main + 11] += 250.0
    y[apex_main + 23] += 180.0
    peaks = detect_xic_peaks(
        rt,
        y,
        params=XicPeakDetectParams(
            prominence_rel=0.02,
            min_distance_s=4.0,
            valley_split_frac=0.5,
        ),
    )
    assert len(peaks) == 1
    assert abs(float(peaks[0].rt_apex_s) - float(rt[apex_main])) < 2.0


def test_detect_xic_peaks_keeps_resolved_peaks_with_deep_valley() -> None:
    rt = np.linspace(0.0, 200.0, 400, dtype=float)
    y = _gaussian(rt, 60.0, 5.0, 5000.0) + _gaussian(rt, 140.0, 5.0, 4500.0)
    peaks = detect_xic_peaks(
        rt,
        y,
        params=XicPeakDetectParams(
            prominence_rel=0.02,
            min_distance_s=8.0,
            valley_split_frac=0.5,
        ),
    )
    assert len(peaks) == 2
