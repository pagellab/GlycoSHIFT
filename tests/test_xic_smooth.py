import numpy as np

from glycoshift.processing.xic_smooth import (
    build_xic_display_curves,
    eval_gaussian_rt_kernel,
    peak_width_to_window_bins,
    resolve_window_bins,
    smooth_savgol,
    smooth_xic,
    smooth_xic_for_peak_picking,
    uniform_rt_line_grid,
)


def test_peak_width_to_window_bins_odd_and_scaled() -> None:
    assert peak_width_to_window_bins(6.0, 1.0) == 7
    assert peak_width_to_window_bins(6.0, 2.0) == 5


def test_resolve_window_bins_manual_override() -> None:
    assert resolve_window_bins(peak_width_s=6.0, dt_s=1.0, manual_bins=9) == 9
    assert resolve_window_bins(peak_width_s=6.0, dt_s=1.0, manual_bins=0) == 7


def test_smooth_xic_for_peak_picking_off_when_window_one() -> None:
    y = np.array([1.0, 5.0, 2.0], dtype=np.float32)
    out = smooth_xic_for_peak_picking(y, window_bins=1)
    assert np.shares_memory(out, y) or np.allclose(out, y)


def test_savgol_preserves_gaussian_apex() -> None:
    rt = np.linspace(0.0, 200.0, 400, dtype=np.float64)
    y = np.exp(-0.5 * ((rt - 100.0) / 6.0) ** 2).astype(np.float32) * 1000.0
    rng = np.random.default_rng(0)
    noisy = y + rng.normal(0.0, 30.0, y.size).astype(np.float32)
    out = smooth_savgol(noisy, window_bins=15, polyorder=3)
    assert abs(int(np.argmax(out)) - int(np.argmax(y))) <= 2


def test_smooth_xic_mean_off_when_window_one() -> None:
    y = np.array([1.0, 5.0, 2.0], dtype=np.float32)
    out = smooth_xic(y, method="mean", window_bins=1)
    assert np.allclose(out, y)


def test_gaussian_rt_kernel_smooths_uneven_scans_without_ringing() -> None:
    rt = np.array([0.0, 1.0, 2.5, 5.0, 9.0, 12.0, 14.0], dtype=np.float64)
    y = np.exp(-0.5 * ((rt - 7.0) / 2.0) ** 2)
    y[3] += 0.35
    y[4] -= 0.15
    rt_line = uniform_rt_line_grid(rt, dt_s=1.0)
    y_line = eval_gaussian_rt_kernel(rt, y, rt_line, sigma_s=2.5)
    assert rt_line.size > rt.size
    assert np.all(np.diff(rt_line) > 0)
    apex_line = float(rt_line[int(np.argmax(y_line))])
    assert abs(apex_line - 7.0) < 2.0
    # Broad kernel should not create extra peaks between sparse scans.
    dy = np.diff(y_line)
    sign_changes = int(np.sum(dy[1:] * dy[:-1] < 0))
    assert sign_changes <= 4


def test_build_xic_display_curves_gaussian_rt_returns_markers_and_dense_line() -> None:
    rt = np.array([0.0, 2.0, 7.0, 11.0, 15.0], dtype=np.float64)
    y = np.array([0.0, 100.0, 40000.0, 12000.0, 0.0], dtype=np.float64)
    rt_grid = np.linspace(0.0, 15.0, 16)
    rt_line, y_line, rt_m, y_m = build_xic_display_curves(
        rt,
        y,
        rt_grid,
        method="gaussian_rt",
        window_bins=1,
        peak_width_s=6.0,
        dt_s=1.0,
        manual_bins=0,
    )
    assert rt_m.size == rt.size
    assert np.allclose(rt_m, rt)
    assert np.allclose(y_m, y)
    assert rt_line.size > rt_m.size
    assert y_line.size == rt_line.size


def test_window_one_follows_scan_apex() -> None:
    rt = np.array([0.0, 2.0, 7.0, 11.0, 15.0], dtype=np.float64)
    y = np.array([0.0, 100.0, 40000.0, 12000.0, 0.0], dtype=np.float64)
    rt_grid = np.linspace(0.0, 15.0, 16)
    _rt_line, y_off, _rt_m, _y_m = build_xic_display_curves(
        rt,
        y,
        rt_grid,
        method="gaussian_rt",
        window_bins=1,
        peak_width_s=6.0,
        dt_s=1.0,
        manual_bins=1,
    )
    _rt_line2, y_auto, _, _ = build_xic_display_curves(
        rt,
        y,
        rt_grid,
        method="gaussian_rt",
        window_bins=7,
        peak_width_s=6.0,
        dt_s=1.0,
        manual_bins=0,
    )
    assert float(np.max(y_off)) >= 39000.0
    assert float(np.max(y_auto)) < float(np.max(y_off))
