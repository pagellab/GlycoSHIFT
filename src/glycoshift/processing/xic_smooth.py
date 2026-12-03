"""1D XIC smoothing kernels (numpy-only)."""

from __future__ import annotations

import numpy as np

MIN_DISTANCE_S_DEFAULT = 4.0
DEFAULT_PEAK_WIDTH_S = 6.0


def _rolling_mean_1d(y: np.ndarray, win: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    n = int(y.size)
    w = int(win)
    if w <= 1 or n < 2:
        return y
    if (w % 2) == 0:
        w += 1
    pad = (w - 1) // 2
    yp = np.pad(y.astype(np.float64), (pad, pad), mode="edge")
    c = np.concatenate([[0.0], np.cumsum(yp)])
    out = (c[w:] - c[:-w]) / float(w)
    return out.astype(np.float32)


def _odd_ceil(x: int, *, minimum: int = 5) -> int:
    v = int(max(minimum, x))
    if v % 2 == 0:
        v += 1
    return v


def peak_width_to_window_bins(peak_width_s: float, dt_s: float) -> int:
    """Map expected chromatographic peak width (seconds) to an odd RT bin window."""
    pw = float(peak_width_s)
    dt = float(dt_s)
    if not np.isfinite(pw) or pw <= 0:
        pw = float(DEFAULT_PEAK_WIDTH_S)
    if not np.isfinite(dt) or dt <= 0:
        dt = 1.0
    return _odd_ceil(int(round(pw / dt)))


def resolve_window_bins(
    *,
    peak_width_s: float,
    dt_s: float,
    manual_bins: int = 0,
) -> int:
    """Return manual window when > 0, otherwise auto-size from peak width."""
    mb = int(manual_bins)
    if mb > 0:
        return _odd_ceil(mb)
    return peak_width_to_window_bins(peak_width_s, dt_s)


def effective_peak_width_s(
    *,
    peak_width_s: float,
    min_rt_width_s: float = 0.0,
    min_distance_s: float = MIN_DISTANCE_S_DEFAULT,
) -> float:
    """Peak width used for auto window sizing (matches feature-detection scale)."""
    terms = [float(DEFAULT_PEAK_WIDTH_S)]
    if np.isfinite(float(peak_width_s)) and float(peak_width_s) > 0:
        terms.append(float(peak_width_s))
    if np.isfinite(float(min_rt_width_s)) and float(min_rt_width_s) > 0:
        terms.append(float(min_rt_width_s))
    if np.isfinite(float(min_distance_s)) and float(min_distance_s) > 0:
        terms.append(float(min_distance_s))
    return float(max(terms))


def _savgol_coeffs(window_bins: int, polyorder: int) -> np.ndarray:
    w = int(window_bins)
    if w % 2 == 0:
        w += 1
    p = int(min(polyorder, w - 1))
    p = max(0, p)
    half = w // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    order = np.arange(p + 1, dtype=np.float64)
    a = np.vander(x, N=p + 1, increasing=True)
    pinv = np.linalg.pinv(a)
    # Row 0 of pseudo-inverse: coefficients for smoothing (evaluate at x=0).
    return np.asarray(pinv[0], dtype=np.float64)


def smooth_savgol(y: np.ndarray, *, window_bins: int, polyorder: int = 3) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).ravel()
    n = int(y.size)
    w = _odd_ceil(int(window_bins))
    if w <= 1 or n < 2 or w > n:
        return y.astype(np.float32, copy=False) if y.dtype == np.float32 else y.astype(np.float64)
    p = int(min(polyorder, w - 2))
    p = max(1, p)
    coeffs = _savgol_coeffs(w, p)
    pad = w // 2
    yp = np.pad(y, (pad, pad), mode="edge")
    out = np.convolve(yp, coeffs[::-1], mode="valid")
    return out.astype(np.float32)


def smooth_xic_for_peak_picking(
    y: np.ndarray,
    *,
    window_bins: int,
    polyorder: int = 3,
) -> np.ndarray:
    """
    Savitzky-Golay smooth a heatmap-bin XIC before peak picking.

    Preserves apex shape better than a rolling mean, which reduces spurious local
    maxima on broad peak shoulders. ``window_bins <= 1`` disables smoothing.
    """
    w = int(window_bins)
    if w <= 1:
        return np.asarray(y, dtype=np.float32, copy=False)
    return smooth_savgol(y, window_bins=w, polyorder=polyorder)


def smooth_gaussian(y: np.ndarray, *, window_bins: int, peak_width_s: float, dt_s: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    n = int(y.size)
    w = _odd_ceil(int(window_bins))
    if w <= 1 or n < 2:
        return y
    dt = float(dt_s) if np.isfinite(dt_s) and float(dt_s) > 0 else 1.0
    pw = float(peak_width_s) if np.isfinite(peak_width_s) and float(peak_width_s) > 0 else DEFAULT_PEAK_WIDTH_S
    sigma = float(pw) / (2.355 * dt)
    sigma = max(sigma, 0.5)
    half = w // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= float(np.sum(k))
    yp = np.pad(y.astype(np.float64), (half, half), mode="edge")
    out = np.convolve(yp, k, mode="valid")
    return out.astype(np.float32)


def smooth_xic(
    y: np.ndarray,
    *,
    method: str,
    window_bins: int,
    peak_width_s: float = DEFAULT_PEAK_WIDTH_S,
    dt_s: float = 1.0,
    polyorder: int = 3,
) -> np.ndarray:
    """
    Smooth a 1D XIC trace on a uniform RT sample grid.

    method: "savgol" | "gaussian" | "mean"
    window_bins: odd window length in RT samples (<=1 disables smoothing).
    """
    w = int(window_bins)
    if w <= 1:
        return np.asarray(y, dtype=np.float32, copy=False)
    m = str(method or "savgol").strip().lower()
    if m in ("mean", "rolling_mean", "boxcar"):
        return _rolling_mean_1d(np.asarray(y, dtype=np.float32), w)
    if m == "gaussian":
        return smooth_gaussian(y, window_bins=w, peak_width_s=peak_width_s, dt_s=dt_s)
    return smooth_savgol(y, window_bins=w, polyorder=polyorder)


def _is_rt_kernel_method(method: str) -> bool:
    """RT-domain kernel smooth (does not interpolate through every scan)."""
    return str(method or "").strip().lower() in (
        "gaussian_rt",
        "bezier",
        "spline",
        "pchip",
        "rt",
        "rt_spline",
    )


def prepare_rt_y(rt: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort and dedupe unevenly spaced (RT, intensity) scan pairs."""
    rt = np.asarray(rt, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    ok = np.isfinite(rt) & np.isfinite(y)
    rt = rt[ok]
    y = y[ok]
    if rt.size == 0:
        return rt, y
    order = np.argsort(rt)
    rt = rt[order]
    y = y[order]
    if np.unique(rt).size != rt.size:
        rt_rev = rt[::-1]
        y_rev = y[::-1]
        uniq_rt, uniq_idx = np.unique(rt_rev, return_index=True)
        rt = uniq_rt[::-1]
        y = y_rev[uniq_idx][::-1]
    return rt, y


def eval_gaussian_rt_kernel(
    rt: np.ndarray,
    y: np.ndarray,
    rt_eval: np.ndarray,
    *,
    sigma_s: float,
) -> np.ndarray:
    """
    Nadaraya-Watson Gaussian kernel regression in retention time (seconds).

    Unlike splines, this does not pass through every scan — it estimates a smooth
    trend, which avoids ringing on unevenly spaced MS1 samples.
    """
    rt = np.asarray(rt, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    rt_eval = np.asarray(rt_eval, dtype=np.float64).ravel()
    if rt.size == 0 or rt_eval.size == 0:
        return np.zeros(rt_eval.shape, dtype=np.float64)
    if rt.size == 1:
        return np.full(rt_eval.shape, float(y[0]), dtype=np.float64)
    sigma = float(sigma_s)
    if not np.isfinite(sigma) or sigma <= 0:
        return np.interp(rt_eval, rt, y, left=0.0, right=0.0).astype(np.float64)
    diff = rt_eval[:, None] - rt[None, :]
    w = np.exp(-0.5 * (diff / sigma) ** 2)
    ws = np.sum(w, axis=1)
    out = np.divide(w @ y, ws, out=np.zeros(rt_eval.shape, dtype=np.float64), where=ws > 0)
    return np.maximum(out, 0.0)


def smooth_gaussian_rt(
    rt: np.ndarray,
    y: np.ndarray,
    *,
    sigma_s: float,
) -> np.ndarray:
    """Gaussian kernel smooth evaluated at scan RTs."""
    rt = np.asarray(rt, dtype=np.float64).ravel()
    out = eval_gaussian_rt_kernel(rt, y, rt, sigma_s=sigma_s)
    return out.astype(np.float32)


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Monotone cubic Hermite slopes (Fritsch-Carlson / PCHIP)."""
    n = int(y.size)
    if n < 2:
        return np.zeros_like(y, dtype=np.float64)
    h = np.diff(x)
    delta = np.diff(y) / h
    m = np.zeros(n, dtype=np.float64)
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] <= 0:
            m[k] = 0.0
        else:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
    m[0] = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if m[0] * delta[0] <= 0:
        m[0] = 0.0
    elif (delta[0] < 0) != (m[0] < 0):
        m[0] = 0.0
    m[-1] = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if m[-1] * delta[-1] <= 0:
        m[-1] = 0.0
    elif (delta[-1] < 0) != (m[-1] < 0):
        m[-1] = 0.0
    return m


def densify_xic_spline(
    rt: np.ndarray,
    y: np.ndarray,
    *,
    samples_per_segment: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Piecewise cubic Hermite (PCHIP) through uneven RT samples.

    Returns a denser (rt, y) polyline suitable for drawing a smooth chromatogram.
    """
    rt, y = prepare_rt_y(rt, y)
    n = int(rt.size)
    if n == 0:
        return rt, y
    if n == 1:
        return rt.copy(), y.copy()
    sps = max(2, int(samples_per_segment))
    if n == 2:
        rt_new = np.linspace(rt[0], rt[1], sps, dtype=np.float64)
        return rt_new, np.interp(rt_new, rt, y).astype(np.float64)

    slopes = _pchip_slopes(rt, y)
    xs_out: list[float] = []
    ys_out: list[float] = []
    for i in range(n - 1):
        x0 = float(rt[i])
        x1 = float(rt[i + 1])
        y0 = float(y[i])
        y1 = float(y[i + 1])
        m0 = float(slopes[i])
        m1 = float(slopes[i + 1])
        h = x1 - x0
        if not np.isfinite(h) or abs(h) < 1e-15:
            continue
        seg = np.linspace(0.0, 1.0, sps, endpoint=(i == n - 2), dtype=np.float64)
        for u in seg:
            h00 = (1.0 + 2.0 * u) * (1.0 - u) ** 2
            h10 = u * (1.0 - u) ** 2
            h01 = u**2 * (3.0 - 2.0 * u)
            h11 = u**2 * (u - 1.0)
            xs_out.append(x0 + u * h)
            ys_out.append(h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1)
    if not xs_out:
        return rt.copy(), y.copy()
    return np.asarray(xs_out, dtype=np.float64), np.asarray(ys_out, dtype=np.float64)


def resolve_rt_sigma_s(
    *,
    peak_width_s: float,
    manual_sigma_s: int = 0,
    dt_s: float = 1.0,
) -> float | None:
    """
    Gaussian kernel width (seconds) for RT-domain XIC display smoothing.

    manual_sigma_s:
      0 — auto from peak width (sigma ≈ FWHM / 2.355)
      1 — off (no kernel; line interpolates scan values)
      >1 — manual sigma in seconds
    """
    ms = int(manual_sigma_s)
    if ms == 1:
        return None
    if ms > 1:
        return float(ms)
    pw = float(peak_width_s) if np.isfinite(peak_width_s) and float(peak_width_s) > 0 else DEFAULT_PEAK_WIDTH_S
    sigma = pw / 2.355
    dt = float(dt_s) if np.isfinite(dt_s) and float(dt_s) > 0 else 1.0
    return max(sigma, dt / 4.0)


def uniform_rt_line_grid(rt: np.ndarray, *, dt_s: float) -> np.ndarray:
    """Evenly spaced RT samples for drawing a smooth chromatogram line."""
    rt = np.asarray(rt, dtype=np.float64).ravel()
    if rt.size < 2:
        return rt.copy()
    dt = float(dt_s) if np.isfinite(dt_s) and float(dt_s) > 0 else 1.0
    span = float(rt[-1] - rt[0])
    if span <= 0:
        return rt.copy()
    step = max(dt / 4.0, span / 2000.0, 0.05)
    n = int(np.ceil(span / step)) + 1
    n = max(32, min(8000, n))
    return np.linspace(float(rt[0]), float(rt[-1]), n, dtype=np.float64)


def smooth_y_at_scans(
    rt: np.ndarray,
    y: np.ndarray,
    rt_grid: np.ndarray,
    *,
    method: str,
    window_bins: int,
    peak_width_s: float,
    dt_s: float,
) -> np.ndarray:
    """Apply the selected smoother at MS1 scan times (RT-aware when needed)."""
    rt, y = prepare_rt_y(rt, y)
    if rt.size == 0:
        return np.asarray([], dtype=np.float32)
    m = str(method or "gaussian_rt").strip().lower()
    if _is_rt_kernel_method(m):
        return y.astype(np.float32)
    y_grid = np.interp(
        np.asarray(rt_grid, dtype=np.float64),
        rt,
        y,
        left=0.0,
        right=0.0,
    )
    y_s = smooth_xic(
        y_grid.astype(np.float32),
        method=m,
        window_bins=int(window_bins),
        peak_width_s=float(peak_width_s),
        dt_s=float(dt_s),
    )
    return np.interp(rt, rt_grid, y_s).astype(np.float32)


def build_xic_display_curves(
    rt: np.ndarray,
    y: np.ndarray,
    rt_grid: np.ndarray,
    *,
    method: str,
    window_bins: int,
    peak_width_s: float,
    dt_s: float,
    manual_bins: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build smooth line + raw marker coordinates for XIC plotting.

    The line is a broad trend estimate (kernel or bin-smoothed), not an interpolating
    spline through noisy scans.

    Returns (rt_line, y_line, rt_markers, y_markers).
    """
    rt_m, y_raw = prepare_rt_y(rt, y)
    if rt_m.size == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, z
    m = str(method or "gaussian_rt").strip().lower()
    rt_line = uniform_rt_line_grid(rt_m, dt_s=float(dt_s))
    if _is_rt_kernel_method(m):
        sigma = resolve_rt_sigma_s(
            peak_width_s=float(peak_width_s),
            manual_sigma_s=int(manual_bins),
            dt_s=float(dt_s),
        )
        if sigma is None:
            y_line = np.interp(rt_line, rt_m, y_raw, left=0.0, right=0.0)
        else:
            y_line = eval_gaussian_rt_kernel(rt_m, y_raw, rt_line, sigma_s=sigma)
    else:
        y_at = smooth_y_at_scans(
            rt_m,
            y_raw,
            rt_grid,
            method=m,
            window_bins=int(window_bins),
            peak_width_s=float(peak_width_s),
            dt_s=float(dt_s),
        )
        if int(manual_bins) == 1:
            y_line = np.interp(rt_line, rt_m, y_at, left=0.0, right=0.0)
        else:
            sigma = resolve_rt_sigma_s(
                peak_width_s=float(peak_width_s),
                manual_sigma_s=int(manual_bins),
                dt_s=float(dt_s),
            )
            if sigma is None:
                y_line = np.interp(rt_line, rt_m, y_at, left=0.0, right=0.0)
            else:
                y_line = eval_gaussian_rt_kernel(rt_m, y_at, rt_line, sigma_s=sigma)
    y_line = np.maximum(np.asarray(y_line, dtype=np.float64), 0.0)
    return rt_line, y_line, rt_m, y_raw
