from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class DenoiseParams:
    # Absolute minimum intensity to keep.
    min_intensity: float = 0.0
    # Signal-to-noise threshold.
    # Effective threshold is max(min_intensity, snr * noise_floor(intensity)).
    snr: float = 0.0
    # Noise floor estimator: use a low percentile of the intensity distribution.
    # 20 means "20th percentile". 0 disables percentile-based noise estimation.
    noise_percentile: float = 20.0
    # Keep only the top N peaks by intensity (0 disables).
    top_n: int = 0


def estimate_noise_floor(intensity: np.ndarray, *, percentile: float = 20.0) -> float:
    inten = np.asarray(intensity, dtype=float)
    inten = inten[np.isfinite(inten) & (inten > 0)]
    if inten.size == 0:
        return 0.0
    p = float(percentile)
    if not np.isfinite(p) or p <= 0:
        # Fallback: median of positive intensities.
        return float(np.median(inten))
    if p >= 100:
        p = 99.0
    try:
        return float(np.percentile(inten, p))
    except Exception:
        return float(np.median(inten))


def denoise_centroid(
    mz: np.ndarray, intensity: np.ndarray, *, params: DenoiseParams
) -> tuple[np.ndarray, np.ndarray]:
    mz = np.asarray(mz, dtype=float)
    inten = np.asarray(intensity, dtype=float)
    n = int(min(mz.size, inten.size))
    if n == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    mz = mz[:n]
    inten = inten[:n]

    ok = np.isfinite(mz) & np.isfinite(inten)
    if not np.any(ok):
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    mz = mz[ok]
    inten = inten[ok]

    thr = float(params.min_intensity)
    snr = float(params.snr)
    if snr > 0 and inten.size:
        noise = estimate_noise_floor(inten, percentile=float(params.noise_percentile))
        if np.isfinite(noise) and noise > 0:
            thr = max(thr, snr * noise)

    if thr > 0:
        keep = inten >= thr
        mz = mz[keep]
        inten = inten[keep]

    top_n = int(params.top_n)
    if top_n > 0 and inten.size > top_n:
        idx = np.argpartition(inten, -top_n)[-top_n:]
        mz = mz[idx]
        inten = inten[idx]

    order = np.argsort(mz)
    return mz[order].astype(float), inten[order].astype(float)

