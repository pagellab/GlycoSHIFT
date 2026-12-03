"""Debug export: XIC PNGs for detected features (heatmap-bin traces)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.exporters import ImageExporter

from glycoshift.processing.features import Feature, xic_from_mz_bin
from glycoshift.processing.xic_smooth import smooth_xic_for_peak_picking


def feature_mz_bin_index(*, mz0: float, mz_bin: float, mz_min: float) -> int:
    return int(np.floor((float(mz_min) - float(mz0)) / float(mz_bin)))


def slice_feature_xic_from_heatmap(
    img: np.ndarray,
    *,
    mz0: float,
    mz_bin: float,
    rt0: float,
    rt_bin_s: float,
    mz_idx: int,
    rt_lo: float,
    rt_hi: float,
    mz_smooth_3bin: bool = False,
    smooth_rt_bins: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Return (rt_seconds, intensity, intensity_raw) for one feature window.

    *intensity* matches feature detection: Savitzky-Golay on the full heatmap row,
    then sliced to the display window. *intensity_raw* is the unsmoothed bin trace
    (same slice) when smoothing is enabled; otherwise ``None``.
    """
    a = np.asarray(img, dtype=np.float32)
    if a.ndim != 2 or a.size == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, None
    n_rt = int(a.shape[1])
    dt = float(rt_bin_s)
    if not np.isfinite(dt) or dt <= 0:
        dt = 1.0
    j0 = int(max(0, np.floor((float(rt_lo) - float(rt0)) / dt)))
    j1 = int(min(n_rt, np.ceil((float(rt_hi) - float(rt0)) / dt)))
    if j1 <= j0:
        j0 = int(max(0, min(j0, n_rt - 1)))
        j1 = int(min(n_rt, j0 + 1))
    row = xic_from_mz_bin(a, int(mz_idx), mz_smooth_3bin=bool(mz_smooth_3bin))
    w = int(max(int(smooth_rt_bins), 1))
    row_smooth = smooth_xic_for_peak_picking(row, window_bins=w)
    y = np.asarray(row_smooth[j0:j1], dtype=np.float64)
    y_raw: np.ndarray | None = None
    if w > 1:
        y_raw = np.asarray(row[j0:j1], dtype=np.float64)
    rt = (np.arange(int(y.size), dtype=np.float64) + float(j0) + 0.5) * dt + float(rt0)
    return rt, y, y_raw


def _rt_window_for_feature(f: Feature, *, rt_pad_s: float) -> tuple[float, float]:
    try:
        lo = float(f.rt_min)
        hi = float(f.rt_max)
    except Exception:
        lo, hi = 0.0, 0.0
    span = max(0.0, hi - lo)
    pad = float(max(rt_pad_s, 0.5 * span, 15.0))
    return lo - pad, hi + pad


def export_feature_xic_png(
    path: Path,
    *,
    rt: np.ndarray,
    intensity: np.ndarray,
    feature: Feature,
    rank: int,
    intensity_raw: np.ndarray | None = None,
    smooth_rt_bins: int = 1,
) -> None:
    """Render one XIC trace and integration bounds to a PNG file."""
    path = Path(path)
    pw = pg.PlotWidget()
    try:
        pw.setBackground("w")
        pi = pw.getPlotItem()
        pi.showGrid(x=True, y=True, alpha=0.25)
        if intensity_raw is not None and intensity_raw.size == intensity.size:
            pi.plot(
                np.asarray(rt, dtype=np.float64),
                np.asarray(intensity_raw, dtype=np.float64),
                pen=pg.mkPen((160, 160, 160), width=1),
            )
        pi.plot(
            np.asarray(rt, dtype=np.float64),
            np.asarray(intensity, dtype=np.float64),
            pen=pg.mkPen((30, 90, 200), width=2),
        )
        try:
            region = pg.LinearRegionItem(
                values=(float(feature.rt_min), float(feature.rt_max)),
                brush=pg.mkBrush(80, 180, 80, 50),
                movable=False,
            )
            for ln in region.lines:
                ln.setMovable(False)
            pi.addItem(region)
        except Exception:
            pass
        try:
            apex_ln = pg.InfiniteLine(
                pos=float(feature.rt_mean),
                angle=90,
                pen=pg.mkPen((200, 60, 60), width=1, style=pg.QtCore.Qt.PenStyle.DashLine),
            )
            pi.addItem(apex_ln)
        except Exception:
            pass
        snr = getattr(feature, "snr", None)
        snr_s = f"{float(snr):.2g}" if snr is not None and np.isfinite(float(snr)) else "—"
        z = getattr(feature, "charge", None)
        z_s = f"z={int(z)}" if z is not None else "z=?"
        pi.setTitle(
            f"#{int(rank)}  m/z {float(feature.mz):.4f}  "
            f"RT {float(feature.rt_mean):.1f}s  S/N {snr_s}  "
            f"area {float(feature.area):.4g}  {z_s}"
        )
        pi.setLabel("bottom", "RT (s)")
        w = int(max(int(smooth_rt_bins), 1))
        if w > 1:
            pi.setLabel("left", f"Intensity (SG w={w}, heatmap bin)")
        else:
            pi.setLabel("left", "Intensity (heatmap bin)")
        exporter = ImageExporter(pi)
        exporter.parameters()["width"] = 960
        exporter.export(str(path))
    finally:
        pw.close()


def export_top_feature_xic_pngs(
    features: list[Feature],
    heatmap: dict,
    out_dir: Path,
    *,
    top_n: int = 50,
    rt_pad_s: float = 30.0,
    mz_smooth_3bin: bool = False,
    smooth_rt_bins: int = 1,
) -> list[Path]:
    """
    Export PNGs for the top `top_n` features by integrated area.

    Uses the binned heatmap image (same grid as feature detection). The blue trace
    is the Savitzky-Golay smoothed row used for peak picking; gray is raw bins.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img = heatmap.get("img_rt_rolled", heatmap.get("img"))
    if img is None:
        raise ValueError("heatmap dict has no image")
    img = np.asarray(img, dtype=np.float32)
    mz0 = float(heatmap["mz0"])
    mz_bin = float(heatmap["mz_bin"])
    rt0 = float(heatmap["rt_min"])
    rt_bin_s = float(heatmap["rt_bin_s"])

    ranked = sorted(
        list(features),
        key=lambda f: (float(getattr(f, "area", 0.0)), float(getattr(f, "max_intensity", 0.0))),
        reverse=True,
    )
    ranked = ranked[: int(max(0, top_n))]

    written: list[Path] = []
    for rank, feat in enumerate(ranked, start=1):
        mz_idx = feature_mz_bin_index(mz0=mz0, mz_bin=mz_bin, mz_min=float(feat.mz_min))
        rt_lo, rt_hi = _rt_window_for_feature(feat, rt_pad_s=float(rt_pad_s))
        rt, y, y_raw = slice_feature_xic_from_heatmap(
            img,
            mz0=mz0,
            mz_bin=mz_bin,
            rt0=rt0,
            rt_bin_s=rt_bin_s,
            mz_idx=mz_idx,
            rt_lo=rt_lo,
            rt_hi=rt_hi,
            mz_smooth_3bin=bool(mz_smooth_3bin),
            smooth_rt_bins=int(max(int(smooth_rt_bins), 1)),
        )
        if rt.size == 0:
            continue
        fname = (
            f"xic_{rank:02d}_mz{float(feat.mz):.4f}_rt{float(feat.rt_mean):.1f}s.png"
        )
        path = out_dir / fname
        export_feature_xic_png(
            path,
            rt=rt,
            intensity=y,
            feature=feat,
            rank=rank,
            intensity_raw=y_raw,
            smooth_rt_bins=int(max(int(smooth_rt_bins), 1)),
        )
        written.append(path)
    return written
