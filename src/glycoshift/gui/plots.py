from __future__ import annotations

from dataclasses import dataclass, replace
import csv
import time
import uuid
from pathlib import Path
from collections import deque
from typing import Literal, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtWidgets import QApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from glycoshift.io.mzml_reader import MzmlReader
from glycoshift.model.index import ScanIndex
from glycoshift.model.ms2_index import Ms2Index
from glycoshift.processing.features import (
    FeatureDetectParams,
    compute_roi_indices,
    dedupe_adjacent_mz_features,
    dedupe_same_mz_overlapping_rt_features,
    detect_features_xic_row,
    filter_features_by_min_snr,
    filter_features_keep_top_percent_by_area,
    xic_from_mz_bin,
)
from glycoshift.processing.feature_deisotope import deisotope_features
from glycoshift.gui.plot_viewboxes import IntensityAxisViewBox
from glycoshift.processing.heatmap_binning import average_rt_columns_by_scan_count
from glycoshift.processing.merge import sum_centroid_spectra
from glycoshift.processing.xic import MzTolerance
from glycoshift.processing.xic_peaks import XicPeakDetectParams, detect_xic_peaks
from glycoshift.processing.xic_smooth import (
    DEFAULT_PEAK_WIDTH_S,
    build_xic_display_curves,
    effective_peak_width_s,
    resolve_window_bins,
)


def build_heatmap_ms1_like_ui(
    reader: MzmlReader,
    *,
    rt_min: float,
    rt_max: float,
    rt_bin_s: float,
    mz_bin: float,
    warmup_scans: int = 75,
    fill_gaps: bool = False,
    roll_bins: int = 1,
    progress_every: int = 200,
    max_ms1_scans: int | None = None,
) -> dict:
    """
    Notebook-friendly heatmap builder that uses the same binning logic as the UI.

    Returns a dict shaped like `self._last_heatmap`:
      {img, img_rt_rolled, rt_roll_bins, rt_min, rt_max, rt_bin_s, mz0, mz1, mz_bin}

    Progress:
    - prints every `progress_every` MS1 scans used
    """
    rt_min = float(rt_min)
    rt_max = float(rt_max)
    if rt_max < rt_min:
        rt_min, rt_max = rt_max, rt_min
    rt_bin_s = float(rt_bin_s)
    mz_bin = float(mz_bin)
    if not (np.isfinite(rt_min) and np.isfinite(rt_max)) or rt_max <= rt_min:
        raise ValueError("invalid RT range")
    if not np.isfinite(rt_bin_s) or rt_bin_s <= 0:
        raise ValueError("rt_bin_s must be > 0")
    if not np.isfinite(mz_bin) or mz_bin <= 0:
        raise ValueError("mz_bin must be > 0")

    n_rt = int(max(1, np.ceil((rt_max - rt_min) / rt_bin_s)))

    def rt_index(rt_s: float) -> int | None:
        if not np.isfinite(rt_s) or rt_s < rt_min or rt_s > rt_max:
            return None
        idx = int((rt_s - rt_min) // rt_bin_s)
        if idx < 0:
            return None
        if idx >= n_rt:
            idx = n_rt - 1
        return idx

    def bin_into(img: np.ndarray, mz0: float, mz1: float, rt_idx: int, mz: np.ndarray, inten: np.ndarray) -> bool:
        if mz.size == 0 or inten.size == 0:
            return False
        n = int(min(mz.size, inten.size))
        mz = mz[:n]
        inten = inten[:n]
        ok = np.isfinite(mz) & np.isfinite(inten) & (mz >= mz0) & (mz <= mz1)
        if not np.any(ok):
            return False
        mz_ok = mz[ok]
        inten_ok = inten[ok]
        mz_idx = ((mz_ok - mz0) / mz_bin).astype(np.int64, copy=False)
        n_mz = int(img.shape[0])
        ok2 = (mz_idx >= 0) & (mz_idx < n_mz)
        if not np.any(ok2):
            return False
        np.add.at(img[:, rt_idx], mz_idx[ok2], inten_ok[ok2])
        return True

    st = {
        "rt_min": rt_min,
        "rt_max": rt_max,
        "rt_bin_s": rt_bin_s,
        "mz_bin": mz_bin,
        "n_rt": n_rt,
        "rt_counts": np.zeros(n_rt, dtype=np.int32),
        "warmup_scans": int(max(1, warmup_scans)),
        "warmup": [],
        "warmup_seen": 0,
        "mz_min": float("inf"),
        "mz_max": float("-inf"),
        "mz0": None,
        "mz1": None,
        "img": None,
        "n_total": 0,
        "n_ms1": 0,
        "n_used": 0,
        "t0": time.perf_counter(),
        "last_progress_update": 0.0,
    }
    used_ms1 = 0
    for spec in reader.iter_spectra_streaming():
        st["n_total"] = int(st["n_total"]) + 1
        try:
            lvl = int(getattr(spec, "ms_level", 0) or 0)
        except Exception:
            lvl = 0
        if lvl != 1:
            continue
        st["n_ms1"] = int(st["n_ms1"]) + 1

        try:
            rt_min_val = spec.scan_time_in_minutes()
            rt_s = float(rt_min_val) * 60.0 if rt_min_val is not None else float("nan")
        except Exception:
            rt_s = float("nan")
        ridx = rt_index(rt_s)
        if ridx is None:
            continue

        try:
            mz = np.asarray(spec.mz, dtype=float)
            inten = np.asarray(spec.i, dtype=float)
        except Exception:
            mz = np.asarray([], dtype=float)
            inten = np.asarray([], dtype=float)
        if mz.size == 0 or inten.size == 0:
            continue

        if st["img"] is None:
            st["warmup_seen"] = int(st["warmup_seen"]) + 1
            try:
                m0 = float(np.nanmin(mz))
                m1 = float(np.nanmax(mz))
                if np.isfinite(m0):
                    st["mz_min"] = float(min(float(st["mz_min"]), m0))
                if np.isfinite(m1):
                    st["mz_max"] = float(max(float(st["mz_max"]), m1))
            except Exception:
                pass
            st["warmup"].append((int(ridx), mz, inten))
            if int(st["warmup_seen"]) < int(st["warmup_scans"]):
                continue

            mz_min2 = float(st["mz_min"])
            mz_max2 = float(st["mz_max"])
            if not (np.isfinite(mz_min2) and np.isfinite(mz_max2)) or mz_max2 <= mz_min2:
                continue

            n_mz = int(np.ceil((mz_max2 - mz_min2) / mz_bin))
            n_mz = max(n_mz, 1)
            st["mz0"] = float(mz_min2)
            st["mz1"] = float(mz_max2)
            st["img"] = np.zeros((n_mz, n_rt), dtype=np.float32)

            img = st["img"]
            mz0 = float(st["mz0"])
            mz1 = float(st["mz1"])
            for rt_i, mz_w, i_w in st["warmup"]:
                if bin_into(
                    img,
                    mz0,
                    mz1,
                    int(rt_i),
                    np.asarray(mz_w, dtype=float),
                    np.asarray(i_w, dtype=float),
                ):
                    st["rt_counts"][int(rt_i)] = int(st["rt_counts"][int(rt_i)]) + 1
                    st["n_used"] = int(st["n_used"]) + 1
            st["warmup"] = []
        else:
            img = st["img"]
            mz0 = float(st["mz0"])
            mz1 = float(st["mz1"])
            if bin_into(img, mz0, mz1, int(ridx), mz, inten):
                st["rt_counts"][int(ridx)] = int(st["rt_counts"][int(ridx)]) + 1
                st["n_used"] = int(st["n_used"]) + 1

        used_ms1 += 1
        if max_ms1_scans is not None and used_ms1 >= int(max_ms1_scans):
            break
        if progress_every > 0 and (used_ms1 % int(progress_every) == 0):
            now = time.perf_counter()
            elapsed = now - float(st["t0"])
            print(f"heatmap: used_ms1={used_ms1} total_scans={st['n_total']} elapsed={elapsed:.1f}s")

    img = st.get("img")
    if img is None:
        raise RuntimeError("heatmap builder did not allocate image (warmup never completed?)")

    raw_img = average_rt_columns_by_scan_count(
        np.asarray(img, dtype=np.float32),
        st["rt_counts"],
    )
    roll_bins = int(max(int(roll_bins), 1))
    render_img = raw_img if roll_bins <= 1 else np.apply_along_axis(
        lambda row: np.convolve(row, np.ones(roll_bins, dtype=np.float32) / float(roll_bins), mode="same"),
        1,
        raw_img,
    ).astype(np.float32, copy=False)

    if fill_gaps:
        rt_counts = st.get("rt_counts")
        if isinstance(rt_counts, np.ndarray) and rt_counts.size == int(st["n_rt"]):
            valid = rt_counts > 0
            if np.any(valid) and not np.all(valid):
                n = int(valid.size)
                prev = np.full(n, -1, dtype=np.int32)
                last = -1
                for i in range(n):
                    if bool(valid[i]):
                        last = i
                    prev[i] = last
                nxt = np.full(n, -1, dtype=np.int32)
                last = -1
                for i in range(n - 1, -1, -1):
                    if bool(valid[i]):
                        last = i
                    nxt[i] = last
                nearest = prev.copy()
                for i in range(n):
                    if bool(valid[i]):
                        continue
                    p = int(prev[i])
                    q = int(nxt[i])
                    if p < 0 and q < 0:
                        continue
                    if p < 0:
                        nearest[i] = q
                    elif q < 0:
                        nearest[i] = p
                    else:
                        nearest[i] = p if (i - p) <= (q - i) else q
                filled = render_img.copy()
                empty_idx = np.where(~valid)[0]
                for j in empty_idx:
                    src = int(nearest[int(j)])
                    if src >= 0:
                        filled[:, int(j)] = render_img[:, src]
                render_img = filled

    mz0 = float(st["mz0"])
    mz1 = float(st["mz1"])
    out = {
        "img": raw_img,
        "img_rt_rolled": render_img,
        "rt_roll_bins": int(roll_bins),
        "rt_min": float(rt_min),
        "rt_max": float(rt_max),
        "rt_bin_s": float(rt_bin_s),
        "mz0": float(mz0),
        "mz1": float(mz1),
        "mz_bin": float(mz_bin),
    }
    return out

@dataclass(frozen=True)
class _UiState:
    mz_mode: Literal["center", "range"] = "center"
    mz_target: Optional[float] = None
    mz_range: tuple[float, float] | None = None
    tolerance_ppm: float = 10.0
    tolerance_mode: str = "ppm"
    xic_smooth_method: str = "gaussian_rt"
    xic_peak_width_s: float = DEFAULT_PEAK_WIDTH_S
    xic_smooth_bins: int = 0


def _is_profile_spectrum(mz: np.ndarray, intensity: np.ndarray) -> bool:
    """
    Heuristic: profile spectra tend to have dense, near-uniform m/z spacing.
    Centroid spectra are sparse/irregularly spaced.
    """
    mz = np.asarray(mz, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    if mz.size < 50 or intensity.size != mz.size:
        return False
    if mz.size >= 2000:
        d = np.diff(mz)
        d = d[np.isfinite(d) & (d > 0)]
        if d.size < 10:
            return False
        p5, p95 = np.percentile(d, [5.0, 95.0])
        if p5 <= 0 or not np.isfinite(p5) or not np.isfinite(p95):
            return False
        return (p95 / p5) < 3.0
    return False


def _sticks_xy(
    mz: np.ndarray,
    intensity: np.ndarray,
    *,
    sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build x/y arrays to draw "lollipop"/stick peaks as vertical segments.
    Uses NaN separators so peaks are not connected to each other.
    """
    mz = np.asarray(mz, dtype=float)
    inten = np.asarray(intensity, dtype=float) * float(sign)
    if mz.size == 0 or inten.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    n = int(min(mz.size, inten.size))
    x = np.empty(n * 3, dtype=float)
    y = np.empty(n * 3, dtype=float)
    x[0::3] = mz[:n]
    x[1::3] = mz[:n]
    x[2::3] = np.nan
    y[0::3] = 0.0
    y[1::3] = inten[:n]
    y[2::3] = np.nan
    return x, y


def _sum_profile_spectra(
    mz_list: list[np.ndarray], intensity_list: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    if not mz_list:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    mz_ref = np.asarray(mz_list[0], dtype=float)
    if mz_ref.size == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    out = np.zeros(mz_ref.size, dtype=float)
    for mz, inten in zip(mz_list, intensity_list):
        mz = np.asarray(mz, dtype=float)
        inten = np.asarray(inten, dtype=float)
        if mz.size == 0 or inten.size == 0:
            continue
        n = int(min(mz.size, inten.size))
        out += np.interp(mz_ref, mz[:n], inten[:n], left=0.0, right=0.0)
    return mz_ref, out


class _Ms2NumericTableItem(QTableWidgetItem):
    def __init__(self, text: str, numeric_value: float) -> None:
        super().__init__(text)
        self._numeric_value = float(numeric_value)

    def __lt__(self, other: QTableWidgetItem) -> bool:  # type: ignore[override]
        if other is None:
            return False
        try:
            if isinstance(other, _Ms2NumericTableItem):
                return self._numeric_value < other._numeric_value
            other_v = other.data(Qt.ItemDataRole.UserRole)
            if other_v is not None:
                return self._numeric_value < float(other_v)
        except Exception:
            pass
        return super().__lt__(other)


class LcmsPlots(QWidget):
    tracesChanged = Signal()
    featuresChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self._state = _UiState()
        self._reader: MzmlReader | None = None
        self._index: ScanIndex | None = None
        self._ms2_index: Ms2Index | None = None
        self._current_spec_mz: np.ndarray | None = None
        self._current_spec_intensity: np.ndarray | None = None
        self._peak_labels: list[pg.TextItem] = []
        self._label_update_timer: QTimer | None = None

        self._current_ms1_pos: int | None = None
        self._ms1_pos_by_id: dict[str, int] = {}

        self._rt_drag_active = False
        self._mz_drag_active = False
        self._drag_start_scene = None
        self._drag_start_value = None
        self._drag_last_value = None
        self._drag_plot = None  # "tic" | "spectrum" | None

        self._xic_job_id = 0
        self._xic_job_timer: QTimer | None = None
        self._xic_job_state: dict | None = None
        self._xic_queue: deque[str] = deque()
        self._xic_active_trace: str | None = None
        self._xic_preview_pending: dict | None = None  # {req_id, mz_min, mz_max} when preview waits for saved stream
        self._xic_preview_req_id: int = 0
        self._xic_traces: dict[str, dict] = {}
        self._xic_color_cycle = [
            (255, 120, 30),
            (180, 80, 255),
            (80, 200, 120),
            (255, 80, 160),
            (255, 200, 80),
            (80, 180, 255),
        ]
        self._xic_color_idx = 0
        self._xic_next_id = 1

        self._sum_job_id = 0
        self._sum_job_timer: QTimer | None = None
        self._sum_job_state: dict | None = None

        self._heatmap_job_id = 0
        self._heatmap_job_timer: QTimer | None = None
        self._heatmap_job_state: dict | None = None

        # Feature detection parameters.
        self._feat_params = FeatureDetectParams()
        self._last_heatmap: dict | None = None
        self._heatmap_feature_items: list = []
        self._highlight_all_features: bool = False
        self._highlight_all_ms2: bool = False
        self._heatmap_ms2_items: list = []
        self._heatmap_roll_bins: int = 1
        self._feat_job_id = 0
        self._feat_job_timer: QTimer | None = None
        self._feat_job_state: dict | None = None
        self._heatmap_feature_highlight = None
        self._features_deisotoped_full: list = []
        self._pair_highlights: list = []

        # Minimal initialization required by traces() and MainWindow startup.
        self._tic_plot = pg.PlotWidget(title="TIC (MS1)", viewBox=IntensityAxisViewBox())
        self._tic_curve = self._tic_plot.plot([], [], pen=pg.mkPen(width=2, color=(30, 120, 255)))

        # Preview XIC (single m/z ± ppm) - not added to the traces list.
        self._preview_xic_curve = self._tic_plot.plot(
            [], [], **self._xic_line_plot_kw((140, 140, 140))
        )
        self._preview_xic_markers = self._tic_plot.plot(
            [], [], **self._xic_marker_plot_kw((140, 140, 140))
        )
        self._preview_xic_curve.hide()
        self._preview_xic_markers.hide()
        # Keep intensity baseline fixed at 0.
        self._tic_plot.getPlotItem().vb.setLimits(yMin=0)
        # Allow y-zoom but keep the baseline pinned at 0.
        self._tic_plot.setMouseEnabled(x=True, y=True)
        self._tic_plot.getPlotItem().vb.sigYRangeChanged.connect(self._on_tic_yrange_changed)
        self._tic_cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(color=(240, 240, 240), width=1))
        self._tic_cursor.setZValue(20)
        self._tic_cursor.hide()
        self._tic_plot.addItem(self._tic_cursor)
        self._tic_region = pg.LinearRegionItem(values=(0, 0), movable=True)
        self._tic_region.setZValue(10)
        self._tic_region.hide()
        self._tic_plot.addItem(self._tic_region)

        self._spectrum_plot = pg.PlotWidget(
            title="Spectrum",
            viewBox=IntensityAxisViewBox(intensity_y_wheel=True),
        )
        self._spectrum_line = self._spectrum_plot.plot(
            [], [], pen=pg.mkPen(width=1.5, color=(240, 240, 240))
        )
        self._spectrum_sticks = self._spectrum_plot.plot(
            [], [], pen=pg.mkPen(width=1.0, color=(240, 240, 240))
        )
        self._spectrum_sticks.hide()
        self._spectrum_plot.setMouseEnabled(x=True, y=False)
        self._mz_region = pg.LinearRegionItem(values=(0, 0), movable=True)
        self._mz_region.setZValue(10)
        self._mz_region.hide()
        self._spectrum_plot.addItem(self._mz_region)
        self._spectrum_plot.getPlotItem().vb.sigXRangeChanged.connect(self._on_spectrum_xrange_changed)
        # Keep intensity baseline fixed at 0.
        self._spectrum_plot.getPlotItem().vb.setLimits(yMin=0)

        lcms_controls = self._build_lcms_controls()
        self._xic_peak_scatter_by_tid: dict[str, pg.ScatterPlotItem] = {}

        # Heatmap tab controls
        heatmap_controls = QWidget(self)
        heatmap_controls_layout = QHBoxLayout(heatmap_controls)
        heatmap_controls_layout.setContentsMargins(0, 0, 0, 0)
        heatmap_controls_layout.addWidget(QLabel("Bin sizes:", self))
        self._rt_bin_edit = QLineEdit(self)
        self._rt_bin_edit.setPlaceholderText("RT bin (s)")
        self._rt_bin_edit.setText("1.0")
        self._rt_bin_edit.setMaximumWidth(110)
        heatmap_controls_layout.addWidget(self._rt_bin_edit)
        self._mz_bin_edit = QLineEdit(self)
        self._mz_bin_edit.setPlaceholderText("m/z bin")
        self._mz_bin_edit.setText("0.10")
        self._mz_bin_edit.setMaximumWidth(110)
        heatmap_controls_layout.addWidget(self._mz_bin_edit)

        self._heatmap_fill_gaps_chk = QCheckBox("Fill empty MS1 bins", self)
        self._heatmap_fill_gaps_chk.setChecked(True)
        heatmap_controls_layout.addWidget(self._heatmap_fill_gaps_chk)

        self._heatmap_log_scale_chk = QCheckBox("Log intensity", self)
        self._heatmap_log_scale_chk.setChecked(False)
        heatmap_controls_layout.addWidget(self._heatmap_log_scale_chk)

        self._heatmap_btn = QPushButton("Recompute heatmap", self)
        self._heatmap_btn.setMaximumWidth(160)
        heatmap_controls_layout.addWidget(self._heatmap_btn)
        heatmap_controls_layout.addStretch(1)

        # Tabs
        tabs = QTabWidget(self)
        tab_lcms = QWidget(tabs)
        tab_heatmap = QWidget(tabs)
        tab_ms2 = QWidget(tabs)
        tabs.addTab(tab_lcms, "LC/MS")
        tabs.addTab(tab_heatmap, "Heatmap")
        tabs.addTab(tab_ms2, "MS2")
        self._tabs = tabs

        layout = QVBoxLayout(self)
        layout.addWidget(tabs, 1)

        tab_lcms_layout = QVBoxLayout(tab_lcms)
        tab_lcms_layout.setContentsMargins(0, 0, 0, 0)
        tab_lcms_layout.addWidget(lcms_controls)
        tab_lcms_layout.addWidget(self._tic_plot, 3)
        tab_lcms_layout.addWidget(self._spectrum_plot, 2)

        tab_ms2_layout = QVBoxLayout(tab_ms2)
        tab_ms2_layout.setContentsMargins(8, 8, 8, 8)
        tab_ms2_layout.setSpacing(8)
        self._ms2_summary_label = QLabel("Open an mzML file to list indexed MS2 scans.", tab_ms2)
        self._ms2_summary_label.setWordWrap(True)
        tab_ms2_layout.addWidget(self._ms2_summary_label, 0)
        ms2_split = QSplitter(Qt.Orientation.Vertical, tab_ms2)
        self._ms2_table = QTableWidget(ms2_split)
        self._ms2_table.setColumnCount(3)
        self._ms2_table.setHorizontalHeaderLabels(["Scan ID", "Precursor m/z", "RT (s)"])
        self._ms2_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._ms2_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._ms2_table.setSortingEnabled(True)
        try:
            self._ms2_table.setAlternatingRowColors(True)
            self._ms2_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            self._ms2_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            self._ms2_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        except Exception:
            pass
        self._ms2_table.itemSelectionChanged.connect(self._on_ms2_table_selection_changed)
        self._ms2_spectrum_plot = pg.PlotWidget(
            title="MS2 spectrum",
            viewBox=IntensityAxisViewBox(intensity_y_wheel=True),
        )
        self._ms2_spectrum_plot.setLabel("bottom", "m/z")
        self._ms2_spectrum_plot.setLabel("left", "Intensity")
        self._ms2_spectrum_line = self._ms2_spectrum_plot.plot(
            [], [], pen=pg.mkPen(width=1.5, color=(30, 120, 255))
        )
        self._ms2_spectrum_sticks = self._ms2_spectrum_plot.plot(
            [], [], pen=pg.mkPen(width=1.5, color=(30, 120, 255))
        )
        self._ms2_spectrum_sticks.hide()
        self._ms2_spectrum_plot.getPlotItem().vb.setLimits(yMin=0)
        ms2_split.addWidget(self._ms2_table)
        ms2_split.addWidget(self._ms2_spectrum_plot)
        ms2_split.setStretchFactor(0, 2)
        ms2_split.setStretchFactor(1, 3)
        tab_ms2_layout.addWidget(ms2_split, 1)

        # Heatmap panel (RT x m/z, binned intensities).
        tab_heatmap_layout = QVBoxLayout(tab_heatmap)
        tab_heatmap_layout.setContentsMargins(0, 0, 0, 0)
        tab_heatmap_layout.addWidget(heatmap_controls)

        heatmap_row = QWidget(tab_heatmap)
        heatmap_row_layout = QHBoxLayout(heatmap_row)
        heatmap_row_layout.setContentsMargins(0, 0, 0, 0)
        heatmap_row_layout.setSpacing(8)

        # Split view: main heatmap + features-only heatmap (shown when enabled).
        plots_split = QSplitter(Qt.Orientation.Vertical, heatmap_row)

        self._heatmap_plot = pg.PlotWidget(title="RT × m/z (binned intensity)")
        self._heatmap_plot.setLabel("bottom", "RT (s)")
        self._heatmap_plot.setLabel("left", "m/z")
        self._heatmap_plot.setMouseEnabled(x=True, y=True)
        self._heatmap_img = pg.ImageItem()
        try:
            self._heatmap_img.setOpts(axisOrder="row-major")
        except Exception:
            pass
        try:
            # Avoid interpolation blur; preserve single-bin spikes when zoomed out.
            self._heatmap_img.setOpts(autoDownsample=False)
            self._heatmap_img.setAutoDownsample(False)
            self._heatmap_img.setOpts(smooth=False)
        except Exception:
            pass
        self._heatmap_plot.addItem(self._heatmap_img)
        self._heatmap_plot.getPlotItem().setDefaultPadding(0.0)

        self._heatmap_feat_plot = pg.PlotWidget(title="RT × m/z (features-only, deisotoped display)")
        self._heatmap_feat_plot.setLabel("bottom", "RT (s)")
        self._heatmap_feat_plot.setLabel("left", "m/z")
        self._heatmap_feat_plot.setMouseEnabled(x=True, y=True)
        self._heatmap_feat_img = pg.ImageItem()
        try:
            self._heatmap_feat_img.setOpts(axisOrder="row-major")
        except Exception:
            pass
        try:
            self._heatmap_feat_img.setOpts(autoDownsample=False)
            self._heatmap_feat_img.setAutoDownsample(False)
            self._heatmap_feat_img.setOpts(smooth=False)
        except Exception:
            pass
        self._heatmap_feat_plot.addItem(self._heatmap_feat_img)
        self._heatmap_feat_plot.getPlotItem().setDefaultPadding(0.0)
        self._heatmap_feat_plot.hide()

        try:
            self._heatmap_feat_plot.setXLink(self._heatmap_plot)
            self._heatmap_feat_plot.setYLink(self._heatmap_plot)
        except Exception:
            pass

        # Display-only max-downsample to preserve spikes when zoomed out.
        self._heatmap_view_timer: QTimer | None = None
        try:
            self._heatmap_plot.getPlotItem().vb.sigRangeChanged.connect(self._on_heatmap_view_changed)
        except Exception:
            pass

        self._heatmap_lut = pg.HistogramLUTWidget()
        self._heatmap_lut.setImageItem(self._heatmap_img)
        try:
            self._heatmap_lut.gradient.loadPreset("viridis")
        except Exception:
            pass
        try:
            self._heatmap_lut.setMinimumWidth(140)
        except Exception:
            pass

        plots_split.addWidget(self._heatmap_plot)
        plots_split.addWidget(self._heatmap_feat_plot)
        try:
            plots_split.setStretchFactor(0, 1)
            plots_split.setStretchFactor(1, 1)
        except Exception:
            pass
        heatmap_row_layout.addWidget(plots_split, 1)
        heatmap_row_layout.addWidget(self._heatmap_lut)

        # Processing panel (embedded in Heatmap tab).
        processing_panel = QWidget(tab_heatmap)
        processing_layout = QVBoxLayout(processing_panel)
        processing_layout.setContentsMargins(8, 8, 8, 8)
        processing_layout.setSpacing(10)
        processing_panel.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        processing_panel.setMinimumWidth(420)

        feat_box = QGroupBox("Feature detection", processing_panel)
        feat_form = QFormLayout(feat_box)
        feat_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._feat_area_top_pct_edit = QLineEdit(feat_box)
        self._feat_area_top_pct_edit.setText("0")
        self._feat_area_top_pct_edit.setToolTip(
            "If >0, keep only this percentage of features by integrated area (e.g. 1 = top 1% by count)."
        )
        feat_form.addRow("Top % by area (0=off)", self._feat_area_top_pct_edit)
        self._feat_min_rt_width_edit = QLineEdit(feat_box)
        self._feat_min_rt_width_edit.setText("0")
        self._feat_min_rt_width_edit.setPlaceholderText("min")
        self._feat_min_rt_width_edit.setToolTip("Minimum chromatographic peak width (s).")
        self._feat_max_rt_width_edit = QLineEdit(feat_box)
        self._feat_max_rt_width_edit.setText("")
        self._feat_max_rt_width_edit.setPlaceholderText("max")
        self._feat_max_rt_width_edit.setToolTip("Maximum peak width (s); empty = no upper limit.")
        _feat_rt_width_row = QWidget(feat_box)
        _feat_rt_width_layout = QHBoxLayout(_feat_rt_width_row)
        _feat_rt_width_layout.setContentsMargins(0, 0, 0, 0)
        _feat_rt_width_layout.setSpacing(6)
        _feat_rt_width_layout.addWidget(self._feat_min_rt_width_edit, 1)
        _feat_rt_width_layout.addWidget(QLabel("\u2013"))
        _feat_rt_width_layout.addWidget(self._feat_max_rt_width_edit, 1)
        feat_form.addRow("RT width (s)", _feat_rt_width_row)
        self._feat_mz_min_edit = QLineEdit(feat_box)
        self._feat_mz_min_edit.setText("")
        self._feat_mz_min_edit.setPlaceholderText("min")
        self._feat_mz_max_edit = QLineEdit(feat_box)
        self._feat_mz_max_edit.setText("")
        self._feat_mz_max_edit.setPlaceholderText("max")
        _feat_mz_range_row = QWidget(feat_box)
        _feat_mz_range_layout = QHBoxLayout(_feat_mz_range_row)
        _feat_mz_range_layout.setContentsMargins(0, 0, 0, 0)
        _feat_mz_range_layout.setSpacing(6)
        _feat_mz_range_layout.addWidget(self._feat_mz_min_edit, 1)
        _feat_mz_range_layout.addWidget(QLabel("\u2013"))
        _feat_mz_range_layout.addWidget(self._feat_mz_max_edit, 1)
        feat_form.addRow("m/z range", _feat_mz_range_row)
        self._feat_rt_min_edit = QLineEdit(feat_box)
        self._feat_rt_min_edit.setText("")
        self._feat_rt_min_edit.setPlaceholderText("min")
        self._feat_rt_max_edit = QLineEdit(feat_box)
        self._feat_rt_max_edit.setText("")
        self._feat_rt_max_edit.setPlaceholderText("max")
        _feat_rt_range_row = QWidget(feat_box)
        _feat_rt_range_layout = QHBoxLayout(_feat_rt_range_row)
        _feat_rt_range_layout.setContentsMargins(0, 0, 0, 0)
        _feat_rt_range_layout.setSpacing(6)
        _feat_rt_range_layout.addWidget(self._feat_rt_min_edit, 1)
        _feat_rt_range_layout.addWidget(QLabel("\u2013"))
        _feat_rt_range_layout.addWidget(self._feat_rt_max_edit, 1)
        feat_form.addRow("RT range (s)", _feat_rt_range_row)

        self._feat_prefilter_snr_edit = QLineEdit(feat_box)
        self._feat_prefilter_snr_edit.setText("3")
        self._feat_prefilter_snr_edit.setToolTip(
            "Prefilter m/z bins using a summed spectrum over the selected RT window.\n"
            "Bins are kept if their summed intensity is ≥ (S/N * noise_floor), where\n"
            "noise_floor is the 20th percentile of nonzero summed-bin intensities.\n"
            "After detection, features with chromatographic S/N below this value are removed.\n"
            "Set to 0 to disable both prefiltering and the per-feature S/N cutoff."
        )
        feat_form.addRow("S/N cutoff (prefilter & features)", self._feat_prefilter_snr_edit)

        xic_peak_box = QGroupBox("1D XIC peak detection", feat_box)
        xic_peak_grid = QGridLayout(xic_peak_box)
        self._xic_peak_prom_edit = QLineEdit(feat_box)
        self._xic_peak_prom_edit.setText("2")
        self._xic_peak_prom_edit.setToolTip(
            "Minimum relative prominence: this fraction of max(working intensity) after baseline step."
        )
        self._xic_peak_bl_edit = QLineEdit(feat_box)
        self._xic_peak_bl_edit.setText("0")
        self._xic_peak_bl_edit.setToolTip(
            "If ≥3 (odd), subtract a wide rolling mean to remove slow drift. 0 = off."
        )
        r = 0
        xic_peak_grid.addWidget(QLabel("Prom. (% of max)"), r, 0)
        xic_peak_grid.addWidget(self._xic_peak_prom_edit, r, 1)
        xic_peak_grid.addWidget(QLabel("Baseline (bins, 0=off)"), r, 2)
        xic_peak_grid.addWidget(self._xic_peak_bl_edit, r, 3)
        self._feat_apex_clip_edit = QLineEdit(xic_peak_box)
        self._feat_apex_clip_edit.setText("10")
        self._feat_apex_clip_edit.setToolTip(
            "Shrink RT integration limits to where intensity stays above this fraction of the apex."
        )
        xic_peak_grid.addWidget(QLabel("Apex clip (%)"), 1, 0)
        xic_peak_grid.addWidget(self._feat_apex_clip_edit, 1, 1, 1, 3)
        self._heatmap_roll_bins_edit = QLineEdit(xic_peak_box)
        self._heatmap_roll_bins_edit.setText("1")
        self._heatmap_roll_bins_edit.setToolTip(
            "Savitzky-Golay window length along RT (heatmap bins) before peak picking. "
            "Odd length recommended; 1 = off."
        )
        xic_peak_grid.addWidget(QLabel("SG smooth (RT bins)"), 2, 0)
        xic_peak_grid.addWidget(self._heatmap_roll_bins_edit, 2, 1, 1, 3)
        feat_form.addRow(xic_peak_box)

        self._feat_mz_smooth_chk = QCheckBox("m/z smoothing (±1 bin)", feat_box)
        self._feat_mz_smooth_chk.setChecked(False)
        feat_form.addRow(self._feat_mz_smooth_chk)

        self._feat_deisotope_chk = QCheckBox("Deisotope features", feat_box)
        self._feat_deisotope_chk.setChecked(False)
        feat_form.addRow(self._feat_deisotope_chk)
        self._feat_deisotope_heatmap_chk = QCheckBox("Deisotope heatmap (display)", feat_box)
        self._feat_deisotope_heatmap_chk.setChecked(False)
        feat_form.addRow(self._feat_deisotope_heatmap_chk)
        self._feat_deiso_max_charge_edit = QLineEdit(feat_box)
        self._feat_deiso_max_charge_edit.setText("4")
        feat_form.addRow("Deiso max charge (z)", self._feat_deiso_max_charge_edit)
        self._feat_deiso_max_isotopes_edit = QLineEdit(feat_box)
        self._feat_deiso_max_isotopes_edit.setText("6")
        feat_form.addRow("Deiso max isotopes", self._feat_deiso_max_isotopes_edit)

        self._feat_run_prefilter_btn = QPushButton(
            "Run feature detection (skip empty m/z bins)", feat_box
        )
        self._feat_run_prefilter_btn.setToolTip(
            "Compute a summed spectrum in the selected RT window, keep only m/z bins with signal\n"
            "above the S/N threshold, then run XIC peak picking only on those bins."
        )
        feat_form.addRow(self._feat_run_prefilter_btn)
        self._feat_export_xic_png_btn = QPushButton("Export top 50 XIC PNGs…", feat_box)
        self._feat_export_xic_png_btn.setToolTip(
            "Debug: save XIC plots for the 50 largest features (by area). "
            "Blue = Savitzky-Golay smoothed trace used for peak picking; gray = raw heatmap bins."
        )
        feat_form.addRow(self._feat_export_xic_png_btn)

        queue_box = QGroupBox("Queue", processing_panel)
        queue_layout = QVBoxLayout(queue_box)
        self._proc_queue = QListWidget(queue_box)
        queue_layout.addWidget(self._proc_queue, 1)

        processing_layout.addWidget(feat_box)
        processing_layout.addWidget(queue_box, 1)

        heatmap_main = QWidget(tab_heatmap)
        heatmap_main_layout = QHBoxLayout(heatmap_main)
        heatmap_main_layout.setContentsMargins(0, 0, 0, 0)
        heatmap_main_layout.setSpacing(10)
        heatmap_main_layout.addWidget(heatmap_row, 1)
        heatmap_main_layout.addWidget(processing_panel, 0)
        tab_heatmap_layout.addWidget(heatmap_main, 1)

        self._tic_plot.setLabel("left", "Intensity")
        self._tic_plot.setLabel("bottom", "RT (s)")
        self._spectrum_plot.setLabel("left", "Intensity")
        self._spectrum_plot.setLabel("bottom", "m/z")

        self._tic_plot.scene().sigMouseClicked.connect(self._on_tic_clicked)
        self._tic_region.sigRegionChangeFinished.connect(self._on_tic_region_changed)
        self._spectrum_plot.scene().sigMouseClicked.connect(self._on_spectrum_clicked)
        self._mz_region.sigRegionChangeFinished.connect(self._on_mz_region_changed)
        self._mz_edit.returnPressed.connect(self._on_mz_entered)
        self._lcms_mz_min_edit.returnPressed.connect(self._on_mz_entered)
        self._lcms_mz_max_edit.returnPressed.connect(self._on_mz_entered)
        self._tol_edit.returnPressed.connect(self._on_tol_entered)
        self._xic_smooth_edit.returnPressed.connect(self._on_xic_smooth_entered)
        self._xic_peak_width_edit.returnPressed.connect(self._on_xic_smooth_entered)
        self._xic_smooth_method_combo.currentIndexChanged.connect(self._on_xic_smooth_entered)
        self._xic_mark_peaks_lcms_btn.clicked.connect(self._on_mark_xic_peaks_clicked)
        self._xic_show_scan_markers_chk.stateChanged.connect(self._on_xic_scan_markers_toggled)
        self._rt_bin_edit.returnPressed.connect(self._start_heatmap_job_from_ui)
        self._mz_bin_edit.returnPressed.connect(self._start_heatmap_job_from_ui)
        self._heatmap_btn.clicked.connect(self._start_heatmap_job_from_ui)
        try:
            self._heatmap_log_scale_chk.stateChanged.connect(self._on_heatmap_scale_changed)
        except Exception:
            pass
        self._feat_run_prefilter_btn.clicked.connect(self._on_run_feature_detection_prefiltered)
        self._feat_export_xic_png_btn.clicked.connect(self._on_export_top_feature_xics_png)
        try:
            self._feat_deisotope_heatmap_chk.stateChanged.connect(self._on_deisotope_heatmap_display_toggled)
        except Exception:
            pass

        self._tic_plot.scene().installEventFilter(self)
        self._spectrum_plot.scene().installEventFilter(self)

    def features_deisotoped_full(self) -> list:
        """
        Return the full deisotoped feature list from the last feature-detection run.
        """
        try:
            return list(self._features_deisotoped_full)
        except Exception:
            return []

    def reader(self) -> MzmlReader | None:
        return self._reader

    def ms2_index(self) -> Ms2Index | None:
        return self._ms2_index

    def queue(self, text: str) -> None:
        """Public hook for MainWindow docks to write to the Queue panel."""
        self._append_proc_queue(str(text))

    def highlight_all_features_enabled(self) -> bool:
        return bool(getattr(self, "_highlight_all_features", False))

    def set_highlight_all_features(self, enabled: bool) -> None:
        self._highlight_all_features = bool(enabled)
        self._refresh_all_feature_highlights()
        if self._highlight_all_features:
            self.show_heatmap_tab()

    def highlight_all_ms2_enabled(self) -> bool:
        return bool(getattr(self, "_highlight_all_ms2", False))

    def set_highlight_all_ms2(self, enabled: bool) -> None:
        self._highlight_all_ms2 = bool(enabled)
        self._refresh_all_ms2_highlights()
        if self._highlight_all_ms2:
            self.show_heatmap_tab()

    def show_heatmap_tab(self) -> None:
        try:
            self._tabs.setCurrentIndex(1)
        except Exception:
            pass

    def show_ms2_tab(self) -> None:
        try:
            self._tabs.setCurrentIndex(2)
        except Exception:
            pass

    def _refresh_ms2_table(self) -> None:
        idx = self._ms2_index
        n = 0 if idx is None else int(idx.ms2_rt_seconds.size)
        try:
            self._ms2_table.setSortingEnabled(False)
            self._ms2_table.setRowCount(int(n))
            if idx is not None and n > 0:
                for r in range(int(n)):
                    sid = str(idx.ms2_scan_ids[r])
                    pmz = float(idx.ms2_precursor_mz[r])
                    rt = float(idx.ms2_rt_seconds[r])
                    id_it = QTableWidgetItem(sid)
                    mz_it = _Ms2NumericTableItem(f"{pmz:.6f}", pmz)
                    rt_it = _Ms2NumericTableItem(f"{rt:.3f}", rt)
                    for it in (id_it, mz_it, rt_it):
                        it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self._ms2_table.setItem(r, 0, id_it)
                    self._ms2_table.setItem(r, 1, mz_it)
                    self._ms2_table.setItem(r, 2, rt_it)
            self._ms2_table.setSortingEnabled(True)
        except Exception:
            try:
                self._ms2_table.setSortingEnabled(True)
            except Exception:
                pass
        if n > 0:
            rt_lo = float(np.min(idx.ms2_rt_seconds)) if idx is not None else float("nan")
            rt_hi = float(np.max(idx.ms2_rt_seconds)) if idx is not None else float("nan")
            self._ms2_summary_label.setText(
                f"{n} MS2 scans indexed. RT range {rt_lo:.1f}–{rt_hi:.1f} s. "
                "Select a row to plot the MS2 spectrum."
            )
        else:
            self._ms2_summary_label.setText(
                "No MS2 scans indexed. The file may contain no MS2 data, or precursor m/z "
                "metadata could not be read."
            )
        self._clear_ms2_spectrum_plot()
        if bool(getattr(self, "_highlight_all_ms2", False)):
            self._refresh_all_ms2_highlights()

    def _clear_ms2_spectrum_plot(self) -> None:
        try:
            self._ms2_spectrum_line.setData([], [])
            self._ms2_spectrum_sticks.setData([], [])
            self._ms2_spectrum_sticks.hide()
            self._ms2_spectrum_line.hide()
            self._ms2_spectrum_plot.setTitle("MS2 spectrum")
        except Exception:
            pass

    def _on_ms2_table_selection_changed(self) -> None:
        try:
            items = self._ms2_table.selectedItems()
        except Exception:
            items = []
        if not items:
            return
        try:
            row = int(items[0].row())
            id_it = self._ms2_table.item(row, 0)
            mz_it = self._ms2_table.item(row, 1)
            rt_it = self._ms2_table.item(row, 2)
        except Exception:
            return
        if id_it is None:
            return
        scan_id = str(id_it.text()).strip()
        if not scan_id:
            return
        title_bits = [f"scan {scan_id}"]
        if mz_it is not None:
            title_bits.append(f"precursor {mz_it.text()} m/z")
        if rt_it is not None:
            title_bits.append(f"RT {rt_it.text()} s")
        self._show_ms2_spectrum_by_scan_id(scan_id, title=" — ".join(title_bits))

    def _show_ms2_spectrum_by_scan_id(self, scan_id: str, *, title: str = "") -> None:
        if self._reader is None or not str(scan_id).strip():
            return
        try:
            spec = self._reader.get_spectrum(str(scan_id))
        except Exception as exc:
            QMessageBox.warning(self, "MS2 spectrum", f"Could not load scan {scan_id}:\n{exc}")
            return
        mz = np.asarray(spec.mz, dtype=float)
        intensity = np.asarray(spec.intensity, dtype=float)
        is_profile = _is_profile_spectrum(mz, intensity)
        if title:
            self._ms2_spectrum_plot.setTitle(title)
        if mz.size:
            mz_lo = float(np.nanmin(mz))
            mz_hi = float(np.nanmax(mz))
            if np.isfinite(mz_lo) and np.isfinite(mz_hi) and mz_hi > mz_lo:
                self._ms2_spectrum_plot.getPlotItem().vb.setLimits(xMin=mz_lo, xMax=mz_hi, yMin=0)
        if is_profile:
            self._ms2_spectrum_sticks.hide()
            self._ms2_spectrum_line.setData(mz, intensity)
            self._ms2_spectrum_line.show()
        else:
            self._ms2_spectrum_line.hide()
            x, y = _sticks_xy(mz, intensity)
            self._ms2_spectrum_sticks.setData(x, y)
            self._ms2_spectrum_sticks.show()
        inten = intensity[np.isfinite(intensity)]
        ymax = float(np.max(inten)) if inten.size else 1.0
        if not np.isfinite(ymax) or ymax <= 0:
            ymax = 1.0
        self._ms2_spectrum_plot.setYRange(0.0, ymax * 1.08, padding=0.0)

    def _clear_all_feature_highlights(self) -> None:
        try:
            items = list(getattr(self, "_heatmap_feature_items", []))
        except Exception:
            items = []
        for it in items:
            try:
                self._heatmap_plot.removeItem(it)
            except Exception:
                pass
        self._heatmap_feature_items = []

    def _refresh_all_feature_highlights(self) -> None:
        self._clear_all_feature_highlights()
        if not bool(getattr(self, "_highlight_all_features", False)):
            return
        try:
            feats = list(self.features_deisotoped_full())
        except Exception:
            feats = []
        for f in feats:
            if f is None:
                continue
            try:
                x = float(f.rt_min)
                y = float(f.mz_min)
                w = float(f.rt_max - f.rt_min)
                h = float(f.mz_max - f.mz_min)
                if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(w) and np.isfinite(h)):
                    continue
                if w <= 0.0 or h <= 0.0:
                    continue
                rect = pg.QtWidgets.QGraphicsRectItem(x, y, w, h)
                rect.setBrush(pg.mkBrush(0, 0, 0, 0))
                rect.setPen(pg.mkPen(color=(255, 0, 0), width=3))
                rect.setZValue(40)
                self._heatmap_plot.addItem(rect)
                self._heatmap_feature_items.append(rect)
            except Exception:
                continue

    def _clear_all_ms2_highlights(self) -> None:
        try:
            items = list(getattr(self, "_heatmap_ms2_items", []))
        except Exception:
            items = []
        for it in items:
            try:
                self._heatmap_plot.removeItem(it)
            except Exception:
                pass
        self._heatmap_ms2_items = []

    def _refresh_all_ms2_highlights(self) -> None:
        self._clear_all_ms2_highlights()
        if not bool(getattr(self, "_highlight_all_ms2", False)):
            return
        idx = getattr(self, "_ms2_index", None)
        if idx is None or int(idx.ms2_rt_seconds.size) <= 0:
            return
        try:
            rt = np.asarray(idx.ms2_rt_seconds, dtype=float)
            mz = np.asarray(idx.ms2_precursor_mz, dtype=float)
            n = int(min(rt.size, mz.size))
            if n <= 0:
                return
            ok = np.isfinite(rt[:n]) & np.isfinite(mz[:n])
            if not np.any(ok):
                return
            item = pg.ScatterPlotItem(
                x=rt[:n][ok],
                y=mz[:n][ok],
                symbol="+",
                size=9,
                pen=pg.mkPen((255, 235, 40, 230), width=1.6),
                brush=pg.mkBrush(0, 0, 0, 0),
            )
            item.setZValue(55)
            self._heatmap_plot.addItem(item)
            self._heatmap_ms2_items.append(item)
        except Exception:
            return

    def highlight_feature_pair(self, a, b) -> None:
        """
        Highlight two features on the heatmap with pink boxes.
        """
        try:
            self._clear_pair_highlights()
        except Exception:
            pass
        for f in (a, b):
            if f is None:
                continue
            try:
                x = float(f.rt_min)
                y = float(f.mz_min)
                w = float(f.rt_max - f.rt_min)
                h = float(f.mz_max - f.mz_min)
                rect = pg.QtWidgets.QGraphicsRectItem(x, y, w, h)
                rect.setBrush(pg.mkBrush(0, 0, 0, 0))
                rect.setZValue(60)
                rect.setPen(pg.mkPen(color=(255, 60, 180), width=4))
                self._heatmap_plot.addItem(rect)
                self._pair_highlights.append(rect)
            except Exception:
                continue
        self.show_heatmap_tab()

    def _clear_pair_highlights(self) -> None:
        try:
            items = list(getattr(self, "_pair_highlights", []))
        except Exception:
            items = []
        for it in items:
            try:
                self._heatmap_plot.removeItem(it)
            except Exception:
                pass
        self._pair_highlights = []

    def select_feature(self, f) -> None:
        """
        Select/highlight a feature (for use by external UI like dock widgets).
        Best-effort: highlight on heatmap + preview XIC.
        """
        if f is None:
            return

        # Always show a highlight rectangle for the selected feature.
        try:
            x = float(f.rt_min)
            y = float(f.mz_min)
            w = float(f.rt_max - f.rt_min)
            h = float(f.mz_max - f.mz_min)
            if self._heatmap_feature_highlight is None:
                rect = pg.QtWidgets.QGraphicsRectItem(x, y, w, h)
                rect.setBrush(pg.mkBrush(0, 0, 0, 0))
                rect.setZValue(50)
                self._heatmap_plot.addItem(rect)
                self._heatmap_feature_highlight = rect
            else:
                self._heatmap_feature_highlight.setRect(x, y, w, h)
            self._heatmap_feature_highlight.setPen(pg.mkPen(color=(255, 80, 80), width=2))
        except Exception:
            pass

        self.show_heatmap_tab()

        # Show XIC preview for the selected feature's m/z bin.
        try:
            mz_min = float(getattr(f, "mz_min"))
            mz_max = float(getattr(f, "mz_max"))
            self._lcms_mz_min_edit.setText(f"{mz_min:.6f}")
            self._lcms_mz_max_edit.setText(f"{mz_max:.6f}")
            with QSignalBlocker(self._lcms_mz_mode_combo):
                self._lcms_mz_mode_combo.setCurrentIndex(1)
            self._sync_lcms_mz_mode_widgets()
            self._state = replace(
                self._state,
                mz_mode="range",
                mz_target=None,
                mz_range=(float(mz_min), float(mz_max)),
            )
        except Exception:
            mz_min = None
            mz_max = None
        if mz_min is None or mz_max is None:
            return

        try:
            self._xic_job_id += 1
            self._start_xic_job_range(
                job_id=int(self._xic_job_id),
                trace_id="preview",
                curve=self._preview_xic_curve,
                mz_min=float(mz_min),
                mz_max=float(mz_max),
            )
        except Exception:
            pass

    def add_xic_trace_for_feature(self, f) -> None:
        """
        Add a saved XIC trace for a feature's m/z bin (same as double-clicking the row).
        """
        if f is None:
            return
        try:
            mz_min = float(getattr(f, "mz_min"))
            mz_max = float(getattr(f, "mz_max"))
        except Exception:
            return
        try:
            try:
                self._tabs.setCurrentIndex(0)
            except Exception:
                pass
            self._lcms_mz_min_edit.setText(f"{mz_min:.6f}")
            self._lcms_mz_max_edit.setText(f"{mz_max:.6f}")
            with QSignalBlocker(self._lcms_mz_mode_combo):
                self._lcms_mz_mode_combo.setCurrentIndex(1)
            self._sync_lcms_mz_mode_widgets()
            self._state = replace(
                self._state,
                mz_mode="range",
                mz_target=None,
                mz_range=(float(mz_min), float(mz_max)),
            )
            self.add_xic_from_current_selection()
        except Exception:
            try:
                self.select_feature(f)
            except Exception:
                pass

    def _build_lcms_controls(self) -> QWidget:
        root = QWidget(self)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        self._lcms_mz_mode_combo = QComboBox(root)
        self._lcms_mz_mode_combo.addItem("Center ± ppm", "center")
        self._lcms_mz_mode_combo.addItem("m/z range", "range")
        self._lcms_mz_mode_combo.setMaximumWidth(130)
        row1.addWidget(self._lcms_mz_mode_combo)

        self._mz_edit = QLineEdit(root)
        self._mz_edit.setPlaceholderText("m/z center (Enter adds XIC)")
        row1.addWidget(self._mz_edit, 1)

        self._tol_edit = QLineEdit(root)
        self._tol_edit.setText(f"{self._state.tolerance_ppm:g}")
        self._tol_edit.setMaximumWidth(90)
        row1.addWidget(QLabel("Tol (ppm):", root))
        row1.addWidget(self._tol_edit)

        self._lcms_mz_min_edit = QLineEdit(root)
        self._lcms_mz_min_edit.setPlaceholderText("m/z min")
        self._lcms_mz_min_edit.setMaximumWidth(110)
        row1.addWidget(QLabel("m/z min:", root))
        row1.addWidget(self._lcms_mz_min_edit)

        self._lcms_mz_max_edit = QLineEdit(root)
        self._lcms_mz_max_edit.setPlaceholderText("m/z max")
        self._lcms_mz_max_edit.setMaximumWidth(110)
        row1.addWidget(QLabel("m/z max:", root))
        row1.addWidget(self._lcms_mz_max_edit)

        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        self._xic_smooth_method_combo = QComboBox(root)
        self._xic_smooth_method_combo.addItem("Gaussian (RT)", "gaussian_rt")
        self._xic_smooth_method_combo.addItem("Savitzky-Golay", "savgol")
        self._xic_smooth_method_combo.addItem("Gaussian", "gaussian")
        self._xic_smooth_method_combo.addItem("Rolling mean", "mean")
        self._xic_smooth_method_combo.setMaximumWidth(140)
        self._xic_smooth_method_combo.setToolTip(
            "Gaussian (RT): broad kernel smooth in seconds (uneven scan spacing). "
            "Others: bin smooth on MS1 index grid, then RT kernel for display."
        )
        row2.addWidget(QLabel("Smooth:", root))
        row2.addWidget(self._xic_smooth_method_combo)

        self._xic_peak_width_edit = QLineEdit(root)
        self._xic_peak_width_edit.setText(f"{DEFAULT_PEAK_WIDTH_S:g}")
        self._xic_peak_width_edit.setMaximumWidth(70)
        self._xic_peak_width_edit.setToolTip(
            "Expected chromatographic peak width (s) used to auto-size the smooth window."
        )
        row2.addWidget(QLabel("Peak width (s):", root))
        row2.addWidget(self._xic_peak_width_edit)

        self._xic_smooth_edit = QLineEdit(root)
        self._xic_smooth_edit.setText("0")
        self._xic_smooth_edit.setMaximumWidth(60)
        self._xic_smooth_edit.setToolTip(
            "Window: 0=auto, 1=off (line follows scans), >1=manual. "
            "Gaussian (RT): values >1 are sigma in seconds. "
            "Savitzky/Gaussian/mean: odd bin count (>1)."
        )
        row2.addWidget(QLabel("Window (bins):", root))
        row2.addWidget(self._xic_smooth_edit)

        self._xic_mark_peaks_lcms_btn = QPushButton("Mark XIC peaks", root)
        self._xic_mark_peaks_lcms_btn.setToolTip(
            "Mark apexes on the TIC (uses 1D parameters from the Heatmap → Feature detection panel)."
        )
        row2.addWidget(self._xic_mark_peaks_lcms_btn)
        self._xic_show_scan_markers_chk = QCheckBox("Scan crosses", root)
        self._xic_show_scan_markers_chk.setChecked(True)
        self._xic_show_scan_markers_chk.setToolTip(
            "Show a cross at each raw MS1 scan on XIC traces."
        )
        row2.addWidget(self._xic_show_scan_markers_chk)
        row2.addStretch(1)

        layout.addLayout(row1)
        layout.addLayout(row2)

        self._lcms_mz_mode_combo.currentIndexChanged.connect(self._on_lcms_mz_mode_changed)
        self._sync_lcms_mz_mode_widgets()
        return root

    def _lcms_mz_mode_from_combo(self) -> str:
        try:
            data = self._lcms_mz_mode_combo.currentData()
            mode = str(data) if data is not None else "center"
        except Exception:
            mode = "center"
        return "range" if mode == "range" else "center"

    def _sync_lcms_mz_mode_widgets(self) -> None:
        mode = self._lcms_mz_mode_from_combo()
        center_on = mode == "center"
        try:
            self._mz_edit.setEnabled(center_on)
            self._tol_edit.setEnabled(center_on)
            self._lcms_mz_min_edit.setEnabled(not center_on)
            self._lcms_mz_max_edit.setEnabled(not center_on)
        except Exception:
            pass

    def _on_lcms_mz_mode_changed(self, _index: int = 0) -> None:
        self._sync_lcms_mz_mode_widgets()
        mode = self._lcms_mz_mode_from_combo()
        self._state = replace(
            self._state,
            mz_mode=mode,  # type: ignore[arg-type]
            mz_target=self._state.mz_target if mode == "center" else None,
            mz_range=self._state.mz_range if mode == "range" else None,
        )
        if mode == "center":
            self._update_xic()

    def _ms1_dt_s(self) -> float:
        try:
            if self._index is not None and getattr(self._index, "ms1_rt_seconds", None) is not None:
                rt = np.asarray(self._index.ms1_rt_seconds, dtype=np.float64)
                if rt.size >= 2:
                    d = np.diff(rt)
                    d = d[np.isfinite(d) & (d > 0)]
                    if d.size:
                        return float(np.median(d))
        except Exception:
            pass
        return 1.0

    def _feat_min_rt_width_s_from_ui(self) -> float:
        try:
            return float(self._feat_min_rt_width_edit.text().strip() or "0")
        except Exception:
            return 0.0

    def _read_lcms_smooth_fields_from_ui(self) -> tuple[str, float, int]:
        try:
            method = str(self._xic_smooth_method_combo.currentData() or "gaussian_rt")
        except Exception:
            method = "gaussian_rt"
        try:
            peak_w = float(self._xic_peak_width_edit.text().strip() or str(DEFAULT_PEAK_WIDTH_S))
        except Exception:
            peak_w = float(DEFAULT_PEAK_WIDTH_S)
        try:
            smooth_bins = int(float(self._xic_smooth_edit.text().strip() or "0"))
        except Exception:
            smooth_bins = 0
        return method, float(peak_w), int(smooth_bins)

    def _resolved_xic_smooth_params(self) -> tuple[str, int, float, float]:
        method, peak_w, manual_bins = self._read_lcms_smooth_fields_from_ui()
        peak_w = effective_peak_width_s(
            peak_width_s=peak_w,
            min_rt_width_s=self._feat_min_rt_width_s_from_ui(),
        )
        dt = self._ms1_dt_s()
        window_bins = resolve_window_bins(
            peak_width_s=peak_w,
            dt_s=dt,
            manual_bins=manual_bins,
        )
        return str(method), int(window_bins), float(peak_w), float(dt)

    def export_settings(self) -> dict:
        """
        Export current UI settings as a JSON-serializable dict.
        Keep this versioned and nested so it can be extended easily.
        """
        def _t(w, default: str = "") -> str:
            try:
                return str(w.text()).strip()
            except Exception:
                return default

        def _c(w, default: bool = False) -> bool:
            try:
                return bool(w.isChecked())
            except Exception:
                return default

        out = {
            "schema_version": 1,
            "lcms": {
                "mz_mode": self._lcms_mz_mode_from_combo(),
                "mz_center": _t(self._mz_edit, ""),
                "mz_min": _t(self._lcms_mz_min_edit, ""),
                "mz_max": _t(self._lcms_mz_max_edit, ""),
                "tolerance_ppm": _t(self._tol_edit, "10"),
                "xic_smooth_method": str(
                    self._xic_smooth_method_combo.currentData() or "savgol"
                ),
                "xic_peak_width_s": _t(self._xic_peak_width_edit, str(DEFAULT_PEAK_WIDTH_S)),
                "xic_smooth_bins": _t(self._xic_smooth_edit, "0"),
                "xic_show_scan_markers": _c(self._xic_show_scan_markers_chk, True),
            },
            "heatmap": {
                "rt_bin_s": _t(self._rt_bin_edit, "1.0"),
                "mz_bin": _t(self._mz_bin_edit, "0.10"),
                "fill_ms1_gaps": _c(self._heatmap_fill_gaps_chk, True),
                "log_intensity": _c(self._heatmap_log_scale_chk, False),
            },
            "feature_detection": {
                "area_keep_top_percent": _t(getattr(self, "_feat_area_top_pct_edit", None), "0"),
                "min_rt_width_s": _t(self._feat_min_rt_width_edit, "0"),
                "max_rt_width_s": _t(getattr(self, "_feat_max_rt_width_edit", None), ""),
                "apex_clip_percent": _t(self._feat_apex_clip_edit, "10"),
                "mz_min": _t(self._feat_mz_min_edit, ""),
                "mz_max": _t(self._feat_mz_max_edit, ""),
                "rt_min": _t(self._feat_rt_min_edit, ""),
                "rt_max": _t(self._feat_rt_max_edit, ""),
                "smooth_rt_bins": _t(self._heatmap_roll_bins_edit, "1"),
                "prefilter_snr": _t(getattr(self, "_feat_prefilter_snr_edit", None), "3"),
                "mz_smooth_3bin": _c(getattr(self, "_feat_mz_smooth_chk", None), False),
                "deisotope_features": _c(self._feat_deisotope_chk, False),
                "deisotope_heatmap_display": _c(self._feat_deisotope_heatmap_chk, False),
                "deiso_max_charge": _t(self._feat_deiso_max_charge_edit, "4"),
                "deiso_max_isotopes": _t(self._feat_deiso_max_isotopes_edit, "6"),
                "xic_peak_prom_pct": _t(getattr(self, "_xic_peak_prom_edit", None), "2"),
                "xic_peak_baseline_bins": _t(getattr(self, "_xic_peak_bl_edit", None), "0"),
            },
        }
        return out

    def showEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        return super().showEvent(event)

    def apply_settings(self, settings: dict, *, recompute_heatmap_if_possible: bool = True) -> None:
        """
        Apply settings dict produced by export_settings().
        Best-effort: ignores unknown/missing keys.
        """
        if not isinstance(settings, dict):
            return

        def _set_text(w, v) -> None:
            if w is None:
                return
            try:
                w.setText("" if v is None else str(v))
            except Exception:
                pass

        def _set_checked(w, v) -> None:
            if w is None:
                return
            try:
                w.setChecked(bool(v))
            except Exception:
                pass

        heat = settings.get("heatmap") if isinstance(settings.get("heatmap"), dict) else {}
        feat = settings.get("feature_detection") if isinstance(settings.get("feature_detection"), dict) else {}
        lcms = settings.get("lcms") if isinstance(settings.get("lcms"), dict) else {}

        _set_text(self._rt_bin_edit, heat.get("rt_bin_s"))
        _set_text(self._mz_bin_edit, heat.get("mz_bin"))
        _set_checked(self._heatmap_fill_gaps_chk, heat.get("fill_ms1_gaps"))
        _set_checked(self._heatmap_log_scale_chk, heat.get("log_intensity"))

        _set_text(self._mz_edit, lcms.get("mz_center"))
        _set_text(self._lcms_mz_min_edit, lcms.get("mz_min"))
        _set_text(self._lcms_mz_max_edit, lcms.get("mz_max"))
        _set_text(self._tol_edit, lcms.get("tolerance_ppm"))
        _set_text(self._xic_peak_width_edit, lcms.get("xic_peak_width_s"))
        _set_text(self._xic_smooth_edit, lcms.get("xic_smooth_bins"))
        _set_checked(self._xic_show_scan_markers_chk, lcms.get("xic_show_scan_markers", True))
        try:
            mode = str(lcms.get("mz_mode") or "center")
            idx = 1 if mode == "range" else 0
            with QSignalBlocker(self._lcms_mz_mode_combo):
                self._lcms_mz_mode_combo.setCurrentIndex(idx)
            self._sync_lcms_mz_mode_widgets()
        except Exception:
            pass
        try:
            method = str(lcms.get("xic_smooth_method") or "gaussian_rt")
            if method in ("bezier", "spline", "pchip"):
                method = "gaussian_rt"
            for i in range(self._xic_smooth_method_combo.count()):
                if str(self._xic_smooth_method_combo.itemData(i)) == method:
                    with QSignalBlocker(self._xic_smooth_method_combo):
                        self._xic_smooth_method_combo.setCurrentIndex(i)
                    break
        except Exception:
            pass
        # 1D XIC peak fields: new exports use feature_detection; older files store them under lcms.
        for _w, _k in (
            (getattr(self, "_xic_peak_prom_edit", None), "xic_peak_prom_pct"),
            (getattr(self, "_xic_peak_bl_edit", None), "xic_peak_baseline_bins"),
        ):
            v = feat.get(_k) if _k in feat else lcms.get(_k)
            _set_text(_w, v)
        try:
            self._on_xic_smooth_entered()
        except Exception:
            pass

        _set_text(getattr(self, "_feat_area_top_pct_edit", None), feat.get("area_keep_top_percent"))
        _set_text(self._feat_min_rt_width_edit, feat.get("min_rt_width_s"))
        _set_text(getattr(self, "_feat_max_rt_width_edit", None), feat.get("max_rt_width_s"))
        _set_text(self._feat_apex_clip_edit, feat.get("apex_clip_percent"))
        _set_text(self._feat_mz_min_edit, feat.get("mz_min"))
        _set_text(self._feat_mz_max_edit, feat.get("mz_max"))
        _set_text(self._feat_rt_min_edit, feat.get("rt_min"))
        _set_text(self._feat_rt_max_edit, feat.get("rt_max"))
        _set_text(self._heatmap_roll_bins_edit, feat.get("smooth_rt_bins"))
        _set_text(getattr(self, "_feat_prefilter_snr_edit", None), feat.get("prefilter_snr"))
        _set_checked(getattr(self, "_feat_mz_smooth_chk", None), feat.get("mz_smooth_3bin"))
        _set_checked(self._feat_deisotope_chk, feat.get("deisotope_features"))
        _set_checked(self._feat_deisotope_heatmap_chk, feat.get("deisotope_heatmap_display"))
        _set_text(self._feat_deiso_max_charge_edit, feat.get("deiso_max_charge"))
        _set_text(self._feat_deiso_max_isotopes_edit, feat.get("deiso_max_isotopes"))

        # Refresh internal params from UI.
        try:
            self._sync_processing_params_from_ui()
        except Exception:
            pass

        if recompute_heatmap_if_possible and self._index is not None and self._reader is not None:
            try:
                self._start_heatmap_job_from_ui()
            except Exception:
                pass

    def _scale_img_for_display(self, img: np.ndarray) -> np.ndarray:
        a = np.asarray(img, dtype=np.float32)
        try:
            log_on = bool(self._heatmap_log_scale_chk.isChecked())
        except Exception:
            log_on = False
        if not log_on:
            return a
        # log1p keeps zeros at 0 and is stable for large dynamic ranges.
        return np.log1p(np.maximum(a, 0.0, dtype=np.float32)).astype(np.float32)

    def _heatmap_global_disp_max(self, img: np.ndarray) -> float:
        """
        Global (full-data) max value in *display space* (linear or log1p),
        used to keep Histogram/LUT axis stable across view-dependent redraws.
        """
        try:
            raw_max = float(np.nanmax(np.asarray(img, dtype=np.float32)))
        except Exception:
            raw_max = 0.0
        if not np.isfinite(raw_max) or raw_max < 0:
            raw_max = 0.0
        try:
            log_on = bool(self._heatmap_log_scale_chk.isChecked())
        except Exception:
            log_on = False
        if not log_on:
            return float(raw_max)
        # display is log1p(raw)
        try:
            import math
            return float(math.log1p(raw_max))
        except Exception:
            return float(np.log1p(np.float32(raw_max)))

    def _on_heatmap_scale_changed(self) -> None:
        st = self._last_heatmap
        if not isinstance(st, dict):
            return
        base = st.get("img_deiso_display")
        if base is None:
            base = st.get("img_rt_rolled", st.get("img"))
        if base is None:
            return
        try:
            self._update_heatmap_display()
        except Exception:
            pass
        # Refresh features-only heatmap (it derives from current base).
        try:
            feats = list(getattr(self, "_features_for_table", []))
        except Exception:
            feats = []
        self._update_features_only_heatmap(feats)

    def _on_heatmap_view_changed(self, *_args) -> None:
        # Throttle expensive max-pooling during interactive pan/zoom.
        if self._heatmap_view_timer is None:
            t = QTimer(self)
            t.setSingleShot(True)
            t.timeout.connect(self._update_heatmap_display)
            self._heatmap_view_timer = t
        try:
            self._heatmap_view_timer.start(0)
        except Exception:
            self._update_heatmap_display()

    @staticmethod
    def _max_pool2d(a: np.ndarray, by: int, bx: int) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        by = int(max(1, by))
        bx = int(max(1, bx))
        if by <= 1 and bx <= 1:
            return a
        ny, nx = map(int, a.shape)
        ny2 = (ny // by) * by
        nx2 = (nx // bx) * bx
        if ny2 <= 0 or nx2 <= 0:
            return a
        cut = a[:ny2, :nx2]
        # reshape to (ny2/by, by, nx2/bx, bx) and max over block axes
        return cut.reshape(ny2 // by, by, nx2 // bx, bx).max(axis=(1, 3))

    def _update_heatmap_display(self, *, auto_levels: bool = False) -> None:
        st = self._last_heatmap
        if not isinstance(st, dict):
            return
        base = st.get("img_deiso_display")
        if base is None:
            base = st.get("img_rt_rolled", st.get("img"))
        if base is None:
            return
        img = np.asarray(base, dtype=np.float32)
        if img.ndim != 2 or img.size == 0:
            return
        rt_min = float(st.get("rt_min", 0.0))
        rt_max = float(st.get("rt_max", 0.0))
        mz0 = float(st.get("mz0", 0.0))
        mz1 = float(st.get("mz1", 0.0))
        rt_bin_s = float(st.get("rt_bin_s", 1.0))
        mz_bin = float(st.get("mz_bin", 1.0))
        if rt_max <= rt_min or mz1 <= mz0 or rt_bin_s <= 0 or mz_bin <= 0:
            return

        # Visible data window in axis coordinates.
        try:
            (x0, x1), (y0, y1) = self._heatmap_plot.getPlotItem().vb.viewRange()
            x0, x1 = float(min(x0, x1)), float(max(x0, x1))
            y0, y1 = float(min(y0, y1)), float(max(y0, y1))
        except Exception:
            x0, x1, y0, y1 = rt_min, rt_max, mz0, mz1

        # Clamp to heatmap bounds.
        x0 = max(rt_min, min(x0, rt_max))
        x1 = max(rt_min, min(x1, rt_max))
        y0 = max(mz0, min(y0, mz1))
        y1 = max(mz0, min(y1, mz1))
        if x1 <= x0 or y1 <= y0:
            # This can happen at first render when the ViewBox range is still the
            # default (e.g. 0..1) and clamps to a degenerate window.
            # Fall back to full heatmap extent so auto-level-on-load can run.
            x0, x1, y0, y1 = rt_min, rt_max, mz0, mz1

        # Convert to index ranges.
        j0 = int(max(0, np.floor((x0 - rt_min) / rt_bin_s)))
        j1 = int(min(img.shape[1], np.ceil((x1 - rt_min) / rt_bin_s)))
        i0 = int(max(0, np.floor((y0 - mz0) / mz_bin)))
        i1 = int(min(img.shape[0], np.ceil((y1 - mz0) / mz_bin)))
        if j1 <= j0 or i1 <= i0:
            return

        sub = img[i0:i1, j0:j1]
        # Target pixel resolution from widget size (best-effort).
        try:
            wpx = int(max(64, self._heatmap_plot.width()))
            hpx = int(max(64, self._heatmap_plot.height()))
        except Exception:
            wpx, hpx = 512, 512
        bx = int(max(1, np.ceil(sub.shape[1] / float(wpx))))
        by = int(max(1, np.ceil(sub.shape[0] / float(hpx))))

        pooled = self._max_pool2d(sub, by=by, bx=bx)
        disp = self._scale_img_for_display(pooled)
        # Compute global max in display units (full data, not visible subset)
        # so the intensity axis can remain stable while panning/zooming.
        #
        # Important: on the initial render (auto_levels=True), recompute fresh so we
        # don't reuse a cached value from a previous heatmap/log-scale state.
        disp_max_global = float("nan")
        if not bool(auto_levels):
            try:
                disp_max_global = float(st.get("_disp_max_global", float("nan")))
            except Exception:
                disp_max_global = float("nan")
        if not np.isfinite(disp_max_global):
            disp_max_global = float(self._heatmap_global_disp_max(img))
            try:
                st["_disp_max_global"] = float(disp_max_global)
            except Exception:
                pass

        # Update image and rect to match the pooled subset region.
        try:
            self._heatmap_img.setImage(disp, autoLevels=bool(auto_levels))
            # Keep Histogram/LUT intensity axis stable (global data max),
            # but do NOT touch user-selected level handles after manual changes.
            try:
                _w = getattr(self, "_heatmap_lut", None)
                _it = getattr(_w, "item", None) if _w is not None else None
                _hist_vb = getattr(_it, "vb", None) if _it is not None else None
                if _hist_vb is not None:
                    # Prevent the histogram viewbox from auto-ranging the intensity axis
                    # during ImageItem updates (this causes the visible "max" to jump).
                    try:
                        if hasattr(_hist_vb, "enableAutoRange"):
                            _hist_vb.enableAutoRange(x=False, y=None)
                    except Exception:
                        pass
                    try:
                        if hasattr(_hist_vb, "disableAutoRange"):
                            # pyqtgraph supports either disableAutoRange() or disableAutoRange(axis=..)
                            try:
                                _hist_vb.disableAutoRange()
                            except TypeError:
                                _hist_vb.disableAutoRange(axis=_hist_vb.XAxis)
                    except Exception:
                        pass
                    if hasattr(_hist_vb, "setXRange"):
                        # Clamp global intensity axis to [0, max] (no negative padding).
                        try:
                            if hasattr(_hist_vb, "setLimits"):
                                _hist_vb.setLimits(xMin=0.0)
                        except Exception:
                            pass
                        _hist_vb.setXRange(0.0, float(max(1e-9, disp_max_global)), padding=0.0)
            except Exception:
                pass

            # Initial defaults: set upper level to ~10% of global max.
            if auto_levels:
                try:
                    # Default to a low upper bound so sparse high-intensity peaks pop.
                    # Ensure levels are ordered (min <= max) to avoid a flipped 1→0 scale.
                    lo = 0.0
                    hi = float(0.01 * float(disp_max_global))
                    if not np.isfinite(hi) or hi <= lo:
                        hi = 1.0
                    self._heatmap_img.setLevels((float(min(lo, hi)), float(max(lo, hi))))
                except Exception:
                    pass
            rt0 = rt_min + float(j0) * rt_bin_s
            rt1 = rt_min + float(j1) * rt_bin_s
            mz_lo = mz0 + float(i0) * mz_bin
            mz_hi = mz0 + float(i1) * mz_bin
            self._heatmap_img.setRect(pg.QtCore.QRectF(float(rt0), float(mz_lo), float(rt1 - rt0), float(mz_hi - mz_lo)))
        except Exception:
            pass

    @staticmethod
    def _rolling_mean_rt(img: np.ndarray, win_bins: int) -> np.ndarray:
        """
        Rolling mean along RT axis (columns). img shape: (n_mz, n_rt).
        """
        a = np.asarray(img, dtype=np.float32)
        w = int(win_bins)
        if w <= 1 or a.ndim != 2 or a.shape[1] < 2:
            return a
        # Force odd window for symmetric smoothing.
        if (w % 2) == 0:
            w += 1
        pad = (w - 1) // 2
        ap = np.pad(a.astype(np.float64), ((0, 0), (pad, pad)), mode="edge")
        c0 = np.zeros((ap.shape[0], 1), dtype=np.float64)
        c = np.concatenate([c0, np.cumsum(ap, axis=1, dtype=np.float64)], axis=1)
        out = (c[:, w:] - c[:, :-w]) / float(w)
        return out.astype(np.float32)

    def _hide_preview_xic(self) -> None:
        try:
            self._preview_xic_curve.hide()
            self._preview_xic_markers.hide()
        except Exception:
            pass

    def _xic_show_scan_markers(self) -> bool:
        try:
            return bool(self._xic_show_scan_markers_chk.isChecked())
        except Exception:
            return True

    def _set_xic_marker_visible(self, markers: pg.PlotDataItem | None, *, trace_visible: bool) -> None:
        if markers is None:
            return
        markers.setVisible(bool(trace_visible) and self._xic_show_scan_markers())

    def _apply_xic_scan_marker_visibility_all(self) -> None:
        show = self._xic_show_scan_markers()
        try:
            if self._preview_xic_curve.isVisible():
                self._preview_xic_markers.setVisible(show)
            else:
                self._preview_xic_markers.hide()
        except Exception:
            pass
        for t in self._xic_traces.values():
            trace_vis = bool(t.get("visible", True))
            self._set_xic_marker_visible(t.get("markers"), trace_visible=trace_vis)

    def _on_xic_scan_markers_toggled(self, _state: int = 0) -> None:
        self._apply_xic_scan_marker_visibility_all()

    @staticmethod
    def _xic_color_rgb(color: tuple[int, int, int] | list[int]) -> tuple[int, int, int]:
        try:
            return (int(color[0]), int(color[1]), int(color[2]))
        except Exception:
            return (200, 200, 200)

    @staticmethod
    def _xic_line_plot_kw(color: tuple[int, int, int] | list[int]) -> dict:
        """Smooth XIC line (markers are a separate plot item)."""
        c = LcmsPlots._xic_color_rgb(color)
        return {"pen": pg.mkPen(width=2, color=c)}

    @staticmethod
    def _xic_marker_plot_kw(color: tuple[int, int, int] | list[int]) -> dict:
        """Cross at each raw MS1 scan."""
        r, g, b = LcmsPlots._xic_color_rgb(color)
        c = (r, g, b)
        return {
            "pen": None,
            "symbol": "+",
            "symbolSize": 7,
            "symbolBrush": pg.mkBrush(r, g, b, 200),
            "symbolPen": pg.mkPen(width=1, color=c),
        }

    @staticmethod
    def _rolling_mean_1d(y: np.ndarray, win_bins: int) -> np.ndarray:
        y = np.asarray(y, dtype=np.float32)
        n = int(y.size)
        w = int(win_bins)
        if w <= 1 or n < 2:
            return y
        if (w % 2) == 0:
            w += 1
        pad = (w - 1) // 2
        yp = np.pad(y.astype(np.float64), (pad, pad), mode="edge")
        c = np.concatenate([[0.0], np.cumsum(yp)])
        out = (c[w:] - c[:-w]) / float(w)
        return out.astype(np.float32)

    def _xic_rti_to_display(
        self,
        rt_list: list[float],
        i_list: list[float],
        rt_grid: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build smooth line + raw scan markers for an XIC trace.

        Returns (rt_line, y_line, rt_markers, y_markers).
        """
        method, window_bins, peak_w, dt = self._resolved_xic_smooth_params()
        _, _, manual_bins = self._read_lcms_smooth_fields_from_ui()
        return build_xic_display_curves(
            np.asarray(rt_list, dtype=float),
            np.asarray(i_list, dtype=float),
            np.asarray(rt_grid, dtype=float),
            method=method,
            window_bins=int(window_bins),
            peak_width_s=float(peak_w),
            dt_s=float(dt),
            manual_bins=int(manual_bins),
        )

    def _stop_xic_streaming_and_queue(self) -> None:
        """Stop any in-flight XIC stream job and drop queued trace IDs (e.g. on file reload)."""
        if self._xic_job_timer is not None:
            try:
                self._xic_job_timer.stop()
            except Exception:
                pass
        self._xic_job_timer = None
        self._xic_job_state = None
        self._xic_queue.clear()
        self._xic_active_trace = None
        self._xic_preview_pending = None
        try:
            self._hide_preview_xic()
            if bool(getattr(self, "_preview_hid_tic", False)):
                self._tic_curve.show()
                self._preview_hid_tic = False
        except Exception:
            pass
        self._clear_xic_peak_markers()

    def _clear_xic_peak_markers(self) -> None:
        for _tid, it in list(self._xic_peak_scatter_by_tid.items()):
            try:
                self._tic_plot.removeItem(it)
            except Exception:
                pass
        self._xic_peak_scatter_by_tid.clear()

    def _remove_xic_peak_markers_for(self, trace_id: str) -> None:
        it = self._xic_peak_scatter_by_tid.pop(trace_id, None)
        if it is None:
            return
        try:
            self._tic_plot.removeItem(it)
        except Exception:
            pass

    def _xic_peak_params_from_ui(self) -> XicPeakDetectParams:
        d = XicPeakDetectParams()
        try:
            prom_pct = float(self._xic_peak_prom_edit.text().strip() or "2")
        except ValueError:
            prom_pct = 2.0
        prom_rel = max(0.0, min(1.0, prom_pct / 100.0))
        try:
            bl = int(float(self._xic_peak_bl_edit.text().strip() or "0"))
        except ValueError:
            bl = 0
        bl = max(0, bl)
        return XicPeakDetectParams(
            prominence_rel=prom_rel,
            prominence_abs=d.prominence_abs,
            min_distance_s=d.min_distance_s,
            baseline_smooth_bins=bl,
            neighbor_bins=d.neighbor_bins,
            max_peaks=d.max_peaks,
        )

    def _on_mark_xic_peaks_clicked(self) -> None:
        self._clear_xic_peak_markers()
        if self._index is None:
            return
        params = self._xic_peak_params_from_ui()
        for tid, t in self._xic_traces.items():
            if not bool(t.get("visible", True)):
                continue
            curve: pg.PlotDataItem = t["curve"]
            try:
                xd, yd = curve.getData()
            except Exception:
                continue
            if xd is None or yd is None:
                continue
            rt = np.asarray(xd, dtype=float)
            y = np.asarray(yd, dtype=float)
            if rt.size < 5 or y.size != rt.size:
                continue
            peaks = detect_xic_peaks(rt, y, params=params)
            if not peaks:
                continue
            xs = np.asarray([p.rt_apex_s for p in peaks], dtype=float)
            ys = np.asarray([p.apex_height for p in peaks], dtype=float)
            color = t.get("color", (200, 200, 200))
            try:
                r, g, b = int(color[0]), int(color[1]), int(color[2])
            except Exception:
                r, g, b = 200, 200, 200
            sp = pg.ScatterPlotItem(
                size=11,
                pen=pg.mkPen(width=1, color=(40, 40, 40)),
                brush=pg.mkBrush(r, g, b, 220),
                symbol="t",
            )
            sp.setData(xs, ys)
            sp.setZValue(35)
            self._tic_plot.addItem(sp)
            self._xic_peak_scatter_by_tid[str(tid)] = sp

    def _cancel_preview_xic_job(self) -> None:
        """Release the XIC job slot if a preview stream is running; saved XICs must not wait behind it."""
        st = self._xic_job_state
        is_preview_job = isinstance(st, dict) and str(st.get("trace_id")) == "preview"
        if is_preview_job:
            if self._xic_job_timer is not None:
                try:
                    self._xic_job_timer.stop()
                except Exception:
                    pass
            self._xic_job_timer = None
            self._xic_job_state = None
        if self._xic_active_trace == "preview":
            self._xic_active_trace = None
        try:
            if bool(getattr(self, "_preview_hid_tic", False)):
                self._tic_curve.show()
                self._preview_hid_tic = False
                if self._index is not None and getattr(self._index, "ms1_tic", None) is not None:
                    y_max = float(np.nanmax(self._index.ms1_tic)) if self._index.ms1_tic.size else 0.0
                    if not np.isfinite(y_max) or y_max <= 0:
                        y_max = 1.0
                    self._tic_plot.getPlotItem().vb.setYRange(0.0, 1.2 * y_max, padding=0.0)
        except Exception:
            pass
        try:
            self._hide_preview_xic()
        except Exception:
            pass
        try:
            self._maybe_start_next_xic()
        except Exception:
            pass

    def _try_start_pending_preview_xic(self) -> None:
        """If a preview was deferred while a saved XIC held the stream slot, start it when idle."""
        if self._xic_active_trace is not None:
            return
        pend = self._xic_preview_pending
        if not isinstance(pend, dict):
            return
        try:
            rid = int(pend.get("req_id", -1))
        except Exception:
            self._xic_preview_pending = None
            return
        if rid != int(self._xic_preview_req_id):
            self._xic_preview_pending = None
            return
        if self._index is None or self._reader is None:
            return
        try:
            lo = float(pend["mz_min"])
            hi = float(pend["mz_max"])
        except Exception:
            self._xic_preview_pending = None
            return
        self._xic_preview_pending = None
        self._xic_job_id += 1
        job_id = int(self._xic_job_id)
        try:
            self._tic_curve.hide()
            self._preview_hid_tic = True
        except Exception:
            pass
        self._start_xic_job_range(
            job_id=job_id,
            trace_id="preview",
            curve=self._preview_xic_curve,
            mz_min=float(lo),
            mz_max=float(hi),
        )

    def load_file(self, path: str) -> None:
        if self._reader is not None:
            self._reader.close()

        self._stop_xic_streaming_and_queue()

        # Give the UI a chance to update before doing heavy work on the UI thread.
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            try:
                QApplication.processEvents()
            except Exception:
                pass

            self._reader = MzmlReader(path)
            self._index, self._ms2_index = ScanIndex.build_with_ms2(self._reader)
            self._ms1_pos_by_id = {sid: i for i, sid in enumerate(self._index.ms1_scan_ids)}
            self._current_ms1_pos = None

            self._tic_curve.setData(self._index.ms1_rt_seconds, self._index.ms1_tic)
            self._hide_preview_xic()
            self._tic_cursor.hide()
            self._clear_saved_xics()
            self.tracesChanged.emit()

            # Clamp RT axis to actual file scope.
            if self._index.ms1_rt_seconds.size:
                rt_lo = float(np.nanmin(self._index.ms1_rt_seconds))
                rt_hi = float(np.nanmax(self._index.ms1_rt_seconds))
                if np.isfinite(rt_lo) and np.isfinite(rt_hi) and rt_hi > rt_lo:
                    self._tic_plot.getPlotItem().vb.setLimits(xMin=rt_lo, xMax=rt_hi)
                    self._tic_plot.setXRange(rt_lo, rt_hi, padding=0.02)

            if self._index.ms1_scan_ids:
                self._set_current_ms1_pos(0)
                rt0 = float(self._index.ms1_rt_seconds[0])
                self._tic_region.setRegion((rt0, rt0))
                self._tic_region.hide()

            n_ms2 = 0
            if self._ms2_index is not None:
                n_ms2 = int(self._ms2_index.ms2_rt_seconds.size)
            self._append_proc_queue(
                f"Indexed {len(self._index.ms1_scan_ids)} MS1 and {n_ms2} MS2 scans"
            )
            self._refresh_ms2_table()

            # Kick off a heatmap computation with default bin sizes.
            self._start_heatmap_job_from_ui()
        finally:
            QApplication.restoreOverrideCursor()

    def _autoscale_tic_plot_y_to_visible_curves(self) -> None:
        """
        Set Y range to comfortably fit the max of all visible PlotDataItems on the TIC plot.
        Used when TIC is hidden for preview or when XIC intensities are far below the TIC scale.
        """
        vb = self._tic_plot.getPlotItem().vb
        y_max = 0.0
        for it in self._tic_plot.listDataItems():
            try:
                if not it.isVisible():
                    continue
                y = it.yData
                if y is None:
                    continue
                y = np.asarray(y, dtype=float)
                if y.size == 0:
                    continue
                m = float(np.nanmax(y))
                if np.isfinite(m):
                    y_max = max(y_max, m)
            except Exception:
                continue
        if not np.isfinite(y_max) or y_max <= 0:
            y_max = 1.0
        with QSignalBlocker(vb):
            vb.setYRange(0.0, 1.2 * float(y_max), padding=0.0)

    def _on_tic_yrange_changed(self) -> None:
        # When TIC is hidden for preview, the current view Y max often still reflects the old TIC
        # scale; pinning baseline using that span makes XIC traces effectively invisible.
        try:
            if not self._tic_curve.isVisible():
                return
        except Exception:
            pass
        vb = self._tic_plot.getPlotItem().vb
        _, (y0, y1) = vb.viewRange()
        lo = float(min(y0, y1))
        hi = float(max(y0, y1))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return
        # Always pin baseline to y=0 while preserving zoom span.
        span = max(hi - lo, 1.0)
        with QSignalBlocker(vb):
            vb.setYRange(0.0, span, padding=0.0)

    def enable_rt_range_selection(self) -> None:
        if self._index is None or self._index.ms1_rt_seconds.size == 0:
            return
        rt0 = float(self._index.ms1_rt_seconds[0])
        rt1 = float(self._index.ms1_rt_seconds[min(1, self._index.ms1_rt_seconds.size - 1)])
        if rt1 == rt0:
            rt1 = rt0 + 1.0
        self._tic_region.setRegion((rt0, rt1))
        self._tic_region.show()

    def _on_tic_clicked(self, event) -> None:
        if self._index is None or self._reader is None:
            return
        if event.button() != Qt.LeftButton:
            return
        if not self._tic_plot.sceneBoundingRect().contains(event.scenePos()):
            return

        vb = self._tic_plot.getPlotItem().vb
        mouse_point = vb.mapSceneToView(event.scenePos())
        rt = float(mouse_point.x())
        scan_id = self._index.nearest_ms1_scan_id(rt)
        if scan_id is None:
            return
        self._tic_region.hide()
        self.setFocus()
        pos = self._ms1_pos_by_id.get(scan_id)
        if pos is not None:
            self._set_current_ms1_pos(int(pos))
        else:
            self._show_scan_spectrum(scan_id)

    def _on_tic_region_changed(self) -> None:
        if self._index is None or self._reader is None:
            return
        rt_min, rt_max = self._tic_region.getRegion()
        if rt_max < rt_min:
            rt_min, rt_max = rt_max, rt_min
        self._start_sum_job(rt_min=float(rt_min), rt_max=float(rt_max))

    def _on_spectrum_clicked(self, event) -> None:
        if self._index is None or self._reader is None:
            return
        if event.button() != Qt.LeftButton:
            return
        if not self._spectrum_plot.sceneBoundingRect().contains(event.scenePos()):
            return
        vb = self._spectrum_plot.getPlotItem().vb
        mouse_point = vb.mapSceneToView(event.scenePos())
        mz = float(mouse_point.x())
        if not np.isfinite(mz):
            return
        with QSignalBlocker(self._lcms_mz_mode_combo):
            self._lcms_mz_mode_combo.setCurrentIndex(0)
        self._sync_lcms_mz_mode_widgets()
        self._mz_edit.setText(f"{mz:.6f}")
        self._xic_preview_pending = None
        self._state = replace(
            self._state,
            mz_mode="center",
            mz_target=mz,
            mz_range=None,
        )
        self.add_xic_from_current_selection()
        self._state = replace(self._state, mz_target=None, mz_range=None)
        self._hide_preview_xic()

    def _on_mz_entered(self) -> None:
        try:
            method, peak_w, smooth_bins = self._read_lcms_smooth_fields_from_ui()
            mode = self._lcms_mz_mode_from_combo()
            if mode == "range":
                try:
                    mz_min = float(self._lcms_mz_min_edit.text().strip())
                    mz_max = float(self._lcms_mz_max_edit.text().strip())
                except Exception:
                    return
                if mz_max < mz_min:
                    mz_min, mz_max = mz_max, mz_min
                self._xic_preview_pending = None
                self._state = replace(
                    self._state,
                    mz_mode="range",
                    mz_target=None,
                    mz_range=(float(mz_min), float(mz_max)),
                    xic_smooth_method=method,
                    xic_peak_width_s=peak_w,
                    xic_smooth_bins=smooth_bins,
                )
                self.add_xic_from_current_selection()
                return

            text = self._mz_edit.text().strip()
            if not text:
                self._state = replace(self._state, mz_target=None, mz_range=None)
                self._hide_preview_xic()
                return
            t = text.replace("–", "-").replace("—", "-")
            if "-" in t:
                parts = [p.strip() for p in t.split("-") if p.strip()]
                if len(parts) == 2:
                    try:
                        mz_min = float(parts[0])
                        mz_max = float(parts[1])
                    except Exception:
                        return
                    if mz_max < mz_min:
                        mz_min, mz_max = mz_max, mz_min
                    self._lcms_mz_min_edit.setText(f"{mz_min:.6f}")
                    self._lcms_mz_max_edit.setText(f"{mz_max:.6f}")
                    with QSignalBlocker(self._lcms_mz_mode_combo):
                        self._lcms_mz_mode_combo.setCurrentIndex(1)
                    self._sync_lcms_mz_mode_widgets()
                    self._xic_preview_pending = None
                    self._state = replace(
                        self._state,
                        mz_mode="range",
                        mz_target=None,
                        mz_range=(float(mz_min), float(mz_max)),
                        xic_smooth_method=method,
                        xic_peak_width_s=peak_w,
                        xic_smooth_bins=smooth_bins,
                    )
                    self.add_xic_from_current_selection()
                    return

            try:
                mz = float(text)
            except ValueError:
                return
            self._state = replace(
                self._state,
                mz_mode="center",
                mz_target=mz,
                mz_range=None,
                xic_smooth_method=method,
                xic_peak_width_s=peak_w,
                xic_smooth_bins=smooth_bins,
            )
            self.add_xic_from_current_selection()
            self._state = replace(self._state, mz_target=None, mz_range=None)
            self._hide_preview_xic()
        except Exception:
            pass

    def _on_tol_entered(self) -> None:
        text = self._tol_edit.text().strip()
        try:
            ppm = float(text)
        except ValueError:
            return
        if ppm <= 0:
            return
        self._state = replace(self._state, tolerance_ppm=ppm)
        self._update_xic()

    def _on_xic_smooth_entered(self) -> None:
        try:
            method, peak_w, smooth_bins = self._read_lcms_smooth_fields_from_ui()
            self._state = replace(
                self._state,
                xic_smooth_method=method,
                xic_peak_width_s=peak_w,
                xic_smooth_bins=smooth_bins,
            )
            self._refresh_saved_xic_displays()
            self._update_xic()
        except Exception:
            pass

    def _refresh_saved_xic_displays(self) -> None:
        """Re-smooth saved XIC lines from cached scan markers (no file re-read)."""
        if self._index is None:
            return
        rt_grid = self._index.ms1_rt_seconds
        for _tid, t in self._xic_traces.items():
            markers = t.get("markers")
            curve = t.get("curve")
            if markers is None or curve is None:
                continue
            try:
                xd, yd = markers.getData()
            except Exception:
                continue
            if xd is None or yd is None:
                continue
            rt_line, y_line, _, _ = self._xic_rti_to_display(
                list(np.asarray(xd, dtype=float)),
                list(np.asarray(yd, dtype=float)),
                rt_grid,
            )
            if rt_line.size == 0:
                continue
            curve.setData(rt_line, y_line)
            if bool(t.get("visible", True)):
                self._autoscale_tic_plot_y_to_visible_curves()

    def _update_xic(self) -> None:
        if self._index is None or self._reader is None:
            return

        if self._state.mz_range is not None:
            # Range XICs are created via add_xic_from_current_selection(); do not cancel streaming jobs here.
            self._hide_preview_xic()
            self._xic_preview_pending = None
            return

        if self._state.mz_target is None:
            self._hide_preview_xic()
            self._xic_preview_pending = None
            self._cancel_preview_xic_job()
            # Restore TIC view if we previously hid it for preview.
            try:
                if bool(getattr(self, "_preview_hid_tic", False)):
                    self._tic_curve.show()
                    self._preview_hid_tic = False
                    # Restore a sensible TIC y-range based on current TIC data.
                    if self._index is not None and getattr(self._index, "ms1_tic", None) is not None:
                        y_max = float(np.nanmax(self._index.ms1_tic)) if self._index.ms1_tic.size else 0.0
                        if not np.isfinite(y_max) or y_max <= 0:
                            y_max = 1.0
                        self._tic_plot.getPlotItem().vb.setYRange(0.0, 1.2 * y_max, padding=0.0)
            except Exception:
                pass
            return

        tol = MzTolerance(mode="ppm", value=float(self._state.tolerance_ppm))
        lo, hi = tol.window(float(self._state.mz_target))
        self._cancel_preview_xic_job()
        self._xic_preview_req_id += 1
        req_id = int(self._xic_preview_req_id)
        # Do not abort a running saved XIC stream; wait until the slot is free.
        if self._xic_active_trace is not None and str(self._xic_active_trace) != "preview":
            self._xic_preview_pending = {
                "req_id": req_id,
                "mz_min": float(lo),
                "mz_max": float(hi),
            }
            return

        self._xic_preview_pending = None
        self._xic_job_id += 1
        job_id = int(self._xic_job_id)
        # To make the preview XIC visible against the TIC's dynamic range, temporarily
        # hide the TIC and autoscale Y to the preview trace.
        try:
            self._tic_curve.hide()
            self._preview_hid_tic = True
        except Exception:
            pass
        self._start_xic_job_range(
            job_id=job_id,
            trace_id="preview",
            curve=self._preview_xic_curve,
            mz_min=float(lo),
            mz_max=float(hi),
        )

    def _start_xic_job_range(
        self, *, job_id: int, trace_id: str, curve: pg.PlotDataItem, mz_min: float, mz_max: float
    ) -> None:
        # Queue-based execution: only one streaming pass at a time.
        if trace_id != "preview":
            if trace_id not in self._xic_queue and trace_id != self._xic_active_trace:
                self._xic_queue.append(trace_id)
            self._maybe_start_next_xic()
            return

        # Preview still runs immediately (replaces any existing preview run).
        if self._index is None or self._reader is None:
            return
        if mz_max < mz_min:
            mz_min, mz_max = mz_max, mz_min
        rt_grid = self._index.ms1_rt_seconds
        # Preview consumes the same single streaming job slot as queued saved XICs.
        self._xic_active_trace = "preview"
        self._xic_job_state = {
            "job_id": job_id,
            "trace_id": trace_id,
            "curve": curve,
            "markers": self._preview_xic_markers,
            "mz_min": mz_min,
            "mz_max": mz_max,
            "rt_grid": rt_grid,
            "stream": iter(self._reader.iter_spectra_streaming()),
            "rt_list": [],
            "i_list": [],
            "n_ms1": 0,
            "n_total": 0,
            "t0": time.perf_counter(),
        }
        timer = QTimer(self)
        timer.setSingleShot(True)
        self._xic_job_timer = timer
        timer.timeout.connect(self._xic_job_step)
        timer.start(0)

    def _maybe_start_next_xic(self) -> None:
        if self._xic_active_trace is not None:
            return
        if not self._xic_queue:
            self._try_start_pending_preview_xic()
            return
        if self._index is None or self._reader is None:
            return
        trace_id = self._xic_queue.popleft()
        t = self._xic_traces.get(trace_id)
        if t is None:
            self._maybe_start_next_xic()
            return

        mz_min = float(t["mz_min"])
        mz_max = float(t["mz_max"])
        if mz_max < mz_min:
            mz_min, mz_max = mz_max, mz_min
        rt_grid = self._index.ms1_rt_seconds
        self._xic_active_trace = trace_id
        self._xic_job_state = {
            "job_id": int(self._xic_job_id),
            "trace_id": trace_id,
            "curve": t["curve"],
            "markers": t.get("markers"),
            "mz_min": mz_min,
            "mz_max": mz_max,
            "rt_grid": rt_grid,
            "stream": iter(self._reader.iter_spectra_streaming()),
            "rt_list": [],
            "i_list": [],
            "n_ms1": 0,
            "n_total": 0,
            "t0": time.perf_counter(),
        }
        timer = QTimer(self)
        timer.setSingleShot(True)
        self._xic_job_timer = timer
        timer.timeout.connect(self._xic_job_step)
        timer.start(0)

    def _xic_job_step(self) -> None:
        st = self._xic_job_state
        if st is None or self._reader is None:
            return

        mz_min = float(st["mz_min"])
        mz_max = float(st["mz_max"])
        t0 = float(st["t0"])
        stream = st["stream"]
        rt_list: list[float] = st["rt_list"]
        i_list: list[float] = st["i_list"]
        trace_id = str(st.get("trace_id"))

        # Process a chunk, then yield to the event loop.
        chunk = 50
        t_chunk0 = time.perf_counter()
        t_get = 0.0
        t_sum = 0.0
        mz_sizes: list[int] = []
        n_total0 = int(st["n_total"])
        for _ in range(chunk):
            t1 = time.perf_counter()
            try:
                spec = next(stream)
            except StopIteration:
                break
            t2 = time.perf_counter()
            try:
                mz = np.asarray(spec.mz, dtype=float)
                inten = np.asarray(spec.i, dtype=float)
            except Exception:
                mz = np.asarray([], dtype=float)
                inten = np.asarray([], dtype=float)
            mz_sizes.append(int(mz.size))
            t_get += (t2 - t1)
            st["n_total"] = int(st["n_total"]) + 1

            # Only MS1 contributes to the TIC/XIC overlay.
            try:
                lvl = int(getattr(spec, "ms_level", 0) or 0)
            except Exception:
                lvl = 0
            if lvl != 1:
                continue
            st["n_ms1"] = int(st["n_ms1"]) + 1

            # pymzML provides scan time in minutes for most mzML files.
            try:
                rt_min = spec.scan_time_in_minutes()
                rt_s = float(rt_min) * 60.0 if rt_min is not None else float("nan")
            except Exception:
                rt_s = float("nan")

            # If m/z arrays are missing, treat as empty.
            if mz.size == 0:
                rt_list.append(rt_s)
                i_list.append(0.0)
                continue

            t3 = time.perf_counter()
            left = int(np.searchsorted(mz, mz_min, side="left"))
            right = int(np.searchsorted(mz, mz_max, side="right"))
            if right > left:
                val = float(np.sum(inten[left:right]))
            else:
                val = 0.0
            t_sum += (time.perf_counter() - t3)
            rt_list.append(rt_s)
            i_list.append(val)

        n_total1 = int(st["n_total"])

        # If we made no progress in total scans, the stream is exhausted.
        if n_total1 == n_total0:
            rt_grid = st["rt_grid"]
            curve: pg.PlotDataItem = st["curve"]
            markers: pg.PlotDataItem | None = st.get("markers")
            rt_line, y_line, rt_m, y_m = self._xic_rti_to_display(rt_list, i_list, rt_grid)
            curve.setData(rt_line, y_line)
            if markers is not None:
                markers.setData(rt_m, y_m)

            desired_visible = True
            if trace_id != "preview":
                desired_visible = bool(self._xic_traces.get(trace_id, {}).get("visible", True))
            curve.setVisible(desired_visible)
            self._set_xic_marker_visible(markers, trace_visible=desired_visible)
            if trace_id == "preview":
                curve.show()
                if markers is not None and desired_visible and self._xic_show_scan_markers():
                    markers.show()

            # Y scaling: preview-with-hidden-TIC gets an explicit range; otherwise fit visible curves.
            try:
                if trace_id == "preview" and bool(getattr(self, "_preview_hid_tic", False)):
                    y_max2 = float(np.nanmax(y_line)) if y_line.size else 0.0
                    if not np.isfinite(y_max2) or y_max2 <= 0:
                        y_max2 = 1.0
                    self._tic_plot.getPlotItem().vb.setYRange(0.0, 1.2 * y_max2, padding=0.0)
                elif trace_id != "preview" and desired_visible:
                    self._autoscale_tic_plot_y_to_visible_curves()
            except Exception:
                pass
            self._xic_job_state = None
            if trace_id == "preview":
                if self._xic_active_trace == "preview":
                    self._xic_active_trace = None
            else:
                if self._xic_active_trace == trace_id:
                    self._xic_active_trace = None
            self._maybe_start_next_xic()
            return

        # Progressive plot while streaming (finalize only runs at EOF).
        prog_chunks = int(st.get("_prog_chunks", 0)) + 1
        st["_prog_chunks"] = prog_chunks
        if rt_list:
            rt_grid = st["rt_grid"]
            curve = st["curve"]
            markers = st.get("markers")
            if prog_chunks % 2 == 0 or len(rt_list) < 300:
                rt_line, y_line, rt_m, y_m = self._xic_rti_to_display(rt_list, i_list, rt_grid)
                curve.setData(rt_line, y_line)
                if markers is not None:
                    markers.setData(rt_m, y_m)
                if trace_id != "preview":
                    desired_visible = bool(self._xic_traces.get(trace_id, {}).get("visible", True))
                    curve.setVisible(desired_visible)
                    self._set_xic_marker_visible(markers, trace_visible=desired_visible)
                    if desired_visible:
                        curve.show()
                        if markers is not None and self._xic_show_scan_markers():
                            markers.show()
                    if prog_chunks % 6 == 0:
                        self._autoscale_tic_plot_y_to_visible_curves()
                else:
                    curve.show()
                    if markers is not None and self._xic_show_scan_markers():
                        markers.show()
                    if bool(getattr(self, "_preview_hid_tic", False)):
                        ym = float(np.nanmax(y_line)) if y_line.size else 0.0
                        if not np.isfinite(ym) or ym <= 0:
                            ym = 1.0
                        if prog_chunks % 4 == 0:
                            self._tic_plot.getPlotItem().vb.setYRange(0.0, 1.2 * ym, padding=0.0)

        if self._xic_job_timer is not None:
            self._xic_job_timer.start(0)

    def _start_sum_job(self, *, rt_min: float, rt_max: float) -> None:
        if self._index is None or self._reader is None:
            return

        self._sum_job_id += 1
        job_id = self._sum_job_id
        if self._sum_job_timer is not None:
            try:
                self._sum_job_timer.stop()
            except Exception:
                pass
        self._sum_job_timer = None
        self._sum_job_state = None

        if rt_max < rt_min:
            rt_min, rt_max = rt_max, rt_min

        self._sum_job_state = {
            "job_id": job_id,
            "rt_min": float(rt_min),
            "rt_max": float(rt_max),
            "stream": iter(self._reader.iter_spectra_streaming()),
            "mode": None,  # "profile" | "centroid"
            "mz_ref": None,
            "accum": None,
            "bins": {},
            "bin_width": 0.01,
            "n_total": 0,
            "n_in_range": 0,
        }

        timer = QTimer(self)
        timer.setSingleShot(True)
        self._sum_job_timer = timer
        timer.timeout.connect(self._sum_job_step)
        timer.start(0)

    def _sum_job_step(self) -> None:
        st = self._sum_job_state
        if st is None or self._reader is None:
            return
        if st["job_id"] != self._sum_job_id:
            return

        rt_min = float(st["rt_min"])
        rt_max = float(st["rt_max"])
        stream = st["stream"]

        chunk = 25
        processed = 0
        while processed < chunk:
            try:
                spec = next(stream)
            except StopIteration:
                break
            processed += 1
            st["n_total"] = int(st["n_total"]) + 1

            try:
                lvl = int(getattr(spec, "ms_level", 0) or 0)
            except Exception:
                lvl = 0
            if lvl != 1:
                continue

            try:
                rt_min_val = spec.scan_time_in_minutes()
                rt_s = float(rt_min_val) * 60.0 if rt_min_val is not None else float("nan")
            except Exception:
                rt_s = float("nan")
            if not np.isfinite(rt_s) or rt_s < rt_min or rt_s > rt_max:
                continue

            st["n_in_range"] = int(st["n_in_range"]) + 1

            try:
                mz = np.asarray(spec.mz, dtype=float)
                inten = np.asarray(spec.i, dtype=float)
            except Exception:
                mz = np.asarray([], dtype=float)
                inten = np.asarray([], dtype=float)
            if mz.size == 0 or inten.size == 0:
                continue

            if st["mode"] is None:
                st["mode"] = "profile" if _is_profile_spectrum(mz, inten) else "centroid"
                if st["mode"] == "profile":
                    st["mz_ref"] = mz
                    st["accum"] = np.zeros(mz.size, dtype=float)

            if st["mode"] == "profile":
                mz_ref = st["mz_ref"]
                accum = st["accum"]
                if mz_ref is None or accum is None:
                    continue
                accum += np.interp(mz_ref, mz, inten, left=0.0, right=0.0)
            else:
                bw = float(st["bin_width"])
                if bw <= 0:
                    bw = 0.01
                binned = np.round(mz / bw) * bw
                bins: dict[float, float] = st["bins"]
                for m, i in zip(binned, inten):
                    bins[float(m)] = float(bins.get(float(m), 0.0) + float(i))

        # Stream exhausted: finalize once.
        if processed < chunk:
            mode = st["mode"]
            if mode == "profile":
                mz_ref = st["mz_ref"]
                accum = st["accum"]
                if mz_ref is None or accum is None:
                    return
                self._set_spectrum_data(np.asarray(mz_ref, dtype=float), np.asarray(accum, dtype=float), is_profile=True)
            elif mode == "centroid":
                bins = st["bins"]
                if not bins:
                    return
                mz_out = np.asarray(sorted(bins.keys()), dtype=float)
                i_out = np.asarray([bins[m] for m in mz_out], dtype=float)
                self._set_spectrum_data(mz_out, i_out, is_profile=False)
            # No scans found in range: leave spectrum as-is.
            self._sum_job_state = None
            return

        if self._sum_job_timer is not None:
            self._sum_job_timer.start(0)

    def traces(self) -> list[tuple[str, str, bool]]:
        """
        Returns a list of (trace_id, label, visible) for the control panel.
        Includes TIC and saved XICs.
        """
        out: list[tuple[str, str, bool]] = [("tic", "TIC", self._tic_curve.isVisible())]
        for tid, t in self._xic_traces.items():
            out.append((tid, str(t["label"]), bool(t.get("visible", t["curve"].isVisible()))))
        return out

    def set_trace_visible(self, trace_id: str, visible: bool) -> None:
        if trace_id == "tic":
            self._tic_curve.setVisible(bool(visible))
            return
        t = self._xic_traces.get(trace_id)
        if t is None:
            return
        t["visible"] = bool(visible)
        t["curve"].setVisible(bool(visible))
        self._set_xic_marker_visible(t.get("markers"), trace_visible=bool(visible))

    def remove_trace(self, trace_id: str) -> None:
        if trace_id in ("tic",):
            return
        t = self._xic_traces.pop(trace_id, None)
        if t is None:
            return
        try:
            self._tic_plot.removeItem(t["curve"])
        except Exception:
            pass
        try:
            mk = t.get("markers")
            if mk is not None:
                self._tic_plot.removeItem(mk)
        except Exception:
            pass
        self._remove_xic_peak_markers_for(trace_id)
        self.tracesChanged.emit()

    def add_xic_from_current_selection(self) -> str | None:
        """
        Create a new XIC from the current m/z target (ppm window) or m/z range selection.
        """
        if self._index is None or self._reader is None:
            return None
        self._cancel_preview_xic_job()
        mz_min: float | None = None
        mz_max: float | None = None
        label: str | None = None
        if self._state.mz_range is not None:
            mz_min, mz_max = map(float, self._state.mz_range)
            label = f"XIC {mz_min:.4f}–{mz_max:.4f}"
        elif self._state.mz_target is not None:
            tol = MzTolerance(mode="ppm", value=float(self._state.tolerance_ppm))
            mz_min, mz_max = map(float, tol.window(float(self._state.mz_target)))
            label = f"XIC {float(self._state.mz_target):.4f} ± {float(self._state.tolerance_ppm):g} ppm"
        else:
            return None

        color = self._xic_color_cycle[self._xic_color_idx % len(self._xic_color_cycle)]
        self._xic_color_idx += 1
        tid = f"xic{self._xic_next_id}"
        self._xic_next_id += 1
        curve = self._tic_plot.plot([], [], **self._xic_line_plot_kw(color))
        markers = self._tic_plot.plot([], [], **self._xic_marker_plot_kw(color))
        curve.hide()
        markers.hide()
        self._xic_traces[tid] = {
            "label": label,
            "mz_min": mz_min,
            "mz_max": mz_max,
            "curve": curve,
            "markers": markers,
            "color": color,
            "visible": True,
        }

        # Kick off computation for this trace.
        self._xic_job_id += 1
        self._start_xic_job_range(
            job_id=self._xic_job_id,
            trace_id=tid,
            curve=curve,
            mz_min=float(mz_min),
            mz_max=float(mz_max),
        )
        self.tracesChanged.emit()
        return tid

    def _clear_saved_xics(self) -> None:
        for tid in list(self._xic_traces.keys()):
            self.remove_trace(tid)

    def trace_color(self, trace_id: str) -> tuple[int, int, int] | None:
        if trace_id == "tic":
            return (30, 120, 255)
        t = self._xic_traces.get(trace_id)
        if t is None:
            return None
        return tuple(t.get("color")) if "color" in t else None

    def _show_scan_spectrum(self, scan_id: str) -> None:
        if self._reader is None:
            return
        spec = self._reader.get_spectrum(scan_id)
        is_profile = _is_profile_spectrum(spec.mz, spec.intensity)
        self._set_spectrum_data(spec.mz, spec.intensity, is_profile=is_profile)

    def _set_current_ms1_pos(self, pos: int) -> None:
        if self._index is None:
            return
        if not self._index.ms1_scan_ids:
            return
        pos = int(max(0, min(pos, len(self._index.ms1_scan_ids) - 1)))
        self._current_ms1_pos = pos
        scan_id = self._index.ms1_scan_ids[pos]
        self._show_scan_spectrum(scan_id)

        if self._index.ms1_rt_seconds.size:
            rt = float(self._index.ms1_rt_seconds[pos])
            if np.isfinite(rt):
                self._tic_cursor.setValue(rt)
                self._tic_cursor.show()

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt naming convention)
        if self._index is None or self._current_ms1_pos is None:
            return super().keyPressEvent(event)

        key = event.key()
        if key == Qt.Key_Right:
            self._set_current_ms1_pos(self._current_ms1_pos + 1)
            event.accept()
            return
        if key == Qt.Key_Left:
            self._set_current_ms1_pos(self._current_ms1_pos - 1)
            event.accept()
            return

        return super().keyPressEvent(event)

    def _set_spectrum_data(self, mz: np.ndarray, intensity: np.ndarray, *, is_profile: bool) -> None:
        mz = np.asarray(mz, dtype=float)
        intensity = np.asarray(intensity, dtype=float)
        self._current_spec_mz = mz
        self._current_spec_intensity = intensity

        # Clamp m/z panning/zooming to actual data extent.
        if mz.size:
            mz_lo = float(np.nanmin(mz))
            mz_hi = float(np.nanmax(mz))
            if np.isfinite(mz_lo) and np.isfinite(mz_hi) and mz_hi > mz_lo:
                self._spectrum_plot.getPlotItem().vb.setLimits(xMin=mz_lo, xMax=mz_hi, yMin=0)

        if is_profile:
            self._spectrum_sticks.hide()
            self._spectrum_line.setData(mz, intensity)
            self._spectrum_line.show()
        else:
            self._spectrum_line.hide()
            x, y = _sticks_xy(mz, intensity)
            self._spectrum_sticks.setData(x, y)
            self._spectrum_sticks.show()
        self._autoscale_spectrum_y()
        self._update_peak_annotations()

    def _on_spectrum_xrange_changed(self) -> None:
        # When zooming/panning on m/z, auto-scale Y so the max in view hits the top.
        self._autoscale_spectrum_y()
        # Debounce label updates during active zooming/panning.
        if self._label_update_timer is None:
            self._label_update_timer = QTimer(self)
            self._label_update_timer.setSingleShot(True)
            self._label_update_timer.timeout.connect(self._update_peak_annotations)
        self._label_update_timer.start(75)

    def _autoscale_spectrum_y(self) -> None:
        mz = self._current_spec_mz
        inten = self._current_spec_intensity
        if mz is None or inten is None or mz.size == 0 or inten.size == 0:
            return
        vb = self._spectrum_plot.getPlotItem().vb
        (x0, x1), _ = vb.viewRange()
        lo = float(min(x0, x1))
        hi = float(max(x0, x1))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return

        # m/z is typically sorted; use searchsorted for O(log n) slicing.
        left = int(np.searchsorted(mz, lo, side="left"))
        right = int(np.searchsorted(mz, hi, side="right"))
        if right <= left:
            y_max = float(np.nanmax(inten)) if inten.size else 0.0
        else:
            window = inten[left:right]
            y_max = float(np.nanmax(window)) if window.size else 0.0

        if not np.isfinite(y_max) or y_max <= 0:
            y_max = 1.0

        # Keep baseline at 0 and give headroom for labels/high peaks.
        vb.setYRange(0.0, 1.5 * y_max, padding=0.0)

    def _clear_peak_annotations(self) -> None:
        for item in self._peak_labels:
            try:
                self._spectrum_plot.removeItem(item)
            except Exception:
                pass
        self._peak_labels = []

    def _update_peak_annotations(self) -> None:
        """
        Annotate major peaks without overlapping labels.

        Strategy:
        - Consider only peaks within the visible m/z range
        - Sort by intensity descending
        - Keep peaks that are not "too close" in m/z (relative threshold)
        - Skip labels that would overlap in screen space
        """
        t0 = time.perf_counter()
        mz = self._current_spec_mz
        inten = self._current_spec_intensity
        if mz is None or inten is None or mz.size == 0 or inten.size == 0:
            self._clear_peak_annotations()
            return

        vb = self._spectrum_plot.getPlotItem().vb
        (x0, x1), _ = vb.viewRange()
        lo = float(min(x0, x1))
        hi = float(max(x0, x1))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            self._clear_peak_annotations()
            return

        left = int(np.searchsorted(mz, lo, side="left"))
        right = int(np.searchsorted(mz, hi, side="right"))
        if right <= left:
            self._clear_peak_annotations()
            return

        mz_w = mz[left:right]
        i_w = inten[left:right]
        if mz_w.size == 0:
            self._clear_peak_annotations()
            return

        # Candidate indices sorted by intensity (desc).
        # Bound work per update: only consider top-K intensities in view.
        top_k = 800
        if i_w.size > top_k:
            idxs = np.argpartition(i_w, -top_k)[-top_k:]
            order = idxs[np.argsort(i_w[idxs])[::-1]]
        else:
            order = np.argsort(i_w)[::-1]
        max_labels = 12
        # Minimum separation between labels as a fraction of the visible m/z axis range.
        mz_min_sep = 0.05 * (hi - lo)

        self._clear_peak_annotations()
        kept_mz: list[float] = []
        kept_rects: list = []
        n_candidates = int(order.size)
        n_rect_checks = 0
        n_rect_overlaps = 0
        n_close_skips = 0
        n_attempts = 0

        for idx in order:
            if len(self._peak_labels) >= max_labels:
                break
            n_attempts += 1
            if n_attempts >= top_k:
                break
            m = float(mz_w[int(idx)])
            y = float(i_w[int(idx)])
            if not (np.isfinite(m) and np.isfinite(y)) or y <= 0:
                continue

            # Skip peaks too close in m/z to already-kept peaks.
            too_close = False
            for km in kept_mz:
                if abs(m - km) < mz_min_sep:
                    too_close = True
                    break
            if too_close:
                n_close_skips += 1
                continue

            # Unrotated label: center on peak tip, then nudge upward.
            label = pg.TextItem(text=f"{m:.4f}", anchor=(0.5, 0.5), color=(220, 220, 220))
            # Small y offset so the label sits above the peak tip.
            _, (_, y_hi) = vb.viewRange()
            y_pad = 0.02 * float(y_hi) if np.isfinite(y_hi) and y_hi > 0 else 0.0
            label.setPos(m, y + y_pad)
            self._spectrum_plot.addItem(label)

            try:
                rect = label.sceneBoundingRect()
            except Exception:
                rect = None

            overlaps = False
            if rect is not None:
                for r in kept_rects:
                    try:
                        n_rect_checks += 1
                        if rect.intersects(r):
                            overlaps = True
                            n_rect_overlaps += 1
                            break
                    except Exception:
                        continue

            if overlaps:
                try:
                    self._spectrum_plot.removeItem(label)
                except Exception:
                    pass
                continue

            self._peak_labels.append(label)
            kept_mz.append(m)
            if rect is not None:
                kept_rects.append(rect)

        _ = t0, n_candidates, n_rect_checks, n_rect_overlaps, n_close_skips

    def _on_mz_region_changed(self) -> None:
        if self._index is None or self._reader is None:
            return
        mz_min, mz_max = self._mz_region.getRegion()
        if not (np.isfinite(mz_min) and np.isfinite(mz_max)) or mz_min == mz_max:
            return
        self._lcms_mz_min_edit.setText(f"{float(mz_min):.6f}")
        self._lcms_mz_max_edit.setText(f"{float(mz_max):.6f}")
        with QSignalBlocker(self._lcms_mz_mode_combo):
            self._lcms_mz_mode_combo.setCurrentIndex(1)
        self._sync_lcms_mz_mode_widgets()
        self._state = replace(
            self._state,
            mz_mode="range",
            mz_target=None,
            mz_range=(float(mz_min), float(mz_max)),
        )
        self.add_xic_from_current_selection()

    def eventFilter(self, obj, event):  # noqa: N802 (Qt naming convention)
        et = event.type()
        if et not in (
            QEvent.GraphicsSceneMousePress,
            QEvent.GraphicsSceneMouseMove,
            QEvent.GraphicsSceneMouseRelease,
        ):
            return super().eventFilter(obj, event)

        if self._index is None or self._reader is None:
            return super().eventFilter(obj, event)

        # Only right button selects ranges (left drag pans/zooms normally).
        if hasattr(event, "button") and et == QEvent.GraphicsSceneMousePress:
            if event.button() != Qt.RightButton:
                return super().eventFilter(obj, event)

        is_tic_scene = obj is self._tic_plot.scene()
        is_spec_scene = obj is self._spectrum_plot.scene()
        if not (is_tic_scene or is_spec_scene):
            return super().eventFilter(obj, event)

        if et == QEvent.GraphicsSceneMousePress:
            if is_tic_scene:
                if not self._tic_plot.sceneBoundingRect().contains(event.scenePos()):
                    return super().eventFilter(obj, event)
                vb = self._tic_plot.getPlotItem().vb
                start = float(vb.mapSceneToView(event.scenePos()).x())
                self._rt_drag_active = True
                self._drag_plot = "tic"
            else:
                if not self._spectrum_plot.sceneBoundingRect().contains(event.scenePos()):
                    return super().eventFilter(obj, event)
                vb = self._spectrum_plot.getPlotItem().vb
                start = float(vb.mapSceneToView(event.scenePos()).x())
                self._mz_drag_active = True
                self._drag_plot = "spectrum"

            self._drag_start_scene = event.scenePos()
            self._drag_start_value = start
            self._drag_last_value = start
            return False

        if et == QEvent.GraphicsSceneMouseMove:
            if self._drag_plot is None:
                return super().eventFilter(obj, event)

            # Update current value in plot coordinates.
            if self._drag_plot == "tic" and self._rt_drag_active:
                vb = self._tic_plot.getPlotItem().vb
                cur = float(vb.mapSceneToView(event.scenePos()).x())
                self._drag_last_value = cur
                lo = float(min(self._drag_start_value, cur))
                hi = float(max(self._drag_start_value, cur))
                # Avoid expensive downstream work while dragging.
                with QSignalBlocker(self._tic_region):
                    self._tic_region.setRegion((lo, hi))
                self._tic_region.show()
                return True  # consume right-drag selection

            if self._drag_plot == "spectrum" and self._mz_drag_active:
                vb = self._spectrum_plot.getPlotItem().vb
                cur = float(vb.mapSceneToView(event.scenePos()).x())
                self._drag_last_value = cur
                lo = float(min(self._drag_start_value, cur))
                hi = float(max(self._drag_start_value, cur))
                with QSignalBlocker(self._mz_region):
                    self._mz_region.setRegion((lo, hi))
                self._mz_region.show()
                return True  # consume right-drag selection

            return super().eventFilter(obj, event)

        # Release: decide whether it was a click (short drag) or a range selection.
        if et == QEvent.GraphicsSceneMouseRelease:
            drag_plot = self._drag_plot
            start_scene = self._drag_start_scene
            self._drag_plot = None
            self._drag_start_scene = None
            start_val = self._drag_start_value
            last_val = self._drag_last_value
            self._drag_start_value = None
            self._drag_last_value = None
            self._rt_drag_active = False
            self._mz_drag_active = False

            try:
                dist = (event.scenePos() - start_scene).manhattanLength() if start_scene is not None else 9999
            except Exception:
                dist = 9999

            is_click = dist < 6  # pixels
            if drag_plot == "tic":
                if is_click:
                    return super().eventFilter(obj, event)
                # Commit final region and do heavy work once.
                if start_val is not None and last_val is not None:
                    lo = float(min(start_val, last_val))
                    hi = float(max(start_val, last_val))
                    self._tic_region.setRegion((lo, hi))
                    self._tic_region.show()
                    self._on_tic_region_changed()
                return True

            if drag_plot == "spectrum":
                if is_click:
                    return super().eventFilter(obj, event)
                # Commit range selection to XIC.
                if start_val is not None and last_val is not None:
                    lo = float(min(start_val, last_val))
                    hi = float(max(start_val, last_val))
                    self._mz_region.setRegion((lo, hi))
                    self._mz_region.show()
                    self._lcms_mz_min_edit.setText(f"{lo:.6f}")
                    self._lcms_mz_max_edit.setText(f"{hi:.6f}")
                    with QSignalBlocker(self._lcms_mz_mode_combo):
                        self._lcms_mz_mode_combo.setCurrentIndex(1)
                    self._sync_lcms_mz_mode_widgets()
                    self._state = replace(
                        self._state,
                        mz_mode="range",
                        mz_target=None,
                        mz_range=(lo, hi),
                    )
                    self.add_xic_from_current_selection()
                return True

        return super().eventFilter(obj, event)

    def _start_heatmap_job_from_ui(self) -> None:
        if self._index is None or self._reader is None:
            return
        try:
            rt_bin_s = float(self._rt_bin_edit.text().strip())
            mz_bin = float(self._mz_bin_edit.text().strip())
        except Exception:
            return
        if not (np.isfinite(rt_bin_s) and np.isfinite(mz_bin)) or rt_bin_s <= 0 or mz_bin <= 0:
            return

        rt = self._index.ms1_rt_seconds
        if rt.size == 0:
            return
        rt_min = float(np.nanmin(rt))
        rt_max = float(np.nanmax(rt))
        if not (np.isfinite(rt_min) and np.isfinite(rt_max)) or rt_max <= rt_min:
            return

        self._start_heatmap_job(rt_min=rt_min, rt_max=rt_max, rt_bin_s=rt_bin_s, mz_bin=mz_bin)

    def _append_proc_queue(self, text: str) -> None:
        try:
            self._proc_queue.addItem(str(text))
            self._proc_queue.scrollToBottom()
        except Exception:
            pass

    def _start_feature_job_auc_collection(self) -> None:
        """Record every candidate peak integrated area before RT-width filters (same units as Feature.area)."""
        self._feat_params = replace(self._feat_params, auc_distribution_sink=[])

    def _save_feature_candidate_auc_csv(self, areas: list[float]) -> str | None:
        """Write one-column CSV of candidate areas for offline histograms. Returns path or None."""
        if not areas:
            return None
        try:
            base = getattr(self._reader, "_path", None) if self._reader is not None else None
            if base:
                p = Path(str(base))
                out_path = p.parent / f"{p.stem}_feature_candidate_auc.csv"
            else:
                out_path = Path.cwd() / f"feature_candidate_auc_{int(self._feat_job_id)}.csv"
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["area"])
                for a in areas:
                    w.writerow([float(a)])
            return str(out_path.resolve())
        except Exception:
            return None

    def _append_proc_queue_item(self, text: str):
        try:
            from PySide6.QtWidgets import QListWidgetItem

            item = QListWidgetItem(str(text))
            self._proc_queue.addItem(item)
            self._proc_queue.scrollToBottom()
            return item
        except Exception:
            return None

    def _sync_processing_params_from_ui(self) -> None:
        # XIC RT Gaussian smooth (feature detection)
        try:
            rb = int(float(self._heatmap_roll_bins_edit.text().strip() or "1"))
        except Exception:
            rb = 1
        self._heatmap_roll_bins = int(max(rb, 1))

        # Heatmap sum-spectrum prefilter (S/N)
        try:
            snr = float(getattr(self, "_feat_prefilter_snr_edit", None).text().strip() or "3")
        except Exception:
            snr = 3.0
        if not np.isfinite(float(snr)) or float(snr) < 0:
            snr = 0.0
        self._feat_prefilter_snr = float(snr)  # type: ignore[attr-defined]

        # Feature detection parameters
        try:
            w_tp = getattr(self, "_feat_area_top_pct_edit", None)
            top_pct = float(w_tp.text().strip() or "0") if w_tp is not None else 0.0
        except Exception:
            top_pct = 0.0
        if not np.isfinite(float(top_pct)) or float(top_pct) <= 0 or float(top_pct) > 100:
            top_pct_v = None
        else:
            top_pct_v = float(top_pct)
        try:
            min_w = float(self._feat_min_rt_width_edit.text().strip() or "0")
        except Exception:
            min_w = 0.0
        try:
            max_w = float(self._feat_max_rt_width_edit.text().strip() or "0")
        except Exception:
            max_w = 0.0
        try:
            clip_pct = float(self._feat_apex_clip_edit.text().strip() or "10")
        except Exception:
            clip_pct = 10.0
        mz_min = self._feat_mz_min_edit.text().strip()
        mz_max = self._feat_mz_max_edit.text().strip()
        rt_lim_min = self._feat_rt_min_edit.text().strip()
        rt_lim_max = self._feat_rt_max_edit.text().strip()
        try:
            mz_min_v = float(mz_min) if mz_min else None
        except Exception:
            mz_min_v = None
        try:
            mz_max_v = float(mz_max) if mz_max else None
        except Exception:
            mz_max_v = None
        try:
            rt_min_v = float(rt_lim_min) if rt_lim_min else None
        except Exception:
            rt_min_v = None
        try:
            rt_max_v = float(rt_lim_max) if rt_lim_max else None
        except Exception:
            rt_max_v = None
        min_snr_v = float(snr) if float(snr) > 0 else None
        self._feat_params = FeatureDetectParams(
            min_rt_width_s=float(max(min_w, 0.0)),
            max_rt_width_s=float(max(max_w, 0.0)),
            smooth_rt_bins=int(max(self._heatmap_roll_bins, 1)),
            mz_smooth_3bin=bool(self._feat_mz_smooth_chk.isChecked()),
            mz_min=mz_min_v,
            mz_max=mz_max_v,
            rt_min=rt_min_v,
            rt_max=rt_max_v,
            apex_clip_percent=float(max(clip_pct, 0.1)),
            xic_peak=self._xic_peak_params_from_ui(),
            area_keep_top_percent=top_pct_v,
            min_snr=min_snr_v,
        )

        # Feature deisotoping (post-processing)
        try:
            self._feat_deisotope_enabled = bool(self._feat_deisotope_chk.isChecked())  # type: ignore[attr-defined]
        except Exception:
            self._feat_deisotope_enabled = False  # type: ignore[attr-defined]
        try:
            self._feat_deisotope_heatmap = bool(self._feat_deisotope_heatmap_chk.isChecked())  # type: ignore[attr-defined]
        except Exception:
            self._feat_deisotope_heatmap = False  # type: ignore[attr-defined]
        try:
            mc = int(float(self._feat_deiso_max_charge_edit.text().strip() or "4"))  # type: ignore[attr-defined]
        except Exception:
            mc = 4
        try:
            mi = int(float(self._feat_deiso_max_isotopes_edit.text().strip() or "6"))  # type: ignore[attr-defined]
        except Exception:
            mi = 6
        self._feat_deiso_max_charge = int(max(mc, 1))  # type: ignore[attr-defined]
        self._feat_deiso_max_isotopes = int(max(mi, 1))  # type: ignore[attr-defined]

    def _maybe_deisotope_features(self, feats: list) -> list:
        """
        Optionally collapse isotopic feature series onto monoisotopic bins.
        Uses the last computed heatmap's mz0/mz_bin for bin indexing.
        """
        try:
            enabled = bool(getattr(self, "_feat_deisotope_enabled", False))
        except Exception:
            enabled = False
        if not enabled:
            return feats
        st = self._last_heatmap
        if st is None:
            return feats
        try:
            mz0 = float(st["mz0"])
            mz_bin = float(st["mz_bin"])
        except Exception:
            return feats
        try:
            max_charge = int(getattr(self, "_feat_deiso_max_charge", 4))
        except Exception:
            max_charge = 4
        try:
            max_isotopes = int(getattr(self, "_feat_deiso_max_isotopes", 6))
        except Exception:
            max_isotopes = 6
        try:
            out, stats = deisotope_features(
                list(feats),
                mz0=mz0,
                mz_bin=mz_bin,
                max_charge=int(max_charge),
                max_isotopes=int(max_isotopes),
                require_rt_overlap=True,
                rt_merge="union",
                bin_tolerance_bins=0.5,
            )
        except Exception:
            return feats
        # Avoid spam during incremental updates: only log once per feature-detection run.
        try:
            should_log = int(stats.collapsed_features) > 0
            cur_job = int(getattr(self, "_feat_job_id", 0))
            last_logged = int(getattr(self, "_feat_deiso_logged_job_id", -1))
            if should_log and cur_job != last_logged:
                self._append_proc_queue(
                    f"Feature deisotoping: {stats.input_features} → {stats.output_features} (z≤{stats.max_charge}, max_iso={stats.max_isotopes})"
                )
                self._feat_deiso_logged_job_id = cur_job  # type: ignore[attr-defined]
        except Exception:
            pass
        return out

    def _maybe_apply_deisotope_heatmap_display(self, feats: list) -> None:
        """
        Display-only: shift/sum isotope rows into monoisotopic rows and zero isotope rows.
        Uses feature-level deisotoping decisions implicitly by re-running the same logic
        on the current feature list, then applying shifts within each merged RT window.
        """
        try:
            enabled = bool(getattr(self, "_feat_deisotope_enabled", False)) and bool(
                getattr(self, "_feat_deisotope_heatmap", False)
            )
        except Exception:
            enabled = False
        if not enabled:
            return
        st = self._last_heatmap
        if st is None:
            return
        try:
            render_img = np.asarray(st.get("img_rt_rolled", st.get("img")), dtype=np.float32)
            raw_img = np.asarray(st.get("img"), dtype=np.float32)
        except Exception:
            return
        if render_img.ndim != 2 or raw_img.ndim != 2:
            return
        try:
            mz0 = float(st["mz0"])
            mz_bin = float(st["mz_bin"])
            rt0 = float(st["rt_min"])
            rt_bin_s = float(st["rt_bin_s"])
        except Exception:
            return

        # Build a fresh working copy (don't mutate stored images in-place).
        img = render_img.copy()
        n_mz, n_rt = map(int, img.shape)
        if n_mz <= 0 or n_rt <= 0:
            return

        # We re-run deisotoping to discover which features collapse. Since the algorithm
        # is deterministic (lowest-m/z mono), we can reconstruct shifts from features.
        try:
            max_charge = int(getattr(self, "_feat_deiso_max_charge", 4))
        except Exception:
            max_charge = 4
        try:
            max_isotopes = int(getattr(self, "_feat_deiso_max_isotopes", 6))
        except Exception:
            max_isotopes = 6

        feats_in = list(feats)
        feats_out, _ = deisotope_features(
            feats_in,
            mz0=mz0,
            mz_bin=mz_bin,
            max_charge=int(max_charge),
            max_isotopes=int(max_isotopes),
            require_rt_overlap=True,
            rt_merge="union",
            bin_tolerance_bins=0.5,
        )
        # If nothing collapses, nothing to do.
        if len(feats_out) >= len(feats_in):
            return

        # Map features by (mz_min,mz_max,rt_min,rt_max) to find mono for each original.
        # Because output keeps mono mz bin, we can infer shifts by matching overlap.
        # We'll instead do a direct forward search using bin indices from features:
        c13 = 1.003355

        def mz_bin_idx(mz_center: float) -> int:
            return int(np.floor(((float(mz_center) - float(mz0)) / float(mz_bin)) + 0.5))

        # Create sorted candidates by mono bin index ascending.
        idxs = list(range(len(feats_in)))
        idxs.sort(key=lambda i: (mz_bin_idx(float(feats_in[i].mz)), float(feats_in[i].rt_min)))
        consumed = set()

        for i0 in idxs:
            if i0 in consumed:
                continue
            f0 = feats_in[i0]
            b0 = mz_bin_idx(float(f0.mz))
            # Determine best chain for this mono candidate.
            best_chain = [i0]
            best_sum_area = float(f0.area)
            best_step_bins_f = None
            best_z = 1
            for z in range(1, int(max_charge) + 1):
                dm = c13 / float(z)
                step_bins_f = dm / float(mz_bin)
                chain = [i0]
                sum_area = float(f0.area)
                for k in range(1, int(max_isotopes) + 1):
                    exp_bin_f = float(b0) + float(k) * step_bins_f
                    b_exp = int(np.floor(exp_bin_f + 0.5))
                    if abs(float(b_exp) - exp_bin_f) > 0.5:
                        break
                    # find candidate in this bin that overlaps in RT and not consumed
                    best_cand = None
                    best_key = None
                    for j, fj in enumerate(feats_in):
                        if j in consumed or j in chain:
                            continue
                        if mz_bin_idx(float(fj.mz)) != b_exp:
                            continue
                        if min(float(f0.rt_max), float(fj.rt_max)) <= max(float(f0.rt_min), float(fj.rt_min)):
                            continue
                        key = (float(fj.area), float(fj.max_intensity))
                        if best_key is None or key > best_key:
                            best_key = key
                            best_cand = j
                    if best_cand is None:
                        break
                    chain.append(int(best_cand))
                    sum_area += float(feats_in[int(best_cand)].area)
                if len(chain) > len(best_chain) or (len(chain) == len(best_chain) and sum_area > best_sum_area):
                    best_chain = chain
                    best_sum_area = float(sum_area)
                    best_step_bins_f = float(step_bins_f)
                    best_z = int(z)
            if len(best_chain) <= 1:
                consumed.add(i0)
                continue

            # RT union for applying the shift to the heatmap
            rt_lo = min(float(feats_in[ii].rt_min) for ii in best_chain)
            rt_hi = max(float(feats_in[ii].rt_max) for ii in best_chain)
            j0 = int(max(0, np.floor((rt_lo - rt0) / rt_bin_s)))
            j1 = int(min(n_rt, np.ceil((rt_hi - rt0) / rt_bin_s)))
            if j1 <= j0:
                j0, j1 = 0, n_rt

            # Shift+sum each isotope bin into mono bin and zero it (display-only).
            mono_bin = int(b0)
            for ii in best_chain[1:]:
                iso_bin = mz_bin_idx(float(feats_in[ii].mz))
                if 0 <= mono_bin < n_mz and 0 <= iso_bin < n_mz and iso_bin != mono_bin:
                    img[mono_bin, j0:j1] += img[iso_bin, j0:j1]
                    img[iso_bin, j0:j1] = 0.0
            for ii in best_chain:
                consumed.add(int(ii))
            _ = best_z, best_step_bins_f

        # Re-render the heatmap image (display only).
        try:
            self._update_heatmap_display()
            try:
                if isinstance(self._last_heatmap, dict):
                    self._last_heatmap["img_deiso_display"] = img
            except Exception:
                pass
        except Exception:
            return

    def _update_features_only_heatmap(self, feats: list) -> None:
        """
        Build a fresh heatmap image containing only the (deisotoped) feature boxes.
        Uses the current display heatmap as the intensity source.
        """
        st = self._last_heatmap
        if st is None:
            return
        try:
            enabled = bool(getattr(self, "_feat_deisotope_heatmap", False))
        except Exception:
            enabled = False
        if not enabled:
            try:
                self._heatmap_feat_plot.hide()
            except Exception:
                pass
            return

        base = None
        try:
            base = st.get("img_deiso_display", st.get("img_rt_rolled", st.get("img")))
        except Exception:
            base = None
        if base is None:
            return
        img = np.asarray(base, dtype=np.float32)
        if img.ndim != 2 or img.size == 0:
            return
        n_mz, n_rt = map(int, img.shape)
        out = np.zeros_like(img, dtype=np.float32)
        try:
            mz0 = float(st["mz0"])
            mz_bin = float(st["mz_bin"])
            rt0 = float(st["rt_min"])
            rt_bin_s = float(st["rt_bin_s"])
        except Exception:
            return

        for f in list(feats or []):
            try:
                i = int(np.floor((float(getattr(f, "mz_min")) - mz0) / mz_bin))
                j0 = int(np.floor((float(getattr(f, "rt_min")) - rt0) / rt_bin_s))
                j1 = int(np.ceil((float(getattr(f, "rt_max")) - rt0) / rt_bin_s))
            except Exception:
                continue
            if i < 0 or i >= n_mz:
                continue
            j0 = int(max(0, min(j0, n_rt)))
            j1 = int(max(0, min(j1, n_rt)))
            if j1 <= j0:
                continue
            out[i, j0:j1] = img[i, j0:j1]

        try:
            self._heatmap_feat_img.setImage(self._scale_img_for_display(out), autoLevels=True)
            # Try to reuse the same color scaling / LUT as main heatmap.
            try:
                lut = self._heatmap_img.getLookupTable()
                if lut is not None:
                    self._heatmap_feat_img.setLookupTable(lut)
            except Exception:
                pass
            try:
                self._heatmap_feat_img.setRect(pg.QtCore.QRectF(float(st["rt_min"]), float(st["mz0"]), float(st["rt_max"] - st["rt_min"]), float(st["mz1"] - st["mz0"])))
            except Exception:
                pass
            self._heatmap_feat_plot.show()
        except Exception:
            pass

    def _on_deisotope_heatmap_display_toggled(self) -> None:
        # Refresh features-only view (if enabled and features exist).
        try:
            feats = list(getattr(self, "_features_deisotoped_full", []))
        except Exception:
            feats = []
        self._update_features_only_heatmap(feats)

    def _clear_feature_overlay(self) -> None:
        self._clear_all_feature_highlights()
        self._heatmap_feature_rows = []
        self._features_for_table = []
        self._features_deisotoped_full = []
        try:
            self.featuresChanged.emit()
        except Exception:
            pass
        try:
            if self._heatmap_feature_highlight is not None:
                self._heatmap_plot.removeItem(self._heatmap_feature_highlight)
        except Exception:
            pass
        self._heatmap_feature_highlight = None
        # Feature table moved to dock (MainWindow).

    def _on_export_top_feature_xics_png(self) -> None:
        """Debug: export heatmap-bin XIC PNGs for the top 50 features by area."""
        feats = list(self.features_deisotoped_full())
        if not feats:
            QMessageBox.information(self, "Export XIC PNGs", "No features detected yet.")
            return
        st = self._last_heatmap
        if st is None:
            QMessageBox.warning(
                self,
                "Export XIC PNGs",
                "No heatmap computed yet. Recompute the heatmap first.",
            )
            return
        default_dir = ""
        try:
            base = getattr(self._reader, "_path", None) if self._reader is not None else None
            if base:
                p = Path(str(base))
                default_dir = str(p.parent / f"{p.stem}_feature_xics")
        except Exception:
            default_dir = ""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Choose folder for top 50 XIC PNGs",
            default_dir,
        )
        if not folder:
            return
        try:
            self._sync_processing_params_from_ui()
            mz_smooth = bool(getattr(self._feat_params, "mz_smooth_3bin", False))
            sg_bins = int(max(int(getattr(self._feat_params, "smooth_rt_bins", 1)), 1))
            written = export_top_feature_xic_pngs(
                feats,
                st,
                Path(folder),
                top_n=50,
                mz_smooth_3bin=mz_smooth,
                smooth_rt_bins=sg_bins,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export XIC PNGs", f"Export failed:\n{exc}")
            return
        self._append_proc_queue(
            f"Exported {len(written)} XIC PNG(s) → {folder}"
        )
        QMessageBox.information(
            self,
            "Export XIC PNGs",
            f"Saved {len(written)} PNG file(s) to:\n{folder}",
        )

    def _on_run_feature_detection_prefiltered(self) -> None:
        """
        Feature detection route that prefilters m/z bins using a summed spectrum over the selected RT window.

        The summed spectrum is computed directly from the already-binned heatmap image, so m/z binning matches
        heatmap settings exactly and no mzML reread is required.
        """
        self._sync_processing_params_from_ui()
        self._start_feature_job_auc_collection()
        st = self._last_heatmap
        if st is None:
            self._append_proc_queue("Feature detection (prefilter): no heatmap computed yet")
            return
        img_in = st.get("img_rt_rolled", st.get("img"))
        if img_in is None:
            self._append_proc_queue("Feature detection (prefilter): missing heatmap image")
            return

        # Cancel any in-flight feature detection job.
        self._feat_job_id += 1
        job_id = self._feat_job_id
        if self._feat_job_timer is not None:
            try:
                self._feat_job_timer.stop()
            except Exception:
                pass
        self._feat_job_timer = None
        self._feat_job_state = None

        img = np.asarray(img_in, dtype=np.float32)
        n_mz, n_rt = map(int, img.shape)
        mz0 = float(st["mz0"])
        mz_bin = float(st["mz_bin"])
        rt0 = float(st["rt_min"])
        rt_bin_s = float(st["rt_bin_s"])

        mz_i0, mz_i1, rt_j0, rt_j1 = compute_roi_indices(
            n_mz=n_mz,
            n_rt=n_rt,
            mz0=mz0,
            mz_bin=mz_bin,
            rt0=rt0,
            rt_bin_s=rt_bin_s,
            params=self._feat_params,
        )

        # Build summed spectrum (per heatmap m/z bin) over the selected RT window.
        mz_i0 = int(mz_i0)
        mz_i1 = int(mz_i1)
        rt_j0 = int(rt_j0)
        rt_j1 = int(rt_j1)
        total_bins = int(max(mz_i1 - mz_i0, 0))
        if total_bins <= 0:
            self._append_proc_queue("Feature detection (prefilter): empty m/z ROI")
            return

        try:
            sum_i_full = np.sum(img[:, rt_j0:rt_j1], axis=1, dtype=np.float64).astype(np.float64, copy=False)
        except Exception:
            sum_i_full = np.sum(img[:, rt_j0:rt_j1], axis=1).astype(np.float64, copy=False)
        sum_i = np.asarray(sum_i_full[mz_i0:mz_i1], dtype=np.float64, copy=False)

        # Noise floor: 20th percentile of nonzero bins (robust).
        nz = sum_i[np.isfinite(sum_i) & (sum_i > 0)]
        noise_floor = float(np.percentile(nz, 20.0)) if nz.size else 0.0
        try:
            snr = float(getattr(self, "_feat_prefilter_snr", 3.0))
        except Exception:
            snr = 3.0
        if not np.isfinite(snr) or snr < 0:
            snr = 0.0

        if snr <= 0:
            thr = 0.0
            keep_mask = np.ones_like(sum_i, dtype=bool)
        else:
            thr = float(snr) * float(max(noise_floor, 0.0))
            if thr <= 0:
                keep_mask = sum_i > 0
            else:
                keep_mask = sum_i >= thr

        rel_idx = np.nonzero(keep_mask)[0].astype(np.int64, copy=False)
        mz_bins = (rel_idx + int(mz_i0)).astype(int).tolist()

        self._clear_feature_overlay()
        self._append_proc_queue("Feature detection (prefilter): running…")
        self._append_proc_queue(
            f"Prefilter: mz_bins_in_roi={total_bins}, noise_floor(p20)={noise_floor:.6g}, "
            f"S/N={snr:.6g}, thr={thr:.6g}, bins_with_mz_features={len(mz_bins)}"
        )
        self._active_proc_item = self._append_proc_queue_item(  # type: ignore[attr-defined]
            "Feature detection (prefilter): 0%"
        )

        self._feat_job_state = {
            "job_id": job_id,
            "img": img,
            "mz0": mz0,
            "mz_bin": mz_bin,
            "rt0": rt0,
            "rt_bin_s": rt_bin_s,
            "rt_j0": int(rt_j0),
            "rt_j1": int(rt_j1),
            "mz_i0": int(mz_i0),
            "mz_i1": int(mz_i1),
            "mz_bins": list(mz_bins),
            "k": 0,
            "feats": [],
            "t0": time.perf_counter(),
            "last_ui": 0.0,
        }

        try:
            self._feat_run_prefilter_btn.setEnabled(False)
        except Exception:
            pass

        timer = QTimer(self)
        timer.setSingleShot(True)
        self._feat_job_timer = timer
        timer.timeout.connect(self._feat_job_step)
        timer.start(0)

    def _feat_job_step(self) -> None:
        st = self._feat_job_state
        if st is None:
            return
        if int(st.get("job_id", -1)) != int(self._feat_job_id):
            return

        img: np.ndarray = st["img"]
        mz0 = float(st["mz0"])
        mz_bin = float(st["mz_bin"])
        rt0 = float(st["rt0"])
        rt_bin_s = float(st["rt_bin_s"])
        rt_j0 = int(st["rt_j0"])
        rt_j1 = int(st["rt_j1"])
        mz_i0 = int(st["mz_i0"])
        mz_i1 = int(st["mz_i1"])
        feats: list = st["feats"]

        chunk = 40
        mz_bins = st.get("mz_bins")
        if isinstance(mz_bins, list):
            k = int(st.get("k", 0))
            end_k = int(min(k + chunk, len(mz_bins)))
            work_bins = [int(mz_bins[ii]) for ii in range(k, end_k)]
            st["k"] = int(end_k)
            done = int(end_k)
            total = int(max(len(mz_bins), 1))
        else:
            i = int(st["mz_i"])
            end_i = int(min(i + chunk, mz_i1))
            work_bins = list(range(i, end_i))
            st["mz_i"] = int(end_i)
            done = int(end_i - mz_i0)
            total = int(max(mz_i1 - mz_i0, 1))

        for mz_idx in work_bins:
            xic_row = xic_from_mz_bin(
                img,
                int(mz_idx),
                mz_smooth_3bin=bool(getattr(self._feat_params, "mz_smooth_3bin", False)),
            )
            feats.extend(
                detect_features_xic_row(
                    xic_row,
                    mz_idx=int(mz_idx),
                    mz0=mz0,
                    mz_bin=mz_bin,
                    rt0=rt0,
                    rt_bin_s=rt_bin_s,
                    rt_j0=rt_j0,
                    rt_j1=rt_j1,
                    params=self._feat_params,
                )
            )

        # Periodic UI updates
        try:
            now = time.perf_counter()
            if (now - float(st.get("last_ui", 0.0))) >= 0.2:
                st["last_ui"] = float(now)
                pct = int(100.0 * (done / total))
                item = getattr(self, "_active_proc_item", None)
                if item is not None:
                    prefix = "Feature detection (prefilter)" if isinstance(mz_bins, list) else "Feature detection"
                    item.setText(f"{prefix}: {pct}% ({done}/{total} m/z bins), feats={len(feats)}")
                # Live table updates: show raw partial features (no deisotoping) and
                # do not trim the accumulated list (we need the full list at the end).
                preview = list(feats)
                preview.sort(
                    key=lambda f: (float(getattr(f, "area", 0.0)), float(getattr(f, "max_intensity", 0.0))),
                    reverse=True,
                )
                # Embedded feature table removed; dock refreshes from full list on completion.
        except Exception:
            pass

        # Done?
        if (isinstance(mz_bins, list) and int(st.get("k", 0)) >= len(mz_bins)) or (
            not isinstance(mz_bins, list) and int(st.get("mz_i", 0)) >= int(mz_i1)
        ):
            # Finalize:
            # - run deisotoping once on the *full* untrimmed feature list
            feats_full = list(feats)
            # Same m/z row: remove overlapping duplicate picks (keep higher max intensity).
            try:
                feats_full = dedupe_same_mz_overlapping_rt_features(
                    feats_full,
                    mz0=float(mz0),
                    mz_bin=float(mz_bin),
                    rt_bin_s=float(rt_bin_s),
                )
            except Exception:
                pass
            # If m/z smoothing is enabled, dedupe features that appear in adjacent m/z bins
            # with the same RT profile (a common artifact near bin borders).
            try:
                if bool(getattr(self._feat_params, "mz_smooth_3bin", False)):
                    # Tolerance: allow moderate RT-mean shift across adjacent m/z bins.
                    rt_mean_tol_s = float(max(5.0, 4.0 * float(rt_bin_s)))
                    feats_full = dedupe_adjacent_mz_features(
                        feats_full,
                        mz0=float(mz0),
                        mz_bin=float(mz_bin),
                        rt_mean_tol_s=float(rt_mean_tol_s),
                        min_rt_overlap_frac=0.7,
                        score="max_intensity",
                    )
            except Exception:
                pass
            try:
                tp = getattr(self._feat_params, "area_keep_top_percent", None)
                tp_on = tp is not None and np.isfinite(float(tp)) and float(tp) > 0
                if tp_on:
                    n0 = len(feats_full)
                    feats_full = filter_features_keep_top_percent_by_area(feats_full, float(tp))
                    self._append_proc_queue(
                        f"Area top {float(tp)}%: {n0} → {len(feats_full)} candidates"
                    )
            except Exception:
                pass
            deiso_full = self._maybe_deisotope_features(feats_full)
            try:
                min_snr = getattr(self._feat_params, "min_snr", None)
                if min_snr is not None and float(min_snr) > 0:
                    n0 = len(deiso_full)
                    deiso_full = filter_features_by_min_snr(deiso_full, float(min_snr))
                    if n0 != len(deiso_full):
                        self._append_proc_queue(
                            f"Feature S/N ≥ {float(min_snr):g}: {n0} → {len(deiso_full)} features"
                        )
            except Exception:
                pass
            deiso_full.sort(key=lambda f: (float(f.area), float(f.max_intensity)), reverse=True)
            # Persist full deisotoped feature list (uncapped) for docks / downstream analysis.
            try:
                self._features_deisotoped_full = list(deiso_full)
                self.featuresChanged.emit()
            except Exception:
                self._features_deisotoped_full = list(deiso_full)
            display_feats = deiso_full
            # Heatmap transform should be based on the raw full feature candidates.
            self._maybe_apply_deisotope_heatmap_display(feats_full)
            self._update_features_only_heatmap(display_feats)
            if bool(getattr(self, "_highlight_all_features", False)):
                self._refresh_all_feature_highlights()

            try:
                now = time.perf_counter()
                elapsed = now - float(st.get("t0", now))
                item = getattr(self, "_active_proc_item", None)
                if item is not None:
                    item.setText(f"Feature detection: done ({len(display_feats)} feats, {elapsed:.1f}s)")
                    self._active_proc_item = None
            except Exception:
                pass
            self._append_proc_queue(f"Feature detection: found {len(display_feats)} features")
            try:
                sink = getattr(self._feat_params, "auc_distribution_sink", None)
                auc_path = None
                if isinstance(sink, list) and sink:
                    auc_path = self._save_feature_candidate_auc_csv(sink)
                if auc_path:
                    self._append_proc_queue(
                        f"Candidate peak areas: {len(sink)} values saved → {auc_path}"
                    )
                self._feat_params = replace(self._feat_params, auc_distribution_sink=None)
            except Exception:
                pass
            self._feat_job_state = None
            if self._feat_job_timer is not None:
                try:
                    self._feat_job_timer.stop()
                except Exception:
                    pass
            self._feat_job_timer = None
            try:
                self._feat_run_prefilter_btn.setEnabled(True)
            except Exception:
                pass
            return

        if self._feat_job_timer is not None:
            self._feat_job_timer.start(0)

    # Feature export/detach/selection handlers removed; feature table is now a dock widget (MainWindow).

    def _start_heatmap_job(self, *, rt_min: float, rt_max: float, rt_bin_s: float, mz_bin: float) -> None:
        if self._reader is None:
            return

        self._heatmap_job_id += 1
        job_id = self._heatmap_job_id
        if self._heatmap_job_timer is not None:
            try:
                self._heatmap_job_timer.stop()
            except Exception:
                pass
        self._heatmap_job_timer = None
        self._heatmap_job_state = None

        if rt_max < rt_min:
            rt_min, rt_max = rt_max, rt_min

        n_rt = int(np.ceil((rt_max - rt_min) / rt_bin_s))
        n_rt = max(n_rt, 1)

        self._heatmap_job_state = {
            "job_id": job_id,
            "rt_min": float(rt_min),
            "rt_max": float(rt_max),
            "rt_bin_s": float(rt_bin_s),
            "mz_bin": float(mz_bin),
            "n_rt": int(n_rt),
            "rt_counts": np.zeros(n_rt, dtype=np.int32),
            "stream": iter(self._reader.iter_spectra_streaming()),
            "warmup_scans": 75,
            "warmup": [],  # list[(rt_idx, mz_arr, i_arr)]
            "warmup_seen": 0,
            "mz_min": float("inf"),
            "mz_max": float("-inf"),
            "mz0": None,
            "mz1": None,
            "n_mz": None,
            "img": None,  # np.ndarray (n_mz, n_rt)
            "n_total": 0,
            "n_ms1": 0,
            "n_used": 0,
            "t0": time.perf_counter(),
            "last_progress_update": 0.0,
        }

        timer = QTimer(self)
        timer.setSingleShot(True)
        self._heatmap_job_timer = timer
        timer.timeout.connect(self._heatmap_job_step)
        timer.start(0)

    def _heatmap_job_step(self) -> None:
        st = self._heatmap_job_state
        if st is None or self._reader is None:
            return
        if st["job_id"] != self._heatmap_job_id:
            return

        rt_min = float(st["rt_min"])
        rt_max = float(st["rt_max"])
        rt_bin_s = float(st["rt_bin_s"])
        mz_bin = float(st["mz_bin"])
        n_rt = int(st["n_rt"])
        stream = st["stream"]

        chunk = 25
        processed = 0

        def rt_index(rt_s: float) -> int | None:
            if not np.isfinite(rt_s) or rt_s < rt_min or rt_s > rt_max:
                return None
            idx = int((rt_s - rt_min) // rt_bin_s)
            if idx < 0:
                return None
            if idx >= n_rt:
                idx = n_rt - 1
            return idx

        def bin_into(img: np.ndarray, mz0: float, mz1: float, rt_idx: int, mz: np.ndarray, inten: np.ndarray) -> bool:
            if mz.size == 0 or inten.size == 0:
                return False
            n = int(min(mz.size, inten.size))
            mz = mz[:n]
            inten = inten[:n]
            # Ignore NaNs and outside of bounds.
            ok = np.isfinite(mz) & np.isfinite(inten) & (mz >= mz0) & (mz <= mz1)
            if not np.any(ok):
                return False
            mz_ok = mz[ok]
            inten_ok = inten[ok]
            mz_idx = ((mz_ok - mz0) / mz_bin).astype(np.int64, copy=False)
            n_mz = int(img.shape[0])
            ok2 = (mz_idx >= 0) & (mz_idx < n_mz)
            if not np.any(ok2):
                return False
            np.add.at(img[:, rt_idx], mz_idx[ok2], inten_ok[ok2])
            return True

        while processed < chunk:
            try:
                spec = next(stream)
            except StopIteration:
                break
            processed += 1
            st["n_total"] = int(st["n_total"]) + 1

            try:
                lvl = int(getattr(spec, "ms_level", 0) or 0)
            except Exception:
                lvl = 0
            if lvl != 1:
                continue
            st["n_ms1"] = int(st["n_ms1"]) + 1

            try:
                rt_min_val = spec.scan_time_in_minutes()
                rt_s = float(rt_min_val) * 60.0 if rt_min_val is not None else float("nan")
            except Exception:
                rt_s = float("nan")
            ridx = rt_index(rt_s)
            if ridx is None:
                continue

            try:
                mz = np.asarray(spec.mz, dtype=float)
                inten = np.asarray(spec.i, dtype=float)
            except Exception:
                mz = np.asarray([], dtype=float)
                inten = np.asarray([], dtype=float)
            if mz.size == 0 or inten.size == 0:
                continue

            if st["img"] is None:
                # Warmup phase: estimate global m/z bounds from early MS1 scans.
                st["warmup_seen"] = int(st["warmup_seen"]) + 1
                try:
                    m0 = float(np.nanmin(mz))
                    m1 = float(np.nanmax(mz))
                    if np.isfinite(m0):
                        st["mz_min"] = float(min(float(st["mz_min"]), m0))
                    if np.isfinite(m1):
                        st["mz_max"] = float(max(float(st["mz_max"]), m1))
                except Exception:
                    pass
                st["warmup"].append((int(ridx), mz, inten))
                if int(st["warmup_seen"]) < int(st["warmup_scans"]):
                    continue

                mz_min = float(st["mz_min"])
                mz_max = float(st["mz_max"])
                if not (np.isfinite(mz_min) and np.isfinite(mz_max)) or mz_max <= mz_min:
                    continue

                # Allocate image.
                n_mz = int(np.ceil((mz_max - mz_min) / mz_bin))
                n_mz = max(n_mz, 1)
                st["mz0"] = float(mz_min)
                st["mz1"] = float(mz_max)
                st["n_mz"] = int(n_mz)
                st["img"] = np.zeros((n_mz, n_rt), dtype=np.float32)

                # Backfill warmup scans into allocated grid.
                img = st["img"]
                mz0 = float(st["mz0"])
                mz1 = float(st["mz1"])
                for rt_i, mz_w, i_w in st["warmup"]:
                    if bin_into(
                        img,
                        mz0,
                        mz1,
                        int(rt_i),
                        np.asarray(mz_w, dtype=float),
                        np.asarray(i_w, dtype=float),
                    ):
                        st["rt_counts"][int(rt_i)] = int(st["rt_counts"][int(rt_i)]) + 1
                        st["n_used"] = int(st["n_used"]) + 1
                st["warmup"] = []
                continue

            img = st["img"]
            mz0 = float(st["mz0"])
            mz1 = float(st["mz1"])
            if bin_into(img, mz0, mz1, int(ridx), mz, inten):
                st["rt_counts"][int(ridx)] = int(st["rt_counts"][int(ridx)]) + 1
                st["n_used"] = int(st["n_used"]) + 1

        # Periodic progress update (Queue item text).
        try:
            now = time.perf_counter()
            last_u = float(st.get("last_progress_update", 0.0))
            if (now - last_u) >= 0.25:
                st["last_progress_update"] = float(now)
                n_total = int(st.get("n_total", 0))
                n_ms1 = int(st.get("n_ms1", 0))
                n_used = int(st.get("n_used", 0))
                elapsed = now - float(st.get("t0", now))
                item = getattr(self, "_active_proc_item", None)
                if item is not None:
                    item.setText(f"Running… scans={n_total} MS1={n_ms1} used={n_used} ({elapsed:.1f}s)")
        except Exception:
            pass

        # Stream exhausted: finalize.
        if processed < chunk:
            img = st.get("img")
            if img is None:
                self._heatmap_job_state = None
                return

            mz0 = float(st["mz0"])
            mz1 = float(st["mz1"])
            # Render: rows are m/z (y), columns are RT (x)
            raw_img = average_rt_columns_by_scan_count(
                np.asarray(img, dtype=np.float32),
                st["rt_counts"],
            )
            # Optional RT rolling average (for heatmap visualization + feature detection robustness).
            try:
                roll_bins = int(max(int(getattr(self, "_heatmap_roll_bins", 1)), 1))
            except Exception:
                roll_bins = 1
            render_img = self._rolling_mean_rt(raw_img, roll_bins)
            try:
                fill_gaps = bool(self._heatmap_fill_gaps_chk.isChecked())
            except Exception:
                fill_gaps = False
            if fill_gaps:
                rt_counts = st.get("rt_counts")
                if isinstance(rt_counts, np.ndarray) and rt_counts.size == int(st["n_rt"]):
                    valid = rt_counts > 0
                    if np.any(valid) and not np.all(valid):
                        # Nearest-neighbor fill over RT axis (columns).
                        n = int(valid.size)
                        prev = np.full(n, -1, dtype=np.int32)
                        last = -1
                        for i in range(n):
                            if bool(valid[i]):
                                last = i
                            prev[i] = last

                        nxt = np.full(n, -1, dtype=np.int32)
                        last = -1
                        for i in range(n - 1, -1, -1):
                            if bool(valid[i]):
                                last = i
                            nxt[i] = last

                        nearest = prev.copy()
                        for i in range(n):
                            if bool(valid[i]):
                                continue
                            p = int(prev[i])
                            q = int(nxt[i])
                            if p < 0 and q < 0:
                                continue
                            if p < 0:
                                nearest[i] = q
                            elif q < 0:
                                nearest[i] = p
                            else:
                                nearest[i] = p if (i - p) <= (q - i) else q

                        filled = render_img.copy()
                        empty_idx = np.where(~valid)[0]
                        for j in empty_idx:
                            src = int(nearest[int(j)])
                            if src >= 0:
                                filled[:, int(j)] = render_img[:, src]
                        render_img = filled

            # Persist latest heatmap (raw grid, not gap-filled) for feature detection.
            try:
                self._last_heatmap = {
                    "img": raw_img,
                    "img_rt_rolled": render_img,
                    "rt_roll_bins": int(roll_bins),
                    "rt_min": float(rt_min),
                    "rt_max": float(rt_max),
                    "rt_bin_s": float(rt_bin_s),
                    "mz0": float(mz0),
                    "mz1": float(mz1),
                    "mz_bin": float(mz_bin),
                }
            except Exception:
                self._last_heatmap = None

            # Render with display-only max-downsample for zoomed-out views.
            # Auto-level once on fresh heatmap compute; subsequent pan/zoom preserves user levels.
            try:
                self._update_heatmap_display(auto_levels=True)
            except Exception:
                pass

            self._heatmap_plot.getPlotItem().vb.setLimits(
                xMin=float(rt_min),
                xMax=float(rt_max),
                yMin=float(mz0),
                yMax=float(mz1),
            )
            self._heatmap_plot.setXRange(float(rt_min), float(rt_max), padding=0.02)
            self._heatmap_plot.setYRange(float(mz0), float(mz1), padding=0.02)

            # Mark active queue item as done.
            try:
                item = getattr(self, "_active_proc_item", None)
                if item is not None:
                    now = time.perf_counter()
                    elapsed = now - float(st.get("t0", now))
                    n_total = int(st.get("n_total", 0))
                    n_ms1 = int(st.get("n_ms1", 0))
                    n_used = int(st.get("n_used", 0))
                    item.setText(f"Done. scans={n_total} MS1={n_ms1} used={n_used} ({elapsed:.1f}s)")
                    self._active_proc_item = None
            except Exception:
                pass

            self._heatmap_job_state = None
            return

        if self._heatmap_job_timer is not None:
            self._heatmap_job_timer.start(0)

