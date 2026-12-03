"""Butterfly MS2 spectrum comparison for feature pairs."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout

from glycoshift.gui.plots import _is_profile_spectrum, _sticks_xy
from glycoshift.io.mzml_reader import MzmlReader
from glycoshift.processing.butterfly_peak_match import MATCH_NONE, classify_butterfly_peaks
from glycoshift.processing.feature_pairs import FeaturePair
from glycoshift.processing.merge import sum_scan_id_spectra
from glycoshift.processing.xic import MzTolerance
from glycoshift.processing.ms2_match import PairMs2Status


class ButterflyMs2Dialog(QDialog):
    """Modeless butterfly plot: light MS2 up, heavy MS2 down, shared m/z axis."""

    _instance: "ButterflyMs2Dialog | None" = None

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("MS2 butterfly")
        self.setMinimumSize(720, 480)
        self._reader: MzmlReader | None = None

        layout = QVBoxLayout(self)
        self._title = QLabel("", self)
        self._title.setWordWrap(True)
        self._title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self._title, 0)

        self._plot = pg.PlotWidget(self)
        self._plot.setBackground("w")
        self._plot.showGrid(x=True, y=True, alpha=0.25)
        self._plot.setLabel("bottom", "m/z")
        self._plot.setLabel("left", "Relative intensity")
        pi = self._plot.getPlotItem()
        pi.vb.setLimits(yMin=None, yMax=None)
        self._baseline = pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen((80, 80, 80), width=1))
        self._baseline.setZValue(5)
        pi.addItem(self._baseline)
        self._pen_top_match = pg.mkPen((30, 90, 200), width=1.5)
        self._pen_bot_match = pg.mkPen((220, 110, 30), width=1.5)
        self._pen_unmatch = pg.mkPen((0, 0, 0), width=1.5)
        self._curve_top_match = pi.plot([], [], pen=self._pen_top_match)
        self._curve_top_unmatch = pi.plot([], [], pen=self._pen_unmatch)
        self._curve_bot_match = pi.plot([], [], pen=self._pen_bot_match)
        self._curve_bot_unmatch = pi.plot([], [], pen=self._pen_unmatch)
        layout.addWidget(self._plot, 1)

        self._legend = QLabel(
            "<span style='color:#1e5ac8'>■</span> light matched &nbsp;&nbsp; "
            "<span style='color:#dc6e1e'>■</span> heavy matched &nbsp;&nbsp; "
            "<span style='color:#000'>■</span> unmatched",
            self,
        )
        layout.addWidget(self._legend, 0)

    @classmethod
    def show_pair(
        cls,
        *,
        parent,
        reader: MzmlReader | None,
        pair: FeaturePair,
        status: PairMs2Status,
        mz_tol_da: float = 0.02,
        abundance_ratio_max: float = 3.0,
        shift_da: float = 14.0,
        merge_tolerance: MzTolerance | None = None,
    ) -> None:
        if reader is None or not status.scan_ids_i or not status.scan_ids_j:
            return
        dlg = cls._instance
        if dlg is None:
            dlg = cls(parent)
            cls._instance = dlg
        dlg._reader = reader
        dlg._merge_tolerance = (
            merge_tolerance if merge_tolerance is not None else MzTolerance(mode="da", value=0.05)
        )
        dlg._load_pair(
            pair,
            status,
            mz_tol_da=float(mz_tol_da),
            abundance_ratio_max=float(abundance_ratio_max),
            shift_da=float(shift_da),
        )
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _load_pair(
        self,
        pair: FeaturePair,
        status: PairMs2Status,
        *,
        mz_tol_da: float,
        abundance_ratio_max: float,
        shift_da: float,
    ) -> None:
        assert self._reader is not None
        assert status.scan_ids_i and status.scan_ids_j
        tol = getattr(self, "_merge_tolerance", MzTolerance(mode="da", value=0.05))
        mz_i, int_i = sum_scan_id_spectra(
            self._reader,
            list(status.scan_ids_i),
            merge="greedy",
            tolerance=tol,
        )
        mz_j, int_j = sum_scan_id_spectra(
            self._reader,
            list(status.scan_ids_j),
            merge="greedy",
            tolerance=tol,
        )

        n_i = len(status.scan_ids_i)
        n_j = len(status.scan_ids_j)
        ms2_i = f"{n_i} MS2 summed" if n_i != 1 else f"1 MS2 ({status.scan_ids_i[0]})"
        ms2_j = f"{n_j} MS2 summed" if n_j != 1 else f"1 MS2 ({status.scan_ids_j[0]})"
        self._title.setText(
            f"Δmass {float(pair.delta_mass):.4f} Da &nbsp;|&nbsp; "
            f"light m/z {float(pair.i.mz):.4f} (RT {float(pair.i.rt_mean):.1f}s, {ms2_i}) &nbsp;|&nbsp; "
            f"heavy m/z {float(pair.j.mz):.4f} (RT {float(pair.j.rt_mean):.1f}s, {ms2_j})"
        )

        if (
            mz_i.size
            and mz_j.size
            and not _is_profile_spectrum(mz_i, int_i)
            and not _is_profile_spectrum(mz_j, int_j)
        ):
            cls_i, cls_j = classify_butterfly_peaks(
                mz_i,
                int_i,
                mz_j,
                int_j,
                mz_tol_da=mz_tol_da,
                abundance_ratio_max=abundance_ratio_max,
                shift_da=shift_da,
            )
            x_top_m, y_top_m = self._colored_sticks_xy(mz_i, int_i, cls_i, sign=1.0, matched=True)
            x_top_u, y_top_u = self._colored_sticks_xy(mz_i, int_i, cls_i, sign=1.0, matched=False)
            x_bot_m, y_bot_m = self._colored_sticks_xy(mz_j, int_j, cls_j, sign=-1.0, matched=True)
            x_bot_u, y_bot_u = self._colored_sticks_xy(mz_j, int_j, cls_j, sign=-1.0, matched=False)
        else:
            x_top_m, y_top_m = np.asarray([], dtype=float), np.asarray([], dtype=float)
            x_top_u, y_top_u = self._spectrum_xy(mz_i, int_i, sign=1.0)
            x_bot_m, y_bot_m = np.asarray([], dtype=float), np.asarray([], dtype=float)
            x_bot_u, y_bot_u = self._spectrum_xy(mz_j, int_j, sign=-1.0)

        self._curve_top_match.setData(x_top_m, y_top_m)
        self._curve_top_unmatch.setData(x_top_u, y_top_u)
        self._curve_bot_match.setData(x_bot_m, y_bot_m)
        self._curve_bot_unmatch.setData(x_bot_u, y_bot_u)
        self._autoscale(mz_i, int_i, mz_j, int_j)

    @staticmethod
    def _spectrum_xy(
        mz: np.ndarray,
        intensity: np.ndarray,
        *,
        sign: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        mz = np.asarray(mz, dtype=float)
        intensity = np.asarray(intensity, dtype=float)
        if mz.size == 0:
            return np.asarray([], dtype=float), np.asarray([], dtype=float)
        if _is_profile_spectrum(mz, intensity):
            order = np.argsort(mz)
            mz = mz[order]
            intensity = intensity[order]
            x = mz
            y = intensity * float(sign)
            return x, y
        return _sticks_xy(mz, intensity, sign=sign)

    @staticmethod
    def _colored_sticks_xy(
        mz: np.ndarray,
        intensity: np.ndarray,
        classes: np.ndarray,
        *,
        sign: float,
        matched: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        mz = np.asarray(mz, dtype=float)
        intensity = np.asarray(intensity, dtype=float)
        classes = np.asarray(classes, dtype=np.int8)
        n = int(min(mz.size, intensity.size, classes.size))
        if n == 0:
            return np.asarray([], dtype=float), np.asarray([], dtype=float)
        if matched:
            mask = classes[:n] != MATCH_NONE
        else:
            mask = classes[:n] == MATCH_NONE
        if not np.any(mask):
            return np.asarray([], dtype=float), np.asarray([], dtype=float)
        return _sticks_xy(mz[:n][mask], intensity[:n][mask], sign=sign)

    def _autoscale(
        self,
        mz_i: np.ndarray,
        inten_i: np.ndarray,
        mz_j: np.ndarray,
        inten_j: np.ndarray,
    ) -> None:
        vals: list[float] = []
        for inten in (inten_i, inten_j):
            a = np.asarray(inten, dtype=float)
            a = a[np.isfinite(a)]
            if a.size:
                vals.append(float(np.max(a)))
        ymax = max(vals) if vals else 1.0
        ymax = max(ymax * 1.08, 1.0)
        self._plot.setYRange(-ymax, ymax, padding=0.02)

        mzs = np.concatenate(
            [np.asarray(mz_i, dtype=float).ravel(), np.asarray(mz_j, dtype=float).ravel()]
        )
        mzs = mzs[np.isfinite(mzs)]
        if mzs.size:
            lo = float(np.min(mzs))
            hi = float(np.max(mzs))
            if hi > lo:
                pad = max((hi - lo) * 0.02, 0.5)
                self._plot.setXRange(lo - pad, hi + pad, padding=0.0)
