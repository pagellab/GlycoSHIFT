from __future__ import annotations

import json
import math
from functools import partial

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from glycoshift.gui.butterfly_ms2_dialog import ButterflyMs2Dialog
from glycoshift.gui.plots import LcmsPlots
from glycoshift.processing.feature_pairs import find_feature_pairs
from glycoshift.processing.ms2_match import (
    DEFAULT_MS2_PRECURSOR_MZ_TOL_DA,
    PairMs2Status,
    pair_ms2_status,
)


def _ms2_traffic_icon(level: str) -> QIcon:
    colors = {
        "red": QColor(220, 55, 55),
        "yellow": QColor(230, 195, 0),
        "green": QColor(45, 175, 75),
    }
    color = colors.get(str(level), colors["red"])
    pm = QPixmap(18, 18)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QBrush(color))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(2, 2, 14, 14)
    painter.end()
    return QIcon(pm)


class _NumericTableItem(QTableWidgetItem):
    def __init__(self, text: str, numeric_value: float) -> None:
        super().__init__(text)
        try:
            self.setData(Qt.UserRole, float(numeric_value))
        except Exception:
            pass

    def __lt__(self, other) -> bool:  # type: ignore[override]
        try:
            a = self.data(Qt.UserRole)
            b = other.data(Qt.UserRole) if other is not None else None
            af = float(a) if a is not None else float("nan")
            bf = float(b) if b is not None else float("nan")
            if af == af and bf == bf:
                return af < bf
            if af == af and bf != bf:
                return False
            if af != af and bf == bf:
                return True
        except Exception:
            pass
        return super().__lt__(other)


def _table_number_text(value: float, *, digits: int | None = None) -> str:
    if value != value:
        return ""
    if digits is not None:
        return f"{float(value):.{int(digits)}f}"
    return f"{float(value):.12g}"


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("GlycoSHIFT")
        self.resize(1200, 800)
        self._settings = QSettings("GlycoSHIFT", "GlycoSHIFT")

        self._plots = LcmsPlots(parent=self)
        self.setCentralWidget(self._plots)

        self._traces_dock = QDockWidget("Traces", self)
        self._traces_dock.setObjectName("dock_traces")
        self._traces_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self._traces_dock.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        )

        dock_body = QWidget(self._traces_dock)
        dock_layout = QVBoxLayout(dock_body)
        dock_layout.setContentsMargins(8, 8, 8, 8)

        self._traces_list = QListWidget(dock_body)
        self._traces_list.setSelectionMode(QAbstractItemView.SingleSelection)
        dock_layout.addWidget(self._traces_list, 1)

        self._traces_dock.setWidget(dock_body)
        self.addDockWidget(Qt.LeftDockWidgetArea, self._traces_dock)

        self._plots.tracesChanged.connect(self._refresh_traces)
        self._plots.featuresChanged.connect(self._refresh_features_table)

        # Dock: Features (dockable table)
        self._features_dock = QDockWidget("Features", self)
        self._features_dock.setObjectName("dock_features")
        self._features_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self._features_dock.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        )

        feat_body = QWidget(self._features_dock)
        feat_layout = QVBoxLayout(feat_body)
        feat_layout.setContentsMargins(8, 8, 8, 8)
        feat_layout.setSpacing(8)

        feat_toolbar = QWidget(feat_body)
        feat_toolbar_layout = QHBoxLayout(feat_toolbar)
        feat_toolbar_layout.setContentsMargins(0, 0, 0, 0)
        feat_toolbar_layout.setSpacing(8)
        self._features_export_btn = QPushButton("Export features CSV…", feat_toolbar)
        self._features_export_btn.clicked.connect(self._export_features_csv_from_dock)
        feat_toolbar_layout.addWidget(self._features_export_btn, 0)
        self._features_highlight_all_btn = QPushButton("Highlight all features", feat_toolbar)
        self._features_highlight_all_btn.setCheckable(True)
        self._features_highlight_all_btn.setToolTip(
            "Draw a green box on the heatmap for every feature in the table. "
            "Click again to turn off."
        )
        self._features_highlight_all_btn.toggled.connect(self._on_features_highlight_all_toggled)
        feat_toolbar_layout.addWidget(self._features_highlight_all_btn, 0)
        self._ms2_highlight_all_btn = QPushButton("Highlight all MS2", feat_toolbar)
        self._ms2_highlight_all_btn.setCheckable(True)
        self._ms2_highlight_all_btn.setToolTip(
            "Draw crosses on the heatmap for every indexed MS2 precursor at its RT and m/z. "
            "Click again to turn off."
        )
        self._ms2_highlight_all_btn.toggled.connect(self._on_ms2_highlight_all_toggled)
        feat_toolbar_layout.addWidget(self._ms2_highlight_all_btn, 0)
        feat_toolbar_layout.addStretch(1)
        feat_layout.addWidget(feat_toolbar, 0)

        self._features_table = QTableWidget(feat_body)
        self._features_table.setColumnCount(8)
        self._features_table.setHorizontalHeaderLabels(
            ["m/z", "RT min", "RT max", "RT apex", "Max I", "S/N", "Intensity (AUC)", "Charge (z)"]
        )
        self._features_table.setSortingEnabled(True)
        try:
            self._features_table.setAlternatingRowColors(True)
        except Exception:
            pass
        try:
            self._features_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        except Exception:
            pass
        self._features_table.itemSelectionChanged.connect(self._on_features_table_selection_changed)
        self._features_table.itemDoubleClicked.connect(self._on_features_table_double_clicked)
        feat_layout.addWidget(self._features_table, 1)

        self._features_dock.setWidget(feat_body)
        self.addDockWidget(Qt.RightDockWidgetArea, self._features_dock)
        try:
            self.tabifyDockWidget(self._traces_dock, self._features_dock)
        except Exception:
            pass

        # Dock: Pairs (dockable delta-mass search)
        self._pairs_dock = QDockWidget("Pairs", self)
        self._pairs_dock.setObjectName("dock_pairs")
        self._pairs_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self._pairs_dock.setFeatures(
            QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable
        )

        pairs_body = QWidget(self._pairs_dock)
        pairs_layout = QVBoxLayout(pairs_body)
        pairs_layout.setContentsMargins(8, 8, 8, 8)
        pairs_layout.setSpacing(8)

        pairs_controls = QWidget(pairs_body)
        pairs_form = QFormLayout(pairs_controls)
        pairs_form.setContentsMargins(0, 0, 0, 0)

        self._pairs_dm_edit = QLineEdit(pairs_controls)
        self._pairs_dm_edit.setText("14.0")
        self._pairs_dm_edit.setMaximumWidth(120)
        pairs_form.addRow("Delta mass (Da)", self._pairs_dm_edit)

        self._pairs_dm_tol_edit = QLineEdit(pairs_controls)
        self._pairs_dm_tol_edit.setText("0.02")
        self._pairs_dm_tol_edit.setMaximumWidth(120)
        pairs_form.addRow("Delta mass tol (Da)", self._pairs_dm_tol_edit)

        self._pairs_rt_max_edit = QLineEdit(pairs_controls)
        self._pairs_rt_max_edit.setText("60")
        self._pairs_rt_max_edit.setMaximumWidth(120)
        pairs_form.addRow("Max |dRT apex| (s)", self._pairs_rt_max_edit)

        self._pairs_ab_ratio_edit = QLineEdit(pairs_controls)
        self._pairs_ab_ratio_edit.setText("3")
        self._pairs_ab_ratio_edit.setMaximumWidth(120)
        pairs_form.addRow("Max abundance ratio", self._pairs_ab_ratio_edit)

        self._pairs_find_btn = QPushButton("Find pairs", pairs_controls)
        self._pairs_find_btn.clicked.connect(self._run_pairs_search)
        pairs_form.addRow(self._pairs_find_btn)

        pairs_layout.addWidget(pairs_controls, 0)

        self._pairs_export_btn = QPushButton("Export pairs CSV…", pairs_body)
        self._pairs_export_btn.clicked.connect(self._export_pairs_csv)
        pairs_layout.addWidget(self._pairs_export_btn, 0)

        self._pairs_table = QTableWidget(pairs_body)
        self._pairs_table.setColumnCount(12)
        self._pairs_table.setHorizontalHeaderLabels(
            [
                "MS2",
                "m/z_i",
                "z_i",
                "RT apex_i",
                "ab_i",
                "m/z_j",
                "z_j",
                "RT apex_j",
                "ab_j",
                "delta_mass",
                "delta_rt_mean_s",
                "abundance_ratio (j/i)",
            ]
        )
        self._pairs_table.setSortingEnabled(True)
        try:
            self._pairs_table.setAlternatingRowColors(True)
        except Exception:
            pass
        try:
            self._pairs_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        except Exception:
            pass
        self._pairs_table.itemSelectionChanged.connect(self._on_pairs_table_selection_changed)
        self._pairs_table.cellClicked.connect(self._on_pairs_table_cell_clicked)
        pairs_layout.addWidget(self._pairs_table, 1)

        self._pairs_dock.setWidget(pairs_body)
        self.addDockWidget(Qt.RightDockWidgetArea, self._pairs_dock)
        try:
            self.tabifyDockWidget(self._features_dock, self._pairs_dock)
        except Exception:
            pass

        self._pairs_last: list = []
        self._pairs_ms2_status: list[PairMs2Status] = []

        file_menu = self.menuBar().addMenu("&File")
        open_action = file_menu.addAction("&Open mzML…")
        open_action.setShortcut(Qt.CTRL | Qt.Key_O)
        open_action.triggered.connect(self._open_mzml)

        file_menu.addSeparator()
        save_settings_action = file_menu.addAction("Save &settings…")
        save_settings_action.triggered.connect(self._save_settings_json)
        load_settings_action = file_menu.addAction("&Load settings…")
        load_settings_action.triggered.connect(self._load_settings_json)

        range_action = file_menu.addAction("Select &RT range…")
        range_action.setShortcut(Qt.CTRL | Qt.Key_R)
        range_action.triggered.connect(self._plots.enable_rt_range_selection)

        quit_action = file_menu.addAction("&Quit")
        quit_action.setShortcut(Qt.CTRL | Qt.Key_Q)
        quit_action.triggered.connect(self.close)

        self.statusBar().showMessage("Open an mzML file to begin.")
        self._refresh_traces()
        self._refresh_features_table()

        # Restore last UI state and settings.
        try:
            geom = self._settings.value("window/geometry")
            if geom is not None:
                self.restoreGeometry(geom)
        except Exception:
            pass
        try:
            st = self._settings.value("window/state")
            if st is not None:
                self.restoreState(st)
        except Exception:
            pass
        try:
            raw = self._settings.value("ui/last_settings_json", "", type=str) or ""
            if raw:
                self._plots.apply_settings(json.loads(raw), recompute_heatmap_if_possible=False)
        except Exception:
            pass

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        # Persist window layout and last UI settings.
        try:
            self._settings.setValue("window/geometry", self.saveGeometry())
        except Exception:
            pass
        try:
            self._settings.setValue("window/state", self.saveState())
        except Exception:
            pass
        try:
            self._settings.setValue("ui/last_settings_json", json.dumps(self._plots.export_settings()))
        except Exception:
            pass
        return super().closeEvent(event)

    def _open_mzml(self) -> None:
        start_dir = self._settings.value("last_mzml_dir", "", type=str) or ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open mzML",
            start_dir,
            "mzML files (*.mzML *.mzml);;All files (*.*)",
        )
        if not path:
            return
        # Persist directory for next time.
        try:
            self._settings.setValue("last_mzml_dir", str(path).rsplit("\\", 1)[0])
        except Exception:
            pass

        try:
            self._plots.load_file(path)
            self.statusBar().showMessage(f"Loaded: {path}")
            self._refresh_traces()
        except Exception as e:  # pragma: no cover
            QMessageBox.critical(self, "Failed to load file", str(e))

    def _refresh_traces(self) -> None:
        try:
            self._traces_list.clear()
            for tid, label, visible in self._plots.traces():
                color = self._plots.trace_color(tid)
                r, g, b = color if color is not None else (220, 220, 220)

                row = QWidget(self._traces_list)
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(6)

                cb = QCheckBox(row)
                cb.setChecked(bool(visible))
                cb.stateChanged.connect(partial(self._on_trace_checkbox_changed, tid))
                row_layout.addWidget(cb)

                lbl_btn = QPushButton(f"■  {label}", row)
                lbl_btn.setFlat(True)
                lbl_btn.setStyleSheet(
                    "QPushButton { text-align: left; padding: 2px; border: none; }"
                )
                lbl_btn.setCursor(Qt.PointingHandCursor)
                lbl_btn.setEnabled(False)
                lbl_btn.setFont(self.font())
                lbl_btn.setPalette(self.palette())
                lbl_btn.setStyleSheet(
                    f"QPushButton {{ text-align: left; padding: 2px; border: none; color: rgb({r},{g},{b}); }}"
                )
                row_layout.addWidget(lbl_btn, 1)

                if tid != "tic":
                    rm = QPushButton("✕", row)
                    rm.setFixedWidth(24)
                    rm.setToolTip("Remove trace")
                    rm.setStyleSheet(
                        "QPushButton { color: rgb(220,60,60); border: none; font-weight: 600; }"
                        "QPushButton:hover { color: rgb(255,90,90); }"
                    )
                    rm.clicked.connect(partial(self._on_remove_trace, tid))
                    row_layout.addWidget(rm)
                else:
                    spacer = QWidget(row)
                    spacer.setFixedWidth(24)
                    row_layout.addWidget(spacer)

                item = QListWidgetItem(self._traces_list)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                item.setData(Qt.UserRole, tid)
                item.setSizeHint(row.sizeHint())
                self._traces_list.addItem(item)
                self._traces_list.setItemWidget(item, row)
        finally:
            pass

    def _features_table_rows(self) -> list:
        try:
            return self._plots.features_deisotoped_full()
        except Exception:
            return []

    def _refresh_features_table(self) -> None:
        feats = list(self._features_table_rows())
        try:
            self._features_table.setSortingEnabled(False)
            self._features_table.setRowCount(int(len(feats)))
            for r, f in enumerate(feats):
                z = getattr(f, "charge", None)
                ztxt = "" if z is None else f"{int(z)}"
                snr = getattr(f, "snr", None)
                snr_v = float(snr) if snr is not None and math.isfinite(float(snr)) else float("nan")
                vals = [
                    (float(getattr(f, "mz", float("nan"))), None),
                    (float(getattr(f, "rt_min", float("nan"))), None),
                    (float(getattr(f, "rt_max", float("nan"))), None),
                    (float(getattr(f, "rt_mean", float("nan"))), None),
                    (float(getattr(f, "max_intensity", float("nan"))), None),
                    (snr_v, None),
                    (float(getattr(f, "area", float("nan"))), None),
                    (float(z) if z is not None else float("nan"), ztxt),
                ]
                for c, (v, alt_txt) in enumerate(vals):
                    digits = 2 if c in (0, 4, 6) else None
                    txt = alt_txt if alt_txt is not None else _table_number_text(v, digits=digits)
                    it = _NumericTableItem(txt, float(v)) if (v == v) else QTableWidgetItem(txt)
                    try:
                        it.setData(Qt.UserRole + 1, int(r))
                    except Exception:
                        pass
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    self._features_table.setItem(r, c, it)
            self._features_table.setSortingEnabled(True)
            try:
                self._features_table.sortItems(6, Qt.SortOrder.DescendingOrder)
            except Exception:
                pass
        except Exception:
            try:
                self._features_table.setSortingEnabled(True)
            except Exception:
                pass

    def _selected_feature_from_features_table(self):
        try:
            sel = self._features_table.selectedItems()
        except Exception:
            sel = []
        if not sel:
            return None
        try:
            it0 = self._features_table.item(int(sel[0].row()), 0)
            feat_idx = it0.data(Qt.UserRole + 1) if it0 is not None else None
            feat_idx = int(feat_idx) if feat_idx is not None else None
        except Exception:
            feat_idx = None
        if feat_idx is None:
            return None
        feats = self._features_table_rows()
        try:
            return feats[int(feat_idx)]
        except Exception:
            return None

    def _on_features_highlight_all_toggled(self, checked: bool) -> None:
        try:
            self._plots.set_highlight_all_features(bool(checked))
        except Exception:
            pass

    def _on_ms2_highlight_all_toggled(self, checked: bool) -> None:
        try:
            self._plots.set_highlight_all_ms2(bool(checked))
        except Exception:
            pass

    def _on_features_table_selection_changed(self) -> None:
        f = self._selected_feature_from_features_table()
        if f is None:
            return
        try:
            self._plots.select_feature(f)
        except Exception:
            pass

    def _on_features_table_double_clicked(self, _item) -> None:
        f = self._selected_feature_from_features_table()
        if f is None:
            return
        try:
            self._plots.add_xic_trace_for_feature(f)
        except Exception:
            pass

    def _export_features_csv_from_dock(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export features to CSV",
            "",
            "CSV files (*.csv);;All files (*.*)",
        )
        if not path:
            return
        if not str(path).lower().endswith(".csv"):
            path = str(path) + ".csv"
        feats = self._features_table_rows()
        try:
            import csv

            headers = ["m/z", "RT min", "RT max", "RT apex", "Max I", "S/N", "Intensity (AUC)", "Charge (z)"]
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(headers)
                for ft in feats:
                    z = getattr(ft, "charge", None)
                    snr = getattr(ft, "snr", None)
                    snr_txt = (
                        ""
                        if snr is None or not math.isfinite(float(snr))
                        else f"{float(snr):.12g}"
                    )
                    w.writerow(
                        [
                            f"{float(getattr(ft, 'mz', 0.0)):.12g}",
                            f"{float(getattr(ft, 'rt_min', 0.0)):.12g}",
                            f"{float(getattr(ft, 'rt_max', 0.0)):.12g}",
                            f"{float(getattr(ft, 'rt_mean', 0.0)):.12g}",
                            f"{float(getattr(ft, 'max_intensity', 0.0)):.12g}",
                            snr_txt,
                            f"{float(getattr(ft, 'area', 0.0)):.12g}",
                            ("" if z is None else str(int(z))),
                        ]
                    )
            self.statusBar().showMessage(f"Exported features CSV: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))

    def _pairs_params(self) -> tuple[float, float, float, float]:
        def f(line: QLineEdit, default: float) -> float:
            try:
                return float(line.text().strip())
            except Exception:
                return float(default)

        return (
            f(self._pairs_dm_edit, 14.0),
            f(self._pairs_dm_tol_edit, 0.02),
            f(self._pairs_rt_max_edit, 60.0),
            f(self._pairs_ab_ratio_edit, 3.0),
        )

    def _run_pairs_search(self) -> None:
        feats = self._features_table_rows()
        if not feats:
            self.statusBar().showMessage("Pairs: no features available (run feature detection first).")
            return

        dm, dm_tol, rt_max, ab_ratio = self._pairs_params()
        pairs = find_feature_pairs(
            feats,
            delta_mass=float(dm),
            delta_mass_tol=float(dm_tol),
            rt_mean_max_s=float(rt_max),
            abundance_metric="max_i",
            abundance_ratio_max=float(ab_ratio),
        )
        self._pairs_last = list(pairs)
        ms2_index = self._plots.ms2_index()
        ms2_mz_tol = float(DEFAULT_MS2_PRECURSOR_MZ_TOL_DA)
        self._pairs_ms2_status = [
            pair_ms2_status(
                ms2_index,
                p,
                mz_tol_da=ms2_mz_tol,
                rt_tol_s=float(rt_max),
            )
            for p in pairs
        ]

        try:
            self._pairs_table.setSortingEnabled(False)
            self._pairs_table.setRowCount(int(len(pairs)))
            for r, p in enumerate(pairs):
                status = self._pairs_ms2_status[int(r)]
                ms2_it = QTableWidgetItem(status.level)
                ms2_it.setIcon(_ms2_traffic_icon(status.level))
                ms2_it.setToolTip(status.tooltip)
                ms2_it.setTextAlignment(int(Qt.AlignmentFlag.AlignCenter))
                ms2_it.setData(Qt.ItemDataRole.UserRole + 2, int(r))
                ms2_it.setFlags(ms2_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._pairs_table.setItem(r, 0, ms2_it)

                zi = getattr(p.i, "charge", None)
                zj = getattr(p.j, "charge", None)
                vals = [
                    float(getattr(p.i, "mz", float("nan"))),
                    (float(zi) if zi is not None else float("nan")),
                    float(getattr(p.i, "rt_mean", float("nan"))),
                    float(p.abundance_i),
                    float(getattr(p.j, "mz", float("nan"))),
                    (float(zj) if zj is not None else float("nan")),
                    float(getattr(p.j, "rt_mean", float("nan"))),
                    float(p.abundance_j),
                    float(p.delta_mass),
                    float(p.delta_rt_mean_s),
                    float(p.abundance_ratio),
                ]
                for c, v in enumerate(vals):
                    digits = 2 if c in (0, 3, 4, 7) else None
                    txt = _table_number_text(v, digits=digits)
                    it = _NumericTableItem(txt, float(v)) if (v == v) else QTableWidgetItem(txt)
                    try:
                        it.setData(Qt.ItemDataRole.UserRole + 2, int(r))
                    except Exception:
                        pass
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self._pairs_table.setItem(r, c + 1, it)
            self._pairs_table.setSortingEnabled(True)
            self._pairs_table.sortItems(4, Qt.SortOrder.DescendingOrder)
        except Exception:
            try:
                self._pairs_table.setSortingEnabled(True)
            except Exception:
                pass

        self.statusBar().showMessage(f"Pairs: found {len(pairs)} match(es).")
        try:
            self._plots.queue(f"Pairs: found {len(pairs)} match(es).")
        except Exception:
            pass

    def _pair_index_from_table_row(self, row: int) -> int | None:
        try:
            it0 = self._pairs_table.item(int(row), 0)
            if it0 is None:
                it0 = self._pairs_table.item(int(row), 1)
            pair_idx = it0.data(Qt.ItemDataRole.UserRole + 2) if it0 is not None else None
            return int(pair_idx) if pair_idx is not None else int(row)
        except Exception:
            return None

    def _on_pairs_table_cell_clicked(self, row: int, column: int) -> None:
        if int(column) != 0:
            return
        pair_idx = self._pair_index_from_table_row(int(row))
        if pair_idx is None:
            return
        pairs = list(getattr(self, "_pairs_last", []))
        statuses = list(getattr(self, "_pairs_ms2_status", []))
        if pair_idx < 0 or pair_idx >= len(pairs) or pair_idx >= len(statuses):
            return
        status = statuses[int(pair_idx)]
        if status.level != "green":
            return
        try:
            dm, dm_tol, _rt_max, ab_ratio = self._pairs_params()
            ButterflyMs2Dialog.show_pair(
                parent=self,
                reader=self._plots.reader(),
                pair=pairs[int(pair_idx)],
                status=status,
                mz_tol_da=float(dm_tol),
                abundance_ratio_max=float(ab_ratio),
                shift_da=float(dm),
            )
        except Exception as exc:
            QMessageBox.critical(self, "MS2 butterfly", f"Could not open MS2 plot:\n{exc}")

    def _on_pairs_table_selection_changed(self) -> None:
        try:
            sel = self._pairs_table.selectedItems()
        except Exception:
            sel = []
        if not sel:
            return
        try:
            r = int(sel[0].row())
        except Exception:
            return
        pairs = list(getattr(self, "_pairs_last", []))
        pair_idx = self._pair_index_from_table_row(int(r))
        if pair_idx is None:
            return
        if pair_idx < 0 or pair_idx >= len(pairs):
            return
        p = pairs[int(pair_idx)]
        try:
            self._plots.highlight_feature_pair(p.i, p.j)
        except Exception:
            pass

    def _export_pairs_csv(self) -> None:
        try:
            n = int(self._pairs_table.rowCount())
        except Exception:
            n = 0
        if n <= 0:
            self.statusBar().showMessage("Pairs export: no rows to export (run Find pairs first).")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export pairs to CSV",
            "",
            "CSV files (*.csv);;All files (*.*)",
        )
        if not path:
            return
        if not str(path).lower().endswith(".csv"):
            path = str(path) + ".csv"
        try:
            import csv

            headers: list[str] = []
            for c in range(int(self._pairs_table.columnCount())):
                h = self._pairs_table.horizontalHeaderItem(c)
                headers.append(str(h.text()) if h is not None else f"col{c}")

            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(headers)
                for r in range(n):
                    row: list[str] = []
                    for c in range(int(self._pairs_table.columnCount())):
                        it = self._pairs_table.item(r, c)
                        row.append("" if it is None else str(it.text()))
                    w.writerow(row)
            self.statusBar().showMessage(f"Exported pairs CSV: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))

    def _save_settings_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save settings",
            "",
            "JSON files (*.json);;All files (*.*)",
        )
        if not path:
            return
        if not str(path).lower().endswith(".json"):
            path = str(path) + ".json"
        try:
            data = self._plots.export_settings()
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            self.statusBar().showMessage(f"Saved settings: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Failed to save settings", str(e))

    def _load_settings_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load settings",
            "",
            "JSON files (*.json);;All files (*.*)",
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._plots.apply_settings(data, recompute_heatmap_if_possible=True)
            self.statusBar().showMessage(f"Loaded settings: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Failed to load settings", str(e))

    def _on_trace_checkbox_changed(self, tid: str, state: int) -> None:
        # PySide6 may send int or Qt.CheckState depending on binding/version.
        try:
            visible = Qt.CheckState(state) == Qt.CheckState.Checked
        except Exception:
            visible = bool(state)
        self._plots.set_trace_visible(tid, visible)

    def _on_remove_trace(self, tid: str) -> None:
        self._plots.remove_trace(tid)
        self._refresh_traces()

