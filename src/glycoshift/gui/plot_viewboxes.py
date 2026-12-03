"""Custom pyqtgraph ViewBox helpers for LC–MS intensity plots."""

from __future__ import annotations

import pyqtgraph as pg
from pyqtgraph import functions as fn
from pyqtgraph.Point import Point


class IntensityAxisViewBox(pg.ViewBox):
    """
    Mouse-wheel zoom for intensity plots.

  - X: zoom around the pointer x position (default pyqtgraph behavior).
  - Y: zoom with the baseline fixed at y=0 (zoom toward the x-axis), not toward pointer y.
    """

    def __init__(self, *args, intensity_y_wheel: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._intensity_y_wheel = bool(intensity_y_wheel)

    def wheelEvent(self, ev, axis=None) -> None:  # noqa: N802 (Qt naming)
        if axis in (0, 1):
            mask = [False, False]
            mask[axis] = bool(self.state["mouseEnabled"][axis])
        else:
            mask = list(self.state["mouseEnabled"][:2])

        y_wheel = bool(mask[1] or self._intensity_y_wheel)
        if not (mask[0] or y_wheel):
            ev.ignore()
            return

        s = 1.02 ** (ev.delta() * self.state["wheelScaleFactor"])
        center = Point(fn.invertQTransform(self.childGroup.transform()).map(ev.pos()))
        cx = float(center.x())

        (xmin, xmax), (ymin, ymax) = self.viewRange()
        ylo = float(min(ymin, ymax))
        yhi = float(max(ymin, ymax))

        self._resetTarget()

        if mask[0]:
            nxmin = cx + (float(xmin) - cx) * s
            nxmax = cx + (float(xmax) - cx) * s
            self.setXRange(nxmin, nxmax, padding=0)

        if y_wheel:
            span = max(yhi - max(ylo, 0.0), 1e-15)
            new_hi = max(span * s, 1e-15)
            self.setYRange(0.0, new_hi, padding=0)

        ev.accept()
        self.sigRangeChangedManually.emit([mask[0], y_wheel])
