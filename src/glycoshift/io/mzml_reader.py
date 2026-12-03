from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Dict, Iterable, Tuple

import numpy as np
import pymzml

from glycoshift.io.base import ScanMeta
from glycoshift.model.types import Spectrum
from glycoshift.processing.feature_pairs import PROTON_MASS

logger = logging.getLogger(__name__)


def _rt_seconds_from_spectrum(spec: pymzml.spec.Spectrum) -> float:
    # pymzML provides scan time in minutes for most mzML files.
    try:
        rt_min = spec.scan_time_in_minutes()
        if rt_min is None:
            return float("nan")
        return float(rt_min) * 60.0
    except Exception:
        return float("nan")


def _ms_level_from_spectrum(spec: pymzml.spec.Spectrum) -> int:
    try:
        lvl = spec.ms_level
        return int(lvl) if lvl is not None else 0
    except Exception:
        return 0


def _precursor_charge_from_object(precursor: object) -> int | None:
    try:
        if isinstance(precursor, dict):
            z = precursor.get("charge")
        else:
            z = getattr(precursor, "charge", None)
        if z is not None:
            zi = int(z)
            if zi != 0:
                return abs(zi)
    except Exception:
        return None
    return None


def _neutral_mass_to_precursor_mz(mass: float, charge: int) -> float:
    z = max(int(charge), 1)
    return (float(mass) + PROTON_MASS * z) / float(z)


def _precursor_mz_from_spectrum(spec: pymzml.spec.Spectrum) -> float | None:
    """Best-effort isolated precursor m/z for MS2+ spectra."""
    mz_values: list[float] = []
    mass_values: list[tuple[float, int]] = []

    def _try_mz(value: object) -> None:
        try:
            v = float(value)  # type: ignore[arg-type]
        except Exception:
            return
        if np.isfinite(v) and v > 0.0:
            mz_values.append(float(v))

    def _try_mass(value: object, charge: int | None) -> None:
        try:
            v = float(value)  # type: ignore[arg-type]
        except Exception:
            return
        if np.isfinite(v) and v > 0.0:
            z = int(charge) if charge is not None and int(charge) > 0 else 1
            mass_values.append((float(v), z))

    _try_mz(getattr(spec, "selected_precursor_mz", None))

    try:
        selected = getattr(spec, "selected_precursors", None) or []
        for precursor in selected:
            z = _precursor_charge_from_object(precursor)
            if isinstance(precursor, dict):
                _try_mz(precursor.get("mz"))
                _try_mass(precursor.get("mass"), z)
    except Exception:
        pass

    try:
        precursors = getattr(spec, "precursors", None) or []
        for precursor in precursors:
            z = _precursor_charge_from_object(precursor)
            if isinstance(precursor, dict):
                _try_mz(precursor.get("mz"))
                _try_mass(precursor.get("mass"), z)
            else:
                if hasattr(precursor, "mz"):
                    _try_mz(getattr(precursor, "mz"))
                if hasattr(precursor, "mass"):
                    _try_mass(getattr(precursor, "mass"), z)
    except Exception:
        pass

    if mz_values:
        return float(mz_values[0])
    if mass_values:
        mass, z = mass_values[0]
        return _neutral_mass_to_precursor_mz(mass, z)
    return None


def _peaks_to_arrays(spec: pymzml.spec.Spectrum) -> Tuple[np.ndarray, np.ndarray]:
    # Try fast access first. Fallback to peak list.
    try:
        mz = np.asarray(spec.mz, dtype=float)
        inten = np.asarray(spec.i, dtype=float)
        if mz.size and inten.size:
            return mz, inten
    except Exception:
        pass

    peaks = spec.peaks("raw")
    if peaks is None or (hasattr(peaks, "size") and int(peaks.size) == 0) or (
        hasattr(peaks, "__len__") and len(peaks) == 0
    ):
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    mz, inten = zip(*peaks)
    return np.asarray(mz, dtype=float), np.asarray(inten, dtype=float)


class MzmlReader:
    def __init__(self, path: str) -> None:
        # build_index_from_scratch makes random access reliable across files.
        t0 = time.perf_counter()
        logger.info("Opening mzML with pymzML (build_index_from_scratch=%s): %s", True, path)
        self._path = path
        self._run = pymzml.run.Reader(path, build_index_from_scratch=True)
        logger.info("Opened mzML in %.2fs: %s", time.perf_counter() - t0, path)
        self._cache: Dict[str, Spectrum] = {}

    def iter_spectra_streaming(self) -> Iterable[pymzml.spec.Spectrum]:
        """
        Stream spectra sequentially using a separate Reader.

        This is typically faster than random access for operations that must touch
        most scans (e.g. whole-run XIC), and avoids fighting the indexed reader's
        random-access code paths.
        """
        # build_index_from_scratch=False for fastest sequential iteration.
        run = pymzml.run.Reader(self._path, build_index_from_scratch=False)
        n = 0
        try:
            for spec in run:
                n += 1
                yield spec
        finally:
            try:
                run.close()
            except Exception:
                pass

    def iter_scans(self) -> Iterable[ScanMeta]:
        t0 = time.perf_counter()
        n = 0
        last_log = t0
        for spec in self._run:
            n += 1
            # Heartbeat: emit something periodically so users know we're alive.
            now = time.perf_counter()
            if n == 1 or (n % 1000 == 0) or (now - last_log) >= 2.0:
                logger.info("Indexing scans… %d scanned (%.1fs)", n, now - t0)
                last_log = now

            ms_level = _ms_level_from_spectrum(spec)
            if ms_level not in (1, 2):
                continue

            scan_id = str(getattr(spec, "ID", getattr(spec, "id", "")))
            if not scan_id:
                # Best-effort fallback; pymzML usually provides a usable identifier.
                scan_id = str(getattr(spec, "index", ""))
            rt_seconds = _rt_seconds_from_spectrum(spec)

            try:
                tic_val = float(spec.TIC) if getattr(spec, "TIC", None) is not None else float(np.sum(spec.i))
            except Exception:
                try:
                    _, inten = _peaks_to_arrays(spec)
                    tic_val = float(np.sum(inten))
                except Exception:
                    tic_val = 0.0

            precursor_mz = _precursor_mz_from_spectrum(spec) if ms_level == 2 else None
            if ms_level == 2 and precursor_mz is None:
                continue

            yield ScanMeta(
                scan_id=scan_id,
                ms_level=ms_level,
                rt_seconds=rt_seconds,
                tic=tic_val,
                precursor_mz=precursor_mz,
            )
        logger.info("Finished indexing %d scans (%.2fs)", n, time.perf_counter() - t0)

    def get_spectrum(self, scan_id: str) -> Spectrum:
        cached = self._cache.get(scan_id)
        if cached is not None:
            return cached

        t0 = time.perf_counter()
        try:
            spec = self._run[scan_id]
        except Exception as e:
            # Fallback: many mzMLs use identifiers like "scan=1234" but the indexer may have stored "1234".
            if str(scan_id).isdigit():
                try:
                    spec = self._run[f"scan={scan_id}"]
                except Exception:
                    spec = None
            else:
                spec = None
            if spec is None:
                raise
        ms_level = _ms_level_from_spectrum(spec)
        rt_seconds = _rt_seconds_from_spectrum(spec)
        mz, inten = _peaks_to_arrays(spec)
        out = Spectrum(scan_id=scan_id, ms_level=ms_level, rt_seconds=rt_seconds, mz=mz, intensity=inten)
        self._cache[scan_id] = out
        logger.debug(
            "Loaded spectrum %s (ms%d, rt=%.3fs, n=%d) in %.3fs",
            scan_id,
            ms_level,
            rt_seconds,
            int(mz.size),
            time.perf_counter() - t0,
        )
        return out

    def close(self) -> None:
        try:
            self._run.close()
        except Exception:
            pass

