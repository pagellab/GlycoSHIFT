import numpy as np

from glycoshift.io.mzml_reader import _precursor_mz_from_spectrum
from glycoshift.model.ms2_index import Ms2Index


class _FakePrecursor:
    def __init__(self, mz: float) -> None:
        self.mz = mz


class _FakeSpec:
    def __init__(self, *, selected=None, precursors=None) -> None:
        self.selected_precursor_mz = selected
        self.precursors = precursors or []
        self.selected_precursors = []


def test_precursor_mz_from_selected() -> None:
    spec = _FakeSpec(selected=432.1)
    assert _precursor_mz_from_spectrum(spec) == 432.1


def test_precursor_mz_from_precursors_dict() -> None:
    spec = _FakeSpec(precursors=[{"mz": 500.25}])
    assert _precursor_mz_from_spectrum(spec) == 500.25


def test_precursor_mz_from_selected_precursors() -> None:
    spec = _FakeSpec(selected=None, precursors=[])
    spec.selected_precursors = [{"mz": 888.12, "i": 1.0}]
    assert _precursor_mz_from_spectrum(spec) == 888.12


def test_precursor_mz_from_neutral_mass() -> None:
    spec = _FakeSpec(precursors=[{"mass": 499.25, "charge": 1}])
    mz = _precursor_mz_from_spectrum(spec)
    assert mz is not None
    assert abs(float(mz) - (499.25 + 1.007276466812)) < 1e-6


def test_ms2_index_sorts_by_rt() -> None:
    idx = Ms2Index.from_lists(
        scan_ids=["b", "a", "c"],
        rt_seconds=[20.0, 10.0, 30.0],
        precursor_mz=[200.0, 100.0, 300.0],
        tic=[1.0, 2.0, 3.0],
    )
    assert idx.ms2_scan_ids == ["a", "b", "c"]
    assert np.allclose(idx.ms2_rt_seconds, [10.0, 20.0, 30.0])
    assert np.allclose(idx.ms2_precursor_mz, [100.0, 200.0, 300.0])
