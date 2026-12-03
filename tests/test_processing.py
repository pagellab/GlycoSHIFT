import numpy as np

from glycoshift.processing.merge import sum_centroid_spectra
from glycoshift.processing.xic import MzTolerance


def test_mz_tolerance_ppm_window() -> None:
    tol = MzTolerance(mode="ppm", value=10.0)
    lo, hi = tol.window(500.0)
    assert lo == 500.0 - 0.005
    assert hi == 500.0 + 0.005


def test_mz_tolerance_da_window() -> None:
    tol = MzTolerance(mode="da", value=0.2)
    lo, hi = tol.window(100.0)
    assert lo == 99.8
    assert hi == 100.2


def test_sum_centroid_spectra_bins_and_sums() -> None:
    mz1 = np.asarray([100.001, 200.005, 200.011])
    i1 = np.asarray([10.0, 3.0, 4.0])
    mz2 = np.asarray([100.004, 200.009])
    i2 = np.asarray([1.0, 2.0])

    mz_sum, i_sum = sum_centroid_spectra([mz1, mz2], [i1, i2], merge="bin", bin_width_mz=0.01)
    # With standard rounding, 200.005 rounds to 200.00 at 0.01 bin width.
    # 100.00 bin: 10 + 1
    # 200.00 bin: 3
    # 200.01 bin: 4 + 2
    assert np.allclose(mz_sum, np.asarray([100.00, 200.00, 200.01]))
    assert np.allclose(i_sum, np.asarray([11.0, 3.0, 6.0]))


def test_merge_centroid_peaks_greedy_merges_close_peaks_da() -> None:
    from glycoshift.processing.merge import merge_centroid_peaks_greedy

    mz = np.asarray([100.001, 100.004, 200.005, 200.011], dtype=float)
    inten = np.asarray([10.0, 1.0, 3.0, 4.0], dtype=float)
    mz_out, i_out = merge_centroid_peaks_greedy(mz, inten, tolerance=MzTolerance(mode="da", value=0.05))
    assert mz_out.size == 2
    assert np.isclose(i_out[0], 11.0)
    assert np.isclose(i_out[1], 7.0)
    assert np.isclose(mz_out[0], (100.001 * 10.0 + 100.004 * 1.0) / 11.0)
    assert np.isclose(mz_out[1], (200.005 * 3.0 + 200.011 * 4.0) / 7.0)


def test_merge_centroid_peaks_greedy_does_not_merge_distant_peaks() -> None:
    from glycoshift.processing.merge import merge_centroid_peaks_greedy

    mz = np.asarray([100.0, 100.2], dtype=float)
    inten = np.asarray([50.0, 40.0], dtype=float)
    mz_out, i_out = merge_centroid_peaks_greedy(mz, inten, tolerance=MzTolerance(mode="da", value=0.05))
    assert mz_out.size == 2
    assert np.allclose(mz_out, mz)
    assert np.allclose(i_out, inten)


def test_sum_centroid_spectra_greedy_merges_across_spectra() -> None:
    mz1 = np.asarray([100.001, 200.005], dtype=float)
    i1 = np.asarray([10.0, 3.0], dtype=float)
    mz2 = np.asarray([100.004, 200.011], dtype=float)
    i2 = np.asarray([1.0, 4.0], dtype=float)

    mz_sum, i_sum = sum_centroid_spectra(
        [mz1, mz2],
        [i1, i2],
        merge="greedy",
        tolerance=MzTolerance(mode="da", value=0.05),
    )
    assert mz_sum.size == 2
    assert np.isclose(i_sum[0], 11.0)
    assert np.isclose(i_sum[1], 7.0)


def test_merge_centroid_peaks_greedy_ppm_tolerance() -> None:
    from glycoshift.processing.merge import merge_centroid_peaks_greedy

    mz = np.asarray([1000.0, 1000.01], dtype=float)
    inten = np.asarray([5.0, 5.0], dtype=float)
    mz_out, i_out = merge_centroid_peaks_greedy(mz, inten, tolerance=MzTolerance(mode="ppm", value=20.0))
    assert mz_out.size == 1
    assert np.isclose(i_out[0], 10.0)
    assert np.isclose(mz_out[0], 1000.005)

    mz_far = np.asarray([1000.0, 1000.05], dtype=float)
    mz_out2, i_out2 = merge_centroid_peaks_greedy(mz_far, inten, tolerance=MzTolerance(mode="ppm", value=20.0))
    assert mz_out2.size == 2
    assert np.allclose(i_out2, inten)

