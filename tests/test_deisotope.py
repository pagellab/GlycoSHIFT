import numpy as np

from glycoshift.processing.deisotope import DeisotopeParams, MzTol, deisotope_centroid


def test_deisotope_charge1_sums_isotopes_into_mono() -> None:
    # Mono at 100, isotopes at +1.003.. and +2.006..
    mz = np.array([100.0, 101.0033548378, 102.0067096756, 150.0], dtype=float)
    inten = np.array([10.0, 3.0, 1.0, 7.0], dtype=float)
    out_mz, out_i = deisotope_centroid(
        mz,
        inten,
        params=DeisotopeParams(
            charges=(1,),
            mz_tol=MzTol(mode="da", value=0.01),
            max_isotopes=3,
            min_isotope_ratio=0.0,
        ),
    )
    assert np.allclose(out_mz, np.array([100.0, 150.0], dtype=float))
    assert np.allclose(out_i, np.array([14.0, 7.0], dtype=float))


def test_deisotope_charge2_spacing() -> None:
    dm = 1.0033548378 / 2.0
    mz = np.array([200.0, 200.0 + dm, 200.0 + 2 * dm], dtype=float)
    inten = np.array([5.0, 2.0, 2.0], dtype=float)
    out_mz, out_i = deisotope_centroid(
        mz,
        inten,
        params=DeisotopeParams(
            charges=(2,),
            mz_tol=MzTol(mode="da", value=0.01),
            max_isotopes=3,
            min_isotope_ratio=0.0,
        ),
    )
    assert np.allclose(out_mz, np.array([200.0], dtype=float))
    assert np.allclose(out_i, np.array([9.0], dtype=float))

