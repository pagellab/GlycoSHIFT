import pytest

from glycoshift.processing.feature_pairs import feature_mass, find_feature_pairs
from glycoshift.processing.features import Feature


def _feat(*, mz: float, rt_mean: float, max_i: float, area: float, z: int | None) -> Feature:
    # Minimal valid Feature; RT bounds don't matter for pair logic beyond rt_mean.
    return Feature(
        mz=float(mz),
        mz_min=float(mz - 0.05),
        mz_max=float(mz + 0.05),
        rt_min=float(rt_mean - 1.0),
        rt_max=float(rt_mean + 1.0),
        rt_mean=float(rt_mean),
        max_intensity=float(max_i),
        area=float(area),
        charge=z,
    )


def test_feature_mass_z2_uses_requested_formula() -> None:
    # Mass = mz*abs(z) + proton_mass*z
    mz = 100.0
    m = feature_mass(mz=mz, z=2)
    assert m == pytest.approx(mz * 2.0 + 1.007276466812 * 2.0)


def test_find_feature_pairs_normalizes_i_lower_mass_and_ratio_is_j_over_i() -> None:
    # Construct a pair with delta mass 14 where one is z=2.
    # Pick mz so that computed masses differ by exactly 14.
    a = _feat(mz=200.0, rt_mean=10.0, max_i=10.0, area=10.0, z=1)
    ma = feature_mass(mz=a.mz, z=a.charge)
    b_mass = ma + 14.0
    # For z=2: mz = (mass - proton*z)/abs(z)
    b_mz = (b_mass - 1.007276466812 * 2.0) / 2.0
    b = _feat(mz=b_mz, rt_mean=11.0, max_i=20.0, area=20.0, z=2)

    pairs = find_feature_pairs(
        [b, a],  # reversed order on purpose
        delta_mass=14.0,
        delta_mass_tol=1e-6,
        rt_mean_max_s=60.0,
        abundance_metric="max_i",
        abundance_ratio_max=10.0,
    )
    assert len(pairs) == 1
    p = pairs[0]
    assert p.mass_i == pytest.approx(min(ma, feature_mass(mz=b.mz, z=b.charge)))
    assert p.mass_j == pytest.approx(max(ma, feature_mass(mz=b.mz, z=b.charge)))
    assert p.delta_mass == pytest.approx(14.0)
    # ratio must be j/i after normalization, so 20/10 = 2
    assert p.abundance_ratio == pytest.approx(2.0)

