"""Low-redshift cubic in the splined ``f_DE`` model.

``w0_transition`` is ``w(z=0)`` of a cubic from ``f_DE(0) = 1`` to the first
knot at ``z > 0``. The cubic is the same ramp as a binned ``f_DE``. Above
that knot the free nodes stay on their cubic spline.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

try:
    from cloelib.utils.constants import SPEED_OF_LIGHT
    from cloelib.cosmology.binned_fdez_cosmology import _first_bin_fde
    from cloelib.cosmology.splined_fdez_cosmology import (
        DESplinedDensityBackground,
        DESplinedDensityLinearPerturbations,
        fde_of_z,
        get_de_density,
    )
except ImportError as exc:  # pragma: no cover
    pytest.skip(str(exc), allow_module_level=True)


Z_FREE = np.array([0.5, 1.2, 2.0])
F_FREE = np.array([1.25, 0.85, 1.05])
Z_WITH_ANCHOR = np.concatenate(([0.0], Z_FREE))
F_WITH_ANCHOR = np.concatenate(([1.0], F_FREE))

COSMO = {
    "H0": 67.0,
    "Omega_cdm0": 0.27,
    "Omega_b0": 0.049,
    "Omega_k0": 0.0,
    "ns": 0.96,
    "As": 2.1e-9,
    "mnu": 0.0,
    "N_mnu": 0.0,
    "N_eff": 3.046,
}


def _slope(z0, z_i, fde_i, w0, side="central"):
    """One-sided or central ``df_DE/dz`` from :func:`fde_of_z`."""
    dz = 1.0e-6

    def f(z):
        return float(fde_of_z(z, z_i, fde_i, w0_transition=w0))

    if side == "left":
        return (1.5 * f(z0) - 2.0 * f(z0 - dz) + 0.5 * f(z0 - 2.0 * dz)) / dz
    if side == "right":
        return (-1.5 * f(z0) + 2.0 * f(z0 + dz) - 0.5 * f(z0 + 2.0 * dz)) / dz
    return (f(z0 + dz) - f(z0 - dz)) / (2.0 * dz)


def test_default_spline_is_unchanged():
    z = np.linspace(0.0, 2.0, 41)
    spl = CubicSpline(Z_WITH_ANCHOR, F_WITH_ANCHOR)
    got = fde_of_z(z, Z_WITH_ANCHOR, F_WITH_ANCHOR)
    np.testing.assert_allclose(got, spl(z))
    # No knot at z=0: the spline is held at the first node below its range.
    # That is the behaviour without the low-z cubic.
    held = fde_of_z(np.array([0.0, 0.2, 0.5]), Z_FREE, F_FREE)
    np.testing.assert_allclose(held, [F_FREE[0], F_FREE[0], F_FREE[0]])


def test_knot_at_zero_must_be_unity():
    with pytest.raises(ValueError, match="fde_i\\[0\\] must be 1"):
        fde_of_z(0.0, [0.0, 1.0], [1.2, 1.0], w0_transition=-0.8)


def test_transition_needs_a_positive_knot():
    with pytest.raises(ValueError, match="knot at z > 0"):
        fde_of_z(0.0, [0.0], [1.0], w0_transition=-1.0)


def test_ramp_matches_binned_cubic_and_fixes_origin():
    z1 = Z_FREE[0]
    f1 = F_FREE[0]
    w0 = -0.7
    # Flat continuation, so the binned ramp is the whole low-z model and the
    # plateau above z1.
    z_flat = np.array([0.0, z1, 1.5, 2.5])
    f_flat = np.array([1.0, f1, f1, f1])
    z = np.linspace(0.0, 2.0, 51)
    got = fde_of_z(z, z_flat, f_flat, w0_transition=w0)
    expected, _ = _first_bin_fde(z, z1, f1, w0)
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)
    assert float(fde_of_z(0.0, z_flat, f_flat, w0_transition=w0)) == pytest.approx(1.0)
    # df/dz(0) = 3(w0 + 1). w0=-0.7 -> 0.9.
    np.testing.assert_allclose(
        _slope(0.0, z_flat, f_flat, w0), 3.0 * (w0 + 1.0), atol=1e-6
    )
    np.testing.assert_allclose(
        _slope(z1, z_flat, f_flat, w0, side="left"), 0.0, atol=1e-6
    )


def test_w0_changes_only_the_ramp():
    z_below = np.linspace(0.0, Z_FREE[0], 25, endpoint=False)
    z_above = np.linspace(Z_FREE[0], Z_FREE[-1], 25)
    spl = CubicSpline(Z_FREE, F_FREE)
    low = fde_of_z(z_below, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=-1.3)
    high_a = fde_of_z(z_above, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=-1.3)
    high_b = fde_of_z(z_above, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=-0.4)
    np.testing.assert_allclose(high_a, spl(z_above))
    np.testing.assert_allclose(high_b, spl(z_above))
    assert not np.allclose(
        low, fde_of_z(z_below, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=-0.4)
    )
    # The ramp arrives flat, whatever slope the spline has just above z1.
    np.testing.assert_allclose(
        _slope(Z_FREE[0], Z_WITH_ANCHOR, F_WITH_ANCHOR, -0.4, side="left"),
        0.0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _slope(Z_FREE[0], Z_WITH_ANCHOR, F_WITH_ANCHOR, -0.4, side="right"),
        float(spl(Z_FREE[0], 1)),
        atol=1e-5,
    )


def test_anchor_knot_is_optional_when_the_ramp_is_on():
    z = np.linspace(0.0, 2.0, 40)
    with_anchor = fde_of_z(z, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=-0.6)
    without_anchor = fde_of_z(z, Z_FREE, F_FREE, w0_transition=-0.6)
    np.testing.assert_allclose(with_anchor, without_anchor)
    np.testing.assert_allclose(with_anchor[0], 1.0)


def test_flat_origin_and_unit_first_node_stays_one_up_to_z1():
    z1 = 0.4
    z = np.linspace(0.0, z1, 15)
    # Later nodes are free. With w(0)=-1 and f(z1)=1 the ramp is identically 1.
    got = fde_of_z(z, [0.0, z1, 1.0], [1.0, 1.0, 0.7], w0_transition=-1.0)
    np.testing.assert_allclose(got, np.ones_like(z))


def test_scalar_and_get_de_density_follow_fde_of_z():
    z = 0.2
    scalar = fde_of_z(z, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=-0.5)
    array = fde_of_z(np.array([z]), Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=-0.5)
    np.testing.assert_allclose(scalar, array[0])
    np.testing.assert_allclose(
        get_de_density(np.array([z, 1.0]), Z_FREE, F_FREE, w0_transition=-0.5),
        fde_of_z(np.array([z, 1.0]), Z_FREE, F_FREE, w0_transition=-0.5),
    )


def _background(w0):
    return DESplinedDensityBackground(
        COSMO, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=w0
    )


@pytest.mark.parametrize("w0", [None, -0.8])
def test_distances_do_not_depend_on_the_requested_redshifts(w0):
    """A single redshift is as accurate as a fine grid."""
    background = _background(w0)

    def inverse_hubble(z):
        fde = float(fde_of_z(z, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=w0))
        e2 = background.Omega_m0 * (1 + z) ** 3 + (1 - background.Omega_m0) * fde
        return SPEED_OF_LIGHT / 1000.0 / COSMO["H0"] / np.sqrt(e2)

    zs = np.array([1.65, 0.3, 3.0])
    knots = [z for z in Z_WITH_ANCHOR if z > 0.0]
    hubble = [SPEED_OF_LIGHT / 1000.0 / inverse_hubble(z) for z in zs]
    chi = [
        quad(inverse_hubble, 0.0, z, points=[k for k in knots if k < z] or None)[0]
        for z in zs
    ]
    np.testing.assert_allclose(background.hubble_parameter(zs), hubble, rtol=1e-8)
    np.testing.assert_allclose(background.comoving_distance(zs), chi, rtol=1e-8)
    for i, z in enumerate(zs):
        for single in (float(z), np.array([z])):
            np.testing.assert_allclose(
                background.hubble_parameter(single), hubble[i], rtol=1e-8
            )
            np.testing.assert_allclose(
                background.angular_diameter_distance(single),
                chi[i] / (1.0 + z),
                rtol=1e-8,
            )
    assert background.comoving_distance(0.0) == 0.0


def test_background_is_normalised_at_zero_and_w0_moves_the_ramp():
    flat = _background(-1.0)
    tilted = _background(-0.5)
    zs = np.array([0.0, 0.2, Z_FREE[0], 1.5])
    h_flat = flat.hubble_parameter(zs)
    h_tilted = tilted.hubble_parameter(zs)
    np.testing.assert_allclose(h_flat[0], COSMO["H0"])
    np.testing.assert_allclose(h_tilted[0], COSMO["H0"])
    np.testing.assert_allclose(flat.Omega_m(np.array([0.0])), flat.Omega_m0)
    np.testing.assert_allclose(tilted.Omega_m(np.array([0.0])), tilted.Omega_m0)
    # Inside the ramp H(z) knows about w(0). At and above the first free
    # knot, f_DE no longer depends on it.
    assert abs(h_flat[1] - h_tilted[1]) / COSMO["H0"] > 1.0e-3
    np.testing.assert_allclose(h_flat[2:], h_tilted[2:])
    chi_flat = flat.comoving_distance(np.linspace(0.05, 1.5, 30))
    chi_tilted = tilted.comoving_distance(np.linspace(0.05, 1.5, 30))
    assert np.max(np.abs(chi_flat - chi_tilted) / chi_flat) > 1.0e-4


def test_default_background_uses_the_full_spline():
    background = DESplinedDensityBackground(COSMO, Z_WITH_ANCHOR, F_WITH_ANCHOR)
    zs = np.linspace(0.0, 1.8, 12)
    spl = CubicSpline(Z_WITH_ANCHOR, F_WITH_ANCHOR)
    omega_m = background.Omega_m0
    e = np.sqrt(omega_m * (1.0 + zs) ** 3 + (1.0 - omega_m) * spl(zs))
    np.testing.assert_allclose(background.hubble_parameter(zs), e * COSMO["H0"])


def test_growth_samples_include_the_ramp():
    class _Base:
        def __init__(self):
            self.z = np.linspace(0.0, 2.0, 5)
            self.k = np.logspace(-3, 0, 8)
            self.background = SimpleNamespace(w0=-1.0, wa=0.0)

    flat = DESplinedDensityLinearPerturbations(_background(-1.0), _Base())
    tilted = DESplinedDensityLinearPerturbations(_background(-0.5), _Base())
    z_grid = 1.0 / np.linspace(1e-4, 1.0, 512) - 1.0
    np.testing.assert_allclose(
        flat.fde_vals,
        fde_of_z(z_grid, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=-1.0),
    )
    np.testing.assert_allclose(
        tilted.fde_vals,
        fde_of_z(z_grid, Z_WITH_ANCHOR, F_WITH_ANCHOR, w0_transition=-0.5),
    )
    # The ramp changes the expansion history, so the growth at low z moves.
    ks = np.array([0.01])
    d_flat = float(np.squeeze(flat.growth_factor(np.array([0.3]), ks)))
    d_tilted = float(np.squeeze(tilted.growth_factor(np.array([0.3]), ks)))
    assert abs(d_flat - d_tilted) > 1.0e-4
    np.testing.assert_allclose(flat.growth_factor(np.array([0.0]), ks), 1.0, atol=1e-6)
