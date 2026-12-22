"""Splined ``w(z)``: the spline, the density integral, and growth samples."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicSpline

try:
    from cloelib.utils.constants import SPEED_OF_LIGHT
    from cloelib.cosmology.splined_wz_cosmology import (
        DESplinedEoSBackground,
        DESplinedEoSLinearPerturbations,
        get_de_density,
        w_of_z,
    )
except ImportError as exc:  # pragma: no cover
    pytest.skip(str(exc), allow_module_level=True)


Z_I = np.array([0.0, 0.5, 1.2, 2.0])
W_I = np.array([-0.9, -0.7, -1.2, -0.8])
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


def _quad_fde(z, z_i, w_i):
    """``f_DE`` from integrating the continuous spline, anchored at ``z = 0``."""

    def integrand(zp):
        return (1.0 + float(w_of_z(zp, z_i, w_i))) / (1.0 + zp)

    return np.exp(3.0 * quad(integrand, 0.0, float(z), epsabs=1e-10)[0])


def _background(w_i=W_I, z_i=Z_I, cosmo=None):
    return DESplinedEoSBackground(COSMO if cosmo is None else cosmo, z_i, w_i)


class _Base:
    def __init__(self):
        self.z = np.linspace(0.0, 2.0, 5)
        self.k = np.logspace(-3, 0, 8)
        self.background = SimpleNamespace(w0=-1.0, wa=0.0)


def test_w_of_z_is_the_clipped_cubic_spline():
    spl = CubicSpline(Z_I, W_I)
    z = np.linspace(0.0, 2.0, 25)
    np.testing.assert_allclose(w_of_z(z, Z_I, W_I), spl(z))
    # Outside the knots, w stays at the endpoint values.
    outside = w_of_z(np.array([-0.4, 0.0, 3.5]), Z_I, W_I)
    np.testing.assert_allclose(outside, [W_I[0], W_I[0], W_I[-1]])
    np.testing.assert_allclose(w_of_z(0.5, Z_I, W_I), W_I[1])


def test_density_integral_is_anchored_and_matches_constant_w():
    # Anchored at z = 0 whichever redshifts are requested, in any order.
    z_any = np.array([1.7, 0.4, 0.0, 3.5])
    expected = [_quad_fde(zi, Z_I, W_I) for zi in z_any]
    np.testing.assert_allclose(get_de_density(z_any, Z_I, W_I), expected, rtol=1e-8)
    for zi, value in zip(z_any, expected):
        np.testing.assert_allclose(get_de_density(zi, Z_I, W_I), value, rtol=1e-8)

    z = np.linspace(0.0, 2.0, 2001)
    for w0 in (-1.0, -0.7):
        got = get_de_density(z, Z_I, np.full(Z_I.shape, w0))
        np.testing.assert_allclose(got, (1.0 + z) ** (3.0 * (1.0 + w0)), rtol=1e-6)
    # The sampled integral of a varying spline tracks the continuous integral.
    sampled = get_de_density(z, Z_I, W_I)
    at = np.array([0.3, 0.8, 1.5, 2.0])
    np.testing.assert_allclose(
        np.interp(at, z, sampled),
        [_quad_fde(zi, Z_I, W_I) for zi in at],
        rtol=1e-4,
    )


def test_background_uses_an_integral_from_redshift_zero():
    lcdm = _background(np.full(Z_I.shape, -1.0))
    zs = np.linspace(0.0, 1.5, 400)
    e = np.sqrt(lcdm.Omega_m0 * (1.0 + zs) ** 3 + (1.0 - lcdm.Omega_m0))
    np.testing.assert_allclose(lcdm.hubble_parameter(zs), e * COSMO["H0"])
    np.testing.assert_allclose(lcdm.Omega_m(np.array([0.0])), lcdm.Omega_m0)
    chi = lcdm.comoving_distance(zs)
    np.testing.assert_allclose(chi[0], 0.0, atol=1e-12)
    reference = np.array(
        [
            quad(
                lambda zp: 1.0
                / np.sqrt(lcdm.Omega_m0 * (1.0 + zp) ** 3 + (1.0 - lcdm.Omega_m0)),
                0.0,
                float(zi),
                epsabs=1e-10,
            )[0]
            * SPEED_OF_LIGHT
            / 1000.0
            / COSMO["H0"]
            for zi in zs[::40]
        ]
    )
    np.testing.assert_allclose(chi[::40], reference, rtol=1e-4)
    np.testing.assert_allclose(
        lcdm.angular_diameter_distance(zs[1:]),
        chi[1:] / (1.0 + zs[1:]),
    )

    background = _background()
    # Hubble agrees with f_DE integrated from 0.
    h_zs = np.linspace(0.0, 1.8, 20)
    fde = get_de_density(h_zs, Z_I, W_I)
    e = np.sqrt(
        background.Omega_m0 * (1.0 + h_zs) ** 3 + (1.0 - background.Omega_m0) * fde
    )
    np.testing.assert_allclose(background.hubble_parameter(h_zs), e * COSMO["H0"])
    # A different knot moves H(z) and the comoving distance.
    other = _background(np.array([-1.4, -0.7, -1.2, -0.8]))
    h_here = background.hubble_parameter(h_zs)
    h_there = other.hubble_parameter(h_zs)
    assert abs(h_here[2] - h_there[2]) > 0.1
    chi_a = background.comoving_distance(np.array([1.0]))
    chi_b = other.comoving_distance(np.array([1.0]))
    assert abs(chi_a[0] - chi_b[0]) / chi_a[0] > 1e-3


def test_distances_do_not_depend_on_the_requested_redshifts():
    """A single redshift is as accurate as a fine grid."""
    background = _background()

    def inverse_hubble(z):
        fde = _quad_fde(z, Z_I, W_I)
        e2 = background.Omega_m0 * (1 + z) ** 3 + (1 - background.Omega_m0) * fde
        return SPEED_OF_LIGHT / 1000.0 / COSMO["H0"] / np.sqrt(e2)

    zs = np.array([1.65, 0.3, 3.0])
    knots = [z for z in Z_I if z > 0.0]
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


def test_background_rejects_curvature_and_unknown_units():
    curved = dict(COSMO)
    curved["Omega_k0"] = 0.01
    background = _background(cosmo=curved)
    with pytest.raises(ValueError, match="Omega_k0"):
        background.transverse_comoving_distance(np.array([0.4]))
    with pytest.raises(ValueError, match="Unsupported units"):
        _background().hubble_parameter(np.array([0.0]), units="Mpc")


def test_growth_samples_follow_the_spline():
    flat = DESplinedEoSLinearPerturbations(
        _background(np.full(Z_I.shape, -1.0)), _Base()
    )
    tilted = DESplinedEoSLinearPerturbations(_background(), _Base())
    z_grid = 1.0 / np.linspace(1e-4, 1.0, 512) - 1.0
    np.testing.assert_allclose(tilted.w_vals, w_of_z(z_grid, Z_I, W_I))
    # Past the last knot the spline is held, including the early-time samples.
    assert z_grid[0] > Z_I[-1]
    np.testing.assert_allclose(float(tilted.w_vals[0]), W_I[-1])
    np.testing.assert_allclose(flat.w_vals, -1.0)
    ks = np.array([0.01])
    d_flat = float(np.squeeze(flat.growth_factor(np.array([0.4]), ks)))
    d_tilted = float(np.squeeze(tilted.growth_factor(np.array([0.4]), ks)))
    assert abs(d_flat - d_tilted) > 1.0e-4
    np.testing.assert_allclose(
        tilted.growth_factor(np.array([0.0]), ks), 1.0, atol=1e-6
    )
