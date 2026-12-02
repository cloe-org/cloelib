"""Binned ``w(z)``: analytic ``f_DE``, background distances, and growth samples."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad

try:
    from cloelib.auxiliary.units import SPEED_OF_LIGHT
    from cloelib.cosmology.binned_wz_cosmology import (
        DEBinnedEoSBackground,
        DEBinnedEoSLinearPerturbations,
        get_de_density,
        get_de_density_i,
        get_z_bin,
    )
except ImportError as exc:  # pragma: no cover
    pytest.skip(str(exc), allow_module_level=True)


EDGES = np.array([0.0, 0.5, 1.5, 3.0])
W = np.array([-0.8, -1.1, -0.6])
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


def _piecewise_fde(z, edges, w):
    """``f_DE`` for piecewise-constant ``w``, continued with the last bin."""
    z = float(z)
    edges = np.asarray(edges, dtype=float)
    w = np.asarray(w, dtype=float)
    if z <= edges[0]:
        return ((1.0 + z) / (1.0 + edges[0])) ** (3.0 * (1.0 + w[0]))
    completed = 1.0
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        if z < right or i == len(w) - 1:
            return completed * ((1.0 + z) / (1.0 + left)) ** (3.0 * (1.0 + w[i]))
        completed *= ((1.0 + right) / (1.0 + left)) ** (3.0 * (1.0 + w[i]))
    return completed


def _background(w=W, edges=EDGES, cosmo=None):
    return DEBinnedEoSBackground(COSMO if cosmo is None else cosmo, edges, w)


def _lcdm_chi(z, omega_m, h0):
    integral = quad(
        lambda zp: 1.0 / np.sqrt(omega_m * (1.0 + zp) ** 3 + (1.0 - omega_m)),
        0.0,
        float(z),
        epsabs=1e-10,
    )[0]
    return integral * SPEED_OF_LIGHT / 1000.0 / h0


class _Base:
    def __init__(self):
        self.z = np.linspace(0.0, 2.0, 5)
        self.k = np.logspace(-3, 0, 8)
        self.background = SimpleNamespace(w0=-1.0, wa=0.0)


def test_bin_index_covers_edges_and_the_exterior():
    assert get_z_bin(-0.2, EDGES) == -1
    assert get_z_bin(0.0, EDGES) == 0
    assert get_z_bin(0.5, EDGES) == 1
    assert get_z_bin(3.0, EDGES) == 2
    assert get_z_bin(10.0, EDGES) == 2
    z = np.array([-0.2, 0.0, 0.5, 3.0, 10.0])
    np.testing.assert_array_equal(get_z_bin(z, EDGES), [-1, 0, 1, 2, 2])
    # A 0-d array is one redshift, same as a Python float.
    np.testing.assert_array_equal(get_z_bin(np.array(0.5), EDGES), 1)


def test_density_matches_the_piecewise_constant_integral():
    z = np.array([0.0, 0.2, 0.5, 1.0, 1.5, 2.5, 4.0])
    widths = np.diff(EDGES)
    centers = 0.5 * (EDGES[1:] + EDGES[:-1])
    got = get_de_density(z, EDGES, widths, centers, W)
    expected = np.array([_piecewise_fde(zi, EDGES, W) for zi in z])
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)
    for zi, value in zip(z, expected):
        np.testing.assert_allclose(
            get_de_density_i(float(zi), EDGES, widths, centers, W),
            value,
            rtol=0.0,
            atol=1e-12,
        )
    # w = -1 has no dark-energy evolution.
    ones = np.full(3, -1.0)
    np.testing.assert_allclose(
        get_de_density(z, EDGES, widths, centers, ones),
        np.ones_like(z),
    )


def test_background_lcdm_limit_and_bin_dependence():
    lcdm = _background(np.full(3, -1.0))
    zs = np.linspace(0.0, 2.0, 9)
    e = np.sqrt(lcdm.Omega_m0 * (1.0 + zs) ** 3 + (1.0 - lcdm.Omega_m0))
    np.testing.assert_allclose(lcdm.hubble_parameter(zs), e * COSMO["H0"])
    np.testing.assert_allclose(
        lcdm.hubble_parameter(zs, units="1/Mpc"),
        e * COSMO["H0"] / SPEED_OF_LIGHT * 1000.0,
    )
    chi = lcdm.comoving_distance(zs)
    np.testing.assert_allclose(chi[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        chi,
        [_lcdm_chi(zi, lcdm.Omega_m0, COSMO["H0"]) for zi in zs],
        rtol=1e-6,
    )
    # The returned array is a copy of the cache.
    chi[0] = 99.0
    np.testing.assert_allclose(lcdm.comoving_distance(zs)[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        lcdm.angular_diameter_distance(zs[1:]),
        lcdm.comoving_distance(zs[1:]) / (1.0 + zs[1:]),
    )
    np.testing.assert_allclose(lcdm.Omega_m(0.0), lcdm.Omega_m0)
    np.testing.assert_allclose(lcdm.Omega_m(np.array([0.0])), lcdm.Omega_m0)
    np.testing.assert_allclose(lcdm.Omega_b(0.0), lcdm.Omega_b0)

    early = _background(np.array([-0.8, -1.0, -1.0]))
    late = _background(np.array([-0.8, -0.5, -1.0]))
    # Same first bin, so distances agree inside it and diverge once w differs.
    np.testing.assert_allclose(
        early.comoving_distance(np.array([0.3])),
        late.comoving_distance(np.array([0.3])),
        rtol=1e-6,
    )
    assert abs(
        early.comoving_distance(np.array([2.0]))[0]
        - late.comoving_distance(np.array([2.0]))[0]
    ) > 1.0


def test_background_rejects_curvature_and_unknown_units():
    curved = dict(COSMO)
    curved["Omega_k0"] = 0.01
    background = _background(cosmo=curved)
    with pytest.raises(ValueError, match="Omega_k0"):
        background.transverse_comoving_distance(np.array([0.5]))
    with pytest.raises(ValueError, match="Unsupported units"):
        background.hubble_parameter(np.array([0.0]), units="Mpc")


def test_growth_samples_follow_the_bins():
    flat = DEBinnedEoSLinearPerturbations(_background(np.full(3, -1.0)), _Base())
    tilted = DEBinnedEoSLinearPerturbations(_background(W), _Base())
    z_grid = 1.0 / np.linspace(1e-4, 1.0, 512) - 1.0
    bins = np.maximum(get_z_bin(z_grid, EDGES), 0)
    np.testing.assert_allclose(tilted.w_vals, W[bins])
    np.testing.assert_allclose(flat.w_vals, -1.0)
    # Above the last edge the last bin is held. z_grid is descending.
    assert z_grid[0] > EDGES[-1]
    np.testing.assert_allclose(float(tilted.w_vals[0]), W[-1])
    ks = np.array([0.01])
    d_flat = float(np.squeeze(flat.growth_factor(np.array([0.4]), ks)))
    d_tilted = float(np.squeeze(tilted.growth_factor(np.array([0.4]), ks)))
    assert abs(d_flat - d_tilted) > 1.0e-4
    np.testing.assert_allclose(flat.growth_factor(np.array([0.0]), ks), 1.0, atol=1e-6)
    # LCDM growth rate today is order Omega_m^0.55, not zero and not 1.
    f0 = float(np.squeeze(flat.growth_rate(np.array([0.0]), ks)))
    assert 0.3 < f0 < 0.8
