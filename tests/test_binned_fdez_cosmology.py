"""Binned ``f_DE``: the low-z cubic, stepped and smoothed bins, and growth."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad

try:
    from cloelib.utils.constants import SPEED_OF_LIGHT
    from cloelib.cosmology.binned_fdez_cosmology import (
        DEBinnedDensityBackground,
        DEBinnedDensityLinearPerturbations,
        _first_bin_fde,
        get_de_density,
        get_de_density_i,
        get_z_bin,
    )
except ImportError as exc:  # pragma: no cover
    pytest.skip(str(exc), allow_module_level=True)


EDGES = np.array([0.0, 1.0, 2.0, 3.0])
FDE = np.array([1.2, 0.8, 1.1])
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


def _smoothstep(x):
    return x * x * (3.0 - 2.0 * x)


def _background(
    fde=FDE, edges=EDGES, fde_transition=0.0, w0_transition=-1.0, cosmo=None
):
    return DEBinnedDensityBackground(
        COSMO if cosmo is None else cosmo,
        edges,
        fde,
        fde_transition=fde_transition,
        w0_transition=w0_transition,
    )


def _slope(z0, edges, fde, w0, transition=0.0):
    dz = 1.0e-6

    def f(z):
        return float(get_de_density(z, edges, fde, transition, w0))

    return (f(z0 + dz) - f(z0 - dz)) / (2.0 * dz)


class _Base:
    def __init__(self):
        self.z = np.linspace(0.0, 2.0, 5)
        self.k = np.logspace(-3, 0, 8)
        self.background = SimpleNamespace(w0=-1.0, wa=0.0)


def test_bin_index():
    assert get_z_bin(0.0, EDGES) == 0
    assert get_z_bin(1.0, EDGES) == 1
    assert get_z_bin(3.0, EDGES) == 2
    assert get_z_bin(5.0, EDGES) == 2
    assert get_z_bin(-0.1, EDGES) == -1
    z = np.array([0.0, 1.0, 3.0, 5.0, -0.1])
    np.testing.assert_array_equal(get_z_bin(z, EDGES), [0, 1, 2, 2, -1])


def test_first_bin_cubic_matches_its_boundary_conditions():
    z1 = 0.5
    f1 = 1.3
    w0 = -0.6
    z = np.linspace(0.0, 1.0, 21)
    fde, dfdz = _first_bin_fde(z, z1, f1, w0)
    np.testing.assert_allclose(fde[0], 1.0)
    np.testing.assert_allclose(fde[z >= z1], f1)
    np.testing.assert_allclose(dfdz[0], 3.0 * (w0 + 1.0))
    np.testing.assert_allclose(dfdz[z >= z1], 0.0, atol=1e-12)
    # w0 = -1 is the smoothstep from 1 to f1.
    x = np.clip(z / z1, 0.0, 1.0)
    smooth, _ = _first_bin_fde(z, z1, f1, -1.0)
    np.testing.assert_allclose(smooth, 1.0 + (f1 - 1.0) * _smoothstep(x))


def test_steps_plateaus_and_the_low_z_ramp():
    z1 = 0.5 * (EDGES[0] + EDGES[1])
    w0 = -0.75
    z = np.array([0.0, 0.2, z1, 0.75, 1.0, 1.6, 2.5, 4.0])
    got = get_de_density(z, EDGES, FDE, fde_transition=0.0, w0_transition=w0)
    ramp, _ = _first_bin_fde(z, z1, FDE[0], w0)
    expected = np.array(
        [
            ramp[0],
            ramp[1],
            FDE[0],
            FDE[0],
            FDE[1],
            FDE[1],
            FDE[2],
            FDE[2],
        ]
    )
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(get_de_density_i(0.2, EDGES, FDE, 0.0, w0), got[1])
    np.testing.assert_allclose(
        get_de_density(0.2, EDGES, FDE, 0.0, w0),
        got[1],
    )
    np.testing.assert_allclose(_slope(0.0, EDGES, FDE, w0), 3.0 * (w0 + 1.0), atol=1e-6)
    # Flat arrival at the centre of the first bin, then a constant plateau.
    np.testing.assert_allclose(_slope(z1, EDGES, FDE, w0), 0.0, atol=1e-5)
    # Unit amplitude and a flat origin leave f_DE identically 1.
    np.testing.assert_allclose(
        get_de_density(np.linspace(0.0, 3.0, 13), EDGES, np.ones(3), 0.0, -1.0),
        1.0,
    )


def test_transition_blends_the_narrower_adjacent_bin():
    # Unequal bins: the join at z = 1 uses half the narrower neighbour.
    edges = np.array([0.0, 1.0, 1.4, 3.0])
    fde = np.array([1.3, 0.7, 1.05])
    transition = 1.0
    half = 0.5 * transition * min(1.0 - 0.0, 1.4 - 1.0)
    assert half == pytest.approx(0.2)
    z_edge = 1.0
    left = get_de_density(z_edge - half, edges, fde, transition, -1.0)
    mid = get_de_density(z_edge, edges, fde, transition, -1.0)
    right = get_de_density(z_edge + half - 1e-10, edges, fde, transition, -1.0)
    np.testing.assert_allclose(left, fde[0])
    np.testing.assert_allclose(mid, 0.5 * (fde[0] + fde[1]))
    np.testing.assert_allclose(right, fde[1], atol=1e-6)
    # Outside every window the bins are still the plateaus.
    np.testing.assert_allclose(
        get_de_density(0.6, edges, fde, transition, -1.0), fde[0]
    )
    np.testing.assert_allclose(
        get_de_density(2.2, edges, fde, transition, -1.0), fde[2]
    )
    with pytest.raises(ValueError, match="fde_transition"):
        get_de_density(0.2, edges, fde, fde_transition=1.5)
    with pytest.raises(ValueError, match="fde_transition"):
        get_de_density(0.2, edges, fde, fde_transition=-0.1)


def test_background_normalisation_distances_and_parameters():
    with pytest.raises(ValueError, match="first bin"):
        _background(edges=np.array([0.0]))
    with pytest.raises(ValueError, match="fde_transition"):
        _background(fde_transition=2.0)

    lcdm = _background(np.ones(3), w0_transition=-1.0)
    zs = np.linspace(0.0, 2.0, 9)
    e = np.sqrt(lcdm.Omega_m0 * (1.0 + zs) ** 3 + (1.0 - lcdm.Omega_m0))
    np.testing.assert_allclose(lcdm.hubble_parameter(zs), e * COSMO["H0"])
    chi = lcdm.comoving_distance(zs)
    reference = [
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
        for zi in zs
    ]
    np.testing.assert_allclose(chi, reference, rtol=1e-6)
    chi[0] = 50.0
    np.testing.assert_allclose(lcdm.comoving_distance(zs)[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        lcdm.angular_diameter_distance(zs[1:]),
        lcdm.comoving_distance(zs[1:]) / (1.0 + zs[1:]),
    )

    flat = _background(w0_transition=-1.0)
    tilted = _background(w0_transition=-0.5)
    z1 = flat.zbin_centers[0]
    h_flat = flat.hubble_parameter(np.array([0.0, 0.2, z1, 1.7]))
    h_tilted = tilted.hubble_parameter(np.array([0.0, 0.2, z1, 1.7]))
    np.testing.assert_allclose(h_flat[0], COSMO["H0"])
    np.testing.assert_allclose(h_tilted[0], COSMO["H0"])
    np.testing.assert_allclose(flat.Omega_m(np.array([0.0])), flat.Omega_m0)
    assert abs(h_flat[1] - h_tilted[1]) / COSMO["H0"] > 1e-3
    # At and above the first-bin centre, f_DE is the bin table.
    np.testing.assert_allclose(h_flat[2:], h_tilted[2:])
    chi_flat = flat.comoving_distance(np.array([1.5]))
    chi_tilted = tilted.comoving_distance(np.array([1.5]))
    assert abs(chi_flat[0] - chi_tilted[0]) / chi_flat[0] > 1e-4

    stepped = _background(fde_transition=0.0)
    smooth = _background(fde_transition=0.5)
    # Deep inside a bin the smoothstep window has not started.
    np.testing.assert_allclose(
        stepped.hubble_parameter(np.array([1.5])),
        smooth.hubble_parameter(np.array([1.5])),
    )
    # On the edge the two prescriptions disagree.
    assert (
        abs(
            stepped.hubble_parameter(np.array([1.0]))[0]
            - smooth.hubble_parameter(np.array([1.0]))[0]
        )
        > 1e-3
    )


def test_background_rejects_curvature_and_unknown_units():
    curved = dict(COSMO)
    curved["Omega_k0"] = -0.01
    background = _background(cosmo=curved)
    with pytest.raises(ValueError, match="Omega_k0"):
        background.transverse_comoving_distance(np.array([0.5]))
    with pytest.raises(ValueError, match="Unsupported units"):
        background.hubble_parameter(np.array([0.0]), units="Mpc")


def test_growth_samples_include_the_ramp_and_the_transition():
    flat = DEBinnedDensityLinearPerturbations(_background(w0_transition=-1.0), _Base())
    tilted = DEBinnedDensityLinearPerturbations(
        _background(w0_transition=-0.5), _Base()
    )
    smooth = DEBinnedDensityLinearPerturbations(
        _background(fde_transition=0.5, w0_transition=-1.0), _Base()
    )
    z_grid = 1.0 / np.linspace(1e-4, 1.0, 512) - 1.0
    np.testing.assert_allclose(
        flat.fde_vals,
        get_de_density(z_grid, EDGES, FDE, 0.0, -1.0),
    )
    np.testing.assert_allclose(
        tilted.fde_vals,
        get_de_density(z_grid, EDGES, FDE, 0.0, -0.5),
    )
    np.testing.assert_allclose(
        smooth.fde_vals,
        get_de_density(z_grid, EDGES, FDE, 0.5, -1.0),
    )
    ks = np.array([0.01])
    d_flat = float(np.squeeze(flat.growth_factor(np.array([0.3]), ks)))
    d_tilted = float(np.squeeze(tilted.growth_factor(np.array([0.3]), ks)))
    assert abs(d_flat - d_tilted) > 1.0e-4
    np.testing.assert_allclose(flat.growth_factor(np.array([0.0]), ks), 1.0, atol=1e-6)
