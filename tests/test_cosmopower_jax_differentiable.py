"""JIT, gradients and agreement with the NumPy/SciPy prescription of CosmoPower-JAX."""

import importlib.util

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline

from cloelib.auxiliary.extrapolator import extend_logk2_power_law, extend_spectra
from cloelib.cosmology.cosmopower_jax_cosmology import (
    CosmoPowerJAXLCDMPerturbations as LCDM,
    CosmoPowerJAXwCDMPerturbations as WCDM,
    CosmoPowerJAXw0waCDMPerturbations as W0WA,
    CosmoPowerJAXLCDMCurvaturePerturbations as LCDM_CURVATURE,
    CosmoPowerJAXw0waCurvaturePerturbations as W0WA_CURVATURE,
    CosmoPowerJAXLCDMRunningIndexPerturbations as LCDM_RUNNING,
    CosmoPowerJAXw0waRunningIndexPerturbations as W0WA_RUNNING,
    _BilinearInterpolator,
    check_emulator_bounds,
)
from cloelib.cosmology.jax_cosmology import JAXBackground

needs_emulator = pytest.mark.skipif(
    importlib.util.find_spec("cosmopower_jax") is None,
    reason="cosmopower_jax not installed",
)
# ombh2, omch2, H0, ns, ln(1e10 As), mnu
THETA = np.array([0.0224, 0.12, 67.4, 0.965, np.log(21.0), 0.06])
# Construction redshifts exercise both the z = 0 insertion and the z > 5 extension.
REDSHIFTS = np.array([0.1, 0.7, 2.2, 4.7, 5.0, 5.5, 6.0])
# Queries reach outside the table, where both interpolators clamp.
Z_QUERY = np.array([-0.1, 0.0, 0.4, 1.5, 4.0, 5.3, 6.0, 7.0])
K_QUERY = np.geomspace(5e-5, 700.0, 61)
FAMILIES = (
    LCDM,
    WCDM,
    W0WA,
    LCDM_CURVATURE,
    W0WA_CURVATURE,
    LCDM_RUNNING,
    W0WA_RUNNING,
)
CLASSES = [
    getattr(family, sector)
    for family in FAMILIES
    for sector in ("Linear", "NonLinear", "NonLinearHalofit")
    if hasattr(family, sector)
]
EXTRA_FIDUCIAL = {"w0": -0.9, "wa": 0.2, "Omega_k0": 0.01, "alpha_s": 0.01}


def _extra_names(cls):
    names = tuple(cls._spec.params.values())
    return names + (("log10TAGN",) if cls._sector == "nonlinear" else ())


def _theta(cls, n_mnu=1):
    """THETA followed by the family's extra parameters (and log10 T_AGN)."""
    extra = [EXTRA_FIDUCIAL.get(name, 7.8) for name in _extra_names(cls)]
    return np.r_[THETA[:5], 0.06 * n_mnu, extra]


def _build(theta, cls, n_mnu=1, redshifts=REDSHIFTS):
    ob, oc, h0, ns, lnas, mnu = theta[:6]
    extra = dict(zip(_extra_names(cls), theta[6:]))
    feedback = extra.pop("log10TAGN", None)
    h2 = (h0 / 100) ** 2
    background = JAXBackground(
        H0=h0,
        Omega_b0=ob / h2,
        Omega_cdm0=oc / h2,
        As=jnp.exp(lnas) * 1e-10,
        ns=ns,
        mnu=mnu,
        N_mnu=n_mnu,
        gamma_MG=0.55,
        **{"w0": -1.0, "wa": 0.0, "Omega_k0": 0.0, "alpha_s": 0.0, **extra},
    )
    if cls._sector == "linear":
        return cls(background, redshifts)
    return cls(background, None, redshifts, log10TAGN=feedback)


@pytest.mark.parametrize("target", [[0.0, 0.5, 4.9], [0.0, 0.5, 4.9, 5.5, 6.0]])
def test_extension_matches_extend_spectra(target):
    k = np.geomspace(0.002, 20.0, 60)
    z = np.array([0.0, 0.5, 2.0, 4.9])
    spectra = 1e4 * k**0.96 / (1 + k) ** 3 / (1 + z[:, None]) ** 2
    reference = extend_spectra(
        k,
        z,
        spectra,
        True,
        option_wavenumber="logk2",
        option_redshift="power_law",
        option_cosmo="const",
        extrap_z=np.array(target),
        ns=0.965,
    )
    result = extend_logk2_power_law(k, z, spectra, np.array(target), 0.965)
    for ours, theirs in zip(result, reference):
        np.testing.assert_allclose(ours, theirs, rtol=1e-12)


def test_interpolator_matches_scipy_and_clamps():
    z, k = np.array([0.0, 0.3, 1.7, 6.0]), np.geomspace(1e-4, 500.0, 31)
    values = (1 + z[:, None]) ** -2 * (1 + k) ** -1
    reference = RectBivariateSpline(z, k, values, kx=1, ky=1)(Z_QUERY, K_QUERY)
    interpolator = _BilinearInterpolator(z, k, values)
    np.testing.assert_allclose(
        jax.jit(interpolator)(Z_QUERY, K_QUERY), reference, rtol=1e-14
    )


@needs_emulator
@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: f"{c._spec.prefix}-{c._sector}")
@pytest.mark.parametrize("n_mnu", [0, 1])
def test_matches_numpy_prescription_eager_and_jitted(cls, n_mnu):
    theta = _theta(cls, n_mnu)
    p = _build(theta, cls, n_mnu)

    # The NumPy/SciPy prescription applied to the same network output.
    emulator = p.cp_LIN if cls._sector == "linear" else p.cp_NONLIN
    params = {key: np.asarray(value) for key, value in p.params.items()}
    k, z, table = extend_spectra(
        np.asarray(emulator.modes),
        params["z"],
        np.asarray(emulator.predict(params)),
        True,
        option_wavenumber="logk2",
        option_redshift="power_law",
        option_cosmo="const",
        extrap_z=REDSHIFTS,
        ns=float(p.background.ns),
    )
    query = RectBivariateSpline(z, k, table, kx=1, ky=1)(Z_QUERY, K_QUERY)
    np.testing.assert_allclose(p.Pk, table, rtol=1e-12)
    np.testing.assert_allclose(
        p.matter_power_spectrum(Z_QUERY, K_QUERY), query, rtol=1e-12
    )

    # Parameters and query grids traced together.
    def outputs(theta, zs, ks):
        q = _build(theta, cls, n_mnu)
        return (
            q.matter_power_spectrum(zs, ks),
            q.matter_power_spectrum_cb(zs, ks),
            q.growth_factor(zs, ks),
            q.growth_rate(zs, ks),
            q.sigma8,
        )

    eager = outputs(theta, Z_QUERY, K_QUERY)
    jitted = jax.jit(outputs)(theta, Z_QUERY, K_QUERY)
    for a, b in zip(eager, jitted):
        np.testing.assert_allclose(b, a, rtol=1e-10)


@needs_emulator
@pytest.mark.parametrize(
    "cls", [f.NonLinear for f in FAMILIES], ids=lambda c: c._spec.prefix
)
def test_gradients_match_finite_differences(cls):
    theta = _theta(cls)

    def summaries(theta):
        p = _build(theta, cls)
        return jnp.stack(
            [
                jnp.log(p.matter_power_spectrum(Z_QUERY, K_QUERY)).sum(),
                jnp.log(p.matter_power_spectrum_cb(Z_QUERY, K_QUERY)).sum(),
                p.growth_rate(Z_QUERY).sum(),
            ]
        )

    derivative = jax.jit(jax.jacrev(summaries))(theta)
    steps = np.r_[1e-5, 1e-4, 1e-2, [1e-4] * (len(theta) - 3)]
    finite = [
        (summaries(theta + step * e) - summaries(theta - step * e)) / (2 * step)
        for step, e in zip(steps, np.eye(len(theta)))
    ]
    # Finite differences carry truncation and cancellation error.
    np.testing.assert_allclose(derivative, np.array(finite).T, rtol=5e-4, atol=2e-5)
    # Every parameter, the family's extras included, moves P(k).
    assert np.all(np.asarray(derivative[0]) != 0)


@needs_emulator
def test_rejects_nonincreasing_construction_redshifts():
    with pytest.raises(ValueError, match="strictly increasing"):
        _build(THETA, LCDM.NonLinear, redshifts=np.array([0.0, 1.0, 0.7, 5.5]))


def test_bounds_check_skips_traced_values():
    with pytest.raises(ValueError, match="H0 out of emulator range"):
        check_emulator_bounds({"H0": 150.0})

    def checked(h0):
        check_emulator_bounds({"H0": h0})
        return h0

    assert jax.jit(checked)(150.0) == 150.0
