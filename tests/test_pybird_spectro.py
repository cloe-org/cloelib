"""Unit tests for the PyBird SpectroPower interface."""

from types import SimpleNamespace

import numpy as np
import pytest

# Skipped when PyBird is missing or cannot be initialised (e.g. a release without
# the PBJ basis): the module raises ImportError at import in both cases
PyBird_spectro = pytest.importorskip(
    "cloelib.observables.spectro.PyBird_spectro", exc_type=ImportError
)

from cloelib.cosmology.camb_cosmology import (  # noqa: E402
    CAMBBackground,
    CAMBLinearPerturbations,
)

MARG_TERMS = PyBird_spectro.MARG_TERMS
PyBirdSpectroPower = PyBird_spectro.PyBirdSpectroPower

H0 = 67.7
h = H0 / 100.0
Z = 1.0

BACKGROUND_KWARGS = dict(
    H0=H0,
    Omega_b0=0.022 / h**2,
    Omega_cdm0=0.12 / h**2,
    Omega_k0=0.0,
    As=2e-9,
    ns=0.96,
    alpha_s=0.0,
    mnu=0.0,
    w0=-1.0,
    wa=0.0,
    gamma_MG=0.0,
    N_mnu=0,
)

# Biases and counterterms in the PBJ convention, counterterms in Mpc^2 (ck4 in Mpc^4)
NUISANCE_PARAMETERS = dict(
    b1=1.5, b2=0.5, bG2=-0.2, bG3=0.1, c0=1.0, c2=0.5, c4=0.2, ck4=0.5
)

K = np.linspace(0.02, 0.3, 15)  # [1/Mpc]
MU = np.linspace(0.0, 1.0, 5)


@pytest.fixture(scope="module")
def background():
    return CAMBBackground(**BACKGROUND_KWARGS)


@pytest.fixture(scope="module")
def linear_perturbations(background):
    return CAMBLinearPerturbations(background, np.array([Z]))


@pytest.fixture(scope="module")
def spectro_power(linear_perturbations):
    return PyBirdSpectroPower(linear_perturbations, NUISANCE_PARAMETERS, redshift=Z)


def test_pk2d_rsd_shape_and_finite(spectro_power):
    pk = spectro_power.Pk2d_rsd(K, MU)
    assert pk.shape == (K.size, MU.size)
    assert np.all(np.isfinite(pk))
    # Large scales, transverse to the line of sight: the power must be positive
    assert np.all(pk[:5, 0] > 0)


def test_pk2d_rsd_on_2d_k_mesh(spectro_power):
    """A 2D k mesh (one k per mu, as with AP distortions) matches the 1D result."""
    k_mesh = np.repeat(K[:, None], MU.size, axis=1)
    np.testing.assert_allclose(
        spectro_power.Pk2d_rsd(k_mesh, MU), spectro_power.Pk2d_rsd(K, MU), rtol=1e-12
    )
    with pytest.raises(ValueError):
        spectro_power.Pk2d_rsd(k_mesh, MU[:-1])


@pytest.mark.parametrize("term", list(MARG_TERMS))
def test_marginalised_terms_are_derivatives(linear_perturbations, spectro_power, term):
    """P(k, mu) is linear in the analytically-marginalised parameters, and each
    term of Pk2d_term_rsd is its derivative (including units and sign conventions)."""
    delta = 0.3
    shifted = {**NUISANCE_PARAMETERS, term: NUISANCE_PARAMETERS[term] + delta}
    pk_shifted = PyBirdSpectroPower(linear_perturbations, shifted, redshift=Z)
    difference = pk_shifted.Pk2d_rsd(K, MU) - spectro_power.Pk2d_rsd(K, MU)
    template = spectro_power.Pk2d_term_rsd(K, MU, [term])[0]
    np.testing.assert_allclose(
        difference, delta * template, rtol=1e-6, atol=1e-8 * np.abs(template).max()
    )


def test_term_order_follows_term_list(spectro_power):
    both = spectro_power.Pk2d_term_rsd(K, MU, ["c2", "bG3"])
    assert both.shape == (2, K.size, MU.size)
    np.testing.assert_array_equal(
        both[0], spectro_power.Pk2d_term_rsd(K, MU, ["c2"])[0]
    )
    np.testing.assert_array_equal(
        both[1], spectro_power.Pk2d_term_rsd(K, MU, ["bG3"])[0]
    )


def test_unknown_term_raises(spectro_power):
    with pytest.raises(ValueError):
        spectro_power.Pk2d_term_rsd(K, MU, ["b1"])


def test_k_range_warning(spectro_power):
    with pytest.warns(UserWarning):
        spectro_power.Pk2d_rsd(np.array([0.1, 2.0 * spectro_power.kmax]), MU)


def test_uses_cdm_baryon_power_spectrum(linear_perturbations):
    """Galaxies trace cdm+baryons: the total-matter spectrum must not be used."""

    class CbOnly:
        def __init__(self, perturbations):
            self._perturbations = perturbations

        def __getattr__(self, name):
            if name == "matter_power_spectrum":
                raise AssertionError("total-matter power spectrum used")
            return getattr(self._perturbations, name)

    reference = PyBirdSpectroPower(linear_perturbations, NUISANCE_PARAMETERS, Z)
    cb_only = PyBirdSpectroPower(CbOnly(linear_perturbations), NUISANCE_PARAMETERS, Z)
    np.testing.assert_array_equal(cb_only.Pk2d_rsd(K, MU), reference.Pk2d_rsd(K, MU))


def test_redshift_not_computed_raises(linear_perturbations):
    with pytest.raises(AssertionError):
        PyBirdSpectroPower(linear_perturbations, NUISANCE_PARAMETERS, redshift=1.5)


@pytest.mark.parametrize("missing", ["bG3", "ck4"])
def test_missing_nuisance_parameter_raises(linear_perturbations, missing):
    parameters = {
        key: value for key, value in NUISANCE_PARAMETERS.items() if key != missing
    }
    with pytest.raises(KeyError):
        PyBirdSpectroPower(linear_perturbations, parameters, redshift=Z)


def test_class_parameters_massive_neutrinos():
    """Massive neutrinos are passed to CLASS as N_mnu degenerate species."""
    background = CAMBBackground(**{**BACKGROUND_KWARGS, "mnu": 0.06, "N_mnu": 1})
    params = PyBirdSpectroPower._class_parameters(
        SimpleNamespace(background=background), Z
    )
    assert params["N_ncdm"] == 1
    assert float(params["m_ncdm"]) == pytest.approx(0.06)
    assert params["N_ur"] == pytest.approx(background.N_eff - 1.0132)

    massless = PyBirdSpectroPower._class_parameters(
        SimpleNamespace(background=CAMBBackground(**BACKGROUND_KWARGS)), Z
    )
    assert "N_ncdm" not in massless


def test_mg_requires_mg_model(background):
    with pytest.raises(KeyError):
        PyBirdSpectroPower(
            background, NUISANCE_PARAMETERS, Z, mg_settings={"logOmegarc": -1.0}
        )


def test_mg_background_input_matches_perturbations(background, linear_perturbations):
    """Beyond LCDM PyBird runs CLASS itself: passing only the Background gives the
    same result as passing the perturbations."""
    mg_settings = {"mg_model": "nDGP", "logOmegarc": -1.0}
    try:
        from_perturbations = PyBirdSpectroPower(
            linear_perturbations, NUISANCE_PARAMETERS, Z, mg_settings=mg_settings
        )
    except Exception as error:  # the released pybird-lss has no nDGP
        pytest.skip(f"PyBird without beyond-LCDM models: {error}")
    from_background = PyBirdSpectroPower(
        background, NUISANCE_PARAMETERS, Z, mg_settings=mg_settings
    )
    np.testing.assert_array_equal(
        from_background.Pk2d_rsd(K, MU), from_perturbations.Pk2d_rsd(K, MU)
    )
    # Back to LCDM afterwards: the shared Correlator is reset to the LCDM setup
    lcdm = PyBirdSpectroPower(linear_perturbations, NUISANCE_PARAMETERS, Z)
    assert PyBird_spectro._current_config == PyBird_spectro.PYBIRD_CONFIG
    assert np.all(np.isfinite(lcdm.Pk2d_rsd(K, MU)))
