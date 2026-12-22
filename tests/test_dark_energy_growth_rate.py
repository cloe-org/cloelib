"""``growth_rate`` of the binned and splined dark energy perturbations."""

import numpy as np
import pytest

try:
    from cloelib.cosmology import (
        binned_fdez_cosmology,
        binned_wz_cosmology,
        splined_fdez_cosmology,
        splined_wz_cosmology,
    )
    from cloelib.cosmology.camb_cosmology import CAMBBackground
    from cloelib.cosmology.HMcode2020Emu_cosmology import HMemuLinearPerturbations
except ImportError as exc:  # pragma: no cover
    pytest.skip(str(exc), allow_module_level=True)


COSMO = {
    "H0": 67.0,
    "Omega_cdm0": 0.27,
    "Omega_b0": 0.049,
    "Omega_k0": 0.0,
    "ns": 0.96,
    "As": 2.1e-9,
    "mnu": 0.06,
    "N_mnu": 1,
}
W0 = -0.9
REDSHIFTS = np.linspace(0.0, 2.5, 50)
EDGES = np.linspace(0.0, 3.0, 31)
CENTRES = 0.5 * (EDGES[1:] + EDGES[:-1])
KNOTS = np.linspace(0.0, 3.0, 12)


def _fde(z):
    return (1.0 + z) ** (3.0 * (1.0 + W0))


# Module, class prefix, nodes, values for a constant w = W0, options
MODELS = {
    "binned_w": (binned_wz_cosmology, "DEBinnedEoS", EDGES, np.full(30, W0), {}),
    "binned_fde": (
        binned_fdez_cosmology,
        "DEBinnedDensity",
        EDGES,
        _fde(CENTRES),
        {"fde_transition": 1.0, "w0_transition": W0},
    ),
    "splined_w": (splined_wz_cosmology, "DESplinedEoS", KNOTS, np.full(12, W0), {}),
    "splined_fde": (splined_fdez_cosmology, "DESplinedDensity", KNOTS, _fde(KNOTS), {}),
}


def _emulator(w0):
    background = CAMBBackground(**COSMO, w0=w0, wa=0.0, gamma_MG=0.545)
    return HMemuLinearPerturbations(background, REDSHIFTS)


def _perturbations(name):
    module, prefix, nodes, values, options = MODELS[name]
    background = getattr(module, prefix + "Background")(
        {**COSMO, "N_eff": 3.044}, nodes, values, **options
    )
    linear = getattr(module, prefix + "LinearPerturbations")(
        background, _emulator(-1.0)
    )
    nonlinear = getattr(module, prefix + "NonlinearPerturbations")(
        background, linear, REDSHIFTS
    )
    return linear, nonlinear


@pytest.mark.parametrize("name", MODELS)
def test_growth_rate_shapes_and_defaults(name):
    """The shapes of `Perturbations.growth_rate`, for any combination of arguments."""
    zs = np.array([0.0, 0.5, 1.5])
    ks = np.array([0.01, 0.1])
    for perturbations in _perturbations(name):
        f = perturbations.growth_rate(zs)
        assert f.shape == (3,)
        f_k = perturbations.growth_rate(zs, ks)
        assert f_k.shape == (3, 2)
        np.testing.assert_allclose(f_k, np.tile(f[:, None], 2), rtol=1e-12)

        own_grid = perturbations.growth_rate()
        assert own_grid.shape == perturbations.z.shape
        np.testing.assert_allclose(
            own_grid, perturbations.growth_rate(perturbations.z), rtol=1e-12
        )


@pytest.mark.parametrize("name", MODELS)
def test_growth_rate_matches_emulator(name):
    """Constant ``w`` against the emulator run directly in that cosmology."""
    _, nonlinear = _perturbations(name)
    np.testing.assert_allclose(
        nonlinear.growth_rate(REDSHIFTS), _emulator(W0).growth_rate(), rtol=5e-3
    )
