"""``sigma12`` of the binned and splined dark energy linear perturbations."""

import numpy as np
import pytest

try:
    from cloelib.cosmology.binned_fdez_cosmology import (
        DEBinnedDensityBackground,
        DEBinnedDensityLinearPerturbations,
    )
    from cloelib.cosmology.binned_wz_cosmology import (
        DEBinnedEoSBackground,
        DEBinnedEoSLinearPerturbations,
    )
    from cloelib.cosmology.camb_cosmology import CAMBBackground
    from cloelib.cosmology.HMcode2020Emu_cosmology import HMemuLinearPerturbations
    from cloelib.cosmology.splined_fdez_cosmology import (
        DESplinedDensityBackground,
        DESplinedDensityLinearPerturbations,
    )
    from cloelib.cosmology.splined_wz_cosmology import (
        DESplinedEoSBackground,
        DESplinedEoSLinearPerturbations,
    )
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
REDSHIFTS = np.array([0.0, 1.0, 1.4])
EDGES = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
KNOTS = np.linspace(0.0, 3.0, 12)


def _emulator(w0):
    background = CAMBBackground(**COSMO, w0=w0, wa=0.0, gamma_MG=0.545)
    return HMemuLinearPerturbations(background, REDSHIFTS)


def _binned_w(w0):
    return (
        DEBinnedEoSBackground,
        DEBinnedEoSLinearPerturbations,
        EDGES,
        np.full(4, w0),
    )


def _binned_fde(w0):
    # Narrow, smoothed bins (see below) follow the constant-w density
    edges = np.linspace(0.0, 3.0, 31)
    centres = 0.5 * (edges[1:] + edges[:-1])
    fde = (1.0 + centres) ** (3.0 * (1.0 + w0))
    return DEBinnedDensityBackground, DEBinnedDensityLinearPerturbations, edges, fde


def _splined_w(w0):
    return (
        DESplinedEoSBackground,
        DESplinedEoSLinearPerturbations,
        KNOTS,
        np.full(12, w0),
    )


def _splined_fde(w0):
    fde = (1.0 + KNOTS) ** (3.0 * (1.0 + w0))
    return DESplinedDensityBackground, DESplinedDensityLinearPerturbations, KNOTS, fde


@pytest.mark.parametrize("w0", [-1.0, -0.9])
@pytest.mark.parametrize("model", [_binned_w, _binned_fde, _splined_w, _splined_fde])
def test_sigma12_matches_emulator(model, w0):
    """Constant ``w`` against the emulator run directly in that cosmology."""
    background, linear, nodes, values = model(w0)
    # Sharp f_DE steps rescale dD/da at each edge, unlike a constant w
    options = {"fde_transition": 1.0} if model is _binned_fde else {}
    perturbations = linear(
        background({**COSMO, "N_eff": 3.044}, nodes, values, **options), _emulator(-1.0)
    )
    result = perturbations.sigma12()
    assert result.shape == REDSHIFTS.shape
    np.testing.assert_allclose(result, _emulator(w0).sigma12(), rtol=5e-3)
