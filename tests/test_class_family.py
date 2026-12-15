import inspect

import numpy as np
import pytest

from cloelib.cosmology import hi_class_cosmology as hc
from cloelib.cosmology._class_family import (
    _ClassFamilyBackground,
    _ClassFamilyPerturbations,
)
from cloelib.cosmology.class_cosmology import (
    CLASSLinearPerturbations,
    CLASSNonLinearPerturbations,
)
from cloelib.cosmology.hi_class_cosmology import (
    hi_classBackground,
    hi_classLinearPerturbations,
    hi_classNonLinearPerturbations,
)


class _FakeSolver:
    def __init__(self):
        self.parameters = None

    def set(self, parameters):
        self.parameters = dict(parameters)

    def compute(self):
        pass

    def Hubble(self, z):
        return 1.0


class _FakeBackground(_ClassFamilyBackground):
    def __init__(self, **overrides):
        parameters = {
            "H0": 67.7,
            "Omega_b0": 0.022 / 0.677**2,
            "Omega_cdm0": 0.12 / 0.677**2,
            "Omega_k0": 0.0,
            "As": 2e-9,
            "ns": 0.96,
            "alpha_s": 0.0,
            "mnu": 0.0,
            "w0": -1.0,
            "wa": 0.0,
            "gamma_MG": 0.0,
            "N_mnu": 0,
            "N_ur": None,
            "solver_factory": _FakeSolver,
            "parameter_key": "params",
        }
        parameters.update(overrides)
        self._initialize(**parameters)


class _FakePerturbations(_ClassFamilyPerturbations):
    def __init__(self, background, **overrides):
        parameters = {
            "redshifts": np.array([0.0, 0.5]),
            "solver_factory": _FakeSolver,
            "parameter_key": "params",
            "nonlinear_model": "none",
            "scale_dependent_growth": False,
        }
        parameters.update(overrides)
        self._initialize(background, **parameters)


_HI_CLASS_PARAMETERS = {
    "H0": 67.7,
    "Omega_b0": 0.022 / 0.677**2,
    "Omega_cdm0": 0.12 / 0.677**2,
    "Omega_k0": 0.0,
    "As": 2e-9,
    "ns": 0.96,
    "mnu": 0.0,
    "w0": -1.0,
    "wa": 0.0,
    "gamma_MG": 0.0,
    "N_mnu": 0,
}


class _DistanceOnlyBackground(_ClassFamilyBackground):
    def __init__(self, H0, Omega_k0, chi):
        self.H0 = H0
        self.Omega_k0 = Omega_k0
        self._chi = np.asarray(chi)

    def comoving_distance(self, zs):
        return self._chi


def test_transverse_comoving_distance_is_flat_in_the_flat_limit():
    background = _DistanceOnlyBackground(70.0, 0.0, [1000.0, 3300.0])
    np.testing.assert_allclose(
        background.transverse_comoving_distance(np.array([0.5, 1.0])), [1000.0, 3300.0]
    )


def test_transverse_comoving_distance_uses_hubble_distance_for_open_geometry():
    background = _DistanceOnlyBackground(70.0, 0.01, [3300.0])
    hubble_distance = background.c0 / background.H0
    expected = hubble_distance / 0.1 * np.sinh(0.1 * 3300.0 / hubble_distance)
    np.testing.assert_allclose(
        background.transverse_comoving_distance(np.array([1.0])), expected
    )


def test_transverse_comoving_distance_uses_hubble_distance_for_closed_geometry():
    background = _DistanceOnlyBackground(70.0, -0.01, [3300.0])
    hubble_distance = background.c0 / background.H0
    expected = hubble_distance / 0.1 * np.sin(0.1 * 3300.0 / hubble_distance)
    np.testing.assert_allclose(
        background.transverse_comoving_distance(np.array([1.0])), expected
    )


def test_class_family_growth_rate_accepts_protocol_arguments():
    for perturbations_class in (
        CLASSLinearPerturbations,
        CLASSNonLinearPerturbations,
        hi_classLinearPerturbations,
        hi_classNonLinearPerturbations,
    ):
        parameters = inspect.signature(perturbations_class.growth_rate).parameters
        assert "zs" in parameters
        assert "ks" in parameters


def test_class_family_background_accepts_extra_parameters():
    background = _FakeBackground(extra_parameters={"gravity_model": "propto_omega"})
    assert background._class_family_params["gravity_model"] == "propto_omega"


def test_class_family_background_rejects_controlled_extra_parameters():
    with pytest.raises(ValueError, match="controlled by CLOE"):
        _FakeBackground(extra_parameters={"H0": 70.0})


def test_class_family_background_validates_neutrino_configuration():
    with pytest.raises(ValueError, match="N_mnu must be greater than 0"):
        _FakeBackground(mnu=0.1, N_mnu=0)
    with pytest.raises(ValueError, match="mnu must be greater than 0"):
        _FakeBackground(mnu=0.0, N_mnu=1)


def test_class_family_background_uses_provided_N_ur():
    background = _FakeBackground(N_ur=2.5)
    assert background.N_ur == 2.5


def test_class_family_background_rejects_uninferable_N_ur():
    with pytest.raises(ValueError, match="0, 1, 2, or 3"):
        _FakeBackground(mnu=0.4, N_mnu=4)


def test_class_family_background_rejects_unsupported_mnu_type():
    with pytest.raises(TypeError, match="mnu must be a float"):
        _FakeBackground(mnu=1, N_mnu=1)


def test_class_family_background_rejects_unsupported_units():
    background = _FakeBackground()
    with pytest.raises(ValueError, match="Unsupported units"):
        background.hubble_parameter(np.array([0.5]), units="Mpc")


def test_class_family_perturbations_require_matching_background():
    with pytest.raises(TypeError, match="same CLASS-family backend"):
        _FakePerturbations(object())


def test_class_family_perturbations_reject_controlled_extra_parameters():
    with pytest.raises(ValueError, match="controlled by CLOE"):
        _FakePerturbations(_FakeBackground(), extra_parameters={"output": "mPk"})


def test_class_family_perturbations_expose_interface_args():
    perturbations = _FakePerturbations(_FakeBackground())
    assert perturbations._interface_args["params"] is perturbations._class_family_params


def test_class_family_perturbations_reject_hubble_units():
    perturbations = _FakePerturbations(_FakeBackground())
    zs = np.array([0.0])
    ks = np.array([0.1])
    with pytest.raises(ValueError, match="do not support h-units"):
        perturbations.matter_power_spectrum(zs, ks, hubble_units=True)
    with pytest.raises(ValueError, match="do not support h-units"):
        perturbations.matter_power_spectrum_cb(zs, ks, k_hunit=True)


def test_hi_class_background_rejects_controlled_params_smg():
    with pytest.raises(ValueError, match="cannot be in params_smg"):
        hi_classBackground(**_HI_CLASS_PARAMETERS, params_smg={"H0": 67.7})


def test_hi_class_background_gravity_model_removes_fluid_parameters(monkeypatch):
    monkeypatch.setattr(hc, "HiClass", _FakeSolver)
    background = hi_classBackground(
        **_HI_CLASS_PARAMETERS, params_smg={"gravity_model": "propto_omega"}
    )
    assert background._class_family_params["Omega_fld"] == 0.0
    for name in ("w0_fld", "wa_fld", "use_ppf"):
        assert name not in background._class_family_params
