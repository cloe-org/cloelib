"""CLASS cosmology wrappers built on the shared CLASS-family implementation."""

from typing import Optional, Sequence, Union

import numpy as np

from cloelib.cosmology._class_family import (
    _ClassFamilyBackground,
    _ClassFamilyPerturbations,
)
from cloelib.cosmology.cosmology import (
    CB_CROSS_CORRELATED,
    CB_CROSS_LINEAR_NU,
    Background,
    Perturbations,
)

try:
    from classy import Class  # type: ignore
except ImportError as error:
    raise ImportError("classy could not be imported.") from error


class CLASSBackground(_ClassFamilyBackground):
    """A wrapper for CLASS background cosmological calculations."""

    def __init__(
        self,
        H0: float,
        Omega_b0: float,
        Omega_cdm0: float,
        Omega_k0: float,
        As: float,
        ns: float,
        mnu: Union[float, Sequence[float], np.ndarray],
        w0: float,
        wa: float,
        gamma_MG: float,
        N_mnu: int,
        N_ur: Optional[float] = None,
        alpha_s: float = 0.0,
        **kwargs,
    ) -> None:
        self._initialize(
            H0=H0,
            Omega_b0=Omega_b0,
            Omega_cdm0=Omega_cdm0,
            Omega_k0=Omega_k0,
            As=As,
            ns=ns,
            alpha_s=alpha_s,
            mnu=mnu,
            w0=w0,
            wa=wa,
            gamma_MG=gamma_MG,
            N_mnu=N_mnu,
            N_ur=N_ur,
            solver_factory=Class,
            parameter_key="CLASSparams",
        )


class CLASSLinearPerturbations(_ClassFamilyPerturbations):
    """Linear CLASS perturbations."""

    cb_cross_prescription = CB_CROSS_CORRELATED

    def __init__(self, background: Background, redshifts: np.ndarray):
        self._initialize(
            background,
            redshifts,
            solver_factory=Class,
            parameter_key="CLASSparams",
            nonlinear_model="none",
            scale_dependent_growth=False,
        )


class CLASSNonLinearPerturbations(_ClassFamilyPerturbations):
    """Nonlinear CLASS perturbations."""

    # CLASS runs its nonlinear model (halofit/HMcode) on P_cb separately from
    # P_mm, so the cb x matter cross spectrum follows neither prescription
    # exactly: they differ by ~1% at mnu = 0.15 eV with HMcode2020.
    # CB_CROSS_LINEAR_NU only uses CLASS's own nonlinear P_cb and linear spectra.
    cb_cross_prescription = CB_CROSS_LINEAR_NU

    def __init__(
        self,
        background: Background,
        linearperturbations: Optional[Perturbations],
        redshifts: np.ndarray,
        nonlinear_model: Optional[str] = None,
        hmcode_version: Optional[str] = None,
        log10TAGN: Optional[float] = None,
    ) -> None:
        if log10TAGN is not None:
            if nonlinear_model is None:
                nonlinear_model = "hmcode"
            if hmcode_version is None:
                hmcode_version = "2020_baryonic_feedback"
            if (nonlinear_model, hmcode_version) != (
                "hmcode",
                "2020_baryonic_feedback",
            ):
                raise ValueError(
                    "log10TAGN is only used by nonlinear_model='hmcode' with "
                    "hmcode_version='2020_baryonic_feedback', got "
                    f"nonlinear_model={nonlinear_model!r}, "
                    f"hmcode_version={hmcode_version!r}."
                )
        self._initialize(
            background,
            redshifts,
            solver_factory=Class,
            parameter_key="CLASSparams",
            nonlinear_model="none" if nonlinear_model is None else nonlinear_model,
            scale_dependent_growth=False,
            hmcode_version=hmcode_version,
            linearperturbations=linearperturbations,
            extra_parameters=(
                None if log10TAGN is None else {"log10T_heat_hmcode": log10TAGN}
            ),
        )
