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
    from classy import Class
except ImportError as error:  # pragma: no cover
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
        """
        Initialize the CLASSBackground instance with cosmological parameters.

        Args:
            H0 (float): Hubble parameter at z=0 in km/s/Mpc.
            Omega_b0 (float): Baryonic matter density parameter.
            Omega_cdm0 (float): Cold dark matter density parameter.
            Omega_k0 (float): Curvature density parameter.
            As (float): Scalar amplitude of primordial fluctuations.
            ns (float): Scalar spectral index.
            alpha_s (float): Running of the scalar spectral index (d ns / d ln k).
            mnu (Union[float, Sequence[float], np.ndarray]): Total neutrino mass in eV.
                Can be a single float for degenerate masses, an array (or a sequence of floats) for individual species.
            w0 (float): Equation of state parameter for dark energy.
            wa (float): Time evolution of the equation of state.
            gamma_MG (float): Modified gravity growth parameter (not directly used in CLASS, but kept for protocol compliance).
            N_mnu (int): Number of massive neutrino species.
            N_ur (Optional[float]): Effective number of ultra-relativistic species.
                If not provided, it will be inferred from N_mnu such that N_eff = 3.044.
        """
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
        """Initialize the CLASSLinearPerturbation instance."""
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
        """Initialize the CLASSNonLinearPerturbation instance.

        Args:
            background: Background cosmology object.
            linearperturbations: Linear perturbations object (CLASS computes the nonlinear
                corrections internally). Only needed for the cb x matter cross spectrum,
                e.g. `CLASSLinearPerturbations` on the same background.
            redshifts (np.ndarray): Array of redshifts for the calculations.
            nonlinear_model (Optional[str]): The nonlinear model to use. Defaults to None
                (no nonlinear), or "hmcode" if `log10TAGN` is given.
            hmcode_version (Optional[str]): The HMcode version to use. Defaults to None,
                or "2020_baryonic_feedback" if `log10TAGN` is given.
            log10TAGN (Optional[float]): HMcode2020 baryonic feedback parameter
                log10(T_AGN/K), passed to CLASS as `log10T_heat_hmcode`. Defaults to None
                (no baryonic feedback, or the CLASS default for "2020_baryonic_feedback").

        Raises:
            ValueError: If `log10TAGN` is given with a nonlinear model or HMcode version
                that ignores it.
        """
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
