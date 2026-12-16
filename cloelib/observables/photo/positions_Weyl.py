"""
Module with two child classes of PositionsTracer (PositionsTracer_Weyl_GC for galaxy clustering and PositionsTracer_Weyl_GGL for galaxy-galaxy lensing).
These implement the model-independent Weyl potential observable Jhat.

Additionally, this module contains a child class of ShearTracer (ShearTracer_IAOnly) that only includes the intrinsic alignment contribution to the shear signal.

All classes are compatible with the Tracer protocol.
"""

# cloelib imports
from cloelib.auxiliary.units import SPEED_OF_LIGHT
from cloelib.cosmology.cosmology import Perturbations
from cloelib.observables.photo.positions import (
    PositionsTracer,
    RSDContribution,
    get_photo_rsd,
)
from cloelib.observables.photo.shear import ShearTracer
from cloelib.auxiliary.geometry import transverse_distance


# General imports
import jax.numpy as np


# UNITS
c_0 = SPEED_OF_LIGHT / 1000  # Convert to km/s

# NOTE WEYL PROJECT: No changes to ShearTracer class --> import from usual photo.py file


class _WeylRSDContribution(RSDContribution):
    """Beyond-Limber RSD kernel of the Weyl tracers: the parent kernel times
    `growth_since_zini(z) ** power`, since the spectra are evaluated at z_ini."""

    def __init__(self, tracer, growth_since_zini, power: int) -> None:
        super().__init__(tracer)
        # The perturbations' method, not the tracer's: no reference cycle.
        self._growth_since_zini = growth_since_zini
        self._power = power

    def compute_kernel(self, z):
        growth = self._growth_since_zini(z) ** self._power
        return super().compute_kernel(z) * growth[None, :]


class PositionsTracer_Weyl_GC(PositionsTracer):
    """Positions tracer for galaxy clustering including Weyl potential (subclass of PositionsTracer)."""

    #: Power of growth_since_zini in the RSD window (Limber and beyond)
    _RSD_GROWTH_POWER = 1

    def __init__(
        self,
        perturbations: Perturbations,  # Note: We require this to be only an instance of Perturbations, but we will check that it has the required attributes for Weyl calculations
        dndz: np.ndarray,
        z: np.ndarray,
        nuisance_params: dict,
        include_rsd: bool = False,
    ):
        # Reuse parent initialization but force per-bin bias model
        super().__init__(
            perturbations=perturbations,
            dndz=dndz,
            z=z,
            galaxy_bias_model="per_bin",
            nuisance_params=nuisance_params,
            include_rsd=include_rsd,
        )

        # Defines z_ini
        if hasattr(self.perturbations, "z_ini"):
            self.z_ini = self.perturbations.z_ini
        else:
            raise AttributeError(
                "The perturbations object must have a 'z_ini' attribute for Weyl calculations. "
                "Please ensure that the perturbations object is an instance of WeylLinearPerturbations or WeylNonLinearPerturbations."
            )

        # Get sigma8 at z_ini
        sigma8_zini = getattr(self.perturbations, "sigma8_zini", None)
        if callable(sigma8_zini):
            self.sigma8_ini = sigma8_zini()
        else:
            raise AttributeError(
                "The perturbations object must have a callable 'sigma8_zini' method "
                "for Weyl calculations. Please ensure that the perturbations object "
                "is an instance of WeylLinearPerturbations or WeylNonLinearPerturbations."
            )

        # Get function growth_since_zini from perturbations object
        growth_since_zini = getattr(self.perturbations, "growth_since_zini", None)

        if callable(growth_since_zini):
            self.growth_since_zini = growth_since_zini
        else:
            raise AttributeError(
                "The perturbations object must have a callable 'growth_since_zini' method "
                "for Weyl calculations. Please ensure that the perturbations object "
                "is an instance of WeylLinearPerturbations or WeylNonLinearPerturbations."
            )

        # Beyond-Limber RSD kernel with the same growth factor as get_window_rsd
        self.rsd = (
            _WeylRSDContribution(self, self.growth_since_zini, self._RSD_GROWTH_POWER)
            if include_rsd
            else None
        )

        # Override bias_array to use bhat_binN naming (bhat = b(z)*sigma8(z))
        bias_vals = np.asarray(
            [nuisance_params["bhat_bin%d" % bin] for bin in range(self.n_z_bins)]
        )
        self.bias_array = np.pad(bias_vals, (0, self.z.shape[0] - self.n_z_bins))

    def get_window_positions(self, z) -> np.ndarray:
        """Weyl GC positions window: uses bhat and divides by sigma8_ini (single power)."""

        def per_bin_case():
            window = (
                self.bias_array[: self.n_z_bins, None]
                * self.dndz_with_systematics
                * self.perturbations.background.hubble_parameter(z)
                / c_0
                / self.sigma8_ini
            )
            return window

        return per_bin_case()

    def get_window_rsd(self, ells, H, f, chi) -> np.ndarray:
        """Weyl RSD window: the standard window times growth_factor (normalized to z_ini),
        applied at the unshifted distance, where the standard window has P(z)."""
        # S_i(z) = H(z) f(z) n_i(z) / c
        S = (H[None, :] * f[None, :] / c_0) * self.dndz_with_systematics
        Ok, H0 = self.background.Omega_k0, self.background.H0
        growth_factor = self.growth_since_zini(self.z) ** self._RSD_GROWTH_POWER
        window = get_photo_rsd(ells, transverse_distance(chi, Ok, H0), S)
        return window * growth_factor[None, None, :]

    def get_window_magnification(self, z):
        """Weyl GC magnification: multiply by growth_factor (normalized to z_ini) once."""
        growth_factor = self.growth_since_zini(z)

        Omega_m0 = self.background.Omega_m(0.0)
        factor = (
            3
            / 2
            * growth_factor
            * (self.background.H0 / c_0) ** 2
            * Omega_m0
            * (1 + z)
            * transverse_distance(
                self.background.comoving_distance(z),
                self.background.Omega_k0,
                self.background.H0,
            )
        )
        efficiency = self.get_magnification_efficiency(z)  # inherited from parent
        return (
            np.einsum("ij, j->ij", efficiency, factor)
            * np.array(self.magnification_bias)[:, None]
        )

    # get_magnification_efficiency and get_window are inherited unchanged from PositionsTracer


class PositionsTracer_Weyl_GGL(PositionsTracer):
    """Positions tracer for galaxy-galaxy lensing including Weyl potential (subclass of PositionsTracer)."""

    #: Power of growth_since_zini in the RSD window (Limber and beyond)
    _RSD_GROWTH_POWER = 2

    def __init__(
        self,
        perturbations: Perturbations,  # Note: We require this to be an instance of Perturbations, but we will check that it has the required attributes for Weyl calculations
        dndz: np.ndarray,
        z: np.ndarray,
        nuisance_params: dict,
        Jhat_params: dict,
        include_rsd: bool = False,
    ):
        # Call parent init but force per-bin bias model (Weyl only uses per-bin)
        super().__init__(
            perturbations=perturbations,
            dndz=dndz,
            z=z,
            galaxy_bias_model="per_bin",
            nuisance_params=nuisance_params,
            include_rsd=include_rsd,
        )

        # Weyl-specific fields
        self.Jhat_params = Jhat_params

        # Defines z_ini
        if hasattr(self.perturbations, "z_ini"):
            self.z_ini = self.perturbations.z_ini
        else:
            raise AttributeError(
                "The perturbations object must have a 'z_ini' attribute for Weyl calculations. "
                "Please ensure that the perturbations object is an instance of WeylLinearPerturbations or WeylNonLinearPerturbations."
            )

        # Get sigma8 at z_ini
        sigma8_zini = getattr(self.perturbations, "sigma8_zini", None)
        if callable(sigma8_zini):
            self.sigma8_ini = sigma8_zini()
        else:
            raise AttributeError(
                "The perturbations object must have a callable 'sigma8_zini' method "
                "for Weyl calculations. Please ensure that the perturbations object "
                "is an instance of WeylLinearPerturbations or WeylNonLinearPerturbations."
            )

        # Get function growth_since_zini from perturbations object
        growth_since_zini = getattr(self.perturbations, "growth_since_zini", None)

        if callable(growth_since_zini):
            self.growth_since_zini = growth_since_zini
        else:
            raise AttributeError(
                "The perturbations object must have a callable 'growth_since_zini' method "
                "for Weyl calculations. Please ensure that the perturbations object "
                "is an instance of WeylLinearPerturbations or WeylNonLinearPerturbations."
            )

        # Beyond-Limber RSD kernel with the same growth factor as get_window_rsd
        self.rsd = (
            _WeylRSDContribution(self, self.growth_since_zini, self._RSD_GROWTH_POWER)
            if include_rsd
            else None
        )

        # Override bias_array to use bhat_binN naming (bhat = b(z)*sigma8(z) in your scheme)
        bias_vals = np.asarray(
            [nuisance_params["bhat_bin%d" % bin] for bin in range(self.n_z_bins)]
        )
        # pad to match parent's expected length (parent used padding too)
        self.bias_array = np.pad(bias_vals, (0, self.z.shape[0] - self.n_z_bins))

        # Build Jhat_array from provided Jhat_params
        jhat_vals = np.asarray(
            [Jhat_params["Jhat_bin%d" % bin] for bin in range(self.n_z_bins)]
        )
        self.Jhat_array = np.pad(jhat_vals, (0, self.z.shape[0] - self.n_z_bins))

    def get_window_positions(self, z) -> np.ndarray:
        """Weyl-modified positions window: multiplies by Jhat and by bhat; removes Omega_m^{-1}(z) factor;
        divides by sigma8_ini^2."""
        Omega_m = self.background.Omega_m(z)

        def per_bin_case():
            window = (
                self.bias_array[: self.n_z_bins, None]
                * self.Jhat_array[: self.n_z_bins, None]
                * self.dndz_with_systematics
                * self.perturbations.background.hubble_parameter(z)
                / (c_0 * Omega_m)
                / self.sigma8_ini**2
            )
            return window

        return per_bin_case()

    def get_window_rsd(self, ells, H, f, chi) -> np.ndarray:
        """Weyl RSD window: the standard window times growth_factor (normalized to z_ini),
        applied at the unshifted distance, where the standard window has P(z)."""
        # S_i(z) = H(z) f(z) n_i(z) / c
        S = (H[None, :] * f[None, :] / c_0) * self.dndz_with_systematics
        Ok, H0 = self.background.Omega_k0, self.background.H0
        growth_factor = self.growth_since_zini(self.z) ** self._RSD_GROWTH_POWER
        window = get_photo_rsd(ells, transverse_distance(chi, Ok, H0), S)
        return window * growth_factor[None, None, :]

    def get_window_magnification(self, z):
        """Override magnification window: include growth factor squared (Weyl-specific)."""
        # Weyl project: added growth factor normalized to its value at z_ini
        growth_factor = self.growth_since_zini(z)

        Omega_m0 = self.background.Omega_m(0.0)
        factor = (
            3
            / 2
            * growth_factor**2
            * (self.background.H0 / c_0) ** 2
            * Omega_m0
            * (1 + z)
            * transverse_distance(
                self.background.comoving_distance(z),
                self.background.Omega_k0,
                self.background.H0,
            )
        )
        efficiency = self.get_magnification_efficiency(z)  # inherited from parent
        return (
            np.einsum("ij, j->ij", efficiency, factor)
            * np.array(self.magnification_bias)[:, None]
        )

    # get_magnification_efficiency and get_window are inherited unchanged from PositionsTracer


class ShearTracer_IAOnly(ShearTracer):
    def __init__(self, *args, ia_model="NLA", **kwargs):
        super().__init__(*args, ia_model=ia_model, **kwargs)
        if self.ia is None:
            raise ValueError("ShearTracer_IAOnly needs an IA model.")

    def get_contributions(self):
        return (self.ia,)
