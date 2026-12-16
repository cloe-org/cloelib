"""Perturbations wrappers for the Weyl potential measurement.

Two wrappers, mirroring the linear/nonlinear split of the other backends:

- `WeylLinearPerturbations`: the linear power spectra evaluated at `z_ini`,
  whatever redshift they are asked at (no boost).
- `WeylNonLinearPerturbations`: the same `z_ini` spectra times the nonlinear
  boost `P_NL(z) / P_L(z)`. Its `linearperturbations` is the
  `WeylLinearPerturbations`, so every consumer of the linear spectra (the
  linear Limber and beyond-Limber C_ell, TATT, the nonlinear galaxy bias)
  gets them at `z_ini` too, consistently with the Weyl tracers.
"""

# cloelib imports
from typing import TypeVar

import jax.numpy as jnp

# General imports
import numpy as np

from cloelib.cosmology.cosmology import (
    CB_CROSS_CORRELATED,
    Background,
    Perturbations,
)

T = TypeVar("T", bound=jnp.ndarray | np.ndarray)

# Wavenumber used to read a scale-independent linear growth factor.
_K_GROWTH = np.array([0.1])


def _source_redshifts(perturbations, label: str):
    """`perturbations.k` and `perturbations.z`, or a clear error."""
    for attribute in ("k", "z"):
        if not hasattr(perturbations, attribute):
            raise AttributeError(
                f"{label} does not provide the required attribute '{attribute}'."
            )
    return perturbations.k, perturbations.z


def _check_z_ini(z_ini: float, z_source, label: str) -> None:
    """Raise if `z_ini` lies above the redshifts `label` was computed on."""
    z_max = np.max(z_source)
    if z_max < z_ini:
        raise ValueError(
            f"z_ini={z_ini} is larger than the maximum available redshift "
            f"in {label}.z (z_max={z_max})."
        )


class WeylLinearPerturbations:
    """
    Linear power spectra at `z_ini`, for the Weyl potential measurement.

    Implements the Perturbations interface by delegating to a linear backend
    (`base_perturbations`) and replacing its power spectra by those at
    `z_ini` (no boost). Background, growth factor and growth rate are the
    backend's own, at the requested redshifts.

    The backend is stored as `base_perturbations`, deliberately *not* as
    `linearperturbations`: `spectrum_engine.linear_source` takes a
    `linearperturbations` attribute to be the linear spectra, which would
    silently swap the `z_ini` spectra for those at `z`.

    Assumption: zs and ks passed into methods are array-like of the same array-library
    (both numpy arrays or both jax arrays), and their shapes are compatible for elementwise
    ops by the wrapped perturbations implementation.
    """

    # Exact for linear spectra (`cloelib.cosmology.cosmology`).
    cb_cross_prescription = CB_CROSS_CORRELATED

    def __init__(
        self,
        linearperturbations: Perturbations,
        redshifts: T,
        z_ini: float,
    ):
        self.base_perturbations = linearperturbations
        self.z_ini = float(z_ini)
        self.z = redshifts  # Note: These are the redshifts at which the Weyl potential measurement will be performed.

        self.k, self.z_source = _source_redshifts(
            self.base_perturbations, "linearperturbations"
        )
        _check_z_ini(self.z_ini, self.z_source, "linearperturbations")

    @property
    def background(self) -> Background:
        return self.base_perturbations.background

    def growth_factor(self, zs: T, ks: T) -> T:
        return self.base_perturbations.growth_factor(zs, ks)

    def growth_rate(self, zs: T | None = None, ks: T | None = None) -> T:
        return self.base_perturbations.growth_rate(zs, ks)

    def matter_power_spectrum(self, zs: T, ks: T) -> T:
        """Linear matter power spectrum at `z_ini`, shape `(len(zs), len(ks))`."""
        z_ini_array = np.full(np.shape(zs), self.z_ini, dtype=float)
        return self.base_perturbations.matter_power_spectrum(z_ini_array, ks)

    def matter_power_spectrum_cb(self, zs: T, ks: T) -> T:
        """Linear CDM+baryon power spectrum at `z_ini`, shape `(len(zs), len(ks))`."""
        z_ini_array = np.full(np.shape(zs), self.z_ini, dtype=float)
        return self.base_perturbations.matter_power_spectrum_cb(z_ini_array, ks)

    def sigma8_0(self) -> float:
        return self.base_perturbations.sigma8_0()

    def sigma8_zini(self) -> float:
        """sigma8 at z_ini, from the linear growth factor (normalized to 1 at z=0)."""
        D_zini = np.squeeze(
            self.base_perturbations.growth_factor(np.array([self.z_ini]), _K_GROWTH)
        )
        return self.sigma8_0() * D_zini

    def growth_since_zini(self, z) -> np.ndarray:
        """Linear growth (in GR) since z_ini, D(z) / D(z_ini)."""
        growth = self.base_perturbations.growth_factor
        return np.squeeze(growth(z, _K_GROWTH)) / np.squeeze(
            growth(np.array([self.z_ini]), _K_GROWTH)
        )


class WeylNonLinearPerturbations:
    """
    Boosted power spectra at `z_ini`, for the Weyl potential measurement.

    Implements the Perturbations interface by delegating to a nonlinear
    backend and to a `WeylLinearPerturbations`, applying the nonlinear boost
    to the linear spectra at `z_ini`. `linearperturbations` is that
    `WeylLinearPerturbations`, so the linear spectra other modules read from
    here are at `z_ini` as well.

    Assumption: zs and ks passed into methods are array-like of the same array-library
    (both numpy arrays or both jax arrays), and their shapes are compatible for elementwise
    ops by the wrapped perturbations implementation.
    """

    def __init__(
        self,
        nonlinearperturbations: Perturbations,
        linearperturbations: WeylLinearPerturbations,
        redshifts: T,
        z_ini: float | None = None,
    ):
        if not isinstance(linearperturbations, WeylLinearPerturbations):
            raise TypeError(
                "linearperturbations must be a WeylLinearPerturbations instance, "
                "so that the linear spectra are evaluated at z_ini, got "
                f"{type(linearperturbations).__name__}."
            )
        # z_ini is taken from the linear wrapper; an explicit value must agree.
        if z_ini is not None and not np.isclose(
            float(z_ini), linearperturbations.z_ini
        ):
            raise ValueError(
                f"z_ini={z_ini} differs from linearperturbations.z_ini="
                f"{linearperturbations.z_ini}."
            )

        self.linearperturbations = linearperturbations
        self.nonlinearperturbations = nonlinearperturbations
        self.z = redshifts  # Note: These are the redshifts at which the Weyl potential measurement will be performed.
        self.z_ini = linearperturbations.z_ini

        self.k, self.z_source = _source_redshifts(
            self.nonlinearperturbations, "nonlinearperturbations"
        )
        _check_z_ini(self.z_ini, self.z_source, "nonlinearperturbations")

    @property
    def background(self) -> Background:
        bg_lin = self.linearperturbations.background
        bg_nl = self.nonlinearperturbations.background

        if bg_lin is not bg_nl:
            raise ValueError("Background objects must be the same instance.")

        return bg_lin

    @property
    def cb_cross_prescription(self) -> str | None:
        """
        Cross-spectrum prescription inherited from the
        nonlinear perturbations backend (necessary for unit tests).
        """
        return getattr(
            self.nonlinearperturbations,
            "cb_cross_prescription",
            None,
        )

    def growth_factor(self, zs: T, ks: T) -> T:
        return self.nonlinearperturbations.growth_factor(zs, ks)

    def growth_rate(self, zs: T | None = None, ks: T | None = None) -> T:
        return self.nonlinearperturbations.growth_rate(zs, ks)

    def matter_power_spectrum(self, zs: T, ks: T) -> T:
        """
        Return boosted matter power spectrum:
          P_boosted(zs, ks) = boost(zs, ks) * P_lin(z_ini, ks),
          boost(zs, ks) = P_NL(zs, ks) / P_lin(zs, ks)
        """
        # Linear spectrum at z_ini (no boost applied)
        P_base = self.linearperturbations.matter_power_spectrum(zs, ks)

        # Linear and nonlinear power spectra at zs and ks
        base = self.linearperturbations.base_perturbations
        pk_linear_growth = base.matter_power_spectrum(zs, ks)
        pk_nonlinear_growth = self.nonlinearperturbations.matter_power_spectrum(zs, ks)

        boost = pk_nonlinear_growth / pk_linear_growth

        # Multiply the base power spectrum by the boost factor
        return boost * P_base

    def matter_power_spectrum_cb(self, zs: T, ks: T) -> T:
        """
        This method applies the same rescaling prescription as
        matter_power_spectrum(), but uses the CDM+baryon spectra
        of the underlying perturbation objects.

        It is provided for compatibility with the Perturbations
        protocol and is not currently used in the Weyl-potential
        analysis.
        """
        # Linear CDM+baryon spectrum at z_ini (no boost applied)
        P_base = self.linearperturbations.matter_power_spectrum_cb(zs, ks)

        # Linear and nonlinear CDM+baryon spectra at zs and ks
        base = self.linearperturbations.base_perturbations
        pk_linear_growth = base.matter_power_spectrum_cb(zs, ks)
        pk_nonlinear_growth = self.nonlinearperturbations.matter_power_spectrum_cb(
            zs, ks
        )

        # Compute the boost factor
        boost = pk_nonlinear_growth / pk_linear_growth

        # Multiply the base power spectrum by the boost factor
        return boost * P_base

    def sigma8_0(self) -> float:
        return self.nonlinearperturbations.sigma8_0()

    def sigma8_zini(self) -> float:
        """sigma8 at z_ini: sigma8_0 of the nonlinear backend times the linear growth."""
        D_zini = np.squeeze(
            self.linearperturbations.growth_factor(np.array([self.z_ini]), _K_GROWTH)
        )
        return self.sigma8_0() * D_zini

    def growth_since_zini(self, z) -> np.ndarray:
        """Linear growth (in GR) since z_ini, D(z) / D(z_ini)."""
        return self.linearperturbations.growth_since_zini(z)
