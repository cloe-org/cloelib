"""Implementation of Background and Perturbation cosmology for binned equation of state of dark energy."""

# cloelib imports
from cloelib.utils.constants import SPEED_OF_LIGHT
from cloelib.utils.extrapolator import extend_spectra
from cloelib.cosmology.cosmology import (
    GriddedPerturbations,
    WithDarkEnergyGrowthSplines,
)
from cloelib.cosmology.theta_h0 import dimensionless_distance, equivalent_wcdm_growth
from cloelib.cosmology.theta_h0 import theta_to_H0 as _theta_to_H0

# General imports
import numpy as np
from typing import Optional
from scipy import interpolate
import jax.numpy as jnp
from scipy.interpolate import CubicSpline

# Cosmology imports
try:
    import cloelib.auxiliary.jaxmgrowth_de_descrete as mgrowth
except ImportError:
    raise ImportError("MGrowth could not be imported or initialised.")

try:
    import HMcode2020Emu as hmcodeemu

    HM2020_emu = hmcodeemu.Matter_powerspectrum()
    redshift_max = HM2020_emu.emulator["linear"]["bounds"]["z"][1]
except ImportError:
    raise ImportError("HMcode2020emu could not be imported or initialised.")


# Gauss-Legendre rule for the density integral between two knots
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


def w_of_z(z, z_i, w_i):
    """
    Returns the equation of state as a function of redshift.

    Outside the knot range, w is held constant at the endpoint values:
    w_i[0] for z < z_i[0] and w_i[-1] for z > z_i[-1].
    """
    z = np.asarray(z)
    # spl_i = make_interp_spline(z_i, w_i)
    spl_i = CubicSpline(z_i, w_i)
    return spl_i(np.clip(z, z_i[0], z_i[-1]))


def get_de_density(z, z_i, w_i):
    """
    Dark-energy density from the splined equation of state, with f_DE(0) = 1.

    ``ln f_DE = 3 * int (1 + w) dln(1+z)`` is integrated from ``z = 0`` with a
    Gauss-Legendre rule between the knots, so it does not depend on which
    other redshifts are requested. Past the last knot ``w`` is constant and
    the integral is analytic.

    Args:
        z (float or np.ndarray): Redshifts, in any order and of any shape.
        z_i (np.ndarray): Redshift knots of the spline.
        w_i (np.ndarray): ``w`` at those knots.
    """
    z = np.asarray(z, dtype=float)
    z_i = np.asarray(z_i, dtype=float)

    def integrate(left, right):
        """Integral of (1 + w) between two arrays of ln(1+z)."""
        half = 0.5 * (right - left)
        nodes = 0.5 * (right + left)[..., None] + half[..., None] * _GL_X
        return half * ((1.0 + w_of_z(np.expm1(nodes), z_i, w_i)) @ _GL_W)

    ln1pz = np.log1p(z)
    knots = np.log1p(np.concatenate(([0.0], z_i[z_i > 0.0])))
    at_knots = np.concatenate(([0.0], np.cumsum(integrate(knots[:-1], knots[1:]))))

    # From the knot below each redshift up to it, or up to the last knot
    below = np.clip(np.searchsorted(knots, ln1pz, side="right") - 1, 0, None)
    integral = at_knots[below] + integrate(knots[below], np.minimum(ln1pz, knots[-1]))
    integral = integral + (1.0 + w_i[-1]) * np.maximum(ln1pz - knots[-1], 0.0)
    return np.exp(3.0 * integral)


def theta_to_H0(
    theta,
    omch2,
    ombh2,
    z_i,
    w_i,
    omega_k=0.0,
    mnu=0.06,
    TCMB=2.7255,
    nnu=3.044,
    h0_bracket=(50.0, 90.0),
):
    """H0 in km/s/Mpc for this splined ``w(z)``, given ``theta = r_s / D_M(z_*)``.

    ``w(z)`` is held at ``w_i[0]`` below the first node and at ``w_i[-1]`` above
    the last, so the nodes should cover the redshifts out to last scattering.
    """
    return _theta_to_H0(
        theta,
        omch2,
        ombh2,
        lambda z: get_de_density(z, z_i, w_i),
        omega_k=omega_k,
        mnu=mnu,
        TCMB=TCMB,
        nnu=nnu,
        h0_bracket=h0_bracket,
    )


class DESplinedEoSBackground:
    """Beyond w0wa-background cosmological calculations."""

    def __init__(
        self,
        cosmology_dict: dict,
        z_i: np.ndarray,
        w_i: np.ndarray,
    ) -> None:
        """
        Initialize the background.

        ``cosmology_dict`` supplies ``Omega_b0``, ``Omega_cdm0`` and ``H0``, or
        ``Omch2``, ``Ombh2`` together with ``H0`` or CosmoMC's ``cosmomc_theta``
        (``100 theta_*``). Small omegas take precedence when both sets are
        supplied. ``cosmomc_theta`` is converted to ``H0`` with this spline in
        ``w(z)``.

        Args:
            cosmology_dict (dict): Cosmological parameters.
            z_i (np.ndarray): Redshift knots of the spline.
            w_i (np.ndarray): ``w`` at those knots.
        """
        self.z_i = z_i
        self.w_i = w_i

        self.H0 = cosmology_dict["H0"]
        self.h = self.H0 / 100.0
        self.Omega_b0 = cosmology_dict["Omega_b0"]
        self.Omega_cdm0 = cosmology_dict["Omega_cdm0"]
        self.Omega_k0 = cosmology_dict["Omega_k0"]
        self.mnu = cosmology_dict["mnu"]
        self.As = cosmology_dict["As"]
        self.ns = cosmology_dict["ns"]
        self.Omega_m0 = self.Omega_b0 + self.Omega_cdm0 + self.mnu / 93.14 / self.h**2
        self.N_mnu = cosmology_dict["N_mnu"]
        self.N_eff = cosmology_dict["N_eff"]

    def hubble_parameter(self, zs: np.ndarray, units: str = "km/s/Mpc") -> np.ndarray:
        """
        Return the Hubble parameter as a function of redshift.

        Args:
            zs (np.ndarray): Array of redshifts.
            units (str): Units for the Hubble parameter ('1/Mpc' or 'km/s/Mpc').

        Returns:
            np.ndarray: Hubble parameter values at specified redshifts.
        """
        DE_z_grid = get_de_density(zs, self.z_i, self.w_i)
        E_z_grid = np.sqrt(
            self.Omega_m0 * pow(1.0 + zs, 3) + (1 - self.Omega_m0) * DE_z_grid
        )
        if units == "1/Mpc":
            return E_z_grid * self.H0 / SPEED_OF_LIGHT * 1000
        if units == "km/s/Mpc":
            return E_z_grid * self.H0
        raise ValueError(
            "Unsupported units for hubble_parameter. Choose '1/Mpc' or 'km/s/Mpc'."
        )

    def _expansion(self, zs: np.ndarray) -> np.ndarray:
        """E(z) = H(z)/H0."""
        return self.hubble_parameter(zs) / self.H0

    def comoving_distance(self, zs: np.ndarray) -> np.ndarray:
        """
        Return the comoving distance as a function of redshift.

        Args:
            zs (np.ndarray): Array of redshifts.

        Returns:
            np.ndarray: Comoving distance values.
        """
        zs = np.asarray(zs, dtype=float)
        return (
            dimensionless_distance(zs, self._expansion, self.z_i)
            * SPEED_OF_LIGHT
            / 1000
            / self.H0
        )

    def transverse_comoving_distance(self, zs: np.ndarray) -> np.ndarray:
        """
        Return the transverse comoving distance between two redshifts.

        Args:
            zs (np.ndarray): Array of redshifts.

        Returns:
            np.ndarray: Transverse comoving distance values.
        """
        x = self.comoving_distance(zs)

        if self.Omega_k0 == 0.0:
            y = x
            return y
        else:
            raise ValueError(
                "Omega_k0 != 0.0 not supported for DEBackground.transverse_comoving_distance."
            )

    def angular_diameter_distance(self, zs: np.ndarray) -> np.ndarray:
        """
        Return the angular diameter distance as a function of redshift.

        Args:
            zs (np.ndarray): Array of redshifts.

        Returns:
            np.ndarray: Angular diameter distance values.
        """
        return self.transverse_comoving_distance(zs) / (1 + zs)

    def Omega_m(self, zs: np.ndarray) -> np.ndarray:
        """
        Return the matter density as a function of redshift.

        Args:
            zs (np.ndarray): Array of redshifts.

        Returns:
            np.ndarray: Matter density values.
        """
        DE_z_grid = get_de_density(zs, self.z_i, self.w_i)
        E2_z_grid = self.Omega_m0 * pow(1.0 + zs, 3) + (1 - self.Omega_m0) * DE_z_grid
        return self.Omega_m0 * pow(1.0 + zs, 3) / E2_z_grid

    def Omega_b(self, zs: np.ndarray) -> np.ndarray:
        """
        Return the baryon density as a function of redshift.

        Args:
            zs (np.ndarray): Array of redshifts.

        Returns:
            np.ndarray: Baryonic density values at specified redshifts.
        """
        DE_z_grid = get_de_density(zs, self.z_i, self.w_i)
        E2_z_grid = self.Omega_m0 * pow(1.0 + zs, 3) + (1 - self.Omega_m0) * DE_z_grid
        return self.Omega_b0 * pow(1.0 + zs, 3) / E2_z_grid

    @property
    def rdrag(self) -> float:
        """Sound horizon radius at last scattering in Mpc."""
        w_nu = 0.0107
        Obh2 = self.Omega_b0 * self.h**2
        Och2 = self.Omega_cdm0 * self.h**2
        rdrag = (
            55.154
            * np.exp(-72.3 * (w_nu * self.mnu + 0.0006) ** 2)
            / (Obh2**0.12807 * (Obh2 + Och2) ** 0.25351)
        )
        return rdrag


class DESplinedEoSLinearPerturbations:
    """Class for linear perturbations using MGrowth, inheriting from Perturbations parent class."""

    def __init__(
        self,
        background: DESplinedEoSBackground,
        base_linear_perturbations: GriddedPerturbations,
    ) -> None:
        assert background.Omega_k0 == 0, "Non flat geometries not supported"
        # must be binned-DE
        self.background = background
        # must be LCDM
        assert (
            base_linear_perturbations.background.w0 == -1.0
            and base_linear_perturbations.background.wa == 0.0
        ), "Base linear perturbations must be LCDM"
        self.base = base_linear_perturbations

        # is called later in kernels, has to match
        self.z = self.base.z

        # Sort scale factors and redshifts in ascending order (early to late times)
        # hardcoded
        self.z_sorted = np.linspace(0.0, 5.0, 256, endpoint=True)
        # Get scale factors
        self.a = 1.0 / (1.0 + self.z_sorted)
        self.a_sorted = self.a[::-1]

        # hardcoded to save time for f(R) by setting 128 k-values and interpolating later
        self.k = np.logspace(
            np.log10(self.base.k[0]), np.log10(self.base.k[-1]), 128, endpoint=True
        )  # in 1/Mpc
        self.k_len = len(self.k)

        self.z_i = background.z_i
        self.w_i = background.w_i
        self.a_grid = jnp.linspace(1e-4, 1.0, 512)
        z_grid = 1.0 / np.linspace(1e-4, 1.0, 512) - 1.0
        w_vals = w_of_z(z_grid, background.z_i, background.w_i)
        self.w_vals = jnp.array(w_vals)

        # Build background dict for MGrowth
        background_mgrowth = {
            "Omega_m": self.background.Omega_m(np.array([0.0]))[0],
            "h": self.background.h,
            "w0": -1.0,
            "wa": 0.0,
            "a_arr": self.a_sorted,
        }
        # Compute MG and LCDM growth and assign linear growth parameters
        self._compute_growth(background_mgrowth)

    def _compute_growth(self, bg_dict):
        """Handle model-specific MGrowth and LCDM growth evaluation."""
        # D_mg, f_mg = self._compute_growth_w_interp()
        cosmo = mgrowth.w_a(bg_dict)
        D_raw, f_raw = cosmo.growth_parameters(self.a_grid, self.w_vals, use_fast=False)
        D_mg, f_mg = (
            np.repeat(D_raw[::-1, None], self.k_len, axis=1),
            np.repeat(f_raw[::-1, None], self.k_len, axis=1),
        )
        # D_mg, f_mg = D_raw[::-1], f_raw[::-1]

        # Get LCDM growth and construct array over k to be applied as normalisation
        base_cosmo = mgrowth.LCDM(bg_dict)
        D_base_raw, _ = base_cosmo.growth_parameters()
        D_base = D_base_raw[::-1]

        # Interpolate D(z, k) and f(z, k)
        self.dz_interp = interpolate.RectBivariateSpline(
            self.z_sorted, self.k, D_mg, kx=1, ky=1
        )
        self.dz_norm_dz0_interp = interpolate.RectBivariateSpline(
            self.z_sorted, self.k, D_mg / D_mg[0, :], kx=1, ky=1
        )
        self.fz_interp = interpolate.RectBivariateSpline(
            self.z_sorted, self.k, f_mg, kx=1, ky=1
        )
        self.dz_norm_lcdm_interp = interpolate.RectBivariateSpline(
            self.z_sorted, self.k, D_mg / D_base[0, None], kx=1, ky=1
        )
        self.dz_norm_lcdm_z_interp = interpolate.RectBivariateSpline(
            self.z_sorted, self.k, D_mg / D_base[:, None], kx=1, ky=1
        )

    def growth_factor(self, zs, ks) -> np.ndarray:
        """Calculate the growth factor D(z, k) normalized to D(0).

        Parameters
        ----------
        zs : array_like
            Redshifts at which to calculate the growth factor.
        ks : array_like
            Wavenumbers at which to calculate the growth factor.

        Returns
        -------
        np.ndarray
            The growth factor as a function of redshift and wavenumber.
        """
        return self.dz_norm_dz0_interp(zs, ks)

    def growth_rate(self, zs=None, ks=None) -> np.ndarray:
        """Calculate the growth rate for given redshifts and wavenumbers.

        Parameters
        ----------
        zs : array_like, optional
            Redshifts, in increasing order. Defaults to `self.z`.
        ks : array_like, optional
            Wavenumbers in 1/Mpc. The growth rate does not depend on them,
            so they only set the shape of the output.

        Returns
        -------
        np.ndarray
            The growth rate, with shape (nz,) if `ks` is None and (nz, nk)
            otherwise.
        """
        zs = self.z if zs is None else zs
        if ks is None:
            return self.fz_interp(zs, self.k[0])[:, 0]
        return self.fz_interp(zs, ks)

    def matter_power_spectrum(self, zs, ks) -> np.ndarray:
        """Compute the linear matter power spectrum.

        Parameters
        ----------
        ks : numpy.ndarray
            Wavenumber in h Mpc^{-1}.
        zs : numpy.ndarray
            Redshifts.

        Returns
        -------
        np.ndarray
            Linear matter power spectrum at the specified redshifts and scales.
        """
        ps_base = self.base.matter_power_spectrum(0.0, ks)
        Dz_div_Dlcdmz0 = self.dz_norm_lcdm_interp(zs, ks)
        return Dz_div_Dlcdmz0**2 * ps_base

    def sigma8_0(self) -> float:
        """
        Calculate the sigma8 value for the current cosmology.

        Returns:
        --------
        float
            The sigma8 value.
        """
        Dz_div_Dlcdmz0 = self.dz_norm_lcdm_interp(0.0, 0.01)
        return self.base.sigma8_0() * Dz_div_Dlcdmz0

    def sigma12(self) -> np.ndarray:
        r"""RMS linear matter fluctuation in spheres of radius R = 12 Mpc.

        The spectrum is the splined-w linear spectrum, ``P_LCDM(k, 0)`` times
        ``[D_de(z) / D_LCDM(0)]^2``, on the same wavenumber grid as the LCDM
        base. The result is aligned with ``self.z``.
        """
        R = 12.0
        k = self.base.k
        pk = np.asarray(self.matter_power_spectrum(self.z, k), dtype=float)
        pk = np.reshape(pk, (np.size(self.z), np.size(k)))
        x = k * R
        window = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
        variance = np.trapezoid(k**2 * pk * window**2, x=k, axis=-1) / (2.0 * np.pi**2)
        return np.sqrt(variance)


class DESplinedEoSNonlinearPerturbations:
    """Class for nonlinear (pseudo) perturbations using MGrowth, inheriting from Perturbations parent class."""

    def __init__(
        self,
        background: DESplinedEoSBackground,
        linearperturbations: WithDarkEnergyGrowthSplines,
        redshifts: np.ndarray,
        log10TAGN: Optional[float] = None,
        w_eq: Optional[bool] = True,
    ):
        """Initialize the HMemuNonLinearPerturbations intance."""
        assert background.Omega_k0 == 0, "Non flat geometries not supported"

        redshift_max = HM2020_emu.emulator["nonlinear"]["bounds"]["z"][1]

        self.z = redshifts[redshifts <= redshift_max]
        # splined DE background
        self.background = background
        # splined DE linear perturbations
        self.de_lin = linearperturbations

        if w_eq:
            w0, dz_wcdm = equivalent_wcdm_growth(
                self.background,
                self.z,
                lambda z: get_de_density(z, self.background.z_i, self.background.w_i),
            )
            # D of this model over D of the matched constant-w model.
            # dz_interp is k-independent; 0.01 only picks one column.
            d_model = self.de_lin.dz_interp(self.z, np.full(len(self.z), 0.01))[:, 0]
            rescale_factor = d_model / dz_wcdm
        else:
            rescale_factor = self.de_lin.dz_norm_lcdm_z_interp(
                self.z, np.full(len(self.z), 0.01)
            )[:, 0]
            w0 = np.tile(-1.0, len(self.z))

        self.params_hm_emu = {
            "omega_cdm": self.background.Omega_cdm0,
            "omega_baryon": self.background.Omega_b0,
            # modify for pseudo-power spectrum
            "As": self.background.As * rescale_factor**2,
            "ns": self.background.ns,
            "hubble": self.background.H0 / 100,
            "neutrino_mass": self.background.mnu,
            "w0": w0,
            "wa": 0.0,
        }
        baryonic_boost = log10TAGN is not None

        if baryonic_boost:
            self.params_hm_emu["log10TAGN"] = log10TAGN

        hm_bounds = HM2020_emu.emulator["nonlinear"]["bounds"]

        for key in self.params_hm_emu.keys():
            if key not in ["As", "w0"]:
                if np.prod(self.params_hm_emu[key] - hm_bounds[key]) > 0:
                    raise ValueError("HMcode 2020 NL emulator out of range.")
                else:
                    self.params_hm_emu[key] = np.tile(
                        self.params_hm_emu[key], len(self.z)
                    )
            else:
                check = np.array(
                    [
                        np.prod(As_i - hm_bounds["As"])
                        for As_i in self.params_hm_emu["As"]
                    ]
                )
                if (check > 0).any():
                    raise ValueError("As re-scaled is out of range.")
                check = np.array(
                    [
                        np.prod(w0_i - hm_bounds["w0"])
                        for w0_i in self.params_hm_emu["w0"]
                    ]
                )
                if (check > 0).any():
                    raise ValueError("w0 equality for re-scaling is out of range.")

        self.params_hm_emu["z"] = self.z

        _, Pk = HM2020_emu.get_nonlinear_pk(
            nonu=False, **self.params_hm_emu, baryonic_boost=baryonic_boost
        )

        k_emu = HM2020_emu.emulator["nonlinear"]["k"] * self.background.h

        # Low-k extrapolation.
        # Done this way to use Pk array instead of calling an interpolator
        # This only works if the redshift array is exactly the same within
        # range. This should be, but we should probably make sure in some way
        Pk_lin_mask_k = linearperturbations.k < k_emu[0]
        Pk_lin_mask_z = linearperturbations.z <= redshift_max
        Pk_lin = linearperturbations.matter_power_spectrum(
            linearperturbations.z, linearperturbations.k
        )[Pk_lin_mask_z][:, Pk_lin_mask_k]
        k_all = np.concatenate((linearperturbations.k[Pk_lin_mask_k], k_emu))
        Pk_all = np.concatenate((Pk_lin, self.background.h**-3 * Pk), axis=1)

        # Warning: a lot of parameters currently hard-coded
        k_out, z_out, Pk_out = extend_spectra(
            k_all,
            self.z,
            Pk_all,
            flag_range=True,
            option_wavenumber="power_law",
            option_redshift="power_law",
            extrap_z=redshifts,
            option_cosmo="const",
            ns=self.background.ns,
        )

        self.k = k_out
        self.z = z_out
        self.Pk = Pk_out

        pk_interp = interpolate.RectBivariateSpline(self.z, self.k, self.Pk, kx=1, ky=1)

        self.Pk_interp = pk_interp

    def matter_power_spectrum(self, zs, ks):
        r"""Compute the linear matter power spectrum.

        Parameters
        ----------
        ks: numpy.ndarray
            Wave number in h Mpc^{-1}

        zs: numpy.ndarray
            redshifts

        Returns
        -------
        pk: numpy.ndarray
            Linear matter power spectrum at the specified scale
            and redshift

        """
        return self.Pk_interp(zs, ks)

    def growth_factor(self, zs, ks) -> np.ndarray:
        r"""Calculate the growth factor for given redshifts and wavenumbers.

        .. math::
            D(z, k) =\sqrt{P_{\rm \delta\delta}(z, k)\
            /P_{\rm \delta\delta}(z=0, k)}\\

        and normalizes as for :math:`D(z)/D(0)`.


        Parameters:
        -----------
        zs : array_like
            Redshifts at which to calculate the growth factor.
        ks : array_like
            Wavenumbers at which to calculate the growth factor.

        Returns:
        --------
        np.ndarray
            The growth factor as a function of redshift and wavenumber.
        """
        return self.de_lin.growth_factor(zs, ks)

    def growth_rate(self, zs=None, ks=None) -> np.ndarray:
        """Growth rate of the linear perturbations, see their `growth_rate`.

        Without `zs`, it is evaluated on `self.z`, the redshift grid of this
        instance.
        """
        return self.de_lin.growth_rate(self.z if zs is None else zs, ks)

    def sigma8_0(self) -> float:
        """Retrieve sigma8 at z=0."""

        return self.de_lin.sigma8_0()
