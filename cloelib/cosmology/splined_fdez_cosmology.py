"""Implementation of Background and Perturbation cosmology for binned density of dark energy."""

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


def _require_fde_unity_at_z0(z_i, fde_i):
    """``E(0) = 1`` only if ``f_DE(0) = 1``.

    A knot at ``z = 0`` is ``f_DE(0)``, so its amplitude has to be 1.
    """
    z_knots = np.asarray(z_i, dtype=float).reshape(-1)
    fde = np.asarray(fde_i, dtype=float).reshape(-1)
    if z_knots.size == 0 or fde.size == 0:
        return
    if z_knots[0] == 0.0 and not np.isclose(fde[0], 1.0):
        raise ValueError(
            "fde_i[0] must be 1 when z_i[0] == 0, so that "
            "Omega_m0 + (1 - Omega_m0) * f_DE(0) = 1. "
            f"Got fde_i[0] = {fde[0]}."
        )


def _free_fde_knots(z_i, fde_i):
    """Knots owned by the spline once the low-redshift cubic is in use.

    ``f_DE(0)`` is fixed to 1. A knot at ``z = 0`` is that anchor, not a
    free node. The cubic runs from the anchor to the first knot at ``z > 0``.
    """
    z_knots = np.asarray(z_i, dtype=float).reshape(-1)
    fde = np.asarray(fde_i, dtype=float).reshape(-1)
    if z_knots.size != fde.size or z_knots.size == 0:
        raise ValueError("z_i and fde_i must be non-empty and the same length")
    if z_knots[0] == 0.0:
        if z_knots.size < 2:
            raise ValueError(
                "w0_transition needs a knot at z > 0 so f_DE can "
                "transition from 1 at z = 0 to f_DE at that knot"
            )
        z_free = z_knots[1:]
        f_free = fde[1:]
    elif z_knots[0] > 0.0:
        z_free = z_knots
        f_free = fde
    else:
        raise ValueError("with w0_transition, z_i must start at z = 0 or z > 0")
    if float(z_free[0]) <= 0.0:
        raise ValueError(
            "the first free f_DE knot must lie at z > 0 so f_DE can "
            "transition to 1 at z = 0"
        )
    return z_free, f_free


def _lowz_fde_cubic(z, z1, f1, w0_transition):
    """Cubic from 1 at ``z = 0`` to ``f1`` at ``z1``, flat at ``z1``.

    Same polynomial as the first-bin ramp in ``binned_fdez_cosmology``.
    ``w0_transition`` is ``w(z=0)`` of this ramp, not the cosmological
    ``w_0``. It sets ``df/dz(0) = 3(w0_transition + 1)``. ``-1`` has zero
    slope at the origin. The value and the slope at ``z1`` match a
    constant continuation at ``f1``.
    """
    z_arr = np.asarray(z, dtype=float)
    z1 = float(z1)
    f1 = float(f1)
    B = 3.0 * (float(w0_transition) + 1.0)
    C = 3.0 * (f1 - 1.0) / z1**2 - 2.0 * B / z1
    D = -2.0 * (f1 - 1.0) / z1**3 + B / z1**2
    return 1.0 + B * z_arr + C * z_arr**2 + D * z_arr**3


def _spline_fde(z, z_free, f_free):
    """Cubic spline of the free knots, held fixed outside their range."""
    z_arr = np.asarray(z, dtype=float)
    if z_free.size == 1:
        return np.full(z_arr.shape, float(f_free[0]), dtype=float)
    spl = CubicSpline(z_free, f_free)
    return np.asarray(spl(np.clip(z_arr, z_free[0], z_free[-1])), dtype=float)


def fde_of_z(z, z_i, fde_i, w0_transition=None):
    """Splined ``f_DE(z)``, optionally joined to 1 at ``z = 0`` by a cubic.

    ``w0_transition is None`` builds a cubic spline through every knot and
    holds ``f_DE`` at the end knots outside that range. A knot at ``z = 0``
    must have amplitude 1, since that knot is ``f_DE(0)``.

    A finite ``w0_transition`` is ``w(z=0)`` of a cubic on ``[0, z_1]``,
    where ``z_1`` is the first knot at ``z > 0``. The cubic starts at
    ``f_DE(0) = 1`` and reaches that knot's amplitude with zero slope:
    the same ramp as a binned ``f_DE``. Above ``z_1``, ``f_DE`` is the
    cubic spline of the knots at ``z > 0``, so those nodes are unchanged
    by ``w0_transition``. The spline keeps its own slope at ``z_1``.
    """
    _require_fde_unity_at_z0(z_i, fde_i)
    if w0_transition is None:
        z = np.asarray(z)
        # spl_i = make_interp_spline(z_i, fde_i)
        spl_i = CubicSpline(z_i, fde_i)
        return spl_i(np.clip(z, z_i[0], z_i[-1]))

    z_free, f_free = _free_fde_knots(z_i, fde_i)
    z1 = float(z_free[0])
    z_arr = np.asarray(z, dtype=float)
    scalar = z_arr.ndim == 0
    z_arr = np.atleast_1d(z_arr)
    fde = _spline_fde(z_arr, z_free, f_free)
    below = z_arr < z1
    if np.any(below):
        fde = np.array(fde, dtype=float, copy=True)
        fde[below] = _lowz_fde_cubic(z_arr[below], z1, f_free[0], w0_transition)
    if scalar:
        return fde[0]
    return fde


def get_de_density(z, z_i, fde_i, w0_transition=None):
    z = np.asarray(z)
    fde_grid = np.asarray(
        fde_of_z(z, z_i, fde_i, w0_transition=w0_transition), dtype=float
    )
    return fde_grid


def theta_to_H0(
    theta,
    omch2,
    ombh2,
    z_i,
    fde_i,
    omega_k=0.0,
    mnu=0.06,
    TCMB=2.7255,
    nnu=3.044,
    h0_bracket=(50.0, 90.0),
    w0_transition=None,
):
    """H0 in km/s/Mpc for this splined ``f_DE(z)``, given ``theta = r_s / D_M(z_*)``.

    ``f_DE(z)`` is held at the end nodes outside ``z_i``, so the nodes should
    cover the redshifts out to last scattering. ``w0_transition`` is forwarded
    to :func:`get_de_density`.
    """
    return _theta_to_H0(
        theta,
        omch2,
        ombh2,
        lambda z: get_de_density(z, z_i, fde_i, w0_transition=w0_transition),
        omega_k=omega_k,
        mnu=mnu,
        TCMB=TCMB,
        nnu=nnu,
        h0_bracket=h0_bracket,
    )


class DESplinedDensityBackground:
    """Beyond w0wa-background cosmological calculations."""

    def __init__(
        self,
        cosmology_dict: dict,
        z_i: np.ndarray,
        fde_i: np.ndarray,
        w0_transition: Optional[float] = None,
    ) -> None:
        """
        Initialize the background.

        ``cosmology_dict`` supplies ``Omega_b0``, ``Omega_cdm0`` and ``H0``, or
        ``Omch2``, ``Ombh2`` together with ``H0`` or CosmoMC's ``cosmomc_theta``
        (``100 theta_*``). Small omegas take precedence when both sets are
        supplied. ``cosmomc_theta`` is converted to ``H0`` with this spline in
        ``f_DE(z)``.

        Args:
            cosmology_dict (dict): Cosmological parameters.
            z_i (np.ndarray): Redshift knots of the spline.
            fde_i (np.ndarray): ``f_DE`` at those knots. If ``z_i[0] == 0``,
                ``fde_i[0]`` must be 1.
            w0_transition (float or None): ``w(z=0)`` of the cubic from
                ``f_DE(0) = 1`` to the first knot at ``z > 0``. ``None``
                keeps the spline through every knot. See :func:`fde_of_z`.
        """
        self.z_i = z_i
        self.fde_i = fde_i
        self.w0_transition = None if w0_transition is None else float(w0_transition)
        _require_fde_unity_at_z0(self.z_i, self.fde_i)
        if self.w0_transition is not None:
            _free_fde_knots(self.z_i, self.fde_i)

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
        DE_z_grid = get_de_density(
            zs, self.z_i, self.fde_i, w0_transition=self.w0_transition
        )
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
        DE_z_grid = get_de_density(
            zs, self.z_i, self.fde_i, w0_transition=self.w0_transition
        )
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
        DE_z_grid = get_de_density(
            zs, self.z_i, self.fde_i, w0_transition=self.w0_transition
        )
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


class DESplinedDensityLinearPerturbations:
    """Class for linear perturbations using MGrowth, inheriting from Perturbations parent class."""

    def __init__(
        self,
        background: DESplinedDensityBackground,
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
        self.fde_i = background.fde_i
        self.w0_transition = background.w0_transition
        self.a_grid = jnp.linspace(1e-4, 1.0, 512)
        z_grid = 1.0 / np.linspace(1e-4, 1.0, 512) - 1.0
        fde_vals = fde_of_z(
            z_grid, background.z_i, background.fde_i, w0_transition=self.w0_transition
        )
        self.fde_vals = jnp.array(fde_vals)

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
        cosmo = mgrowth.fde_a_spline(bg_dict)
        D_raw, f_raw = cosmo.growth_parameters(
            jnp.asarray(self.fde_vals), jnp.asarray(self.a_grid)
        )
        D_mg, f_mg = (
            np.repeat(D_raw[::-1, None], self.k_len, axis=1),
            np.repeat(f_raw[::-1, None], self.k_len, axis=1),
        )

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

        The spectrum is the splined-f_DE linear spectrum, ``P_LCDM(k, 0)`` times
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


class DESplinedDensityNonlinearPerturbations:
    """Class for nonlinear (pseudo) perturbations using MGrowth, inheriting from Perturbations parent class."""

    def __init__(
        self,
        background: DESplinedDensityBackground,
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
                lambda z: get_de_density(
                    z,
                    self.background.z_i,
                    self.background.fde_i,
                    w0_transition=self.background.w0_transition,
                ),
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
