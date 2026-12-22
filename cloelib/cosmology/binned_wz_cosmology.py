"""Implementation of Background and Perturbation cosmology for binned equation of state of dark energy."""

# cloelib imports
from cloelib.utils.constants import SPEED_OF_LIGHT
from cloelib.utils.extrapolator import extend_spectra
from cloelib.cosmology.cosmology import (
    GriddedPerturbations,
    WithDarkEnergyGrowthSplines,
)

# General imports
import numpy as np
from typing import Optional
from scipy import interpolate
import jax.numpy as jnp


from cloelib.cosmology.theta_h0 import equivalent_wcdm_growth
from cloelib.cosmology.theta_h0 import theta_to_H0 as _theta_to_H0

# Gauss–Legendre nodes for the comoving-distance integral. Within one w bin the
# integrand is analytic, and panels no wider than `_CHI_PANEL` stay at the
# roundoff of scipy.quad (which is what this method used to call per step).
_CHI_GL_X, _CHI_GL_W = np.polynomial.legendre.leggauss(16)
_CHI_PANEL = 2.0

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


def get_z_bin(z, zbin_edges):
    """
    Returns the bin index for a given redshift value.

    Parameters:
    -----------
    z : float or array-like
        Redshift value(s) to bin
    zbin_edges : array-like
        Array of bin edges (must be sorted in ascending order)

    Returns:
    --------
    bin_index : int or array
        Bin index (0-indexed). Returns -1 for values below the first edge
        and len(zbin_edges)-2 for values at or above the last edge.
    """
    # A Python float and a 0-d array (what ``np.asarray`` makes from one)
    # are both a single redshift. ``np.isscalar`` misses the 0-d array.
    z_in = np.asarray(z)
    is_scalar = z_in.ndim == 0
    z = np.atleast_1d(z_in)
    zbin_edges = np.asarray(zbin_edges)

    # np.digitize returns the index of the bin (1-indexed)
    # right=False means left edge inclusive, right edge exclusive
    bin_idx = np.digitize(z, zbin_edges, right=False) - 1

    # Handle edge cases:
    # - Values below first edge get -1
    # - Values at or above last edge get the last bin index
    bin_idx = np.clip(bin_idx, -1, len(zbin_edges) - 2)
    bin_idx[z >= zbin_edges[-1]] = len(zbin_edges) - 2

    return int(bin_idx.item()) if is_scalar else bin_idx


def _interior_windows(zbin_edges, transition):
    """Centres and half-widths of the smoothstep on each interior edge.

    The window is ``transition`` times the narrower adjacent bin, split
    equally on either side of the edge. The first edge and the outer edge
    of the last bin are not included: those stretches stay at the bin value.
    """
    edges = np.asarray(zbin_edges, dtype=float)
    z_edge = edges[1:-1]
    if z_edge.size == 0:
        return z_edge, z_edge.copy()
    left = z_edge - edges[:-2]
    right = edges[2:] - z_edge
    half = 0.5 * float(transition) * np.minimum(left, right)
    return z_edge, half


def _smoothstep_delta_integral(z, z_lo, width, w_left, w_right):
    """∫ from ``z_lo`` to ``z`` of ``(1+w)/(1+z')`` for one smoothstep.

    ``w`` goes from ``w_left`` to ``w_right`` on ``[z_lo, z_lo + width]``
    with ``s = x^2 (3 - 2x)``. The antiderivative is exact.
    """
    u_lo = 1.0 + z_lo
    t = np.asarray(z, dtype=float) - z_lo
    log_term = np.log1p(t / u_lo)
    smooth = (3.0 / width**2) * (0.5 * t**2 - u_lo * t + u_lo**2 * log_term) - (
        2.0 / width**3
    ) * (t**3 / 3.0 - 0.5 * u_lo * t**2 + u_lo**2 * t - u_lo**3 * log_term)
    return (1.0 + w_left) * log_term + (w_right - w_left) * smooth


def _check_w_transition(w_transition):
    transition = float(w_transition)
    if transition < 0.0 or transition > 1.0:
        raise ValueError(f"w_transition must be between 0 and 1, got {transition}")
    return transition


def get_w(z, zbin_edges, w_i, w_transition=0.0):
    """Binned ``w(z)``. Interior edges can be smoothsteps; the outer edges are flat.

    ``w_transition = 0`` leaves every bin at its constant ``w_i``. A value in
    ``(0, 1]`` replaces each edge between neighbouring bins by a smoothstep
    of width ``w_transition`` times the narrower adjacent bin. Redshifts
    below the first edge keep ``w_i[0]``, and redshifts above the last edge
    keep ``w_i[-1]``: there is no ramp from the first bin down to ``z = 0``,
    and the outer edge of the last bin is not smoothed.
    """
    transition = _check_w_transition(w_transition)
    z_in = np.asarray(z, dtype=float)
    scalar = z_in.ndim == 0
    z_arr = np.atleast_1d(z_in)
    w = np.asarray(w_i, dtype=float)
    edges = np.asarray(zbin_edges, dtype=float)
    bins = np.maximum(get_z_bin(z_arr, edges), 0)
    wz = np.asarray(w[bins], dtype=float)
    if transition > 0.0:
        z_edge, half = _interior_windows(edges, transition)
        for edge, h, left, right in zip(z_edge, half, w[:-1], w[1:]):
            if h <= 0.0:
                continue
            inside = (z_arr >= edge - h) & (z_arr < edge + h)
            x = (z_arr - (edge - h)) / (2.0 * h)
            s = x * x * (3.0 - 2.0 * x)
            wz = np.where(inside, (1.0 - s) * left + s * right, wz)
    if scalar:
        return wz[0]
    return wz


def _step_de_density(z, zbin_edges, zbin_widths, zbin_centers, w_i):
    """``f_DE`` for piecewise-constant ``w``, normalised at the first edge."""
    z = np.asarray(z)
    bins = get_z_bin(z, zbin_edges)

    # Pre-compute ratio terms for all bins (vectorized, done once)
    # These don't depend on z, so compute once and reuse
    ratios = (
        (1 + zbin_centers + (zbin_widths / 2)) / (1 + zbin_centers - (zbin_widths / 2))
    ) ** (3.0 * (1.0 + w_i))

    # Pre-compute cumulative products for all possible bin ranges
    # cumprod[i] = product of ratios[0] * ratios[1] * ... * ratios[i-1]
    cumprod = np.concatenate([[1.0], np.cumprod(ratios)])

    # Pre-compute denominator terms for all bins
    denom_terms = 1 + zbin_centers - zbin_widths / 2

    # Vectorized computation
    # For each z, get the product from cumulative products
    # Use np.maximum to handle negative bin indices
    bin_idx_safe = np.maximum(0, bins)
    products = cumprod[bin_idx_safe]

    # Compute final density vectorized
    rho = ((1 + z) / denom_terms[bin_idx_safe]) ** (
        3.0 * (1.0 + w_i[bin_idx_safe])
    ) * products

    return rho


def _smooth_de_density(z_arr, zbin_edges, w_i, transition):
    """Exact ``f_DE`` for ``get_w`` with a positive ``w_transition``.

    ``f_DE(z) = exp(3 ∫ (1+w)/(1+z') dz')``, with the integral anchored so
    ``f_DE = 1`` at the first edge. Plateaus use the constant-``w`` power
    law; each interior window uses the smoothstep antiderivative.
    """
    edges = np.asarray(zbin_edges, dtype=float)
    w = np.asarray(w_i, dtype=float)
    anchor = float(edges[0])
    z_edge, half = _interior_windows(edges, transition)
    if z_edge.size == 0:
        return ((1.0 + z_arr) / (1.0 + anchor)) ** (3.0 * (1.0 + float(w[0])))

    lo = z_edge - half
    hi = z_edge + half
    rho = np.full(z_arr.shape, np.nan, dtype=float)
    opening = z_arr <= lo[0]
    if np.any(opening):
        rho[opening] = ((1.0 + z_arr[opening]) / (1.0 + anchor)) ** (
            3.0 * (1.0 + float(w[0]))
        )

    f_hi_prev = 1.0
    hi_prev = anchor
    for k in range(z_edge.size):
        w_left = float(w[k])
        w_right = float(w[k + 1])
        if k == 0:
            f_lo = ((1.0 + lo[0]) / (1.0 + anchor)) ** (3.0 * (1.0 + w_left))
        else:
            f_lo = f_hi_prev * ((1.0 + lo[k]) / (1.0 + hi_prev)) ** (
                3.0 * (1.0 + w_left)
            )
        width = float(hi[k] - lo[k])
        if width > 0.0:
            dI = float(_smoothstep_delta_integral(hi[k], lo[k], width, w_left, w_right))
            f_hi = f_lo * np.exp(3.0 * dI)
            inside = (z_arr > lo[k]) & (z_arr < hi[k])
            if np.any(inside):
                dI_z = _smoothstep_delta_integral(
                    z_arr[inside], lo[k], width, w_left, w_right
                )
                rho[inside] = f_lo * np.exp(3.0 * dI_z)
        else:
            f_hi = f_lo
        if k + 1 < z_edge.size:
            after = (z_arr >= hi[k]) & (z_arr <= lo[k + 1])
        else:
            after = z_arr >= hi[k]
        if np.any(after):
            rho[after] = f_hi * ((1.0 + z_arr[after]) / (1.0 + hi[k])) ** (
                3.0 * (1.0 + w_right)
            )
        f_hi_prev = f_hi
        hi_prev = float(hi[k])
    return rho


def get_de_density(z, zbin_edges, zbin_widths, zbin_centers, w_i, w_transition=0.0):
    """Dark-energy density for binned ``w(z)``, equal to 1 at the first edge.

    ``w_transition = 0`` keeps ``w`` piecewise constant, so each bin
    contributes ``((1+z)/(1+z_left))**(3(1+w))``. ``w_transition`` in
    ``(0, 1]`` replaces every interior edge by the same smoothstep used for
    binned ``f_DE``, of width ``w_transition`` times the narrower adjacent
    bin, and this returns the exact integral of that ``w(z)``. The first
    bin stays at ``w_i[0]`` all the way to ``z = 0`` (no ramp up to the bin
    centre), and the outer edge of the last bin stays at ``w_i[-1]``.
    """
    transition = _check_w_transition(w_transition)
    if transition == 0.0:
        return _step_de_density(z, zbin_edges, zbin_widths, zbin_centers, w_i)
    z_in = np.asarray(z, dtype=float)
    scalar = z_in.ndim == 0
    z_arr = np.atleast_1d(z_in)
    rho = _smooth_de_density(z_arr, zbin_edges, w_i, transition)
    if scalar:
        return rho[0]
    return rho


def get_de_density_i(z, zbin_edges, zbin_widths, zbin_centers, w_i, w_transition=0.0):
    return get_de_density(z, zbin_edges, zbin_widths, zbin_centers, w_i, w_transition)


def theta_to_H0(
    theta,
    omch2,
    ombh2,
    w_i,
    zbin_edges,
    zbin_widths,
    zbin_centers,
    omega_k=0.0,
    mnu=0.06,
    TCMB=2.7255,
    nnu=3.044,
    h0_bracket=(50.0, 90.0),
    w_transition=0.0,
):
    """H0 in km/s/Mpc for this binned ``w(z)``, given ``theta = r_s / D_M(z_*)``."""
    return _theta_to_H0(
        theta,
        omch2,
        ombh2,
        lambda z: get_de_density(
            z, zbin_edges, zbin_widths, zbin_centers, w_i, w_transition
        ),
        omega_k=omega_k,
        mnu=mnu,
        TCMB=TCMB,
        nnu=nnu,
        h0_bracket=h0_bracket,
    )


class DEBinnedEoSBackground:
    """Beyond w0wa-background cosmological calculations."""

    def __init__(
        self,
        cosmology_dict: dict,
        zbin_edges: np.ndarray,
        w_i: np.ndarray,
        w_transition: float = 0.0,
    ) -> None:
        """
        Initialize the CAMBBackground instance with cosmological parameters.

        Args:
            H0 (float): Hubble parameter in [km/s/Mpc].
            Omega_b0 (float): Baryonic matter density parameter.
            Omega_cdm0 (float): Cold dark matter density parameter.
            Omega_k0(float): Curvature density parameter.
            As (float): Scalar amplitude of primordial fluctuations.
            ns (float): Scalar spectral index.
            mnu (float): Total sum of neutrino mass in [eV].
            zbin_edges (np.ndarray): Array of bin edges for the redshift bins.
            w_i (np.ndarray): Array of equation of state parameters for the redshift bins.
            w_transition (float): ``0`` keeps ``w`` piecewise constant.
                A value in ``(0, 1]`` smooths each interior edge over that
                fraction of the narrower adjacent bin. The first bin and the
                outer edge of the last bin stay flat.
        """
        self.zbin_edges = zbin_edges
        self.zbin_widths = np.diff(zbin_edges)
        self.zbin_centers = 0.5 * (zbin_edges[1:] + zbin_edges[:-1])
        self.w_i = w_i
        self.w_transition = _check_w_transition(w_transition)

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
        DE_z_grid = self._de_density(zs)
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

    def _w(self, zs):
        """Binned ``w(z)``, including the interior smoothstep when ``w_transition > 0``."""
        return get_w(zs, self.zbin_edges, self.w_i, self.w_transition)

    def _de_density(self, zs):
        return get_de_density(
            zs,
            self.zbin_edges,
            self.zbin_widths,
            self.zbin_centers,
            self.w_i,
            self.w_transition,
        )

    def _expansion(self, zs: np.ndarray) -> np.ndarray:
        """E(z) = H(z)/H0 from the analytic binned-w dark-energy density."""
        de = self._de_density(zs)
        return np.sqrt(self.Omega_m0 * (1.0 + zs) ** 3 + (1.0 - self.Omega_m0) * de)

    def comoving_distance(self, zs: np.ndarray) -> np.ndarray:
        """
        Return the comoving distance as a function of redshift.

        The integral is the same one previously evaluated with ``scipy.quad``
        on each redshift step. It is now a 16-point Gauss–Legendre rule on
        panels split at the ``w`` bin edges and, when ``w_transition > 0``,
        at the smoothstep windows (and capped at width 2), which matches that
        quadrature to its own tolerance. Repeated calls with the same
        redshifts reuse the result.

        Args:
            zs (np.ndarray): Array of redshifts.

        Returns:
            np.ndarray: Comoving distance values.
        """
        zs = np.asarray(zs, dtype=float)
        key = (zs.shape, np.ascontiguousarray(zs).tobytes())
        cached = getattr(self, "_comoving_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1].copy()

        z_max = float(np.max(zs)) if zs.size else 0.0
        breaks = self.zbin_edges[(self.zbin_edges > 0.0) & (self.zbin_edges < z_max)]
        if self.w_transition > 0.0:
            z_edge, half = _interior_windows(self.zbin_edges, self.w_transition)
            if z_edge.size:
                windows = np.concatenate((z_edge - half, z_edge + half))
                breaks = np.concatenate((np.ravel(breaks), windows))
                breaks = breaks[(breaks > 0.0) & (breaks < z_max)]
        nodes = np.unique(np.concatenate((np.array([0.0]), np.ravel(zs), breaks)))
        pieces = [nodes[0]]
        for left, right in zip(nodes[:-1], nodes[1:]):
            n_panel = int(np.ceil((right - left) / _CHI_PANEL))
            pieces.extend(np.linspace(left, right, n_panel + 1)[1:])
        nodes = np.asarray(pieces)
        left, right = nodes[:-1], nodes[1:]
        half = 0.5 * (right - left)
        mid = 0.5 * (right + left)
        z = mid[:, None] + half[:, None] * _CHI_GL_X
        inv_e = 1.0 / self._expansion(z)
        chi_nodes = (
            np.cumsum(half * (inv_e @ _CHI_GL_W)) * (SPEED_OF_LIGHT / 1000.0) / self.H0
        )
        index = np.searchsorted(nodes, zs)
        chi = np.zeros(zs.shape, dtype=float)
        positive = index > 0
        chi[positive] = chi_nodes[index[positive] - 1]
        self._comoving_cache = (key, chi)
        return chi.copy()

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
        DE_z_grid = self._de_density(zs)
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
        DE_z_grid = self._de_density(zs)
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


class DEBinnedEoSLinearPerturbations:
    """Class for linear perturbations using MGrowth, inheriting from Perturbations parent class."""

    def __init__(
        self,
        background: DEBinnedEoSBackground,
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

        self.zbin_edges = background.zbin_edges
        self.zbin_widths = background.zbin_widths
        self.zbin_centers = background.zbin_centers
        self.w_i = background.w_i
        self.w_transition = background.w_transition
        self.a_grid = jnp.linspace(1e-4, 1.0, 512)
        z_grid = 1.0 / np.linspace(1e-4, 1.0, 512) - 1.0
        self.w_vals = jnp.asarray(
            get_w(z_grid, background.zbin_edges, self.w_i, self.w_transition)
        )

        # Build background dict for MGrowth
        background_mgrowth = {
            "Omega_m": self.background.Omega_m(np.array([0.0]))[0],
            "h": self.background.h,
            "w0": -1.0,
            "wa": 0.0,
            "a_arr": self.a_sorted,
        }
        # Compute MG and LCDM/wCDM growth and assign linear growth parameters
        self._compute_growth(background_mgrowth)

    def _compute_growth(self, bg_dict):
        """Handle model-specific MGrowth and LCDM growth evaluation."""
        # D_mg, f_mg = self._compute_growth_w_interp()
        cosmo = mgrowth.w_a(bg_dict)
        D_raw, f_raw = cosmo.growth_parameters(self.a_grid, self.w_vals, use_fast=False)
        D_raw = np.asarray(D_raw)
        f_raw = np.asarray(f_raw)
        # A stiff w(a) hits the step cap and comes back non-finite. Reject it
        # here so the sampler gets an exception instead of waiting or storing NaN.
        if not (np.isfinite(D_raw).all() and np.isfinite(f_raw).all()) or np.any(
            D_raw <= 0.0
        ):
            raise ValueError("binned growth integration failed")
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

        The spectrum is the binned-w linear spectrum, ``P_LCDM(k, 0)`` times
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


class DEBinnedEoSNonlinearPerturbations:
    """Class for nonlinear (pseudo) perturbations using MGrowth, inheriting from Perturbations parent class."""

    def __init__(
        self,
        background: DEBinnedEoSBackground,
        linearperturbations: WithDarkEnergyGrowthSplines,
        redshifts: np.ndarray,
        log10TAGN: Optional[float] = None,
        w_eq: Optional[bool] = True,
    ):
        """Initialize the HMemuNonLinearPerturbations intance."""
        assert background.Omega_k0 == 0, "Non flat geometries not supported"

        redshift_max = HM2020_emu.emulator["nonlinear"]["bounds"]["z"][1]

        self.z = redshifts[redshifts <= redshift_max]
        # binned DE background
        self.background = background
        # binned DE linear perturbations
        self.de_lin = linearperturbations

        if w_eq:
            w0, dz_wcdm = self.solve_equality_wCDM()
            # D of the binned model over D of the matched constant-w model.
            # dz_interp is k-independent; 0.01 only picks one column.
            d_binned = self.de_lin.dz_interp(self.z, np.full(len(self.z), 0.01))[:, 0]
            rescale_factor = d_binned / dz_wcdm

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

    def solve_equality_wCDM(self):
        """Constant ``w`` and its growth, matched at every sample redshift."""
        background = self.background
        return equivalent_wcdm_growth(
            background,
            self.z,
            lambda z: get_de_density(
                z,
                background.zbin_edges,
                background.zbin_widths,
                background.zbin_centers,
                background.w_i,
                background.w_transition,
            ),
        )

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
