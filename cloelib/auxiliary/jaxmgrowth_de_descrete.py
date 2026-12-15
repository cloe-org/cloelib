import numpy as np
import jax.numpy as jnp
from jax.experimental.ode import odeint
from jax import jit
from scipy.special import hyp2f1
from scipy.integrate import quad


def get_z_bin_jax(z, zbin_edges):
    """JAX-compatible bin index for use inside jit/odeint."""
    zbin_edges = jnp.asarray(zbin_edges)
    bin_idx = jnp.digitize(z, zbin_edges, right=False) - 1
    last = zbin_edges.shape[0] - 2
    bin_idx = jnp.clip(bin_idx, 0, last)
    bin_idx = jnp.where(z >= zbin_edges[-1], last, bin_idx)
    return bin_idx


@jit
def interp1d_jax(x, xp, fp):
    """
    JAX-compatible 1D linear interpolation function.

    Args:
        x   (array): points at which to interpolate
        xp  (array): 1D array of x-coordinates (must be sorted)
        fp  (array): 1D array of y-coordinates corresponding to xp

    Returns:
        array: interpolated values at x
    """
    n = xp.shape[0]
    indices = jnp.clip(jnp.searchsorted(xp, x) - 1, 0, n - 2)
    x0 = xp[indices]
    x1 = xp[indices + 1]
    y0 = fp[indices]
    y1 = fp[indices + 1]
    dx = x1 - x0
    # Avoid division by zero (shouldn't happen for sorted arrays, but safety check)
    dx_safe = jnp.where(dx == 0, 1.0, dx)
    return y0 + (y1 - y0) * (x - x0) / dx_safe


@jit
def interp1d_deriv_jax(x, xp, fp):
    """Local slope of the piecewise-linear interpolant used by interp1d_jax."""
    n = xp.shape[0]
    indices = jnp.clip(jnp.searchsorted(xp, x) - 1, 0, n - 2)
    dx = xp[indices + 1] - xp[indices]
    dx_safe = jnp.where(dx == 0, 1.0, dx)
    return (fp[indices + 1] - fp[indices]) / dx_safe


@jit
def trapz_jax(y, x):
    """
    JAX-compatible trapezoidal integration.

    Args:
        y   (array): function values
        x   (array): integration points (must be sorted)

    Returns:
        scalar: integral value
    """
    dx = x[1:] - x[:-1]
    return jnp.sum(0.5 * dx * (y[1:] + y[:-1]))


@jit
def cumulative_integral(y, x):
    """
    JAX-compatible cumulative trapezoidal integration.

    Args:
        y   (array): function values
        x   (array): integration points (must be sorted)

    Returns:
        array: cumulative integral values (same length as x, first value is 0)
    """
    dx = x[1:] - x[:-1]
    trapz_contrib = 0.5 * dx * (y[:-1] + y[1:])
    cumsum = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(trapz_contrib)])
    return cumsum


_N_FDE_INTEGRAL = 128


def _fde_integral(a, a_grid, w_vals):
    """∫_a^1 3(1+w(a'))/a' da', sampled uniformly in ln a.

    The integrand is 3(1+w) dln a. A uniform grid in a undersamples early
    times. For w > -1 that error makes f_DE blow up and corrupts the growth.
    The point count is a Python constant: jnp.linspace cannot take a traced
    size inside the ODE solver.
    """
    ln_a = jnp.linspace(jnp.log(a), 0.0, _N_FDE_INTEGRAL)
    w = interp1d_jax(jnp.exp(ln_a), a_grid, w_vals)
    return trapz_jax(3.0 * (1.0 + w), ln_a)


@jit
def compute_cumulative_integral(a_fine, a_grid, w_vals):
    """I(a) = ∫_a^1 3(1+w)/a' da' on ``a_fine``.

    ``a_fine`` must be spaced uniformly in ln a. The integrand is
    3(1+w) dln a; a uniform grid in a undersamples early times and, for
    w > -1, makes f_DE blow up.
    """
    w_fine = interp1d_jax(a_fine, a_grid, w_vals)
    ln_a = jnp.log(a_fine)
    integrand = 3.0 * (1.0 + w_fine)

    # Cumulative integral backwards from a=1, where I(1)=0.
    ln_rev = ln_a[::-1]
    integrand_rev = integrand[::-1]
    dln_rev = ln_rev[:-1] - ln_rev[1:]
    trapz_contrib = 0.5 * dln_rev * (integrand_rev[:-1] + integrand_rev[1:])
    cumsum_rev = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(trapz_contrib)])
    return cumsum_rev[::-1]


@jit
def Omega_m_DE_fast(a, omega0, integral_interp, a_fine):
    """Fast version using pre-computed cumulative integral."""
    integral = interp1d_jax(a, a_fine, integral_interp)
    omegaL = (1.0 - omega0) * jnp.exp(integral)
    E2 = omega0 / a**3 + omegaL
    return omega0 / a**3 / E2


@jit
def Omega_m_DE(a, omega0, a_grid, w_vals):
    """Matter fraction from a tabulated w(a). The f_DE integral is uniform in ln a."""

    integral = _fde_integral(a, a_grid, w_vals)
    omegaL = (1.0 - omega0) * jnp.exp(integral)
    E2 = omega0 / a**3 + omegaL
    return omega0 / a**3 / E2


@jit
def Omega_m(a, omega0, w0, wa):
    """
    Computes a function :math:`\Omega_\mathrm{m}(a)` as a function of the scale-factor:

    .. math::
          \Omega_\mathcal{m}(a) = \\frac{\Omega_{m,0} a^{-3}}
          {E^2(a)} = \\frac{\Omega_{m,0} a^{-3}}
          {\Omega_{m,0} a^{-3}+\Omega_\mathrm{DE}(a)}
    assuming a flat universe with the expansion history :math:`H(a)=H_0 E(a)` the dark
    energy component that evolves as
    :math:`\Omega_\mathrm{DE}(a) = (1-\Omega_\mathrm{m, 0}) a^{-3(1+w_0+w_a)} \mathrm{e}^{3(a-1)w_a}`.

    Args:
        a       (array):  scale factor array, is strictly increasing

        omega0  (scalar): value of :math:`\Omega_\mathrm{m}(a=1) = \Omega_\mathrm{m,0}`

        w0      (scalar): dark energy equation of state parameter

        wa      (scalar): dark energy equation of state parameter

    Returns:
        array: Omega_m(a)
    """
    omegaL = (
        (1.0 - omega0) * a ** (-3.0 * (1.0 + w0 + wa)) * jnp.exp(3.0 * (-1.0 + a) * wa)
    )
    E2 = omega0 / a**3 + omegaL
    return omega0 / a**3 / E2


@jit
def dlnH_dlna_DE_fast(a, omega0, integral_interp, a_fine, a_grid, w_vals):
    """Fast version using pre-computed cumulative integral."""
    integral = interp1d_jax(a, a_fine, integral_interp)
    omegaL = (1.0 - omega0) * jnp.exp(integral)
    E2 = omega0 / a**3 + omegaL
    w_a = interp1d_jax(a, a_grid, w_vals)
    return -1.5 * (omega0 / a**3 + (1 + w_a) * omegaL) / E2


@jit
def dlnH_dlna_DE(a, omega0, a_grid, w_vals):
    """dlnH/dlna from a tabulated w(a). The f_DE integral is uniform in ln a."""

    integral = _fde_integral(a, a_grid, w_vals)
    omegaL = (1.0 - omega0) * jnp.exp(integral)
    E2 = omega0 / a**3 + omegaL
    w_a = interp1d_jax(a, a_grid, w_vals)
    return -1.5 * (omega0 / a**3 + (1 + w_a) * omegaL) / E2


@jit
def dlnH_dlna(a, omega0, w0, wa):
    """
    Computes the derivative of the ln(expansion) with respect to ln(scale factor):

    .. math::
          \\frac{\mathrm{d} \ln{H}}{\mathrm{d} \ln{a}} =
           -\\frac{3}{2} \\frac{\Omega_\mathrm{m} a^{-3} + (1+w_0+w_a[1-a])\Omega_\mathrm{DE}(a)}
          {\Omega_{m,0} a^{-3}+\Omega_\mathrm{DE}(a)}

    Args:
        a       (array):  scale factor array, is strictly increasing

        omega0  (scalar): value of :math:`\Omega_\mathrm{m}(a=1) = \Omega_\mathrm{m,0}`

        w0      (scalar): dark energy equation of state parameter

        wa      (scalar): dark energy equation of state parameter

    Returns:
        array: dlnH_dlna(a)
    """
    omegaL = (
        (1.0 - omega0) * a ** (-3.0 * (1.0 + w0 + wa)) * jnp.exp(3.0 * (-1.0 + a) * wa)
    )
    E2 = omega0 / a**3 + omegaL
    return -1.5 * (omega0 / a**3 + (1 + w0 + wa * (1.0 - a)) * omegaL) / E2


@jit
def DE_D_derivatives_fast(D, a, integral_interp, a_fine, a_grid, w_vals, omega0):
    """Fast version using pre-computed cumulative integral."""
    D1, D2 = D
    dlnH = dlnH_dlna_DE_fast(a, omega0, integral_interp, a_fine, a_grid, w_vals)
    Om = Omega_m_DE_fast(a, omega0, integral_interp, a_fine)
    dD1 = D2
    dD2 = -D2 / a * (3.0 + dlnH) + 1.5 * D1 / a**2 * Om
    return jnp.array([dD1, dD2])


@jit
def DE_D_derivatives(D, a, a_grid, w_vals, omega0):
    """Original version - kept for backward compatibility if needed."""
    D1, D2 = D
    dlnH = dlnH_dlna_DE(a, omega0, a_grid, w_vals)
    Om = Omega_m_DE(a, omega0, a_grid, w_vals)
    dD1 = D2
    dD2 = -D2 / a * (3.0 + dlnH) + 1.5 * D1 / a**2 * Om
    return jnp.array([dD1, dD2])


@jit
def DE_fde_D_derivatives(
    D, a, fde_vals, omega0, zbin_edges, fde_transition, w0_transition
):
    """Growth ODE for binned ``f_DE``, with the same ``z = 0`` cubic as the background.

    The cubic runs up to the centre of the first bin. ``w0_transition`` is
    ``w(z=0)`` of that ramp, not the cosmological ``w_0``. ``-1`` is the
    smoothstep. Above that centre ``f_DE`` is the bin value.
    ``fde_transition = 0`` leaves later bins piecewise constant, and the jumps
    in ``H`` are matched in ``fde_a.growth_parameters``. A positive
    ``fde_transition`` blends each edge between plateaus, and ``df/da`` from
    that blend enters ``dlnH/dlna``.
    """
    D1, D2 = D
    z = 1.0 / a - 1.0
    f_step = fde_vals[get_z_bin_jax(z, zbin_edges)]
    z1 = 0.5 * (zbin_edges[0] + zbin_edges[1])
    f_hi = fde_vals[0]
    B = 3.0 * (w0_transition + 1.0)
    C = 3.0 * (f_hi - 1.0) / z1**2 - 2.0 * B / z1
    Dcoef = -2.0 * (f_hi - 1.0) / z1**3 + B / z1**2
    f_ramp = 1.0 + B * z + C * z**2 + Dcoef * z**3
    df_dz_ramp = B + 2.0 * C * z + 3.0 * Dcoef * z**2
    in_ramp = z < z1
    fde = jnp.where(in_ramp, f_ramp, f_step)
    dfdz = jnp.where(in_ramp, df_dz_ramp, 0.0)
    nbin = fde_vals.shape[0]
    for k in range(1, nbin):
        zedge = zbin_edges[k]
        half = (
            0.5
            * fde_transition
            * jnp.minimum(
                zbin_edges[k] - zbin_edges[k - 1],
                zbin_edges[k + 1] - zbin_edges[k],
            )
        )
        width = jnp.where(half > 0.0, 2.0 * half, 1.0)
        inside = (
            (fde_transition > 0.0)
            & (half > 0.0)
            & (z >= zedge - half)
            & (z < zedge + half)
        )
        xj = (z - (zedge - half)) / width
        sj = xj * xj * (3.0 - 2.0 * xj)
        dsdz = 6.0 * xj * (1.0 - xj) / width
        f_left = fde_vals[k - 1]
        f_right = fde_vals[k]
        fde = jnp.where(inside, (1.0 - sj) * f_left + sj * f_right, fde)
        dfdz = jnp.where(inside, (f_right - f_left) * dsdz, dfdz)
    df_da = dfdz * (-1.0 / a**2)
    omegaL = (1.0 - omega0) * fde
    E2 = omega0 / a**3 + omegaL
    dlnH = -1.5 * (omega0 / a**3) / E2 + 0.5 * a * (1.0 - omega0) * df_da / E2
    Om = (omega0 / a**3) / E2
    dD1 = D2
    dD2 = -D2 / a * (3.0 + dlnH) + 1.5 * D1 / a**2 * Om
    return jnp.array([dD1, dD2])


@jit
def DE_fde_D_derivatives_spline(D, a, fde_vals, omega0, a_grid):
    """Growth ODE for interpolated f_DE(a), including df_DE/da in dlnH/dlna.

    With E^2 = Omega_m0/a^3 + (1-Omega_m0) f_DE(a),
    dlnH/dlna = -1.5 (Omega_m0/a^3)/E^2 + 0.5 a (1-Omega_m0) f_DE'(a)/E^2.
    """
    D1, D2 = D
    fde = interp1d_jax(a, a_grid, fde_vals)
    dfde_da = interp1d_deriv_jax(a, a_grid, fde_vals)
    omegaL = (1.0 - omega0) * fde
    E2 = omega0 / a**3 + omegaL
    dlnH = -1.5 * (omega0 / a**3) / E2 + 0.5 * a * (1.0 - omega0) * dfde_da / E2
    Om = (omega0 / a**3) / E2
    dD1 = D2
    dD2 = -D2 / a * (3.0 + dlnH) + 1.5 * D1 / a**2 * Om
    return jnp.array([dD1, dD2])


@jit
def D_derivatives_LCDM(D, a, omega0):
    """
    Highly optimized version for LCDM (w0=-1, wa=0) that is used with jax.experimental.ode.odeint
    to solve the growth factor differential equation. This version eliminates redundant computations
    by using the fact that dark energy is constant for LCDM.

    Args:
        D       (array): growth factor, is strictly increasing

        a       (array):  scale factor array

        omega0  (scalar): value of :math:`\Omega_\mathrm{m}(a=1) = \Omega_\mathrm{m,0}`

    Returns:
        array: D(a)
    """
    D1, D2 = D
    # For LCDM: omegaL = (1-omega0) (constant dark energy)
    omega_m_a = omega0 / (a**3)
    omegaL = 1.0 - omega0
    E2 = omega_m_a + omegaL
    # Simplified dlnH_dlna for LCDM
    dlnH = -1.5 * omega_m_a / E2
    Om = omega_m_a / E2

    dD1 = D2
    dD2 = -D2 / a * (3.0 + dlnH) + 1.5 * D1 / a**2 * Om
    return jnp.array([dD1, dD2])


@jit
def D_derivatives(D, a, omega0, w0, wa):
    """
    Function that is used with jax.experimental.ode.odeint to solve the following differential
    equation for the growth factor :math:`D(a)`:

    .. math::
        \ddot{D} +\left( 3 + \\frac{\mathrm{d} \ln{H}}{\mathrm{d} \ln{a}} \\right) \\frac{\dot{D}}{a}-\\frac{3}{2} \Omega_\mathrm{m}(a) \\frac{D}{a^2} = 0

    with :math:`\dot{}` denoting a derivative with respect to the scale factor.
    Optimized version that combines computations from dlnH_dlna and Omega_m.

    Args:
        D       (array): growth factor, is strictly increasing

        a       (array):  scale factor array

        omega0  (scalar): value of :math:`\Omega_\mathrm{m}(a=1) = \Omega_\mathrm{m,0}`

        w0      (scalar): dark energy equation of state parameter

        wa      (scalar): dark energy equation of state parameter

    Returns:
        array: D(a)
    """
    D1, D2 = D
    # Compute common terms once
    a3 = a**3
    omega_m_a = omega0 / a3
    omegaL = (
        (1.0 - omega0) * a ** (-3.0 * (1.0 + w0 + wa)) * jnp.exp(3.0 * (-1.0 + a) * wa)
    )
    E2 = omega_m_a + omegaL

    # Compute dlnH_dlna and Omega_m from shared terms
    dlnH = -1.5 * (omega_m_a + (1 + w0 + wa * (1.0 - a)) * omegaL) / E2
    Om = omega_m_a / E2

    # Growth equation derivatives
    dD1 = D2
    dD2 = -D2 / a * (3.0 + dlnH) + 1.5 * D1 / a**2 * Om
    return jnp.array([dD1, dD2])


@jit
def Friction(a, omega0, h, w0, wa, xi):
    """
    Computes the modification to Euler equation in the interacting dark energy scenario.

    Args:
        a       (array):  scale factor array, is strictly increasing

        omega0  (scalar): value of :math:`\Omega_\mathrm{m}(a=1) = \Omega_\mathrm{m,0}`

        h       (scalar): value of the Hubble constant as in :math:`H_0 = 100 h/` Mpc

        w0      (scalar): dark energy equation of state parameter

        wa      (scalar): dark energy equation of state parameter

        xi      (scalar): scattering strength

    Returns:
        array: Friction(a)
    """
    c3 = 0.09747163203504212
    omegaL = (
        (1.0 - omega0) * a ** (-3.0 * (1.0 + w0 + wa)) * jnp.exp(3.0 * (-1.0 + a) * wa)
    )
    E = jnp.sqrt(omega0 / a**3 + omegaL)
    Fr = (1 + w0 + wa * (1.0 - a)) * xi * omegaL * h * c3 / E
    return Fr


@jit
def IDE_D_derivatives(D, a, omega0=0.3, h=0.68, w0=-1, wa=0, xi=0):
    """
    Function that is used with jax.experimental.ode.odeint to solve the following differential
    equation for the modified growth factor :math:`D(a)` in interacting dark energy:

    .. math::
        \ddot{D} +\left( 3 + \mathrm{Friction} + \\frac{\mathrm{d} \ln{H}}{\mathrm{d} \ln{a}} \\right) \\frac{\dot{D}}{a}-\\frac{3}{2} \Omega_\mathrm{m}(a) \\frac{D}{a^2} = 0

    with :math:`\dot{}` denoting a derivative with respect to the scale factor and
    :math:`\mathrm{Friction} = (1+w(a))\\xi \\frac{\Omega_\mathrm{DE}(a) \\rho_\mathrm{crit}}{H(a)}` being a modification to the Euler equation.

    Args:
        D           (array): growth factor

        a           (array):  scale factor array, is strictly increasing

        omega0      (scalar): value of :math:`\Omega_\mathrm{m}(a=1) = \Omega_\mathrm{m,0}`

        h           (scalar): value of the Hubble constant as in :math:`H_0 = 100 h/` Mpc

        w0          (scalar): dark energy equation of state parameter

        wa          (scalar): dark energy equation of state parameter

        xi          (scalar): scattering strength

    Returns:
        array: D(a)
    """
    D1, D2 = D
    dlnH = dlnH_dlna(a, omega0, w0, wa)
    Om = Omega_m(a, omega0, w0, wa)
    dD1 = D2
    dD2 = (
        -D2 / a * (3.0 + Friction(a, omega0, h, w0, wa, xi) + dlnH)
        + 1.5 * D1 / a**2 * Om
    )
    return jnp.array([dD1, dD2])


@jit
def MG_D_derivatives(D, a, a_grid, mu_vals, omega0=0.3, w0=-1, wa=0):
    """
    Function that is used with jax.experimental.ode.odeint to solve the following differential
    equation for the modified growth factor :math:`D(a)`:

    .. math::
        \ddot{D} +\left( 3 + \\frac{\mathrm{d} \ln{H}}{\mathrm{d} \ln{a}} \\right) \\frac{\dot{D}}{a}-\\frac{3}{2} \mu(a) \Omega_\mathrm{m}(a) \\frac{D}{a^2}= 0

    with :math:`\dot{}` denoting a derivative with respect to the scale factor and
    :math:`\mu = \\frac{G_\mathrm{eff}(a)}{G}` being a modification to the gravitational constant.

    Args:
        D           (array): growth factor

        a           (array):  scale factor array, is strictly increasing

        a_grid      (array): scale factor grid for :math:`\mu(a)` interpolation

        mu_vals     (array): :math:`\mu(a)` values on a_grid

        omega0      (scalar): value of :math:`\Omega_\mathrm{m}(a=1) = \Omega_\mathrm{m,0}`

        w0          (scalar): dark energy equation of state parameter

        wa          (scalar): dark energy equation of state parameter

    Returns:
        array: D(a)
    """
    D1, D2 = D
    dlnH = dlnH_dlna(a, omega0, w0, wa)
    Om = Omega_m(a, omega0, w0, wa)
    mu_a = interp1d_jax(a, a_grid, mu_vals)
    dD1 = D2
    dD2 = -D2 / a * (3.0 + dlnH) + 1.5 * mu_a * D1 / a**2 * Om
    return jnp.array([dD1, dD2])


class MGrowth(object):
    def __init__(self, CosmoDict):
        """
        Minimal initialization requires the definition of a dictionary including
        only the cosmological parameters that are necessary to compute the expansion
        history and the scale factor(s).
        If the cosmology is not specified, hardcoded intial values are assumed.
        """

        if CosmoDict is None:
            self.omega0 = 0.3
            self.h = 0.68
            self.w0 = -1.0
            self.wa = 0.0
            self.a_arr = [1.0]
        else:
            self.omega0 = CosmoDict["Omega_m"]
            self.h = CosmoDict["h"]
            self.w0 = CosmoDict["w0"] if "w0" in CosmoDict else -1.0
            self.wa = CosmoDict["wa"] if "wa" in CosmoDict else 0.0
            self.a_arr = CosmoDict["a_arr"]

        self.a_start = 1.0e-4
        self.aa = jnp.concatenate([jnp.array([self.a_start]), jnp.array(self.a_arr)])
        self.aa_interp = jnp.logspace(-5, 1.5, 512)


class w_a(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(
        self, a_grid, w_vals, use_fast=True, n_fine=512, mxstep=100000
    ):
        """
        Computes growth parameters using optimized pre-computed integrals.

        Args:
            a_grid: Scale factor grid for w(a) interpolation
            w_vals: w(a) values on a_grid
            use_fast: If True, use pre-computed integrals (much faster). If False, use original method.
            n_fine: Number of points for fine integration grid (only used if use_fast=True)
            mxstep: Maximum Runge-Kutta steps between output times. The JAX default
                is infinite, so a stiff w(a) drawn from a wide prior never returns
                and the sampler waits on that one point.
        """
        if use_fast:
            # Uniform in ln a. A uniform grid in a undersamples ∫ dln a at
            # early times and corrupts f_DE when w > -1.
            ln_a_fine = jnp.linspace(jnp.log(self.a_start), 0.0, n_fine)
            a_fine = jnp.exp(ln_a_fine)
            # Pre-compute cumulative integral once
            integral_interp = compute_cumulative_integral(a_fine, a_grid, w_vals)
            # Use fast version with pre-computed integrals
            D_sol = odeint(
                DE_D_derivatives_fast,
                jnp.array([self.a_start, 1.0]),
                self.aa,
                integral_interp,
                a_fine,
                a_grid,
                w_vals,
                self.omega0,
                mxstep=mxstep,
            )
        else:
            # Original method (slower but kept for comparison)
            D_sol = odeint(
                DE_D_derivatives,
                jnp.array([self.a_start, 1.0]),
                self.aa,
                a_grid,
                w_vals,
                self.omega0,
                mxstep=mxstep,
            )
        D, dDda = D_sol.T
        f = self.aa * dDda / D
        return D[1:], f[1:]


class fde_a(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(
        self,
        fde_vals,
        zbin_edges,
        fde_transition=0.0,
        w0_transition=-1.0,
        mxstep=100000,
    ):
        """
        Computes growth for binned f_DE(z).

        ``f_DE`` is constant in each bin above the first when
        ``fde_transition`` is 0. Up to the centre of the first bin it is the
        cubic fixed by ``f_DE(0) = 1``, ``w(0) = w0_transition`` and a flat arrival at
        ``fde_vals[0]``. ``w0_transition=-1`` is the smoothstep. A positive
        ``fde_transition`` smooths every later edge, and the ODE is
        integrated straight through.

        Each unsmoothed bin edge is a jump in ``H``. ``D`` stays continuous.
        MGCAMB also keeps the synchronous-gauge variable ``eta*k``
        continuous, and the Einstein constraint then makes
        ``d delta / d tau`` scale as ``1/H``. Combined with
        ``d tau/da = 1/(a^2 H)`` this rescales ``dD/da`` by
        ``(H_before/H_after)^2``.

        Args:
            fde_vals: per-bin f_DE amplitudes, length = len(zbin_edges) - 1.
                The first entry is reached at the centre of the first bin.
            zbin_edges: redshift bin edges (ascending)
            fde_transition: 0 for steps. In (0, 1], the join width as a
                fraction of the narrower adjacent bin.
            w0_transition: w(z=0) of the cubic in the first bin, not the
                cosmological w_0. Default -1.
            mxstep: Maximum Runge-Kutta steps between output times. The JAX
                default is infinite, so a stiff f_DE(z) drawn from a wide
                prior never returns and the sampler waits on that one point.
        """
        fde_transition = float(fde_transition)
        w0_transition = float(w0_transition)
        if fde_transition < 0.0 or fde_transition > 1.0:
            raise ValueError(
                f"fde_transition must be between 0 and 1, got {fde_transition}"
            )
        fde_vals = jnp.asarray(fde_vals)
        zbin_edges = jnp.asarray(zbin_edges)
        aa = np.asarray(self.aa, dtype=float)
        fde = np.asarray(fde_vals, dtype=float)
        edges = np.asarray(zbin_edges, dtype=float)
        omega0 = float(self.omega0)
        if fde_transition > 0.0:
            sol = odeint(
                DE_fde_D_derivatives,
                jnp.array([self.a_start, 1.0]),
                self.aa,
                fde_vals,
                self.omega0,
                zbin_edges,
                fde_transition,
                w0_transition,
                mxstep=mxstep,
            )
            D, dDda = sol.T
            growth_rate = self.aa * dDda / D
            return D[1:], growth_rate[1:]

        # Interior edges only. The outer edges are not jumps between bins.
        a_jumps = []
        for k in range(1, len(edges) - 1):
            a_j = 1.0 / (1.0 + edges[k])
            if aa[0] < a_j < aa[-1]:
                a_jumps.append((a_j, k))
        a_jumps.sort()

        D_out = np.empty(len(aa))
        dD_out = np.empty(len(aa))
        D_out[0] = aa[0]
        dD_out[0] = 1.0
        y = jnp.array([aa[0], 1.0])
        a_now = aa[0]

        def run_to(a_now, y, a_end):
            sel = np.where((aa > a_now) & (aa <= a_end + 1e-12))[0]
            times = [a_now]
            times.extend(aa[sel].tolist())
            if times[-1] < a_end - 1e-12:
                times.append(a_end)
            sol = odeint(
                DE_fde_D_derivatives,
                y,
                jnp.asarray(times),
                fde_vals,
                self.omega0,
                zbin_edges,
                0.0,
                w0_transition,
                mxstep=mxstep,
            )
            for n, i in enumerate(sel):
                D_out[i] = float(sol[n + 1, 0])
                dD_out[i] = float(sol[n + 1, 1])
            return sol[-1]

        for a_j, k in a_jumps:
            y = run_to(a_now, y, a_j)
            # High-z side of this edge is bin k. Low-z side is the ramp
            # limit fde[0] at the top of the first bin, otherwise bin k-1.
            f_before = fde[k]
            f_after = fde[0] if k == 1 else fde[k - 1]
            matter = omega0 / a_j**3
            E2_before = matter + (1.0 - omega0) * f_before
            E2_after = matter + (1.0 - omega0) * f_after
            # d delta/d tau scales as 1/H, and d tau/da scales as 1/H,
            # so dD/da scales as 1/H^2 = E2_before/E2_after.
            scale = (
                E2_before / E2_after
            )  # to reproduce MGCAMB's synchronous gauge #np.sqrt(E2_before / E2_after) original implementation
            y = jnp.array([float(y[0]), float(y[1]) * scale])
            a_now = np.nextafter(a_j, np.inf)

        run_to(a_now, y, aa[-1])
        D = jnp.asarray(D_out)
        dDda = jnp.asarray(dD_out)
        f = self.aa * dDda / D
        return D[1:], f[1:]


class fde_a_spline(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(self, fde_vals, a_grid):
        """
        Computes growth for spline-interpolated f_DE(z).

        Args:
            fde_vals: f_DE(z) values on a_grid
            a_grid: scale factor grid for f_DE(z) interpolation
        """
        D_sol = odeint(
            DE_fde_D_derivatives_spline,
            jnp.array([self.a_start, 1.0]),
            self.aa,
            fde_vals,
            self.omega0,
            a_grid,
        )
        D, dDda = D_sol.T
        f = self.aa * dDda / D
        return D[1:], f[1:]


class mu_a(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(self, a_grid, mu_vals):
        """
        Computes growth factor :math:`D` and growth rate :math:`f = \\frac{\mathrm{d} \ln{D}}{\mathrm{d} \ln{a}}`
        at the scale factor specified by initialisation for a modified cosmology with custom :math:`\mu(a)`.

        Args:
            a_grid     (array): scale factor grid for :math:`\mu(a)` interpolation, should
                        allow for :math:`10^{-5} \geq a \geq 1.5` or :math:`10^{-5} \geq a \geq a_{max}+0.5`

            mu_vals    (array): :math:`\mu(a)` values on a_grid

        Returns:
            array: D(a), f(a)
        """
        # Pass interpolation arrays directly to MG_D_derivatives
        D, dDda = odeint(
            MG_D_derivatives,
            jnp.array([self.a_start, 1.0]),
            self.aa,
            a_grid,
            mu_vals,
            self.omega0,
            self.w0,
            self.wa,
        ).T
        f = self.aa * dDda / D
        return D[1:], f[1:]


class LCDM(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(self, rtol=1.4e-8, atol=1.4e-8):
        """
        Computes growth factor :math:`D` and growth rate :math:`f = \\frac{\mathrm{d} \ln{D}}{\mathrm{d} \ln{a}}`
        at the scale factor specified by initialisation in the :math:`\Lambda` CDM cosmology.

        Args:
            rtol: Relative tolerance for ODE solver (default 1.4e-8). Use larger values (e.g., 1e-6) for faster computation.
            atol: Absolute tolerance for ODE solver (default 1.4e-8). Use larger values (e.g., 1e-6) for faster computation.

        Returns:
            array: D(a), f(a)
        """
        # Use optimized LCDM-specific function
        D, dDda = odeint(
            D_derivatives_LCDM,
            jnp.array([self.a_start, 1.0]),
            self.aa,
            self.omega0,
            rtol=rtol,
            atol=atol,
        ).T
        f = self.aa * dDda / D
        return D[1:], f[1:]


class wCDM(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(self, rtol=1.4e-8, atol=1.4e-8):
        """
        Computes growth factor :math:`D` and growth rate :math:`f = \\frac{\mathrm{d} \ln{D}}{\mathrm{d} \ln{a}}`
        at the scale factor specified by initialisation in the wCDM cosmology with :math:`w=w_0` specialised by the initalisation.

        Args:
            rtol: Relative tolerance for ODE solver (default 1.4e-8). Use larger values (e.g., 1e-6) for faster computation.
            atol: Absolute tolerance for ODE solver (default 1.4e-8). Use larger values (e.g., 1e-6) for faster computation.

        Returns:
            array: D(a), f(a)
        """

        D, dDda = odeint(
            D_derivatives,
            jnp.array([self.a_start, 1.0]),
            self.aa,
            self.omega0,
            self.w0,
            0.0,
            rtol=rtol,
            atol=atol,
        ).T
        f = self.aa * dDda / D
        return D[1:], f[1:]


class w0waCDM(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(self, rtol=1.4e-8, atol=1.4e-8):
        """
        Computes growth factor :math:`D` and growth rate :math:`f = \\frac{\mathrm{d} \ln{D}}{\mathrm{d} \ln{a}}`
        at the scale factor specified by initialisation in the :math:`w_0 w_a` CDM cosmology.

        Args:
            rtol: Relative tolerance for ODE solver (default 1.4e-8). Use larger values (e.g., 1e-6) for faster computation.
            atol: Absolute tolerance for ODE solver (default 1.4e-8). Use larger values (e.g., 1e-6) for faster computation.

        Returns:
            array: D(a), f(a)
        """

        D, dDda = odeint(
            D_derivatives,
            jnp.array([self.a_start, 1.0]),
            self.aa,
            self.omega0,
            self.w0,
            self.wa,
            rtol=rtol,
            atol=atol,
            mxstep=100000,
        ).T
        f = self.aa * dDda / D
        return D[1:], f[1:]


class IDE(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(self, xi=0.0):
        """
        Computes growth factor :math:`D` and growth rate :math:`f`
        at the scale factor specified by initialisation in the :math:`w_0 w_a A` CDM cosmology, also
        known as interacting dark energy. In this abbreviation :math:`w_0 w_a` are the parameters from the
        equation of state for dark energy: :math:`w(a) = w_0 + w_a (1-a)` and parameter :math:`A = (1+w(a)) \\xi`
        is introduced in such way to allow us to sample the parameters space with clear definition of the
        :math:`w(a) \sim -1` case.

        Args:
        xi       (scalar): scattering strength

        Returns:
            array: D(a), f(a)
        """

        assert xi >= 0
        D, dDda = odeint(
            IDE_D_derivatives,
            jnp.array([self.a_start, 1.0]),
            self.aa,
            self.omega0,
            self.h,
            self.w0,
            self.wa,
            xi,
        ).T
        f = self.aa * dDda / D
        return D[1:], f[1:]


class fR_HS(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(self, k_arr, fR0=1e-9):
        """
        Computes scale-dependent growth factor :math:`D` and growth rate :math:`f = \\frac{\mathrm{d} \ln{D}}{\mathrm{d} \ln{a}}`
        at the scale factor specified by initialisation in a f(R) gravity in the :math:`n=1` Hu-Sawicki model
        :math:`f(R) = -m^2 \\frac{c_1 (R/m^2)^n}{c_2(R/m^2)+1}` with :math:`\mu(a, k) = 1 + \\frac{1}{3} \\frac{k^2}{k^2 + \\frac{a^2}{3 k^2}}`
        and :math:`f_{RR}(a) = \\frac{n(n+1)}{m^2} \\frac{c_1}{c_2^2} \left( \\frac{m^2}{R}  \\right)^{n+2}`
        where :math:`\\frac{c_1}{c_2^2} = -\\frac{1}{n} \left( 1 + \\frac{4 \Omega_\mathrm{DE,0}}{\Omega_\mathrm{m,0}} \\right)^{n+1} f_{R0}`,
        :math:`R(a) = m^2 \left( \\frac{3}{a^3} + 2 \\frac{c_1}{c_2} \\right)`, :math:`\\frac{c_1}{c_2} = 6 \\frac{\Omega_\mathrm{DE,0}}{\Omega_\mathrm{m,0}}`
        and :math:`m^2 = H_0^2 \Omega_\mathrm{m,0}`.
        For :math:`\Lambda` CDM scenario :math:`f_{R0} = 0`, typical scenarios include a weak deviation
        with :math:`f_{R0} = -10^{-6}` and a stronger deviation with :math:`f_{R0} = -10^{-5}`.
        Only :math:`\Lambda` CDM expansion is allowed due to the model specifics.

        Args:
            fR0       (positive float):  absolute value of the modification at :math:`a=1`, a positive number between :math:`10^{-9}` and :math:`10^{-2}`

            k         (array):   scales in :math:`h/` Mpc

        Returns:
            array: D(k, a), f(k, a)
        """

        assert fR0 > 0.0
        c0 = 1.0 / 2997.92458  # H = h/Mpc c0
        var1 = [(k_i / self.aa_interp) ** 2 for k_i in k_arr]
        mu_fR = jnp.array(
            [
                1.0
                + 1.0
                / 3
                * var1_i
                / (
                    var1_i
                    + (self.omega0 / self.aa_interp**3 - 4.0 * (self.omega0 - 1.0)) ** 3
                    / (2.0 * (4.0 - 3.0 * self.omega0) ** 2 * fR0 / c0**2)
                )
                for var1_i in var1
            ]
        )

        # Pass interpolation arrays directly to MG_D_derivatives for each k
        D_f_i = [
            odeint(
                MG_D_derivatives,
                jnp.array([self.a_start, 1.0]),
                self.aa,
                self.aa_interp,
                mu_fR[i, :],
                self.omega0,
                -1.0,
                0.0,
            ).T
            for i in range(len(k_arr))
        ]
        D = jnp.array([D_i for D_i, _ in D_f_i])
        f = jnp.array([self.aa * dDda_i / D_i for D_i, dDda_i in D_f_i])

        return D[:, 1:], f[:, 1:]


class nDGP(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def beta(self, a, omegarc):
        """
        Computes :math:`\\beta(a) = 1 + \\frac{E(a)}{\sqrt{\Omega_\mathrm{rc}}} \left( 1 + \\frac{1}{3}\\frac{\mathrm{d} \ln{H}}{\mathrm{d} \ln{a}}  \\right)`
        where :math:`\Omega_\mathrm{rc} = \\frac{1}{4 H_0^2 r_c^2}`.

        Args:
            a         (array):   values of scalar factors

            omegarc   (float):  value of the modification, a positive number between 1.e-6 and 1.e6

        Returns:
            array: beta(a)
        """

        omegaL = (
            (1.0 - self.omega0)
            * a ** (-3.0 * (1.0 + self.w0 + self.wa))
            * jnp.exp(3.0 * (-1.0 + a) * self.wa)
        )
        E = jnp.sqrt(self.omega0 / a**3 + omegaL)
        return 1.0 + E / jnp.sqrt(omegarc) * (
            1.0 + 1.0 / 3 * dlnH_dlna(a, self.omega0, self.w0, self.wa)
        )

    def growth_parameters(self, omegarc=1.0e-6):
        """
        Computes growth factor :math:`D` and growth rate :math:`f = \\frac{\mathrm{d} \ln{D}}{\mathrm{d} \ln{a}}`
        at the scale factor specified by initialisation for a nDGP cosmology with :math:`\mu(a) = 1 + \\frac{1}{3\\beta(a)}`.
        For :math:`\Lambda` CDM scenario :math:`\Omega_\mathrm{rc} = 0`, typical scenarios include a weak deviation
        with :math:`\Omega_\mathrm{rc} = 0.01` for :math:`r_c = 5 H_0^{-1}` and a stronger deviation with
        :math:`\Omega_\mathrm{rc} = 0.25` for :math:`r_c = H_0^{-1}`.

        Args:
            omegarc   (float):  value of the modification, a positive number between 1.e-6 and 1.e6

        Returns:
            array: D(a), f(a)
        """

        mu_nDGP = 1.0 + 1.0 / (3.0 * self.beta(self.aa_interp, omegarc))

        # Pass interpolation arrays directly to MG_D_derivatives
        D, dDda = odeint(
            MG_D_derivatives,
            jnp.array([self.a_start, 1.0]),
            self.aa,
            self.aa_interp,
            mu_nDGP,
            self.omega0,
            self.w0,
            self.wa,
        ).T
        f = self.aa * dDda / D
        return D[1:], f[1:]


class Linder_gamma(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(self, gamma=0.55, use_quad=True):
        """
        Computes growth rate :math:`f = \Omega_\mathrm{m}(a)^\gamma` and
        :math:`D(a)=D_\mathrm{ini} \exp{\int_{a_\mathrm{ini}}^a \mathrm{d}\\tilde{a} f(\\tilde{a})/\\tilde{a} }`
        with :math:`D_\mathrm{ini} = D_{\Lambda \mathrm{CDM}} (a=10^{-4})`
        at the scale factor specified by initialisation.

        Args:
            gamma (float): growth index, equals 0.55 in standard cosmology
            use_quad (bool): If True, use scipy.quad for maximum accuracy (slower).
                           If False, use Simpson's rule with n_points (faster, still accurate).

        Returns:
            array: D(a), f(a)
        """

        if use_quad:
            f = Omega_m(self.aa[1:], self.omega0, self.w0, self.wa) ** gamma

            def func(a_):
                return Omega_m(a_, self.omega0, self.w0, self.wa) ** gamma / a_

            Dini = self.a_start * hyp2f1(
                1.0 / 3,
                1.0,
                11.0 / 6,
                (self.omega0 - 1.0) / self.omega0 * self.a_start**3,
            )
            # Use quad for maximum accuracy (as in original)
            D = jnp.array(
                [
                    (Dini * jnp.exp(quad(func, self.a_start, a_i)[0]))
                    for a_i in self.aa[1:]
                ]
            )
            return D, f
        else:
            Omm = Omega_m(self.aa_interp, self.omega0, self.w0, self.wa)
            # mu_gamma = 2./3.*Omm**(gamma-1.)*(Omm**gamma+2.-3.*gamma+3.*(gamma-0.5)*Omm) for LCDM background
            A = -3.0 * (1.0 + self.w0 + self.wa)
            omegaf = self.aa_interp**A * jnp.exp(
                3.0 * (-1.0 + self.aa_interp) * self.wa
            )
            omegaL = (1.0 - self.omega0) * omegaf
            E2 = self.omega0 / self.aa_interp**3 + omegaL
            var1 = (
                -3.0 * Omm
                + (3.0 * self.aa_interp * self.wa - 3.0 * (1.0 + self.w0 + self.wa))
                * omegaL
                / E2
            )  # a/E^2 dE^2/da
            mu_gamma = (
                2.0
                / 3.0
                * Omm ** (gamma - 1.0)
                * (Omm**gamma + 2.0 - 3.0 * gamma + (0.5 - gamma) * var1)
            )
            D, dDda = odeint(
                MG_D_derivatives,
                jnp.array([self.a_start, 1.0]),
                self.aa,
                self.aa_interp,
                mu_gamma,
                self.omega0,
                self.w0,
                self.wa,
            ).T
            f = self.aa * dDda / D
            return D[1:], f[1:]


class Linder_gamma_a(MGrowth):
    def __init__(self, CosmoDict=None):
        super().__init__(CosmoDict)

    def growth_parameters(self, gamma0=0.55, gamma1=0.0, use_quad=True):
        """
        Computes growth rate :math:`f = \Omega_\mathrm{m}(a)^{\gamma(a)}` and
        :math:`D(a)=D_\mathrm{ini} \exp{\int_{a_\mathrm{ini}}^a \mathrm{d}\\tilde{a} f(\\tilde{a})/\\tilde{a} }`
        with :math:`D_\mathrm{ini} = D_{\Lambda \mathrm{CDM}} (a=10^{-4})`
        at the scale factor specified by initialisation. The time parameterisation of
        the growth index is taken from arXiv: 2304.07281,
        namely :math:`\gamma(a) = \gamma_0 + \gamma_1 \\frac{(1-a)^2}{a}`.

        Args:
            gamma0 (float): growth index, equals 0.55 in standard cosmology

            gamma1 (float): growth index time component, equals 0 in standard cosmology

            use_quad (bool): If True, use scipy.quad for maximum accuracy (slower).
                           If False, use Simpson's rule with n_points (faster, still accurate).

        Returns:
            array: D(a), f(a)
        """
        if use_quad:
            f = Omega_m(self.aa[1:], self.omega0, self.w0, self.wa) ** (
                gamma0 + gamma1 * (1.0 - self.aa[1:]) ** 2 / self.aa[1:]
            )

            def func(a_):
                return (
                    Omega_m(a_, self.omega0, self.w0, self.wa)
                    ** (gamma0 + gamma1 * (1.0 - a_) ** 2 / a_)
                    / a_
                )

            Dini = self.a_start * hyp2f1(
                1.0 / 3,
                1.0,
                11.0 / 6,
                (self.omega0 - 1.0) / self.omega0 * self.a_start**3,
            )
            # Use quad for maximum accuracy (as in original)
            D = jnp.array(
                [
                    Dini * jnp.exp(quad(func, self.a_start, a_i)[0])
                    for a_i in self.aa[1:]
                ]
            )
            return D, f
        else:
            Omm = Omega_m(self.aa_interp, self.omega0, self.w0, self.wa)
            gamma = gamma0 + gamma1 * (self.aa_interp + 1.0 / self.aa_interp - 2.0)
            # mu_gamma = 2./3.*Omm**(gamma-1.)*(Omm**gamma+2.-3.*gamma+3.*(gamma-0.5)*Omm) for LCDM background
            A = -3.0 * (1.0 + self.w0 + self.wa)
            omegaf = self.aa_interp**A * jnp.exp(
                3.0 * (-1.0 + self.aa_interp) * self.wa
            )
            omegaL = (1.0 - self.omega0) * omegaf
            E2 = self.omega0 / self.aa_interp**3 + omegaL
            var1 = (
                -3.0 * Omm
                + (3.0 * self.aa_interp * self.wa - 3.0 * (1.0 + self.w0 + self.wa))
                * omegaL
                / E2
            )  # a/E^2 dE^2/da
            mu_gamma = (
                2.0
                / 3.0
                * Omm ** (gamma - 1.0)
                * (Omm**gamma + 2.0 - 3.0 * gamma + (0.5 - gamma) * var1)
            )
            mu_gamma_a = (
                2.0
                / 3.0
                * Omm ** (gamma - 1.0)
                * gamma1
                * (self.aa_interp - 1.0 / self.aa_interp)
                * jnp.log(Omm)
                + mu_gamma
            )
            D, dDda = odeint(
                MG_D_derivatives,
                jnp.array([self.a_start, 1.0]),
                self.aa,
                self.aa_interp,
                mu_gamma_a,
                self.omega0,
                self.w0,
                self.wa,
            ).T
            f = self.aa * dDda / D
            return D[1:], f[1:]
