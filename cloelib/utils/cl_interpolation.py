"""Interpolation of the C_ell in multipole, shared by the COSEBIs and the 2PCF."""

from functools import partial

import interpax
import jax
import jax.numpy as jnp
import numpy as np


def _check_ell_coverage(ell_nodes, ells, rtol=1e-6):
    # Plain numpy, so that this also works inside jax.jit (the grids are concrete).
    ell_nodes, ells = np.asarray(ell_nodes), np.asarray(ells)
    if not np.all(np.diff(ell_nodes) > 0):
        raise ValueError("The multipoles of the C_ell must be strictly increasing.")
    lo, hi = float(ell_nodes[0]), float(ell_nodes[-1])
    ell_min, ell_max = float(np.min(ells)), float(np.max(ells))
    if lo > ell_min * (1 + rtol) or hi < ell_max * (1 - rtol):
        raise ValueError(
            f"The C_ell nodes span [{lo:.10g}, {hi:.10g}] but must cover the "
            f"integration multipoles [{ell_min:.10g}, {ell_max:.10g}]."
        )


def ell_interpolation_nodes(ells, n_ell_interp=None, ells_interpolation=None):
    """
    Multipoles at which to compute the C_ell before interpolating onto `ells`.

    Parameters
    ----------
    ells : array_like
        Multipoles at which the C_ell are needed.
    n_ell_interp : int, optional
        Number of log-spaced nodes between ``min(ells)`` and ``max(ells)``.
    ells_interpolation : array_like, optional
        Explicit nodes, strictly increasing and covering `ells`.

    Returns
    -------
    array_like or None
        The nodes, or None if neither option is given.
    """
    if n_ell_interp is not None and ells_interpolation is not None:
        raise ValueError("Pass either n_ell_interp or ells_interpolation, not both.")
    if n_ell_interp is not None:
        ell_min, ell_max = float(np.min(ells)), float(np.max(ells))
        ell_nodes = np.geomspace(ell_min, ell_max, n_ell_interp)
        # geomspace can put the end nodes an epsilon inside [min, max]; pin them.
        ell_nodes[0], ell_nodes[-1] = ell_min, ell_max
    elif ells_interpolation is not None:
        ell_nodes = ells_interpolation
    else:
        return None

    _check_ell_coverage(ell_nodes, ells)
    return ell_nodes


@partial(jax.jit, static_argnames="axis")
def _interp_l2cl_log_ell(ells, ell_nodes, cl_nodes, axis):
    """Spline of ell^2 C_ell in log ell, with `cl_nodes` varying along `axis`."""
    shape = [1] * cl_nodes.ndim
    shape[axis] = -1
    x = jnp.log(ell_nodes)
    l2_cl_nodes = cl_nodes * jnp.reshape(ell_nodes, shape) ** 2
    # Not-a-knot ends: interpax's default (its docstring says natural), set
    # explicitly in case it changes; interp1d does not accept bc_type.
    fx = interpax.approx_df(x, l2_cl_nodes, "cubic2", axis, bc_type="not-a-knot")
    # extrap only covers the rounding margin _check_ell_coverage allows at the ends.
    l2_cl = interpax.interp1d(
        jnp.log(ells), x, l2_cl_nodes, method="cubic2", axis=axis, extrap=True, fx=fx
    )
    return l2_cl / jnp.reshape(ells, shape) ** 2


def interp_cl_log_ell(ells, ell_nodes, cl_nodes, axis=-1):
    """
    Interpolate C_ell from `ell_nodes` to `ells` along `axis`.

    C^2 cubic spline of ell^2 C_ell in log(ell) (interpax "cubic2", not-a-knot
    ends), linear in C_ell so that sign changes (e.g. from intrinsic alignments)
    are fine. `cl_nodes` may be traced by JAX; `ells` and `ell_nodes` must be
    concrete.

    Parameters
    ----------
    ells : array_like
        Multipoles at which the C_ell are wanted.
    ell_nodes : array_like
        Multipoles at which the C_ell were computed, strictly increasing and
        covering `ells`.
    cl_nodes : array_like
        C_ell at `ell_nodes`, along `axis`.
    axis : int, optional
        Multipole axis of `cl_nodes` and of the output. Defaults to -1.

    Returns
    -------
    jax.numpy.ndarray
        C_ell at `ells`.
    """
    _check_ell_coverage(ell_nodes, ells)
    return _interp_l2cl_log_ell(
        jnp.asarray(ells, dtype=float),
        jnp.asarray(ell_nodes, dtype=float),
        jnp.asarray(cl_nodes),
        axis,
    )
