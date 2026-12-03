"""Module for auxiliary functions related to systematics effects."""

import numpy as np
import jax.numpy as jnp
from jax import jit
from typing import Union, TypeVar, Any

T = TypeVar("T", bound=Union[jnp.ndarray, np.ndarray])


@jit
def shift_dndz_jax(dndz: T, z: T, dz: T) -> T:
    """
    Shift redshift distributions by a bin-specific offset using JAX-compatible interpolation.

    This function interpolates each redshift distribution in `dndz` from a shifted redshift grid
    `z - dz[i]` back onto the original `z` grid, allowing redshift bin shifts in auto-diff pipelines.

    Parameters
    ----------
    dndz : Union[jnp.ndarray, np.ndarray]
        Array of shape (N_bins, N_z), representing redshift distributions for each bin.
    z : Union[jnp.ndarray, np.ndarray]
        1D array of redshift values corresponding to the columns of `dndz`.
    dz : Union[jnp.ndarray, np.ndarray]
        1D array of length N_bins specifying redshift shift per bin.

    Returns
    -------
    Union[jnp.ndarray, np.ndarray]
        Shifted redshift distributions, same shape as `dndz`, interpolated and zero-padded where needed.

    Notes
    -----
    - Interpolation outside bounds is filled with zero.
    - `dndz` is being normalized _by this function_ .
    - JAX-compatible and JIT-compiled for use in differentiable models.
    """

    def interp_single_bin(i):
        z_shifted = z - dz[i]
        return jnp.interp(z, z_shifted, dndz[i], left=0.0, right=0.0)

    bins = dndz.shape[0]
    shifted = jnp.stack([interp_single_bin(i) for i in range(bins)], axis=0)
    # do the cumulative trapezoidal integral (notice the different treatment of first and last point)
    normalization = (
        -0.5 * (shifted[:, 0] + shifted[:, -1]) + jnp.sum(shifted, axis=1)
    ) * (z[1] - z[0])
    return shifted / (normalization[:, None])


@jit
def stretch_dndz_jax(dndz: T, z: T, width: T) -> T:
    """
    Stretch redshift distributions by a bin-specific stretch parameter using JAX-compatible interpolation.

    This function interpolates each redshift distribution in `dndz` from a stretched redshift grid
    `widths[i]*(z-zmean) + zmean` back onto the original `z` grid, allowing redshift bin stretches in auto-diff pipelines.

    Parameters
    ----------
    dndz : Union[jnp.ndarray, np.ndarray]
        Array of shape (N_bins, N_z), representing redshift distributions for each bin.
    z : Union[jnp.ndarray, np.ndarray]
        1D array of redshift values corresponding to the columns of `dndz`.
    width : Union[jnp.ndarray, np.ndarray]
        1D array of length N_bins specifying redshift stretches per bin.

    Returns
    -------
    Union[jnp.ndarray, np.ndarray]
        Stretched redshift distributions, same shape as `dndz`, interpolated and zero-padded where needed.

    Notes
    -----
    - Interpolation outside bounds is filled with zero.
    - `dndz` is being normalized _by this function_ .
    - JAX-compatible and JIT-compiled for use in differentiable models.
    """

    def interp_single_bin(i):
        nz_i = dndz[i]
        width_i = width[i]
        norm_nz = jnp.sum(nz_i)
        z_mean = jnp.sum(z * nz_i) / (norm_nz + 1e-10)
        z_stretched = width_i * (z - z_mean) + z_mean
        return jnp.interp(z, z_stretched, nz_i, left=0.0, right=0.0)

    bins = dndz.shape[0]
    stretched = jnp.stack([interp_single_bin(i) for i in range(bins)], axis=0)
    # do the cumulative trapezoidal integral (notice the different treatment of first and last point)
    normalization = (
        -0.5 * (stretched[:, 0] + stretched[:, -1]) + jnp.sum(stretched, axis=1)
    ) * (z[1] - z[0])
    # normalization = jnp.where(normalization==0.0, 1.0, normalization)
    return stretched / (normalization[:, None])


@jit
def modes_dndz_jax(
    dndz: T,
    z: T,
    modes: T,
    amplitudes: T,
) -> T:
    """
    Perturb redshift distributions using a linear combination of redshift modes.

    Parameters
    ----------
    dndz : array
        Fiducial redshift distributions, shape (N_bins, N_z).
    z : array
        Redshift grid, shape (N_z,).
    modes : array
        Redshift modes, shape (N_modes, N_bins, N_z).
    amplitudes : array
        Mode amplitudes, shape (N_modes,).

    Returns
    -------
    array
        Perturbed and normalised redshift distributions,
        shape (N_bins, N_z).
    """
    amplitudes = jnp.asarray(amplitudes)
    delta_dndz = jnp.einsum("k,kiz->iz", amplitudes, modes)

    dndz_out = dndz + delta_dndz

    # Clip negative values
    dndz_out = jnp.maximum(dndz_out, 0.0)

    # Normalise each tomographic bin
    normalization = jnp.trapezoid(dndz_out, z, axis=1)

    return dndz_out / normalization[:, None]


def apply_dndz_systematics(
    dndz: T,
    z: T,
    nuisance_params: dict[str, Any],
    prefix: str,
    model: str = "shift_stretch",
    modes: T | None = None,
) -> T:
    """Apply redshift distribution systematics to a set of n(z) distributions.

    Supports two models:
    - ``shift_stretch``: applies redshift shifts and width variations to each
      tomographic bin.
    - ``modes``: applies a linear combination of redshift distribution
      modes, with amplitudes specified by nuisance parameters.

    Args:
        dndz: Redshift distributions for the tomographic bins, with shape
            (N_bins, N_z).
        z: Redshift grid, with shape (N_z,).
        nuisance_params: Dictionary containing the nuisance parameter values.
        prefix: Prefix used to identify the relevant nuisance parameters
            (e.g. ``"pos"``, ``"shear"`` or ``"gw"``).
        model: Systematics model to apply. Defaults to ``"shift_stretch"``.
        modes: Redshift distribution modes, with shape (N_modes, N_bins, N_z).
            Required when ``model="modes"``.

    Returns:
        The redshift distributions after applying the selected systematics.
    """
    if model == "shift_stretch":
        widths = jnp.array(
            [nuisance_params[f"width_{prefix}_{i + 1}"] for i in range(dndz.shape[0])]
        )
        shifts = jnp.array(
            [nuisance_params[f"dz_{prefix}_{i + 1}"] for i in range(dndz.shape[0])]
        )

        dndz_out = stretch_dndz_jax(dndz, z, widths)
        dndz_out = shift_dndz_jax(dndz_out, z, shifts)

    elif model == "modes":
        if modes is None:
            raise ValueError(
                "The 'modes' argument must be provided when model='modes'."
            )

        if modes.ndim != 3 or modes.shape[1:] != dndz.shape:
            raise ValueError(
                "Expected modes to have shape (N_modes, N_bins, N_z), "
                f"with N_bins and N_z matching dndz. Got {modes.shape} "
                f"for dndz shape {dndz.shape}."
            )

        amplitudes = jnp.array(
            [
                nuisance_params[f"dndz_mode_{prefix}_{k + 1}"]
                for k in range(modes.shape[0])
            ]
        )
        dndz_out = modes_dndz_jax(dndz, z, modes, amplitudes)

    else:
        raise ValueError(
            f"Unknown dndz systematics model '{model}'. "
            "Available models are 'shift_stretch' and 'modes'."
        )

    return dndz_out
