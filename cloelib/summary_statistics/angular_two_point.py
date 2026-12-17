"""Module for angular two-point functions."""

# cloelib imports
from cloelib.observables.photo.tracer import Tracer
from cloelib.observables.photo import PositionsTracer
from cloelib.observables.photo import ShearTracer
from cloelib.observables.cmb import CMBLensingTracer
from cloelib.observables.photo.contributions import (
    CB,
    MATTER,
    contribution_field,
    nonlimber_contributions,
    nonlimber_spec_of,
    traces_potential,
)
from cloelib.observables.photo.spectrum_engine import (
    PkTerm,
    SpectraBank,
    get_effective_pk,
    get_pk_terms,
    linear_source,
    needs_generalized_engine,
)
from cloelib.observables.gw import GWNumberCountsTracer, GWWeakLensingTracer
from cloelib.summary_statistics.beyond_limber import (
    interpolate_from_nodes,
    nodes_range_mask,
    nonlimber_cl,
)
from cloelib.utils.t_tildes import NonLimberGrid, default_t_tildes
from cloelib.utils.constants import SPEED_OF_LIGHT_KM_S as c_0
from cloelib.utils.geometry import (
    curvature,
    is_flat,
    limber_wavenumber,
    potential_response,
    transverse_distance,
)
from cloelib.utils.math_functions import (
    quadrature_weights,
    simpsons_weights_avg,
)
from cloelib.profiling import profile_function
from cloelib.observables.photo.positions_Weyl import (
    PositionsTracer_Weyl_GC,
    PositionsTracer_Weyl_GGL,
)

# General imports
import interpax
import jax.numpy as np
import jax
import numpy as _numpy

# results imports
from cosmolib.data import AngularPowerSpectrum, COSEBI


@jax.jit
def Cl_integration(WT1, WT2, Pkl, H, chi2, weights) -> jax.numpy.ndarray:
    """
    Perform the integration to compute the angular power spectrum Cl.

    The integration is done using the unnormalized trapezoidal rule,
    utilizing the window functions, power spectrum, Hubble parameter,
    and comoving distance squared.

    Parameters:
        WT1 (jax.numpy.ndarray): Window function for the first tracer.
        WT2 (jax.numpy.ndarray): Window function for the second tracer.
        Pkl (jax.numpy.ndarray): Matter power spectrum interpolated on Limber grid.
        H (jax.numpy.ndarray): Hubble parameter evaluated at redshifts.
        chi2 (jax.numpy.ndarray): Square of comoving distances at redshifts.
        weights (jax.numpy.ndarray): Array of weights used for the fixed nodes integration.

    Returns:
        (jax.numpy.ndarray): Angular power spectrum Cl with shape (len(ells), len(ells), len(ells)).
    """
    return np.einsum("iz,jz,lz,z,z,z->lij", WT1, WT2, Pkl, 1 / H, 1 / chi2, weights)


@jax.jit
def Cl_integration_batched(WT1, WT2, Pkl, H, chi2, weights) -> jax.numpy.ndarray:
    """
    Same as `Cl_integration`, batched (and summed) over an extra leading
    "term" axis on `WT1`/`WT2`/`Pkl`.

    Lets a caller with several *different* `(kernel1, kernel2, Pk)` triples
    to sum into one Cl (e.g. `NonLinearGalaxyBiasContribution`'s several
    `PkTerm`s per contribution pairing - see `spectrum_engine.PkTerm`)
    fuse the whole sum into one `einsum` call instead of a Python loop over
    `Cl_integration` - the sum over the term axis `t` falls out of
    `einsum` for free (it appears in every input but not the output
    subscripts, so it's contracted/summed exactly like `z` already is).

    Parameters:
        WT1 (jax.numpy.ndarray): Window function for the first tracer, shape (n_terms, n_bin1, len(z)).
        WT2 (jax.numpy.ndarray): Window function for the second tracer, shape (n_terms, n_bin2, len(z)).
        Pkl (jax.numpy.ndarray): Power spectrum interpolated on Limber grid, shape (n_terms, len(ells), len(z)).
        H (jax.numpy.ndarray): Hubble parameter evaluated at redshifts.
        chi2 (jax.numpy.ndarray): Square of comoving distances at redshifts.
        weights (jax.numpy.ndarray): Array of weights used for the fixed nodes integration.

    Returns:
        (jax.numpy.ndarray): Angular power spectrum Cl with shape (len(ells), n_bin1, n_bin2), summed over the term axis.
    """
    return np.einsum("tiz,tjz,tlz,z,z,z->lij", WT1, WT2, Pkl, 1 / H, 1 / chi2, weights)


@jax.jit
def Pkl_interp(k_l, z_l, ks, zs, Pk) -> jax.numpy.ndarray:
    """
    Interpolate the matter power spectrum on a Limber grid.

    Utilizes interpax's 2D interpolation with Akima method to handle
    non-uniform grids in logarithmic space. Extrapolation is enabled
    for values outside the given grid.

    Parameters:
        k_l (jax.numpy.ndarray): Wavenumbers corresponding to (ells + 0.5) / chi.
        z_l (jax.numpy.ndarray): Redshift grid for Limber integration.
        ks (jax.numpy.ndarray): Original wavenumber grid of the matter power spectrum.
        zs (jax.numpy.ndarray): Original redshift grid of the matter power spectrum.
        Pk (jax.numpy.ndarray): Matter power spectrum values on (ks, zs) grid.

    Returns:
        (jax.numpy.ndarray): Interpolated power spectrum on the Limber grid.
    """
    return 10 ** interpax.interp2d(
        jax.numpy.log10(k_l),
        z_l,
        jax.numpy.log10(ks),
        zs,
        jax.numpy.log10(Pk),
        method="akima",
        extrap=True,
    )


Pkl_interp_vmap = jax.jit(jax.vmap(Pkl_interp, in_axes=(0, None, None, None, None)))


@jax.jit
def Pkl_interp_signed(k_l, z_l, ks, zs, Pk) -> jax.numpy.ndarray:
    """
    Interpolate a possibly-negative effective power spectrum on a Limber grid.

    `Pkl_interp` interpolates `log10(P)` in log-log `(log10(k), z)` space,
    which assumes `P > 0` everywhere - true for the plain matter power
    spectrum, but not for e.g. a matter-intrinsic (`GI`) effective spectrum,
    which is generically signed (`C1(z)` in the TATT/NLA model carries a
    minus sign - see `tatt.py`).

    A first attempt at this interpolated `P` itself (not `log10(P)`)
    linearly to sidestep `log10` of a negative number; that turned out to
    be a real bug, not just a simplification - `P(k,z)` spans many orders
    of magnitude across a log-spaced `k` grid, and interpax's akima
    interpolation of the raw values across that range was wildly
    inaccurate (verified: it produced results independent of the actual
    effective-Pk terms, off by 5-6 orders of magnitude from the correct
    C1**2 * P_dd limit). This keeps log-log accuracy for the *magnitude*
    (`log10(|P|)`) and interpolates the sign separately, recombining
    `sign(interpolated sign) * 10**(interpolated log10|P|)` - standard
    practice for interpolating a signed, log-scale quantity.

    Used by the generalized engine (`AngularTwoPoint._compute_cl_
    generalized`) instead of `Pkl_interp`, which stays log-log (and
    untouched) for the always-positive legacy path.

    Parameters/Returns: as `Pkl_interp`.

    TODO (PR #569 review): add dedicated tests for this function's
    gradient behavior specifically (not just its forward values) - the
    `sign(...)`/`clip(...)` machinery here is exactly the kind of
    piecewise construct that can produce zero or discontinuous gradients
    at a sign change or a clip boundary, and that risk hasn't been
    checked directly yet (only indirectly, via the end-to-end TATT
    differentiability tests in `test_get_cl_tensor.py`, which don't
    target this function's own zero-crossing/edge behavior).
    """
    log_abs_pk = jax.numpy.log10(jax.numpy.abs(Pk) + 1e-300)
    sign_pk = jax.numpy.sign(Pk)

    log_ks = jax.numpy.log10(ks)
    # A real (non-power-law) effective spectrum - e.g. TATT's one-loop
    # kernels, which are steep and sign-changing near the edges of their
    # k-grid, unlike the smooth matter Pk `Pkl_interp` extrapolates - has no
    # well-defined asymptotic shape past its own grid to extrapolate at all:
    # akima extrapolation there can send the *extrapolated* log-magnitude to
    # +-hundreds at extreme Limber wavenumbers (k_l = (ell+0.5)/chi blows up
    # as chi -> 0, i.e. the z ~ 0 edge of the redshift grid, at high ell),
    # which `10**(...)` either overflows to +-inf (poisoning the whole Cl
    # sum) or, if merely clipped after the fact, leaves an astronomically
    # large-but-finite value that still dominates the sum - found via a
    # genuine bad `Cl` from a real FAST-PT-backed `TATTContribution`
    # (`PBJ_tatt.py`), not the smoother placeholder kernels, which never
    # extrapolate steeply enough to trigger this. Clamping the query k to
    # the grid's own domain before interpolating - constant (edge-value)
    # behavior past the grid, standard practice for a function with no
    # known extrapolation law - avoids extrapolating this kind of kernel at
    # all; the clamped region only ever affects the physically negligible
    # chi~0 edge (both the `dz` weight and the `1/chi**2` Limber prefactor
    # already suppress it there), not genuine bulk grid values.
    log_k = jax.numpy.clip(jax.numpy.log10(k_l), log_ks.min(), log_ks.max())

    interp_log_abs = interpax.interp2d(
        log_k, z_l, log_ks, zs, log_abs_pk, method="akima", extrap=True
    )
    interp_sign = interpax.interp2d(
        log_k, z_l, log_ks, zs, sign_pk, method="akima", extrap=True
    )
    return jax.numpy.sign(interp_sign) * 10**interp_log_abs


Pkl_interp_signed_vmap = jax.jit(
    jax.vmap(Pkl_interp_signed, in_axes=(0, None, None, None, None))
)

# Batches `Pkl_interp_signed_vmap` over an extra leading "term" axis on
# `Pk` - lets `_compute_cl_generalized` interpolate every distinct signed
# grid of a `get_Cl` call in one XLA call. Each grid's interpolation is
# identical to a separate `Pkl_interp_signed_vmap` call; only the number of
# dispatches changes.
Pkl_interp_signed_vmap_terms = jax.jit(
    jax.vmap(Pkl_interp_signed_vmap, in_axes=(None, None, None, None, 0))
)


@jax.jit
def Cl_int_liz_jz(WT1l, WT2, Pkl, invH, invchi2, weights):
    """Contract an RSD window for tracer 1 with an ordinary window for 2.

    ``WT1l`` has shape ``(n_ell, n_bin1, n_z)``, ``WT2`` has shape
    ``(n_bin2, n_z)``, ``Pkl`` has shape ``(n_ell, n_z)``, and each of
    ``invH``, ``invchi2``, and ``weights`` has shape ``(n_z,)``.

    The returned three-dimensional array is indexed by multipole and the two
    tracer-bin axes. This helper performs the weighted contraction only; the
    legacy integration path supplies physical prefactors and grid-spacing
    factors.
    """
    # for window w/ RSD X window w/o RSD
    return np.einsum("liz,jz,lz,z,z,z->lij", WT1l, WT2, Pkl, invH, invchi2, weights)


@jax.jit
def Cl_int_iz_ljz(WT1, WT2l, Pkl, invH, invchi2, weights):
    """Contract an ordinary window for tracer 1 with tracer 2's RSD window.

    ``WT1`` has shape ``(n_bin1, n_z)``, ``WT2l`` has shape
    ``(n_ell, n_bin2, n_z)``, ``Pkl`` has shape ``(n_ell, n_z)``, and each
    of ``invH``, ``invchi2``, and ``weights`` has shape ``(n_z,)``.

    The returned three-dimensional array is indexed by multipole and the two
    tracer-bin axes. This helper performs the weighted contraction only; the
    legacy integration path supplies physical prefactors and grid-spacing
    factors.
    """
    # for window w/o RSD X window w/ RSD
    return np.einsum("iz,ljz,lz,z,z,z->lij", WT1, WT2l, Pkl, invH, invchi2, weights)


@jax.jit
def Cl_int_liz_ljz(WT1l, WT2l, Pkl, invH, invchi2, weights):
    """Contract RSD windows for both tracers.

    Each RSD window has shape ``(n_ell, n_bin, n_z)``; ``Pkl`` has shape
    ``(n_ell, n_z)``, and each of ``invH``, ``invchi2``, and ``weights`` has
    shape ``(n_z,)``.

    The returned three-dimensional array is indexed by multipole and the two
    tracer-bin axes. This helper performs the weighted contraction only; the
    legacy integration path supplies physical prefactors and grid-spacing
    factors.
    """
    # for window w/ RSD X window w/ RSD
    return np.einsum("liz,ljz,lz,z,z,z->lij", WT1l, WT2l, Pkl, invH, invchi2, weights)


@jax.jit
def _cosebi_einsum_global(kernel_array, ell_weight, cl_stack):
    # kernel_array: (n_modes, n_ell), ell_weight: (n_ell,), cl_stack: (n_pairs, 2, n_ell)
    # -> (n_pairs, 2, n_modes)
    return np.einsum("ml,l,pql->pqm", kernel_array, ell_weight, cl_stack)


@jax.jit
def _cosebi_einsum_perbin(kernel_array, ell_weight, cl_eb):
    # kernel_array: (n_modes, n_ell), ell_weight: (n_ell,), cl_eb: (2, n_ell)
    # -> (2, n_modes)
    return np.einsum("ml,l,ql->qm", kernel_array, ell_weight, cl_eb)


def _rad_to_arcmin(x):
    """Convert an angle from radians to arcmin, the unit of Euclid COSEBI products."""
    return float(x) * 180 * 60 / float(np.pi)


def _resolve_w_ell(w_ell, bin_key, ns):
    """
    Return ``(kernel_array, thmin, thmax)`` for a given bin pair.

    Supports two calling conventions for ``w_ell``:

    * **Global kernels** — a single dict keyed by integer mode index (and
      ``"metadata"``).  The same kernels are used for every bin pair.
    * **Per-bin kernels** — a dict keyed by bin-pair tuples ``(i, j)``,
      where each value is itself a dict keyed by integer mode index (and
      ``"metadata"``).  The kernel for ``bin_key`` is looked up first; if
      the pair is absent the ``(j, i)`` transpose is tried; if still absent
      the global fallback (key ``None``) is used.

    Parameters
    ----------
    w_ell : dict
        Either a global kernel dict or a per-bin dict of kernel dicts.
    bin_key : tuple
        Full cells key ``('SHE', 'SHE', i, j)``; only the bin indices
        ``(i, j)`` are used for lookup.
    ns : np.ndarray
        Integer mode indices already cast to a numpy array.

    Returns
    -------
    kernel_array : np.ndarray, shape ``(len(ns), n_ell)``
    thmin : float
        Minimum angular scale of the kernels in radians (``metadata["THMIN"]``).
    thmax : float
        Maximum angular scale of the kernels in radians (``metadata["THMAX"]``).
    """
    i, j = bin_key[2], bin_key[3]
    # Detect per-bin layout: values are dicts (not arrays)
    first_val = next(v for k, v in w_ell.items() if k != "metadata")
    if isinstance(first_val, dict):
        # Per-bin: try (i,j), then (j,i), then global fallback None
        kernel_dict = w_ell.get((i, j)) or w_ell.get((j, i)) or w_ell.get(None)
        if kernel_dict is None:
            raise KeyError(
                f"No w_ell kernel found for bin pair ({i}, {j}). "
                "Provide either a (i,j)-keyed entry or a None fallback."
            )
    else:
        # Global: the dict itself is the kernel dict
        kernel_dict = w_ell

    kernel_array = np.stack([np.asarray(kernel_dict[int(n)]) for n in ns], axis=0)
    thmin = kernel_dict["metadata"]["THMIN"]
    thmax = kernel_dict["metadata"]["THMAX"]
    return kernel_array, thmin, thmax


def _check_ell_coverage(ell_nodes, ells, rtol=1e-6):
    if not bool(np.all(np.diff(ell_nodes) > 0)):
        raise ValueError("The multipoles of the C_ell must be strictly increasing.")
    lo, hi = float(ell_nodes[0]), float(ell_nodes[-1])
    ell_min, ell_max = float(np.min(ells)), float(np.max(ells))
    if lo > ell_min * (1 + rtol) or hi < ell_max * (1 - rtol):
        raise ValueError(
            f"The C_ell nodes span [{lo:.10g}, {hi:.10g}] but must cover the "
            f"integration multipoles [{ell_min:.10g}, {ell_max:.10g}]."
        )


def interp_cl_log_ell(ells, ell_nodes, cl_nodes):
    """
    Interpolate C_ell from `ell_nodes` to `ells` along the last axis.

    C^2 cubic spline in log(ell) (interpax "cubic2", not-a-knot ends), linear in
    C_ell so that sign changes (e.g. from intrinsic alignments) are fine. Raises a
    ValueError if `ell_nodes` is not increasing or does not cover `ells`.
    """
    _check_ell_coverage(ell_nodes, ells)
    x = np.log(ell_nodes)
    fx = interpax.approx_df(x, cl_nodes, "cubic2", -1, bc_type="not-a-knot")
    return interpax.interp1d(
        np.log(ells), x, cl_nodes, method="cubic2", axis=-1, extrap=True, fx=fx
    )


def get_cosebis_from_cl(cells, ells, w_ell, ns, software=None):
    """
    Compute EE and BB COSEBIs for all SHE-SHE keys in `cells`.

    Can be used as a standalone function without instantiating `AngularTwoPoint`
    if angular power spectra are already available.

    Parameters
    ----------
    cells : dict
        Angular power spectra in cosmolib format.  All SHE-SHE bin pairs
        present in the dict are processed automatically.
    ells : jax.numpy.ndarray
        Multipoles at which the integration is performed. Any strictly
        increasing grid is accepted (see ``quadrature_weights``); it must be
        fine enough to resolve the oscillations of the kernels. Spectra in
        `cells` on another grid are interpolated with :func:`interp_cl_log_ell`.
    w_ell : dict
        Harmonic-space COSEBIs kernels.  Two layouts are accepted:

        * **Global** — a single dict ``{n: array, ..., "metadata": {...}}``
          (as returned by ``get_W_ell``).  The same kernels are used for
          every bin pair.
        * **Per-bin** — a dict ``{(i, j): {n: array, ..., "metadata": {...}},
          ...}`` supplying independent kernels per bin pair.  A ``None`` key
          may be included as a global fallback for pairs without an explicit
          entry.
    ns : array-like
        Mode indices selecting kernels from `w_ell`.
    software : str, optional
        Software provenance tag stored in the output `COSEBI` objects.
        Defaults to ``'get_cosebis_from_cl (cloelib)'``.

    Returns
    -------
    dict
        Dictionary keyed like the SHE-SHE entries of `cells` with `COSEBI`
        values of shape ``(2, 2, n_modes)``. ``thmin``/``thmax`` are in
        arcmin, as in the Euclid LE3 products read by euclidlib.
    """
    if software is None:
        software = "get_cosebis_from_cl (cloelib)"

    ns = np.asarray(ns)
    # Single device->host sync for nmodes — moved outside any loop
    nmodes = int(np.max(ns))
    n_modes = ns.shape[0]
    # Pre-compute the ell weighting factor once: shape (n_ell,)
    # E_n = int dl l / (2 pi) C(l) W_n(l)
    ell_weight = ells * quadrature_weights(ells) / (2 * np.pi)

    she_she = [
        (key, cl_map)
        for key, cl_map in cells.items()
        if key[0] == "SHE" and key[1] == "SHE"
    ]

    if not she_she:
        return {}

    # Detect global vs per-bin kernel layout (mirrors _resolve_w_ell logic)
    first_val = next(v for k, v in w_ell.items() if k != "metadata")
    is_global = not isinstance(first_val, dict)

    tomo_cosebis = {}

    def _cl_on_ells(cl_maps):
        """EE and BB of each map in `cl_maps` on `ells`, shape ``(len(cl_maps), 2, n_ell)``."""
        ell_grids = [cl_map.ell for cl_map in cl_maps]
        cl_eb = [
            np.stack([cl_map.array[0, 0], cl_map.array[1, 1]]) for cl_map in cl_maps
        ]
        # Fast path: skip interp when ells is literally the same array object
        # (common when called from get_cosebis which passes the same ells it
        # used to compute the Cls).
        if all(ell is ells for ell in ell_grids):
            return np.stack(cl_eb)
        # One interpolation for all maps on a common grid (as returned by get_Cl)
        if all(ell is ell_grids[0] for ell in ell_grids):
            return interp_cl_log_ell(ells, ell_grids[0], np.stack(cl_eb))
        return np.stack(
            [
                eb if ell is ells else interp_cl_log_ell(ells, ell, eb)
                for ell, eb in zip(ell_grids, cl_eb)
            ]
        )

    if is_global:
        # All pairs share the same kernel: one batched JIT'd einsum for all pairs.
        kernel_array, thmin, thmax = _resolve_w_ell(w_ell, she_she[0][0], ns)
        n_pairs = len(she_she)

        # Stack EE and BB for all pairs: (n_pairs, 2, n_ell)
        cl_stack = _cl_on_ells([cl_map for _, cl_map in she_she])

        # Single JIT'd einsum: (n_pairs, 2, n_modes)
        vals_all = _cosebi_einsum_global(kernel_array, ell_weight, cl_stack)

        # Build all result arrays in 3 batch JAX ops instead of n_pairs*3
        arr_all = np.zeros((n_pairs, 2, 2, n_modes), dtype=np.float64)
        arr_all = arr_all.at[:, 0, 0, :].set(vals_all[:, 0, :])
        arr_all = arr_all.at[:, 1, 1, :].set(vals_all[:, 1, :])

        # Pure Python loop — no JAX ops, no device syncs
        for idx, (key, _) in enumerate(she_she):
            tomo_cosebis[key] = COSEBI(
                array=arr_all[idx],
                mode=ns,
                nmodes=nmodes,
                thmin=_rad_to_arcmin(thmin),
                thmax=_rad_to_arcmin(thmax),
                software=software,
            )
    else:
        # Per-bin kernels: one JIT'd einsum per pair over both EE and BB simultaneously
        for key, cl_map in she_she:
            kernel_array, thmin, thmax = _resolve_w_ell(w_ell, key, ns)

            # Stack EE and BB: (2, n_ell)
            cl_eb = _cl_on_ells([cl_map])[0]

            # JIT'd einsum: (2, n_modes)
            vals = _cosebi_einsum_perbin(kernel_array, ell_weight, cl_eb)

            arr = np.zeros((2, 2, n_modes), dtype=np.float64)
            arr = arr.at[0, 0, :].set(vals[0])
            arr = arr.at[1, 1, :].set(vals[1])
            tomo_cosebis[key] = COSEBI(
                array=arr,
                mode=ns,
                nmodes=nmodes,
                thmin=_rad_to_arcmin(thmin),
                thmax=_rad_to_arcmin(thmax),
                software=software,
            )

    return tomo_cosebis


def get_cosebis_from_2pcf(twopcf, theta, T_plus, T_minus, ns, software=None):
    """
    Compute EE and BB COSEBIs for all SHE-SHE keys in `twopcf`.

    Can be used as a standalone function without instantiating `AngularTwoPoint`
    if two-point correlation functions are already available.

    Following Schneider, Eifler & Krause (2010),

    .. math::

        E_n = \\frac{1}{2} \\int d\\theta\\, \\theta
              [T_{+n}(\\theta) \\xi_+(\\theta) + T_{-n}(\\theta) \\xi_-(\\theta)],

        B_n = \\frac{1}{2} \\int d\\theta\\, \\theta
              [T_{+n}(\\theta) \\xi_+(\\theta) - T_{-n}(\\theta) \\xi_-(\\theta)].

    Parameters
    ----------
    twopcf : dict
        Two-point correlation functions in cosmolib format.
        Keys should be tuples like ``('SHE', 'SHE', i, j)``.
    theta : jax.numpy.ndarray
        Angular scales in radians, spanning the COSEBI range
        ``[theta_min, theta_max]``.
    T_plus : array-like
        Real-space T_+ kernel functions evaluated on `theta` (without the
        extra factor of theta), shape ``(n_rows, len(theta))``.
    T_minus : array-like
        Real-space T_- kernel functions evaluated on `theta`, same layout as
        `T_plus`.
    ns : jax.numpy.ndarray
        Row indices selecting kernels from `T_plus`/`T_minus`.
    software : str, optional
        Software provenance tag stored in the output `COSEBI` objects.
        Defaults to ``'get_cosebis_from_2pcf (cloelib)'``.

    Returns
    -------
    dict
        COSEBIs with EE and BB modes, keyed like `twopcf`. ``thmin``/``thmax``
        are in arcmin, as in the Euclid LE3 products read by euclidlib.
    """
    if software is None:
        software = "get_cosebis_from_2pcf (cloelib)"
    T_plus = np.asarray(T_plus)
    T_minus = np.asarray(T_minus)
    ns = np.asarray(ns)
    tomo_cosebis = {}
    # Shape (n_modes, n_theta): d theta * theta / 2 folded into the kernels
    theta_weight = quadrature_weights(theta) * theta / 2
    Tp_w = T_plus[ns] * theta_weight
    Tm_w = T_minus[ns] * theta_weight

    for key, cf_map in twopcf.items():
        if not (key[0] == "SHE" and key[1] == "SHE"):
            continue

        xi_plus = np.interp(theta, cf_map.theta, cf_map.array[0, 0])
        xi_minus = np.interp(theta, cf_map.theta, cf_map.array[1, 1])

        plus = Tp_w @ xi_plus
        minus = Tm_w @ xi_minus
        ee_vals = plus + minus
        bb_vals = plus - minus

        arr = np.zeros((2, 2, ns.shape[0]), dtype=np.float64)
        arr = arr.at[0, 0, :].set(ee_vals)
        arr = arr.at[1, 1, :].set(bb_vals)
        tomo_cosebis[key] = COSEBI(
            array=arr,
            mode=ns,
            nmodes=int(np.max(ns)),
            thmin=_rad_to_arcmin(np.min(theta)),
            thmax=_rad_to_arcmin(np.max(theta)),
            software=software,
        )

    return tomo_cosebis


def _uses_pcb(tracer) -> bool:
    """Whether `tracer` is a `PositionsTracer` built with `use_Pcb=True`."""
    return isinstance(tracer, PositionsTracer) and getattr(tracer, "use_Pcb", False)


def _check_nonlimber_flat(background):
    """Raise if the beyond-Limber correction is requested in a curved geometry.

    The beyond-Limber engine (T-tilde matrices, spherical Bessel functions)
    is only valid for a flat geometry. A JAX-traced `Omega_k0` cannot be
    checked and is assumed to be zero.

    Parameters:
        background (Background): Background of the tracers.

    Raises:
        NotImplementedError: if `background.Omega_k0` is a concrete non-zero value.
    """
    try:
        Omega_k0 = float(background.Omega_k0)
    except TypeError:
        return
    if Omega_k0 != 0.0:
        raise NotImplementedError(
            f"The beyond-Limber correction (ell_nonlimber_max) only supports a "
            f"flat geometry, got Omega_k0 = {Omega_k0}."
        )


def _check_weyl_pair(tracer1, tracer2) -> None:
    """Restrict the Weyl tracers to the pairs they are built for.

    `PositionsTracer_Weyl_GC` pairs only with `PositionsTracer_Weyl_GC`, and
    `PositionsTracer_Weyl_GGL` only with a lensing `ShearTracer` (not
    `ShearTracer_IAOnly`). `ShearTracer_IAOnly` pairs with any other tracer:
    the two rules above already keep it away from the Weyl tracers.
    """
    for a, b in ((tracer1, tracer2), (tracer2, tracer1)):
        if isinstance(a, PositionsTracer_Weyl_GC) and not isinstance(
            b, PositionsTracer_Weyl_GC
        ):
            raise ValueError(
                "PositionsTracer_Weyl_GC can only be combined with another "
                f"PositionsTracer_Weyl_GC, got {type(b).__name__}."
            )
        if isinstance(a, PositionsTracer_Weyl_GGL) and type(b) is not ShearTracer:
            raise ValueError(
                "PositionsTracer_Weyl_GGL can only be combined with a ShearTracer "
                f"(not a subclass of it), got {type(b).__name__}."
            )
        if (
            isinstance(a, PositionsTracer_Weyl_GGL)
            and b.perturbations is not a.perturbations
        ):
            raise ValueError(
                "The ShearTracer combined with PositionsTracer_Weyl_GGL must use the "
                "same perturbations object."
            )


class _WindowCache:
    """Raw kernels and background of one beyond-Limber `get_Cl_tensor` call.

    The non-linear Limber Cl, the linear Limber Cl on the nodes and the
    beyond-Limber Cl all use the same contribution kernels, H, chi and f on
    `tracer1.z`: each is computed once, on first use, and only lives as long
    as the call, so no value outlives the cosmology it was computed for.
    """

    def __init__(self, tracer1):
        self.z = tracer1.z
        self._perturbations = tracer1.perturbations
        self._values = {}

    def _memoized(self, key, compute):
        if key not in self._values:
            self._values[key] = compute()
        return self._values[key]

    def kernel(self, contribution):
        """`contribution.compute_kernel(z)`, shape `(n_bins, len(z))`."""
        return self._memoized(
            ("kernel", id(contribution)), lambda: contribution.compute_kernel(self.z)
        )

    def H(self):
        background = self._perturbations.background
        return self._memoized(
            "H", lambda: background.hubble_parameter(self.z, units="km/s/Mpc")
        )

    def chi(self):
        background = self._perturbations.background
        return self._memoized("chi", lambda: background.comoving_distance(self.z))

    def growth_rate(self):
        return self._memoized("f", lambda: self._perturbations.growth_rate(self.z))


class AngularTwoPoint:
    """Two point asbtract class to compute two point functions."""

    def __init__(
        self,
        tracer1: Tracer = None,
        tracer2: Tracer = None,
        ell_nonlimber_max: float | None = None,
    ):
        """
        Initialize the AngularTwoPoint instance.

        Checks if the tracers are compatible and sets the two tracers
        as instance attributes.

        Parameters:
            tracer1 (Tracer, optional): The first tracer for the two-point function. Defaults to None.
            tracer2 (Tracer, optional): The second tracer for the two-point function. Defaults to None.
            ell_nonlimber_max (float, optional): Largest multipole at which the
                Limber Cl is corrected beyond Limber, with the linear
                correction `C_nonLimber^lin - C_Limber^lin` computed on the
                multipole nodes of the T-tilde dataset and interpolated (see
                `get_Cl_tensor`). Must lie within the nodes, `[2, 211.6]` for the
                standard dataset, which is downloaded on the first `get_Cl` if
                missing. `None` (default): Limber only.

        Raises:
            ValueError: if `ell_nonlimber_max` lies outside the T-tilde nodes.
            NotImplementedError: if `ell_nonlimber_max` is set and a
                contribution of the tracers has no `nonlimber_spec` (e.g. TATT,
                non-linear galaxy bias, CMB lensing, GW).
        """
        self.tracer1 = tracer1
        self.tracer2 = tracer2
        self.ell_nonlimber_max = ell_nonlimber_max
        if ell_nonlimber_max is not None:
            self._check_nonlimber(ell_nonlimber_max)

    def _check_nonlimber(self, ell_max):
        """Validate the beyond-Limber configuration when it is set.

        Only the grid of the standard dataset is used, so no file is read.
        """
        nodes = _numpy.asarray(NonLimberGrid.blast_128_64_161().ells)
        if not float(nodes[0]) <= ell_max <= float(nodes[-1]):
            raise ValueError(
                f"ell_nonlimber_max = {ell_max} must lie within the beyond-Limber "
                f"nodes [{float(nodes[0])}, {float(nodes[-1])}]."
            )
        for tracer in (self.tracer1, self.tracer2):
            for contribution in nonlimber_contributions(tracer):
                nonlimber_spec_of(contribution)

    def _software_tag(self, method):
        """
        Standardized software provenance string.

        Parameters
        ----------
        method : callable
            The method generating the data product.

        Returns
        -------
        str
            Software provenance tag.
        """
        return f"{self.__class__.__name__} (cloelib), `{method.__name__}` method"

    @staticmethod
    def _limber_base_spectra(bank, k_lz, z_l):
        """
        Base spectra of `bank` on the Limber grid, interpolated on first use.

        Parameters:
            bank (SpectraBank): The spectra of this `get_Cl` call.
            k_lz (jax.numpy.ndarray): Limber wavenumbers, shape
                `(len(ells), len(z_l))`.
            z_l (jax.numpy.ndarray): Redshift grid of the Limber integral.

        Returns:
            (callable): `(field1, field2) -> P(k_lz, z_l)`, shape
            `(len(ells), len(z_l))`, memoized per pair of fields.
        """
        cache = {}

        def limber_pk(field1, field2):
            key = tuple(sorted((field1, field2)))
            if key not in cache:
                Pk = bank.base(field1, field2)
                cache[key] = Pkl_interp_vmap(k_lz, z_l, bank.ks, bank.zs, Pk.T)
            return cache[key]

        return limber_pk

    @staticmethod
    def _windows_by_field(tracer, z, cache=None, by_potential=False) -> dict:
        """
        Window of `tracer` split by the field its contributions trace.

        `{key: tracer.get_window(z)}` when all contributions share the same
        key (every tracer except `PositionsTracer(use_Pcb=True)`, whose
        galaxy-bias term traces cb and magnification term the total matter);
        otherwise the contribution kernels are summed per key. Going
        through `get_window` whenever possible keeps any tracer-level factor
        it applies (e.g. `ShearTracer`'s multiplicative bias), so a tracer
        with mixed keys must not apply one.

        With `cache` (`_WindowCache`, beyond-Limber calls only, hence only
        tracers whose `get_window` is the sum of their contribution kernels
        times `1 + m_bias`), the windows are built from the cached kernels
        and the multiplicative bias is applied here.

        Parameters:
            tracer (Tracer): The tracer.
            z (jax.numpy.ndarray): Redshift grid of the Limber integral.
            cache (_WindowCache, optional): Kernels shared within the call.
            by_potential (bool): Also split by `traces_potential`.

        Returns:
            (dict): `(field, potential)` -> window, shape `(n_bins, len(z))`.
        """
        contributions = getattr(tracer, "get_contributions", lambda: ())()
        keys = [
            (contribution_field(c), by_potential and traces_potential(c))
            for c in contributions
        ]
        if cache is not None:
            windows = {}
            for key, contribution in zip(keys, contributions):
                kernel = cache.kernel(contribution)
                windows[key] = windows[key] + kernel if key in windows else kernel
            m_bias = getattr(tracer, "m_bias", None)
            if m_bias is not None:
                one_plus_m = 1 + np.asarray(m_bias)[:, None]
                windows = {key: w * one_plus_m for key, w in windows.items()}
            return windows
        if len(set(keys)) <= 1:
            return {keys[0] if keys else (MATTER, False): tracer.get_window(z)}
        windows = {}
        for key, contribution in zip(keys, contributions):
            kernel = contribution.compute_kernel(z)
            windows[key] = windows[key] + kernel if key in windows else kernel
        return windows

    @profile_function
    def get_Cl_tensor(self, ells, nl, ks) -> jax.numpy.ndarray:
        """
        Compute the angular power spectrum Cl using Limber approximation,
        as a plain `jax.numpy.ndarray` - the exact same computation
        `get_Cl` runs, without the final packaging step.

        `get_Cl` itself is now also differentiable via `jax.grad`/
        `jax.jacobian` (as of `cosmolib`'s
        `26-fix-jax-clash-with-cloelib-photo-classes` fix: its
        `AngularPowerSpectrum.__post_init__` used to unconditionally do
        `np.asarray(self.array, dtype=float)` - a plain NumPy cast that
        severs any `jax.grad` trace passing through it
        (`TracerArrayConversionError`) - it now branches on `jax.Array`
        and uses `jax.numpy.asarray` instead when the input is JAX's, so
        it no longer breaks the trace). Prefer `get_Cl_tensor` over
        `get_Cl` anyway when you don't need the packaged, per-pair-type
        `dict`: it skips building that dict and the `AngularPowerSpectrum`
        wrapper objects entirely, which is the more meaningful saving for
        anything running under `jax.jit`/`jax.vmap`. The physics itself
        (Limber integral, window functions, and - with the JAX-native
        cosmology backend - the growth-factor ODE solve and halofit) was
        always fully differentiable; confirmed against finite differences
        in `playground/tutorials/observables/photo_autodiff.ipynb` and
        `validation/photo_autodiff.ipynb`.

        With `ell_nonlimber_max` set, the linear beyond-Limber correction
        `C_nonLimber^lin - C_Limber^lin` (`_nonlimber_correction`) is added
        for `2 <= ell <= ell_nonlimber_max`: `C_nonLimber^lin` computed on
        the T-tilde nodes and interpolated (cubic spline in log ell),
        `C_Limber^lin` at `ells`, with the same windows and multiplicative
        shear bias as the Limber Cl. Outside that range the Cl is the Limber
        one. The beyond-Limber correction assumes a flat geometry: a JAX-traced
        `Omega_k0` is taken to be zero.

        Parameters:
            ells (jax.numpy.ndarray): Multipole moments for the angular power spectrum.
            nl (jax.numpy.ndarray): Noise power spectrum (not used yet, reserved for future use).
            ks (jax.numpy.ndarray): Wavenumber grid of the matter power spectrum.

        Returns:
            (jax.numpy.ndarray): Angular power spectrum Cl for the given multipoles,
            shape `(len(ells), n_bins1, n_bins2)` - `get_Cl`'s packaging
            (`_package_cl`) builds its per-pair-type output (e.g. SHE-SHE's
            2x2 E/B-mode block) from these same values, not a plain
            reshape of this tensor; e.g. for a SHE-SHE pair,
            `get_Cl(...)[("SHE","SHE",i,j)].array[0, 0]` (the EE block)
            equals `get_Cl_tensor(...)[:, i-1, j-1]` exactly.

        Raises:
            NotImplementedError: if `ell_nonlimber_max` is set and `Omega_k0`
                is a concrete non-zero value.
        """
        contributions1 = getattr(self.tracer1, "get_contributions", lambda: ())()
        contributions2 = getattr(self.tracer2, "get_contributions", lambda: ())()

        if self.ell_nonlimber_max is not None:
            _check_nonlimber_flat(self.tracer1.perturbations.background)

        # Beyond Limber, the Cl of the call share the kernels (`_WindowCache`).
        cache = None if self.ell_nonlimber_max is None else _WindowCache(self.tracer1)
        if needs_generalized_engine(contributions1, contributions2):
            C_ell = self._compute_cl_generalized(
                ells, ks, contributions1, contributions2
            )
        else:
            C_ell = self._compute_cl_legacy(ells, nl, ks, cache=cache)

        if self.ell_nonlimber_max is not None:
            bank = self._linear_bank(ks, t_tildes=default_t_tildes())
            C_ell = C_ell + self._nonlimber_correction(
                ells, ks, bank, self.ell_nonlimber_max, cache
            )
        return C_ell

    @profile_function
    def get_Cl(self, ells, nl, ks) -> dict:
        """
        Compute the angular power spectrum Cl using Limber approximation.

        Combines the window functions of the tracers, interpolated matter power
        spectrum, Hubble parameter, and comoving distances to calculate the
        two-point angular statistics.

        Differentiable via `jax.grad` (requires `cosmolib`'s
        `26-fix-jax-clash-with-cloelib-photo-classes` fix; see
        `get_Cl_tensor`'s docstring). `get_Cl_tensor` returns the same
        computation without the packaging step, which is still cheaper for
        code that doesn't need the packaged `dict`.

        Parameters:
            ells (jax.numpy.ndarray): Multipole moments for the angular power spectrum.
            nl (jax.numpy.ndarray): Noise power spectrum (not used yet, reserved for future use).
            ks (jax.numpy.ndarray): Wavenumber grid of the matter power spectrum.

        Returns:
            (jax.numpy.ndarray): Angular power spectrum Cl for the given multipoles.
        """
        C_ell_calc = self.get_Cl_tensor(ells, nl, ks)
        self.C_ell_calc = C_ell_calc

        return self._package_cl(C_ell_calc, ells)

    def _compute_cl_legacy(self, ells, nl, ks, bank=None, cache=None):
        """Fast path: tracer-level windows, one Limber integral per pair of fields.

        Exercised whenever neither tracer's contributions declare any extra
        `SpectrumRequest`s (`spectrum_engine.needs_generalized_engine` is
        `False`) - every configuration that doesn't opt into a
        generalized-engine-aware contribution (e.g. `ia_model="TATT"`).
        Only the packaging at the end is shared with `_compute_cl_generalized`
        (`_package_cl`); the Cl computation itself is fully independent.

        Each tracer's window is split by traced field (`_windows_by_field`),
        and every pair of field windows is integrated against its own base
        spectrum (`SpectraBank.base`). Without `use_Pcb` there is a
        single total-matter window per tracer, hence a single `P_mm`
        integral. The RSD window of a `PositionsTracer` traces the same field
        as its galaxy-bias term.

        The spectra enter only through `bank`, built from
        `tracer1.perturbations` when not given: passing a bank of the linear
        spectra (`_linear_bank`) gives the linear Limber Cl with the
        same windows, quadrature and prefactors. With `cache`
        (`_WindowCache`) the windows, H, chi and f are shared with the
        other Cl of the same beyond-Limber call.
        """
        zs_calc = self.tracer1.z
        dz = self.tracer1.z[1] - self.tracer1.z[0]
        background = self.tracer1.perturbations.background
        if cache is not None:
            H, chi = cache.H(), cache.chi()
        else:
            H = background.hubble_parameter(zs_calc, units="km/s/Mpc")
            chi = background.comoving_distance(zs_calc)
        Ok, H0 = background.Omega_k0, background.H0
        curved = not is_flat(Ok)
        f_K = transverse_distance(chi, Ok, H0)
        K = curvature(Ok, H0)
        chi2 = f_K**2
        response = potential_response(ells, f_K, K) if curved else None

        # Window terms of each tracer as (traced field, window, depends on ell).
        def window_terms(tracer):
            windows = self._windows_by_field(
                tracer, zs_calc, cache, by_potential=curved
            )
            return [
                (
                    (field, response[:, None, :] * window[None, :, :], True)
                    if potential
                    else (field, window, False)
                )
                for (field, potential), window in windows.items()
            ]

        def has_rsd(tracer):
            return isinstance(tracer, PositionsTracer) and getattr(
                tracer, "include_rsd", False
            )

        # If the two tracers are literally the same object, reuse windows
        same_tracer = self.tracer1 is self.tracer2
        terms1 = window_terms(self.tracer1)
        terms2 = terms1 if same_tracer else window_terms(self.tracer2)

        if has_rsd(self.tracer1) or has_rsd(self.tracer2):
            if cache is not None:
                f = cache.growth_rate()
            else:
                f = self.tracer1.perturbations.growth_rate(zs_calc)

            def rsd_term(tracer):
                # With use_Pcb the RSD term is integrated against the cb
                # spectrum, but `f` is still the growth rate of the total
                # matter, not the (scale-dependent) one of cb.
                field = CB if _uses_pcb(tracer) else MATTER
                return (field, tracer.get_window_rsd(ells, H, f, chi), True)

            if has_rsd(self.tracer1):
                terms1 = terms1 + [rsd_term(self.tracer1)]
            if same_tracer:
                terms2 = terms1
            elif has_rsd(self.tracer2):
                terms2 = terms2 + [rsd_term(self.tracer2)]

        if bank is None:
            bank = SpectraBank.from_perturbations(
                self.tracer1.perturbations, ks, self.tracer1.perturbations.z
            )
        if curved:
            k_lz = limber_wavenumber(ells, f_K, K)
        else:
            k_lz = np.expand_dims((ells + 0.5), 1) / f_K
        limber_pk = self._limber_base_spectra(bank, k_lz, zs_calc)

        # Redshift quadrature of the Limber integral: no alternating Simpson weights, so
        # the result does not depend on the parity of the number of redshift nodes
        # (see `simpsons_weights_avg`).
        weights = simpsons_weights_avg(len(H))

        invH = 1.0 / H
        invchi2 = 1.0 / chi2

        C_ell_calc = 0.0
        for field1, W1, ell_dep1 in terms1:
            for field2, W2, ell_dep2 in terms2:
                Pkl = limber_pk(field1, field2)
                if ell_dep1 and ell_dep2:
                    # (RSD_1 x RSD_2)
                    C = Cl_int_liz_ljz(W1, W2, Pkl, invH, invchi2, weights)
                elif ell_dep1:
                    # (RSD_1 x dens_2)
                    C = Cl_int_liz_jz(W1, W2, Pkl, invH, invchi2, weights)
                elif ell_dep2:
                    # (dens_1 x RSD_2)
                    C = Cl_int_iz_ljz(W1, W2, Pkl, invH, invchi2, weights)
                else:
                    C = Cl_integration(W1, W2, Pkl, H, chi2, weights)
                C_ell_calc = C_ell_calc + c_0 * C * dz

        prefactor_cell = self._angular_prefactor(ells)
        C_ell_calc = C_ell_calc * prefactor_cell[:, None, None]
        return C_ell_calc

    def _linear_bank(self, ks, t_tildes=None) -> SpectraBank:
        """Bank of the linear spectra behind `tracer1.perturbations`.

        Its base spectra are the linear `P_mm`, `P_cb` and cb x matter
        spectra (the linear backends are all `CB_CROSS_CORRELATED`, so the
        cross spectrum is `sqrt(P_cb^lin P_mm^lin)`, as in the beyond-Limber
        transfer functions). With `t_tildes`, the same bank also provides
        the beyond-Limber grids, so the linear Limber and beyond-Limber
        Cl share the linear spectra.

        Parameters:
            ks (jax.numpy.ndarray): Wavenumber grid of the spectra.
            t_tildes (TTildeStore, optional): T-tilde matrices for the
                beyond-Limber grids.

        Returns:
            (SpectraBank): on the `(perturbations.z, ks)` grid of `tracer1`.

        Raises:
            ValueError: if `tracer1.perturbations` exposes no
                `.linearperturbations` and is not itself a linear backend.
        """
        perturbations = self.tracer1.perturbations
        linear = linear_source(perturbations)
        if linear is None:
            raise ValueError(
                f"The linear Limber Cl needs the linear power spectrum, but "
                f"{type(perturbations).__name__!r} exposes no "
                f"`.linearperturbations` and is not itself a linear backend."
            )
        return SpectraBank.from_perturbations(
            linear,
            ks,
            perturbations.z,
            linear_perturbations=linear,
            t_tildes=t_tildes,
        )

    def _limber_linear_cl(self, ells, ks, bank, cache=None):
        """Limber Cl of the linear spectra of `bank` (`_linear_bank`).

        The same computation as `_compute_cl_legacy`, windows included
        (RSD, multiplicative shear bias), with only the spectra swapped:
        the Limber counterpart of `beyond_limber.nonlimber_cl`, so that
        their difference is the beyond-Limber correction alone.

        Returns:
            (jax.numpy.ndarray): shape `(len(ells), n_bins1, n_bins2)`.
        """
        return self._compute_cl_legacy(ells, None, ks, bank=bank, cache=cache)

    def _angular_prefactor(self, ells):
        """Product of field responses, shared by both integration engines."""
        shear_prefactor = (
            np.sqrt((ells + 2.0) * (ells + 1.0) * ells * (ells - 1.0))
            / (ells + 0.5) ** 2
        )
        gw_wl_prefactor = ells * (ells + 1.0) / (ells + 0.5) ** 2

        def tracer_prefactor(tracer):
            return (
                1.0
                + getattr(tracer, "prefact_toggle", 0) * (shear_prefactor - 1.0)
                + getattr(tracer, "gw_prefact_toggle", 0) * (gw_wl_prefactor - 1.0)
            )

        return tracer_prefactor(self.tracer1) * tracer_prefactor(self.tracer2)

    def _compute_cl_generalized(self, ells, ks, contributions1, contributions2):
        """Cl via the per-contribution-pair engine (`spectrum_engine.py`).

        Reached only when some contribution declares extra `SpectrumRequest`s
        (e.g. `TATTContribution`). Sums `Cl_integration(W1, W2, Pkl_pair, ...)`
        over every `(c1, c2)` in the Cartesian product of both tracers'
        contributions, each pair using its own effective P(k,z)
        (`spectrum_engine.get_effective_pk`, falling back to the pair's base
        spectrum when a pair has nothing special to say) - the same
        physics separation `toy_cloelib.engine.compute_angular_power_
        spectrum` uses, reusing cloelib's own existing jitted Limber
        kernels (`Pkl_interp_vmap`, `Cl_integration`) unchanged for each
        pair's integral. A pair whose amplitudes vary per tomographic bin
        (e.g. `NonLinearGalaxyBiasContribution`, `TATTMContribution`)
        instead declares `get_pk_terms` - several additive `(kernel1,
        kernel2, pk)` triples rather than one shared pair (see
        `spectrum_engine.PkTerm`'s docstring); checked first, per `(c1, c2)`,
        before falling back to `get_effective_pk`.

        The base spectrum of a pair follows from the fields the two
        contributions trace (`SpectraBank.base`). A single `SpectraBank`
        serves every pair, so `P_mm`, `P_cb` and the derived spectra are
        each computed once; effective spectra (e.g. TATT's GI term against a
        cb galaxy-bias term) pick the base of their own pair from it.

        Does not support RSD (`PositionsTracer(..., include_rsd=True)`)
        paired with a generalized-engine-requiring contribution - that
        combination isn't exercised by TATT or TATT-M (both reach this
        method) and is left as a documented gap rather than guessed at.
        """
        if (
            isinstance(self.tracer1, PositionsTracer)
            and getattr(self.tracer1, "include_rsd", False)
        ) or (
            isinstance(self.tracer2, PositionsTracer)
            and getattr(self.tracer2, "include_rsd", False)
        ):
            raise NotImplementedError(
                "The generalized Cl engine (contributions declaring extra "
                "SpectrumRequests, e.g. TATTContribution/TATTMContribution) "
                "does not support PositionsTracer(include_rsd=True) yet."
            )

        zs_calc = self.tracer1.z
        dz = self.tracer1.z[1] - self.tracer1.z[0]
        H = self.tracer1.perturbations.background.hubble_parameter(
            zs_calc, units="km/s/Mpc"
        )
        background = self.tracer1.perturbations.background
        chi = background.comoving_distance(zs_calc)
        Ok, H0 = background.Omega_k0, background.H0
        curved = not is_flat(Ok)
        f_K = transverse_distance(chi, Ok, H0)
        K = curvature(Ok, H0)
        chi2 = f_K**2
        response = potential_response(ells, f_K, K) if curved else None

        def pair_response(c1, c2):
            if not curved:
                return None
            n_potential = traces_potential(c1) + traces_potential(c2)
            return response**n_potential if n_potential else None

        # Redshift quadrature of the Limber integral: no alternating Simpson weights, so
        # the result does not depend on the parity of the number of redshift nodes
        # (see `simpsons_weights_avg`).
        weights = simpsons_weights_avg(len(H))

        pert_zs = self.tracer1.perturbations.z
        bank = SpectraBank.from_perturbations(self.tracer1.perturbations, ks, pert_zs)
        if curved:
            k_lz = limber_wavenumber(ells, f_K, K)
        else:
            k_lz = np.expand_dims((ells + 0.5), 1) / f_K
        limber_pk = self._limber_base_spectra(bank, k_lz, zs_calc)

        # Every pairing is reduced to `PkTerm`s (a plain `get_effective_pk`
        # pairing is one term), then all terms are integrated in a single
        # batched einsum. Kernels and signed-Pk interpolations are computed
        # once per object (keyed by `id`, holding a reference so the id can't
        # be reused): a contribution appears in many pairings, and memoized
        # `SpectraBank` grids (e.g. TATT-M's one-loop terms) are shared
        # between pairings. All distinct signed grids are interpolated in one
        # batched call.
        kernel_cache = {}
        signed_index = {}
        signed_pks = []

        def kernel(contribution):
            key = id(contribution)
            if key not in kernel_cache:
                kernel_cache[key] = (contribution, contribution.compute_kernel(zs_calc))
            return kernel_cache[key][1]

        def signed_slot(pk):
            # Effective spectra (e.g. TATT's GI/II terms) are generically
            # signed - see `Pkl_interp_signed`'s docstring - so they can't go
            # through the log-log `Pkl_interp` the always-positive base
            # spectra use.
            key = id(pk)
            if key not in signed_index:
                signed_index[key] = len(signed_pks)
                signed_pks.append(pk)
            return signed_index[key]

        W1_terms, W2_terms, Pkl_terms, resp_terms = [], [], [], []

        for c1 in contributions1:
            for c2 in contributions2:
                pair_resp = pair_response(c1, c2)
                terms = get_pk_terms(c1, c2, zs_calc, bank)
                if terms is None:
                    terms = (PkTerm(None, None, get_effective_pk(c1, c2, bank)),)
                for t in terms:
                    W1_terms.append(kernel(c1) if t.kernel1 is None else t.kernel1)
                    W2_terms.append(kernel(c2) if t.kernel2 is None else t.kernel2)
                    if t.pk is None:
                        Pkl_terms.append(
                            limber_pk(contribution_field(c1), contribution_field(c2))
                        )
                    else:
                        Pkl_terms.append(signed_slot(t.pk))
                    resp_terms.append(pair_resp)

        if signed_pks:
            signed_Pkl = Pkl_interp_signed_vmap_terms(
                k_lz, zs_calc, ks, pert_zs, np.stack([pk.T for pk in signed_pks])
            )
            Pkl_terms = [signed_Pkl[p] if isinstance(p, int) else p for p in Pkl_terms]

        Pkl_terms = [
            Pkl if resp is None else Pkl * resp
            for Pkl, resp in zip(Pkl_terms, resp_terms)
        ]

        C_ell_calc = Cl_integration_batched(
            np.stack(W1_terms),
            np.stack(W2_terms),
            np.stack(Pkl_terms),
            H,
            chi2,
            weights,
        )

        C_ell_calc = C_ell_calc * c_0 * dz

        prefactor_cell = self._angular_prefactor(ells)
        C_ell_calc = C_ell_calc * prefactor_cell[:, None, None]

        return self._apply_multiplicative_bias(C_ell_calc)

    def _apply_multiplicative_bias(self, C_ell):
        """Multiplicative shear calibration of a Cl built from raw kernels.

        The legacy path applies `1 + m_bias` inside `ShearTracer.get_window`
        before the Limber integral (PR #569 review); the generalized and the
        beyond-Limber paths integrate each Contribution's raw
        `compute_kernel` directly, bypassing `get_window` (and its m_bias
        factor) entirely. `1 + m_bias` is a per-bin, z/k-independent
        scalar, so it factors cleanly out of the (bilinear) integral onto
        the final per-bin-pair Cl tensor - applied here instead, once,
        rather than inside every Contribution. `PositionsTracer`/
        `CMBLensingTracer` have no `m_bias` of their own -
        `getattr(..., "m_bias", zeros)` leaves those sides unscaled.

        Parameters:
            C_ell (jax.numpy.ndarray): shape `(n_ell, n_bins1, n_bins2)`.

        Returns:
            (jax.numpy.ndarray): `C_ell * (1 + m1_i) * (1 + m2_j)`.
        """
        n_bin1, n_bin2 = C_ell.shape[1:]
        m1 = 1.0 + np.asarray(getattr(self.tracer1, "m_bias", np.zeros(n_bin1)))
        m2 = 1.0 + np.asarray(getattr(self.tracer2, "m_bias", np.zeros(n_bin2)))
        return C_ell * m1[None, :, None] * m2[None, None, :]

    def _nonlimber_cl(self, bank, cache=None):
        """Linear beyond-Limber Cl of the two tracers, on the T-tilde nodes.

        `beyond_limber.nonlimber_cl` of the beyond-Limber contributions of
        the two tracers (`nonlimber_contributions`: with RSD for a
        `PositionsTracer(include_rsd=True)`, as the Limber window), with the kernels on `tracer1.z` (the grid of the Limber windows) and
        the multiplicative shear bias applied (`_apply_multiplicative_bias`):
        the beyond-Limber counterpart of `_limber_linear_cl`, with the same
        calibration.

        Parameters:
            bank (SpectraBank): linear bank with `t_tildes` (`_linear_bank`).

        Returns:
            (jax.numpy.ndarray): Cl at `bank.t_tildes.grid.ells`, shape
            `(n_ell, n_bins1, n_bins2)`.
        """
        C_ell = nonlimber_cl(
            nonlimber_contributions(self.tracer1),
            nonlimber_contributions(self.tracer2),
            self.tracer1.z,
            bank,
            raw_kernel=None if cache is None else cache.kernel,
        )
        return self._apply_multiplicative_bias(C_ell)

    def _nonlimber_correction(self, ells, ks, bank, ell_max, cache=None):
        """Beyond-Limber correction to the Limber Cl, at `ells`.

        `Delta C = C_nonLimber^lin - C_Limber^lin`, both linear and with the
        same windows and calibration: `_nonlimber_cl` on the T-tilde nodes,
        interpolated to `ells` (`beyond_limber.interpolate_from_nodes`),
        minus `_limber_linear_cl` at `ells`. Zero above `ell_max` and below
        the first node. Interpolating the beyond-Limber Cl, not Delta C,
        keeps the Limber approximation of RSD (poor at low ell) out of the
        interpolated quantity; on the nodes the two coincide.

        Parameters:
            ells (jax.numpy.ndarray): Multipoles of the Cl.
            ks (jax.numpy.ndarray): Wavenumber grid of the spectra.
            bank (SpectraBank): linear bank with `t_tildes` (`_linear_bank`).
            ell_max (float): largest multipole the correction is applied at.

        Returns:
            (jax.numpy.ndarray): shape `(len(ells), n_bins1, n_bins2)`.
        """
        nodes = bank.t_tildes.grid.ells
        ells = np.asarray(ells)
        beyond = interpolate_from_nodes(
            self._nonlimber_cl(bank, cache), nodes, ells, ell_max
        )
        # The linear Limber Cl only where the correction applies; elsewhere
        # it is evaluated at a valid multipole and masked, so that it cannot
        # spoil the values or the gradients (e.g. at ell = 0).
        inside = nodes_range_mask(ells, nodes, ell_max)
        clipped = np.clip(ells, float(_numpy.asarray(nodes)[0]), ell_max)
        limber = self._limber_linear_cl(clipped, ks, bank, cache)
        return beyond - np.where(inside[:, None, None], limber, 0.0)

    def _package_cl(self, C_ell_calc, ells) -> dict:
        """Slice/reshape `C_ell_calc` into the cosmolib-format output dict.

        Shared, untouched packaging logic - identical regardless of which
        computation produced `C_ell_calc`.
        """
        n_bin1 = self.tracer1.n_z_bins
        n_bin2 = self.tracer2.n_z_bins
        C_ell_out = {}

        # Prepare dictionary with tuples as keys for the output
        # This is to match the expected output format of the mixing matrices
        # in the cosmolib format

        # Keep in mind that the output is a dictionary with keys
        # like ('POS', 'POS', i, j) or ('SHE', 'SHE', i, j) where i and j
        # are the bin indices.

        # SHE - SHE returns an array of shape (2, 2, len(ells))
        # Why? Because it expects B-modes. Currently, the B-modes are not implemented,
        # so the second, third and fourth dimensions are filled with zeros.
        # POS - SHE returns an array of shape (2, len(ells))
        # Why? Because it expects the cross-correlation between positions and shear.
        # so the second dimension is filled with zeros.
        # POS - POS returns an array of shape (len(ells))
        # CMBL - SHE returns an array of shape (2, len(ells))
        # Why? Because it expects the cross-correlation between CMB lensing and shear.
        # so the second dimension is filled with zeros.
        # CMBL - POS returns an array of shape (len(ells))
        # CMBL - CMBL returns an array of shape (len(ells))

        def pos_pos_rule(C, i, j):
            return {("POS", "POS", i, j): C[:, i - 1, j - 1]}

        def pos_she_rule(C, i, j):
            block = C[:, i - 1, j - 1]
            return {("POS", "SHE", i, j): np.stack([block, np.zeros_like(block)])}

        def she_she_rule(C, i, j):
            block = C[:, i - 1, j - 1]
            arr = np.zeros((2, 2, block.shape[0]), dtype=block.dtype)
            arr = arr.at[0, 0, :].set(block)
            return {("SHE", "SHE", i, j): arr}

        def cmbl_cmbl_rule(C, i, j):
            return {("CMBL", "CMBL", i, j): C[:, i - 1, j - 1]}

        def cmbl_pos_rule(C, i, j):
            return {("CMBL", "POS", i, j): C[:, i - 1, j - 1]}

        def cmbl_she_rule(C, i, j):
            block = C[:, i - 1, j - 1]
            return {("CMBL", "SHE", i, j): np.stack([block, np.zeros_like(block)])}

        def gwnc_gwnc_rule(C, i, j):
            return {("GWNC", "GWNC", i, j): C[:, i - 1, j - 1]}

        def gwwl_gwwl_rule(C, i, j):
            return {("GWWL", "GWWL", i, j): C[:, i - 1, j - 1]}

        def gwnc_gwwl_rule(C, i, j):
            return {("GWNC", "GWWL", i, j): C[:, i - 1, j - 1]}

        def pos_gwnc_rule(C, i, j):
            return {("POS", "GWNC", i, j): C[:, i - 1, j - 1]}

        def pos_gwwl_rule(C, i, j):
            return {("POS", "GWWL", i, j): C[:, i - 1, j - 1]}

        def she_gwnc_rule(C, i, j):
            block = C[:, i - 1, j - 1]
            return {("SHE", "GWNC", i, j): np.stack([block, np.zeros_like(block)])}

        def she_gwwl_rule(C, i, j):
            block = C[:, i - 1, j - 1]
            return {("SHE", "GWWL", i, j): np.stack([block, np.zeros_like(block)])}

        tracer_rules = {
            (PositionsTracer, PositionsTracer): pos_pos_rule,
            (PositionsTracer, ShearTracer): pos_she_rule,
            (ShearTracer, ShearTracer): she_she_rule,
            (CMBLensingTracer, PositionsTracer): cmbl_pos_rule,
            (CMBLensingTracer, ShearTracer): cmbl_she_rule,
            (CMBLensingTracer, CMBLensingTracer): cmbl_cmbl_rule,
            (GWNumberCountsTracer, GWNumberCountsTracer): gwnc_gwnc_rule,
            (GWWeakLensingTracer, GWWeakLensingTracer): gwwl_gwwl_rule,
            (GWNumberCountsTracer, GWWeakLensingTracer): gwnc_gwwl_rule,
            (PositionsTracer, GWNumberCountsTracer): pos_gwnc_rule,
            (PositionsTracer, GWWeakLensingTracer): pos_gwwl_rule,
            (ShearTracer, GWNumberCountsTracer): she_gwnc_rule,
            (ShearTracer, GWWeakLensingTracer): she_gwwl_rule,
        }

        # Normalize the key so (A, B) and (B, A) are both supported. Keep
        # track of the reversal because C_ell_calc retains the input tracer
        # order on its two tomographic-bin axes.
        key = (type(self.tracer1), type(self.tracer2))
        key_was_reversed = False
        if key not in tracer_rules and key[::-1] in tracer_rules:
            key = key[::-1]
            key_was_reversed = True

        rule_fn = tracer_rules.get(key)

        # ADDED FOR WEYL PROJECT: accept subclasses by scanning with isinstance,
        # restricting the Weyl tracers to the pairs they are built for
        if rule_fn is None:
            _check_weyl_pair(self.tracer1, self.tracer2)
            for (A, B), fn in tracer_rules.items():
                if isinstance(self.tracer1, A) and isinstance(self.tracer2, B):
                    rule_fn = fn
                    break
                if isinstance(self.tracer1, B) and isinstance(self.tracer2, A):
                    rule_fn = fn
                    key_was_reversed = True
                    break

        if rule_fn is None:
            raise ValueError(
                f"No rule defined for tracers {type(self.tracer1)}, {type(self.tracer2)}"
            )

        if key_was_reversed:
            C_ell_for_rule = np.swapaxes(C_ell_calc, 1, 2)
            n_rule_bin1, n_rule_bin2 = n_bin2, n_bin1
        else:
            C_ell_for_rule = C_ell_calc
            n_rule_bin1, n_rule_bin2 = n_bin1, n_bin2

        # Same-observable spectra are symmetric in their tomographic bins and
        # retain the established upper-triangle output. Cross-observable
        # spectra use the full Cartesian product; each rule emits one key in
        # canonical tracer order.
        symmetric_output = key[0] is key[1]
        C_ell_out = {
            k: v
            for i in range(1, n_rule_bin1 + 1)
            for j in range(i if symmetric_output else 1, n_rule_bin2 + 1)
            for k, v in rule_fn(C_ell_for_rule, i, j).items()
        }

        # Use dictionary comprehension for cosmolib_Cls creation
        return {
            key: AngularPowerSpectrum(
                array=array,
                axis=None,
                lower=None,
                upper=None,
                ell=ells,
                software=self._software_tag(self.get_Cl),
            )
            for key, array in C_ell_out.items()
        }

    def get_pseudo_Cl(self, nl, ks, mixing_matrix) -> dict:
        """
        Compute the pseudo angular power spectrum Cl convolved with the mixing matrices.

        Parameters:
        - nl (jax.numpy.ndarray): Noise power spectrum (not used yet).
        - ks (jax.numpy.ndarray): Wavenumber grid of the matter power spectrum.
        - mixing_matrix (dict): Mixing matrices in the euclidlib internal format.

        Returns:
        - dict: Pseudo angular power spectrum Cl for the multipoles specified by the mixing matrix.
        """
        # Determine ellmax from mixing_matrix based on tracer types
        tracer_types = (type(self.tracer1), type(self.tracer2))
        tracer_keys = {
            (PositionsTracer, PositionsTracer): ("POS", "POS"),
            (PositionsTracer, ShearTracer): ("POS", "SHE"),
            (ShearTracer, PositionsTracer): ("POS", "SHE"),
            (ShearTracer, ShearTracer): ("SHE", "SHE"),
            (CMBLensingTracer, PositionsTracer): ("CMBL", "POS"),
            (PositionsTracer, CMBLensingTracer): ("CMBL", "POS"),
            (CMBLensingTracer, ShearTracer): ("CMBL", "SHE"),
            (ShearTracer, CMBLensingTracer): ("CMBL", "SHE"),
            (CMBLensingTracer, CMBLensingTracer): ("CMBL", "CMBL"),
        }

        # ADDED FOR WEYL PROJECT: accept subclasses by scanning with isinstance
        if tracer_types not in tracer_keys:
            for (A, B), fn in tracer_keys.items():
                if isinstance(self.tracer1, A) and isinstance(self.tracer2, B):
                    tracer_types = (A, B)
                    break

        if tracer_types not in tracer_keys:
            raise ValueError("Unsupported tracer pair for mixing matrix.")

        key_type = tracer_keys[tracer_types]
        ellmax = mixing_matrix[key_type + (1, 1)].shape[
            -1
        ]  # mixing matrices will be computed for higher \ell than .upper
        ell = np.arange(0, ellmax)
        # Compute Cls up to ellmax
        C_ell_calc = self.get_Cl(ell, nl, ks)
        n_bin = self.tracer1.n_z_bins
        C_ell_out = {}

        # Main logic for each tracer combination
        if tracer_types == (PositionsTracer, PositionsTracer):
            for i in range(1, n_bin + 1):
                for j in range(i, n_bin + 1):
                    key = ("POS", "POS", i, j)
                    C_ell_out[key] = mixing_matrix[key].array @ C_ell_calc[key].array

        elif tracer_types in [
            (PositionsTracer, ShearTracer),
            (ShearTracer, PositionsTracer),
        ]:
            # Cross-correlation: every (POS bin, SHE bin) pair, and the two
            # tracers can have a different number of bins.
            if tracer_types[0] is PositionsTracer:
                n_pos, n_she = self.tracer1.n_z_bins, self.tracer2.n_z_bins
            else:
                n_pos, n_she = self.tracer2.n_z_bins, self.tracer1.n_z_bins
            for i in range(1, n_pos + 1):
                for j in range(1, n_she + 1):
                    key = ("POS", "SHE", i, j)
                    # The same mixing matrix acts on the E and the B part.
                    C_ell_out[key] = np.stack(
                        [
                            mixing_matrix[key].array @ C_ell_calc[key].array[0],
                            mixing_matrix[key].array @ C_ell_calc[key].array[1],
                        ]
                    )

        elif tracer_types == (ShearTracer, ShearTracer):
            for i in range(1, n_bin + 1):
                for j in range(i, n_bin + 1):
                    key = ("SHE", "SHE", i, j)
                    arr = np.zeros((2, 2, mixing_matrix[key].ell.shape[0]))
                    arr = arr.at[0, 0, :].set(
                        mixing_matrix[key].array[0] @ C_ell_calc[key].array[0, 0]
                        + mixing_matrix[key].array[1] @ C_ell_calc[key].array[1, 1]
                    )

                    arr = arr.at[0, 1, :].set(
                        mixing_matrix[key].array[2] @ C_ell_calc[key].array[0, 1]
                    )

                    arr = arr.at[1, 0, :].set(
                        mixing_matrix[key].array[2] @ C_ell_calc[key].array[1, 0]
                    )

                    arr = arr.at[1, 1, :].set(
                        mixing_matrix[key].array[0] @ C_ell_calc[key].array[1, 1]
                        + mixing_matrix[key].array[1] @ C_ell_calc[key].array[0, 0]
                    )

                    C_ell_out[key] = arr
        elif tracer_types in [
            (CMBLensingTracer, PositionsTracer),
            (PositionsTracer, CMBLensingTracer),
        ]:
            n_bin = max(self.tracer1.n_z_bins, self.tracer2.n_z_bins)
            for i in range(1, n_bin + 1):
                key = ("CMBL", "POS", 1, i)
                C_ell_out[key] = mixing_matrix[key].array @ C_ell_calc[key].array

        elif tracer_types in [
            (CMBLensingTracer, ShearTracer),
            (ShearTracer, CMBLensingTracer),
        ]:
            n_bin = max(self.tracer1.n_z_bins, self.tracer2.n_z_bins)
            for i in range(1, n_bin + 1):
                key = ("CMBL", "SHE", 1, i)
                C_ell_out[key] = np.stack(
                    [
                        mixing_matrix[key].array @ C_ell_calc[key].array[0],
                        mixing_matrix[key].array @ C_ell_calc[key].array[1],
                    ]
                )

        elif tracer_types == (CMBLensingTracer, CMBLensingTracer):
            key = ("CMBL", "CMBL", 1, 1)
            C_ell_out[key] = mixing_matrix[key].array @ C_ell_calc[key].array

        # Wrap results in Map objects
        return {
            key: AngularPowerSpectrum(
                array=array,
                axis=None,
                lower=mixing_matrix[key].lower,
                upper=mixing_matrix[key].upper,
                ell=mixing_matrix[key].ell,
                software=self._software_tag(self.get_pseudo_Cl),
            )
            for key, array in C_ell_out.items()
        }

    def get_cosebis(self, ells, nl, ks, w_ell, ns, ells_interpolation=None):
        """Compute EE and BB COSEBIs from angular power spectra.

        Delegates to the module-level :func:`get_cosebis_from_cl`. See that
        function for full parameter documentation. If `ells_interpolation` is
        given, the C_ell are computed there and interpolated onto `ells`.
        """
        if ells_interpolation is None:
            cells = self.get_Cl(ells, nl, ks)
        else:
            _check_ell_coverage(ells_interpolation, ells)
            cells = self.get_Cl(ells_interpolation, nl, ks)

        return get_cosebis_from_cl(
            cells,
            ells,
            w_ell,
            ns,
            software=self._software_tag(self.get_cosebis),
        )
