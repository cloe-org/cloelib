"""Nonlinear perturbations from the EuclidEmulator family: EuclidEmulator2 and EuclidEmulator3.

## Design

**``EENonLinearPerturbations``** -- the nonlinear boost of a EuclidEmulator applied
on top of *any* linear perturbations. The emulator (EE2 or EE3) is
selected through the key ``emulator``:

* ``"EE2"`` (default): EuclidEmulator2. It emulates the total matter
  spectrum boost, ``P_mm^NL = B * P_mm^L``; the cold spectrum keeps the massive
  neutrinos linear, ``P_cb^NL = P_cb^L + (B - 1) P_mm^L / f_cb^2``, hence
  ``cb_cross_prescription = CB_CROSS_LINEAR_NU``. The deprecated
  ``EE2_cosmology.EE2NonLinearPerturbations`` is this emulator with every
  requested redshift emulated (``delta_ln_z=0``).
* ``"EE3"``: EuclidEmulator3. It emulates the cold matter spectrum boost,
  ``P_cb^NL = B * P_cb^L``, over the emulated range the package reports
  (``emu.z_max``, ``emu.k``: ``0 <= z <= 6``, ``0.01 <= k <= 12.4 h/Mpc``);
  the total spectrum follows from the linear-neutrino response EE3 itself uses,
  ``sqrt(P_mm^NL) = (1 - f_nu) sqrt(P_cb^NL) + f_nu sqrt(P_nu^L)``, so the
  cb x matter cross spectrum is exactly ``sqrt(P_cb P_mm)``, hence
  ``cb_cross_prescription = CB_CROSS_CORRELATED``. A calibrated error of the
  boost is available through ``boost_error``.

Common to both:

* the cosmology mapping, the flat-geometry and ``N_eff = 3.044`` checks, and
  the total neutrino mass (both emulators assume three degenerate species);
* the boost is emulated once per cosmology for all its redshifts and extended
  outside the emulated ranges with power laws in ``k`` and ``1 + z``
  (``cloelib.utils.extrapolator.extend_spectra``);
* ``delta_ln_z`` (default ``DEFAULT_DELTA_LN_Z = 0.036``): the
  boost is emulated at redshifts uniform in ``ln(1 + z)`` over the requested
  range, at most ``delta_ln_z`` apart (at least 4 of them), with cubic interpolation in z of
  ``ln B``. ``delta_ln_z=None`` or ``0`` emulates every requested redshift
  instead. The spacing sets the interpolation accuracy, the computational time grows linearly with
  the number of requested redshifts.
* the output ``k`` grid, the growth and ``sigma8`` come from the linear
  perturbations.

## Internal EuclidEmulator3 emulators

EuclidEmulator3 also ships its own linear (CAMB), growth and HMcode-2020 emulators. They
are available as ``EE3LinearPerturbations`` and ``EE3HMcodePerturbations``.

## What cloelib takes from euclidemulator3

* ``EENonLinearPerturbations``: ``emu.sim.lin_boost(pars, z, k=...)``, the
  ratio ``P_cb^NL / P_cb^L`` from the parameters alone, at any k inside ``emu.k``
  (how EE3 builds it internally, i.e. its linear and HMcode-type denominators,
  does not enter cloelib); ``emu.sim.lin_boost_err``; ``emu.k``; ``emu.z_max``;
  ``neutrino_fraction``, ``neutrino_linear_from_total``, ``total_matter_response``.
* ``EE3LinearPerturbations`` / ``EE3HMcodePerturbations``: ``emu.lin.k``,
  ``emu.lin.pk``, ``emu.lin.growth`` and ``emu.lin.sigma8`` (every array on
  ``emu.lin.k``), ``emu.hmc.k``, ``emu.hmc.boost`` (HMcode-2020), and the highest
  redshift of these networks (``emu.lin.z_max`` if the package has it, else
  ``euclidemulator3.theory.Z_MAX_THEORY``).

The k table of the EE3 boost has a fixed density (``EE3_BOOST_K_PER_DECADE``)
inside ``emu.k``, independent of the package's internal grids.

## Notes

- ``euclidemu2`` and ``euclidemulator3`` are both optional: each is imported the
  first time its emulator is used.
- Cosmologies outside the emulator prior raise a ``ValueError``.
- The EuclidEmulator3 data are downloaded on first use (``python -m
  euclidemulator3._download``). On machines without network access prefetch them
  and/or point ``EE3_DATA_DIR`` at a local copy.
"""

# cloelib imports
from cloelib.cosmology.cosmology import (
    CB_CROSS_CORRELATED,
    CB_CROSS_LINEAR_NU,
    Background,
    Perturbations,
    WithWavenumberGrid,
)
from cloelib.utils.extrapolator import extend_spectra

from scipy import interpolate

# General imports
import functools
import numpy as np
from typing import Literal, Optional, Protocol, Sequence, runtime_checkable

#: The EuclidEmulators ``EENonLinearPerturbations`` can use.
EMULATORS = ("EE2", "EE3")
#: The emulator used when none is chosen.
DEFAULT_EMULATOR = "EE2"  # EE3 once euclidemulator3 is on PyPI
#: Default largest spacing in ln(1 + z) between the redshifts at which the spectra
#: and boosts are emulated (then interpolated with a cubic spline in z):
#: equivalent to 40 redshifts over 0 <= z <= 3. Accurate to ~2e-5 compared to
#: direct evaluations of 200 redshifts. See docs/code_structure/perturbations.md.
DEFAULT_DELTA_LN_Z = 0.036
#: Most redshifts euclidemu2 accepts in one call (it fails above 101).
EE2_MAX_Z_PER_CALL = 100
#: Density (points per decade) of the k table on which the EuclidEmulator3 boost
#: is tabulated and then interpolated linearly in ln k. With 1000 the table
#: reproduces the boost evaluated directly at any k to ~1e-5 through the BAO
EE3_BOOST_K_PER_DECADE = 1000


@functools.cache
def _ee2():
    """The EuclidEmulator2 emulator, created on first use."""
    try:
        import euclidemu2
    except ImportError as err:
        raise ImportError(
            "EuclidEmulator2 could not be imported: install the `euclidemu2` "
            "extra of cloelib."
        ) from err
    return euclidemu2.PyEuclidEmulator()


@functools.cache
def _ee3():
    """The EuclidEmulator3 emulator, created on first use."""
    try:
        from euclidemulator3 import EuclidEmulator3
    except ImportError as err:
        raise ImportError(
            "EuclidEmulator3 could not be imported: install `euclidemulator3` "
            "(see the installation instructions)."
        ) from err
    return EuclidEmulator3()


def _ee3_theory_z_max(emu) -> float:
    """Highest redshift of the EuclidEmulator3 linear, growth and HMcode networks,
    as the package reports it: ``emu.lin.z_max`` where available, else
    ``euclidemulator3.theory.Z_MAX_THEORY``."""
    z_max = getattr(emu.lin, "z_max", None)
    if z_max is None:
        from euclidemulator3.theory import Z_MAX_THEORY as z_max
    return float(z_max)


@runtime_checkable
class LinearPerturbationsWithK(Perturbations, WithWavenumberGrid, Protocol):
    """A `Perturbations` implementation that also exposes its `.k` grid.

    The nonlinear classes need both the full `Perturbations` interface (to call
    `matter_power_spectrum`/`growth_factor`/etc. on their `linearperturbations`)
    and the wavenumber grid that instance was built on, which `Perturbations`
    deliberately omits.
    """


# --- Common functions ---------------------------------------------------------


def _total_neutrino_mass(background: Background) -> float:
    """Total neutrino mass in eV, the only neutrino input of the EuclidEmulators.

    Both are trained on three degenerate massive species with N_eff = 3.044, so the
    background must use the same number of relativistic species.
    """
    if not np.isclose(background.N_eff, 3.044, rtol=1e-3):
        raise ValueError(
            "The EuclidEmulators only support N_eff=3.044 (three degenerate "
            f"massive neutrinos). Found N_eff={background.N_eff}. Ensure that "
            "N_eff=3.044 in the Background class."
        )
    if isinstance(background.mnu, (Sequence, np.ndarray)):
        return float(np.sum(np.asarray(background.mnu)))
    return float(background.mnu)


def _ee3_neutrino_fraction(params: dict) -> float:
    """``f_nu`` in EuclidEmulator3's own convention (``Omega_nu h^2 = sum m_nu / 93.14 eV``)."""
    from euclidemulator3 import neutrino_fraction

    return float(
        neutrino_fraction(
            params["Omega_cdm"],
            params["Omega_baryon"],
            params["neutrino_mass"],
            params["hubble"],
        )
    )


def _ee2_params(background: Background) -> dict:
    """EuclidEmulator2 input parameters from a cloelib background."""
    return {
        "Omega_b": background.Omega_b0,
        "Omega_m": background.Omega_m(0),
        "h": background.H0 / 100,
        "A_s": background.As,
        "n_s": background.ns,
        "m_ncdm": _total_neutrino_mass(background),
        "w0_fld": background.w0,
        "wa_fld": background.wa,
    }


def _ee3_params(background: Background) -> dict:
    """EuclidEmulator3 input parameters (density convention) from a cloelib background."""
    return {
        "Omega_cdm": background.Omega_cdm0,
        "Omega_baryon": background.Omega_b0,
        "A_s": background.As,
        "ns": background.ns,
        "hubble": background.H0 / 100.0,
        "neutrino_mass": _total_neutrino_mass(background),
        "w0": background.w0,
        "wa": background.wa,
    }


def _emulated_redshifts(redshifts: np.ndarray, z_max: float) -> np.ndarray:
    """Sorted unique redshifts inside the emulated range [0, z_max]."""
    z = np.unique(np.asarray(redshifts, dtype=float))
    z = z[(z >= 0.0) & (z <= z_max)]
    if z.size == 0:
        raise ValueError(f"No redshift inside the emulated range [0, {z_max:g}].")
    return z


def _z_nodes(
    redshifts: np.ndarray, z_max: float, delta_ln_z: Optional[float]
) -> np.ndarray:
    """Redshifts at which a quantity is emulated.

    Uniform in ``ln(1 + z)`` over the requested redshifts inside ``[0, z_max]``
    (endpoints exact), at most ``delta_ln_z`` apart and at least 4 of them; every
    requested redshift if ``delta_ln_z`` is None or 0, or if there are no more of
    them than nodes.
    """
    if delta_ln_z is not None and delta_ln_z < 0:
        raise ValueError(
            "delta_ln_z must be >= 0 (None or 0: every requested redshift)."
        )
    z = _emulated_redshifts(redshifts, z_max)
    if not delta_ln_z or z.size < 4:
        return z
    span = np.log1p(z[-1]) - np.log1p(z[0])
    # 1e-9: a span that is a whole number of spacings up to rounding does not
    # get one more node.
    n_nodes = max(4, int(np.ceil(span / delta_ln_z - 1e-9)) + 1)
    if z.size <= n_nodes:
        return z
    nodes = np.expm1(np.linspace(np.log1p(z[0]), np.log1p(z[-1]), n_nodes))
    # Preserve the exact redshift endpoints to avoid round-off errors in
    # expm1(log1p(z)), which could introduce nearly coincident spline knots
    # during extrapolation.
    nodes[0], nodes[-1] = z[0], z[-1]
    return nodes


def _spline_z_lnk(
    z, k, values, log: bool = True, cubic_z: bool = True, cubic_k: bool = False
):
    """Interpolator ``f(zs, ln_ks) -> (len(zs), len(ln_ks))`` of a table ``values``
    (n_z, n_k) given on (z, k): of ``ln(values)`` if ``log`` (the caller takes the
    exponential), of ``values`` otherwise.

    In z: cubic with 4 or more redshifts if ``cubic_z`` (quadratic with 3, linear
    with 2), else linear. A single redshift admits no spline in z: the table is
    then interpolated in ln k only, and the interpolator is defined at that
    redshift only (a ``ValueError`` elsewhere). In ``ln k``: linear, or cubic if
    ``cubic_k`` (for tables that carry the baryon acoustic oscillations, which
    straight segments would cut).
    """
    z = np.atleast_1d(z)
    lnk = np.log(k)
    table = np.atleast_2d(np.log(values) if log else values)
    ky = 3 if cubic_k else 1
    if z.size > 1:
        kx = min(3 if cubic_z else 1, z.size - 1)
        return interpolate.RectBivariateSpline(z, lnk, table, kx=kx, ky=ky)
    z0 = float(z[0])
    row = interpolate.make_interp_spline(lnk, table[0], k=ky)

    def at_z0(zs, ln_ks) -> np.ndarray:
        zs = np.atleast_1d(zs)
        if not np.allclose(zs, z0, rtol=0.0, atol=1e-10):
            raise ValueError(
                f"Built for the single redshift z = {z0:g}, not evaluable at "
                f"z = {zs}: give at least two redshifts to interpolate in z."
            )
        return np.tile(row(np.atleast_1d(ln_ks)), (zs.size, 1))

    return at_z0


def _ee3_fine_k(emu, per_decade: int = EE3_BOOST_K_PER_DECADE) -> np.ndarray:
    """k [h/Mpc] at which the EE3 boost is tabulated: the package's native boost
    grid (``emu.k``) plus ``per_decade`` points per decade uniform in ln k over the
    same range (about 3300 points for 1000 per decade). Improves interpolation at BAO
    scales, performed linearly in ln k (a cubic spline would ring at the native nodes).
    """
    k_model = np.asarray(emu.k, dtype=float)
    n_k = int(np.ceil(per_decade * np.log10(k_model[-1] / k_model[0]))) + 1
    ln_model = np.log(k_model)
    fine = np.geomspace(k_model[0], k_model[-1], n_k)
    ln_fine = np.log(fine)
    # Drop the fine points that fall on a native node up to rounding: np.unique would keep both,
    # and the two equal ln k break the spline.
    i = np.clip(np.searchsorted(ln_model, ln_fine), 1, ln_model.size - 1)
    gap = np.minimum(np.abs(ln_fine - ln_model[i - 1]), np.abs(ln_fine - ln_model[i]))
    return np.sort(np.concatenate([k_model, fine[gap > 1e-9]]))


def _extend(k_1mpc, z_nodes, table, redshifts, ns):
    """Power-law extension of a boost tabulated on (z_nodes, k [1/Mpc]) to every
    requested redshift and to ``1e-4 <= k <= 500 /Mpc``."""
    return extend_spectra(
        k_1mpc,
        z_nodes,
        np.atleast_2d(table),
        flag_range=True,
        option_wavenumber="power_law",
        option_redshift="power_law",
        extrap_z=redshifts,
        option_cosmo="const",
        ns=ns,
    )


def _boost_interpolator(
    k_1mpc, z_nodes, table, redshifts, ns, log: bool, cubic_k: bool = False
):
    """Extend a boost tabulated on (z_nodes, k [1/Mpc]) and return
    ``(z_out, interpolator)``: of ln B, cubic in z, if ``log``; of B, linear in z
    and ln k, if not (the original EuclidEmulator2 scheme). With ``log``, linear in
    ln k, or cubic if ``cubic_k``. A single redshift: see `_spline_z_lnk`."""
    k_out, z_out, table_out = _extend(k_1mpc, z_nodes, table, redshifts, ns)
    if log:
        return z_out, _spline_z_lnk(z_out, k_out, table_out, cubic_k=cubic_k)
    return z_out, _spline_z_lnk(z_out, k_out, table_out, log=False, cubic_z=False)


def _interp_loglog_rows(x_src, rows, x_dst) -> np.ndarray:
    """Linear interpolation of ``log(rows)`` in ``log(x)``, row by row, vectorised.

    Constant (clamped) outside ``x_src``. ``rows`` (n, len(x_src)) -> (n, len(x_dst)).
    """
    lx_src = np.log(x_src)
    lx = np.clip(np.log(x_dst), lx_src[0], lx_src[-1])
    i = np.clip(np.searchsorted(lx_src, lx) - 1, 0, lx_src.size - 2)
    w = (lx - lx_src[i]) / (lx_src[i + 1] - lx_src[i])
    lr = np.log(rows)
    return np.exp(lr[:, i] * (1.0 - w) + lr[:, i + 1] * w)


# --- Nonlinear perturbations ----------------------------------------------------


class _BoostedPerturbations:
    """Common machinery of the nonlinear classes: a boost tabulated in (z, k),
    applied to linear perturbations, which also provide the output k grid, the
    growth and sigma8. Subclasses fill the table and declare their
    ``cb_cross_prescription``."""

    # Set by the subclasses.
    f_nu: float
    params_emu: dict
    z: np.ndarray
    _boost_k_range: tuple[float, float]
    _log_boost: bool

    def __init__(
        self,
        background: Background,
        linearperturbations: LinearPerturbationsWithK,
    ):
        assert background.Omega_k0 == 0, "Non flat geometries not supported"
        self.background = background
        self.linearperturbations = linearperturbations
        # Output k grid taken from the linear perturbations, whose sampling is
        # the one used later in the C_ell integrals.
        self.k = linearperturbations.k

    def _set_boost_table(
        self, k_hmpc, z_nodes, boost, redshifts, log: bool, cubic_k: bool = False
    ) -> None:
        """Set the boost interpolator from a table on (z_nodes, k [h/Mpc]), see
        `_boost_interpolator`."""
        k_1mpc = np.asarray(k_hmpc) * self.background.h
        self.z, self.boost_interp = _boost_interpolator(
            k_1mpc, z_nodes, boost, redshifts, self.background.ns, log, cubic_k
        )
        self._boost_k_range = (float(k_1mpc[0]), float(k_1mpc[-1]))
        self._log_boost = log

    @property
    def boost_k_range(self) -> tuple[float, float]:
        """Wavenumbers in 1/Mpc over which the boost is emulated (extrapolated outside)."""
        return self._boost_k_range

    def nonlinear_boost(self, zs, ks) -> np.ndarray:
        """Return the emulated boost B(z, k), shape (nz, nk); k in 1/Mpc."""
        table = self.boost_interp(np.atleast_1d(zs), np.log(np.atleast_1d(ks)))
        return np.exp(table) if self._log_boost else table

    def matter_power_spectrum_cb(self, zs, ks) -> np.ndarray:
        r"""Nonlinear cold (cdm + baryons) power spectrum, $B \, P_{cb}^L$.

        Args:
            zs (numpy.ndarray): Redshifts.
            ks (numpy.ndarray): Wavenumbers in 1/Mpc.

        Returns:
            np.ndarray: P_cb(z, k) in Mpc^3, shape (nz, nk).
        """
        return self.nonlinear_boost(
            zs, ks
        ) * self.linearperturbations.matter_power_spectrum_cb(zs, ks)

    def growth_factor(self, zs, ks) -> np.ndarray:
        """Total linear growth factor, from the linear perturbations."""
        return self.linearperturbations.growth_factor(zs, ks)

    def growth_rate(
        self, zs: Optional[np.ndarray] = None, ks: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Total linear growth rate, from the linear perturbations.

        Args:
            zs (Optional[np.ndarray]): Redshifts. Defaults to `self.z`.
            ks (Optional[np.ndarray]): Wavenumbers in 1/Mpc.

        Returns:
            np.ndarray: The linear growth rate.
        """
        return self.linearperturbations.growth_rate(self.z if zs is None else zs, ks)

    def sigma8_0(self) -> float:
        """Total-matter linear sigma8 at z = 0, from the linear perturbations."""
        return self.linearperturbations.sigma8_0()


class EENonLinearPerturbations(_BoostedPerturbations):
    """Nonlinear perturbations from a EuclidEmulator boost (EE2 by default, or EE3), compatible with the Perturbations protocol."""

    def __init__(
        self,
        background: Background,
        linearperturbations: LinearPerturbationsWithK,
        redshifts: np.ndarray,
        emulator: Literal["EE2", "EE3"] = DEFAULT_EMULATOR,
        delta_ln_z: Optional[float] = DEFAULT_DELTA_LN_Z,
    ):
        """Initialize the EENonLinearPerturbations instance.

        Args:
            background (Background): Background cosmology.
            linearperturbations (LinearPerturbationsWithK): Linear perturbations the
                boost is applied to.
            redshifts (np.ndarray): Redshifts the spectra are needed at. Those above
                the emulated range (the emulator's own z_max: 10 for EE2, ``emu.z_max``
                6 for EE3) are extrapolated with
                a power law in 1 + z.
            emulator (str): ``"EE2"`` (EuclidEmulator2, the default) or ``"EE3"``
                (EuclidEmulator3, the default once on PyPI).
            delta_ln_z (Optional[float]): Largest spacing in ln(1 + z) between the
                redshifts at which the boost is emulated (one call; uniform in
                ln(1 + z) over the requested range, at least 4 of them), with cubic
                interpolation in z in between. None or 0: every requested
                redshift. Default ``DEFAULT_DELTA_LN_Z`` = 0.036. Accuracy and cost
                against the spacing: the EuclidEmulator section of
                ``docs/code_structure/perturbations.md``.
        """
        if emulator not in EMULATORS:
            raise ValueError(f"emulator must be one of {EMULATORS}, not {emulator!r}.")
        super().__init__(background, linearperturbations)
        self.emulator = emulator
        self.delta_ln_z = delta_ln_z
        if emulator == "EE2":
            self._init_ee2(np.asarray(redshifts), self.delta_ln_z)
        else:
            self._init_ee3(np.asarray(redshifts), self.delta_ln_z)

    def _init_ee2(self, redshifts: np.ndarray, delta_ln_z: Optional[float]) -> None:
        ee2 = _ee2()
        self.params_emu = _ee2_params(self.background)
        self.f_nu = 1.0 - (
            self.background.Omega_cdm0 + self.background.Omega_b0
        ) / self.background.Omega_m(0)
        # At the moment we raise an error when out of range.
        for key, value in self.params_emu.items():
            if np.prod(value - np.array(ee2.bounds[key])) > 0:
                raise ValueError("EE2 out of range.")
        if not delta_ln_z:
            # Every requested redshift, interpolated linearly in z (the original
            # EuclidEmulator2 scheme, kept so results do not change); a ValueError
            # if none is inside the emulated range.
            z_emu = _emulated_redshifts(redshifts, ee2.z_max)
        else:
            z_emu = _z_nodes(redshifts, ee2.z_max, delta_ln_z)
        # In chunks: euclidemu2 fails above 101 redshifts per call; each redshift
        # is emulated independently, so the chunks give the same boosts.
        rows = []
        for i in range(0, len(z_emu), EE2_MAX_Z_PER_CALL):
            chunk = z_emu[i : i + EE2_MAX_Z_PER_CALL]
            k_emu, boost = ee2.get_boost(self.params_emu, chunk)
            rows.extend(boost[j] for j in range(len(chunk)))
        boost_arr = np.array(rows)
        self._set_boost_table(k_emu, z_emu, boost_arr, redshifts, log=bool(delta_ln_z))

    def _init_ee3(self, redshifts: np.ndarray, delta_ln_z: Optional[float]) -> None:
        emu = _ee3()
        self.params_emu = _ee3_params(self.background)
        self.f_nu = _ee3_neutrino_fraction(self.params_emu)
        z_emu = _z_nodes(redshifts, emu.z_max, delta_ln_z)
        # Cold boost B = P_cc^NL / P_cc^L from the parameters alone (internal EE3
        # linear spectrum), on a k grid fine enough for its BAO.
        k_fine = _ee3_fine_k(emu)
        boost = emu.sim.lin_boost(self.params_emu, z_emu, k=k_fine)
        self._set_boost_table(k_fine, z_emu, boost, np.unique(redshifts), log=True)

    @property
    def cb_cross_prescription(self) -> str:
        """``CB_CROSS_LINEAR_NU`` for EE2, ``CB_CROSS_CORRELATED`` for EE3."""
        return CB_CROSS_LINEAR_NU if self.emulator == "EE2" else CB_CROSS_CORRELATED

    def nonlinear_boost(self, zs, ks) -> np.ndarray:
        """Return the emulated boost B(z, k), shape (nz, nk); k in 1/Mpc.

        The total-matter boost ``P_mm^NL / P_mm^L`` for EE2, the cold one
        ``P_cb^NL / P_cb^L`` for EE3.
        """
        return super().nonlinear_boost(zs, ks)

    def matter_power_spectrum(self, zs, ks) -> np.ndarray:
        r"""Nonlinear total-matter power spectrum.

        EE2: $B \, P_{mm}^L$. EE3: massive neutrinos linear and fully correlated
        with the cold field (the response EE3 uses itself),
        $\sqrt{P_{mm}} = (1 - f_\nu)\sqrt{P_{cb}^{NL}} + f_\nu \sqrt{P_\nu^L}$.

        Args:
            zs (numpy.ndarray): Redshifts.
            ks (numpy.ndarray): Wavenumbers in 1/Mpc.

        Returns:
            np.ndarray: P(z, k) in Mpc^3, shape (nz, nk).
        """
        lin = self.linearperturbations
        if self.emulator == "EE2":
            return self.nonlinear_boost(zs, ks) * lin.matter_power_spectrum(zs, ks)
        boost = self.nonlinear_boost(zs, ks)
        Pcb_L = lin.matter_power_spectrum_cb(zs, ks)
        if self.f_nu == 0.0:
            # Without massive neutrinos total and cold matter coincide; using
            # P_cb^L also for the total keeps the two exactly equal, as in EE3.
            return boost * Pcb_L
        from euclidemulator3 import neutrino_linear_from_total, total_matter_response

        Pmm_L = lin.matter_power_spectrum(zs, ks)
        Pnu_L = neutrino_linear_from_total(Pcb_L, Pmm_L, self.f_nu)
        return total_matter_response(boost * Pcb_L, Pnu_L, self.f_nu)

    def matter_power_spectrum_cb(self, zs, ks) -> np.ndarray:
        r"""Nonlinear cold (cdm + baryons) power spectrum.

        EE3: $B \, P_{cb}^L$. EE2: massive neutrinos kept linear (the
        approximation used e.g. in BACCOemu),
        $P_{cb}^L + (B - 1) P_{mm}^L / f_{cb}^2$.

        Args:
            zs (numpy.ndarray): Redshifts.
            ks (numpy.ndarray): Wavenumbers in 1/Mpc.

        Returns:
            np.ndarray: P_cb(z, k) in Mpc^3, shape (nz, nk).
        """
        if self.emulator == "EE3":
            return super().matter_power_spectrum_cb(zs, ks)
        lin = self.linearperturbations
        Pcb_L = lin.matter_power_spectrum_cb(zs, ks)
        Pmm_L = lin.matter_power_spectrum(zs, ks)
        boost = self.nonlinear_boost(zs, ks)
        f_cb = 1.0 - self.f_nu
        return Pcb_L + (boost - 1) * Pmm_L / f_cb**2

    def boost_error(self, zs, ks, level: str = "err_2sigma") -> np.ndarray:
        """Calibrated relative error of the EE3 boost (``emu.sim.lin_boost_err``).

        Only for ``emulator="EE3"``. Useful for a theory-error covariance.
        Evaluated on demand, in one call for all redshifts inside the emulated
        range; zero elsewhere.

        Args:
            zs (array_like): Redshifts.
            ks (array_like): Wavenumbers in 1/Mpc. Clamped to the emulated range.
            level (str): ``"err_median"``, ``"err_1sigma"``, ``"err_2sigma"`` or
                ``"err_3sigma"``.

        Returns:
            np.ndarray: Relative error, shape (nz, nk).
        """
        if self.emulator != "EE3":
            raise NotImplementedError("boost_error is only available for EE3.")
        emu = _ee3()
        zs = np.atleast_1d(np.asarray(zs, dtype=float))
        ks = np.atleast_1d(np.asarray(ks, dtype=float))
        out = np.zeros((zs.size, ks.size))
        inside = (zs >= 0.0) & (zs <= emu.z_max)
        if np.any(inside):
            err = emu.sim.lin_boost_err(self.params_emu, zs[inside])[level]
            out[inside] = _interp_loglog_rows(
                np.asarray(emu.k), np.atleast_2d(err), ks / self.background.h
            )
        return out


# --- EuclidEmulator3 internal linear (CAMB) and HMcode (2020) emulators  -------------------


class EE3LinearPerturbations:
    """Linear perturbations from the EuclidEmulator3 linear and growth emulators (internal, not part of the default pipeline), compatible with the Perturbations protocol."""

    cb_cross_prescription = CB_CROSS_CORRELATED

    def __init__(
        self,
        background: Background,
        redshifts: np.ndarray,
        delta_ln_z: Optional[float] = DEFAULT_DELTA_LN_Z,
    ):
        """Initialize the EE3LinearPerturbations instance.

        Total and cold spectra from the EE3 linear emulator, scale-dependent growth
        factors from the EE3 growth emulator (up to the networks' highest redshift, 9), exact top-hat sigma8.

        Args:
            background (Background): Background cosmology.
            redshifts (np.ndarray): Redshifts the spectra are needed at. Those
                above the linear emulator range (``self.z_max_theory``) are
                extrapolated.
            delta_ln_z (Optional[float]): Largest spacing in ln(1 + z) between the
                redshifts at which the spectra are emulated (uniform in ln(1 + z)
                over the requested range, at least 4 of them), with cubic
                interpolation in z in between. None or 0: every requested
                redshift. Default ``DEFAULT_DELTA_LN_Z``; accuracy: the EuclidEmulator
                section of ``docs/code_structure/perturbations.md``. The growth
                factors are always emulated directly at the redshifts they are asked
                for, and the growth rates by finite differences in ln a around
                each redshift (``EE3_GROWTH_RATE_DLNA``).
        """
        assert background.Omega_k0 == 0, "Non flat geometries not supported"
        self.emu = _ee3()
        self.background = background
        self.params_emu = _ee3_params(background)
        self.z_max_theory = _ee3_theory_z_max(self.emu)
        h = self.background.h

        # All redshifts in one network pass per spectrum.
        self.delta_ln_z = delta_ln_z
        z_emu = _z_nodes(redshifts, self.z_max_theory, self.delta_ln_z)
        k_h = np.asarray(self.emu.lin.k)
        Pk = self.emu.lin.pk(self.params_emu, z_emu, kind="total")
        Pk_cb = self.emu.lin.pk(self.params_emu, z_emu, kind="cold")

        extend = dict(
            flag_range=True,
            option_wavenumber="logk2",
            option_redshift="power_law",
            extrap_z=np.unique(redshifts),
            option_cosmo="const",
            ns=self.background.ns,
        )
        k_out, z_out, Pk_out = extend_spectra(k_h * h, z_emu, Pk * h**-3, **extend)
        _, _, Pk_cb_out = extend_spectra(k_h * h, z_emu, Pk_cb * h**-3, **extend)

        self.k = k_out
        self.z = z_out
        self.Pk = Pk_out
        self.Pk_cb = Pk_cb_out
        # ln P: cubic in ln k, as euclidemulator3 itself interpolates its linear
        # spectrum (since v0.5.3; linear in ln k would cut the BAO by ~0.1 %), and
        # cubic in z between the emulated redshifts.
        self._lnPk_interp = _spline_z_lnk(self.z, self.k, Pk_out, cubic_k=True)
        self._lnPk_cb_interp = _spline_z_lnk(self.z, self.k, Pk_cb_out, cubic_k=True)

    def Pk_interp(self, zs, ks) -> np.ndarray:
        """Interpolated total linear P(z, k), k in 1/Mpc, shape (nz, nk)."""
        return np.exp(self._lnPk_interp(np.atleast_1d(zs), np.log(np.atleast_1d(ks))))

    def Pk_cb_interp(self, zs, ks) -> np.ndarray:
        """Interpolated cold linear P_cb(z, k), k in 1/Mpc, shape (nz, nk)."""
        return np.exp(
            self._lnPk_cb_interp(np.atleast_1d(zs), np.log(np.atleast_1d(ks)))
        )

    def matter_power_spectrum(self, zs, ks) -> np.ndarray:
        r"""Total (cdm + baryons + neutrinos) linear matter power spectrum.

        Args:
            zs (numpy.ndarray): Redshifts.
            ks (numpy.ndarray): Wavenumbers in 1/Mpc.

        Returns:
            np.ndarray: P(z, k) in Mpc^3, shape (nz, nk).
        """
        return self.Pk_interp(zs, ks)

    def matter_power_spectrum_cb(self, zs, ks) -> np.ndarray:
        r"""Cold (cdm + baryons) linear matter power spectrum.

        Args:
            zs (numpy.ndarray): Redshifts.
            ks (numpy.ndarray): Wavenumbers in 1/Mpc.

        Returns:
            np.ndarray: P_cb(z, k) in Mpc^3, shape (nz, nk).
        """
        return self.Pk_cb_interp(zs, ks)

    def _growth(self, zs, ks, kind: str) -> np.ndarray:
        r"""Scale-dependent growth $D(z, k)$ from the EE3 growth emulator, shape (nz, nk).

        One batched call for all ``zs`` inside the emulator range, log-log
        interpolation in k (constant outside ``emu.lin.k``, 1e-4 to 100 h/Mpc in
        euclidemulator3, where the growth is scale independent). Above
        ``z_max = self.z_max_theory`` the growth is continued with the
        extrapolated linear spectrum, $D(z) = D(z_max) \sqrt{P(z) / P(z_max)}$.
        """
        zs = np.atleast_1d(np.asarray(zs, dtype=float))
        ks = np.atleast_1d(np.asarray(ks, dtype=float))
        z_max = self.z_max_theory
        zc = np.minimum(zs, z_max)
        z_u, inv = np.unique(zc, return_inverse=True)
        D = np.atleast_2d(self.emu.lin.growth(self.params_emu, z_u, kind=kind))
        k_lin = np.asarray(self.emu.lin.k)
        if D.shape[-1] != k_lin.size:
            raise ValueError(
                f"euclidemulator3 returned the growth on {D.shape[-1]} wavenumbers, "
                f"not on emu.lin.k ({k_lin.size}): this version of the package is "
                "not supported by EE3LinearPerturbations."
            )
        out = _interp_loglog_rows(k_lin, D, ks / self.background.h)[inv]
        high = zs > z_max
        if np.any(high):
            P = self.Pk_interp if kind == "total" else self.Pk_cb_interp
            out[high] *= np.sqrt(P(zs[high], ks) / P(z_max, ks))
        return out

    def growth_factor(self, zs, ks) -> np.ndarray:
        r"""Total linear growth factor $D(z, k)$, normalised to 1 at z = 0 (EE3 growth emulator)."""
        return self._growth(zs, ks, "total")

    def growth_factor_cb(self, zs, ks) -> np.ndarray:
        r"""Cold linear growth factor $D_{cb}(z, k)$, normalised to 1 at z = 0 (EE3 growth emulator)."""
        return self._growth(zs, ks, "cold")

    def growth_rate(self, zs=None, ks=None) -> np.ndarray:
        r"""Total linear growth rate $f = d\ln D / d\ln a$.

        Args:
            zs (Optional[array_like]): Redshifts. Defaults to `self.z`.
            ks (array_like): Wavenumbers in 1/Mpc. Required, since with massive
                neutrinos the growth rate is scale dependent.

        Returns:
            np.ndarray: The growth rate, shape (nz, nk).
        """
        if zs is None:
            zs = self.z
        if ks is None:
            raise ValueError(
                "The EE3 growth rate is scale dependent: `ks` must be provided."
            )
        return _growth_rate_finite_difference(self.growth_factor, zs, ks)

    def growth_rate_cb(self, zs, ks) -> np.ndarray:
        r"""Cold linear growth rate $f_{cb} = d\ln D_{cb} / d\ln a$, shape (nz, nk)."""
        return _growth_rate_finite_difference(self.growth_factor_cb, zs, ks)

    def sigma8_0(self) -> float:
        """Total-matter linear sigma8 at z = 0 (exact top-hat quadrature in EE3)."""
        return float(self.emu.lin.sigma8(self.params_emu, 0.0)[1])

    def sigma8_0_cb(self) -> float:
        """Cold-matter linear sigma8 at z = 0 (exact top-hat quadrature in EE3)."""
        return float(self.emu.lin.sigma8(self.params_emu, 0.0)[0])


class EE3HMcodePerturbations(_BoostedPerturbations):
    """Nonlinear perturbations from the EuclidEmulator3 HMcode-2020 emulator (internal, not part of the default pipeline), compatible with the Perturbations protocol."""

    cb_cross_prescription = CB_CROSS_CORRELATED

    def __init__(
        self,
        background: Background,
        linearperturbations: LinearPerturbationsWithK,
        redshifts: np.ndarray,
        delta_ln_z: Optional[float] = DEFAULT_DELTA_LN_Z,
    ):
        """Initialize the EE3HMcodePerturbations instance.

        Cold and total HMcode-2020 boosts over linear (``emu.hmc.k`` up to the
        networks' highest redshift; 1e-4 <= k <= 100 h/Mpc, z <= 9), applied to any linear perturbations; with
        ``EE3LinearPerturbations`` it reproduces ``emu.hmc.pk``. The correlated
        cb x matter cross spectrum is an approximation for HMcode.

        Args:
            background (Background): Background cosmology.
            linearperturbations (LinearPerturbationsWithK): Linear perturbations the
                HMcode boosts are applied to.
            redshifts (np.ndarray): Redshifts the spectra are needed at. Those
                above the emulator range (``self.z_max_theory``) are extrapolated with a power
                law in 1 + z.
            delta_ln_z (Optional[float]): Largest spacing in ln(1 + z) between the
                redshifts at which the boosts are emulated (one call; uniform in
                ln(1 + z) over the requested range, at least 4 of them), with cubic
                interpolation in z in between. None or 0: every requested
                redshift. Default ``DEFAULT_DELTA_LN_Z``; accuracy: the EuclidEmulator
                section of ``docs/code_structure/perturbations.md``.
        """
        super().__init__(background, linearperturbations)
        emu = _ee3()
        self.params_emu = _ee3_params(background)
        self.f_nu = _ee3_neutrino_fraction(self.params_emu)
        self.z_max_theory = _ee3_theory_z_max(emu)
        redshifts = np.unique(np.asarray(redshifts, dtype=float))
        self.delta_ln_z = delta_ln_z
        z_emu = _z_nodes(redshifts, self.z_max_theory, self.delta_ln_z)
        k_h = np.asarray(emu.hmc.k)
        # B_hm = P_HMcode / P_lin, cold and total, on the native theory grid (h/Mpc).
        boost_cb = emu.hmc.boost(self.params_emu, z_emu, kind="cold")
        # cubic in ln k: P_HMcode / P_lin carries the BAO
        self._set_boost_table(k_h, z_emu, boost_cb, redshifts, log=True, cubic_k=True)
        if self.f_nu == 0.0:
            self.boost_mm_interp = self.boost_interp
        else:
            boost_mm = emu.hmc.boost(self.params_emu, z_emu, kind="total")
            _, self.boost_mm_interp = _boost_interpolator(
                k_h * background.h,
                z_emu,
                boost_mm,
                redshifts,
                background.ns,
                log=True,
                cubic_k=True,
            )

    def nonlinear_boost_mm(self, zs, ks) -> np.ndarray:
        """Return the total-matter HMcode boost B_mm(z, k) = P_mm^HM / P_mm^L, shape (nz, nk)."""
        return np.exp(
            self.boost_mm_interp(np.atleast_1d(zs), np.log(np.atleast_1d(ks)))
        )

    def matter_power_spectrum(self, zs, ks) -> np.ndarray:
        r"""Nonlinear total-matter power spectrum, $B_{mm} \, P_{mm}^L$.

        Args:
            zs (numpy.ndarray): Redshifts.
            ks (numpy.ndarray): Wavenumbers in 1/Mpc.

        Returns:
            np.ndarray: P(z, k) in Mpc^3, shape (nz, nk).
        """
        if self.f_nu == 0.0:
            # Cold and total coincide; keep them exactly equal (the cold and
            # total HMcode networks are trained separately).
            return self.matter_power_spectrum_cb(zs, ks)
        return self.nonlinear_boost_mm(
            zs, ks
        ) * self.linearperturbations.matter_power_spectrum(zs, ks)


#: Step in ln a of the finite differences that give the EE3 growth rates. Smallest
#: error with the default float32 networks: smaller steps amplify their round-off,
#: larger ones the truncation error (worst at z = 0, where the stencil is
#: one-sided). See the EuclidEmulator section of docs/code_structure/perturbations.md.
EE3_GROWTH_RATE_DLNA = 0.01

# Fourth-order stencils for d/dx: (offsets in steps, weights).
_FD_CENTRAL = (np.array([-2, -1, 1, 2]), np.array([1.0, -8.0, 8.0, -1.0]) / 12.0)
_FD_ONE_SIDED = (
    np.array([0, -1, -2, -3, -4]),
    np.array([25.0, -48.0, 36.0, -16.0, 3.0]) / 12.0,
)


def _growth_rate_finite_difference(
    growth_factor, zs, ks, step: float = EE3_GROWTH_RATE_DLNA
) -> np.ndarray:
    r"""Growth rate $f = d\ln D / d\ln a$ of a growth factor $D(z, k)$, shape (nz, nk).

    Fourth-order finite differences of $\ln D$ in $\ln a$, with step `step`, at
    each redshift: central, or one-sided towards higher redshift where the central
    stencil would reach z < 0 (the emulator starts at z = 0). The growth factor is
    evaluated once, for all stencil points. Each redshift needs only itself, so
    the result does not depend on the redshift grid of the perturbations, and a
    single redshift works.
    """
    zs = np.atleast_1d(np.asarray(zs, dtype=float))
    ln_a = -np.log1p(zs)
    stencils = [_FD_CENTRAL if lna + 2 * step <= 0.0 else _FD_ONE_SIDED for lna in ln_a]
    z_all = np.concatenate(
        [np.expm1(-(lna + off * step)) for lna, (off, _) in zip(ln_a, stencils)]
    )
    ln_growth = np.log(growth_factor(z_all, ks))
    out = np.empty((zs.size, ln_growth.shape[1]))
    i = 0
    for j, (off, weights) in enumerate(stencils):
        out[j] = weights @ ln_growth[i : i + off.size] / step
        i += off.size
    return out
