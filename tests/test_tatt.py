"""
Tests for the generalized spectrum engine and TATT (see
`CONTRIBUTION_ARCHITECTURE.md`).

These check the *architecture*: that the generalized engine is a true no-op
for every configuration that doesn't need it (already covered exhaustively
by `test_photo_tracers_characterization.py`/`test_contributions.py`, which
build their `ShearTracer`s with explicit `ia_model="NLA"`), that TATT's request pruning
and NLA-reduction limit are correct, and that the generalized Cl path
produces finite, correctly-shaped output. `TATTContribution` requires a
real `loop_computer` (no illustrative default - see
`cloelib/observables/photo/shear.py`), so most tests here use
`_StubTATTLoopComputer` (below - a minimal, dependency-free stand-in, not
part of the public API) purely to exercise the architecture (shapes,
request pruning, the Limber integral) independent of any PT backend; tests
that specifically validate the real backend use `PBJTATTLoopComputer`
(real FAST-PT `IA_ta`/`IA_tt`/`IA_mix` kernels, matching production CLOE's
`cloe/non_linear/miscellanous.py::ia_tatt_terms`) and are skipped unless
`fast-pt` is installed.
"""

import numpy as np
import pytest

from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations
from cloelib.observables.photo.contributions import (
    CB,
    MATTER,
    IntrinsicAlignmentContribution,
)
from cloelib.observables.photo import PositionsTracer, ShearTracer
from cloelib.observables.photo.shear import (
    NLAContribution,
    TATTContribution,
    _ALL_KERNELS,
    _GI_KERNELS,
    _VS_GI_KERNELS,
    _VS_KERNELS,
)
from cloelib.observables.photo.spectrum_engine import (
    SpectraBank,
    needs_generalized_engine,
)
from cloelib.summary_statistics.angular_two_point import AngularTwoPoint

import importlib.util

_FASTPT_INSTALLED = importlib.util.find_spec("fastpt") is not None
if _FASTPT_INSTALLED:
    from cloelib.observables.photo.shear import PBJTATTLoopComputer


class _StubTATTLoopComputer:
    """Minimal, dependency-free stand-in for a real TATT `loop_computer`.

    Used only to exercise the Contribution/generalized-engine architecture
    (shapes, request pruning, the per-contribution-pair Limber integral) in
    tests that don't need `fast-pt` installed - not part of the public API,
    and not a claim of physical accuracy. Real kernels come from
    `PBJTATTLoopComputer` (see the `_FASTPT_INSTALLED`-gated tests below).

    `linear_perturbations` is required because `TATTContribution._C1`/
    `_C2`/`_D4` read growth off `self._loop_computer.linear_perturbations`
    (matching what the real `PBJTATTLoopComputer` exposes), not off the
    tracer's own `perturbations`. Tests here pass the *same* `perturbations`
    object the tracer itself uses (from `cosmo_setup`) - not a separately
    "correct" linear one - so that growth is computed identically on both
    sides of the NLA-equivalence checks below; this is an architecture
    stub, not a claim that `cosmo_setup`'s perturbations are linear.
    """

    def __init__(self, linear_perturbations):
        self.linear_perturbations = linear_perturbations

    def compute(self, name):
        del name  # same kernel shape regardless of which one is requested

        def _compute(matter_pk, ks, zs):
            del ks, zs
            return 1e-2 * matter_pk[0]

        return _compute


def _shear_nuisance(n_z_bins, **extra):
    return {
        **{f"multiplicative_bias_{i + 1}": 0.0 for i in range(n_z_bins)},
        **{f"dz_shear_{i + 1}": 0.0 for i in range(n_z_bins)},
        **{f"width_shear_{i + 1}": 1.0 for i in range(n_z_bins)},
        "AIA": 1.0,
        "CIA": 0.0134,
        "EtaIA": -0.41,
        **extra,
    }


def test_ia_model_none_default_means_no_ia_contribution(cosmo_setup):
    """`ia_model=None` (the default) must mean no intrinsic-alignment
    contribution at all - only lensing. `ia_model="NLA"` must build the
    pre-existing NLA class."""
    perturbations, z = cosmo_setup
    dndz = np.ones((1, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]

    default_tracer = ShearTracer(
        perturbations=perturbations, dndz=dndz, z=z, nuisance_params=_shear_nuisance(1)
    )
    nla_tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(1),
        ia_model="NLA",
    )
    assert default_tracer.ia is None
    assert default_tracer.get_contributions() == (default_tracer.lensing,)
    assert isinstance(nla_tracer.ia, NLAContribution)
    assert not needs_generalized_engine(
        nla_tracer.get_contributions(), nla_tracer.get_contributions()
    )


def test_ia_model_tatt_builds_tatt_contribution(cosmo_setup):
    perturbations, z = cosmo_setup
    dndz = np.ones((1, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]

    tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(1, A2IA=0.4, bTA=-0.83),
        ia_model="TATT",
        tatt_loop_computer=_StubTATTLoopComputer(perturbations),
    )
    assert isinstance(tracer.ia, TATTContribution)
    assert isinstance(tracer.ia, IntrinsicAlignmentContribution)
    assert tracer.ia.A1 == 1.0
    assert tracer.ia.A2 == 0.4
    assert tracer.ia.b_TA == -0.83


def test_unknown_ia_model_string_raises(cosmo_setup):
    perturbations, z = cosmo_setup
    dndz = np.ones((1, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    with pytest.raises(ValueError):
        ShearTracer(
            perturbations=perturbations,
            dndz=dndz,
            z=z,
            nuisance_params=_shear_nuisance(1),
            ia_model="bogus",
        )


def test_requirements_pruned_for_gi_vs_ii(cosmo_setup):
    """TATT must request all 10 kernels for II, only the 4 GI ones for GI/gI.

    Mirrors toy_cloelib's TATT `pk_beta`-dropping test
    (`demo_syren_3x2pt.py`): the pruning is what makes the "avoid computing
    unneeded one-loop terms" optimization real, not just an unused method.
    """
    perturbations, z = cosmo_setup
    dndz = np.ones((1, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(1, A2IA=0.4, bTA=-0.83),
        ia_model="TATT",
        tatt_loop_computer=_StubTATTLoopComputer(perturbations),
    )
    tatt = tracer.ia
    lensing = tracer.lensing

    ii_names = {r.name for r in tatt.get_requirements_for_interaction(tatt)}
    gi_names = {r.name for r in tatt.get_requirements_for_interaction(lensing)}

    assert ii_names == set(_ALL_KERNELS)
    assert gi_names == set(_GI_KERNELS)
    assert gi_names < ii_names  # strictly fewer terms for GI than II

    contribs = tracer.get_contributions()  # (lensing, ia)
    assert needs_generalized_engine(contribs, contribs)


def test_tatt_reduces_to_nla_form_when_a2_and_bta_zero(cosmo_setup):
    """When A2=b_TA=0, TATT's C1delta=C2=0, so Eqs. (13)/(15) collapse to
    Eq. (10): P_II = C1**2 * P_dd, P_deltaI = C1 * P_dd - independent of the
    (unvalidated) one-loop kernel *values*, since every kernel term is
    multiplied by a zero amplitude. This is checkable exactly, without
    needing a real PT backend.
    """
    perturbations, z = cosmo_setup
    dndz = np.ones((1, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(1, A2IA=0.0, bTA=0.0),
        ia_model="TATT",
        tatt_loop_computer=_StubTATTLoopComputer(perturbations),
    )
    tatt = tracer.ia

    ks = np.logspace(-3, 1, 20)
    pert_zs = perturbations.z
    matter_pk = perturbations.matter_power_spectrum(pert_zs, ks)

    from cloelib.observables.photo.spectrum_engine import SpectraBank

    bank = SpectraBank(matter_pk, ks, pert_zs)

    p_ii = tatt.get_effective_pk(tatt, bank)
    p_di = tatt.get_effective_pk(tracer.lensing, bank)

    c1 = tatt._C1(pert_zs)[:, None]
    np.testing.assert_allclose(
        np.asarray(p_ii), np.asarray(c1**2 * matter_pk), rtol=1e-10
    )
    np.testing.assert_allclose(np.asarray(p_di), np.asarray(c1 * matter_pk), rtol=1e-10)


def _tatt_tracer(cosmo_setup, ia_model, **extra):
    perturbations, z = cosmo_setup
    dndz = np.ones((1, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    return ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(1, **{"A2IA": 0.4, "bTA": -0.83, **extra}),
        ia_model=ia_model,
        tatt_loop_computer=_StubTATTLoopComputer(perturbations),
    )


def _stub_bank(cosmo_setup):
    perturbations, _ = cosmo_setup
    ks = np.logspace(-3, 1, 20)
    zs = perturbations.z
    matter_pk = perturbations.matter_power_spectrum(zs, ks)
    return SpectraBank(matter_pk, ks, zs), matter_pk


def test_ia_model_tatt_vs_sets_A_t(cosmo_setup):
    assert _tatt_tracer(cosmo_setup, "TATT").ia.A_t is None
    vs = _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=0.7).ia
    assert isinstance(vs, TATTContribution)
    assert vs.A_t == 0.7


def test_tatt_vs_d1_c2_scales_as_inverse_growth(cosmo_setup):
    """TATT+VS-D1 is TATT+VS with C2 proportional to 1/D(z) instead of 1/D(z)**2."""
    vs_tracer = _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=0.7)
    d1_tracer = _tatt_tracer(cosmo_setup, "TATT+VS-D1", AtIA=0.7)
    vs, d1 = vs_tracer.ia, d1_tracer.ia
    bank, _ = _stub_bank(cosmo_setup)
    zs = bank.zs
    growth = np.asarray(vs._D4(zs)) ** 0.25  # D(z)

    assert d1.A_t == 0.7
    requested = {r.name for r in d1.get_spectrum_requests()}
    assert requested == set(_ALL_KERNELS + _VS_KERNELS)
    np.testing.assert_allclose(
        np.asarray(d1._C2(zs)), np.asarray(vs._C2(zs)) * growth, rtol=1e-12
    )
    for amplitude in ("_C1", "_C1delta", "_Ct"):
        np.testing.assert_allclose(
            np.asarray(getattr(d1, amplitude)(zs)),
            np.asarray(getattr(vs, amplitude)(zs)),
            rtol=1e-12,
        )


def test_tatt_vs_eta_t(cosmo_setup):
    """`EtatIA` gives C_t its own (1+z)/(1+z0) index; by default it is `EtaIA`."""
    default_tracer = _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=0.7)
    default = default_tracer.ia
    same_tracer = _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=0.7, EtatIA=default.eta1)
    own_tracer = _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=0.7, EtatIA=default.eta1 + 2)
    same, own = same_tracer.ia, own_tracer.ia
    zs = _stub_bank(cosmo_setup)[0].zs

    np.testing.assert_array_equal(np.asarray(same._Ct(zs)), np.asarray(default._Ct(zs)))
    ratio = ((1 + zs) / (1 + default.z0)) ** 2
    np.testing.assert_allclose(
        np.asarray(own._Ct(zs)), np.asarray(default._Ct(zs)) * ratio, rtol=1e-12
    )
    np.testing.assert_array_equal(np.asarray(own._C1(zs)), np.asarray(default._C1(zs)))


def test_tatt_vs_requirements(cosmo_setup):
    """TATT+VS adds all four velocity-shear kernels for II, only one for GI."""
    tracer = _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=0.7)
    vs, lensing = tracer.ia, tracer.lensing

    ii_names = {r.name for r in vs.get_requirements_for_interaction(vs)}
    gi_names = {r.name for r in vs.get_requirements_for_interaction(lensing)}

    assert ii_names == set(_ALL_KERNELS + _VS_KERNELS)
    assert gi_names == set(_GI_KERNELS + _VS_GI_KERNELS)


def test_tatt_vs_with_zero_A_t_matches_tatt(cosmo_setup):
    tatt_tracer = _tatt_tracer(cosmo_setup, "TATT")
    vs_tracer = _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=0.0)
    tatt, vs = tatt_tracer.ia, vs_tracer.ia
    bank, _ = _stub_bank(cosmo_setup)

    np.testing.assert_allclose(
        np.asarray(vs.get_effective_pk(vs, bank)),
        np.asarray(tatt.get_effective_pk(tatt, bank)),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(vs.get_effective_pk(vs_tracer.lensing, bank)),
        np.asarray(tatt.get_effective_pk(tatt_tracer.lensing, bank)),
        rtol=1e-12,
    )


def test_tatt_vs_terms(cosmo_setup):
    """The stub returns the same kernel K(k) for every name, so the
    velocity-shear terms add (2*C1*Ct + 2*C1delta*Ct + 2*C2*Ct + Ct**2)*D**4*K
    to P_II and Ct*D**4*K to P_deltaI.
    """
    tatt_tracer = _tatt_tracer(cosmo_setup, "TATT")
    vs_tracer = _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=0.7)
    tatt, vs = tatt_tracer.ia, vs_tracer.ia
    bank, matter_pk = _stub_bank(cosmo_setup)
    zs = bank.zs

    kernel = 1e-2 * np.asarray(matter_pk[0])[None, :]
    c1, c1d, c2, ct = vs._C1(zs), vs._C1delta(zs), vs._C2(zs), vs._Ct(zs)
    d4 = vs._D4(zs)

    vs_amplitude_ii = (2 * c1 * ct + 2 * c1d * ct + 2 * c2 * ct + ct**2) * d4
    vs_terms_ii = vs_amplitude_ii[:, None] * kernel
    np.testing.assert_allclose(
        np.asarray(vs.get_effective_pk(vs, bank)),
        np.asarray(tatt.get_effective_pk(tatt, bank) + vs_terms_ii),
        rtol=1e-10,
    )

    vs_terms_di = (ct * d4)[:, None] * kernel
    np.testing.assert_allclose(
        np.asarray(vs.get_effective_pk(vs_tracer.lensing, bank)),
        np.asarray(tatt.get_effective_pk(tatt_tracer.lensing, bank) + vs_terms_di),
        rtol=1e-10,
    )


def test_tatt_vs_cross_population_symmetric(cosmo_setup):
    """P_II between two populations must not depend on the argument order,
    including a TATT population crossed with a TATT+VS one."""
    tracers = (
        _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=0.7),
        _tatt_tracer(cosmo_setup, "TATT+VS", AtIA=-0.3, A2IA=0.1, bTA=0.5),
        _tatt_tracer(cosmo_setup, "TATT", A2IA=-0.2),
    )
    a, b, c = (tracer.ia for tracer in tracers)
    bank, _ = _stub_bank(cosmo_setup)

    for x, y in ((a, b), (a, c)):
        np.testing.assert_allclose(
            np.asarray(x.get_effective_pk(y, bank)),
            np.asarray(y.get_effective_pk(x, bank)),
            rtol=1e-12,
        )


def test_generalized_cl_finite_and_correctly_shaped(cosmo_setup):
    """End-to-end: ShearTracer(ia_model="TATT") x PositionsTracer through
    AngularTwoPoint.get_Cl produces finite output with the same shape
    contract as the legacy (NLA) path - the architecture actually runs.
    """
    perturbations, z = cosmo_setup
    n_z_bins = 2
    dndz = np.ones((n_z_bins, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]

    shear_tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(n_z_bins, A2IA=0.4, bTA=-0.83),
        ia_model="TATT",
        tatt_loop_computer=_StubTATTLoopComputer(perturbations),
    )
    pos_tracer = PositionsTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        galaxy_bias_model="per_bin",
        nuisance_params={
            **{f"dz_pos_{i + 1}": 0.0 for i in range(n_z_bins)},
            **{f"width_pos_{i + 1}": 1.0 for i in range(n_z_bins)},
            **{f"magnification_bias_{i + 1}": 0.0 for i in range(n_z_bins)},
            "b1_photo_bin0": 1.1,
            "b1_photo_bin1": 1.4,
        },
    )

    ells = np.logspace(1.0, np.log10(200), 6)
    ks = np.asarray(perturbations.k)

    she_she = AngularTwoPoint(shear_tracer, shear_tracer).get_Cl(ells, 0, ks)
    pos_she = AngularTwoPoint(pos_tracer, shear_tracer).get_Cl(ells, 0, ks)

    assert ("SHE", "SHE", 1, 1) in she_she
    for key, spectrum in {**she_she, **pos_she}.items():
        arr = np.asarray(spectrum.array)
        assert np.all(np.isfinite(arr)), f"{key} has non-finite values"

    assert she_she[("SHE", "SHE", 1, 1)].array.shape == (2, 2, len(ells))
    assert pos_she[("POS", "SHE", 1, 1)].array.shape == (2, len(ells))


def test_multiplicative_shear_bias_applied_in_generalized_path(cosmo_setup):
    """PR #569 review: the generalized engine (`_compute_cl_generalized`)
    integrates each Contribution's raw `compute_kernel` directly, bypassing
    `ShearTracer.get_window` - where `1 + m_bias` is applied in the legacy
    path - entirely. It must apply that calibration itself instead.
    Checked directly for both SHE-SHE (`1+m_i` on both sides) and POS-SHE
    (`1+m_i` on the shear side only), with a *different* `m_i` per bin so a
    bug that applied one bin's `m` to every bin (rather than each tracer's
    own per-bin `m_bias`) would be caught too.
    """
    perturbations, z = cosmo_setup
    n_z_bins = 2
    dndz = np.ones((n_z_bins, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    ells = np.logspace(1.0, np.log10(200), 6)
    ks = np.asarray(perturbations.k)

    m = {1: 0.2, 2: -0.1}

    def _she_tracer(with_bias):
        m_kwargs = {
            f"multiplicative_bias_{i}": (m[i] if with_bias else 0.0) for i in (1, 2)
        }
        return ShearTracer(
            perturbations=perturbations,
            dndz=dndz,
            z=z,
            nuisance_params=_shear_nuisance(n_z_bins, A2IA=0.4, bTA=-0.83, **m_kwargs),
            ia_model="TATT",
            tatt_loop_computer=_StubTATTLoopComputer(perturbations),
        )

    pos_tracer = PositionsTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        galaxy_bias_model="per_bin",
        nuisance_params={
            **{f"dz_pos_{i + 1}": 0.0 for i in range(n_z_bins)},
            **{f"width_pos_{i + 1}": 1.0 for i in range(n_z_bins)},
            **{f"magnification_bias_{i + 1}": 0.0 for i in range(n_z_bins)},
            "b1_photo_bin0": 1.1,
            "b1_photo_bin1": 1.4,
        },
    )

    she_unbiased = _she_tracer(with_bias=False)
    she_biased = _she_tracer(with_bias=True)

    cl_she_she_unbiased = AngularTwoPoint(she_unbiased, she_unbiased).get_Cl(
        ells, 0, ks
    )
    cl_she_she_biased = AngularTwoPoint(she_biased, she_biased).get_Cl(ells, 0, ks)
    cl_pos_she_unbiased = AngularTwoPoint(pos_tracer, she_unbiased).get_Cl(ells, 0, ks)
    cl_pos_she_biased = AngularTwoPoint(pos_tracer, she_biased).get_Cl(ells, 0, ks)

    for i in (1, 2):
        for j in (i, 2):
            np.testing.assert_allclose(
                np.asarray(cl_she_she_biased[("SHE", "SHE", i, j)].array),
                np.asarray(cl_she_she_unbiased[("SHE", "SHE", i, j)].array)
                * (1 + m[i])
                * (1 + m[j]),
                rtol=1e-6,
            )
        np.testing.assert_allclose(
            np.asarray(cl_pos_she_biased[("POS", "SHE", i, i)].array),
            np.asarray(cl_pos_she_unbiased[("POS", "SHE", i, i)].array) * (1 + m[i]),
            rtol=1e-6,
        )


def test_tatt_matches_legacy_nla_end_to_end(cosmo_setup):
    """Strongest available check: with A2=b_TA=0 and z0IA=0.62,
    `ia_model="TATT"` must reproduce `ia_model="NLA"`'s `get_Cl` output
    bit-for-bit - through the *entire* pipeline (two independent code
    paths: `_compute_cl_legacy` vs `_compute_cl_generalized`), not just the
    isolated `get_effective_pk` formula `test_tatt_reduces_to_nla_form_...`
    already checks.

    This caught a real bug during development: `TATTContribution.
    compute_kernel` initially omitted the H(z)/c Jacobian
    `ShearTracer.get_window_IA`'s NLA implementation folds into its window
    - without it, TATT's Cl differed from NLA's by several orders of
    magnitude despite being analytically the same quantity at A2=b_TA=0.

    Tolerance is 5e-3, not exact: the legacy path interpolates `log10(Pk)`
    directly (`Pkl_interp`), the generalized path interpolates
    `log10(|Pk|)` and `sign(Pk)` separately then recombines
    (`Pkl_interp_signed`, needed because TATT's other terms are generically
    signed - see its docstring) - algebraically equivalent when `Pk > 0`
    everywhere (true here), but not bit-identical, since they're genuinely
    different numerical procedures (observed max relative difference
    ~1.6e-3, likely from akima's boundary-derivative estimation not being
    perfectly invariant to the extra sign-array interpolation).
    """
    perturbations, z = cosmo_setup
    n_z_bins = 2
    dndz = np.ones((n_z_bins, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    ells = np.logspace(1.0, np.log10(200), 6)
    ks = np.asarray(perturbations.k)

    nla_tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(n_z_bins),
        ia_model="NLA",
    )
    tatt_tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(n_z_bins, A2IA=0.0, bTA=0.0, z0IA=0.62),
        ia_model="TATT",
        tatt_loop_computer=_StubTATTLoopComputer(perturbations),
    )

    cl_nla = AngularTwoPoint(nla_tracer, nla_tracer).get_Cl(ells, 0, ks)
    cl_tatt = AngularTwoPoint(tatt_tracer, tatt_tracer).get_Cl(ells, 0, ks)

    np.testing.assert_allclose(
        np.asarray(cl_tatt[("SHE", "SHE", 1, 1)].array),
        np.asarray(cl_nla[("SHE", "SHE", 1, 1)].array),
        rtol=5e-3,
    )


def test_tatt_nla_pairing_raises(cosmo_setup):
    """Pairing a TATT tracer with an NLA tracer raises, in either order.
    NLA's amplitude is in its kernel, so TATT cannot combine it with its own
    C1 (it used to reuse its own C1, giving C1_TATT^2 * C1_NLA, #734)."""
    perturbations, z = cosmo_setup
    dndz = np.ones((1, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    nla_tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(1),
        ia_model="NLA",
    )
    tatt_tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(1, A2IA=0.5, bTA=0.3),
        ia_model="TATT",
        tatt_loop_computer=_StubTATTLoopComputer(perturbations),
    )
    ells = np.logspace(1.0, np.log10(200), 6)
    ks = np.asarray(perturbations.k)
    for t1, t2 in ((nla_tracer, tatt_tracer), (tatt_tracer, nla_tracer)):
        with pytest.raises(ValueError, match="cannot be paired with NLAContribution"):
            AngularTwoPoint(t1, t2).get_Cl(ells, 0, ks)


def test_generalized_engine_uses_pcb_like_legacy(cosmo_setup):
    """`PositionsTracer(use_Pcb=True)` x TATT-shear (generalized engine) must
    reproduce `PositionsTracer(use_Pcb=True)` x NLA-shear (legacy path) in
    the A2=b_TA=0 limit, i.e. both engines must pick the same cb x matter
    base spectrum - and that spectrum must actually differ from P_mm.
    Same 5e-3 tolerance as `test_tatt_matches_legacy_nla_end_to_end`.
    """
    perturbations, z = cosmo_setup
    n_z_bins = 2
    dndz = np.ones((n_z_bins, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    ells = np.logspace(1.0, np.log10(200), 6)
    ks = np.asarray(perturbations.k)
    pos_nuisance = {
        **{f"dz_pos_{i + 1}": 0.0 for i in range(n_z_bins)},
        **{f"width_pos_{i + 1}": 1.0 for i in range(n_z_bins)},
        **{f"magnification_bias_{i + 1}": 0.5 for i in range(n_z_bins)},
    }

    def cl(ia_model, use_Pcb):
        pos = PositionsTracer(
            perturbations, dndz, z, "per_bin", pos_nuisance, use_Pcb=use_Pcb
        )
        if ia_model == "TATT":
            shear = ShearTracer(
                perturbations=perturbations,
                dndz=dndz,
                z=z,
                nuisance_params=_shear_nuisance(n_z_bins, A2IA=0.0, bTA=0.0, z0IA=0.62),
                ia_model="TATT",
                tatt_loop_computer=_StubTATTLoopComputer(perturbations),
            )
        else:
            shear = ShearTracer(
                perturbations=perturbations,
                dndz=dndz,
                z=z,
                nuisance_params=_shear_nuisance(n_z_bins),
                ia_model="NLA",
            )
        return np.asarray(AngularTwoPoint(pos, shear).get_Cl_tensor(ells, 0, ks))

    cl_tatt_cb = cl("TATT", use_Pcb=True)
    np.testing.assert_allclose(cl_tatt_cb, cl("NLA", use_Pcb=True), rtol=5e-3)
    assert not np.allclose(cl_tatt_cb, cl("TATT", use_Pcb=False), rtol=1e-4, atol=0.0)


def test_pcb_only_changes_tree_level_tatt_term(cosmo_setup):
    """With `PositionsTracer(use_Pcb=True)` and a TATT shear tracer at
    nonzero A2/b_TA, only the `C1 * P_dd` term of the galaxy-IA effective
    spectrum switches to the cb x matter spectrum; the one-loop terms do not
    depend on the base spectrum.

    Checked exactly on `get_effective_pk`: the generalized engine
    interpolates `log10|P_eff|` of the summed spectrum
    (`Pkl_interp_signed`), so the same identity on the C_ell only holds to
    interpolation accuracy. End to end, the C_ell must still change with
    both `use_Pcb` and A2/b_TA.
    """
    perturbations, z = cosmo_setup
    n_z_bins = 2
    dndz = np.ones((n_z_bins, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    ells = np.logspace(1.0, np.log10(200), 6)
    ks = np.asarray(perturbations.k)
    pos_nuisance = {
        **{f"dz_pos_{i + 1}": 0.0 for i in range(n_z_bins)},
        **{f"width_pos_{i + 1}": 1.0 for i in range(n_z_bins)},
        **{f"magnification_bias_{i + 1}": 0.5 for i in range(n_z_bins)},
    }

    def pos(use_Pcb):
        return PositionsTracer(
            perturbations, dndz, z, "per_bin", pos_nuisance, use_Pcb=use_Pcb
        )

    def shear(A2IA, bTA):
        return ShearTracer(
            perturbations=perturbations,
            dndz=dndz,
            z=z,
            nuisance_params=_shear_nuisance(n_z_bins, A2IA=A2IA, bTA=bTA),
            ia_model="TATT",
            tatt_loop_computer=_StubTATTLoopComputer(perturbations),
        )

    pos_cb, pos_mm = pos(True), pos(False)
    shear_tatt = shear(0.4, -0.83)
    tatt = shear_tatt.ia
    assert isinstance(tatt, TATTContribution)

    bank = SpectraBank.from_perturbations(perturbations, ks, perturbations.z)
    eff_cb = np.asarray(tatt.get_effective_pk(pos_cb.bias, bank))
    eff_mm = np.asarray(tatt.get_effective_pk(pos_mm.bias, bank))
    c1 = np.asarray(tatt._C1(bank.zs))[:, None]
    p_cbxm = np.asarray(bank.base(CB, MATTER))
    p_mm = np.asarray(bank.base(MATTER, MATTER))

    # The loop terms are there, and the same for cb and mm.
    assert not np.allclose(eff_mm, c1 * p_mm, rtol=1e-4, atol=0.0)
    np.testing.assert_allclose(
        eff_cb - eff_mm,
        c1 * (p_cbxm - p_mm),
        rtol=1e-10,
        atol=1e-12 * np.max(np.abs(eff_mm)),
    )

    def cl(tracer1, tracer2):
        return np.asarray(AngularTwoPoint(tracer1, tracer2).get_Cl_tensor(ells, 0, ks))

    cl_cb = cl(pos_cb, shear_tatt)
    assert np.all(np.isfinite(cl_cb))
    assert not np.allclose(cl_cb, cl(pos_mm, shear_tatt), rtol=1e-4, atol=0.0)
    assert not np.allclose(cl_cb, cl(pos_cb, shear(0.0, 0.0)), rtol=1e-4, atol=0.0)


def test_rsd_with_generalized_engine_raises_not_implemented(cosmo_setup):
    perturbations, z = cosmo_setup
    n_z_bins = 1
    dndz = np.ones((n_z_bins, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]

    shear_tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(n_z_bins, A2IA=0.4, bTA=-0.83),
        ia_model="TATT",
        tatt_loop_computer=_StubTATTLoopComputer(perturbations),
    )
    pos_tracer = PositionsTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        galaxy_bias_model="per_bin",
        nuisance_params={
            "dz_pos_1": 0.0,
            "width_pos_1": 1.0,
            "magnification_bias_1": 0.0,
            "b1_photo_bin0": 1.1,
        },
        include_rsd=True,
    )
    ells = np.logspace(1.0, np.log10(200), 6)
    ks = np.asarray(perturbations.k)
    with pytest.raises(NotImplementedError):
        AngularTwoPoint(pos_tracer, shear_tracer).get_Cl(ells, 0, ks)


@pytest.mark.skipif(not _FASTPT_INSTALLED, reason="fast-pt not installed")
def test_pbj_tatt_loop_computer_kernels_finite_and_correctly_shaped(
    linear_perturbations,
):
    """The real FAST-PT backend must return all ten named kernels, each
    finite and shaped like the requested k-grid - `TATTContribution`'s
    `get_effective_pk` relies on this shape contract.
    """
    computer = PBJTATTLoopComputer(linear_perturbations)
    ks = np.logspace(-3, 1, 40)
    zs = np.linspace(0.0, 2.0, 5)
    matter_pk = np.ones((len(zs), len(ks)))  # unused by this computer

    for name in _ALL_KERNELS:
        values = np.asarray(computer.compute(name)(matter_pk, ks, zs))
        assert values.shape == ks.shape, name
        assert np.all(np.isfinite(values)), name


@pytest.mark.skipif(not _FASTPT_INSTALLED, reason="fast-pt not installed")
def test_pbj_tatt_loop_computer_caches_across_kernel_names(linear_perturbations):
    """Ten kernel names share one (expensive) FAST-PT call per k-grid,
    not one FAST-PT call each - `_kernels_for` must be memoized.
    """
    computer = PBJTATTLoopComputer(linear_perturbations)
    ks = np.logspace(-3, 1, 40)
    zs = np.linspace(0.0, 2.0, 5)
    matter_pk = np.ones((len(zs), len(ks)))

    computer.compute(_ALL_KERNELS[0])(matter_pk, ks, zs)
    cached_after_first = computer._cached_kernels
    computer.compute(_ALL_KERNELS[1])(matter_pk, ks, zs)
    assert computer._cached_kernels is cached_after_first


@pytest.mark.skipif(not _FASTPT_INSTALLED, reason="fast-pt not installed")
def test_pbj_tatt_reduces_to_nla_form_when_a2_and_bta_zero(
    cosmo_setup, linear_perturbations
):
    """Same check as `test_tatt_reduces_to_nla_form_when_a2_and_bta_zero`,
    but with the real FAST-PT loop computer - since every kernel term is
    multiplied by a zero amplitude at A2=b_TA=0, the assembled
    P_II/P_deltaI must still collapse to the exact NLA form regardless of
    which backend computed the kernels.
    """
    perturbations, z = cosmo_setup
    dndz = np.ones((1, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]
    tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(1, A2IA=0.0, bTA=0.0),
        ia_model="TATT",
        tatt_loop_computer=PBJTATTLoopComputer(linear_perturbations),
    )
    tatt = tracer.ia

    ks = np.logspace(-3, 1, 20)
    pert_zs = perturbations.z
    matter_pk = perturbations.matter_power_spectrum(pert_zs, ks)

    from cloelib.observables.photo.spectrum_engine import SpectraBank

    bank = SpectraBank(matter_pk, ks, pert_zs)

    p_ii = tatt.get_effective_pk(tatt, bank)
    p_di = tatt.get_effective_pk(tracer.lensing, bank)

    c1 = tatt._C1(pert_zs)[:, None]
    np.testing.assert_allclose(
        np.asarray(p_ii), np.asarray(c1**2 * matter_pk), rtol=1e-10
    )
    np.testing.assert_allclose(np.asarray(p_di), np.asarray(c1 * matter_pk), rtol=1e-10)


@pytest.mark.skipif(not _FASTPT_INSTALLED, reason="fast-pt not installed")
def test_pbj_tatt_generalized_cl_finite_with_real_fastpt(
    cosmo_setup, linear_perturbations
):
    """End-to-end regression test for a real numerical-stability bug found
    while developing `PBJTATTLoopComputer`: the real FAST-PT kernels are
    steep and sign-changing near their k-grid's edges, and the Limber grid
    `k_l = (ell+0.5)/chi` reaches well past that k-grid at the
    low-z/high-ell corner (chi -> 0). Naively extrapolating such a kernel
    there (`Pkl_interp_signed`'s akima extrapolation) sent the interpolated
    log-magnitude to hundreds, overflowing `10**(...)` to +-inf and
    producing a NaN `Cl` - fixed by clamping the query k to the grid's own
    domain before interpolating (see `Pkl_interp_signed`'s docstring in
    `angular_two_point.py`). This test would have caught that bug directly.
    """
    perturbations, z = cosmo_setup
    n_z_bins = 2
    dndz = np.ones((n_z_bins, len(z)))
    dndz /= np.trapezoid(dndz, z, axis=1)[:, None]

    shear_tracer = ShearTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        nuisance_params=_shear_nuisance(n_z_bins, A2IA=0.4, bTA=-0.83),
        ia_model="TATT",
        tatt_loop_computer=PBJTATTLoopComputer(linear_perturbations),
    )
    pos_tracer = PositionsTracer(
        perturbations=perturbations,
        dndz=dndz,
        z=z,
        galaxy_bias_model="per_bin",
        nuisance_params={
            **{f"dz_pos_{i + 1}": 0.0 for i in range(n_z_bins)},
            **{f"width_pos_{i + 1}": 1.0 for i in range(n_z_bins)},
            **{f"magnification_bias_{i + 1}": 0.0 for i in range(n_z_bins)},
            "b1_photo_bin0": 1.1,
            "b1_photo_bin1": 1.4,
        },
    )

    ells = np.logspace(1.0, np.log10(3000), 40)  # wide range - exercises chi~0 edge
    ks = np.asarray(perturbations.k)

    she_she = AngularTwoPoint(shear_tracer, shear_tracer).get_Cl(ells, 0, ks)
    pos_she = AngularTwoPoint(pos_tracer, shear_tracer).get_Cl(ells, 0, ks)

    for key, spectrum in {**she_she, **pos_she}.items():
        arr = np.asarray(spectrum.array)
        assert np.all(np.isfinite(arr)), f"{key} has non-finite values"


@pytest.mark.skipif(not _FASTPT_INSTALLED, reason="fast-pt not installed")
def test_pbj_tatt_resolves_linear_source_from_nonlinear_perturbations(
    linear_perturbations,
):
    """`PBJTATTLoopComputer` must take the *same* `perturbations` object a
    tracer already has - not a separately-tracked linear one - and resolve
    the actual linear source itself via `.linearperturbations` when present
    (every nonlinear backend built from a separate linear one sets it:
    `HMemuNonLinearPerturbations`, `EE2NonLinearPerturbations`,
    `BACCOemuNonLinearPerturbations`, `EmantisFofrNonLinearPerturbations`,
    `JAXNonLinearPerturbations`), accepting the given object directly only
    when it's itself a recognized `*LinearPerturbations` backend (i.e. it's
    actually linear) - and must raise `ValueError` for anything else (PR
    #569 review): a missing `.linearperturbations` attribute does not by
    itself mean the object passed in is linear, so an unrecognized
    nonlinear backend must fail loudly rather than be silently treated as
    linear. Uses lightweight stand-ins rather than a real nonlinear backend
    so this stays fast and independent of which cosmology backends happen
    to be installed.
    """

    class _FakeNonLinear:
        def __init__(self, linear):
            self.linearperturbations = linear

    class _FakeUnrecognizedNonLinear:
        """No `.linearperturbations` and a name that doesn't end in
        `LinearPerturbations`: an unrecognized (e.g. user-defined) nonlinear
        backend (see `spectrum_engine._is_known_linear_perturbations`)."""

    computer_with_nonlinear = PBJTATTLoopComputer(_FakeNonLinear(linear_perturbations))
    assert computer_with_nonlinear.linear_perturbations is linear_perturbations

    computer_with_linear_directly = PBJTATTLoopComputer(linear_perturbations)
    assert computer_with_linear_directly.linear_perturbations is linear_perturbations

    with pytest.raises(ValueError, match="linear matter-power-spectrum source"):
        PBJTATTLoopComputer(_FakeUnrecognizedNonLinear())


@pytest.mark.skipif(not _FASTPT_INSTALLED, reason="fast-pt not installed")
def test_pbj_tatt_uses_camb_nonlinear_linear_source(cosmo_setup):
    """The case PR #569's review flagged: `CAMBNonLinearPerturbations` built
    with `linearperturbations=None` exposes the linear spectra of its own CAMB
    run, which FAST-PT then uses (not the nonlinear Pk).
    """
    perturbations, _ = cosmo_setup  # cosmo_setup's own CAMBNonLinearPerturbations
    assert isinstance(perturbations.linearperturbations, CAMBLinearPerturbations)
    computer = PBJTATTLoopComputer(perturbations)
    assert computer.linear_perturbations is perturbations.linearperturbations


@pytest.mark.skipif(not _FASTPT_INSTALLED, reason="fast-pt not installed")
def test_pbj_tatt_vs_kernels_finite(linear_perturbations):
    """The four velocity-shear kernels are finite and shaped like `ks`."""
    computer = PBJTATTLoopComputer(linear_perturbations)
    ks = np.logspace(-3, 1, 40)
    zs = np.linspace(0.0, 2.0, 5)
    matter_pk = np.ones((len(zs), len(ks)))

    for name in _VS_KERNELS:
        values = np.asarray(computer.compute(name)(matter_pk, ks, zs))
        assert values.shape == ks.shape, name
        assert np.all(np.isfinite(values)), name


@pytest.mark.skipif(not _FASTPT_INSTALLED, reason="fast-pt not installed")
def test_fastpt_P_0tE_normalisation(linear_perturbations):
    """`PBJTATTLoopComputer` rebuilds <delta t_E> from FAST-PT's `P_0tE`,
    assuming P_0tE = 2*P22 + 2*P13 while <delta t_E> = P22 + P13/2. Guard
    that assumption: the P22 it implies must equal 2*(P_F2G2 - P_F2F2) from
    FAST-PT's own t_ij tables, which its `P_tEtE` is built from.

    The 2*P13 is a known FAST-PT 4.1.1 bug (see the comment in
    `PBJTATTLoopComputer._kernels_for`). If this test fails after a
    FAST-PT upgrade, the upstream fix (P_0tE = 2*P22 + P13) has most likely
    landed: drop the P13 subtraction there and here, then bump the pin.
    """
    import fastpt
    from fastpt.IA.IA_ct import P_IA_13F, P_IA_13G

    k = np.logspace(-3, 1, 400)
    p = np.reshape(linear_perturbations.matter_power_spectrum(np.array([0.0]), k), -1)
    f = fastpt.FASTPT(k, low_extrap=-5, high_extrap=3, n_pad=len(k))
    p0te = f.IA_ct(p, P_window=None, C_window=0.75)[0]
    p22 = 0.5 * p0te - (P_IA_13G(k, p) - P_IA_13F(k, p))

    def table(x):
        return f._apply_extrapolation(
            f.J_k_tensor(p, x, P_window=None, C_window=0.75)[0]
        )

    expected = 2 * (table(f.X_IA_tij_F2G2) - table(f.X_IA_tij_F2F2))
    mid = (k > 1e-2) & (k < 1.0)
    np.testing.assert_allclose(
        p22[mid], expected[mid], rtol=0, atol=1e-3 * np.max(np.abs(expected[mid]))
    )


@pytest.mark.skipif(not _FASTPT_INSTALLED, reason="fast-pt not installed")
def test_pbj_tatt_warns_for_unverified_fastpt_version(
    linear_perturbations, monkeypatch
):
    """The P_0tE correction is only verified for fast-pt 4.1.1: a `UserWarning`
    when the velocity-shear kernel is requested with any other version, none
    with 4.1.1 or for the plain TATT kernels."""
    import warnings

    import fastpt

    computer = PBJTATTLoopComputer(linear_perturbations)

    def unverified_warnings(name):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            computer.compute(name)
        return [w for w in caught if "only verified" in str(w.message)]

    monkeypatch.setattr(fastpt, "__version__", "4.1.1")
    assert not unverified_warnings("tatt_0_tE")

    monkeypatch.setattr(fastpt, "__version__", "4.2.0")
    assert not unverified_warnings("tatt_A_0_0E")
    with pytest.warns(UserWarning, match="fast-pt 4.2.0 is installed"):
        computer.compute("tatt_0_tE")
