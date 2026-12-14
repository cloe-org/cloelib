"""Integration tests of the Weyl photo tracers through `AngularTwoPoint`,
Limber and beyond-Limber.

Built from the JAX backend (no external code), with massless neutrinos so that
the growth is scale-independent, and a small fake T-tilde dataset as in
`test_nonlimber_cl.py`: the beyond-Limber checks compare two calculations on
the same matrices, so the matrices need not be physical.

- The Weyl GC and GGL tracers with RSD produce finite Cl of the expected shape,
  in Limber and beyond-Limber.
- With zero galaxy and magnification bias (RSD only), the Weyl RSD Cl match the
  standard ones: for GC in Limber and beyond-Limber, for GGL in Limber.
- PositionsTracer x ShearTracer with NLA equals the sum of the lensing-only and
  the ShearTracer_IAOnly Cl.
- AngularTwoPoint refuses the Weyl tracers outside their intended pairs, and a
  Weyl GGL x ShearTracer pair gives the same Cl in either order.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cloelib.auxiliary.chebyshev import chebyshev_points_interval
from cloelib.auxiliary.t_tildes import NonLimberGrid, TTildeStore, directory_name
from cloelib.cosmology.jax_cosmology import (
    JAXBackground,
    JAXNonLinearPerturbations,
)
from cloelib.cosmology.Weyl_cosmology import (
    WeylLinearPerturbations,
    WeylNonLinearPerturbations,
)
from cloelib.observables.photo import PositionsTracer, ShearTracer
from cloelib.observables.photo.positions_Weyl import (
    PositionsTracer_Weyl_GC,
    PositionsTracer_Weyl_GGL,
    ShearTracer_IAOnly,
)
from cloelib.summary_statistics import angular_two_point
from cloelib.summary_statistics.angular_two_point import AngularTwoPoint

jax.config.update("jax_enable_x64", True)

Z_INI = 4.0
Z_PK = jnp.linspace(0.0, 4.5, 80)
KS = jnp.logspace(-4, 1, 120)
Z_TRACER = jnp.linspace(0.05, 1.5, 120)
FAKE_ELLS = np.array([2.0, 14.3, 97.1])
N_CHI, N_R, N_CHEB = 24, 8, 9
T_NAMES = (
    "T_2_00",
    "T_2_02",
    "T_2_20",
    "T_2_22",
    "T_0_00",
    "T_0_02",
    "T_0_20",
    "T_minus2_00",
)


@pytest.fixture(scope="module")
def nonlinear():
    """JAX backend, evaluated on the fly: set the grids the wrappers read."""
    background = JAXBackground(
        H0=67.7,
        Omega_b0=0.05,
        Omega_cdm0=0.25,
        Omega_k0=0.0,
        As=2e-9,
        ns=0.96,
        mnu=0.0,
        w0=-1.0,
        wa=0.0,
        gamma_MG=0.0,
        N_mnu=0,
    )
    nonlinear = JAXNonLinearPerturbations(background)
    for p in (nonlinear, nonlinear.linearperturbations):
        p.z, p.k = Z_PK, KS
    return nonlinear


@pytest.fixture(scope="module")
def weyl(nonlinear):
    lin = WeylLinearPerturbations(nonlinear.linearperturbations, Z_TRACER, Z_INI)
    return WeylNonLinearPerturbations(nonlinear, lin, Z_TRACER)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    grid = NonLimberGrid(
        ells=jnp.array(FAKE_ELLS),
        chi=jnp.linspace(100.0, 2000.0, N_CHI),
        R=jnp.linspace(0.3, 1.0, N_R),
        k_cheb=chebyshev_points_interval(N_CHEB - 1, -3.0, 0.0),
        w_chi=jnp.linspace(1.0, 2.0, N_CHI),
        w_R=jnp.linspace(0.5, 1.0, N_R),
    )
    path = tmp_path_factory.mktemp("t_tildes")
    rng = np.random.default_rng(0)
    for name in T_NAMES:
        folder = path / directory_name(name)
        folder.mkdir()
        for ell in FAKE_ELLS:
            np.save(
                folder / f"T_tilde_l_{ell:.1f}.npy",
                rng.normal(size=(1, N_CHI, N_R, N_CHEB)),
            )
    return TTildeStore(path, grid=grid)


def _dndz():
    dndz = jnp.exp(
        -0.5 * ((Z_TRACER[None, :] - jnp.array([0.4, 0.8])[:, None]) / 0.1) ** 2
    )
    return dndz / jnp.trapezoid(dndz, Z_TRACER, axis=1)[:, None]


# Zero galaxy and magnification bias: only RSD contributes.
COMMON = {
    **{f"dz_pos_{i + 1}": 0.0 for i in range(2)},
    **{f"width_pos_{i + 1}": 1.0 for i in range(2)},
    **{f"magnification_bias_{i + 1}": 0.0 for i in range(2)},
}


def _weyl_gc(perturbations, bhat=(0.0, 0.0)):
    nuisance = COMMON | {f"bhat_bin{i}": b for i, b in enumerate(bhat)}
    return PositionsTracer_Weyl_GC(
        perturbations, _dndz(), Z_TRACER, nuisance, include_rsd=True
    )


def _standard(perturbations):
    nuisance = COMMON | {f"b1_photo_bin{i}": 0.0 for i in range(2)}
    return PositionsTracer(
        perturbations, _dndz(), Z_TRACER, "per_bin", nuisance, include_rsd=True
    )


SHEAR = {
    **{f"multiplicative_bias_{i + 1}": 0.01 for i in range(2)},
    **{f"dz_shear_{i + 1}": 0.0 for i in range(2)},
    **{f"width_shear_{i + 1}": 1.0 for i in range(2)},
    "AIA": 1.5,
    "CIA": 0.0134,
    "EtaIA": 1.0,
}


def _weyl_ggl(perturbations):
    nuisance = COMMON | {f"bhat_bin{i}": b for i, b in enumerate((1.2, 1.5))}
    nuisance |= {f"magnification_bias_{i + 1}": 0.5 for i in range(2)}
    jhat = {f"Jhat_bin{i}": j for i, j in enumerate((0.3, 0.4))}
    return PositionsTracer_Weyl_GGL(
        perturbations, _dndz(), Z_TRACER, nuisance, jhat, include_rsd=True
    )


def _weyl_ggl_rsd_only(perturbations):
    nuisance = COMMON | {f"bhat_bin{i}": 0.0 for i in range(2)}
    jhat = {f"Jhat_bin{i}": 1.0 for i in range(2)}
    return PositionsTracer_Weyl_GGL(
        perturbations, _dndz(), Z_TRACER, nuisance, jhat, include_rsd=True
    )


def _positions_with_bias(perturbations):
    nuisance = COMMON | {f"b1_photo_bin{i}": b for i, b in enumerate((1.2, 1.5))}
    nuisance |= {f"magnification_bias_{i + 1}": 0.5 for i in range(2)}
    return PositionsTracer(
        perturbations, _dndz(), Z_TRACER, "per_bin", nuisance, include_rsd=True
    )


@pytest.mark.parametrize("ell_nonlimber_max", [None, float(FAKE_ELLS[1])])
def test_weyl_gc_with_rsd_runs(weyl, store, monkeypatch, ell_nonlimber_max):
    """Weyl GC with RSD through AngularTwoPoint, Limber and beyond-Limber."""
    monkeypatch.setattr(angular_two_point, "default_t_tildes", lambda: store)
    g = _weyl_gc(weyl, bhat=(1.2, 1.5))
    ells = jnp.array([2.0, 5.0, 14.3, 100.0])
    cl = AngularTwoPoint(g, g, ell_nonlimber_max=ell_nonlimber_max).get_Cl_tensor(
        ells, None, KS
    )
    assert cl.shape == (len(ells), 2, 2)
    assert np.all(np.isfinite(cl))


def test_weyl_rsd_beyond_limber_matches_standard(weyl, nonlinear, store):
    """Beyond-Limber RSD Cl: the Weyl one (linear spectra at z_ini, kernels times
    the growth since z_ini) equals the standard one (linear spectra at z).

    The tolerance covers the interpolation of the standard transfer function
    between the fake chi nodes (the Weyl one is the same at every chi).
    """
    out = {}
    for label, g in (("weyl", _weyl_gc(weyl)), ("std", _standard(nonlinear))):
        two_point = AngularTwoPoint(g, g)
        out[label] = two_point._nonlimber_cl(two_point._linear_bank(KS, t_tildes=store))
    assert not np.allclose(out["std"], 0.0)
    np.testing.assert_allclose(out["weyl"], out["std"], rtol=1e-3)


def test_weyl_gc_rsd_limber_matches_standard(weyl, nonlinear):
    """Limber GC RSD Cl: the Weyl ones (nonlinear spectra at z_ini, growth since
    z_ini in each window) equal the standard ones (spectra at z)."""
    ells = jnp.array([2.0, 10.0, 100.0, 1000.0])
    cl = {}
    for label, g in (("weyl", _weyl_gc(weyl)), ("std", _standard(nonlinear))):
        cl[label] = AngularTwoPoint(g, g).get_Cl_tensor(ells, None, KS)
    np.testing.assert_allclose(cl["weyl"], cl["std"], rtol=5e-3)


def test_weyl_ggl_rsd_limber_matches_standard(weyl, nonlinear):
    """Limber GGL RSD x lensing Cl: the Weyl ones (nonlinear spectra at z_ini,
    squared growth since z_ini in the RSD window) equal the standard ones."""
    ells = jnp.array([2.0, 10.0, 100.0, 1000.0])
    cl = {}
    for label, positions, perturbations in (
        ("weyl", _weyl_ggl_rsd_only(weyl), weyl),
        ("std", _standard(nonlinear), nonlinear),
    ):
        shear = ShearTracer(perturbations, _dndz(), Z_TRACER, SHEAR, ia_model=None)
        cl[label] = AngularTwoPoint(positions, shear).get_Cl_tensor(ells, None, KS)
    np.testing.assert_allclose(cl["weyl"], cl["std"], rtol=5e-3)


@pytest.mark.parametrize("ell_nonlimber_max", [None, float(FAKE_ELLS[1])])
def test_weyl_ggl_with_shear_runs(weyl, store, monkeypatch, ell_nonlimber_max):
    """Weyl GGL (with RSD and magnification) x lensing-only ShearTracer through
    AngularTwoPoint, Limber and beyond-Limber."""
    monkeypatch.setattr(angular_two_point, "default_t_tildes", lambda: store)
    shear = ShearTracer(weyl, _dndz(), Z_TRACER, SHEAR, ia_model=None)
    ells = jnp.array([2.0, 5.0, 14.3, 100.0])
    cl = AngularTwoPoint(
        _weyl_ggl(weyl), shear, ell_nonlimber_max=ell_nonlimber_max
    ).get_Cl_tensor(ells, None, KS)
    assert cl.shape == (len(ells), 2, 2)
    assert np.all(np.isfinite(cl))
    assert not np.allclose(cl, 0.0)


@pytest.mark.parametrize("ell_nonlimber_max", [None, float(FAKE_ELLS[1])])
def test_ia_only_completes_lensing_only(
    nonlinear, store, monkeypatch, ell_nonlimber_max
):
    """Positions x ShearTracer with NLA = Positions x ShearTracer without IA
    + Positions x ShearTracer_IAOnly, Limber and beyond-Limber."""
    monkeypatch.setattr(angular_two_point, "default_t_tildes", lambda: store)
    positions = _positions_with_bias(nonlinear)
    ells = jnp.array([2.0, 5.0, 14.3, 100.0, 500.0])

    def cl(shear):
        two_point = AngularTwoPoint(
            positions, shear, ell_nonlimber_max=ell_nonlimber_max
        )
        return two_point.get_Cl_tensor(ells, None, KS)

    args = (nonlinear, _dndz(), Z_TRACER, SHEAR)
    full = cl(ShearTracer(*args, ia_model="NLA"))
    lensing = cl(ShearTracer(*args, ia_model=None))
    ia = cl(ShearTracer_IAOnly(*args, ia_model="NLA"))

    assert not np.allclose(ia, 0.0)
    np.testing.assert_allclose(lensing + ia, full, rtol=1e-10, atol=1e-30)


@pytest.mark.parametrize(
    ("name1", "name2"), [("weyl_gc", "positions"), ("weyl_ggl", "ia_only")]
)
def test_weyl_tracer_forbidden_pairs(weyl, nonlinear, name1, name2):
    """get_Cl refuses the Weyl tracers outside their intended pairs, in either
    order. The allowed pairs run in the other tests."""
    args = (weyl, _dndz(), Z_TRACER, SHEAR)
    tracers = {
        "weyl_gc": _weyl_gc(weyl),
        "weyl_ggl": _weyl_ggl(weyl),
        "positions": _positions_with_bias(nonlinear),
        "ia_only": ShearTracer_IAOnly(*args, ia_model="NLA"),
    }
    ells = jnp.array([100.0, 500.0])
    for t1, t2 in ((tracers[name1], tracers[name2]), (tracers[name2], tracers[name1])):
        with pytest.raises(ValueError, match="can only be combined"):
            AngularTwoPoint(t1, t2).get_Cl(ells, None, KS)


def test_weyl_ggl_tracer_order(weyl, nonlinear):
    """Weyl GGL x ShearTracer: the same Cl in either order with a shared Weyl
    perturbations object, and an error with a standard one (which would give
    P(z) instead of P(z_ini) when the shear tracer comes first)."""
    ggl = _weyl_ggl(weyl)
    ells = jnp.array([100.0, 500.0])
    shear = ShearTracer(weyl, _dndz(), Z_TRACER, SHEAR, ia_model=None)
    cl_12 = AngularTwoPoint(ggl, shear).get_Cl_tensor(ells, None, KS)
    cl_21 = AngularTwoPoint(shear, ggl).get_Cl_tensor(ells, None, KS)
    np.testing.assert_allclose(cl_21, jnp.swapaxes(cl_12, 1, 2), rtol=1e-10)

    shear_std = ShearTracer(nonlinear, _dndz(), Z_TRACER, SHEAR, ia_model=None)
    for t1, t2 in ((ggl, shear_std), (shear_std, ggl)):
        with pytest.raises(ValueError, match="same perturbations object"):
            AngularTwoPoint(t1, t2).get_Cl(ells, None, KS)
