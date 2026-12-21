import numpy as onp
import pytest
from scipy.special import eval_jacobi, eval_legendre

from cloelib.summary_statistics import angular_correlation_function_wigner


def test_wigner_cache():
    beta = 1.0
    ell = 200

    assert angular_correlation_function_wigner.d_0_0_ell(
        beta, ell
    ) == angular_correlation_function_wigner._d_0_0_ell_compute(beta, ell)
    assert angular_correlation_function_wigner.d_2_0_ell(
        beta, ell
    ) == angular_correlation_function_wigner._d_2_0_ell_compute(beta, ell)
    assert angular_correlation_function_wigner.d_2_2_ell(
        beta, ell
    ) == angular_correlation_function_wigner._d_2_2_ell_compute(beta, ell)
    assert angular_correlation_function_wigner.d_2_m2_ell(
        beta, ell
    ) == angular_correlation_function_wigner._d_2_m2_ell_compute(beta, ell)


def _d_reference(element, beta, ell):
    """Wigner small-d elements from their Jacobi-polynomial representation."""
    c, s, x = onp.cos(beta / 2), onp.sin(beta / 2), onp.cos(beta)
    k = ell - 2
    if element == "d_0_0":
        return eval_legendre(ell, x)
    if element == "d_2_2":
        return c**4 * eval_jacobi(k, 0, 4, x)
    if element == "d_2_m2":
        return s**4 * eval_jacobi(k, 4, 0, x)
    if element == "d_2_0":
        norm = onp.sqrt((ell + 2) * (ell + 1) / (ell * (ell - 1)))
        return norm * s**2 * c**2 * eval_jacobi(k, 2, 2, x)
    raise ValueError(element)


@pytest.mark.parametrize("element", ["d_0_0", "d_2_2", "d_2_m2", "d_2_0"])
def test_wigner_vmap_against_jacobi(element):
    # arcmin-scale angles used for 2PCFs, and multipoles beyond 30000
    theta = onp.radians(onp.geomspace(0.5, 300.0, 7) / 60)
    ells = onp.arange(2, 40001)
    ells_check = onp.array([2, 3, 4, 10, 200, 2999, 29999, 30000, 35000, 40000])

    d_vmap = getattr(angular_correlation_function_wigner, f"{element}_vmap")
    d = onp.asarray(d_vmap(theta, ells))
    assert d.shape == (len(theta), len(ells))

    ref = _d_reference(element, theta[:, None], ells_check[None, :])
    onp.testing.assert_allclose(d[:, ells_check - 2], ref, rtol=0, atol=1e-10)

    # selecting a non-contiguous subset of multipoles gives the same values
    d_subset = onp.asarray(d_vmap(theta, ells_check))
    onp.testing.assert_allclose(d_subset, d[:, ells_check - 2], rtol=0, atol=0)


@pytest.mark.parametrize("element", ["d_0_0", "d_2_2", "d_2_m2", "d_2_0"])
def test_wigner_ell_matches_vmap(element):
    theta = onp.array([0.01, 0.5, 1.0])
    ells = onp.arange(2, 301)
    d_vmap = getattr(angular_correlation_function_wigner, f"{element}_vmap")(
        theta, ells
    )
    d_ell = getattr(angular_correlation_function_wigner, f"_{element}_ell_compute")
    for ell in [2, 3, 4, 57, 300]:
        onp.testing.assert_allclose(
            onp.asarray(d_ell(theta, ell)), d_vmap[:, ell - 2], rtol=1e-12, atol=1e-14
        )


class _AnalyticTwoPoint:
    """Minimal AngularTwoPoint stand-in with a smooth analytic Cl (2 x 2 bins)."""

    def __init__(self, tracer1, tracer2):
        self.tracer1 = tracer1
        self.tracer2 = tracer2

    def get_Cl(self, ells, nl, ks):
        ells = onp.asarray(ells, dtype=float)
        shape = 1e-9 * (ells / 100.0) ** -1.2 / (1.0 + (ells / 3000.0) ** 2)
        amplitude = onp.array([[1.0, 0.5], [0.5, 2.0]])
        self.C_ell_calc = shape[:, None, None] * amplitude[None]
        return {}


@pytest.mark.parametrize(
    "interp_kwargs",
    [{"n_ell_interp": 120}, {"ells_interpolation": onp.geomspace(2, 19999, 120)}],
    ids=["n_ell_interp", "ells_interpolation"],
)
@pytest.mark.parametrize(
    "tracer_types",
    [("POS", "POS"), ("SHE", "POS"), ("SHE", "SHE")],
)
def test_wigner_xi_n_ell_interp(tracer_types, interp_kwargs):
    from cloelib.observables.photo import PositionsTracer, ShearTracer

    cls = {"POS": PositionsTracer, "SHE": ShearTracer}
    tracer1, tracer2 = (cls[t].__new__(cls[t]) for t in tracer_types)
    ells = onp.arange(2, 20000)
    theta = onp.radians(onp.geomspace(5.0, 100.0, 10) / 60)

    def xi(**kwargs):
        acf = angular_correlation_function_wigner.AngularCorrelationFunctionWigner(
            _AnalyticTwoPoint(tracer1, tracer2), ells, None, **kwargs
        )
        return acf.get_xi(theta)

    xi_exact, xi_interp = xi(), xi(**interp_kwargs)
    assert xi_exact.keys() == xi_interp.keys()
    for key in xi_exact:
        exact, interp = onp.asarray(xi_exact[key]), onp.asarray(xi_interp[key])
        onp.testing.assert_allclose(interp, exact, rtol=0, atol=1e-4 * abs(exact).max())


def test_wigner_cl_is_the_shared_interpolation():
    """The 2PCF interpolates C_ell with the helper the COSEBIs use: same C_ell
    for the same nodes, and `n_ell_interp` is the same as the equivalent
    `ells_interpolation`."""
    from cloelib.observables.photo import ShearTracer
    from cloelib.utils.cl_interpolation import interp_cl_log_ell

    tracer = ShearTracer.__new__(ShearTracer)
    ells = onp.arange(2, 20000)
    nodes = onp.geomspace(2, 19999, 64)
    nodes[0], nodes[-1] = 2, 19999

    def cl(**kwargs):
        acf = angular_correlation_function_wigner.AngularCorrelationFunctionWigner(
            _AnalyticTwoPoint(tracer, tracer), ells, None, **kwargs
        )
        return onp.asarray(acf._get_Cl())

    two_point = _AnalyticTwoPoint(tracer, tracer)
    two_point.get_Cl(nodes, 0, None)
    # COSEBI layout: ell on the last axis
    shared = interp_cl_log_ell(ells, nodes, onp.moveaxis(two_point.C_ell_calc, 0, -1))
    from_nodes = cl(ells_interpolation=nodes)
    onp.testing.assert_allclose(from_nodes, onp.moveaxis(shared, -1, 0), rtol=1e-12)
    onp.testing.assert_array_equal(cl(n_ell_interp=64), from_nodes)

    with pytest.raises(ValueError, match="not both"):
        cl(n_ell_interp=64, ells_interpolation=nodes)


def test_cosine_taper():
    ells = onp.arange(2, 101)
    W = onp.asarray(angular_correlation_function_wigner._cosine_taper(ells, 50))
    onp.testing.assert_array_equal(W[ells <= 50], 1.0)
    assert W[-1] == pytest.approx(0.0, abs=1e-15)
    assert onp.all(onp.diff(W) <= 0)
    assert W[ells == 75][0] == pytest.approx(0.5)


@pytest.mark.parametrize("n_ell_interp", [None, 120])
def test_wigner_xi_taper_improves_convergence(n_ell_interp):
    """Tapered xi with a modest lmax is closer to a high-lmax reference than a sharp cut."""
    from cloelib.observables.photo import ShearTracer

    tracer = ShearTracer.__new__(ShearTracer)
    theta = onp.radians(onp.geomspace(5.0, 100.0, 10) / 60)

    def xi_plus(lmax, ell_taper_start=None):
        acf = angular_correlation_function_wigner.AngularCorrelationFunctionWigner(
            _AnalyticTwoPoint(tracer, tracer),
            onp.arange(2, lmax + 1),
            None,
            n_ell_interp=n_ell_interp,
            ell_taper_start=ell_taper_start,
        )
        return onp.asarray(acf.get_xi(theta)[("SHE", "SHE", 1, 1)])[0, 0]

    ref = xi_plus(60000)
    err_sharp = abs(xi_plus(10000) - ref).max()
    err_taper = abs(xi_plus(20000, ell_taper_start=10000) - ref).max()
    assert err_taper < 0.1 * err_sharp


def test_wigner_taper_start_validation():
    from cloelib.observables.photo import ShearTracer

    tracer = ShearTracer.__new__(ShearTracer)
    with pytest.raises(ValueError, match="ell_taper_start"):
        angular_correlation_function_wigner.AngularCorrelationFunctionWigner(
            _AnalyticTwoPoint(tracer, tracer),
            onp.arange(2, 1000),
            None,
            ell_taper_start=1000,
        )
