import numpy as np
import pytest
import jax
import jax.numpy as jnp
from scipy.special import j0, jv
from cosmolib.data import AngularPowerSpectrum, TwoPointCorrelationFunction

from cloelib.utils.math_functions import quadrature_weights, simpsons_weights_jit
from cloelib.summary_statistics.angular_two_point import (
    AngularTwoPoint,
    get_cosebis_from_cl,
    get_cosebis_from_2pcf,
)

pytest.importorskip("pylevin")
pytest.importorskip("mpmath")
from cloelib.auxiliary.cosebi_helpers import (  # noqa: E402
    get_T_plus_minus,
    get_W_ell,
    get_roots_and_norms,
    tm,
    tp,
)

jax.config.update("jax_enable_x64", True)

N_MODES = 3
KEY = ("SHE", "SHE", 1, 1)
THETA = np.radians(np.geomspace(1.0, 400.0, 400) / 60)
ELLS_LIN = np.arange(1, 5001).astype(float)
ELLS_LOG = np.geomspace(1, 5000, 2000)
ELLS_NODES = np.geomspace(1, 5000, 64)


def cl_ee(ells):
    """Toy E-mode spectrum, damped so the Hankel transforms converge."""
    return 1e-9 * (ells / 100.0) ** -1.2 * np.exp(-((ells / 1000.0) ** 2))


def cl_signed(ells):
    """Toy spectrum negative for 300 < ell < 2000, like a shear cross-spectrum with IA."""
    return cl_ee(ells) * (1 - ells / 300.0) * (1 - ells / 2000.0)


def cosebis_from_cl(ells, cl=cl_ee, ell_cl=None):
    # Integrated on `ells`; with `ell_cl`, the spectrum is given there and interpolated
    ell_cl = ells if ell_cl is None else ell_cl
    w_ell = get_W_ell(THETA, N_MODES, ells, 4)
    arr = jnp.zeros((2, 2, ell_cl.size)).at[0, 0].set(cl(ell_cl))
    cells = {KEY: AngularPowerSpectrum(array=arr, ell=jnp.asarray(ell_cl))}
    ns = jnp.arange(1, N_MODES + 1)
    return get_cosebis_from_cl(cells, jnp.asarray(ells), w_ell, ns)[KEY]


@pytest.fixture(scope="module")
def cosebis_lin():
    return cosebis_from_cl(ELLS_LIN)


@pytest.fixture(scope="module")
def xi_and_kernels():
    """xi_+/- of the toy spectrum and the T_+/- kernels on THETA."""
    ells = ELLS_LIN
    lt = np.outer(THETA, ells)
    weight = ells * cl_ee(ells) / (2 * np.pi)
    xi_plus = j0(lt) @ weight
    xi_minus = jv(4, lt) @ weight

    T_plus, T_minus = get_T_plus_minus(THETA, N_MODES)
    return xi_plus, xi_minus, T_plus, T_minus


def test_T_plus_minus_match_mpmath():
    # Float64 Chebyshev kernels against the full-precision mpmath expressions
    theta = np.radians(np.geomspace(0.5, 300.0, 50) / 60)
    nmax = 15
    T_plus, T_minus = get_T_plus_minus(theta, nmax)
    assert T_plus.shape == T_minus.shape == (nmax + 1, theta.size)
    np.testing.assert_array_equal(T_plus[0], 0)
    rn, nn, coeff_j = get_roots_and_norms(theta[-1], theta[0], nmax)
    for n in (1, 7, nmax):
        ref_p = np.array([float(v) for v in tp(n, theta, theta[0], nn, rn)])
        ref_m = np.array([float(v) for v in tm(n, theta, theta[0], nn, coeff_j)])
        np.testing.assert_allclose(
            T_plus[n], ref_p, rtol=0, atol=1e-12 * np.abs(ref_p).max()
        )
        np.testing.assert_allclose(
            T_minus[n], ref_m, rtol=0, atol=1e-12 * np.abs(ref_m).max()
        )


def test_quadrature_weights():
    # Unit spacing reproduces the plain Simpson weights
    x = np.arange(1, 101).astype(float)
    np.testing.assert_array_equal(quadrature_weights(x), simpsons_weights_jit(100))

    f = lambda x: x**-1.5  # noqa: E731
    exact = lambda a, b: 2 * (a**-0.5 - b**-0.5)  # noqa: E731
    for x, rel in [
        (np.linspace(1, 100, 1001), 1e-5),  # linear: Simpson
        (np.geomspace(1, 100, 1001), 1e-5),  # logarithmic: Simpson in ln x
        (np.sort(np.random.default_rng(0).uniform(1, 100, 5000)), 1e-3),  # trapezoid
    ]:
        integral = np.dot(quadrature_weights(x), f(x))
        assert integral == pytest.approx(exact(x[0], x[-1]), rel=rel)


def test_cosebis_from_cl_independent_of_ell_grid(cosebis_lin):
    cosebis_log = cosebis_from_cl(ELLS_LOG)
    np.testing.assert_allclose(
        cosebis_log.array[0, 0], cosebis_lin.array[0, 0], rtol=1e-4
    )


@pytest.mark.parametrize("cl", [cl_ee, cl_signed])
def test_cosebis_from_interpolated_cl(cl):
    # C_ell at 64 log-spaced nodes, interpolated onto the integration grid
    exact = cosebis_from_cl(ELLS_LIN, cl).array[0, 0]
    interp = cosebis_from_cl(ELLS_LIN, cl, ell_cl=ELLS_NODES).array[0, 0]
    np.testing.assert_allclose(interp, exact, rtol=0, atol=1e-4 * np.abs(exact).max())


class _ToyAngularTwoPoint(AngularTwoPoint):
    """AngularTwoPoint with the toy spectrum `cl_ee` as its C_ell (no tracers)."""

    def __init__(self):
        self.requested_ells = []

    def get_Cl(self, ells, nl, ks):
        self.requested_ells.append(np.asarray(ells))
        arr = jnp.zeros((2, 2, len(ells))).at[0, 0].set(cl_ee(np.asarray(ells)))
        return {KEY: AngularPowerSpectrum(array=arr, ell=jnp.asarray(ells))}


def test_get_cosebis_interpolation_options(cosebis_lin):
    """`n_ell_interp` and `ells_interpolation` both compute the C_ell on the
    nodes only; the same nodes give the same COSEBIs."""
    w_ell = get_W_ell(THETA, N_MODES, ELLS_LIN, 4)
    ns = jnp.arange(1, N_MODES + 1)
    nodes = np.geomspace(ELLS_LIN[0], ELLS_LIN[-1], 64)
    nodes[0], nodes[-1] = ELLS_LIN[0], ELLS_LIN[-1]

    def cosebis(**kwargs):
        two_point = _ToyAngularTwoPoint()
        out = two_point.get_cosebis(ELLS_LIN, 0, None, w_ell, ns, **kwargs)
        return two_point.requested_ells, np.asarray(out[KEY].array[0, 0])

    requested, from_count = cosebis(n_ell_interp=64)
    np.testing.assert_array_equal(requested[0], nodes)
    requested, from_nodes = cosebis(ells_interpolation=nodes)
    np.testing.assert_array_equal(requested[0], nodes)
    np.testing.assert_array_equal(from_count, from_nodes)
    exact = np.asarray(cosebis_lin.array[0, 0])
    np.testing.assert_allclose(from_nodes, exact, rtol=0, atol=1e-4 * abs(exact).max())

    with pytest.raises(ValueError, match="not both"):
        cosebis(n_ell_interp=64, ells_interpolation=nodes)


def test_cosebis_from_cl_thetas_in_arcmin(cosebis_lin):
    # Same unit as the Euclid LE3 products read by euclidlib
    assert cosebis_lin.thmin == pytest.approx(1.0)
    assert cosebis_lin.thmax == pytest.approx(400.0)


def test_cosebis_from_2pcf_matches_cl(cosebis_lin, xi_and_kernels):
    xi_plus, xi_minus, T_plus, T_minus = xi_and_kernels
    arr = jnp.zeros((2, 2, THETA.size)).at[0, 0].set(xi_plus).at[1, 1].set(xi_minus)
    twopcf = {
        KEY: TwoPointCorrelationFunction(array=arr, theta=jnp.asarray(THETA)),
        ("POS", "POS", 1, 1): TwoPointCorrelationFunction(
            array=jnp.asarray(xi_plus), theta=jnp.asarray(THETA)
        ),
    }
    out = get_cosebis_from_2pcf(
        twopcf, jnp.asarray(THETA), T_plus, T_minus, jnp.arange(1, N_MODES + 1)
    )

    # Only SHE-SHE pairs are processed
    assert list(out) == [KEY]
    cosebi = out[KEY]
    assert cosebi.array.shape == (2, 2, N_MODES)
    np.testing.assert_array_equal(cosebi.mode, np.arange(1, N_MODES + 1))
    assert cosebi.thmin == pytest.approx(1.0)  # arcmin
    assert cosebi.thmax == pytest.approx(400.0)

    # Real- and harmonic-space routes agree; no B-modes from a pure E spectrum
    ee = np.asarray(cosebi.array[0, 0])
    np.testing.assert_allclose(ee, cosebis_lin.array[0, 0], rtol=1e-4)
    np.testing.assert_allclose(np.asarray(cosebi.array[1, 1]) / ee, 0, atol=1e-4)
