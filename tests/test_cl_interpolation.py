"""Tests for `cloelib.utils.cl_interpolation`, the C_ell interpolation shared by
the 2PCF (`AngularCorrelationFunctionWigner`) and the COSEBIs (`get_cosebis`).

Pure array tests on toy spectra, no cosmology. Each observable keeps its own
end-to-end accuracy test (`test_summary_statistics.py`, `test_cosebis.py`).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cloelib.utils.cl_interpolation import ell_interpolation_nodes, interp_cl_log_ell

jax.config.update("jax_enable_x64", True)

ELLS = np.arange(2, 20001).astype(float)


def cl_signed(ells):
    """Smooth toy spectrum, negative for 300 < ell < 2000 (as with IA)."""
    shape = 1e-9 * (ells / 100.0) ** -1.2 / (1.0 + (ells / 3000.0) ** 2)
    return shape * (1 - ells / 300.0) * (1 - ells / 2000.0)


def test_reproduces_the_nodes():
    nodes = np.geomspace(2.0, 1e4, 50)
    cl_nodes = np.stack([nodes**-1.0, -(nodes**-1.5)], axis=-1)  # signed spectrum
    np.testing.assert_allclose(
        interp_cl_log_ell(nodes, nodes, cl_nodes, axis=0), cl_nodes, rtol=1e-10
    )
    np.testing.assert_allclose(
        interp_cl_log_ell(nodes, nodes, cl_nodes.T), cl_nodes.T, rtol=1e-10
    )


def test_accurate_for_signed_spectra():
    nodes = ell_interpolation_nodes(ELLS, n_ell_interp=64)
    exact = cl_signed(ELLS)
    assert np.any(np.diff(np.sign(exact)) != 0)
    out = interp_cl_log_ell(ELLS, nodes, cl_signed(nodes))
    np.testing.assert_allclose(out, exact, rtol=0, atol=1e-4 * np.abs(exact).max())


def test_ell_axis_first_and_last_agree():
    """ell first (2PCF layout) and ell last (COSEBI layout) give the same C_ell."""
    nodes = ell_interpolation_nodes(ELLS, n_ell_interp=64)
    amplitude = np.array([[1.0, 0.5], [0.5, -2.0]])
    cl_nodes = cl_signed(nodes)[:, None, None] * amplitude[None]  # (n_nodes, 2, 2)

    first = interp_cl_log_ell(ELLS, nodes, cl_nodes, axis=0)
    last = interp_cl_log_ell(ELLS, nodes, np.moveaxis(cl_nodes, 0, -1))
    assert first.shape == (len(ELLS), 2, 2)
    assert last.shape == (2, 2, len(ELLS))
    np.testing.assert_allclose(np.moveaxis(np.asarray(last), -1, 0), first, rtol=1e-12)


def test_interp_cl_log_ell_checks_nodes():
    ells = np.arange(1, 5001).astype(float)
    # jnp.geomspace misses its end points by rounding; that must still be accepted
    nodes = jnp.geomspace(ells[0], ells[-1], 64)
    assert jnp.isfinite(interp_cl_log_ell(ells, nodes, cl_signed(nodes))).all()

    nodes = np.geomspace(10, 5000, 64)
    with pytest.raises(ValueError, match="must cover"):
        interp_cl_log_ell(ells, nodes, cl_signed(nodes))
    with pytest.raises(ValueError, match="strictly increasing"):
        interp_cl_log_ell(ells, nodes[::-1], cl_signed(nodes[::-1]))


def test_ell_interpolation_nodes():
    assert ell_interpolation_nodes(ELLS) is None

    nodes = ell_interpolation_nodes(ELLS, n_ell_interp=50)
    assert len(nodes) == 50
    assert nodes[0] == ELLS.min() and nodes[-1] == ELLS.max()  # pinned exactly
    np.testing.assert_allclose(np.diff(np.log(nodes)), np.log(1e4) / 49, rtol=1e-10)
    assert len(ell_interpolation_nodes(ELLS, n_ell_interp=np.int64(10))) == 10

    explicit = np.geomspace(1.0, 3e4, 30)
    assert ell_interpolation_nodes(ELLS, ells_interpolation=explicit) is explicit


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(n_ell_interp=50, ells_interpolation=np.geomspace(2, 2e4, 50)), "both"),
        (dict(n_ell_interp=1), "at least 2"),
        (dict(n_ell_interp=50.0), "integer"),
        (dict(n_ell_interp=True), "integer"),
        (dict(ells_interpolation=np.geomspace(10, 2e4, 50)), "must cover"),
    ],
    ids=["both", "too_few", "float", "bool", "too_narrow"],
)
def test_ell_interpolation_nodes_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ell_interpolation_nodes(ELLS, **kwargs)


def test_jit_and_grad_through_the_cl():
    """The C_ell may be traced (the nodes are fixed at setup); the spline is
    linear in them, so the derivative of an amplitude is the spline itself."""
    nodes = ell_interpolation_nodes(ELLS, n_ell_interp=40)
    cl_nodes = jnp.asarray(cl_signed(nodes))
    direct = interp_cl_log_ell(ELLS, nodes, cl_nodes)

    jitted = jax.jit(lambda cl: interp_cl_log_ell(ELLS, nodes, cl))(cl_nodes)
    atol = 1e-12 * jnp.abs(direct).max()  # round-off near the zero crossings
    np.testing.assert_allclose(jitted, direct, rtol=1e-12, atol=atol)

    def total(amplitude):
        return jnp.sum(interp_cl_log_ell(ELLS, nodes, amplitude * cl_nodes))

    np.testing.assert_allclose(jax.grad(total)(1.0), jnp.sum(direct), rtol=1e-12)
