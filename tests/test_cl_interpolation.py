"""Tests for the C_ell interpolation in `cloelib.utils.cl_interpolation`."""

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
    out = interp_cl_log_ell(ELLS, nodes, cl_signed(nodes))
    np.testing.assert_allclose(out, exact, rtol=0, atol=1e-4 * np.abs(exact).max())
    # Same result with the multipoles on the first axis (2PCF layout)
    out_first = interp_cl_log_ell(ELLS, nodes, cl_signed(nodes)[:, None], axis=0)
    np.testing.assert_allclose(out_first[:, 0], out, rtol=1e-12)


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
    assert nodes[0] == ELLS[0] and nodes[-1] == ELLS[-1]
    np.testing.assert_allclose(nodes, np.geomspace(ELLS[0], ELLS[-1], 50), rtol=1e-12)

    explicit = np.geomspace(1.0, 3e4, 30)
    assert ell_interpolation_nodes(ELLS, ells_interpolation=explicit) is explicit
    with pytest.raises(ValueError, match="not both"):
        ell_interpolation_nodes(ELLS, n_ell_interp=30, ells_interpolation=explicit)
    with pytest.raises(ValueError, match="must cover"):
        ell_interpolation_nodes(ELLS, ells_interpolation=explicit[5:])


def test_jit_and_grad_through_the_cl():
    # The spline is linear in the C_ell, so the derivative with respect to an
    # amplitude is the interpolated C_ell itself. Nodes as a jax array, as stored
    # in AngularPowerSpectrum.
    nodes = jnp.asarray(ell_interpolation_nodes(ELLS, n_ell_interp=40))
    cl_nodes = jnp.asarray(cl_signed(nodes))
    direct = interp_cl_log_ell(ELLS, nodes, cl_nodes)

    jitted = jax.jit(lambda cl: interp_cl_log_ell(ELLS, nodes, cl))(cl_nodes)
    atol = 1e-12 * jnp.abs(direct).max()  # round-off near the zero crossings
    np.testing.assert_allclose(jitted, direct, rtol=1e-12, atol=atol)

    def total(amplitude):
        return jnp.sum(interp_cl_log_ell(ELLS, nodes, amplitude * cl_nodes))

    np.testing.assert_allclose(jax.grad(total)(1.0), jnp.sum(direct), rtol=1e-12)
