"""Tests of the EuclidEmulator backend (`cloelib.cosmology.EE_cosmology`).

The EuclidEmulator3 parts (``emulator="EE3"`` and the internal EE3 linear and
HMcode emulators) need `euclidemulator3`; the EuclidEmulator2 parts (the default
emulator) need `euclidemu2`. Each test is skipped when its package is missing.
"""

import importlib.util

import numpy as np
import pytest

requires_camb = pytest.mark.skipif(
    importlib.util.find_spec("camb") is None, reason="camb not installed"
)
requires_ee3 = pytest.mark.skipif(
    importlib.util.find_spec("euclidemulator3") is None
    or importlib.util.find_spec("camb") is None,
    reason="euclidemulator3 or camb not installed",
)
requires_ee2 = pytest.mark.skipif(
    importlib.util.find_spec("euclidemu2") is None
    or importlib.util.find_spec("camb") is None,
    reason="euclidemu2 or camb not installed",
)

# Expected default spacing of the emulated redshifts. The tests
# check `DEFAULT_DELTA_LN_Z` against it.
EXPECTED_DEFAULT_DELTA_LN_Z = 0.036

H0 = 67.7
h = H0 / 100.0
ZS = np.linspace(0.0, 3.0, 60)


def _nodes(n):
    """n redshifts uniform in ln(1 + z) over ZS, endpoints exact."""
    nodes = np.expm1(np.linspace(np.log1p(ZS[0]), np.log1p(ZS[-1]), n))
    nodes[0], nodes[-1] = ZS[0], ZS[-1]
    return nodes


# The redshifts the spectra are emulated at by default over ZS, at most
# EXPECTED_DEFAULT_DELTA_LN_Z apart in ln(1 + z) (ln 4 over 0 <= z <= 3): 40, for
# both emulators. ZN: the 20 at a spacing of 0.073.
N_DEFAULT = int(np.ceil(np.log(4.0) / EXPECTED_DEFAULT_DELTA_LN_Z - 1e-9)) + 1
ZN = _nodes(20)
ZN3 = _nodes(N_DEFAULT)
ZQ = ZN3[[0, 13, 26, N_DEFAULT - 1]]  # emulated, so no z interpolation


def _inner(k_h):
    """Mask of the nodes of an EE3 theory grid [h/Mpc] away from its ends (where
    the power-law extension of the tables starts), whatever the grid size."""
    k_h = np.asarray(k_h)
    return (k_h > 4e-4) & (k_h < 20.0)


def _ee3_nonlinear(*args, **kwargs):
    """The EE3 nonlinear perturbations: EENonLinearPerturbations(emulator="EE3")."""
    from cloelib.cosmology.EE_cosmology import EENonLinearPerturbations

    return EENonLinearPerturbations(*args, emulator="EE3", **kwargs)


def _background(mnu=0.0):
    from cloelib.cosmology.camb_cosmology import CAMBBackground

    return CAMBBackground(
        H0=H0,
        Omega_b0=0.022 / h**2,
        Omega_cdm0=0.12 / h**2,
        Omega_k0=0.0,
        As=2e-9,
        ns=0.96,
        mnu=mnu,
        w0=-1.0,
        wa=0.0,
        gamma_MG=0.0,
        N_mnu=0 if mnu == 0.0 else 1,
    )


@pytest.fixture(scope="module", params=[0.0, 0.12], ids=["massless", "mnu0.12"])
def ee3_all(request):
    from cloelib.cosmology.EE_cosmology import (
        EE3HMcodePerturbations,
        EE3LinearPerturbations,
    )

    background = _background(request.param)
    lin = EE3LinearPerturbations(background=background, redshifts=ZS)
    nonlin = _ee3_nonlinear(
        background=background, linearperturbations=lin, redshifts=ZS
    )
    hmcode = EE3HMcodePerturbations(
        background=background, linearperturbations=lin, redshifts=ZS
    )
    return lin, nonlin, hmcode


@pytest.fixture(scope="module")
def ee3(ee3_all):
    return ee3_all[:2]


@requires_ee3
def test_protocol(ee3_all):
    from cloelib.cosmology.cosmology import Perturbations

    for obj in ee3_all:
        assert isinstance(obj, Perturbations)


@requires_ee3
@pytest.mark.parametrize("kind", ["cold", "total"])
def test_reproduces_emulator(ee3, kind):
    """With EE3 linear input the backend is the full EE3 prediction, emu.sim.pk_nl.

    The boost table contains emu.k, so the only difference is how the linear
    spectrum is evaluated between the nodes of emu.lin.k: cubic in ln k in
    cloelib, as in euclidemulator3 0.5.3 (1e-5 agreement there), while a later
    package may evaluate it exactly at any k, which differs from the cubic
    spline by up to ~6e-5 at this cosmology. The tolerance covers both, so it
    does not depend on the package version; the pieces are tested exactly in
    test_linear_matches_emulator and test_ee3_boost_resolves_the_bao.
    """
    from cloelib.cosmology.EE_cosmology import _ee3

    emu = _ee3()
    rtol = 1e-4

    _, nonlin = ee3
    method = (
        nonlin.matter_power_spectrum_cb
        if kind == "cold"
        else nonlin.matter_power_spectrum
    )
    ref = emu.sim.pk_nl(nonlin.params_emu, ZQ, kind=kind) / h**3
    np.testing.assert_allclose(method(ZQ, emu.k * h), ref, rtol=rtol)


@requires_ee3
def test_linear_matches_emulator(ee3):
    from cloelib.cosmology.EE_cosmology import _ee3

    emu = _ee3()

    lin, _ = ee3
    sel = _inner(emu.lin.k)
    k = np.asarray(emu.lin.k)[sel]
    for z in ZQ:
        ref = emu.lin.pk(lin.params_emu, z, kind="total") / h**3
        np.testing.assert_allclose(
            lin.matter_power_spectrum([z], k * h)[0], ref[sel], rtol=1e-5
        )


@requires_ee3
def test_shapes_and_limits(ee3_all):
    from cloelib.cosmology.EE_cosmology import _ee3

    lin, nonlin, hmcode = ee3_all
    ks = np.logspace(-4, 1.5, 25)
    for obj in (lin, nonlin, hmcode):
        for method in (obj.matter_power_spectrum, obj.matter_power_spectrum_cb):
            out = method(ZQ, ks)
            assert out.shape == (len(ZQ), len(ks))
            assert np.all(np.isfinite(out)) and np.all(out > 0)
        assert obj.growth_factor(np.array([0.5]), ks).shape == (1, len(ks))
    # B = 1 on large scales (EE3 is anchored to linear theory there).
    np.testing.assert_allclose(nonlin.nonlinear_boost(ZQ, [1e-3]), 1.0, atol=1e-10)
    # The boost is extended beyond the emulated z and k ranges without blowing up.
    z_out = _ee3().z_max + 0.5
    assert np.all(np.isfinite(nonlin.nonlinear_boost([z_out], [50.0])))


@requires_ee3
def test_growth_rate(ee3):
    lin, nonlin = ee3
    zs = np.array([0.3, 1.1])
    ks = np.array([0.01, 0.1])
    for obj in (lin, nonlin):
        f = obj.growth_rate(zs, ks)
        assert f.shape == (2, 2)
        np.testing.assert_allclose(
            f[:, 0], obj.background.Omega_m(zs) ** 0.55, rtol=3e-2
        )
    with pytest.raises(ValueError, match="ks"):
        lin.growth_rate(zs)


@requires_ee3
@pytest.mark.parametrize("z0", [0.0, 1.3])
def test_growth_rate_does_not_depend_on_the_redshift_grid(z0):
    """The EE3 growth rates are local finite differences in ln a: the same for a
    single requested redshift (where a spline over the requested redshifts cannot
    be built) as for a dense grid, and close to CAMB's."""
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations
    from cloelib.cosmology.EE_cosmology import EE3LinearPerturbations

    background = _background(0.06)
    ks = np.array([1e-3, 0.1, 1.0])
    one = EE3LinearPerturbations(background, redshifts=[z0])
    dense = EE3LinearPerturbations(background, redshifts=np.linspace(0.0, 3.0, 50))
    for method in ("growth_rate", "growth_rate_cb"):
        f_one = getattr(one, method)([z0], ks)
        # float32 networks: one and many redshifts are different batches (see
        # test_single_redshift); the step in ln a, 0.01, turns ~1e-6 in D into ~1e-4.
        np.testing.assert_allclose(f_one, getattr(dense, method)([z0], ks), rtol=5e-4)
    camb = CAMBLinearPerturbations(background, np.array([z0]))
    np.testing.assert_allclose(
        one.growth_rate([z0], ks), camb.growth_rate([z0], ks), rtol=1e-2
    )


@requires_ee3
def test_sigma8_close_to_camb():
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations
    from cloelib.cosmology.EE_cosmology import EE3LinearPerturbations

    background = _background()
    s8_ee3 = EE3LinearPerturbations(background, ZS).sigma8_0()
    s8_camb = CAMBLinearPerturbations(background, ZS).sigma8_0()
    assert abs(s8_ee3 / s8_camb - 1) < 5e-3


@requires_ee3
def test_boost_on_other_linear_backend():
    """The EE3 boost rescales any linear spectrum, as done for EE2."""
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations

    background = _background()
    camb_lin = CAMBLinearPerturbations(background, ZS)
    nonlin = _ee3_nonlinear(background, camb_lin, ZS)
    ks = np.logspace(-3, 0.5, 20)
    np.testing.assert_allclose(
        nonlin.matter_power_spectrum(ZQ, ks),
        nonlin.nonlinear_boost(ZQ, ks) * camb_lin.matter_power_spectrum(ZQ, ks),
        rtol=1e-10,
    )


@requires_ee3
def test_growth_from_emulator(ee3):
    """The growth factors are the EE3 growth emulator (emu.lin.growth), only
    interpolated in k, and agree with sqrt(P(z)/P(0)) of the linear emulator to
    the emulation accuracy."""
    from cloelib.cosmology.EE_cosmology import _ee3

    emu = _ee3()

    lin, _ = ee3
    sel = _inner(emu.lin.k)
    ks = np.asarray(emu.lin.k)[sel] * h  # native nodes: no k interpolation
    for kind, method, P in (
        ("total", lin.growth_factor, lin.Pk_interp),
        ("cold", lin.growth_factor_cb, lin.Pk_cb_interp),
    ):
        D = method(ZQ, ks)
        ref = emu.lin.growth(lin.params_emu, ZQ, kind=kind)[:, sel]
        np.testing.assert_allclose(D, ref, rtol=1e-12)
        np.testing.assert_allclose(D[0], 1.0, atol=2e-4)  # ZQ[0] = 0
        np.testing.assert_allclose(D, np.sqrt(P(ZQ, ks) / P(0.0, ks)), rtol=1e-3)


@requires_ee3
def test_growth_beyond_emulator_range():
    """Above the networks' highest redshift z_max (9 in euclidemulator3 0.5) the
    growth continues as D(z_max) sqrt(P(z) / P(z_max)), with the extrapolated
    linear spectrum: continuous at z_max."""
    from cloelib.cosmology.EE_cosmology import (
        EE3LinearPerturbations,
        _ee3,
        _ee3_theory_z_max,
    )

    z_max = _ee3_theory_z_max(_ee3())
    z_hi = z_max + 3.0
    lin = EE3LinearPerturbations(_background(), np.linspace(0.0, z_hi, 61))
    assert lin.z_max_theory == z_max
    ks = np.array([1e-3, 0.1, 1.0])
    D = lin.growth_factor([z_max, z_max + 1e-8, z_hi], ks)
    np.testing.assert_allclose(D[1], D[0], rtol=1e-7)
    np.testing.assert_allclose(
        D[2] / D[0],
        np.sqrt(lin.Pk_interp(z_hi, ks) / lin.Pk_interp(z_max, ks))[0],
        rtol=1e-12,
    )


@requires_ee3
def test_boost_on_redshift_nodes(ee3):
    """By default the boost is emulated in one call at redshifts uniform in
    ln(1 + z) over the requested range, EXPECTED_DEFAULT_DELTA_LN_Z apart at most
    (40 over ZS): exact
    there against emu.sim.lin_boost."""
    from cloelib.cosmology.EE_cosmology import _ee3

    emu = _ee3()

    lin, nonlin = ee3
    np.testing.assert_array_equal(nonlin.z, ZN3)
    np.testing.assert_array_equal(lin.z, ZN3)
    np.testing.assert_allclose(
        nonlin.nonlinear_boost(ZN3, emu.k * h),
        emu.sim.lin_boost(nonlin.params_emu, ZN3),
        # EE3's networks run in float32 by default: the same boost differs by
        # ~1e-7 depending on which redshifts EE3 batched and cached before.
        rtol=1e-5,
    )


@requires_ee3
@pytest.mark.parametrize("mnu", [0.0, 0.12])
def test_redshift_nodes_accuracy(mnu):
    """Cubic interpolation in z between the redshifts emulated by default
    (EXPECTED_DEFAULT_DELTA_LN_Z apart in ln(1 + z)) reproduces the emulation at every requested
    redshift (delta_ln_z=None) to 5e-5 over 0 <= z <= 3 (~2e-5 measured)."""
    from cloelib.cosmology.EE_cosmology import (
        EE3HMcodePerturbations,
        EE3LinearPerturbations,
    )

    background = _background(mnu)
    zs = np.linspace(0.0, 3.0, 120)
    ks = np.logspace(-3, 1, 60)
    spectra = {}
    for delta in (None, EXPECTED_DEFAULT_DELTA_LN_Z):
        lin = EE3LinearPerturbations(background, zs, delta_ln_z=delta)
        nonlin = _ee3_nonlinear(background, lin, zs, delta_ln_z=delta)
        hmcode = EE3HMcodePerturbations(background, lin, zs, delta_ln_z=delta)
        spectra[delta] = [
            obj.matter_power_spectrum(zs, ks) for obj in (lin, nonlin, hmcode)
        ] + [lin.matter_power_spectrum_cb(zs, ks), lin.growth_rate(zs, ks)]
    assert nonlin.z.size == N_DEFAULT
    for nodes, every in zip(spectra[EXPECTED_DEFAULT_DELTA_LN_Z], spectra[None]):
        np.testing.assert_allclose(nodes, every, rtol=5e-5)


def test_default_spacing_constant():
    """The module's default spacing is the expected one (no emulator needed)."""
    from cloelib.cosmology.EE_cosmology import DEFAULT_DELTA_LN_Z

    assert DEFAULT_DELTA_LN_Z == EXPECTED_DEFAULT_DELTA_LN_Z


def test_redshift_nodes_spacing():
    """The emulated redshifts: uniform in ln(1 + z) over the requested ones inside
    the emulated range, endpoints exact, at most delta_ln_z apart, as few as that
    allows but at least 4; every requested redshift with delta_ln_z None or 0,
    or when there are no more of them."""
    from cloelib.cosmology.EE_cosmology import _z_nodes

    d0 = EXPECTED_DEFAULT_DELTA_LN_Z
    for lo, hi, delta in ((0.0, 3.0, d0), (0.0, 3.0, 0.073), (0.4, 6.0, d0)):
        zs = np.linspace(lo, hi, 500)
        z = _z_nodes(zs, 6.0, delta)
        steps = np.diff(np.log1p(z))
        assert z[0] == lo and z[-1] == hi
        np.testing.assert_allclose(steps, steps[0], rtol=1e-10)
        # at most delta apart, and one node fewer would be more than delta apart
        assert steps[0] <= delta < steps[0] * (z.size - 1) / (z.size - 2)
    assert _z_nodes(np.linspace(0.0, 3.0, 500), 6.0, 0.073).size == 20
    assert _z_nodes(np.linspace(0.0, 3.0, 500), 6.0, d0).size == N_DEFAULT == 40
    zs = np.linspace(0.0, 9.0, 500)  # only those inside [0, z_max] are spanned
    assert _z_nodes(zs, 6.0, d0)[-1] == zs[zs <= 6.0][-1]
    assert _z_nodes([1.0, 1.01, 1.02, 1.03, 1.04], 6.0, d0).size == 4
    few = np.array([0.0, 0.5, 1.0])
    np.testing.assert_array_equal(_z_nodes(few, 6.0, d0), few)
    np.testing.assert_array_equal(_z_nodes(ZS, 6.0, 0.0), ZS)
    np.testing.assert_array_equal(_z_nodes(ZS, 6.0, None), ZS)
    with pytest.raises(ValueError, match="delta_ln_z"):
        _z_nodes(ZS, 6.0, -0.01)


@requires_ee3
def test_delta_ln_z_option():
    """delta_ln_z None or 0 emulates every requested redshift; the default is
    DEFAULT_DELTA_LN_Z, the same for both emulators."""
    from cloelib.cosmology.EE_cosmology import (
        DEFAULT_DELTA_LN_Z,
        EE3HMcodePerturbations,
        EE3LinearPerturbations,
    )

    background = _background()
    for every in (None, 0):
        lin = EE3LinearPerturbations(background, ZS, delta_ln_z=every)
        np.testing.assert_array_equal(lin.z, ZS)  # every requested redshift
        nonlin = _ee3_nonlinear(background, lin, ZS, delta_ln_z=every)
        np.testing.assert_array_equal(nonlin.z, ZS)
    default = _ee3_nonlinear(background, lin, ZS)
    hmcode = EE3HMcodePerturbations(background, lin, ZS)
    for obj in (default, hmcode, EE3LinearPerturbations(background, ZS)):
        assert obj.delta_ln_z == DEFAULT_DELTA_LN_Z == EXPECTED_DEFAULT_DELTA_LN_Z
    np.testing.assert_array_equal(default.z, ZN3)
    coarse = _ee3_nonlinear(background, lin, ZS, delta_ln_z=0.073)
    np.testing.assert_array_equal(coarse.z, ZN)
    # a range up to EE3's z_max = 6, whose end is not hit exactly by
    # expm1(log1p(z)): 56 redshifts, the last exactly 6
    zs = np.linspace(0.0, 6.0, 200)
    z6 = _ee3_nonlinear(background, lin, zs).z
    assert z6.size == 56 and z6[-1] == 6.0


@requires_ee3
@pytest.mark.parametrize("kind", ["cold", "total"])
def test_hmcode_reproduces_emulator(ee3_all, kind):
    """With EE3 linear input the HMcode backend is the emulated HMcode-2020,
    emu.hmc.pk, on the native k grid."""
    from cloelib.cosmology.EE_cosmology import _ee3

    emu = _ee3()

    _, _, hmcode = ee3_all
    method = (
        hmcode.matter_power_spectrum_cb
        if kind == "cold"
        else hmcode.matter_power_spectrum
    )
    sel = _inner(emu.hmc.k)
    ks = np.asarray(emu.hmc.k)[sel] * h
    if kind == "total" and hmcode.f_nu == 0.0:
        kind = "cold"  # massless: total == cold by construction
    ref = emu.hmc.pk(hmcode.params_emu, ZQ, kind=kind)[:, sel] / h**3
    np.testing.assert_allclose(method(ZQ, ks), ref, rtol=1e-5)


@requires_ee3
def test_hmcode_on_other_linear_backend():
    """The HMcode boosts rescale any linear spectrum."""
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations
    from cloelib.cosmology.EE_cosmology import EE3HMcodePerturbations

    background = _background(0.12)
    camb_lin = CAMBLinearPerturbations(background, ZS)
    hmcode = EE3HMcodePerturbations(background, camb_lin, ZS)
    ks = np.logspace(-3, 0.5, 20)
    np.testing.assert_allclose(
        hmcode.matter_power_spectrum_cb(ZQ, ks),
        hmcode.nonlinear_boost(ZQ, ks) * camb_lin.matter_power_spectrum_cb(ZQ, ks),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        hmcode.matter_power_spectrum(ZQ, ks),
        hmcode.nonlinear_boost_mm(ZQ, ks) * camb_lin.matter_power_spectrum(ZQ, ks),
        rtol=1e-10,
    )
    # HMcode is linear on large scales
    np.testing.assert_allclose(hmcode.nonlinear_boost(ZQ, [1e-3]), 1.0, atol=2e-3)


def _background_with(**changes):
    """The fiducial background with some parameters changed (CAMB accepts them)."""
    from cloelib.cosmology.camb_cosmology import CAMBBackground

    pars = dict(
        H0=H0,
        Omega_b0=0.022 / h**2,
        Omega_cdm0=0.12 / h**2,
        Omega_k0=0.0,
        As=2e-9,
        ns=0.96,
        mnu=0.0,
        w0=-1.0,
        wa=0.0,
        gamma_MG=0.0,
        N_mnu=0,
    )
    pars.update(changes)
    return CAMBBackground(**pars)


# Cosmologies outside the EuclidEmulator3 prior. The nonlinear boost and the
# internal linear and HMcode emulators share it: euclidemulator3 checks every call
# against one box (`PARAM_LIMITS`) plus w0 + wa <= 0 (`theory.prior_violations`);
# only their redshift ranges differ (z <= 6 for the boost, z <= 9 for the others).
OUT_OF_PRIOR = {
    "Omega_b": dict(Omega_b0=0.08),  # outside 0.03 <= Omega_b <= 0.07
    "w0": dict(w0=-2.5),  # outside -2 <= w0 <= 0
    "h": dict(H0=95.0),  # outside 0.5 <= h <= 0.9
    "mnu": dict(mnu=0.7, N_mnu=1),  # outside 0 <= sum m_nu <= 0.6 eV
}
# (w0 + wa > 0 is refused by CAMB's background already, before any emulator.)


@requires_ee3
@pytest.mark.parametrize("change", OUT_OF_PRIOR.values(), ids=OUT_OF_PRIOR.keys())
def test_out_of_prior_raises_linear(change):
    """The internal EE3 linear emulator rejects a cosmology outside the prior."""
    from cloelib.cosmology.EE_cosmology import EE3LinearPerturbations

    with pytest.raises(ValueError, match="EuclidEmulator3"):
        EE3LinearPerturbations(_background_with(**change), ZS)


@requires_ee3
@pytest.mark.parametrize("change", OUT_OF_PRIOR.values(), ids=OUT_OF_PRIOR.keys())
def test_out_of_prior_raises_nonlinear(change):
    """The EE3 nonlinear boost rejects a cosmology outside the prior by itself,
    on a linear backend (CAMB) that accepts it."""
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations

    bad = _background_with(**change)
    lin = CAMBLinearPerturbations(bad, ZS)  # no error from the linear side
    with pytest.raises(ValueError, match="EuclidEmulator3"):
        _ee3_nonlinear(bad, lin, ZS)


@requires_ee3
@pytest.mark.parametrize("change", OUT_OF_PRIOR.values(), ids=OUT_OF_PRIOR.keys())
def test_out_of_prior_raises_hmcode(change):
    """The internal EE3 HMcode emulator rejects a cosmology outside the prior by
    itself, on a linear backend (CAMB) that accepts it."""
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations
    from cloelib.cosmology.EE_cosmology import EE3HMcodePerturbations

    bad = _background_with(**change)
    with pytest.raises(ValueError, match="EuclidEmulator3"):
        EE3HMcodePerturbations(bad, CAMBLinearPerturbations(bad, ZS), ZS)


@requires_ee3
def test_boost_error(ee3):
    _, nonlin = ee3
    err = nonlin.boost_error([0.5, 7.0], [0.1, 1.0])
    assert err.shape == (2, 2)
    assert np.all(err[0] > 0) and np.all(err[0] < 0.05)
    assert np.all(err[1] == 0.0)  # outside the emulated redshift range


# --- The emulator switch, and EuclidEmulator2 ------------------------------------------


@requires_ee2
def test_defaults_are_ee2_and_default_spacing():
    """EENonLinearPerturbations defaults to EE2 (EE3 once euclidemulator3 is on
    PyPI), emulated at redshifts EXPECTED_DEFAULT_DELTA_LN_Z apart in ln(1 + z)
    (40 over 0 <= z <= 3), the same spacing as EE3."""
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations
    from cloelib.cosmology.cosmology import CB_CROSS_LINEAR_NU
    from cloelib.cosmology.EE_cosmology import EENonLinearPerturbations

    background = _background(0.12)
    lin = CAMBLinearPerturbations(background, ZS)
    nonlin = EENonLinearPerturbations(background, lin, ZS)
    assert nonlin.emulator == "EE2"
    assert nonlin.cb_cross_prescription == CB_CROSS_LINEAR_NU
    assert nonlin.delta_ln_z == EXPECTED_DEFAULT_DELTA_LN_Z
    np.testing.assert_array_equal(nonlin.z, ZN3)


def _ee2_setup(mnu=0.0, zs=ZS, delta_ln_z=None):
    """EE2 nonlinear perturbations on CAMB linear ones; every requested redshift
    emulated by default here, so the boost is EE2's own at each of them."""
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations
    from cloelib.cosmology.EE_cosmology import EENonLinearPerturbations

    background = _background(mnu)
    lin = CAMBLinearPerturbations(background=background, redshifts=zs)
    nonlin = EENonLinearPerturbations(
        background, lin, zs, emulator="EE2", delta_ln_z=delta_ln_z
    )
    return background, lin, nonlin


@requires_ee2
@pytest.mark.parametrize("mnu", [0.0, 0.12])
def test_ee2_emulator(mnu):
    from cloelib.cosmology.cosmology import CB_CROSS_LINEAR_NU, Perturbations

    _, _, nonlin = _ee2_setup(mnu)
    assert nonlin.emulator == "EE2"
    assert nonlin.cb_cross_prescription == CB_CROSS_LINEAR_NU
    assert isinstance(nonlin, Perturbations)


@requires_ee2
@pytest.mark.parametrize("mnu", [0.0, 0.12])
def test_ee2_spectra(mnu):
    """EE2: the emulated boost of the total matter spectrum at every requested
    redshift, P_mm = B P_mm^L, and massive neutrinos linear in the cold spectrum,
    P_cb = P_cb^L + (B - 1) P_mm^L / f_cb^2."""
    from cloelib.cosmology.EE_cosmology import _ee2

    ZG = ZS[[0, 7, 20, 39]]  # on the requested grid: EE2 is emulated there

    background, lin, nonlin = _ee2_setup(mnu)
    np.testing.assert_array_equal(nonlin.z, ZS)
    k_h, boost = _ee2().get_boost(nonlin.params_emu, ZG)
    ks = np.asarray(k_h)[5:-5] * h
    B = np.array([boost[i] for i in range(len(ZG))])[:, 5:-5]
    np.testing.assert_allclose(nonlin.nonlinear_boost(ZG, ks), B, rtol=1e-10)
    Pmm_L = lin.matter_power_spectrum(ZG, ks)
    Pcb_L = lin.matter_power_spectrum_cb(ZG, ks)
    f_cb = (background.Omega_cdm0 + background.Omega_b0) / background.Omega_m(0)
    np.testing.assert_allclose(
        nonlin.matter_power_spectrum(ZG, ks), B * Pmm_L, rtol=1e-10
    )
    np.testing.assert_allclose(
        nonlin.matter_power_spectrum_cb(ZG, ks),
        Pcb_L + (B - 1) * Pmm_L / f_cb**2,
        rtol=1e-10,
    )


@requires_ee2
def test_ee2_shapes_and_growth():
    _, lin, nonlin = _ee2_setup()
    ks = np.logspace(-4, np.log10(5), 10)
    for method in (
        nonlin.matter_power_spectrum,
        nonlin.matter_power_spectrum_cb,
        nonlin.growth_factor,
    ):
        assert method(ZS, ks).shape == (len(ZS), len(ks))
    assert nonlin.growth_rate().ndim == 1
    np.testing.assert_array_equal(
        nonlin.growth_factor(ZS, ks), lin.growth_factor(ZS, ks)
    )
    assert nonlin.sigma8_0() == lin.sigma8_0()


@requires_ee2
def test_ee2_redshift_nodes():
    """EE2 at the default spacing (40 redshifts over 0 <= z <= 3): within 1e-3 of every requested redshift
    over 0 <= z <= 3 (1.4e-4 measured), inside the emulated k range. Above it the
    power-law slope comes from the last, noisy, emulated points, at either
    sampling."""
    background, lin, every = _ee2_setup(0.12)
    _, _, nodes = _ee2_setup(0.12, delta_ln_z=EXPECTED_DEFAULT_DELTA_LN_Z)
    np.testing.assert_array_equal(nodes.z, ZN3)
    ks = np.logspace(-3, np.log10(9.0 * background.h), 30)  # k_max = 9.41 h/Mpc
    np.testing.assert_allclose(
        nodes.matter_power_spectrum(ZS, ks),
        every.matter_power_spectrum(ZS, ks),
        rtol=1e-3,
    )


@requires_ee2
def test_ee2_many_redshifts():
    """More redshifts than euclidemu2 takes in one call (101): emulated in
    chunks, the same boosts as one call per redshift."""
    from cloelib.cosmology.EE_cosmology import _ee2

    zs = np.linspace(0.0, 3.0, 250)
    _, _, nonlin = _ee2_setup(0.06, zs)
    k_h, boost = _ee2().get_boost(nonlin.params_emu, zs[[7, 180]])
    ks = np.asarray(k_h)[5:-5] * h
    np.testing.assert_allclose(
        nonlin.nonlinear_boost(zs[[7, 180]], ks),
        np.array([boost[0], boost[1]])[:, 5:-5],
        rtol=1e-10,
    )


@requires_ee2
def test_ee2_out_of_range_and_no_boost_error():
    from cloelib.cosmology.camb_cosmology import CAMBBackground
    from cloelib.cosmology.EE_cosmology import EENonLinearPerturbations

    background, lin, nonlin = _ee2_setup()
    with pytest.raises(NotImplementedError, match="EE3"):
        nonlin.boost_error([0.5], [0.1])
    bad = CAMBBackground(
        H0=H0,
        Omega_b0=0.022 / h**2,
        Omega_cdm0=0.12 / h**2,
        Omega_k0=0.0,
        As=2e-9,
        ns=0.96,
        mnu=0.0,
        w0=-2.5,
        wa=0.0,
        gamma_MG=0.0,
        N_mnu=0,
    )
    with pytest.raises(ValueError, match="EE2 out of range"):
        EENonLinearPerturbations(bad, lin, ZS, emulator="EE2")


@requires_ee2
def test_deprecated_ee2_module():
    """`EE2_cosmology.EE2NonLinearPerturbations` still works, with a
    DeprecationWarning, and gives the old results: EE2 at every requested
    redshift (delta_ln_z=None), whatever the defaults of EENonLinearPerturbations."""
    from cloelib.cosmology.EE2_cosmology import EE2NonLinearPerturbations

    background, lin, nonlin = _ee2_setup(0.12)
    with pytest.warns(DeprecationWarning, match="EENonLinearPerturbations"):
        old = EE2NonLinearPerturbations(background, lin, ZS)
    assert old.emulator == "EE2"
    np.testing.assert_array_equal(old.z, ZS)
    ks = np.logspace(-3, 1, 20)
    np.testing.assert_array_equal(
        old.matter_power_spectrum(ZS, ks), nonlin.matter_power_spectrum(ZS, ks)
    )
    np.testing.assert_array_equal(
        old.matter_power_spectrum_cb(ZS, ks), nonlin.matter_power_spectrum_cb(ZS, ks)
    )


@requires_camb
def test_unknown_emulator_raises():
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations
    from cloelib.cosmology.EE_cosmology import EENonLinearPerturbations

    background = _background()
    lin = CAMBLinearPerturbations(background, ZS)
    with pytest.raises(ValueError, match="emulator must be one of"):
        EENonLinearPerturbations(background, lin, ZS, emulator="EE4")


def test_module_imports_without_the_emulators(monkeypatch):
    """Both emulator packages are optional: the module imports without them, and
    the one chosen raises a clear ImportError when it is first used."""
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "euclidemu2", None)
    monkeypatch.setitem(sys.modules, "euclidemulator3", None)
    monkeypatch.delitem(sys.modules, "cloelib.cosmology.EE_cosmology", raising=False)
    module = importlib.import_module("cloelib.cosmology.EE_cosmology")
    for loader, name in ((module._ee2, "euclidemu2"), (module._ee3, "euclidemulator3")):
        loader.cache_clear()
        with pytest.raises(ImportError, match=name):
            loader()
        loader.cache_clear()


@requires_ee3
def test_ee3_boost_resolves_the_bao():
    """The EE3 boost, interpolated from its table, equals the emulator evaluated
    directly at arbitrary k, through the BAO (the native grid emu.k alone would
    be off by up to ~2e-3 there; the table, 1000 points per decade, is good to
    ~1e-5)."""
    from cloelib.cosmology.EE_cosmology import _ee3

    background = _background(0.06)
    from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations

    lin = CAMBLinearPerturbations(background, ZS)
    nonlin = _ee3_nonlinear(background, lin, ZS)
    k_emu = np.asarray(_ee3().k)
    k_h = np.geomspace(k_emu[0] * 1.01, k_emu[-1] * 0.99, 700)
    exact = _ee3().sim.lin_boost(nonlin.params_emu, ZQ, k=k_h)
    np.testing.assert_allclose(nonlin.nonlinear_boost(ZQ, k_h * h), exact, rtol=3e-5)


@requires_ee3
@pytest.mark.parametrize("per_decade", [51, 53, 500, 1000])
def test_ee3_boost_k_table(per_decade):
    """The EE3 boost k table: strictly increasing in ln k (no near-duplicate of a
    native node, which some densities produce up to rounding), every native node
    kept exactly, the native range, and at least the requested density."""
    from cloelib.cosmology.EE_cosmology import _ee3, _ee3_fine_k

    emu = _ee3()
    k_model = np.asarray(emu.k, dtype=float)
    k = _ee3_fine_k(emu, per_decade)
    assert np.all(np.diff(np.log(k)) > 1e-12)
    assert np.isin(k_model, k).all()
    assert k[0] == k_model[0] and k[-1] == k_model[-1]
    assert k.size >= per_decade * np.log10(k_model[-1] / k_model[0])


# --- Edge cases of the requested redshifts --------------------------------------------------


def _single_redshift_cases():
    """(label, emulator package, builder(background, zs, delta) -> perturbations)."""

    def ee2(bg, zs, d):
        from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations
        from cloelib.cosmology.EE_cosmology import EENonLinearPerturbations

        lin = CAMBLinearPerturbations(bg, zs)
        return EENonLinearPerturbations(bg, lin, zs, emulator="EE2", delta_ln_z=d)

    def ee3(bg, zs, d):
        from cloelib.cosmology.camb_cosmology import CAMBLinearPerturbations

        return _ee3_nonlinear(bg, CAMBLinearPerturbations(bg, zs), zs, delta_ln_z=d)

    def ee3_linear(bg, zs, d):
        from cloelib.cosmology.EE_cosmology import EE3LinearPerturbations

        return EE3LinearPerturbations(bg, zs, delta_ln_z=d)

    def ee3_hmcode(bg, zs, d):
        from cloelib.cosmology.EE_cosmology import (
            EE3HMcodePerturbations,
            EE3LinearPerturbations,
        )

        lin = EE3LinearPerturbations(bg, zs, delta_ln_z=d)
        return EE3HMcodePerturbations(bg, lin, zs, delta_ln_z=d)

    return [
        pytest.param(ee2, marks=requires_ee2, id="EE2"),
        pytest.param(ee3, marks=requires_ee3, id="EE3"),
        pytest.param(ee3_linear, marks=requires_ee3, id="EE3-linear"),
        pytest.param(ee3_hmcode, marks=requires_ee3, id="EE3-HMcode"),
    ]


@pytest.mark.parametrize("build", _single_redshift_cases())
@pytest.mark.parametrize("delta", [None, EXPECTED_DEFAULT_DELTA_LN_Z])
@pytest.mark.parametrize("z0", [0.0, 1.3])
def test_single_redshift(build, delta, z0):
    """One requested redshift: no interpolation in z, the spectra at that redshift
    equal those of a table with a second redshift (where z0 is a node), and
    asking for another redshift is a clear ValueError.

    The tolerance is set by EuclidEmulator3's linear and HMcode networks, which run
    in float32 by default (EE3_THEORY_PRECISION): one and two redshifts are
    different batches, so the two tables can differ by a few float32 roundings of
    log10 P (~1e-6 relative). A real error in the redshift handling would be orders
    of magnitude larger."""
    background = _background(0.06)
    ks = np.logspace(-3, 0.5, 25)
    one = build(background, np.array([z0]), delta)
    two = build(background, np.array([z0, z0 + 0.5]), delta)
    np.testing.assert_allclose(
        one.matter_power_spectrum([z0], ks),
        two.matter_power_spectrum([z0], ks),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        one.matter_power_spectrum_cb([z0], ks),
        two.matter_power_spectrum_cb([z0], ks),
        rtol=1e-5,
    )
    with pytest.raises(ValueError, match="single redshift"):
        one.matter_power_spectrum([z0 + 0.2], ks)


@requires_ee2
@pytest.mark.parametrize("delta", [None, EXPECTED_DEFAULT_DELTA_LN_Z])
def test_ee2_no_redshift_in_range_raises(delta):
    """EE2 with every requested redshift above its range (z <= 10): a clear
    ValueError, also when every redshift is to be emulated (delta_ln_z=None)."""
    zs = np.array([11.0, 12.0, 15.0])
    with pytest.raises(ValueError, match="No redshift inside the emulated range"):
        _ee2_setup(0.0, zs, delta_ln_z=delta)
