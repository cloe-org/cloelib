# Photometric Observables (Tracer Protocol)

**Protocol Definition**: `cloelib.observables.photo.tracer.Tracer`

Tracers define window functions for photometric surveys—how galaxies are distributed in redshift and how they trace the matter field.

## Required Properties

- **`perturbations`**: Reference to a Perturbations object. Tracers need perturbations to compute power spectra and growth.
- **`n_z_bins`**: Number of tomographic redshift bins, used by `AngularTwoPoint.get_Cl` to size its output.
- **`z`**: Redshift grid the tracer was built on, used by `AngularTwoPoint.get_Cl` as the Limber integration grid.
- **`prefact_toggle`**: `1` if the spin-2-to-convergence Limber prefactor applies (shear), `0` otherwise (galaxy clustering, CMB lensing convergence).

## Required Methods

### `get_window(z)`

Compute the window function W(z) at given redshifts.

**Returns**: Window function values, shape depends on number of redshift bins

## Existing Tracer Implementations

### ShearTracer

For weak gravitational lensing (cosmic shear) measurements.

**Location**: `cloelib/observables/photo/shear.py`

**What it does**:

- Computes lensing window function W^κ(z)
- Includes lensing efficiency
- Handles intrinsic alignments
- Applies nuisance parameters (multiplicative bias, photo-z errors)

**Example**:

```python
from cloelib.cosmology.camb_cosmology import CAMBBackground, CAMBLinearPerturbations
from cloelib.observables.photo import ShearTracer
import numpy as np

# Set up cosmology
bg = CAMBBackground(H0=67.5, Omega_b0=0.0492, ...)

# Define redshift distribution (normalized.)
z = np.linspace(0.01, 3.0, 100)
pert = CAMBLinearPerturbations(background=bg, redshifts=z)
dndz = np.exp(-((z - 0.7) / 0.3)**2)  # Gaussian n(z)
dndz = dndz / np.trapz(dndz, z)  # Normalize

# Multiple tomographic bins
dndz_bins = np.array([
    np.exp(-((z - 0.5) / 0.2)**2),
    np.exp(-((z - 1.0) / 0.3)**2),
])
dndz_bins = dndz_bins / np.trapz(dndz_bins, z, axis=1)[:, np.newaxis]

# Nuisance parameters
nuisance = {
    'multiplicative_bias_1': 0.0,
    'multiplicative_bias_2': 0.0,
    'dz_shear_1': 0.0,  # Photo-z bias
    'dz_shear_2': 0.0,
    'AIA': 1.0,         # Intrinsic alignment amplitude
    'CIA': 0.0164,      # IA normalization
    'EtaIA': -0.41,     # IA redshift evolution
    'z0IA': 0.62,       # IA pivot redshift, ((1+z)/(1+z0IA))**EtaIA (optional, default 0.62)
}

# Create tracer
tracer = ShearTracer(
    perturbations=pert,
    dndz=dndz_bins,
    z=z,
    nuisance_params=nuisance,
    ia_model="NLA",
)

# Get window function
window = tracer.get_window(z)  # Shape: (n_bins, len(z))
```

**Special Features**:

- Lensing efficiency calculation
- Intrinsic alignment modeling (NLA model)
- Photo-z error handling
- Multiplicative shear bias

**Intrinsic alignment models**: `ShearTracer` accepts an `ia_model` keyword.
The default, `ia_model=None`, gives lensing only, with no intrinsic
alignments. Pass `ia_model="NLA"` for the NLA model. `ia_model="TATT"`
switches to the Tidal Alignment + Tidal Torquing model (Blazek et al. 2019;
Navarro-Gironés et al. 2026, arXiv:2602.16448) instead, reading
`nuisance_params["AIA"/"A2IA"/"bTA"]` (and optionally `"EtaIA"/"Eta2IA"/
"z0IA"`) - everything downstream (`AngularTwoPoint.get_Cl`, `get_pseudo_Cl`,
`get_cosebis`) is unchanged either way.

TATT's ten one-loop perturbation-theory kernels come from a required
`tatt_loop_computer` (no illustrative default - `ShearTracer` raises
`ValueError` if `ia_model="TATT"` is used without one). Real kernels come
from `PBJTATTLoopComputer` (computed via the `fast-pt` package's
`FASTPT.IA_ta`/`.IA_tt`/`.IA_mix`, an optional dependency -
`pip install cloelib[fastpt]`), constructed from the _same_ `perturbations`
object passed to `ShearTracer`:

```python
from cloelib.observables.photo import ShearTracer
from cloelib.observables.photo.shear import PBJTATTLoopComputer

tracer = ShearTracer(
    perturbations=pert,
    dndz=dndz_bins,
    z=z,
    nuisance_params={**nuisance, 'A2IA': 0.4, 'bTA': -0.83},
    ia_model="TATT",
    tatt_loop_computer=PBJTATTLoopComputer(pert),
)
```

`TATTContribution` and `PBJTATTLoopComputer` both live in
`cloelib.observables.photo.shear`, alongside `ShearTracer` itself. Pairing a
TATT tracer with a tracer of any other IA model (e.g. NLA, NLA-M, TATT-M)
raises `ValueError`.

**Per-bin IA amplitude (NLA-M)**: `ia_model="NLA-M"` is the `A2 = bTA = 0`
limit of TATT-M (see below): an NLA model whose amplitude
`A1^i = alphaM * (Mh^i/M0)^betaM`, times `f_r^i`, is set per bin. It reads
the same `"alphaM"/"betaM"` and per-bin `"log10_Mh_{i}"`/`"f_r_{i}"` keys as
TATT-M, plus the optional `"log10_M0"/"CIA"`. The NLA keys
`"AIA"/"EtaIA"/"z0IA"` are ignored: the amplitude comes from the halo-mass
power law (`alphaM`, `betaM`) and there is no redshift evolution. As for
NLA, the amplitude is part of the kernel and the engine integrates the plain
matter power spectrum, so no `tatt_loop_computer` (and no `fast-pt`) is
needed:

```python
tracer = ShearTracer(
    perturbations=pert,
    dndz=dndz_bins,
    z=z,
    nuisance_params={
        **nuisance,  # shear systematics; its NLA keys are not used
        "alphaM": 1.0,
        "betaM": 0.5,
        "log10_Mh_1": 13.5,  # log10(Mh / (Msun/h))
        "f_r_1": 1.0,
        "log10_Mh_2": 14.0,
        "f_r_2": 0.5,
    },
    ia_model="NLA-M",
)
```

NLA-M takes D(z) as NLA does, while TATT-M takes it at k = 0.03 h/Mpc from
linear perturbations, so on backends with a scale-dependent growth factor
the TATT-M limit only holds up to this choice of k (see #733).

An NLA-M tracer can be cross-correlated with an NLA tracer: both amplitudes
are in the kernels, so the II term is `C1_NLA^i * C1_NLA-M^j * P_dd`.

**Per-bin IA amplitude (TATT-M)**: `ia_model="TATT-M"` switches to TATT-M
(Herle et al. 2026, arXiv:2601.15851), a generalization of TATT where the
IA amplitude (C1/C2/C1delta) is tied to each tomographic bin's halo mass
and red-galaxy fraction instead of being one global value shared by every
bin. It reads `nuisance_params["alphaM"/"betaM"]` (required, global) plus
one `"log10_Mh_{i}"`/`"f_r_{i}"` pair per bin (1-indexed, required -
matching `"multiplicative_bias_{i}"`'s own convention; `log10_Mh_{i}` in
log10(Msun/h)), and optionally `"k1"/"k2"/"k3"/"log10_M0"/"CIA"` (all
default to the values above/Herle et al. 2026's fixed choices). It needs
the same `tatt_loop_computer` as `"TATT"`:

```python
tracer = ShearTracer(
    perturbations=pert,
    dndz=dndz_bins,
    z=z,
    nuisance_params={
        **nuisance,
        "alphaM": 1.0,
        "betaM": 0.5,
        "log10_Mh_1": 13.5,
        "f_r_1": 1.0,
        "log10_Mh_2": 14.0,
        "f_r_2": 0.5,
    },
    ia_model="TATT-M",
    tatt_loop_computer=PBJTATTLoopComputer(pert),
)
```

Because its amplitudes vary per bin, `TATTMContribution` hands the Limber
engine one `PkTerm` (a per-bin-weighted kernel pair and a power spectrum)
per term of TATT's P_II/P_deltaI through `get_pk_terms`, the same mechanism
`NonLinearGalaxyBiasContribution` uses for its per-bin biases. Use
`tracer.get_ia_effective_spectra(bin_i=..., bin_j=...)` to inspect one bin
pair's P_II/P_deltaI. Pairing a TATT-M tracer with an NLA, NLA-M or TATT
tracer raises `ValueError`.

### PositionsTracer

For galaxy clustering (galaxy positions) measurements.

**Location**: `cloelib/observables/photo/positions.py`

**What it does**:

- Computes galaxy clustering window function W^g(z)
- Handles galaxy bias
- Applies magnification bias
- Handles photo-z uncertainties

**Example**:

```python
from cloelib.observables.photo import PositionsTracer

# Nuisance for clustering
nuisance = {
    'bias_1': 1.5,      # Galaxy bias
    'bias_2': 1.8,
    'dz_clustering_1': 0.0,
    'dz_clustering_2': 0.0,
    'magnification_bias_1': 0.0,
    'magnification_bias_2': 0.0,
}

tracer = PositionsTracer(
    perturbations=pert,
    dndz=dndz_bins,
    z=z,
    nuisance_params=nuisance,
)

window = tracer.get_window(z)
```

## Redshift Distribution Systematics

Both `ShearTracer` and `PositionsTracer` support two models for
redshift-distribution systematics, selected through the keyword-only
argument `dndz_redshift_model`.

### Shift-and-stretch model (default)

The default model, `dndz_redshift_model="shift_stretch"`, applies
a per-bin redshift shift and width variation to the input redshift
distributions. This reproduces the original behaviour.

The nuisance parameters are defined independently for each tomographic bin:

- `dz_shear_{i}` and `width_shear_{i}` for `ShearTracer`.
- `dz_pos_{i}` and `width_pos_{i}` for `PositionsTracer`.

The bin index `i` is 1-indexed.

### Redshift-mode model

Alternatively, set `dndz_redshift_model="modes"` to model redshift uncertainties
using a linear combination of fixed redshift-distribution modes. This model
was developed for DESY6 (Bernstein et al. 2025, arXiv:2506.00758).

The modes are passed through the `dndz_modes` argument, which must have
shape `(n_modes, n_bins, n_z)`, where `n_modes` is the number of modes,
`n_bins` the number of tomographic bins, and `n_z` the number of redshift
samples.

The perturbed distribution is constructed as

$$
n_i^{\mathrm{pert}}(z) =
n_i(z) + \sum_{k=1}^{N_{\mathrm{modes}}}
a_k\,m_{k,i}(z),
$$

where $m_{k,i}(z)$ is the $k$-th mode for bin $i$ and $a_k$ its
corresponding nuisance amplitude. Negative values are clipped to zero,
and each tomographic bin is subsequently renormalized.

The nuisance parameters are named:

- `dndz_mode_shear_{k}` for `ShearTracer`.
- `dndz_mode_pos_{k}` for `PositionsTracer`.

The mode index `k` is 1-indexed. For example, two modes require
`dndz_mode_shear_1` and `dndz_mode_shear_2` for shear, or
`dndz_mode_pos_1` and `dndz_mode_pos_2` for positions.

The modes are fixed inputs, while their amplitudes are nuisance parameters
that can be varied during parameter inference.

**Example**:

```python
# Two redshift modes for two tomographic bins
# Each mode has shape (n_bins, n_z)
mode_1 = np.zeros_like(dndz_bins)
mode_2 = np.zeros_like(dndz_bins)

mode_1[0] = ...  # First mode in the first bin
mode_2[1] = ...  # Second mode in the second bin

dndz_modes = np.stack([mode_1, mode_2])

nuisance = {
    "multiplicative_bias_1": 0.0,
    "multiplicative_bias_2": 0.0,
    "dndz_mode_shear_1": 0.0,
    "dndz_mode_shear_2": 0.0,
    "AIA": 1.0,
    "CIA": 0.0164,
    "EtaIA": -0.41,
}

tracer = ShearTracer(
    perturbations=pert,
    dndz=dndz_bins,
    z=z,
    nuisance_params=nuisance,
    dndz_redshift_model="modes",
    dndz_modes=dndz_modes,
)
```

When all mode amplitudes are zero, the fiducial redshift distributions
are recovered, provided they are normalized. The default
`shift_stretch` model does not require `dndz_modes`.

### CMBLensingTracer

For CMB weak gravitational lensing (convergence) measurements.

**Location**: `cloelib/observables/cmb.py`

**What it does**:

- Computes lensing window function W^κ(z)

**Example**:

```python
from cloelib.observables.cmb import CMBLensingTracer

z = np.arange(1e-3,pert.background.z_star,0.01)
tracer = CMBLensingTracer(
    perturbations=pert,
    z=z,
)

window = tracer.get_window(z)
```

## Adding Your Own Tracer

To add a new type of photometric observable, follow these steps.

### Step 1: Create Your Tracer Class

```python
# cloelib/observables/my_new_tracer.py
from cloelib.observables.photo.tracer import Tracer
from cloelib.cosmology.cosmology import Perturbations
import numpy as np
import jax.numpy as jnp

class CMBLensingTracer:
    """Tracer for CMB lensing convergence."""

    def __init__(
        self,
        perturbations: Perturbations,
        z: np.ndarray,
        z_cmb: float = 1100.0,  # CMB redshift
    ):
        """
        Initialize CMB lensing tracer.

        Args:
            perturbations: Perturbations object
            z: Redshift grid for the Limber integral
            z_cmb: Redshift of last scattering surface
        """
        self.perturbations = perturbations
        self.background = perturbations.background
        self.z = z
        self.z_cmb = z_cmb
        self.n_z_bins = 1  # A single convergence "bin"
        self.prefact_toggle = 0  # Convergence: no spin-2 prefactor

    def get_window(self, z: np.ndarray) -> np.ndarray:
        """
        Compute CMB lensing window function.

        The window peaks at z ~ z_cmb/2 (halfway to CMB).
        """
        # Comoving distances
        chi_z = self.background.comoving_distance(z)
        chi_cmb = self.background.comoving_distance(self.z_cmb)

        # CMB lensing efficiency: peaks halfway
        efficiency = (chi_cmb - chi_z) / chi_cmb * chi_z / chi_cmb
        efficiency[z >= self.z_cmb] = 0.0  # No lensing beyond CMB

        # Hubble parameter
        H_z = self.background.hubble_parameter(z, units="1/Mpc")

        # Window function
        window = 1.5 * self.background.Omega_m(0.0) * (1 + z) * H_z * efficiency

        return window
```

### Step 2: Add to Package

Update `cloelib/observables/__init__.py`:

```python
from cloelib.observables.my_new_tracer import CMBLensingTracer

__all__ = [
    # ... existing exports
    "CMBLensingTracer",
]
```

### Step 3: Write Tests

```python
# tests/test_my_new_tracer.py
import pytest
import numpy as np
from cloelib.cosmology.camb_cosmology import CAMBBackground, CAMBLinearPerturbations
from cloelib.observables.my_new_tracer import CMBLensingTracer

def test_cmb_lensing_tracer():
    """Test CMB lensing tracer."""
    bg = CAMBBackground(H0=67.5, ...)
    z = np.linspace(0.1, 2.0, 50)
    pert = CAMBLinearPerturbations(background=bg, redshifts=z)

    tracer = CMBLensingTracer(perturbations=pert, z=z)

    window = tracer.get_window(z)

    # Check shape
    assert window.shape == z.shape

    # Window should peak somewhere between 0 and z_cmb
    peak_idx = np.argmax(window)
    assert 0 < z[peak_idx] < tracer.z_cmb

    # Window should be zero beyond z_cmb
    z_high = np.array([1200.0])
    assert tracer.get_window(z_high)[0] == 0.0
```

## Tips & Tricks

### Protocol Compliance

Always verify your implementation:

```python
from cloelib.observables.photo.tracer import Tracer

assert isinstance(my_tracer, Tracer)
```

### Nuisance Parameters

Keep nuisance parameters in a dictionary:

```python
nuisance = {
    'bias': 1.5,
    'm_bias': 0.01,
    'photo_z_error': 0.03,
}

tracer = MyTracer(perturbations=pert, nuisance_params=nuisance)
```

This makes it easy to vary parameters in MCMC!

### Performance

These calculations are invoked frequently during likelihood evaluation:

```python
from functools import lru_cache

class MyTracer:
    @lru_cache(maxsize=128)
    def _get_window_cached(self, z_tuple):
        z = np.array(z_tuple)
        return self._compute_window(z)

    def get_window(self, z):
        return self._get_window_cached(tuple(z.flat))
```

### JAX Compatibility

If using JAX, avoid Python control flow:

```python
# ❌ Bad (won't JIT)
if z > 1.0:
    result = compute_high_z(z)
else:
    result = compute_low_z(z)

# Good (JIT-able)
result = jnp.where(z > 1.0, compute_high_z(z), compute_low_z(z))
```

## Next Steps

Ready to compute final statistics with your observables?

- [Summary Statistics](../summary_statistics/index.md) – Combine tracers into C_ℓ and multipoles
- [Perturbations](../perturbations.md) – Review structure formation
- [Background](../background.md) – Review the foundation
- [API Reference](../../api.md) – Full technical details
- [Gravitational-Wave Observables](gw.md) – Compute windows for GW sources
- [Back to Observables](index.md) – Review all observables
- [Back to Overview](../index.md) – Review the architecture
