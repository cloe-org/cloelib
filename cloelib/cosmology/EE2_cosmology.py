"""Deprecated: EuclidEmulator2 now lives in `cloelib.cosmology.EE_cosmology`.

``EE2NonLinearPerturbations(background, linearperturbations, redshifts)`` is
``EENonLinearPerturbations(background, linearperturbations, redshifts,
emulator="EE2", delta_ln_z=None)``: EuclidEmulator2 emulated at every requested redshift,
so the results are unchanged. ``EENonLinearPerturbations`` itself defaults to
EuclidEmulator2 emulated at redshifts 0.036 apart in ln(1 + z) (40 over
0 <= z <= 3). This module is kept so existing code
keeps working, and will be removed in a future release.
"""

# General imports
import warnings

import numpy as np

# cloelib imports
from cloelib.cosmology.cosmology import Background
from cloelib.cosmology.EE_cosmology import (
    EENonLinearPerturbations,
    LinearPerturbationsWithK,
)

__all__ = ["EE2NonLinearPerturbations", "LinearPerturbationsWithK"]


class EE2NonLinearPerturbations(EENonLinearPerturbations):
    """Deprecated: `EENonLinearPerturbations` with ``emulator="EE2"`` and ``delta_ln_z=None``."""

    def __init__(
        self,
        background: Background,
        linearperturbations: LinearPerturbationsWithK,
        redshifts: np.ndarray,
    ):
        """Initialize the instance; see `EENonLinearPerturbations`."""
        warnings.warn(
            "EE2NonLinearPerturbations is deprecated: use "
            "cloelib.cosmology.EE_cosmology.EENonLinearPerturbations with "
            'emulator="EE2" (delta_ln_z=None) to reproduce it exactly.',
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            background, linearperturbations, redshifts, emulator="EE2", delta_ln_z=None
        )
