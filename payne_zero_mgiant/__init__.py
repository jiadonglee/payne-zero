"""Payne Zero for M giants: starting atmospheres, stable solves, and APOGEE fits.

``starting_atmosphere`` predicts column mass and temperature at 3000-4000 K and
rebuilds the other profiles with Payne Zero physics. ``solve_stable`` iterates
the solver from that start until the atmosphere and its TiO spectrum stop
changing. ``payne_zero_mgiant.apogee.fit_giant`` fits an APOGEE spectrum with
these atmospheres and the calibrated H-band molecular lines.
"""

import os

# Numba's default threading layer can crash when PyTorch loads a second OpenMP runtime.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

from .start import LABEL_FIELDS, label_row, rebuild, seed_atmosphere, starting_atmosphere  # noqa: E402
from .solve import FLUX_LIMITS, STABILITY_RULE, solve_stable  # noqa: E402

__all__ = [
    "FLUX_LIMITS",
    "LABEL_FIELDS",
    "STABILITY_RULE",
    "label_row",
    "rebuild",
    "seed_atmosphere",
    "solve_stable",
    "starting_atmosphere",
]
