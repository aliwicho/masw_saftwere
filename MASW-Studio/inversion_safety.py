"""Small safeguards for the MASWavesPy FDMA inversion interface."""
from __future__ import annotations

import numpy as np


def avoid_fdma_singular_velocity_grid(c_test: dict, initial: dict) -> dict:
    """Avoid exact trial-velocity equality with any initial layer Vp or Vs.

    MASWavesPy's Cython FDMA recursion divides by vertical wavenumbers. If a
    trial velocity equals a layer P or S velocity exactly, the corresponding
    term can be zero and the forward calculation raises ``ZeroDivisionError``.
    This shifts the trial-grid origin by at most a few millionths of one step,
    and records both requested and effective values for reproducibility.
    """
    adjusted = dict(c_test)
    step = float(adjusted["step"])
    requested_min = float(adjusted["min"])
    max_velocity = float(adjusted["max"])
    singular_speeds = np.r_[initial["alpha"], initial["beta"]].astype(float)
    singular_speeds = singular_speeds[
        np.isfinite(singular_speeds)
        & (singular_speeds >= requested_min)
        & (singular_speeds < max_velocity)
    ]
    offsets = (0.0, 1e-7, 3e-7, 7e-7, 1.3e-6, 2.1e-6)
    tolerance = max(1e-10, step * 1e-10)
    for fraction in offsets:
        start = requested_min + fraction * step
        if singular_speeds.size:
            indices = np.rint((singular_speeds - start) / step)
            on_grid = np.abs(start + indices * step - singular_speeds) <= tolerance
            if np.any(on_grid):
                continue
        adjusted["min"] = start
        adjusted["requested_min"] = requested_min
        adjusted["fdma_grid_offset_fraction"] = fraction
        return adjusted
    raise ValueError(
        "Could not place the FDMA velocity grid away from layer Vp/Vs singularities. "
        "Change the velocity search minimum or step slightly."
    )
