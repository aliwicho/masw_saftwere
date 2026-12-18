"""Optional pyGIMLi adapter for reviewed first-arrival travel times."""
from __future__ import annotations

import numpy as np


def build_traveltime_data(rows):
    """Build pyGIMLi DataContainerTT from rows with accepted manual picks only."""
    try:
        import pygimli as pg
        from pygimli.physics import traveltime as tt
    except ImportError as exc:
        raise RuntimeError(
            "2D refraction inversion needs pyGIMLi. Install it into the active conda environment "
            "with: conda install -c gimli -c conda-forge pygimli"
        ) from exc
    accepted = [r for r in rows if bool(r.get("accepted", False))]
    if len(accepted) < 8:
        raise ValueError("At least 8 reviewed accepted first-arrival picks are required for a first inversion.")
    coords = []
    for row in accepted:
        coords.extend([float(row["source_x_m"]), float(row["receiver_x_m"])])
    sensors_x = np.unique(np.round(coords, 9))
    sensor_index = {float(x): i for i, x in enumerate(sensors_x)}
    sources = np.asarray([sensor_index[float(np.round(float(r["source_x_m"]), 9))] for r in accepted], dtype=int)
    receivers = np.asarray([sensor_index[float(np.round(float(r["receiver_x_m"]), 9))] for r in accepted], dtype=int)
    times = np.asarray([
        float(r["travel_time_s"]) - float(r.get("shot_time_correction_s", 0.0))
        for r in accepted
    ], dtype=float)
    sigma = np.asarray([float(r["uncertainty_s"]) for r in accepted], dtype=float)
    valid = (sources != receivers) & np.isfinite(times) & np.isfinite(sigma) & (times > 0) & (sigma > 0)
    if np.count_nonzero(valid) < 8:
        raise ValueError("Too few valid non-zero-offset observations remain after geometry checks.")
    data = tt.DataContainerTT()
    for x in sensors_x:
        data.createSensor([float(x), 0.0])
    data["s"] = sources[valid]
    data["g"] = receivers[valid]
    data["t"] = times[valid]
    # TravelTimeManager expects absolute travel-time errors in seconds.
    data["err"] = sigma[valid]
    return pg, tt, data


def invert_first_arrivals(rows, *, max_iterations=10, cell_area_m2=4.0, secondary_nodes=2,
                          regularization_lambda=20.0, use_gradient=True,
                          v_top_m_s=500.0, v_bottom_m_s=5000.0):
    """Run standard pyGIMLi first-arrival 2D travel-time tomography."""
    pg, tt, data = build_traveltime_data(rows)
    if (max_iterations < 1 or cell_area_m2 <= 0 or secondary_nodes < 0
            or regularization_lambda <= 0 or v_top_m_s <= 0 or v_bottom_m_s <= v_top_m_s):
        raise ValueError("Iterations, cell size, lambda, and velocity bounds must be positive; bottom velocity must exceed top.")
    manager = tt.TravelTimeManager(data)
    velocity = manager.invert(
        secNodes=int(secondary_nodes), paraMaxCellSize=float(cell_area_m2),
        maxIter=int(max_iterations), lam=float(regularization_lambda),
        useGradient=bool(use_gradient), vTop=float(v_top_m_s),
        vBottom=float(v_bottom_m_s), verbose=True,
    )
    chi2 = float(manager.inv.inv.chi2())
    if not np.isfinite(chi2):
        raise RuntimeError("pyGIMLi returned a non-finite chi-squared misfit.")
    return pg, manager, np.asarray(velocity, dtype=float), chi2
