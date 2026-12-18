"""Synthetic sanity check for the optional pyGIMLi 2D refraction adapter.

Run this script with the Python environment that contains pyGIMLi.
It checks plumbing and approximate recovery in a simple homogeneous case,
not field accuracy or suitability for engineering interpretation.
"""
import numpy as np
from refraction_tomography import invert_first_arrivals

x = np.arange(12, dtype=float) * 5.0
shot_positions = [0.0, 15.0, 30.0, 45.0, 55.0]
true_velocity = 350.0
picks = []
for shot_index, source_x in enumerate(shot_positions):
    for receiver_index, receiver_x in enumerate(x, start=1):
        if abs(receiver_x - source_x) < 1e-9:
            continue
        picks.append({
            "shot_id": str(shot_index),
            "receiver_index_1based": receiver_index,
            "receiver_x_m": float(receiver_x),
            "source_x_m": float(source_x),
            "travel_time_s": abs(receiver_x - source_x) / true_velocity,
            "uncertainty_s": 0.0005,
            "quality": "synthetic exact homogeneous",
            "accepted": True,
        })

_, manager, velocity, chi2 = invert_first_arrivals(
    picks, max_iterations=6, cell_area_m2=10.0, secondary_nodes=2
)
median_velocity = float(np.median(velocity))
relative_error = abs(median_velocity - true_velocity) / true_velocity
print(f"picks={len(picks)} sensors={manager.data.sensorCount()} cells={len(velocity)}")
print(f"true_vp={true_velocity:.1f} median_vp={median_velocity:.2f} m/s")
print(f"median_relative_error={relative_error:.3%} chi2={chi2:.5f}")
assert np.isfinite(chi2) and len(velocity) > 0 and relative_error < 0.15
print("synthetic_refraction_adapter_check PASS")
