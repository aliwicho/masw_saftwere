"""Synthetic checks for first-break proposals and editable pick CSV."""
import numpy as np
from first_breaks import suggest_first_breaks, format_pick_table, parse_pick_table

fs = 1000.0
sample_count = 600
x = np.arange(12, dtype=float) * 2.0
rng = np.random.default_rng(7)
traces = 0.02 * rng.normal(size=(sample_count, len(x)))
true_samples = 80 + np.arange(len(x)) * 8
for channel, arrival in enumerate(true_samples):
    k = np.arange(20)
    traces[arrival:arrival + 20, channel] += 4 * np.sin(2 * np.pi * 90 * k / fs) * np.exp(-k / 10)

suggestions = suggest_first_breaks(
    traces, fs, x, -10.0, sta_ms=4.0, lta_ms=40.0, threshold=2.0
)
picked_samples = np.asarray([row["travel_time_s"] * fs for row in suggestions])
error = picked_samples - true_samples
print(f"synthetic onset median absolute error={np.median(np.abs(error)):.1f} samples; max={np.max(np.abs(error)):.1f}")
assert np.max(np.abs(error)) <= 5

rows = [{"receiver_index_1based": i + 1, "receiver_x_m": float(x[i]),
         "source_x_m": -10.0, "shot_time_correction_s": 0.003,
         "travel_time_s": float(suggestions[i]["travel_time_s"]),
         "uncertainty_s": 0.004, "quality": "STA/LTA proposal", "accepted": False}
        for i in range(4)]
table = format_pick_table(rows, "synthetic")
parsed = parse_pick_table(table)
assert len(parsed) == 4 and not any(row["accepted"] for row in parsed)
assert all(row["shot_time_correction_s"] == 0.003 for row in parsed)
print("editable CSV roundtrip and unaccepted default PASS")
