"""Synthetic checks for 2D MASW Vs profile assembly."""
import numpy as np
from vs_section import build_vs_section, time_averaged_vs

profiles = [
    {"profile_id": "A", "x_m": 0.0, "z_m": [1.0, 3.0], "vs_m_s": [100.0, 200.0, 500.0]},
    {"profile_id": "B", "x_m": 10.0, "z_m": [2.0, 4.0], "vs_m_s": [200.0, 300.0, 600.0]},
    {"profile_id": "C", "x_m": 20.0, "z_m": [1.0, 3.0], "vs_m_s": [300.0, 400.0, 700.0]},
]
section = build_vs_section(profiles, x_step_m=5.0, z_step_m=0.5, z_max_m=2.0)
assert np.allclose(section["x_m"], [0, 5, 10, 15, 20])
assert np.allclose(section["z_m"], [0, .5, 1, 1.5, 2])
assert section["vs_m_s"].shape == (5, 5)
assert np.allclose(section["vs_m_s"][0], [100, 150, 200, 250, 300])
assert np.isfinite(section["vs_m_s"]).all()
try:
    build_vs_section(profiles[:1])
except ValueError:
    pass
else:
    raise AssertionError("One profile must not be presented as a lateral section.")
print("2D profile sampling, lateral interpolation, and no-single-profile guard PASS")
assert np.allclose(time_averaged_vs([1, 2, 4, 10], [100, 200], [2]),
                   [100, 100, 4 / (2 / 100 + 2 / 200), 10 / (2 / 100 + 8 / 200)])
print("VsZ travel-time averaging including half-space PASS")
