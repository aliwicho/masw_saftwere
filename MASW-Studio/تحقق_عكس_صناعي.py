"""Reproduce the synthetic inversion checks for MASW Studio.
Run with the masw-env Python from the MASW-Studio directory.
"""
import numpy as np
from maswavespy.inversion import InvertDC, t_dc
from inversion_safety import avoid_fdma_singular_velocity_grid

# Regression check: integer Vp/Vs values land exactly on a 1 m/s FDMA grid.
integer_model = {
    "alpha": np.array([1800.0, 2200.0, 2600.0]),
    "beta": np.array([180.0, 320.0, 560.0]),
    "n": 2,
    "rho": np.array([1800.0, 1900.0, 2000.0]),
    "h": np.array([4.0, 10.0]),
}
integer_grid = {"min": 50.0, "max": 1000.0, "step": 1.0, "delta_c": 3.0}
safe_grid = avoid_fdma_singular_velocity_grid(integer_grid, integer_model)
integer_curve = t_dc.compute_fdma(
    np.arange(safe_grid["min"], safe_grid["max"], safe_grid["step"], dtype=float),
    safe_grid["step"], np.linspace(2.0, 30.0, 20), integer_model["n"],
    integer_model["alpha"], integer_model["beta"], integer_model["rho"],
    integer_model["h"], safe_grid["delta_c"],
)
assert np.all(np.isfinite(integer_curve))
print("singular_grid_guard", "PASS", "effective_min", safe_grid["min"])

# Known 3-layer model, deterministic low-amplitude dispersion picking error,
# and a perturbed initial model. This is a controlled algorithm smoke check.
truth = {
    "n": 2, "n_unsat": 0,
    "alpha": np.array([1800.0, 2200.0, 2600.0]),
    "nu_unsat": 0.35, "alpha_sat": 1800.0,
    "beta": np.array([185.5, 327.2, 563.7]),
    "rho": np.array([1800.0, 1900.0, 2000.0]),
    "h": np.array([4.0, 10.0]), "reversals": 0,
}
wavelength = np.linspace(2.0, 30.0, 24)
c_test = {"min": 50.0, "max": 1000.0, "step": 1.5, "delta_c": 3.0}
c_vec = np.arange(c_test["min"], c_test["max"], c_test["step"], dtype=float)
c_true = np.asarray(t_dc.compute_fdma(
    c_vec, c_test["step"], wavelength, truth["n"], truth["alpha"],
    truth["beta"], truth["rho"], truth["h"], c_test["delta_c"]), dtype=float)
noise = 2.0 * np.sin(np.linspace(0, 3 * np.pi, len(wavelength)))
c_obs = c_true + noise
initial = truth.copy()
initial["beta"] = np.array([165.3, 290.7, 500.4])
initial["h"] = np.array([3.2, 11.5])
np.random.seed(20261218)
inversion = InvertDC("synthetic", "noisy-perturbed-start", c_obs,
                     c_obs - 7.0, c_obs + 7.0, wavelength)
inversion.mc_inversion(c_test, initial,
                       {"run": 2, "bs": 15, "bh": 15, "N_max": 100})
inversion.within_boundaries(runs="all")
accepted = inversion.selected.get("beta")
count = 0 if accepted is None else len(accepted)
assert count > 0
median = inversion.median_profile(dataset="selected")
beta = np.asarray(median["beta"], dtype=float)
interfaces = np.asarray(median["z"], dtype=float)
thickness = np.diff(np.r_[0.0, interfaces])
ct = np.asarray(t_dc.compute_fdma(
    c_vec, c_test["step"], wavelength, truth["n"], truth["alpha"],
    beta, truth["rho"], thickness, c_test["delta_c"]), dtype=float)
print("accepted_models", count, "of", 200)
print("Vs_truth_m_s", truth["beta"].tolist())
print("Vs_median_m_s", beta.tolist())
print("Vs_RMSE_m_s", float(np.sqrt(np.mean((beta - truth["beta"]) ** 2))))
print("Vs_mean_abs_error_percent", float(np.mean(np.abs((beta - truth["beta"]) / truth["beta"])) * 100))
print("thickness_truth_m", truth["h"].tolist())
print("thickness_median_m", thickness.tolist())
print("thickness_RMSE_m", float(np.sqrt(np.mean((thickness - truth["h"]) ** 2))))
print("dispersion_MAE_to_noisy_curve_m_s", float(np.mean(np.abs(ct - c_obs))))
print("dispersion_MAE_to_clean_curve_m_s", float(np.mean(np.abs(ct - c_true))))
