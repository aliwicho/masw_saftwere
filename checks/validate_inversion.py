import numpy as np
from maswavespy.inversion import InvertDC, t_dc

truth = {
    "n": 2, "n_unsat": 0,
    "alpha": np.array([1800.0, 2200.0, 2600.0]),
    "nu_unsat": 0.35, "alpha_sat": 1800.0,
    "beta": np.array([185.5, 327.2, 563.7]),
    "rho": np.array([1800.0, 1900.0, 2000.0]),
    "h": np.array([4.0, 10.0]), "reversals": 0,
}
wavelength = np.linspace(2.0, 30.0, 20)
c_test = {"min": 50.0, "max": 1000.0, "step": 1.5, "delta_c": 3.0}
c_vec = np.arange(c_test["min"], c_test["max"], c_test["step"], dtype=float)
c_obs = np.asarray(t_dc.compute_fdma(c_vec, c_test["step"], wavelength, truth["n"], truth["alpha"], truth["beta"], truth["rho"], truth["h"], c_test["delta_c"]), dtype=float)
if c_obs.shape != wavelength.shape or not np.all(np.isfinite(c_obs)):
    raise RuntimeError(f"forward curve invalid: shape={c_obs.shape}; finite={np.isfinite(c_obs).all()}")

inv = InvertDC("synthetic", "truth-recovery", c_obs, c_obs - 8.0, c_obs + 8.0, wavelength)
inv.mc_inversion(c_test, truth.copy(), {"run": 1, "bs": 1, "bh": 1, "N_max": 30})
inv.within_boundaries(runs="all")
count = 0 if inv.selected.get("beta") is None else len(inv.selected["beta"])
if not count:
    raise RuntimeError("No sampled model passed the synthetic curve bounds")
med = inv.median_profile(dataset="selected")
beta_med = np.asarray(med["beta"], dtype=float)
z_med = np.asarray(med["z"], dtype=float)
h_med = np.diff(np.r_[0.0, z_med])
c_med = np.asarray(t_dc.compute_fdma(c_vec, c_test["step"], wavelength, truth["n"], truth["alpha"], beta_med, truth["rho"], h_med, c_test["delta_c"]), dtype=float)
vs_rmse = float(np.sqrt(np.mean((beta_med - truth["beta"]) ** 2)))
vs_pct = float(np.mean(np.abs((beta_med - truth["beta"]) / truth["beta"])) * 100)
h_rmse = float(np.sqrt(np.mean((h_med - truth["h"]) ** 2)))
curve_mae = float(np.mean(np.abs(c_med - c_obs)))
print("wavelength_m", wavelength.tolist())
print("accepted_models", count)
print("truth_Vs_m_s", truth["beta"].tolist())
print("median_Vs_m_s", beta_med.tolist())
print("Vs_RMSE_m_s", vs_rmse)
print("Vs_mean_abs_percent", vs_pct)
print("truth_thickness_m", truth["h"].tolist())
print("median_thickness_m", h_med.tolist())
print("thickness_RMSE_m", h_rmse)
print("median_curve_MAE_m_s", curve_mae)
print("observed_curve_velocity_range_m_s", [float(c_obs.min()), float(c_obs.max())])
