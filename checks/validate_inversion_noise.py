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
wavelength = np.linspace(2.0, 30.0, 24)
c_test = {"min": 50.0, "max": 1000.0, "step": 1.5, "delta_c": 3.0}
c_vec = np.arange(c_test["min"], c_test["max"], c_test["step"], dtype=float)
c_true = np.asarray(t_dc.compute_fdma(c_vec, c_test["step"], wavelength, truth["n"], truth["alpha"], truth["beta"], truth["rho"], truth["h"], c_test["delta_c"]), dtype=float)
# Fixed, low-amplitude perturbation standing in for picking/measurement error.
noise = 2.0 * np.sin(np.linspace(0, 3 * np.pi, len(wavelength)))
c_obs = c_true + noise
initial = truth.copy()
initial["beta"] = np.array([165.3, 290.7, 500.4])
initial["h"] = np.array([3.2, 11.5])

np.random.seed(20261218)
inv = InvertDC("synthetic", "noisy-perturbed-start", c_obs, c_obs - 7.0, c_obs + 7.0, wavelength)
inv.mc_inversion(c_test, initial, {"run": 2, "bs": 15, "bh": 15, "N_max": 100})
inv.within_boundaries(runs="all")
count = 0 if inv.selected.get("beta") is None else len(inv.selected["beta"])
if not count:
    raise RuntimeError("No sampled model passed the noisy synthetic curve bounds")
med = inv.median_profile(dataset="selected")
beta_med = np.asarray(med["beta"], dtype=float)
z_med = np.asarray(med["z"], dtype=float)
h_med = np.diff(np.r_[0.0, z_med])
c_med = np.asarray(t_dc.compute_fdma(c_vec, c_test["step"], wavelength, truth["n"], truth["alpha"], beta_med, truth["rho"], h_med, c_test["delta_c"]), dtype=float)
print("accepted_models", count)
print("total_samples", 2 * 100)
print("truth_Vs_m_s", truth["beta"].tolist())
print("median_Vs_m_s", beta_med.tolist())
print("Vs_RMSE_m_s", float(np.sqrt(np.mean((beta_med - truth["beta"]) ** 2))))
print("Vs_mean_abs_percent", float(np.mean(np.abs((beta_med - truth["beta"]) / truth["beta"])) * 100))
print("truth_thickness_m", truth["h"].tolist())
print("median_thickness_m", h_med.tolist())
print("thickness_RMSE_m", float(np.sqrt(np.mean((h_med - truth["h"]) ** 2))))
print("dispersion_MAE_vs_noisy_observations_m_s", float(np.mean(np.abs(c_med - c_obs))))
print("dispersion_MAE_vs_clean_truth_m_s", float(np.mean(np.abs(c_med - c_true))))

