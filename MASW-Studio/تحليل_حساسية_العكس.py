"""Small deterministic sensitivity matrix for synthetic MASW inversion."""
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
c_true = np.asarray(t_dc.compute_fdma(c_vec, c_test["step"], wavelength,
    truth["n"], truth["alpha"], truth["beta"], truth["rho"], truth["h"],
    c_test["delta_c"]), dtype=float)
initial = truth.copy()
initial["beta"] = np.array([165.3, 290.7, 500.4])
initial["h"] = np.array([3.2, 11.5])

for amplitude in (0.0, 2.0, 5.0):
    noise = amplitude * np.sin(np.linspace(0, 3*np.pi, len(wavelength)))
    observed = c_true + noise
    for half_width in (5.0, 7.0, 12.0):
        np.random.seed(20261218 + int(amplitude * 100) + int(half_width))
        inv = InvertDC("synthetic", f"noise-{amplitude}-bound-{half_width}",
                       observed, observed-half_width, observed+half_width, wavelength)
        inv.mc_inversion(c_test, initial.copy(),
                         {"run": 2, "bs": 15, "bh": 15, "N_max": 100})
        inv.within_boundaries(runs="all")
        chosen = inv.selected.get("beta")
        count = 0 if chosen is None else len(chosen)
        if not count:
            print(f"noise={amplitude:g} bounds=+/-{half_width:g} accepted=0/200 Vs_MAE=n/a h_MAE=n/a", flush=True)
            continue
        med = inv.median_profile(dataset="selected")
        beta = np.asarray(med["beta"], dtype=float)
        thickness = np.diff(np.r_[0.0, np.asarray(med["z"], dtype=float)])
        print(
            f"noise={amplitude:g} bounds=+/-{half_width:g} accepted={count}/200 "
            f"Vs_mean_abs_error_pct={np.mean(np.abs((beta-truth['beta'])/truth['beta']))*100:.3f} "
            f"thickness_MAE_m={np.mean(np.abs(thickness-truth['h'])):.4f}", flush=True)
