"""Synthetic plumbing and recovery check for bounded FDMA fitting."""
import numpy as np

from bounded_inversion import forward_fdma, fit_bounded_profile


def main():
    truth = {"beta": np.array([190., 420.]), "alpha": np.array([900., 1800.]),
             "rho": np.array([1800., 2000.]), "h": np.array([5.5])}
    wavelength = np.geomspace(2.5, 40., 32)
    c = forward_fdma(wavelength, truth["alpha"], truth["beta"], truth["rho"], truth["h"], step=.25)
    frequency = c / wavelength
    initial = {"beta": [210., 460.], "alpha": truth["alpha"], "rho": truth["rho"], "h": [6.5]}
    result = fit_bounded_profile(
        frequency, c, c - 5., c + 5., initial,
        [[150., 240.], [320., 550.]], [[3., 9.]],
        seed=123, maxiter=35, popsize=6, grid_step=2., loss="squared",
    )
    rmse = result["metrics"]["rmse_m_s"]
    print("synthetic Vs", result["beta"], "h", result["h"], "curve RMSE", rmse,
          "evaluations", result["optimizer"]["evaluations"])
    assert rmse < 3.0
    assert np.allclose(result["beta"], truth["beta"], rtol=.10)
    assert np.allclose(result["h"], truth["h"], rtol=.15)
    print("bounded FDMA synthetic recovery PASS (same forward kernel)")


if __name__ == "__main__":
    main()
