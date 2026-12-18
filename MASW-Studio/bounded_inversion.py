"""Bounded 1D Rayleigh fundamental-mode fitting using MASWavesPy's FDMA.

This is a hypothesis fit: it assumes the supplied curve is one mode and uses
observed wavelength (c_obs / f_obs) as the independent coordinate. It does not
establish mode identity, resolution, or geological uniqueness.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import differential_evolution
from maswavespy.inversion import t_dc

try:
    from inversion_safety import avoid_fdma_singular_velocity_grid
except ImportError:
    import importlib.util
    from pathlib import Path
    _path = Path(__file__).with_name("inversion_safety.py")
    _spec = importlib.util.spec_from_file_location("masw_studio_inversion_safety", _path)
    _module = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    avoid_fdma_singular_velocity_grid = _module.avoid_fdma_singular_velocity_grid


def forward_fdma(wavelength, alpha, beta, rho, h, *, step=1.0, c_min=None, c_max=None):
    """Compute and verify FDMA root brackets at the requested wavelengths."""
    wavelength, alpha, beta, rho, h = [
        np.asarray(x, dtype=np.float64).reshape(-1) for x in (wavelength, alpha, beta, rho, h)
    ]
    n = len(h)
    if n < 1 or any(len(x) != n + 1 for x in (alpha, beta, rho)):
        raise ValueError("Use n positive thicknesses and n+1 Vp, Vs, and density values.")
    if (not len(wavelength) or any(not np.all(np.isfinite(x)) for x in (wavelength, alpha, beta, rho, h))
            or any(np.any(x <= 0) for x in (wavelength, alpha, beta, rho, h))):
        raise ValueError("Wavelengths and model values must be finite and positive.")
    if np.any(alpha <= np.sqrt(4.0 / 3.0) * beta):
        raise ValueError("Vp must exceed sqrt(4/3) × Vs for positive elastic bulk modulus.")
    step = float(step)
    c_min = float(0.5 * np.min(beta) if c_min is None else c_min)
    c_max = float(1.1 * np.max(beta) if c_max is None else c_max)
    if not np.isfinite(step + c_min + c_max) or step <= 0 or c_min <= 0 or c_max <= c_min + 2 * step:
        raise ValueError("Invalid FDMA phase-velocity search grid.")
    grid_info = avoid_fdma_singular_velocity_grid(
        {"min": c_min, "max": c_max, "step": step, "delta_c": c_max - c_min + step},
        {"alpha": alpha, "beta": beta},
    )
    grid = np.arange(grid_info["min"], c_max, step, dtype=np.float64)
    order = np.argsort(wavelength)
    sorted_lam = np.ascontiguousarray(wavelength[order])
    # Reset the root search at every wavelength, including velocity reversals.
    predicted = np.asarray(t_dc.compute_fdma(
        grid, step, sorted_lam, n, alpha, beta, rho, h, c_max - c_min + 2 * step,
    ), dtype=float)
    if (not np.all(np.isfinite(predicted)) or np.any(predicted <= grid[0])
            or np.any(predicted > grid[-1] + step * 1e-6)):
        raise RuntimeError("FDMA did not find a root inside the phase-velocity grid.")
    indices = (predicted - grid[0]) / step
    if not np.allclose(indices, np.rint(indices), rtol=0, atol=1e-6):
        raise RuntimeError("FDMA returned an invalid root-grid value.")
    alpha2, beta2 = alpha**2, beta**2
    for c, lam in zip(predicted, sorted_lam):
        args = (2 * np.pi / lam, n, alpha, beta, rho, h, alpha2, beta2)
        if t_dc.fdma(float(c - step), *args) * t_dc.fdma(float(c), *args) > 0:
            raise RuntimeError("FDMA root bracket could not be verified.")
    result = np.empty_like(predicted)
    result[order] = predicted
    return result


def fit_bounded_profile(frequency, velocity, lower, upper, initial, vs_bounds, h_bounds, *,
                        vp_policy="fixed", loss="huber", seed=42, maxiter=30,
                        popsize=6, grid_step=2.0, starts=3):
    """Fit Vs and finite-layer thickness within explicit bounds.

    Vp is fixed to the initial model or scaled at its initial Vp/Vs ratio;
    density remains fixed. Curve bounds supply residual scales, not statistical
    standard deviations. The returned best fit is not a uniqueness estimate.
    """
    frequency, velocity, lower, upper = [np.asarray(x, dtype=float).reshape(-1)
                                         for x in (frequency, velocity, lower, upper)]
    beta0, alpha0, rho, h0 = [np.asarray(initial[k], dtype=float).reshape(-1)
                              for k in ("beta", "alpha", "rho", "h")]
    n = len(h0)
    vs_bounds, h_bounds = np.asarray(vs_bounds, dtype=float), np.asarray(h_bounds, dtype=float)
    if (len(frequency) < 3 or any(len(x) != len(frequency) for x in (velocity, lower, upper))
            or any(len(x) != n + 1 for x in (beta0, alpha0, rho))
            or vs_bounds.shape != (n + 1, 2) or h_bounds.shape != (n, 2)):
        raise ValueError("Curve, layer model, and bound dimensions do not agree.")
    if any(not np.all(np.isfinite(x)) for x in (frequency, velocity, lower, upper, beta0, alpha0, rho, h0, vs_bounds, h_bounds)):
        raise ValueError("All curve, model, and bound values must be finite.")
    if (any(np.any(x <= 0) for x in (frequency, velocity, lower, beta0, alpha0, rho, h0, vs_bounds, h_bounds))
            or np.any(lower > velocity) or np.any(upper < velocity) or np.any(upper <= lower)
            or np.any(vs_bounds[:, 1] <= vs_bounds[:, 0]) or np.any(h_bounds[:, 1] <= h_bounds[:, 0])):
        raise ValueError("Use positive, increasing parameter bounds and valid curve uncertainty bounds.")
    if vp_policy not in ("fixed", "ratio") or loss not in ("huber", "squared"):
        raise ValueError("Choose fixed/ratio Vp and huber/squared loss.")
    if int(maxiter) < 1 or int(popsize) < 4 or int(starts) < 1 or not np.isfinite(grid_step) or grid_step <= 0:
        raise ValueError("Use positive iterations/grid step and number of starts, with population size at least 4.")
    wavelength = velocity / frequency
    sigma = (upper - lower) / 2.0
    bounds = np.vstack((vs_bounds, h_bounds))
    c_min = max(0.01, 0.5 * float(np.min(vs_bounds[:, 0])))
    c_max = 1.1 * float(np.max(vs_bounds[:, 1]))

    def unpack(x):
        beta, h = np.asarray(x[:n + 1]), np.asarray(x[n + 1:])
        alpha = alpha0 if vp_policy == "fixed" else (alpha0 / beta0) * beta
        return alpha, beta, h

    def objective(x):
        alpha, beta, h = unpack(x)
        try:
            predicted = forward_fdma(wavelength, alpha, beta, rho, h, step=grid_step, c_min=c_min, c_max=c_max)
            residual = (predicted - velocity) / sigma
            if loss == "squared":
                return float(np.mean(residual**2))
            absolute = np.abs(residual)
            return float(np.mean(np.where(absolute <= 1, 0.5 * residual**2, absolute - 0.5)))
        except (ValueError, RuntimeError, ZeroDivisionError, FloatingPointError, OverflowError):
            return 1e12

    x0 = np.clip(np.r_[beta0, h0], bounds[:, 0], bounds[:, 1])
    candidates = []
    for run in range(int(starts)):
        candidate = differential_evolution(
            objective, bounds, seed=int(seed) + run, maxiter=int(maxiter), popsize=int(popsize),
            polish=False, x0=x0, updating="immediate", tol=1e-3,
        )
        if np.isfinite(candidate.fun) and candidate.fun < 1e11:
            candidates.append(candidate)
    if not candidates:
        raise RuntimeError("No valid forward model was found inside the supplied bounds.")
    result = min(candidates, key=lambda candidate: candidate.fun)
    alpha, beta, h = unpack(result.x)
    final_step = min(float(grid_step) / 4.0, 0.25)
    predicted = forward_fdma(wavelength, alpha, beta, rho, h, step=final_step, c_min=c_min, c_max=c_max)
    residual = predicted - velocity
    return {
        "beta": beta.tolist(), "alpha": alpha.tolist(), "rho": rho.tolist(), "h": h.tolist(),
        "z": np.cumsum(h).tolist(), "frequency_hz": frequency.tolist(), "observed_m_s": velocity.tolist(),
        "lower_m_s": lower.tolist(), "upper_m_s": upper.tolist(), "wavelength_m": wavelength.tolist(),
        "predicted_m_s": predicted.tolist(), "residual_m_s": residual.tolist(),
        "metrics": {"rmse_m_s": float(np.sqrt(np.mean(residual**2))),
                    "mae_m_s": float(np.mean(np.abs(residual))),
                    "max_abs_m_s": float(np.max(np.abs(residual))),
                    "fraction_within_bounds": float(np.mean((predicted >= lower) & (predicted <= upper)))},
        "settings": {"vp_policy": vp_policy, "loss": loss, "seed": int(seed), "maxiter": int(maxiter),
                     "popsize": int(popsize), "starts": int(starts), "grid_step_m_s": float(grid_step), "final_step_m_s": final_step,
                     "vs_bounds": vs_bounds.tolist(), "h_bounds": h_bounds.tolist(),
                     "initial_alpha": alpha0.tolist(), "initial_beta": beta0.tolist(), "initial_h": h0.tolist()},
        "optimizer": {"objective": float(result.fun), "evaluations": int(sum(c.nfev for c in candidates)),
                      "iterations": int(sum(c.nit for c in candidates)), "converged": bool(result.success),
                      "message": str(result.message), "starts_requested": int(starts),
                      "starts_succeeded": len(candidates), "candidate_objectives": [float(c.fun) for c in candidates],
                      "candidate_models": [np.asarray(c.x, dtype=float).tolist() for c in candidates]},
    }
