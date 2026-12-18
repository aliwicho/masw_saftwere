"""Import externally picked dispersion curves without hiding ambiguous picks."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd


def _key(label):
    return re.sub(r"[^a-z0-9]+", "", str(label).lower())


def _find_column(frame, aliases):
    indexed = {_key(name): name for name in frame.columns}
    for alias in aliases:
        if _key(alias) in indexed:
            return indexed[_key(alias)]
    return None


def read_dispersion_csv(path):
    """Read common frequency/phase-velocity CSV schemas into validated arrays.

    Near-duplicate frequencies are flagged rather than averaged, since they
    can represent repeat or alternate-mode picks that need interpreter review.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Curve CSV not found: {path}")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Could not read curve CSV: {exc}") from exc
    if len(frame.columns) < 2 or len(frame) < 2:
        raise ValueError("The CSV must contain at least two rows and two columns.")

    frequency_col = _find_column(frame, (
        "frequency", "frequency_hz", "freq", "freq_hz", "f_hz", "f0",
    ))
    velocity_col = _find_column(frame, (
        "phase_velocity", "phase_velocity_m_s", "phasevelocity", "velocity",
        "velocity_m_s", "c_m_s", "c0",
    ))
    if frequency_col is None or velocity_col is None or frequency_col == velocity_col:
        numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
        if len(numeric) < 2:
            numeric = [c for c in frame.columns if pd.to_numeric(frame[c], errors="coerce").notna().sum() >= 2]
        if len(numeric) < 2:
            raise ValueError("Could not identify numeric frequency and phase-velocity columns.")
        frequency_col, velocity_col = numeric[:2]

    result = {
        "frequency": pd.to_numeric(frame[frequency_col], errors="coerce").to_numpy(dtype=float),
        "velocity": pd.to_numeric(frame[velocity_col], errors="coerce").to_numpy(dtype=float),
    }
    low_col = _find_column(frame, ("lower", "lower_bound", "c_low", "velocity_low", "phase_velocity_low"))
    if low_col is None:
        low_col = _find_column(frame, ("c_low_m_s", "velocity_lower", "phase_velocity_lower"))
    up_col = _find_column(frame, ("upper", "upper_bound", "c_up", "velocity_up", "phase_velocity_up"))
    if up_col is None:
        up_col = _find_column(frame, ("c_up_m_s", "velocity_upper", "phase_velocity_upper"))
    if (low_col is None) != (up_col is None):
        raise ValueError("Provide both lower and upper uncertainty columns, or neither.")
    if low_col is not None:
        result["low"] = pd.to_numeric(frame[low_col], errors="coerce").to_numpy(dtype=float)
        result["up"] = pd.to_numeric(frame[up_col], errors="coerce").to_numpy(dtype=float)

    freq, vel = result["frequency"], result["velocity"]
    if len(freq) < 2 or not np.all(np.isfinite(freq)) or not np.all(np.isfinite(vel)):
        raise ValueError("Frequency and velocity columns must contain finite numbers in every row.")
    if np.any(freq <= 0) or np.any(vel <= 0):
        raise ValueError("Frequency and phase velocity values must be positive.")
    # Round below the meaningful display precision so floating-point copies
    # of the same FFT bin are still flagged for visual resolution.
    frequency_key = np.round(freq, decimals=6)
    unique, counts = np.unique(frequency_key, return_counts=True)
    duplicate_freq = unique[counts > 1]
    warnings = []
    if len(duplicate_freq):
        preview = ", ".join(f"{f:g} Hz" for f in duplicate_freq[:6])
        warnings.append(
            f"Repeated frequency bins ({preview}) may be overlapping/alternate picks. Remove the unwanted row(s) "
            "before applying; the importer will not average or discard them."
        )
    ordered_frequency = np.sort(freq)
    gaps = np.diff(ordered_frequency)
    large_gaps = np.flatnonzero(gaps > 4.0)
    if len(large_gaps):
        examples = ", ".join(
            f"{ordered_frequency[i]:g}–{ordered_frequency[i+1]:g} Hz" for i in large_gaps[:4]
        )
        warnings.append(
            f"The picked curve has {len(large_gaps)} frequency gap(s) over 4 Hz ({examples}). "
            "Review whether separate branches/ranges were combined before inversion."
        )
    if "low" in result:
        low, up = result["low"], result["up"]
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(up)):
            raise ValueError("Uncertainty columns must contain finite values in every row.")
        if np.any(low <= 0) or np.any(up <= low) or np.any(vel < low) or np.any(vel > up):
            raise ValueError("Every row must satisfy 0 < lower bound ≤ velocity ≤ upper bound.")
    order = np.argsort(freq, kind="stable")
    return {name: values[order] for name, values in result.items()}, str(path.resolve()), warnings
