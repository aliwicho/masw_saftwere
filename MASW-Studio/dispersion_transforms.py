"""Alternative, inspectable MASW wavefield transforms for MASW Studio."""
from __future__ import annotations

import numpy as np
from maswavespy.dispersion import ElementDC
from scipy.signal.windows import tukey

METHODS = {
    "phase_shift": "Phase shift (MASWavesPy-compatible)",
    "fdbf": "Amplitude-weighted frequency-domain beamformer",
}


def compute_element_dc(record, c_min, c_max, c_step, *, method="phase_shift",
                       time_start_ms=0.0, time_end_ms=0.0, taper_percent=0.0):
    """Transform a RecordMC gather into an ElementDC-compatible object.

    ``phase_shift`` uses equal per-trace phase weights, following the
    MASWavesPy/Park phase-shift transform. ``fdbf`` uses the complex trace
    spectra as weights in a plane-wave delay-and-sum beamformer, then
    normalizes each frequency row by its own maximum for display/picking.
    Both return the same frequency and velocity grids so results can be
    compared directly. The FK-like beamformer is not the HRFK/Capon method.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown transform {method!r}; choose one of {tuple(METHODS)}.")
    c_min, c_max, c_step = float(c_min), float(c_max), float(c_step)
    start_ms, end_ms, taper_percent = float(time_start_ms), float(time_end_ms), float(taper_percent)
    if c_min <= 0 or c_max <= c_min or c_step <= 0:
        raise ValueError("Require 0 < c_min < c_max and c_step > 0.")
    if start_ms < 0 or end_ms < 0 or not 0 <= taper_percent <= 100:
        raise ValueError("Time limits must be non-negative and taper must be 0–100 percent.")

    traces = np.asarray(record._direction_record(), dtype=np.float64)
    if traces.ndim != 2 or traces.shape[1] != int(record.n):
        raise ValueError("The oriented gather must have shape (samples, receivers).")
    fs = float(record.fs)
    n_samples = traces.shape[0]
    start = int(round(start_ms * fs / 1000.0))
    stop = n_samples if end_ms == 0 else int(round(end_ms * fs / 1000.0))
    if start >= n_samples or stop <= start or stop > n_samples:
        raise ValueError(
            f"Time window {start_ms:g}–{end_ms or n_samples/fs*1000:g} ms falls outside "
            f"the {n_samples/fs*1000:g} ms record or is too short."
        )
    u = traces[start:stop].copy()
    if u.shape[0] < 8:
        raise ValueError("At least 8 samples must remain inside the selected time window.")
    if not np.all(np.isfinite(u)):
        raise ValueError("The selected traces contain non-finite samples.")
    if taper_percent:
        u *= tukey(u.shape[0], alpha=taper_percent / 100.0)[:, None]

    spectrum = np.fft.fft(u, axis=0)
    f = np.fft.fftfreq(u.shape[0], d=1.0 / fs)
    c = np.arange(c_min, c_max + c_step * 0.5, c_step, dtype=np.float64)
    x = float(record.x1) + np.arange(int(record.n), dtype=np.float64) * float(record.dx)
    A = np.zeros((len(f), len(c)), dtype=np.float64)
    chunk_size = 64

    for begin in range(0, len(f), chunk_size):
        end = min(begin + chunk_size, len(f))
        f_chunk = f[begin:end]
        u_chunk = spectrum[begin:end]
        steering = np.exp(
            2j * np.pi * f_chunk[:, None, None] * x[None, None, :] / c[None, :, None]
        )
        if method == "phase_shift":
            magnitude = np.abs(u_chunk)
            unit_phase = np.divide(
                u_chunk, magnitude, out=np.zeros_like(u_chunk), where=magnitude > 0
            )
            beam = np.sum(unit_phase[:, None, :] * steering, axis=2)
            A[begin:end] = np.abs(beam) / int(record.n)
        else:
            beam = np.sum(u_chunk[:, None, :] * steering, axis=2)
            weight_sum = np.sum(np.abs(u_chunk), axis=1, keepdims=True)
            coherence = np.divide(
                np.abs(beam), weight_sum,
                out=np.zeros(beam.shape, dtype=np.float64), where=weight_sum > 0,
            )
            row_max = np.max(coherence, axis=1, keepdims=True)
            A[begin:end] = np.divide(
                coherence, row_max,
                out=np.zeros(coherence.shape, dtype=np.float64), where=row_max > 0,
            )

    if not np.all(np.isfinite(A)):
        raise RuntimeError("The transform returned non-finite spectral values.")
    result = ElementDC(
        record.site, record.profile, record.direction, record.dx, record.x1,
        record.f_pick_min, f.astype(np.float64), c.astype(np.float64), A,
    )
    result.processing_method = method
    result.processing_settings = {
        "time_start_ms": start_ms,
        "time_end_ms": end_ms,
        "taper_percent": taper_percent,
        "normalization": "per-frequency maximum" if method == "fdbf" else "phase-stack / receiver count",
        "velocity_min_m_s": c_min,
        "velocity_max_m_s": float(c[-1]),
        "velocity_step_m_s": c_step,
    }
    return result
