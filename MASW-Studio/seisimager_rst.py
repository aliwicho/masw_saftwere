"""Reader/writer for the observed SeisImager/WaveEq 1D dispersion RST layout.

The six-column pick rows and count/footer layout were inspected against the
user's WaveEq RST files (1.rst through 6.rst). Preserve the footer layout while
writing clean site metadata, metric units, frequency (Hz), and phase velocity.
"""
from pathlib import Path

import numpy as np


def read_rst(path):
    """Read an observed WaveEq 1D curve RST into sorted frequency/velocity arrays."""
    path = Path(path)
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "latin-1"
    lines = raw.decode(encoding).splitlines()
    if not lines:
        raise ValueError("The RST file is empty.")
    try:
        count = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError("Unsupported RST: first line is not the dispersion-point count.") from exc
    if count < 2 or len(lines) < count + 1:
        raise ValueError("RST needs a point count and at least two complete curve rows.")
    data = []
    for line_no, line in enumerate(lines[1:count + 1], start=2):
        fields = line.split()
        if len(fields) < 6:
            raise ValueError(f"RST curve row {line_no} has fewer than six fields.")
        try:
            velocity, frequency = float(fields[0]), float(fields[2])
        except ValueError as exc:
            raise ValueError(f"RST curve row {line_no} has invalid velocity/frequency values.") from exc
        if not np.isfinite(velocity) or not np.isfinite(frequency) or velocity <= 0 or frequency <= 0:
            raise ValueError(f"RST curve row {line_no} has non-positive or non-finite values.")
        data.append((frequency, velocity))
    data.sort()
    return {"frequency": np.asarray([x[0] for x in data]),
            "velocity": np.asarray([x[1] for x in data])}


def write_rst(path, frequency_hz, velocity_m_s):
    """Write a WaveEq 1D dispersion RST using the observed six-column row layout."""
    path = Path(path)
    f = np.asarray(frequency_hz, dtype=float).ravel()
    c = np.asarray(velocity_m_s, dtype=float).ravel()
    if len(f) != len(c) or len(f) < 2:
        raise ValueError("A dispersion curve needs at least two frequency/velocity pairs.")
    if not (np.isfinite(f).all() and np.isfinite(c).all() and (f > 0).all() and (c > 0).all()):
        raise ValueError("Frequency and phase velocity must be finite positive values.")
    order = np.argsort(f)
    f, c = f[order], c[order]
    if np.any(np.diff(f) <= 0):
        raise ValueError("RST export needs unique frequencies; isolate a single dispersion mode first.")
    rows = [f"{len(f):3d} "]
    rows.extend(f" {vel:.6f} 0.000000 {freq:.6f} 1.000000 0 -1.000000"
                for freq, vel in zip(f, c))
    # WaveEq's observed footer layout; site-specific fields remain neutral.
    rows.extend([
        " 0 ", " 0 0 0 0 0.000000 0.000000 ", "0", " 0.000000 ", "0 0.700000 ",
        "//* HEADER_information *//", "0", "", "-1000.000000 -1000.000000", "0.000000",
        "//* SITE_information *//", "//* Community_velocity_model_information *//",
        "0.000000 0.000000", "//* Acquisition_Date *//", "", "//* UNIT *//", "m",
        "//* LOVE_WAVE *//", " 0 ", "//* SESAME_Criteria *//",
        "0.000000 0 0.000000 0.000000", "//* AVS and IBC Site class *//",
        "0.000000 m/s Site class = ", "0", " 0 ", " 0 ",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-16")
    return path
