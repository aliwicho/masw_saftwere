"""Careful SEG-2 reader and a plain-language summary of the parsed headers."""
from __future__ import annotations

import warnings
import numpy as np
from obspy import read

OBS_HEADER_WARNING = "Many companies use custom defined SEG2 header variables."


def read_seg2(path):
    """Read a SEG-2 file (including files with a .dat suffix) and report headers.

    ObsPy's generic vendor-header warning is captured and returned in the report
    so the interface can show measured fields and valid channel counts instead
    of flooding the user with the same warning once per trace/file.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stream = read(str(path), format="SEG2")
    if not stream:
        raise ValueError("SEG-2 file contains no traces.")

    arrays = [np.asarray(trace.data, dtype=np.float64) for trace in stream]
    lengths = {len(a) for a in arrays}
    if len(lengths) != 1:
        raise ValueError("SEG-2 traces have different sample counts; trim/resample them explicitly before MASW.")
    matrix = np.column_stack(arrays)
    finite = np.all(np.isfinite(matrix), axis=0)
    nonzero = np.max(np.abs(np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)), axis=0) > 0
    usable = finite & nonzero
    header = stream[0].stats.seg2
    rates = np.asarray([float(trace.stats.sampling_rate) for trace in stream])
    delays = []
    skews = []
    for trace in stream:
        raw_delay = trace.stats.seg2.get("DELAY")
        try:
            delays.append(float(raw_delay))
        except (TypeError, ValueError):
            delays.append(np.nan)
        raw_skew = trace.stats.seg2.get("SKEW")
        try:
            skews.append(float(raw_skew))
        except (TypeError, ValueError):
            skews.append(np.nan)
    positions = []
    for trace in stream:
        raw_x = trace.stats.seg2.get("RECEIVER_LOCATION")
        try:
            positions.append(float(raw_x))
        except (TypeError, ValueError):
            positions.append(np.nan)
    messages = [str(item.message) for item in caught]
    return stream, matrix, {
        "total_traces": len(stream),
        "valid_channels_1based": (np.flatnonzero(usable) + 1).tolist(),
        "empty_or_invalid_channels_1based": (np.flatnonzero(~usable) + 1).tolist(),
        "samples": int(matrix.shape[0]),
        "sampling_rate_hz": float(np.median(rates)),
        "sample_interval_ms": 1000.0 / float(np.median(rates)),
        "rates_equal": bool(np.allclose(rates, rates[0])),
        "start_time": str(stream[0].stats.starttime),
        "source_location": header.get("SOURCE_LOCATION"),
        "receiver_locations_m": positions,
        "trace_delays_s": delays,
        "trace_skews_s": skews,
        "skew_uniform_across_channels": bool(
            np.all(np.isfinite(skews)) and np.allclose(skews, skews[0], rtol=0, atol=1e-9)
        ),
        "vendor_header_warning": any(OBS_HEADER_WARNING in message for message in messages),
        "other_warnings": [message for message in messages if OBS_HEADER_WARNING not in message],
        "header_keys": sorted(str(key) for key in header),
    }
