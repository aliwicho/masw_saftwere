"""Multi-shot active-MASW preparation around the MASWavesPy RecordMC API.

SEG-2 headers are used only to propose geometry. Interior-source shots are
converted to the longer one-sided receiver subset and their selection is
recorded. Non-contiguous active channels are still excluded.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from maswavespy.wavefield import RecordMC
from seg2_io import read_seg2


def _number(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"SEG-2 header has no usable {label}.") from exc
    if not np.isfinite(result):
        raise ValueError(f"SEG-2 header has a non-finite {label}.")
    return result


def _read_one(path: Path):
    stream, matrix, seg2_report = read_seg2(path)
    if len(stream) < 4:
        raise ValueError(f"only {len(stream)} traces")
    sizes = {len(tr.data) for tr in stream}
    rates = {round(float(tr.stats.sampling_rate), 6) for tr in stream}
    if len(sizes) != 1 or len(rates) != 1:
        raise ValueError("traces in the file do not share one sample count and rate")
    good = np.all(np.isfinite(matrix), axis=0) & (np.max(np.abs(np.nan_to_num(matrix)), axis=0) > 0)
    idx = np.flatnonzero(good)
    if len(idx) < 4:
        raise ValueError(f"only {len(idx)} usable channels")
    if np.any(np.diff(idx) != 1):
        raise ValueError("usable channels are not contiguous; equal-spacing MASW geometry would be invalid")

    receiver_x = []
    for i in idx:
        header = stream[int(i)].stats.seg2
        receiver_x.append(_number(header.get("RECEIVER_LOCATION"), "receiver location"))
    receiver_x = np.asarray(receiver_x, dtype=float)
    dxs = np.diff(receiver_x)
    if np.any(dxs <= 0) or not np.allclose(dxs, np.median(dxs), rtol=1e-5, atol=1e-5):
        raise ValueError("valid receiver locations are not increasing and equally spaced")
    source_x = _number(stream[0].stats.seg2.get("SOURCE_LOCATION"), "source location")
    geometry_selection = "full one-sided spread"
    if source_x < receiver_x[0]:
        direction, x1 = "forward", receiver_x[0] - source_x
    elif source_x > receiver_x[-1]:
        direction, x1 = "reverse", source_x - receiver_x[-1]
    else:
        # MASWavesPy models a one-sided spread. For a source inside the line,
        # retain the side with the longer usable receiver aperture and orient
        # it away from the source. A receiver at the impact location has zero
        # offset and is excluded. Per-shot RecordMC geometry may vary within a
        # batch, so these subsets remain independently interpretable.
        left = np.flatnonzero(receiver_x < source_x)
        right = np.flatnonzero(receiver_x > source_x)
        candidates = [(len(right), "right", right), (len(left), "left", left)]
        usable = [candidate for candidate in candidates if candidate[0] >= 4]
        if not usable:
            raise ValueError(
                f"source at {source_x:g} m lies within the receiver line, but neither side has four usable receivers"
            )
        _, side, keep = max(usable, key=lambda candidate: (candidate[0], candidate[1] == "right"))
        idx = idx[keep]
        receiver_x = receiver_x[keep]
        dxs = np.diff(receiver_x)
        if side == "right":
            direction, x1 = "forward", receiver_x[0] - source_x
        else:
            direction, x1 = "reverse", source_x - receiver_x[-1]
        geometry_selection = f"interior source; used {side} side ({len(idx)} receivers)"
    return {
        "path": path,
        "stream": stream,
        "traces": matrix[:, idx],
        "valid_channels": (idx + 1).tolist(),
        "receiver_x": receiver_x,
        "source_x": source_x,
        "geometry_selection": geometry_selection,
        "direction": direction,
        "x1_m": float(x1),
        "dx_m": float(np.median(dxs)),
        "fs_hz": float(stream[0].stats.sampling_rate),
        "n": int(len(idx)),
        "samples": int(matrix.shape[0]),
        "seg2_report": seg2_report,
    }


def prepare_batch(paths, *, site="Site", profile="Profile", target_fs_hz=None,
                  f_pick_min_hz=0.0, highpass_hz=0.0, lowpass_hz=0.0,
                  remove_mean=True):
    """Load SEG-2 shots onto a common array and sampling rate.

    Returns a batch dict and a list of skipped files. The lowest file sampling
    rate is used by default; higher-rate data are anti-aliased and resampled.
    """
    accepted, skipped = [], []
    for item in paths:
        path = Path(item).expanduser()
        try:
            if not path.is_file():
                raise FileNotFoundError("file not found")
            accepted.append(_read_one(path))
        except Exception as exc:
            skipped.append({"file": str(path), "reason": str(exc)})
    if not accepted:
        raise ValueError("No compatible SEG-2 files were found. See skipped-file reasons.")

    # Each shot has its own RecordMC geometry; different channel counts and
    # receiver subsets can be combined later only if the user selects shots
    # representing the same profile.
    first = accepted[0]

    original_rates = [item["fs_hz"] for item in accepted]
    target = float(target_fs_hz) if target_fs_hz is not None else min(original_rates)
    if not np.isfinite(target) or target <= 0 or target > min(original_rates) * (1 + 1e-8):
        raise ValueError("Target sample rate must be positive and no higher than the lowest input rate.")
    nyquist = target / 2
    hp, lp = float(highpass_hz), float(lowpass_hz)
    if hp < 0 or lp < 0 or (hp and hp >= nyquist) or (lp and lp >= nyquist) or (hp and lp and hp >= lp):
        raise ValueError(f"Invalid filter band for target sampling rate {target:g} Hz (Nyquist {nyquist:g} Hz).")

    records = {}
    for item in accepted:
        ratio = Fraction(target / item["fs_hz"]).limit_denominator(1000)
        if not np.isclose(float(ratio), target / item["fs_hz"], rtol=1e-7, atol=1e-9):
            skipped.append({"file": str(item["path"]), "reason": "sampling-rate ratio cannot be represented accurately for resampling"})
            continue
        traces = item["traces"].copy()
        if ratio.numerator != ratio.denominator:
            traces = resample_poly(traces, ratio.numerator, ratio.denominator, axis=0, padtype="line")
        raw_common_fs = traces.copy()
        if remove_mean:
            traces -= np.mean(traces, axis=0, keepdims=True)
        if hp or lp:
            if hp and lp:
                sos = butter(4, [hp, lp], btype="bandpass", fs=target, output="sos")
            elif hp:
                sos = butter(4, hp, btype="highpass", fs=target, output="sos")
            else:
                sos = butter(4, lp, btype="lowpass", fs=target, output="sos")
            if traces.shape[0] < 30:
                skipped.append({"file": str(item["path"]), "reason": "record too short for zero-phase filter"})
                continue
            traces = sosfiltfilt(sos, traces, axis=0)
        if not np.all(np.isfinite(traces)):
            skipped.append({"file": str(item["path"]), "reason": "non-finite values after conditioning/resampling"})
            continue
        key = item["path"].stem
        if key in records:
            skipped.append({"file": str(item["path"]), "reason": f"duplicate record ID {key}"})
            continue
        record = RecordMC(site, profile, traces, item["n"], item["direction"], item["dx_m"],
                          item["x1_m"], target, float(f_pick_min_hz), file_name=str(item["path"]),
                          metadata={"source_x_m": item["source_x"], "valid_channels_1based": item["valid_channels"],
                                    "original_fs_hz": item["fs_hz"], "resampling_ratio": [ratio.numerator, ratio.denominator],
                                    "receiver_x_m": item["receiver_x"].tolist()})
        records[key] = {**item, "record": record, "raw_traces_common_fs": raw_common_fs,
                        "traces_common_fs": traces}
    if not records:
        raise ValueError("No records remained after resampling/conditioning.")
    return {
        "site": str(site), "profile": str(profile), "fs_hz": target,
        "dx_m": first["dx_m"], "receiver_x_m": first["receiver_x"].tolist(),
        "n_channels": first["n"],
        "channel_count_range": [min(x["n"] for x in records.values()), max(x["n"] for x in records.values())],
        "receiver_geometry_varies": len({(x["n"], tuple(x["receiver_x"])) for x in records.values()}) > 1,
        "records": records,
        "processing": {"highpass_hz": hp, "lowpass_hz": lp, "remove_mean": bool(remove_mean)},
    }, skipped


def compute_record_dispersion(batch, record_id, c_min, c_max, c_step):
    """Return MASWavesPy ElementDC for one shot, cached in the batch."""
    item = batch["records"][record_id]
    if item.get("element_dc") is None:
        item["element_dc"] = item["record"].element_dc(cT_min=float(c_min), cT_max=float(c_max), cT_step=float(c_step))
    return item["element_dc"]


def suggested_station_x(item):
    """Estimate active-MASW location as midpoint of source and receiver aperture."""
    return 0.5 * (float(item["source_x"]) + float(np.mean(item["receiver_x"])))


def validate_same_station(batch, record_ids):
    """Reject averaging curves from distinct estimated stations."""
    items = [batch["records"][rid] for rid in record_ids]
    stations = [suggested_station_x(item) for item in items]
    tolerance = max(1e-6, 0.25 * min(float(item["dx_m"]) for item in items))
    if not stations or max(stations) - min(stations) > tolerance:
        details = ", ".join(f"{rid}: {x:g} m" for rid, x in zip(record_ids, stations))
        raise ValueError(
            f"Selected shots estimate different CMP/station locations ({details}). "
            "Average only curves from the same station; different locations belong in separate 1D inversions/2D section."
        )
    return float(np.mean(stations)), tolerance


def same_station_group(batch, record_id):
    """Return batch shot IDs within one quarter receiver spacing of a shot's x estimate."""
    target = batch["records"][record_id]
    x0 = suggested_station_x(target)
    ids = []
    for candidate_id, item in batch["records"].items():
        tolerance = max(1e-6, 0.25 * min(float(target["dx_m"]), float(item["dx_m"])))
        if abs(suggested_station_x(item) - x0) <= tolerance:
            ids.append(candidate_id)
    return ids, x0


def summarize_cmp_coverage(batch, *, min_duration_s=0.5):
    """Describe midpoint/offset coverage for the longer records in a batch.

    This is geometry QC only. It does not claim a CMP gather is suitable for
    inversion; coherent timing, amplitude, and minimum offset aperture still
    require field-specific review.
    """
    groups = {}
    used = []
    for record_id, item in batch["records"].items():
        duration = float(item["samples"]) / float(item["fs_hz"])
        if duration < float(min_duration_s):
            continue
        used.append(record_id)
        sx = float(item["source_x"])
        for rx in np.asarray(item["receiver_x"], dtype=float):
            midpoint = round(0.5 * (sx + float(rx)), 6)
            offset = round(abs(sx - float(rx)), 6)
            groups.setdefault(midpoint, {}).setdefault(offset, set()).add(record_id)
    stations = [{"midpoint_x_m": x, "unique_offsets": len(offset_map),
                 "offsets_m": sorted(offset_map),
                 "fold": sum(len(records) for records in offset_map.values()),
                 "record_ids": sorted(set().union(*offset_map.values()))}
                for x, offset_map in sorted(groups.items())]
    return {"min_duration_s": float(min_duration_s), "records_used": used,
            "station_count": len(stations), "max_unique_offsets": max((s["unique_offsets"] for s in stations), default=0),
            "stations": stations}


def combine_picked_curves(batch, record_ids, *, a=3.5, no_std=1.0):
    """Combine manually edited elementary curves using MASWavesPy's method."""
    from maswavespy.combination import CombineDCs
    curves = {}
    for record_id in record_ids:
        item = batch["records"][record_id]
        curve = item.get("curve_data")
        if not curve:
            continue
        curves[record_id] = {
            "f0": np.asarray(curve["frequency"], dtype=float),
            "c0": np.asarray(curve["velocity"], dtype=float),
            "site": batch["site"], "profile": batch["profile"],
            "direction": item["direction"], "dx": item["dx_m"], "x1": item["x1_m"],
            "valid_channels_1based": item["valid_channels"],
        }
    if len(curves) < 2:
        raise ValueError("At least two manually picked shot curves are needed for a composite curve.")
    combined = CombineDCs.import_from_dict(curves, metadata={"record_ids": list(curves)})
    combined.dc_combination(float(a), no_std=float(no_std), return_points=True)
    result = combined.combined
    if not result or result.get("wavelength") is None or len(result["wavelength"]) == 0:
        raise ValueError("MASWavesPy found no wavelength bins containing enough overlapping picked data points.")
    wavelength = np.asarray(result["wavelength"], dtype=float)
    velocity = np.asarray(result["c_mean"], dtype=float)
    low = np.asarray(result["c_low"], dtype=float)
    up = np.asarray(result["c_up"], dtype=float)
    frequency = velocity / wavelength
    order = np.argsort(frequency)
    return combined, {
        "frequency": frequency[order], "velocity": velocity[order],
        "low": low[order], "up": up[order], "wavelength": wavelength[order],
        "contributing_record_ids": list(curves), "a": float(a), "no_std": float(no_std),
        "raw_combination": result,
    }


def append_or_average_frequency_curves(batch, record_ids, *, average=True,
                                       frequency_tolerance_hz=0.001, n_sigma=1.0):
    """Append reviewed curves, optionally averaging picks at matching frequencies.

    With average=False, callers must keep the per-shot curves separate; this
    function deliberately returns no single inversion curve in that mode.
    Matching-frequency averaging uses a fixed anchor within each frequency
    cluster so adjacent near-matches cannot chain into a wide bin.
    """
    rows = []
    for record_id in record_ids:
        curve = batch["records"][record_id].get("curve_data")
        if not curve:
            continue
        for i, (f, c) in enumerate(zip(curve["frequency"], curve["velocity"])):
            lo = curve.get("low", curve["velocity"])[i]
            hi = curve.get("up", curve["velocity"])[i]
            rows.append((float(f), float(c), float(lo), float(hi), str(record_id)))
    if len(set(row[4] for row in rows)) < 2:
        raise ValueError("At least two reviewed shot curves are required.")
    if not average:
        return None, {"mode": "append", "contributing_record_ids": list(dict.fromkeys(r[4] for r in rows)),
                      "rows": rows, "frequency_tolerance_hz": float(frequency_tolerance_hz)}
    if frequency_tolerance_hz < 0 or n_sigma < 0:
        raise ValueError("Frequency tolerance and uncertainty multiplier must be non-negative.")
    for record_id in set(r[4] for r in rows):
        shot_f = sorted(r[0] for r in rows if r[4] == record_id)
        if any(b - a <= frequency_tolerance_hz for a, b in zip(shot_f, shot_f[1:])):
            raise ValueError(f"Shot {record_id} has duplicate/near-duplicate frequencies. Isolate one mode branch in that shot before averaging.")
    rows.sort(key=lambda r: r[0])
    groups = []
    for row in rows:
        if not groups or row[0] - groups[-1][0][0] > frequency_tolerance_hz:
            groups.append([row])
        else:
            groups[-1].append(row)
    frequency, velocity, low, up, contributors = [], [], [], [], []
    for group in groups:
        f = float(np.mean([r[0] for r in group]))
        c = np.asarray([r[1] for r in group], dtype=float)
        mean = float(np.mean(c))
        if len(group) > 1:
            spread = float(np.std(c, ddof=1))
            lo, hi = mean - n_sigma * spread, mean + n_sigma * spread
            if lo >= mean:
                lo = min(r[2] for r in group)
            if hi <= mean:
                hi = max(r[3] for r in group)
        else:
            lo, hi = group[0][2], group[0][3]
        frequency.append(f); velocity.append(mean)
        low.append(max(np.finfo(float).tiny, min(lo, mean)))
        up.append(max(hi, mean))
        contributors.append(len(group))
    if len(frequency) < 2:
        raise ValueError("Fewer than two unique frequency groups remain for inversion.")
    result = {"frequency": np.asarray(frequency), "velocity": np.asarray(velocity),
              "low": np.asarray(low), "up": np.asarray(up), "contributors": np.asarray(contributors),
              "contributing_record_ids": list(dict.fromkeys(r[4] for r in rows)),
              "frequency_tolerance_hz": float(frequency_tolerance_hz), "n_sigma": float(n_sigma),
              "mode": "same_frequency_mean"}
    return None, result
