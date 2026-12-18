"""First-arrival suggestions and editable travel-time tables for MASW Studio."""
from __future__ import annotations

import csv
import io
import numpy as np

PICK_COLUMNS = (
    "shot_id,receiver_index_1based,receiver_x_m,source_x_m,shot_time_correction_s,travel_time_s,"
    "uncertainty_s,quality,accepted"
)


def suggest_first_breaks(traces, sample_rate_hz, receiver_x_m, source_x_m, *,
                         sta_ms=4.0, lta_ms=40.0, threshold=3.0,
                         min_time_ms=0.0, dead_time_ms=4.0,
                         receiver_indices_1based=None):
    """Return conservative STA/LTA onset suggestions, one row per receiver.

    Suggestions are never considered accepted measurements by this function.
    The ratio uses causal running windows so early, short-offset arrivals remain searchable.
    """
    data = np.asarray(traces, dtype=float)
    x = np.asarray(receiver_x_m, dtype=float).reshape(-1)
    channel_numbers = (np.arange(1, len(x) + 1) if receiver_indices_1based is None
                       else np.asarray(receiver_indices_1based, dtype=int).reshape(-1))
    fs = float(sample_rate_hz)
    if data.ndim != 2 or data.shape[1] != len(x) or channel_numbers.shape != x.shape:
        raise ValueError("traces must have shape (samples, receiver positions).")
    if np.any(channel_numbers < 1) or len(np.unique(channel_numbers)) != len(channel_numbers):
        raise ValueError("Receiver channel numbers must be unique positive 1-based indices.")
    if fs <= 0 or not np.all(np.isfinite(data)) or not np.all(np.isfinite(x)):
        raise ValueError("Sampling rate, traces, and receiver positions must be finite and valid.")
    if sta_ms <= 0 or lta_ms <= sta_ms or threshold <= 1 or min_time_ms < 0 or dead_time_ms < 0:
        raise ValueError("Require LTA > STA > 0, threshold > 1, and non-negative time limits.")
    sta = max(2, int(round(sta_ms * fs / 1000)))
    lta = max(sta + 1, int(round(lta_ms * fs / 1000)))
    if data.shape[0] < max(lta, 8):
        raise ValueError(f"Record has {data.shape[0]} samples; at least {max(lta, 8)} are required by the LTA window.")
    min_i = int(round(min_time_ms * fs / 1000))
    dead = max(1, int(round(dead_time_ms * fs / 1000)))
    rows = []
    for j, trace in enumerate(data.T):
        noise_n = max(3, min(sta, len(trace) // 10))
        energy = np.square(trace - np.median(trace[:noise_n]))
        cumulative = np.concatenate(([0.0], np.cumsum(energy, dtype=float)))
        end = np.arange(1, len(trace) + 1)
        sta_energy = (cumulative[end] - cumulative[np.maximum(0, end - sta)]) / np.minimum(end, sta)
        lta_energy = (cumulative[end] - cumulative[np.maximum(0, end - lta)]) / np.minimum(end, lta)
        ratio = np.sqrt(sta_energy / np.maximum(lta_energy, np.finfo(float).tiny))
        search = ratio.copy()
        search[:min_i] = 0.0
        above = search >= threshold
        candidates = np.flatnonzero(above)
        idx = None
        for i in candidates:
            if i + dead <= len(above) and np.all(above[i:i + dead]):
                idx = int(i)
                break
        if idx is None:
            rows.append({"receiver_index_1based": int(channel_numbers[j]), "receiver_x_m": float(x[j]),
                         "source_x_m": float(source_x_m), "travel_time_s": None,
                         "uncertainty_s": None, "quality": "no trigger", "accepted": False})
            continue
        # Use trigger time as a proposal; uncertainty begins at one STA window.
        rows.append({"receiver_index_1based": int(channel_numbers[j]), "receiver_x_m": float(x[j]),
                     "source_x_m": float(source_x_m), "travel_time_s": idx / fs,
                     "uncertainty_s": sta / fs, "quality": f"STA/LTA {threshold:g}",
                     "accepted": False})
    return rows


def format_pick_table(rows, shot_id):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=tuple(PICK_COLUMNS.split(",")))
    writer.writeheader()
    for row in rows:
        writer.writerow({"shot_id": shot_id, **row})
    return out.getvalue().rstrip()


def parse_pick_table(text):
    reader = csv.DictReader(io.StringIO(text.strip()))
    required = set(PICK_COLUMNS.split(","))
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError("Table columns must be: " + PICK_COLUMNS)
    rows = []
    seen = set()
    for line_no, raw in enumerate(reader, start=2):
        if not raw.get("shot_id", "").strip():
            raise ValueError(f"Line {line_no}: shot_id is required.")
        try:
            row = {"shot_id": raw["shot_id"].strip(),
                   "receiver_index_1based": int(raw["receiver_index_1based"]),
                   "receiver_x_m": float(raw["receiver_x_m"]),
                   "source_x_m": float(raw["source_x_m"]),
                   "shot_time_correction_s": float(raw.get("shot_time_correction_s") or 0.0),
                   "travel_time_s": float(raw["travel_time_s"]),
                   "uncertainty_s": float(raw["uncertainty_s"]),
                   "quality": raw.get("quality", "manual").strip() or "manual",
                   "accepted": raw.get("accepted", "true").strip().lower() in {"1", "true", "yes", "accepted"}}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Line {line_no}: indices and pick values must be numbers; remove rows without a usable pick.") from exc
        vals = [row[k] for k in ("receiver_x_m", "source_x_m", "shot_time_correction_s", "travel_time_s", "uncertainty_s")]
        if row["receiver_index_1based"] < 1 or not np.all(np.isfinite(vals)) or row["travel_time_s"] <= row["shot_time_correction_s"] or row["uncertainty_s"] <= 0:
            raise ValueError(f"Line {line_no}: invalid index, time, uncertainty, or non-finite value.")
        key = (row["shot_id"], row["receiver_index_1based"])
        if key in seen:
            raise ValueError(f"Line {line_no}: duplicate shot/receiver pick {key}.")
        seen.add(key)
        rows.append(row)
    if not rows:
        raise ValueError("The pick table is empty.")
    return rows


def group_by_shot(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["shot_id"], []).append({k: v for k, v in row.items() if k != "shot_id"})
    return grouped
