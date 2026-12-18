# -*- coding: utf-8 -*-
"""
MASWavesPy GUI - a JupyterLab mouse-driven front end for MASWavesPy.

Run from the user's Jupyter working directory:
    %run MASWavesPy_GUI.py

This interface uses MASWavesPy records and its native picker, with phase-shift
and amplitude-weighted frequency-domain beamforming dispersion transforms.
"""

from pathlib import Path
from datetime import datetime, timezone
import io
import html
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import traceback
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from curve_io import read_dispersion_csv
except ImportError:
    _curve_io_path = Path(__file__).with_name("curve_io.py")
    _curve_io_spec = importlib.util.spec_from_file_location("masw_studio_curve_io", _curve_io_path)
    _curve_io_module = importlib.util.module_from_spec(_curve_io_spec)
    _curve_io_spec.loader.exec_module(_curve_io_module)
    read_dispersion_csv = _curve_io_module.read_dispersion_csv

try:
    from bounded_inversion import fit_bounded_profile, forward_fdma
except ImportError:
    _bounded_path = Path(__file__).with_name("bounded_inversion.py")
    _bounded_spec = importlib.util.spec_from_file_location("masw_studio_bounded_inversion", _bounded_path)
    _bounded_module = importlib.util.module_from_spec(_bounded_spec)
    _bounded_spec.loader.exec_module(_bounded_module)
    fit_bounded_profile = _bounded_module.fit_bounded_profile
    forward_fdma = _bounded_module.forward_fdma

from IPython.display import display, HTML
import ipywidgets as W

try:
    from seisimager_rst import read_rst, write_rst
except ImportError:
    _rst_path = Path(__file__).with_name("seisimager_rst.py")
    _rst_spec = importlib.util.spec_from_file_location("masw_studio_seisimager_rst", _rst_path)
    _rst_module = importlib.util.module_from_spec(_rst_spec)
    _rst_spec.loader.exec_module(_rst_module)
    read_rst, write_rst = _rst_module.read_rst, _rst_module.write_rst

try:
    from dispersion_transforms import METHODS as DISPERSION_METHODS, compute_element_dc
except ImportError:
    _transform_path = Path(__file__).with_name("dispersion_transforms.py")
    _transform_spec = importlib.util.spec_from_file_location(
        "masw_studio_dispersion_transforms", _transform_path
    )
    _transform_module = importlib.util.module_from_spec(_transform_spec)
    _transform_spec.loader.exec_module(_transform_module)
    DISPERSION_METHODS = _transform_module.METHODS
    compute_element_dc = _transform_module.compute_element_dc

try:
    from inversion_safety import avoid_fdma_singular_velocity_grid
except ImportError:
    _safety_path = Path(__file__).with_name("inversion_safety.py")
    _safety_spec = importlib.util.spec_from_file_location(
        "masw_studio_inversion_safety", _safety_path
    )
    _safety_module = importlib.util.module_from_spec(_safety_spec)
    _safety_spec.loader.exec_module(_safety_module)
    avoid_fdma_singular_velocity_grid = _safety_module.avoid_fdma_singular_velocity_grid

try:
    from obspy import read as obspy_read
except Exception as exc:
    raise RuntimeError(
        "ObsPy is required to read SEG-2 files. Install it in this Jupyter kernel."
    ) from exc

try:
    from seg2_io import read_seg2
except Exception as exc:
    raise RuntimeError("The checked SEG-2 reader seg2_io.py is missing from the MASW Studio folder.") from exc

try:
    from maswavespy import wavefield
except Exception as exc:
    raise RuntimeError(
        "MASWavesPy is not available in this active Jupyter kernel. "
        "Install/import it in the same environment used by this notebook."
    ) from exc

try:
    from batch_processing import prepare_batch, compute_record_dispersion, combine_picked_curves, append_or_average_frequency_curves, suggested_station_x, validate_same_station, same_station_group, summarize_cmp_coverage
except ImportError:
    _batch_path = Path(__file__).with_name("batch_processing.py")
    _batch_spec = importlib.util.spec_from_file_location("masw_studio_batch_processing", _batch_path)
    _batch_module = importlib.util.module_from_spec(_batch_spec)
    _batch_spec.loader.exec_module(_batch_module)
    prepare_batch = _batch_module.prepare_batch
    compute_record_dispersion = _batch_module.compute_record_dispersion
    combine_picked_curves = _batch_module.combine_picked_curves
    append_or_average_frequency_curves = _batch_module.append_or_average_frequency_curves
    suggested_station_x = _batch_module.suggested_station_x
    validate_same_station = _batch_module.validate_same_station
    same_station_group = _batch_module.same_station_group
    summarize_cmp_coverage = _batch_module.summarize_cmp_coverage

try:
    from first_breaks import suggest_first_breaks, format_pick_table, parse_pick_table, group_by_shot
except ImportError:
    _first_break_path = Path(__file__).with_name("first_breaks.py")
    _first_break_spec = importlib.util.spec_from_file_location("masw_studio_first_breaks", _first_break_path)
    _first_break_module = importlib.util.module_from_spec(_first_break_spec)
    _first_break_spec.loader.exec_module(_first_break_module)
    suggest_first_breaks = _first_break_module.suggest_first_breaks
    format_pick_table = _first_break_module.format_pick_table
    parse_pick_table = _first_break_module.parse_pick_table
    group_by_shot = _first_break_module.group_by_shot

try:
    from refraction_tomography import invert_first_arrivals
except ImportError:
    _refraction_path = Path(__file__).with_name("refraction_tomography.py")
    _refraction_spec = importlib.util.spec_from_file_location("masw_studio_refraction", _refraction_path)
    _refraction_module = importlib.util.module_from_spec(_refraction_spec)
    _refraction_spec.loader.exec_module(_refraction_module)
    invert_first_arrivals = _refraction_module.invert_first_arrivals

try:
    from vs_section import build_vs_section, time_averaged_vs
except ImportError:
    _section_path = Path(__file__).with_name("vs_section.py")
    _section_spec = importlib.util.spec_from_file_location("masw_studio_vs_section", _section_path)
    _section_module = importlib.util.module_from_spec(_section_spec)
    _section_spec.loader.exec_module(_section_module)
    build_vs_section = _section_module.build_vs_section
    time_averaged_vs = _section_module.time_averaged_vs


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

STATE = {
    "file": None,
    "stream": None,
    "raw_traces": None,
    "traces": None,
    "valid_channels": None,
    "record": None,
    "element_dc": None,
    "dispersion_settings": None,
    "picked": None,
    "curve_data": None,
    "curve_input_source": None,
    "curve_csv_preview": None,
    "curve_csv_preview_source": None,
    "bounded_fit": None,
    "initial_model": None,
    "median_profile": None,
    "final_profile": None,
    "final_profile_method": None,
    "project_path": None,
    "batch": None,
    "batch_selected": None,
    "curve_scope": "single",
    "batch_combiner": None,
    "batch_composite": None,
    "first_break_picks": {},
    "refraction_manager": None,
    "refraction_model": None,
    "refraction_chi2": None,
    "refraction_cells": None,
    "refraction_pick_signature": None,
    "vs_section_profiles": [],
    "vs_section": None,
}


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------

header = W.HTML("""
<div style="
    background:linear-gradient(110deg,#101c31,#142c46);
    border:1px solid #294765;border-radius:14px;padding:18px 20px;
    color:#eaf4ff;margin:0 0 12px 0;">
  <div style="font-size:22px;font-weight:700;letter-spacing:.3px">
    MASWavesPy <span style="color:#56d6e8">STUDIO</span>
  </div>
  <div style="color:#b6c9dc;font-size:12px;margin-top:5px">
    Multichannel Analysis of Surface Waves · Interactive processing workspace
  </div>
</div>
""")

status = W.HTML(
    "<div style='padding:10px 12px;border-radius:8px;"
    "background:#182536;color:#cbd8e6;border:1px solid #34485d'>"
    "Ready. Select a SEG-2 file to begin.</div>"
)

log_out = W.Output(
    layout=W.Layout(
        border="1px solid #35475c",
        padding="8px",
        max_height="190px",
        overflow_y="auto",
    )
)

plot_out = W.Output(
    layout=W.Layout(
        border="1px solid #35475c",
        padding="8px",
        min_height="320px",
    )
)

def set_status(message, ok=True):
    bg = "#17362f" if ok else "#482a2a"
    border = "#2c6a56" if ok else "#9b4a4a"
    color = "#d8fff0" if ok else "#ffe2e2"
    status.value = (
        f"<div style='padding:10px 12px;border-radius:8px;"
        f"background:{bg};color:{color};border:1px solid {border}'>"
        f"{html.escape(str(message))}</div>"
    )

def log(message):
    with log_out:
        try:
            print(message)
        except UnicodeEncodeError:
            encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
            safe = str(message).encode(encoding, errors="replace").decode(encoding, errors="replace")
            print(safe)

def clear_plot():
    with plot_out:
        plot_out.clear_output(wait=True)
        plt.close("all")

def get_float(widget, name):
    value = float(widget.value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return value


def _default_export_path(suffix):
    """Keep products beside the waveform, or beside the project if it moved."""
    if STATE.get("curve_scope") == "composite" and STATE.get("project_path") is not None:
        return STATE["project_path"].with_name(STATE["project_path"].stem + suffix)
    if STATE.get("file") is not None:
        return STATE["file"].with_name(STATE["file"].stem + suffix)
    if STATE.get("project_path") is not None:
        return STATE["project_path"].with_name(STATE["project_path"].stem + suffix)
    raise RuntimeError("Save or open a project before exporting results.")


def _avoid_overwrite(path):
    path = Path(path)
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


# ---------------------------------------------------------------------------
# File selection and acquisition settings
# ---------------------------------------------------------------------------

file_path = W.Text(
    value=r"C:\Users\study\Desktop\tezt\113.dat",
    description="SEG-2 file",
    layout=W.Layout(width="min(860px, 100%)"),
    style={"description_width": "90px"},
)

browse_btn = W.Button(
    description="Browse…",
    icon="folder-open",
    button_style="",
    layout=W.Layout(width="125px"),
)

site = W.Text(value="Field Site", description="Site", style={"description_width": "105px"})
profile = W.Text(value="Line_113", description="Profile", style={"description_width": "105px"})
direction = W.Dropdown(
    options=[("Forward", "forward"), ("Reverse", "reverse")],
    value="forward",
    description="Direction",
    style={"description_width": "105px"},
)
dx = W.FloatText(value=1.0, description="Geophone dx (m)", style={"description_width": "130px"})
x1 = W.FloatText(value=10.0, description="Source offset (m)", style={"description_width": "130px"})
fs = W.FloatText(value=1000.0, description="Sampling rate (Hz)", style={"description_width": "130px"})
f_pick_min = W.FloatText(value=0.0, description="Min pick freq (Hz)", style={"description_width": "130px"})

load_btn = W.Button(
    description="Load SEG-2",
    icon="download",
    button_style="primary",
    layout=W.Layout(width="150px", height="38px"),
)

project_path = W.Text(
    value="masw_studio_project.maswproj",
    description="Project file",
    placeholder="Choose a .maswproj project file",
    layout=W.Layout(width="min(760px, 100%)"),
    style={"description_width": "90px"},
)
open_project_btn = W.Button(description="Open project", icon="folder-open", layout=W.Layout(width="150px", height="36px"))
save_project_btn = W.Button(description="Save full project", icon="save", button_style="success", layout=W.Layout(width="170px", height="36px"))

def choose_file(_):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Choose MASW waveform file",
            filetypes=[
                ("SEG-2 / seismic files", "*.dat *.sg2 *.seg2 *.seg"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        if selected:
            file_path.value = selected
    except Exception as exc:
        set_status(f"File dialog could not open: {exc}. Paste the full path into the file field.", False)

browse_btn.on_click(choose_file)


def save_full_project(_=None):
    """Save reproducible inputs and editable products without serializing code objects."""
    try:
        if STATE.get("raw_traces") is None or STATE.get("traces") is None:
            raise RuntimeError("Load a SEG-2 file or open an existing MASW Studio project first.")
        if len(fb_table.value.strip().splitlines()) > 1:
            parsed_fb = parse_pick_table(fb_table.value)
            STATE["first_break_picks"] = group_by_shot(parsed_fb)
            if STATE.get("batch"):
                for key, item in STATE["batch"]["records"].items():
                    item["first_break_picks"] = STATE["first_break_picks"].get(key, [])
        destination = Path(project_path.value.strip().strip('"')).expanduser()
        if not destination.name:
            raise ValueError("Enter a project filename.")
        if not destination.suffix:
            destination = destination.with_suffix(".maswproj")
        destination.parent.mkdir(parents=True, exist_ok=True)

        array_payload = {
            "raw_traces": np.asarray(STATE["raw_traces"], dtype=np.float64),
            "processed_traces": np.asarray(STATE["traces"], dtype=np.float64),
            "valid_channels": np.asarray(STATE.get("valid_channels") or [], dtype=np.int64),
        }
        if STATE.get("refraction_cells") is not None:
            array_payload["refraction_velocity_cells"] = np.asarray(STATE["refraction_cells"], dtype=float)
        if STATE.get("vs_section") is not None:
            section = STATE["vs_section"]
            array_payload["vs_section_x_m"] = np.asarray(section["x_m"], dtype=float)
            array_payload["vs_section_z_m"] = np.asarray(section["z_m"], dtype=float)
            array_payload["vs_section_values_m_s"] = np.asarray(section["vs_m_s"], dtype=float)
        batch = STATE.get("batch")
        batch_meta = None
        if batch:
            batch_records = []
            for index, (record_id, item) in enumerate(batch["records"].items()):
                array_keys = {"native": f"batch_native_{index}", "raw_common": f"batch_raw_common_{index}",
                              "processed": f"batch_processed_{index}"}
                array_payload[array_keys["native"]] = np.asarray(item["traces"], dtype=np.float64)
                array_payload[array_keys["raw_common"]] = np.asarray(item["raw_traces_common_fs"], dtype=np.float64)
                array_payload[array_keys["processed"]] = np.asarray(item["traces_common_fs"], dtype=np.float64)
                picked = item.get("curve_data")
                batch_records.append({
                    "record_id": record_id, "source_file": str(item["path"]), "direction": item["direction"],
                    "source_x_m": float(item["source_x"]), "source_offset_m": float(item["x1_m"]),
                    "geometry_selection": item.get("geometry_selection", "full one-sided spread"),
                    "receiver_spacing_m": float(item["dx_m"]), "n_channels": int(item["n"]),
                    "valid_channels_1based": item["valid_channels"], "receiver_x_m": item["receiver_x"].tolist(),
                    "original_sampling_rate_hz": float(item["fs_hz"]), "samples_original": int(item["samples"]),
                    "resampling_ratio": item["record"].metadata.get("resampling_ratio"), "arrays": array_keys,
                    "dispersion_settings": item.get("dispersion_settings"),
                    "first_break_picks": item.get("first_break_picks", []),
                    "curve_data": None if picked is None else {k: np.asarray(picked[k], dtype=float).tolist() for k in ("frequency", "velocity", "low", "up")},
                    "curve_data_source": item.get("curve_data_source"),
                    "bounded_fit": item.get("bounded_fit"),
                })
            batch_meta = {
                "site": batch["site"], "profile": batch["profile"], "sampling_rate_hz": float(batch["fs_hz"]),
                "receiver_spacing_m": float(batch["dx_m"]), "receiver_x_m": batch["receiver_x_m"],
                "n_channels": int(batch["n_channels"]), "processing": batch["processing"], "records": batch_records,
            }
        arrays = io.BytesIO()
        np.savez_compressed(arrays, **array_payload)
        curve = STATE.get("curve_data")
        model = STATE.get("initial_model")
        median_model = STATE.get("median_profile")
        final_model = STATE.get("final_profile")
        metadata = {
            "application": "MASW Studio",
            "project_format": "masw-studio-pipeline",
            "schema_version": 2,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "source_file": str(STATE["file"]) if STATE.get("file") else None,
            "curve_scope": STATE.get("curve_scope", "single"),
            "batch_selected": STATE.get("batch_selected"),
            "batch_combine_selected_ids": list(batch_combine_shots.value) if batch else [],
            "batch": batch_meta,
            "acquisition": {
                "site": site.value, "profile": profile.value, "direction": direction.value,
                "receiver_spacing_m": float(dx.value), "source_offset_m": float(x1.value),
                "sampling_rate_hz": float(fs.value), "minimum_pick_frequency_hz": float(f_pick_min.value),
                "valid_channels_1based": STATE.get("valid_channels") or [],
            },
            "processing": {
                "highpass_hz": float(highpass.value), "lowpass_hz": float(lowpass.value),
                "remove_mean": bool(remove_mean.value),
            },
            "dispersion_settings": {
                "phase_velocity_min_m_s": float(ct_min.value), "phase_velocity_max_m_s": float(ct_max.value),
                "phase_velocity_step_m_s": float(ct_step.value), "frequency_min_hz": float(f_min.value),
                "frequency_max_hz": float(f_max.value),
                "method": dispersion_method.value, "time_start_ms": float(dispersion_time_start.value),
                "time_end_ms": float(dispersion_time_end.value), "taper_percent": float(dispersion_taper.value),
            },
            "first_break_picks": STATE.get("first_break_picks", {}),
            "refraction_result": ({"array": "refraction_velocity_cells", "chi2": STATE.get("refraction_chi2"),
                                   "pick_signature": STATE.get("refraction_pick_signature")}
                                  if STATE.get("refraction_cells") is not None else None),
            "refraction_settings": {
                "max_iterations": int(ref_max_iter.value), "cell_area_m2": float(ref_cell_area.value),
                "secondary_nodes": int(ref_sec_nodes.value), "lambda": float(ref_lambda.value),
                "use_gradient": bool(ref_gradient.value), "v_top_m_s": float(ref_v_top.value),
                "v_bottom_m_s": float(ref_v_bottom.value),
            },
            "vs_section_profiles": STATE.get("vs_section_profiles", []),
            "curve_data": None if curve is None else {k: np.asarray(v, dtype=float).tolist() for k, v in curve.items()},
            "curve_input_source": STATE.get("curve_input_source"),
            "bounded_fit": STATE.get("bounded_fit"),
            "final_profile_method": STATE.get("final_profile_method"),
            "initial_model": None if model is None else {k: np.asarray(v, dtype=float).tolist() for k, v in model.items()},
            "median_profile": None if median_model is None else {k: np.asarray(v, dtype=float).tolist() for k, v in median_model.items()},
            "final_profile": None if final_model is None else {k: np.asarray(v, dtype=float).tolist() for k, v in final_model.items()},
            "notes": [
                "Dispersion image and Monte Carlo samples are not embedded; recompute dispersion from the saved traces.",
                "If an inversion exists, its MASWavesPy pickle is embedded as a companion result. Do not open pickle files from unknown sources.",
            ],
        }
        inversion_bytes = None
        inversion_object = STATE.get("invert")
        if inversion_object is not None and inversion_object.profiles.get("beta") is not None:
            with tempfile.TemporaryDirectory(prefix="masw-project-") as temp_dir:
                temp_base = Path(temp_dir) / "inversion"
                inversion_object.save_to_pickle(str(temp_base))
                temp_pickle = temp_base.with_suffix(".p")
                if temp_pickle.is_file():
                    inversion_bytes = temp_pickle.read_bytes()
                    metadata["has_inversion_pickle"] = True
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent, delete=False) as tmp:
                temp_name = tmp.name
            with zipfile.ZipFile(temp_name, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("project.json", json.dumps(metadata, ensure_ascii=False, indent=2))
                archive.writestr("traces.npz", arrays.getvalue())
                if inversion_bytes is not None:
                    archive.writestr("inversion_maswavespy.p", inversion_bytes)
            os.replace(temp_name, destination)
        finally:
            if temp_name and os.path.exists(temp_name):
                os.unlink(temp_name)
        STATE["project_path"] = destination
        project_path.value = str(destination)
        set_status(f"Full project saved: {destination}")
        log(f"Full MASW project saved: {destination}")
    except Exception as exc:
        set_status(f"Project save failed: {exc}", False)
        log(traceback.format_exc())


def open_full_project(_=None):
    """Open MASW Studio v1 projects and the earlier Stage 1 archive format."""
    try:
        path = Path(project_path.value.strip().strip('"')).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Project file not found: {path}")
        batch_meta = None
        batch_array_payload = {}
        refraction_cells = None
        refraction_meta = {}
        saved_section = None
        with zipfile.ZipFile(path, "r") as archive:
            names = set(archive.namelist())
            if "project.json" in names:
                meta = json.loads(archive.read("project.json").decode("utf-8"))
                if meta.get("project_format") != "masw-studio-pipeline":
                    raise ValueError("Unrecognized MASW Studio project format.")
                with np.load(io.BytesIO(archive.read("traces.npz")), allow_pickle=False) as data:
                    raw = np.asarray(data["raw_traces"], dtype=np.float64)
                    processed = np.asarray(data["processed_traces"], dtype=np.float64)
                    valid_channels = np.asarray(data["valid_channels"], dtype=int).tolist()
                    refraction_cells = (np.asarray(data["refraction_velocity_cells"], dtype=float).copy()
                                        if "refraction_velocity_cells" in data.files else None)
                    if "vs_section_values_m_s" in data.files:
                        saved_section = {
                            "x_m": np.asarray(data["vs_section_x_m"], dtype=float).copy(),
                            "z_m": np.asarray(data["vs_section_z_m"], dtype=float).copy(),
                            "vs_m_s": np.asarray(data["vs_section_values_m_s"], dtype=float).copy(),
                        }
                    batch_meta = meta.get("batch")
                    if batch_meta:
                        for record_meta in batch_meta.get("records", []):
                            for array_key in record_meta["arrays"].values():
                                batch_array_payload[array_key] = np.asarray(data[array_key], dtype=np.float64).copy()
                acq = meta["acquisition"]
                proc = meta.get("processing", {})
                source = meta.get("source_file")
                curve = meta.get("curve_data")
                model = meta.get("initial_model")
                median_model = meta.get("median_profile")
                final_model = meta.get("final_profile")
                refraction_meta = meta.get("refraction_result") or {}
                disk_path = Path(source) if source else None
                if disk_path is not None and not disk_path.is_absolute():
                    relative_candidate = path.parent / disk_path
                    if relative_candidate.is_file():
                        disk_path = relative_candidate
                if disk_path is not None and not disk_path.is_file():
                    disk_path = None
                info = "MASW Studio project"
            elif {"metadata.json", "traces.npz"}.issubset(names):
                # Backward-compatible loader for the user's Stage 1 .maswproj archive.
                meta = json.loads(archive.read("metadata.json").decode("utf-8"))
                with np.load(io.BytesIO(archive.read("traces.npz")), allow_pickle=False) as data:
                    raw0 = np.asarray(data["raw"], dtype=np.float64)
                    proc0 = np.asarray(data["processed"], dtype=np.float64)
                    valid = np.asarray(data["valid"], dtype=bool)
                    lengths = np.asarray(data["lengths"], dtype=int)
                    rates = np.asarray(data["sampling_rates"], dtype=float)
                if raw0.ndim != 2 or proc0.shape != raw0.shape or valid.size != raw0.shape[0]:
                    raise ValueError("The Stage 1 project trace arrays have inconsistent dimensions.")
                channel_idx = np.flatnonzero(valid)
                if len(channel_idx) < 4 or np.any(np.diff(channel_idx) != 1):
                    raise ValueError("The Stage 1 project needs at least four contiguous valid channels for MASW.")
                lengths = lengths[channel_idx]
                if np.any(lengths != lengths[0]):
                    raise ValueError("Valid traces have different lengths; resample or trim them before MASW processing.")
                rates = rates[channel_idx]
                if not np.all(np.isfinite(rates)) or np.any(rates <= 0) or not np.allclose(rates, rates[0]):
                    raise ValueError("Valid traces do not share one finite sampling rate.")
                # Stage 1 stores one channel per row, while RecordMC expects samples × channels.
                raw = raw0[channel_idx, :lengths[0]].T.copy()
                processed = proc0[channel_idx, :lengths[0]].T.copy()
                valid_channels = (channel_idx + 1).tolist()
                acq = meta.get("geometry", {})
                acq = {
                    "site": "Field Site", "profile": Path(meta.get("source_file") or path.stem).stem,
                    "direction": "forward" if acq.get("source_side", "before") == "before" else "reverse",
                    "receiver_spacing_m": acq.get("receiver_spacing_m", 1.0),
                    "source_offset_m": acq.get("source_offset_m", 0.0),
                    "sampling_rate_hz": float(rates[0]), "minimum_pick_frequency_hz": 0.0,
                    "valid_channels_1based": valid_channels,
                }
                stage_proc = meta.get("processing", {})
                proc = {
                    "highpass_hz": stage_proc.get("low_cut_hz", 0.0) if stage_proc.get("bandpass_enabled") else 0.0,
                    "lowpass_hz": stage_proc.get("high_cut_hz", 0.0) if stage_proc.get("bandpass_enabled") else 0.0,
                    "remove_mean": stage_proc.get("remove_dc", True),
                }
                source = meta.get("source_file")
                candidate = Path(source) if source else None
                if candidate is None or not candidate.is_file():
                    candidate = path.parent / (source or "")
                disk_path = candidate if source and candidate.is_file() else None
                curve = model = final_model = None
                median_model = None
                batch_meta = None
                info = "Stage 1 project (traces and geometry imported)"
            else:
                raise ValueError("Not a recognized .maswproj archive (missing project files).")

        if raw.ndim != 2 or processed.shape != raw.shape or raw.shape[1] < 4:
            raise ValueError("Project trace matrix must contain at least four channels.")
        if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(processed)):
            raise ValueError("Saved valid channels contain non-finite samples.")
        STATE.update({
            "file": disk_path, "stream": None, "raw_traces": raw.copy(), "traces": processed.copy(),
            "valid_channels": valid_channels, "record": None, "element_dc": None, "picked": None,
            "curve_data": None, "initial_model": None, "median_profile": None, "final_profile": None,
            "project_path": path, "invert": None, "batch": None, "batch_selected": None,
            "curve_scope": meta.get("curve_scope", "single"), "batch_combiner": None, "batch_composite": None,
            "curve_input_source": meta.get("curve_input_source"),
            "curve_csv_preview": None, "curve_csv_preview_source": None,
            "bounded_fit": meta.get("bounded_fit"),
            "final_profile_method": meta.get("final_profile_method"),
            "dispersion_settings": meta.get("dispersion_settings"),
            "first_break_picks": meta.get("first_break_picks", {}),
            "refraction_cells": refraction_cells,
            "refraction_chi2": refraction_meta.get("chi2"),
            "refraction_manager": None,
            "refraction_model": None,
            "refraction_pick_signature": refraction_meta.get("pick_signature"),
            "vs_section_profiles": meta.get("vs_section_profiles", []),
            "vs_section": saved_section,
        })
        curve_editor.value = ""
        layer_editor.children = []
        STATE["layer_rows"] = []
        final_vs_editor.value = ""
        final_depth_editor.value = ""
        site.value = str(acq.get("site", "Field Site"))
        profile.value = str(acq.get("profile", "Line-01"))
        direction.value = acq.get("direction", "forward")
        dx.value = float(acq.get("receiver_spacing_m", 1.0))
        x1.value = float(acq.get("source_offset_m", 0.0))
        fs.value = float(acq.get("sampling_rate_hz", 1000.0))
        f_pick_min.value = float(acq.get("minimum_pick_frequency_hz", 0.0))
        highpass.value = float(proc.get("highpass_hz", 0.0))
        lowpass.value = float(proc.get("lowpass_hz", 0.0))
        remove_mean.value = bool(proc.get("remove_mean", False))
        if disk_path is not None:
            file_path.value = str(disk_path)
        if "dispersion_settings" in meta:
            settings = meta["dispersion_settings"]
            ct_min.value = float(settings.get("phase_velocity_min_m_s", ct_min.value))
            ct_max.value = float(settings.get("phase_velocity_max_m_s", ct_max.value))
            ct_step.value = float(settings.get("phase_velocity_step_m_s", ct_step.value))
            f_min.value = float(settings.get("frequency_min_hz", f_min.value))
            f_max.value = float(settings.get("frequency_max_hz", f_max.value))
            method_value = settings.get("method", dispersion_method.value)
            if method_value in DISPERSION_METHODS:
                dispersion_method.value = method_value
            dispersion_time_start.value = float(settings.get("time_start_ms", dispersion_time_start.value))
            dispersion_time_end.value = float(settings.get("time_end_ms", dispersion_time_end.value))
            dispersion_taper.value = float(settings.get("taper_percent", dispersion_taper.value))
        ref_settings = meta.get("refraction_settings", {})
        ref_max_iter.value = int(ref_settings.get("max_iterations", ref_max_iter.value))
        ref_cell_area.value = float(ref_settings.get("cell_area_m2", ref_cell_area.value))
        ref_sec_nodes.value = int(ref_settings.get("secondary_nodes", ref_sec_nodes.value))
        ref_lambda.value = float(ref_settings.get("lambda", ref_lambda.value))
        ref_gradient.value = bool(ref_settings.get("use_gradient", ref_gradient.value))
        ref_v_top.value = float(ref_settings.get("v_top_m_s", ref_v_top.value))
        ref_v_bottom.value = float(ref_settings.get("v_bottom_m_s", ref_v_bottom.value))
        if curve:
            STATE["curve_data"] = {k: np.asarray(v, dtype=float) for k, v in curve.items()}
        if model:
            STATE["initial_model"] = {k: np.asarray(v, dtype=float) for k, v in model.items()}
            build_layer_editor(STATE["initial_model"]["h"], STATE["initial_model"]["beta"],
                               STATE["initial_model"]["alpha"], STATE["initial_model"]["rho"])
        if median_model:
            STATE["median_profile"] = {k: np.asarray(v, dtype=float) for k, v in median_model.items()}
        if final_model:
            STATE["final_profile"] = {k: np.asarray(v, dtype=float) for k, v in final_model.items()}
            final_vs_editor.value = ", ".join(f"{v:.4f}" for v in STATE["final_profile"]["beta"])
            final_depth_editor.value = ", ".join(f"{v:.4f}" for v in STATE["final_profile"]["z"])
        if disk_path is None:
            # The embedded arrays remain usable even when the original SEG-2 file moved.
            file_path.value = ""
        if batch_meta:
            records = {}
            target_fs = float(batch_meta["sampling_rate_hz"])
            for record_meta in batch_meta["records"]:
                keys = record_meta["arrays"]
                source_path = Path(record_meta["source_file"])
                path_exists = source_path.is_file()
                dx_value = float(record_meta["receiver_spacing_m"])
                direction_value = record_meta["direction"]
                x1_value = float(record_meta["source_offset_m"])
                n_value = int(record_meta["n_channels"])
                raw_common = batch_array_payload[keys["raw_common"]]
                processed_common = batch_array_payload[keys["processed"]]
                if raw_common.ndim != 2 or raw_common.shape[1] != n_value or processed_common.shape != raw_common.shape:
                    raise ValueError(f"Saved batch trace dimensions are invalid for shot {record_meta['record_id']}.")
                record = wavefield.RecordMC(
                    site=str(batch_meta["site"]), profile=str(batch_meta["profile"]), traces=processed_common,
                    n=n_value, direction=direction_value, dx=dx_value, x1=x1_value, fs=target_fs,
                    f_pick_min=float(f_pick_min.value), file_name=str(source_path) if path_exists else None,
                    metadata={"source_x_m": float(record_meta["source_x_m"]),
                              "valid_channels_1based": record_meta["valid_channels_1based"],
                              "original_fs_hz": float(record_meta["original_sampling_rate_hz"]),
                              "resampling_ratio": record_meta.get("resampling_ratio")},
                )
                pick_data = record_meta.get("curve_data")
                records[record_meta["record_id"]] = {
                    "path": source_path, "stream": None,
                    "traces": batch_array_payload[keys["native"]],
                    "raw_traces_common_fs": raw_common, "traces_common_fs": processed_common,
                    "valid_channels": record_meta["valid_channels_1based"],
                    "receiver_x": np.asarray(record_meta["receiver_x_m"], dtype=float),
                    "source_x": float(record_meta["source_x_m"]), "direction": direction_value,
                    "geometry_selection": record_meta.get("geometry_selection", "full one-sided spread"),
                    "x1_m": x1_value, "dx_m": dx_value,
                    "fs_hz": float(record_meta["original_sampling_rate_hz"]), "n": n_value,
                    "samples": int(record_meta["samples_original"]), "record": record,
                    "element_dc": None, "dispersion_settings": record_meta.get("dispersion_settings"),
                    "curve_data": None if pick_data is None else {k: np.asarray(v, dtype=float) for k, v in pick_data.items()},
                    "curve_data_source": record_meta.get("curve_data_source"),
                    "bounded_fit": record_meta.get("bounded_fit"),
                    "first_break_picks": record_meta.get("first_break_picks", []),
                }
            STATE["batch"] = {
                "site": batch_meta["site"], "profile": batch_meta["profile"], "fs_hz": target_fs,
                "dx_m": float(batch_meta["receiver_spacing_m"]), "receiver_x_m": batch_meta["receiver_x_m"],
                "n_channels": int(batch_meta["n_channels"]), "processing": batch_meta["processing"],
                "channel_count_range": [min(v["n"] for v in records.values()), max(v["n"] for v in records.values())],
                "receiver_geometry_varies": len({(v["n"], tuple(v["receiver_x"])) for v in records.values()}) > 1,
                "records": records,
            }
            batch_shot_select.options = [(f"{key} · x1={v['x1_m']:g} m · x≈{_batch_station_x(v):g} m · {v['n']} ch · {v['samples']/v['fs_hz']:.2f} s", key)
                                         for key, v in records.items()]
            batch_combine_shots.options = [(f"{key} · x≈{_batch_station_x(v):g} m · {v['n']} ch · {v['samples']/v['fs_hz']:.2f} s", key)
                                           for key, v in records.items()]
            saved_combine_ids = meta.get("batch_combine_selected_ids", [])
            batch_combine_shots.value = tuple(k for k in saved_combine_ids if k in records)
            wanted = "113" if "113" in records else meta.get("batch_selected")
            if wanted not in records:
                wanted = next(iter(records))
            batch_shot_select.value = wanted
            select_batch_shot(None)
            STATE["curve_scope"] = meta.get("curve_scope", "shot")
            if curve and STATE["curve_scope"] == "composite":
                STATE["curve_data"] = {k: np.asarray(v, dtype=float) for k, v in curve.items()}
                STATE["bounded_fit"] = meta.get("bounded_fit")
                refresh_curve_editor()
            batch_status.value = f"<span style='color:#d8fff0'>Opened saved multi-shot project with {len(records)} shots; recompute each dispersion image if you need to repick.</span>"
        else:
            batch_shot_select.options = []
            batch_combine_shots.options = []
            batch_combine_shots.value = ()
            make_record()
        if curve and not batch_meta:
            STATE["curve_data"] = {k: np.asarray(v, dtype=float) for k, v in curve.items()}
            refresh_curve_editor()
        # Selecting a batch shot resets its transient model widgets. Restore the
        # saved active model after that selection, including bounded-fit finals.
        if model:
            STATE["initial_model"] = {k: np.asarray(v, dtype=float) for k, v in model.items()}
        if median_model:
            STATE["median_profile"] = {k: np.asarray(v, dtype=float) for k, v in median_model.items()}
        if final_model:
            STATE["final_profile"] = {k: np.asarray(v, dtype=float) for k, v in final_model.items()}
            STATE["final_profile_method"] = meta.get("final_profile_method") or "monte_carlo"
            final_vs_editor.value = ", ".join(f"{v:.4f}" for v in STATE["final_profile"]["beta"])
            final_depth_editor.value = ", ".join(f"{v:.4f}" for v in STATE["final_profile"]["z"])
        restored_fb = STATE.get("first_break_picks") or {}
        if not restored_fb and STATE.get("batch"):
            restored_fb = {key: item.get("first_break_picks", []) for key, item in STATE["batch"]["records"].items() if item.get("first_break_picks")}
            STATE["first_break_picks"] = restored_fb
        fb_rows = [{"shot_id": key, **row} for key, values in restored_fb.items() for row in values]
        if fb_rows:
            fb_table.value = _format_all_first_breaks(fb_rows)
        refresh_section_profiles()
        set_status(f"Opened {info}: {path}. {raw.shape[1]} valid channels are ready; recompute the dispersion image if needed.")
        log(f"Project opened: {path}; traces={raw.shape}; source file {'available' if disk_path else 'not required'}.")
    except Exception as exc:
        set_status(f"Project open failed: {exc}", False)
        log(traceback.format_exc())


open_project_btn.on_click(open_full_project)
save_project_btn.on_click(save_full_project)


# ---------------------------------------------------------------------------
# Signal conditioning
# ---------------------------------------------------------------------------

highpass = W.FloatText(value=0.0, description="High-pass (Hz)", style={"description_width": "115px"})
lowpass = W.FloatText(value=0.0, description="Low-pass (Hz)", style={"description_width": "115px"})
remove_mean = W.Checkbox(value=True, description="Remove trace mean")
apply_processing_btn = W.Button(
    description="Apply processing",
    icon="sliders",
    layout=W.Layout(width="170px", height="36px"),
)

def _condition_matrix(data, sample_rate, hp, lp, demean):
    from scipy.signal import butter, sosfiltfilt
    traces = np.asarray(data, dtype=np.float64).copy()
    nyquist = sample_rate / 2.0
    if sample_rate <= 0:
        raise ValueError("Sampling rate must be greater than zero.")
    if hp < 0 or lp < 0:
        raise ValueError("Filter frequencies cannot be negative.")
    if hp >= nyquist or lp >= nyquist:
        raise ValueError(f"Filter frequencies must be below Nyquist ({nyquist:g} Hz).")
    if hp and lp and hp >= lp:
        raise ValueError("High-pass must be lower than low-pass.")

    if demean:
        traces -= np.mean(traces, axis=0, keepdims=True)

    if hp and lp:
        sos = butter(4, [hp, lp], btype="bandpass", fs=sample_rate, output="sos")
    elif hp:
        sos = butter(4, hp, btype="highpass", fs=sample_rate, output="sos")
    elif lp:
        sos = butter(4, lp, btype="lowpass", fs=sample_rate, output="sos")
    else:
        sos = None

    if sos is not None:
        if traces.shape[0] < 30:
            raise ValueError("Record is too short for stable zero-phase filtering.")
        traces = sosfiltfilt(sos, traces, axis=0)

    if not np.all(np.isfinite(traces)):
        raise ValueError("Processed traces contain NaN or infinite values.")
    return traces


def build_processed_traces():
    if STATE["raw_traces"] is None:
        raise RuntimeError("Load a file or select a batch shot first.")
    sample_rate = get_float(fs, "Sampling rate")
    hp = get_float(highpass, "High-pass")
    lp = get_float(lowpass, "Low-pass")
    batch = STATE.get("batch")
    if batch and STATE.get("batch_selected") in batch["records"]:
        # Apply the same visible settings to every shot; all old picks must be redone.
        for key, item in batch["records"].items():
            processed = _condition_matrix(item["raw_traces_common_fs"], batch["fs_hz"], hp, lp, bool(remove_mean.value))
            item["traces_common_fs"] = processed
            item["record"] = wavefield.RecordMC(
                site=site.value.strip() or "Site", profile=profile.value.strip() or "Profile",
                traces=processed, n=item["n"], direction=item["direction"], dx=item["dx_m"],
                x1=item["x1_m"], fs=batch["fs_hz"], f_pick_min=get_float(f_pick_min, "Minimum pick frequency"),
                file_name=str(item["path"]), metadata={"source_x_m": item["source_x"],
                "valid_channels_1based": item["valid_channels"], "original_fs_hz": item["fs_hz"]},
            )
            item["element_dc"] = None
            item["curve_data"] = None
            item["curve_data_source"] = None
            item["bounded_fit"] = None
        selected = batch["records"][STATE["batch_selected"]]
        STATE["raw_traces"] = selected["raw_traces_common_fs"].copy()
        STATE["traces"] = selected["traces_common_fs"].copy()
        STATE["record"] = selected["record"]
        STATE["element_dc"] = None
        STATE["picked"] = None
        STATE["curve_data"] = None
        STATE["curve_input_source"] = None
        STATE["curve_csv_preview"] = None
        STATE["curve_csv_preview_source"] = None
        STATE["bounded_fit"] = None
        STATE["final_profile_method"] = None
        STATE["initial_model"] = None
        STATE["invert"] = None
        STATE["median_profile"] = None
        STATE["final_profile"] = None
        STATE["batch_composite"] = None
        curve_editor.value = ""
        STATE["curve_scope"] = "shot"
        set_status("Processing applied to every shot in the set. Existing picks and inversion results were cleared; recompute images and repick curves.")
        log(f"Batch processing applied: high-pass={hp:g} Hz, low-pass={lp:g} Hz, remove mean={remove_mean.value}.")
        return

    traces = _condition_matrix(STATE["raw_traces"], sample_rate, hp, lp, bool(remove_mean.value))

    STATE["traces"] = traces
    STATE["record"] = None
    STATE["element_dc"] = None
    STATE["picked"] = None
    STATE["curve_data"] = None
    STATE["curve_input_source"] = None
    STATE["bounded_fit"] = None
    STATE["final_profile_method"] = None
    STATE["initial_model"] = None
    STATE["invert"] = None
    make_record()
    set_status("Processing applied. MASWavesPy RecordMC object has been rebuilt.")
    log(f"Processing applied: high-pass={hp:g} Hz, low-pass={lp:g} Hz, remove mean={remove_mean.value}")


# ---------------------------------------------------------------------------
# Load SEG-2 and create MASWavesPy RecordMC
# ---------------------------------------------------------------------------

def load_file(_):
    try:
        path = Path(file_path.value.strip().strip('"'))
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        stream, matrix, seg2_report = read_seg2(path)
        valid = np.asarray(seg2_report["valid_channels_1based"], dtype=int) - 1

        if len(valid) < 4:
            raise ValueError(
                f"Only {len(valid)} usable channels were found. "
                "At least four are required for this workflow."
            )

        # SEG-2 supplies sample rate and spread coordinates; use them instead
        # of silently keeping the GUI's default geometry for a new file.
        fs.value = float(seg2_report["sampling_rate_hz"])
        profile.value = path.stem
        receiver_x_all = np.asarray(seg2_report["receiver_locations_m"], dtype=float)
        receiver_x = receiver_x_all[valid]
        source_x = float(seg2_report["source_location"])
        spacing = np.diff(receiver_x)
        if len(spacing) and np.all(np.isfinite(spacing)) and np.all(spacing > 0) and np.allclose(
            spacing, np.median(spacing), rtol=1e-5, atol=1e-5
        ):
            dx.value = float(np.median(spacing))
            if source_x < receiver_x[0]:
                direction.value = "forward"
                x1.value = float(receiver_x[0] - source_x)
            elif source_x > receiver_x[-1]:
                direction.value = "reverse"
                x1.value = float(source_x - receiver_x[-1])
            else:
                left = np.flatnonzero(receiver_x < source_x)
                right = np.flatnonzero(receiver_x > source_x)
                candidates = [(len(right), "right", right), (len(left), "left", left)]
                candidates = [c for c in candidates if c[0] >= 4]
                if not candidates:
                    raise ValueError("Source lies within the receiver line, but neither side has four valid receivers.")
                _, side, keep = max(candidates, key=lambda c: (c[0], c[1] == "right"))
                valid = valid[keep]
                receiver_x = receiver_x[keep]
                if side == "right":
                    direction.value = "forward"
                    x1.value = float(receiver_x[0] - source_x)
                else:
                    direction.value = "reverse"
                    x1.value = float(source_x - receiver_x[-1])
        # MASWavesPy assumes equally spaced channels. Dropping an internal
        # channel would break that assumption, so only contiguous channels
        # are accepted automatically.
        if np.any(np.diff(valid) != 1):
            raise ValueError(
                "Usable channels are not contiguous. Resolve channel gaps "
                "or provide the correct geometry before processing."
            )

        STATE["file"] = path
        STATE["batch"] = None
        STATE["batch_selected"] = None
        STATE["curve_scope"] = "single"
        STATE["stream"] = stream
        STATE["seg2_report"] = seg2_report
        STATE["raw_traces"] = matrix[:, valid].copy()
        STATE["valid_channels"] = (valid + 1).tolist()
        STATE["traces"] = STATE["raw_traces"].copy()
        STATE["element_dc"] = None
        STATE["picked"] = None
        STATE["curve_data"] = None
        STATE["curve_input_source"] = None
        STATE["bounded_fit"] = None
        STATE["final_profile_method"] = None
        STATE["initial_model"] = None
        STATE["invert"] = None
        STATE["median_profile"] = None
        STATE["final_profile"] = None

        make_record()
        station_x = ((np.asarray(STATE["valid_channels"], dtype=float) - 1.0) * float(dx.value))
        section_x.value = float(np.mean(station_x))

        empty_channels = seg2_report["empty_or_invalid_channels_1based"]
        empty_note = (f"; empty channels {empty_channels} excluded" if empty_channels else "")
        finite_delays = np.asarray(seg2_report["trace_delays_s"], dtype=float)
        finite_delays = finite_delays[np.isfinite(finite_delays)]
        delay_note = (
            f" Header DELAY {np.min(finite_delays):g}–{np.max(finite_delays):g} s."
            if finite_delays.size else " Header DELAY was not readable."
        )
        finite_skews = np.asarray(seg2_report["trace_skews_s"], dtype=float)
        finite_skews = finite_skews[np.isfinite(finite_skews)]
        if finite_skews.size and seg2_report["skew_uniform_across_channels"]:
            delay_note += f" SKEW {finite_skews[0]*1000:g} ms is common to all channels (relative alignment unchanged)."
        elif finite_skews.size:
            delay_note += " SKEW varies by channel; timing needs review."
        header_note = (
            "; vendor-specific SEG-2 header fields are present; their names are listed in the Activity log."
            if seg2_report["vendor_header_warning"] else ""
        ) + delay_note
        set_status(
            f"Loaded {path.name}: {len(stream)} recorded channels; {len(valid)} finite/non-empty channels; "
            f"{matrix.shape[0]} samples, dt={seg2_report['sample_interval_ms']:g} ms "
            f"({seg2_report['sampling_rate_hz']:g} Hz), start={seg2_report['start_time']}"
            f"{empty_note}{header_note}"
        )
        log(f"Loaded: {path}")
        log(f"Raw matrix: {matrix.shape[0]} samples × {matrix.shape[1]} channels")
        log(f"Valid channels: {STATE['valid_channels']}")
        if empty_channels:
            log(f"Empty/non-finite channels excluded: {empty_channels}")
        if seg2_report["vendor_header_warning"]:
            log("SEG-2 header note: vendor-specific extra fields were present; parsed keys=" + ", ".join(seg2_report["header_keys"]))
            log("SEG-2 timing summary: DELAY=" + repr(seg2_report["trace_delays_s"]) + ", SKEW=" + repr(seg2_report["trace_skews_s"]))
        log(f"Sampling interval: {1.0 / get_float(fs, 'Sampling rate'):.6f} s")
        log(f"Duration: {(matrix.shape[0] - 1) / get_float(fs, 'Sampling rate'):.4f} s")
    except Exception as exc:
        set_status(f"Load failed: {exc}", False)
        log(traceback.format_exc())

def make_record():
    traces = STATE["traces"]
    if traces is None:
        raise RuntimeError("There are no processed traces.")

    n_channels = traces.shape[1]
    STATE["record"] = wavefield.RecordMC(
        site=site.value.strip() or "Site",
        profile=profile.value.strip() or "Profile",
        traces=np.asarray(traces, dtype=np.float64),
        n=n_channels,
        direction=direction.value,
        dx=get_float(dx, "Geophone spacing"),
        x1=get_float(x1, "Source offset"),
        fs=get_float(fs, "Sampling rate"),
        f_pick_min=get_float(f_pick_min, "Minimum pick frequency"),
        file_name=str(STATE["file"]) if STATE["file"] else None,
        metadata={
            "valid_channels_1based": STATE["valid_channels"],
            "source_file": str(STATE["file"]) if STATE["file"] else None,
        },
    )

load_btn.on_click(load_file)
def apply_processing(_):
    try:
        build_processed_traces()
    except Exception as exc:
        set_status(f"Processing failed: {exc}", False)
        log(traceback.format_exc())


apply_processing_btn.on_click(apply_processing)


# ---------------------------------------------------------------------------
# Wavefield display
# ---------------------------------------------------------------------------

du = W.FloatSlider(
    value=0.75, min=0.1, max=2.0, step=0.05,
    description="Trace scale",
    style={"description_width": "100px"},
    continuous_update=False,
)
normalize_display = W.Checkbox(value=False, description="Normalize for display")
fill_wiggles = W.Checkbox(value=True, description="Filled wiggles")
translated_display = W.Checkbox(value=False, description="Remove mean in display")
display_gain_power = W.FloatSlider(
    value=0.0, min=0.0, max=3.0, step=0.1, description="Time gain t^n",
    style={"description_width": "105px"}, continuous_update=False,
)
display_agc_ms = W.FloatText(
    value=0.0, description="AGC window (ms; 0 off)",
    style={"description_width": "145px"}, layout=W.Layout(width="230px"),
)
display_clip = W.FloatSlider(
    value=100.0, min=10.0, max=100.0, step=5.0, description="Clip (%)",
    style={"description_width": "75px"}, continuous_update=False,
)
display_polarity = W.Checkbox(value=False, description="Reverse polarity")

preview_btn = W.Button(
    description="Preview wavefield",
    icon="area-chart",
    layout=W.Layout(width="175px", height="36px"),
)

def preview_wavefield(_):
    try:
        if STATE["record"] is None:
            raise RuntimeError("Open the prepared tezt project or load a SEG-2 file first.")
        record = STATE["record"]
        traces = np.asarray(record._direction_record(), dtype=np.float64).copy()
        if traces.ndim != 2 or traces.shape[1] != int(record.n):
            raise ValueError("The oriented trace matrix does not match the receiver count.")
        if not np.all(np.isfinite(traces)):
            raise ValueError("The selected gather still contains NaN/Inf. Check valid channels and SEG-2 import.")
        fs_hz = float(record.fs)
        time_s = np.arange(traces.shape[0], dtype=np.float64) / fs_hz
        if translated_display.value:
            traces -= np.mean(traces, axis=0, keepdims=True)
        if display_polarity.value:
            traces *= -1.0
        if display_gain_power.value:
            reference = max(0.1, min(0.5, time_s[-1] / 4.0))
            gain = np.minimum(((time_s + 1.0 / fs_hz) / reference) ** float(display_gain_power.value), 100.0)
            traces *= gain[:, None]
        if display_agc_ms.value > 0:
            from scipy.ndimage import uniform_filter1d
            window = max(3, int(round(float(display_agc_ms.value) * fs_hz / 1000.0)))
            if window % 2 == 0:
                window += 1
            rms = np.sqrt(uniform_filter1d(traces * traces, size=window, axis=0, mode="nearest"))
            floor = np.maximum(np.max(rms, axis=0, keepdims=True) * 1e-6, np.finfo(float).tiny)
            traces = traces / np.maximum(rms, floor)
        if normalize_display.value:
            peak = np.max(np.abs(traces), axis=0, keepdims=True)
            traces = np.divide(traces, peak, out=np.zeros_like(traces), where=peak > 0)
        peak_clip = float(np.percentile(np.abs(traces), float(display_clip.value)))
        if peak_clip > 0:
            traces = np.clip(traces, -peak_clip, peak_clip) / peak_clip
        x = float(record.x1) + np.arange(int(record.n), dtype=np.float64) * float(record.dx)
        scale = float(du.value) * float(record.dx)
        clear_plot()
        with plot_out:
            fig, ax = plt.subplots(figsize=(16, 9))
            for j, xj in enumerate(x):
                amp = traces[:, j] * scale
                ax.plot(xj + amp, time_s, color="black", linewidth=0.55)
                if fill_wiggles.value:
                    ax.fill_betweenx(time_s, xj, xj + amp, where=amp >= 0,
                                     color="black", linewidth=0, interpolate=True)
            ax.set_xlim(x[0] - record.dx, x[-1] + record.dx)
            ax.set_ylim(time_s[-1], time_s[0])
            ax.set_xlabel("Distance from impact load point (m)")
            ax.set_ylabel("Time (s)")
            ax.set_title(f"{record.profile} | {record.n} valid traces | dt={1.0/fs_hz*1000:g} ms | {traces.shape[0]} samples")
            ax.grid(axis="x", alpha=0.25)
            fig.tight_layout()
            plt.show()
        set_status(
            f"Displayed {record.n} finite traces; dt={1.0/fs_hz*1000:g} ms; "
            f"N={traces.shape[0]}; t-gain={display_gain_power.value:g}; "
            f"AGC={display_agc_ms.value:g} ms (display only)."
        )
    except Exception as exc:
        set_status(f"Wavefield preview failed: {exc}", False)
        log(traceback.format_exc())

preview_btn.on_click(preview_wavefield)


# ---------------------------------------------------------------------------
# MASWavesPy dispersion imaging
# ---------------------------------------------------------------------------

ct_min = W.FloatText(value=50.0, description="c min (m/s)", style={"description_width": "105px"})
ct_max = W.FloatText(value=1000.0, description="c max (m/s)", style={"description_width": "105px"})
ct_step = W.FloatText(value=2.0, description="c step (m/s)", style={"description_width": "105px"})
f_min = W.FloatText(value=5.0, description="f min (Hz)", style={"description_width": "105px"})
f_max = W.FloatText(value=100.0, description="f max (Hz)", style={"description_width": "105px"})
dispersion_method = W.Dropdown(
    options=[(DISPERSION_METHODS[key], key) for key in DISPERSION_METHODS],
    value="phase_shift", description="Transform", style={"description_width": "90px"},
    layout=W.Layout(width="480px"),
)
dispersion_time_start = W.FloatText(value=0.0, description="Start (ms)", style={"description_width": "90px"})
dispersion_time_end = W.FloatText(value=0.0, description="End (ms; 0 = record end)", style={"description_width": "150px"})
dispersion_taper = W.FloatText(value=0.0, description="Taper (%)", style={"description_width": "90px"})

image_btn = W.Button(
    description="Compute dispersion image",
    icon="signal",
    button_style="primary",
    layout=W.Layout(width="230px", height="38px"),
)
compare_image_btn = W.Button(
    description="Compare phase-shift / beamformer",
    icon="columns",
    layout=W.Layout(width="300px", height="38px"),
)

batch_paths = W.Textarea(
    value="",
    description="SEG-2 shots",
    placeholder="One waveform path per line. The import checks channel quality, receiver coordinates, source location and sample rate.",
    layout=W.Layout(width="100%", height="115px"),
    style={"description_width": "100px"},
)
batch_browse_btn = W.Button(description="Choose multiple shots…", icon="folder-open", layout=W.Layout(width="215px", height="36px"))
batch_import_btn = W.Button(description="Load shot set", icon="download", button_style="primary", layout=W.Layout(width="160px", height="36px"))
batch_shot_select = W.Dropdown(options=[], description="Shot", style={"description_width": "70px"}, layout=W.Layout(width="240px"))
batch_combine_shots = W.SelectMultiple(
    options=[], value=(), description="Shots to combine", rows=6,
    style={"description_width": "120px"}, layout=W.Layout(width="350px", height="135px")
)
batch_image_btn = W.Button(description="Compute selected dispersion image", icon="signal", layout=W.Layout(width="275px", height="36px"))
batch_compare_btn = W.Button(description="Compare PS / beamformer", icon="columns", layout=W.Layout(width="240px", height="36px"))
batch_picker_btn = W.Button(description="Pick selected shot curve", icon="crosshairs", button_style="success", layout=W.Layout(width="220px", height="36px"))
batch_average_same_frequency = W.Dropdown(options=[("Yes · average matching frequencies", True), ("No · keep curves separate", False)], value=True, description="Average same frequency?", style={"description_width": "155px"}, layout=W.Layout(width="365px"))
batch_freq_tol = W.FloatText(value=0.001, description="Frequency tolerance (Hz)", style={"description_width": "155px"})
batch_std = W.FloatText(value=1.0, description="Bounds ± SD", style={"description_width": "100px"})
batch_combine_btn = W.Button(description="Combine picked shots", icon="object-group", button_style="primary", layout=W.Layout(width="210px", height="36px"))
batch_cmp_btn = W.Button(description="Check CMP coverage", icon="search", layout=W.Layout(width="190px", height="36px"))
batch_station_group_btn = W.Button(description="Select same-station shots", icon="filter", layout=W.Layout(width="235px", height="36px"))
batch_status = W.HTML("<span style='color:#9fb2c8'>Select shots from one survey profile. Each shot is checked independently; interior sources use the longer one-sided receiver subset when at least four usable channels remain. Matching-frequency averaging is restricted to one estimated station/CMP; separate locations must stay separate for a 2D section.</span>")
fb_sta = W.FloatText(value=4.0, description="STA (ms)", style={"description_width": "75px"})
fb_lta = W.FloatText(value=40.0, description="LTA (ms)", style={"description_width": "75px"})
fb_threshold = W.FloatText(value=2.0, description="Ratio", style={"description_width": "65px"})
fb_min_time = W.FloatText(value=0.0, description="Start search (ms)", style={"description_width": "125px"})
fb_dead = W.FloatText(value=4.0, description="Hold (ms)", style={"description_width": "85px"})
fb_suggest_btn = W.Button(description="Suggest first arrivals for selected shot", icon="magic", layout=W.Layout(width="300px", height="36px"))
fb_save_btn = W.Button(description="Validate and save edited table", icon="save", button_style="primary", layout=W.Layout(width="260px", height="36px"))
fb_plot_btn = W.Button(description="Plot travel-time picks", icon="line-chart", layout=W.Layout(width="200px", height="36px"))
fb_export_btn = W.Button(description="Export CSV", icon="download", layout=W.Layout(width="130px", height="36px"))
ref_max_iter = W.IntText(value=10, description="Max iterations", style={"description_width": "105px"})
ref_cell_area = W.FloatText(value=4.0, description="Param cell area (m²)", style={"description_width": "145px"})
ref_sec_nodes = W.IntText(value=2, description="Secondary nodes", style={"description_width": "115px"})
ref_lambda = W.FloatText(value=20.0, description="Regularization λ", style={"description_width": "125px"})
ref_gradient = W.Checkbox(value=True, description="Gradient start model")
ref_v_top = W.FloatText(value=500.0, description="V top (m/s)", style={"description_width": "95px"})
ref_v_bottom = W.FloatText(value=5000.0, description="V bottom (m/s)", style={"description_width": "110px"})
ref_invert_btn = W.Button(description="Run 2D travel-time inversion", icon="area-chart", button_style="primary", layout=W.Layout(width="245px", height="36px"))
ref_export_btn = W.Button(description="Export 2D velocity cells CSV", icon="download", layout=W.Layout(width="245px", height="36px"))
ref_export_path = W.Text(value="", description="Model CSV path", placeholder="refraction-2d-cells.csv", layout=W.Layout(width="100%"), style={"description_width": "105px"})
_conda_root = Path(sys.executable).parents[2]
_refrapy_default = _conda_root / "envs" / "refrapy" / "python.exe"
ref_python_path = W.Text(value=str(_refrapy_default) if _refrapy_default.is_file() else "", description="pyGIMLi Python", placeholder="Path to a Python with pyGIMLi", layout=W.Layout(width="100%"), style={"description_width": "115px"})
fb_path = W.Text(value="", description="CSV path", placeholder="first-break-picks.csv", layout=W.Layout(width="100%"), style={"description_width": "80px"})
fb_table = W.Textarea(value="shot_id,receiver_index_1based,receiver_x_m,source_x_m,shot_time_correction_s,travel_time_s,uncertainty_s,quality,accepted",
    description="Picks CSV", layout=W.Layout(width="100%", height="250px"), style={"description_width": "85px"})
fb_status = W.HTML("<span style='color:#9fb2c8'>STA/LTA results are proposals only. Inspect the traces and set accepted=true only for reviewed first arrivals.</span>")


def suggest_selected_first_breaks(_=None):
    try:
        batch = STATE.get("batch")
        shot_id = STATE.get("batch_selected") if batch else (Path(STATE["file"]).stem if STATE.get("file") else profile.value.strip() or "single-shot")
        if batch:
            item = batch["records"][shot_id]
            traces, positions, source, rate = item["traces_common_fs"], item["receiver_x"], item["source_x"], batch["fs_hz"]
            receiver_indices = item["valid_channels"]
        else:
            if STATE.get("traces") is None:
                raise RuntimeError("Load a SEG-2 gather first.")
            valid = np.asarray(STATE.get("valid_channels") or np.arange(1, STATE["traces"].shape[1] + 1), dtype=float)
            positions = (valid - 1) * float(dx.value)
            source = float(positions[0] - x1.value) if direction.value == "forward" else float(positions[-1] + x1.value)
            traces, rate = STATE["traces"], float(fs.value)
            receiver_indices = STATE.get("valid_channels") or list(range(1, traces.shape[1] + 1))
        proposals = suggest_first_breaks(traces, rate, positions, source,
            sta_ms=get_float(fb_sta, "STA"), lta_ms=get_float(fb_lta, "LTA"),
            threshold=get_float(fb_threshold, "STA/LTA ratio"),
            min_time_ms=get_float(fb_min_time, "First-break search start"),
            dead_time_ms=get_float(fb_dead, "Trigger hold"),
            receiver_indices_1based=receiver_indices)
        proposals = [row for row in proposals if row["travel_time_s"] is not None]
        existing = []
        try:
            existing = parse_pick_table(fb_table.value)
        except ValueError:
            pass
        existing = [r for r in existing if r["shot_id"] != shot_id]
        fb_table.value = format_pick_table(existing, "") if False else _format_all_first_breaks(existing + [{"shot_id": shot_id, **r} for r in proposals])
        fb_status.value = f"<span style='color:#e9d8a6'>Generated {len(proposals)} unaccepted proposals for {html.escape(str(shot_id))}. Verify against the trace display, edit travel time/uncertainty, then accept reviewed rows.</span>"
    except Exception as exc:
        fb_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"


def _format_all_first_breaks(rows):
    import csv, io
    fields = ("shot_id", "receiver_index_1based", "receiver_x_m", "source_x_m", "shot_time_correction_s", "travel_time_s", "uncertainty_s", "quality", "accepted")
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().rstrip()


def _first_break_signature(rows=None):
    rows = parse_pick_table(fb_table.value) if rows is None else rows
    canonical = sorted(rows, key=lambda r: (r["shot_id"], r["receiver_index_1based"]))
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_first_break_table(_=None):
    try:
        rows = parse_pick_table(fb_table.value)
        grouped = group_by_shot(rows)
        batch = STATE.get("batch")
        if batch:
            unknown = sorted(set(grouped) - set(batch["records"]))
            if unknown:
                raise ValueError("Unknown shot IDs: " + ", ".join(unknown))
            for key, item in batch["records"].items():
                item["first_break_picks"] = grouped.get(key, [])
        STATE["first_break_picks"] = grouped
        fb_status.value = f"<span style='color:#d8fff0'>Saved {len(rows)} editable picks across {len(grouped)} shot(s) in project memory. Auto suggestions remain unaccepted until you set accepted=true.</span>"
        log(f"Saved {len(rows)} first-break picks across {len(grouped)} shot(s).")
    except Exception as exc:
        fb_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"


def plot_first_break_picks(_=None):
    try:
        rows = parse_pick_table(fb_table.value)
        clear_plot()
        with plot_out:
            fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
            for shot_id in dict.fromkeys(r["shot_id"] for r in rows):
                selected = [r for r in rows if r["shot_id"] == shot_id]
                xx = np.asarray([abs(r["receiver_x_m"] - r["source_x_m"]) for r in selected])
                tt = np.asarray([(r["travel_time_s"] - r["shot_time_correction_s"]) * 1000 for r in selected])
                accepted = np.asarray([r["accepted"] for r in selected], dtype=bool)
                ax.scatter(xx[~accepted], tt[~accepted], marker="x", alpha=.6, label=f"{shot_id} proposal")
                if np.any(accepted):
                    order = np.argsort(xx[accepted])
                    ax.scatter(xx[accepted][order], tt[accepted][order], marker="o", label=f"{shot_id} accepted")
            ax.set(xlabel="Source–receiver offset (m)", ylabel="First-arrival time (ms)", title="Reviewed first-arrival travel times")
            ax.grid(True, alpha=.25); ax.legend(loc="best", fontsize="small")
            plt.show()
        fb_status.value = "<span style='color:#d8fff0'>Travel-time QC plot shown. Review gaps, outliers, reciprocal shots, and geometry before any inversion.</span>"
    except Exception as exc:
        fb_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"


def export_first_break_picks(_=None):
    try:
        parse_pick_table(fb_table.value)
        path = Path(fb_path.value.strip().strip('"')).expanduser()
        if not path.name:
            path = (STATE.get("project_path") or Path.cwd() / "first-break-picks.maswproj").with_suffix(".firstbreaks.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(fb_table.value.rstrip() + "\n", encoding="utf-8-sig")
        fb_status.value = f"<span style='color:#d8fff0'>Exported editable travel-time CSV: {html.escape(str(path))}</span>"
    except Exception as exc:
        fb_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"


def run_refraction_inversion(_=None):
    try:
        rows = parse_pick_table(fb_table.value)
        if sum(bool(r["accepted"]) for r in rows) < 8:
            raise ValueError("Mark at least eight reviewed rows accepted=true in the table first.")
        settings = {
            "max_iterations": int(ref_max_iter.value), "cell_area_m2": float(ref_cell_area.value),
            "secondary_nodes": int(ref_sec_nodes.value), "regularization_lambda": float(ref_lambda.value),
            "use_gradient": bool(ref_gradient.value), "v_top_m_s": float(ref_v_top.value),
            "v_bottom_m_s": float(ref_v_bottom.value),
        }
        manager = model = None
        try:
            import pygimli  # noqa: F401 — use the current kernel when available
        except Exception:
            manager = None
        else:
            _, manager, model, chi2 = invert_first_arrivals(rows, **{
                "max_iterations": settings["max_iterations"], "cell_area_m2": settings["cell_area_m2"],
                "secondary_nodes": settings["secondary_nodes"], "regularization_lambda": settings["regularization_lambda"],
                "use_gradient": settings["use_gradient"], "v_top_m_s": settings["v_top_m_s"],
                "v_bottom_m_s": settings["v_bottom_m_s"],
            })
        if manager is None:
            python_path = Path(ref_python_path.value.strip().strip('"')).expanduser()
            if not python_path.is_file():
                raise RuntimeError("pyGIMLi is not installed in this Jupyter kernel. Set the pyGIMLi Python field to the existing refrapy environment interpreter.")
            task_work = Path(__file__).resolve().parents[2] / "work" / "refraction_jobs"
            task_work.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="job-", dir=task_work) as temp_dir:
                temp_dir = Path(temp_dir)
                input_path, output_path = temp_dir / "job.json", temp_dir / "result.npz"
                input_path.write_text(json.dumps({"picks": rows, "settings": settings}), encoding="utf-8")
                child_env = os.environ.copy()
                child_env["APPDATA"] = str(temp_dir / "appdata")
                child_env["MPLCONFIGDIR"] = str(temp_dir / "mplconfig")
                Path(child_env["APPDATA"]).mkdir()
                Path(child_env["MPLCONFIGDIR"]).mkdir()
                child = subprocess.run(
                    [str(python_path), str(Path(__file__).with_name("refraction_worker.py")), str(input_path), str(output_path)],
                    cwd=str(temp_dir), env=child_env, capture_output=True, text=True, timeout=3600,
                )
                if child.returncode != 0:
                    raise RuntimeError("pyGIMLi worker failed: " + (child.stderr[-2000:] or child.stdout[-2000:]))
                with np.load(output_path, allow_pickle=False) as result:
                    cells = np.asarray(result["refraction_velocity_cells"], dtype=float).copy()
                    chi2 = float(result["chi2"][0])
                log(child.stdout.strip())
            STATE["refraction_manager"] = None
            STATE["refraction_model"] = None
            STATE["refraction_cells"] = cells
            clear_plot()
            with plot_out:
                fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
                dots = ax.scatter(cells[:, 0], cells[:, 1], c=cells[:, 2], s=20, marker="s", cmap="viridis")
                fig.colorbar(dots, ax=ax, label="P-wave velocity (m/s)")
                ax.set(xlabel="x (m)", ylabel="y (m)", title=f"2D P-wave cell values · pyGIMLi · χ²={chi2:.3g}")
                ax.set_aspect("equal", adjustable="datalim")
                plt.show()
        else:
            STATE["refraction_manager"], STATE["refraction_model"] = manager, model
            mesh = manager.paraDomain
            centers = np.asarray(mesh.cellCenters(), dtype=float)
            if centers.ndim != 2 or centers.shape[0] != len(model):
                import pygimli as pg_core
                centers = np.asarray([[pg_core.x(p), pg_core.y(p)] for p in mesh.cellCenters()], dtype=float)
            cells = np.column_stack([centers[:, 0], centers[:, 1], np.asarray(model)])
            STATE["refraction_cells"] = cells
            clear_plot()
            with plot_out:
                manager.showResult(cMin=float(np.nanmin(model)), cMax=float(np.nanmax(model)), logScale=False)
                plt.gca().set_title(f"2D P-wave velocity · pyGIMLi · χ²={chi2:.3g}")
                plt.show()
        STATE["refraction_chi2"] = chi2
        STATE["refraction_pick_signature"] = _first_break_signature(rows)
        accepted_shots = len({r["shot_id"] for r in rows if r["accepted"]})
        fb_status.value = f"<span style='color:#d8fff0'>2D inversion finished: {sum(bool(r['accepted']) for r in rows)} accepted picks from {accepted_shots} shots; χ²={chi2:.4g}. Inspect coverage and data fit before interpretation.</span>"
        log(f"pyGIMLi refraction inversion: accepted picks={sum(bool(r['accepted']) for r in rows)}, shots={accepted_shots}, chi2={chi2:g}.")
    except Exception as exc:
        fb_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"
        log(traceback.format_exc())


def export_refraction_model(_=None):
    try:
        if STATE.get("refraction_pick_signature") != _first_break_signature():
            raise RuntimeError("The pick table changed after the last inversion. Run the inversion again before exporting.")
        output = STATE.get("refraction_cells")
        if output is None:
            manager = STATE.get("refraction_manager")
            model = STATE.get("refraction_model")
            if manager is None or model is None:
                raise RuntimeError("Run a successful 2D inversion first.")
            mesh = manager.paraDomain
            centers = np.asarray(mesh.cellCenters(), dtype=float)
            if centers.ndim != 2 or centers.shape[0] != len(model):
                import pygimli as pg_core
                centers = np.asarray([[pg_core.x(p), pg_core.y(p)] for p in mesh.cellCenters()], dtype=float)
            output = np.column_stack([centers[:, 0], centers[:, 1], np.asarray(model)])
        output = np.asarray(output, dtype=float)
        path = Path(ref_export_path.value.strip().strip('"')).expanduser()
        if not path.name:
            base = STATE.get("project_path") or Path.cwd() / "masw-studio.maswproj"
            path = base.with_suffix(".refraction2d.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, output, delimiter=",", header="x_m,y_m,vp_m_s", comments="")
        fb_status.value = f"<span style='color:#d8fff0'>Exported {len(output)} inversion cells: {html.escape(str(path))}</span>"
    except Exception as exc:
        fb_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"


fb_suggest_btn.on_click(suggest_selected_first_breaks)
fb_save_btn.on_click(save_first_break_table)
fb_plot_btn.on_click(plot_first_break_picks)
fb_export_btn.on_click(export_first_break_picks)
ref_invert_btn.on_click(run_refraction_inversion)
ref_export_btn.on_click(export_refraction_model)


def choose_batch_files(_):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        selected = filedialog.askopenfilenames(
            title="Select repeated MASW shot gathers",
            filetypes=[("SEG-2 waveforms", "*.dat *.sg2 *.seg2 *.seg"), ("All files", "*.*")],
        )
        root.destroy()
        if selected:
            batch_paths.value = "\n".join(selected)
    except Exception as exc:
        set_status(f"Multi-file dialog could not open: {exc}. Paste one full path per line.", False)


def load_batch_shots(_=None):
    try:
        paths = [line.strip().strip('"') for line in batch_paths.value.splitlines() if line.strip()]
        if len(paths) < 2:
            raise ValueError("Choose at least two shot files for a composite curve.")
        batch, skipped = prepare_batch(
            paths, site=site.value.strip() or "Site", profile=profile.value.strip() or "Profile",
            f_pick_min_hz=get_float(f_pick_min, "Minimum pick frequency"),
            highpass_hz=get_float(highpass, "High-pass"), lowpass_hz=get_float(lowpass, "Low-pass"),
            remove_mean=bool(remove_mean.value),
        )
        STATE["batch"] = batch
        STATE["first_break_picks"] = {}
        for item in batch["records"].values():
            item["first_break_picks"] = []
        fb_table.value = "shot_id,receiver_index_1based,receiver_x_m,source_x_m,shot_time_correction_s,travel_time_s,uncertainty_s,quality,accepted"
        STATE["batch_composite"] = None
        STATE["batch_combiner"] = None
        STATE["invert"] = None
        STATE["initial_model"] = None
        STATE["median_profile"] = None
        STATE["final_profile"] = None
        STATE["batch_selected"] = None
        STATE["curve_scope"] = "none"
        STATE["curve_data"] = None
        STATE["curve_input_source"] = None
        STATE["curve_csv_preview"] = None
        STATE["curve_csv_preview_source"] = None
        STATE["element_dc"] = None
        curve_editor.value = ""
        batch_shot_select.options = [(f"{key} · x1={v['x1_m']:g} m · x≈{_batch_station_x(v):g} m · {v['n']} ch · {v['samples']/v['fs_hz']:.2f} s", key)
                                     for key, v in batch["records"].items()]
        batch_combine_shots.options = [(f"{key} · x≈{_batch_station_x(v):g} m · {v['n']} ch · {v['samples']/v['fs_hz']:.2f} s", key)
                                       for key, v in batch["records"].items()]
        batch_combine_shots.value = ()
        first = "113" if "113" in batch["records"] else next(iter(batch["records"]))
        first_path = batch["records"][first]["path"]
        STATE["file"] = None
        STATE["project_path"] = first_path.with_name(f"{batch['profile']}_maswproj")
        project_path.value = str(STATE["project_path"])
        STATE["record"] = None
        STATE["raw_traces"] = None
        STATE["traces"] = None
        batch_shot_select.value = first
        select_batch_shot(None)
        skipped_html = "".join(f"<li><b>{html.escape(Path(s['file']).name)}</b>: {html.escape(s['reason'])}</li>" for s in skipped)
        count_min, count_max = batch["channel_count_range"]
        counts = (f"{count_min}–{count_max} channels/shot" if count_min != count_max
                  else f"{count_min} channels/shot")
        interior_count = sum("interior source" in v.get("geometry_selection", "") for v in batch["records"].values())
        durations = [v["samples"] / v["fs_hz"] for v in batch["records"].values()]
        summary = (f"Loaded {len(batch['records'])} usable shots; {counts}; "
                   f"dx={batch['dx_m']:g} m in the first shot; common fs={batch['fs_hz']:g} Hz. "
                   f"Record duration {min(durations):.2f}–{max(durations):.2f} s. "
                   f"{interior_count} interior-source shots use one side of the spread. "
                   "Higher-rate records were anti-aliased/resampled; inspect geometry per shot before combining.")
        if skipped_html:
            summary += f"<details><summary>{len(skipped)} skipped files and reasons</summary><ul>{skipped_html}</ul></details>"
        batch_status.value = f"<div style='color:#d8fff0'>{summary}</div>"
        set_status(summary)
        log(summary)
    except Exception as exc:
        batch_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"
        set_status(f"Batch import failed: {exc}", False)
        log(traceback.format_exc())


def select_batch_shot(_=None):
    batch = STATE.get("batch")
    record_id = batch_shot_select.value
    if not batch or record_id not in batch["records"]:
        return
    STATE["batch_selected"] = record_id
    STATE["curve_scope"] = "shot"
    item = batch["records"][record_id]
    # A one-sided active-MASW curve represents the midpoint between the shot
    # and active receiver aperture. This is a suggested line coordinate, not
    # a substitute for the surveyed CMP coordinate.
    section_x.value = _batch_station_x(item)
    section_profile_name.value = f"{batch['profile']}-{record_id}"
    STATE["valid_channels"] = item["valid_channels"]
    STATE["invert"] = None
    STATE["initial_model"] = None
    STATE["median_profile"] = None
    STATE["final_profile"] = None
    STATE["final_profile_method"] = None
    STATE["bounded_fit"] = item.get("bounded_fit")
    STATE["record"] = item["record"]
    STATE["raw_traces"] = item["raw_traces_common_fs"].copy()
    STATE["traces"] = item["traces_common_fs"].copy()
    STATE["file"] = item["path"] if item["path"].is_file() else None
    file_path.value = str(item["path"]) if item["path"].is_file() else ""
    direction.value = item["direction"]
    dx.value = float(item["dx_m"])
    x1.value = float(item["x1_m"])
    fs.value = float(batch["fs_hz"])
    f_pick_min.value = float(item["record"].f_pick_min)
    saved_settings = item.get("dispersion_settings")
    if saved_settings:
        ct_min.value = float(saved_settings.get("phase_velocity_min_m_s", ct_min.value))
        ct_max.value = float(saved_settings.get("phase_velocity_max_m_s", ct_max.value))
        ct_step.value = float(saved_settings.get("phase_velocity_step_m_s", ct_step.value))
        f_min.value = float(saved_settings.get("frequency_min_hz", f_min.value))
        f_max.value = float(saved_settings.get("frequency_max_hz", f_max.value))
        method_value = saved_settings.get("method", dispersion_method.value)
        if method_value in DISPERSION_METHODS:
            dispersion_method.value = method_value
        dispersion_time_start.value = float(saved_settings.get("time_start_ms", dispersion_time_start.value))
        dispersion_time_end.value = float(saved_settings.get("time_end_ms", dispersion_time_end.value))
        dispersion_taper.value = float(saved_settings.get("taper_percent", dispersion_taper.value))
    STATE["element_dc"] = item.get("element_dc")
    STATE["picked"] = None
    data = item.get("curve_data")
    STATE["curve_data"] = data
    STATE["curve_input_source"] = item.get("curve_data_source")
    STATE["curve_csv_preview"] = None
    STATE["curve_csv_preview_source"] = None
    if data:
        refresh_curve_editor()
    else:
        curve_editor.value = ""
    batch_status.value = (
        f"<span style='color:#cbd8e6'>Selected shot {html.escape(record_id)} — "
        f"{item['direction']}, source offset {item['x1_m']:g} m, {item['n']} channels, "
        f"{item['samples']/item['fs_hz']:.2f} s, suggested profile x≈{section_x.value:g} m, "
        f"{html.escape(item.get('geometry_selection', 'full one-sided spread'))}, "
        f"fs {batch['fs_hz']:g} Hz. "
        "Compute its image, open the picker, then edit and apply its curve.</span>"
    )


def sync_selected_batch_curve():
    batch = STATE.get("batch")
    record_id = STATE.get("batch_selected")
    if STATE.get("curve_scope") != "shot" or not batch or record_id not in batch["records"]:
        return
    data = STATE.get("curve_data")
    if data is None:
        return
    copied = {k: np.asarray(data[k], dtype=float).copy() for k in ("frequency", "velocity", "low", "up")}
    batch["records"][record_id]["curve_data"] = copied
    batch["records"][record_id]["curve_data_source"] = STATE.get("curve_input_source")
    batch["records"][record_id]["bounded_fit"] = None
    element = batch["records"][record_id].get("element_dc")
    if element is not None:
        element.f0 = copied["frequency"].copy()
        element.c0 = copied["velocity"].copy()


def _batch_station_x(item):
    """Suggested active-MASW station: midpoint of source and active spread."""
    return suggested_station_x(item)


def combine_batch_shots(_=None):
    try:
        batch = STATE.get("batch")
        if not batch:
            raise RuntimeError("Load a multi-shot set first.")
        average = bool(batch_average_same_frequency.value)
        freq_tol = get_float(batch_freq_tol, "Frequency tolerance")
        no_std = get_float(batch_std, "Curve spread in standard deviations")
        if freq_tol < 0 or no_std < 0:
            raise ValueError("Frequency tolerance and uncertainty multiplier must be non-negative.")
        chosen_ids = list(batch_combine_shots.value)
        if not chosen_ids:
            raise ValueError("Choose the shots to combine in the selection list; no shots are selected by default.")
        missing = [key for key in chosen_ids if not batch["records"][key].get("curve_data")]
        if missing:
            raise ValueError("Pick and save a curve for every selected shot before combining: " + ", ".join(missing))
        ids = chosen_ids
        if average:
            validate_same_station(batch, ids)
        combiner, result = append_or_average_frequency_curves(
            batch, ids, average=average, frequency_tolerance_hz=freq_tol, n_sigma=no_std)
        if not average:
            batch_shot_select.value = ids[0]
            select_batch_shot()
            clear_plot()
            with plot_out:
                fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
                for rid in ids:
                    curve = batch["records"][rid]["curve_data"]
                    ax.plot(curve["frequency"], curve["velocity"], "o-", markersize=3, label=f"Shot {rid}")
                ax.set(xlabel="Frequency (Hz)", ylabel="Rayleigh phase velocity (m/s)",
                       title="Appended dispersion curves · not averaged")
                ax.grid(True, alpha=.3); ax.legend(frameon=False, ncol=2); plt.show()
            STATE["batch_composite"] = result
            STATE["batch_combiner"] = None
            batch_status.value = ("<span style='color:#d8fff0'>Curves appended without averaging and kept as separate shots. "
                                  "No single composite curve was sent to inversion; select one reviewed shot curve to invert.</span>")
            log(f"Appended {len(ids)} picked curves without averaging; no composite curve created.")
            return
        if len(result["frequency"]) < 2:
            raise ValueError("Fewer than two frequency groups remain. Pick curves with a wider shared frequency range.")
        STATE["batch_combiner"] = combiner
        STATE["batch_composite"] = result
        STATE["curve_scope"] = "composite"
        STATE["curve_data"] = {k: np.asarray(result[k], dtype=float) for k in ("frequency", "velocity", "low", "up")}
        STATE["bounded_fit"] = None
        STATE["final_profile_method"] = None
        STATE["element_dc"] = None
        STATE["invert"] = None
        STATE["initial_model"] = None
        STATE["median_profile"] = None
        STATE["final_profile"] = None
        refresh_curve_editor()
        batch_status.value = (
            f"<span style='color:#d8fff0'>Composite curve from {len(ids)} shots: "
            f"{len(result['frequency'])} frequency groups; tolerance={freq_tol:g} Hz, bounds ±{no_std:g} SD. "
            "Review the curve and spread, then use the existing 1D inversion controls.</span>"
        )
        show_picked_curve(None)
        log(f"Averaged {len(ids)} picked curves at matching frequencies; tolerance={freq_tol:g} Hz, n_sigma={no_std:g}.")
    except Exception as exc:
        batch_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"
        set_status(f"Curve combination failed: {exc}", False)
        log(traceback.format_exc())


def inspect_batch_cmp_coverage(_=None):
    batch = STATE.get("batch")
    if not batch:
        batch_status.value = "<span style='color:#ffb4b4'>Load a multi-shot set first.</span>"
        return
    report = summarize_cmp_coverage(batch, min_duration_s=0.5)
    qualifying = [s for s in report["stations"] if s["unique_offsets"] >= 4]
    top = sorted(report["stations"], key=lambda s: (-s["unique_offsets"], s["midpoint_x_m"]))[:8]
    details = ", ".join(f"x={s['midpoint_x_m']:g} m: {s['unique_offsets']} offsets" for s in top)
    shot_groups = {}
    for rid, item in batch["records"].items():
        if float(item["samples"]) / float(item["fs_hz"]) >= 0.5:
            shot_groups.setdefault(round(_batch_station_x(item), 3), []).append(rid)
    group_note = "; ".join(f"x≈{x:g} m → {', '.join(ids)}" for x, ids in sorted(shot_groups.items()))
    coverage_note = (
        f"CMP geometry QC (records ≥0.5 s: {len(report['records_used'])}): "
        f"{report['station_count']} midpoint bins; maximum {report['max_unique_offsets']} distinct offsets per midpoint; "
        f"{len(qualifying)} midpoint bins have at least 4 offsets. Top bins: {details or 'none'}. "
        f"Suggested 1D station groups: {group_note or 'none'}. "
        "Geometry count alone does not validate phase coherence or an inversion."
    )
    batch_status.value = f"<span style='color:#d8fff0'>{html.escape(coverage_note)}</span>"
    set_status(coverage_note)
    log(coverage_note)


def select_same_station_shots(_=None):
    batch = STATE.get("batch")
    record_id = batch_shot_select.value
    if not batch or record_id not in batch["records"]:
        batch_status.value = "<span style='color:#ffb4b4'>Select a batch shot first.</span>"
        return
    ids, x = same_station_group(batch, record_id)
    batch_combine_shots.value = tuple(ids)
    missing = [rid for rid in ids if not batch["records"][rid].get("curve_data")]
    note = (f"Selected {len(ids)} shots at suggested x≈{x:g} m: {', '.join(ids)}. "
            + ("Pick and save these curves before averaging: " + ", ".join(missing) if missing else
               ("Only one shot is available here; invert it alone." if len(ids) < 2 else "Choose Average same frequency? Yes/No and combine.")))
    batch_status.value = f"<span style='color:#d8fff0'>{html.escape(note)}</span>"
    set_status(note)
    log(note)


batch_browse_btn.on_click(choose_batch_files)
batch_import_btn.on_click(load_batch_shots)
batch_shot_select.observe(select_batch_shot, names="value")
batch_image_btn.on_click(lambda _: compute_dispersion(_))
batch_picker_btn.on_click(lambda _: open_picker(_))
batch_combine_btn.on_click(combine_batch_shots)
batch_cmp_btn.on_click(inspect_batch_cmp_coverage)
batch_station_group_btn.on_click(select_same_station_shots)


def _current_dispersion_target():
    batch = STATE.get("batch")
    batch_id = STATE.get("batch_selected")
    if batch and batch_id in batch["records"]:
        return batch["records"][batch_id]["record"], batch["records"][batch_id]
    return STATE.get("record"), None


def _dispersion_parameters(record):
    cmin = get_float(ct_min, "Minimum phase velocity")
    cmax = get_float(ct_max, "Maximum phase velocity")
    cstep = get_float(ct_step, "Phase velocity increment")
    fmin = get_float(f_min, "Minimum frequency")
    fmax = get_float(f_max, "Maximum frequency")
    start_ms = get_float(dispersion_time_start, "Time-window start")
    end_ms = get_float(dispersion_time_end, "Time-window end")
    taper = get_float(dispersion_taper, "Taper percentage")
    if cmin <= 0 or cmax <= cmin or cstep <= 0:
        raise ValueError("Require 0 < c min < c max and c step > 0.")
    if fmin < 0 or fmax <= fmin or fmax > float(record.fs) / 2:
        raise ValueError(f"Require 0 ≤ f min < f max ≤ Nyquist ({float(record.fs)/2:g} Hz).")
    if start_ms < 0 or end_ms < 0 or not 0 <= taper <= 100:
        raise ValueError("Time window must be non-negative and taper must be between 0 and 100 percent.")
    settings = {
        "phase_velocity_min_m_s": cmin, "phase_velocity_max_m_s": cmax,
        "phase_velocity_step_m_s": cstep, "frequency_min_hz": fmin,
        "frequency_max_hz": fmax, "method": dispersion_method.value,
        "time_start_ms": start_ms, "time_end_ms": end_ms, "taper_percent": taper,
    }
    return settings


def _forget_curve_for_new_image(batch_item=None):
    STATE["picked"] = None
    STATE["curve_data"] = None
    STATE["curve_input_source"] = None
    STATE["bounded_fit"] = None
    STATE["final_profile_method"] = None
    STATE["initial_model"] = None
    STATE["invert"] = None
    STATE["median_profile"] = None
    STATE["final_profile"] = None
    if batch_item is not None:
        batch_item["curve_data"] = None
        batch_item["curve_data_source"] = None
        batch_item["bounded_fit"] = None
        STATE["curve_scope"] = "shot"


def compute_dispersion(_):
    try:
        record, batch_item = _current_dispersion_target()
        if record is None:
            raise RuntimeError("Load a SEG-2 file first.")
        settings = _dispersion_parameters(record)
        method = settings["method"]
        dc = compute_element_dc(
            record, settings["phase_velocity_min_m_s"], settings["phase_velocity_max_m_s"],
            settings["phase_velocity_step_m_s"], method=method,
            time_start_ms=settings["time_start_ms"], time_end_ms=settings["time_end_ms"],
            taper_percent=settings["taper_percent"],
        )
        STATE["element_dc"] = dc
        STATE["dispersion_settings"] = dict(settings)
        if batch_item is not None:
            batch_item["element_dc"] = dc
            batch_item["dispersion_settings"] = dict(settings)
        _forget_curve_for_new_image(batch_item)

        clear_plot()
        with plot_out:
            dc.plot_dispersion_image(f_min=settings["frequency_min_hz"], f_max=settings["frequency_max_hz"], col_map="viridis")
            plt.show()
        message = f"Dispersion image computed: {DISPERSION_METHODS[method]}."
        set_status(message)
        log(
            f"Transform={method}; c={settings['phase_velocity_min_m_s']:g}–{settings['phase_velocity_max_m_s']:g} m/s; "
            f"step={settings['phase_velocity_step_m_s']:g}; f={settings['frequency_min_hz']:g}–{settings['frequency_max_hz']:g} Hz; "
            f"window={settings['time_start_ms']:g}–{settings['time_end_ms'] or record.traces.shape[0]/record.fs*1000:g} ms; "
            f"taper={settings['taper_percent']:g}%"
        )
    except Exception as exc:
        set_status(f"Dispersion imaging failed: {exc}", False)
        log(traceback.format_exc())


def compare_dispersion_transforms(_):
    try:
        record, batch_item = _current_dispersion_target()
        if record is None:
            raise RuntimeError("Load a SEG-2 file first.")
        settings = _dispersion_parameters(record)
        images = {
            method: compute_element_dc(
                record, settings["phase_velocity_min_m_s"], settings["phase_velocity_max_m_s"],
                settings["phase_velocity_step_m_s"], method=method,
                time_start_ms=settings["time_start_ms"], time_end_ms=settings["time_end_ms"],
                taper_percent=settings["taper_percent"],
            )
            for method in DISPERSION_METHODS
        }
        selected_method = settings["method"]
        STATE["element_dc"] = images[selected_method]
        STATE["dispersion_settings"] = dict(settings)
        if batch_item is not None:
            batch_item["element_dc"] = images[selected_method]
            batch_item["dispersion_settings"] = dict(settings)
        _forget_curve_for_new_image(batch_item)

        clear_plot()
        with plot_out:
            fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
            for ax, method in zip(axes, DISPERSION_METHODS):
                images[method].plot_dispersion_image(
                    f_min=settings["frequency_min_hz"], f_max=settings["frequency_max_hz"],
                    col_map="viridis", fig=fig, ax=ax, tight_layout=False,
                )
                ax.set_title(DISPERSION_METHODS[method])
            plt.show()
        set_status(
            "Compared both transforms with the same shot, window, velocity grid and frequency band. "
            f"The native picker will use the selected method: {DISPERSION_METHODS[selected_method]}."
        )
        log(f"Compared phase-shift and FDBF for the same record; picker transform={selected_method}.")
    except Exception as exc:
        set_status(f"Transform comparison failed: {exc}", False)
        log(traceback.format_exc())

image_btn.on_click(compute_dispersion)
compare_image_btn.on_click(compare_dispersion_transforms)
batch_compare_btn.on_click(compare_dispersion_transforms)


# ---------------------------------------------------------------------------
# Native MASWavesPy picker and curve export
# ---------------------------------------------------------------------------

picker_btn = W.Button(
    description="Open MASWavesPy curve picker",
    icon="crosshairs",
    button_style="success",
    layout=W.Layout(width="255px", height="38px"),
)
show_curve_btn = W.Button(
    description="Show phase velocity curve (1D)",
    icon="line-chart",
    layout=W.Layout(width="170px", height="38px"),
)
export_btn = W.Button(
    description="Export curve to CSV",
    icon="save",
    layout=W.Layout(width="185px", height="38px"),
)
export_path = W.Text(
    value="",
    description="CSV output",
    placeholder="Defaults to <input-name>_dispersion_curve.csv",
    layout=W.Layout(width="min(860px, 100%)"),
    style={"description_width": "90px"},
)
rst_export_path = W.Text(value="", description="WaveEq RST output", placeholder="Defaults to <input-name>_dispersion_curve.rst", layout=W.Layout(width="min(720px, 100%)"), style={"description_width": "125px"})
rst_export_btn = W.Button(description="Export SeisImager RST", icon="save", button_style="primary", layout=W.Layout(width="230px", height="36px"))

curve_editor = W.Textarea(
    value="",
    description="Editable curve",
    placeholder="# One point per line: frequency_Hz, phase_velocity_m_s, lower_m_s, upper_m_s",
    layout=W.Layout(width="100%", height="220px"),
    style={"description_width": "100px"},
)
apply_curve_edits_btn = W.Button(
    description="Apply curve edits",
    icon="check",
    button_style="success",
    layout=W.Layout(width="170px", height="36px"),
)
curve_help = W.HTML(
    "<span style='color:#9fb2c8;font-size:12px'>"
    "Edit the CSV-like rows directly: change frequency or velocity, remove a row "
    "to delete a pick, or add a row. Columns are frequency, phase velocity, lower "
    "bound and upper bound. If only two columns are supplied, the bounds are built "
    "from the tolerance control. Use Cut curve ends to keep a frequency interval. "
    "Apply edits before creating the initial model. Export CSV for tables or WaveEq RST for SeisImager interchange.</span>"
)
curve_csv_path = W.Text(
    value="",
    description="Picked curve CSV/RST",
    placeholder="Path to a picked frequency/phase_velocity CSV or WaveEq RST",
    layout=W.Layout(width="min(720px, 100%)"),
    style={"description_width": "110px"},
)
curve_csv_browse_btn = W.Button(description="Browse curve", icon="folder-open", layout=W.Layout(width="145px", height="36px"))
curve_csv_import_btn = W.Button(description="Load CSV/RST", icon="upload", layout=W.Layout(width="155px", height="36px"))
curve_csv_min_hz = W.FloatText(value=0.0, description="From (Hz)", layout=W.Layout(width="160px"), style={"description_width": "65px"})
curve_csv_max_hz = W.FloatText(value=200.0, description="To (Hz)", layout=W.Layout(width="160px"), style={"description_width": "50px"})
curve_csv_filter_btn = W.Button(description="Filter editor by range", icon="filter", layout=W.Layout(width="185px", height="36px"))
curve_keep_min_hz = W.FloatText(value=0.0, description="Keep from (Hz)", layout=W.Layout(width="180px"), style={"description_width": "95px"})
curve_keep_max_hz = W.FloatText(value=200.0, description="Keep to (Hz)", layout=W.Layout(width="170px"), style={"description_width": "75px"})
curve_keep_range_btn = W.Button(description="Cut curve ends", icon="cut", layout=W.Layout(width="160px", height="36px"))

def browse_curve_csv(_):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Choose a picked dispersion curve",
            filetypes=[("Curve files", "*.csv *.rst"), ("CSV files", "*.csv"), ("WaveEq RST files", "*.rst"), ("All files", "*.*")],
        )
        root.destroy()
        if selected:
            curve_csv_path.value = selected
    except Exception as exc:
        set_status(f"CSV file dialog could not open: {exc}. Paste the full path into the field.", False)

def import_curve_csv(_):
    try:
        curve_file = Path(curve_csv_path.value.strip().strip('"')).expanduser()
        if curve_file.suffix.lower() == ".rst":
            data = read_rst(curve_file)
            source, warnings, import_kind = str(curve_file.resolve()), [], "WaveEq RST"
        else:
            data, source, warnings = read_dispersion_csv(curve_file)
            import_kind = "CSV"
        STATE["curve_csv_preview"] = data
        STATE["curve_csv_preview_source"] = source
        curve_csv_min_hz.value = float(np.min(data["frequency"]))
        curve_csv_max_hz.value = float(np.max(data["frequency"]))
        _show_curve_csv_rows(data)
        set_status(
            f"Loaded {len(data['frequency'])} picks from {import_kind} into the editable table. "
            "They are not yet applied; inspect and isolate one dispersion mode before inversion. "
            + ("CSV warning: " + " ".join(warnings) if warnings else "")
        )
        log(f"Dispersion curve {import_kind} loaded for review: {source}; points={len(data['frequency'])}; warnings={warnings}.")
    except Exception as exc:
        set_status(f"Curve CSV import failed: {exc}", False)
        log(traceback.format_exc())

def _show_curve_csv_rows(data):
    lines = ["# Imported picks: inspect mode branches; remove unwanted points before applying."]
    if "low" in data:
        for f, c, lo, hi in zip(data["frequency"], data["velocity"], data["low"], data["up"]):
            lines.append(f"{f:.8f}, {c:.8f}, {lo:.8f}, {hi:.8f}")
    else:
        for f, c in zip(data["frequency"], data["velocity"]):
            lines.append(f"{f:.8f}, {c:.8f}")
    curve_editor.value = "\n".join(lines)

def filter_curve_csv_range(_):
    try:
        data = STATE.get("curve_csv_preview")
        if data is None:
            raise RuntimeError("Load a curve CSV first.")
        fmin = get_float(curve_csv_min_hz, "CSV frequency minimum")
        fmax = get_float(curve_csv_max_hz, "CSV frequency maximum")
        if fmin < 0 or fmax <= fmin:
            raise ValueError("Enter a valid positive frequency interval with maximum greater than minimum.")
        keep = (data["frequency"] >= fmin) & (data["frequency"] <= fmax)
        if np.count_nonzero(keep) < 2:
            raise ValueError("Fewer than two imported points fall within this frequency interval.")
        selected = {name: values[keep] for name, values in data.items()}
        _show_curve_csv_rows(selected)
        set_status(
            f"Showing {int(np.count_nonzero(keep))} of {len(data['frequency'])} CSV points in the editable table. "
            "This only filters the preview; inspect modes/duplicates and apply manually."
        )
        log(f"CSV preview frequency filter: {fmin:g}–{fmax:g} Hz; points={int(np.count_nonzero(keep))}.")
    except Exception as exc:
        set_status(f"CSV frequency filter failed: {exc}", False)
        log(traceback.format_exc())

curve_csv_browse_btn.on_click(browse_curve_csv)
curve_csv_import_btn.on_click(import_curve_csv)
curve_csv_filter_btn.on_click(filter_curve_csv_range)

def keep_current_curve_range(_=None):
    try:
        data = get_curve_data()
        fmin = get_float(curve_keep_min_hz, "Curve minimum frequency")
        fmax = get_float(curve_keep_max_hz, "Curve maximum frequency")
        if fmin < 0 or fmax <= fmin:
            raise ValueError("Enter a valid frequency interval.")
        keep = (data["frequency"] >= fmin) & (data["frequency"] <= fmax)
        if np.count_nonzero(keep) < 2:
            raise ValueError("At least two picks must remain after cutting the curve ends.")
        _store_curve_arrays(*(data[k][keep] for k in ("frequency", "velocity", "low", "up")))
        refresh_curve_editor()
        sync_selected_batch_curve()
        show_picked_curve(None)
        set_status(f"Kept {int(keep.sum())} of {len(keep)} curve picks from {fmin:g} to {fmax:g} Hz. Review then save/export.")
    except Exception as exc:
        set_status(f"Curve end cut failed: {exc}", False)

curve_keep_range_btn.on_click(keep_current_curve_range)

def _store_curve_arrays(freq, vel, low=None, up=None):
    freq = np.asarray(freq, dtype=float).ravel()
    vel = np.asarray(vel, dtype=float).ravel()
    good = np.isfinite(freq) & np.isfinite(vel) & (freq > 0) & (vel > 0)
    freq, vel = freq[good], vel[good]
    if len(freq) < 2:
        raise RuntimeError("The curve must contain at least two valid points.")
    if low is None or up is None:
        tol = get_float(uncertainty_pct, "Curve tolerance") if "uncertainty_pct" in globals() else 5.0
        low = vel * (1.0 - tol / 100.0)
        up = vel * (1.0 + tol / 100.0)
    else:
        low = np.asarray(low, dtype=float).ravel()[good]
        up = np.asarray(up, dtype=float).ravel()[good]
    order = np.argsort(freq)
    freq, vel, low, up = freq[order], vel[order], low[order], up[order]
    if len(np.unique(np.round(freq, decimals=6))) != len(freq):
        raise ValueError("Frequency values repeat within 0.000001 Hz. Remove unwanted duplicate/mode picks before applying the curve.")
    if np.any(low <= 0) or np.any(up <= low) or np.any(vel < low) or np.any(vel > up):
        raise ValueError("Each point must satisfy 0 < lower bound ≤ velocity ≤ upper bound.")
    STATE["curve_data"] = {"frequency": freq, "velocity": vel, "low": low, "up": up}
    STATE["curve_csv_preview"] = None
    STATE["curve_csv_preview_source"] = None
    STATE["bounded_fit"] = None
    STATE["final_profile_method"] = None
    STATE["initial_model"] = None
    STATE["invert"] = None
    STATE["median_profile"] = None
    STATE["final_profile"] = None


def refresh_curve_editor():
    data = STATE.get("curve_data")
    if data is None:
        return
    lines = ["# frequency_Hz, phase_velocity_m_s, lower_m_s, upper_m_s"]
    for f, c, lo, hi in zip(data["frequency"], data["velocity"], data["low"], data["up"]):
        lines.append(f"{f:.6f}, {c:.6f}, {lo:.6f}, {hi:.6f}")
    curve_editor.value = "\n".join(lines)


def open_picker(_):
    try:
        if STATE["element_dc"] is None:
            raise RuntimeError("Compute the dispersion image first.")
        STATE["element_dc"].pick_dc(
            f_min=get_float(f_min, "Minimum frequency"),
            f_max=get_float(f_max, "Maximum frequency"),
        )
        # MASWavesPy's native picker stores the picked curve in ElementDC.
        picked = STATE["element_dc"].return_to_dict()
        STATE["picked"] = picked
        if picked.get("f0") is None or picked.get("c0") is None:
            raise RuntimeError("No picks were returned. Save a curve in the picker and close it.")
        _store_curve_arrays(picked["f0"], picked["c0"])
        STATE["curve_input_source"] = "MASWavesPy picker"
        refresh_curve_editor()
        sync_selected_batch_curve()
        set_status("Picks imported. Review/edit the curve table before moving to Initial Model.")
        log(f"Picked curve returned: {len(STATE['curve_data']['frequency'])} points.")
    except Exception as exc:
        set_status(f"Curve picking failed: {exc}", False)
        log(traceback.format_exc())


def apply_curve_edits(_):
    try:
        rows = []
        for line_no, line in enumerate(curve_editor.value.splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#") or line.lower().startswith("frequency"):
                continue
            parts = [p.strip() for p in line.replace(";", ",").split(",")]
            if len(parts) not in (2, 4):
                raise ValueError(f"Line {line_no}: use 2 or 4 comma-separated columns.")
            try:
                vals = [float(x) for x in parts]
            except Exception as exc:
                raise ValueError(f"Line {line_no}: all entries must be numeric.") from exc
            if len(vals) == 2:
                f, c = vals
                tol = get_float(uncertainty_pct, "Curve tolerance")
                vals = [f, c, c * (1.0 - tol / 100.0), c * (1.0 + tol / 100.0)]
            rows.append(vals)
        if len(rows) < 2:
            raise ValueError("Keep at least two curve points.")
        arr = np.asarray(rows, dtype=float)
        imported_source = STATE.get("curve_csv_preview_source")
        prior_source = STATE.get("curve_input_source")
        _store_curve_arrays(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])
        if imported_source:
            STATE["curve_input_source"] = imported_source
        else:
            STATE["curve_input_source"] = prior_source or "Manual curve editor"
        refresh_curve_editor()
        sync_selected_batch_curve()
        set_status(f"Edited dispersion curve accepted: {len(arr)} points. Previous inversion/model cleared.")
        log(f"Curve edits applied: {len(arr)} points.")
    except Exception as exc:
        set_status(f"Curve edit failed: {exc}", False)
        log(traceback.format_exc())

apply_curve_edits_btn.on_click(apply_curve_edits)


def get_curve_data():
    data = STATE.get("curve_data")
    if data is not None:
        return data
    if STATE["element_dc"] is None:
        raise RuntimeError("Compute dispersion, pick the curve, and apply it first.")
    picked = STATE["element_dc"].return_to_dict()
    if not isinstance(picked, dict) or picked.get("f0") is None or picked.get("c0") is None:
        raise RuntimeError("No valid picked curve is stored in ElementDC.")
    _store_curve_arrays(picked["f0"], picked["c0"])
    refresh_curve_editor()
    return STATE["curve_data"]


def get_picked_arrays():
    data = get_curve_data()
    return data["frequency"].copy(), data["velocity"].copy()

def show_picked_curve(_):
    try:
        data = get_curve_data()
        freq, vel = data["frequency"], data["velocity"]
        clear_plot()
        with plot_out:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.fill_between(freq, data["low"], data["up"], alpha=0.18, label="Curve bounds")
            ax.plot(freq, vel, "o-", markersize=4, linewidth=1.2, label="Edited/picked curve")
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Rayleigh phase velocity (m/s)")
            ax.set_title("Phase velocity curve (1D)")
            ax.grid(True, alpha=0.3)
            ax.legend(frameon=False)
            plt.tight_layout()
            plt.show()
        set_status(f"Phase velocity curve (1D) displayed: {len(freq)} points.")
    except Exception as exc:
        set_status(f"Cannot display curve: {exc}", False)
        log(traceback.format_exc())

def export_curve(_):
    try:
        data = get_curve_data()
        freq, vel = data["frequency"], data["velocity"]
        if export_path.value.strip():
            destination = Path(export_path.value.strip().strip('"'))
        else:
            destination = _avoid_overwrite(_default_export_path("_dispersion_curve.csv"))

        destination.parent.mkdir(parents=True, exist_ok=True)
        table = pd.DataFrame({
            "frequency_Hz": freq,
            "phase_velocity_m_s": vel,
            "lower_m_s": data["low"],
            "upper_m_s": data["up"],
            "wavelength_m": vel / freq,
        })
        table.to_csv(destination, index=False)
        set_status(f"Exported {len(table)} curve points to {destination}")
        log(f"CSV saved: {destination}")
    except Exception as exc:
        set_status(f"CSV export failed: {exc}", False)
        log(traceback.format_exc())

picker_btn.on_click(open_picker)
show_curve_btn.on_click(show_picked_curve)
export_btn.on_click(export_curve)
def export_curve_rst(_=None):
    try:
        data = get_curve_data()
        destination = (Path(rst_export_path.value.strip().strip('"')).expanduser()
                      if rst_export_path.value.strip()
                      else _avoid_overwrite(_default_export_path("_dispersion_curve.rst")))
        write_rst(destination, data["frequency"], data["velocity"])
        rst_export_path.value = str(destination)
        set_status(f"Exported {len(data['frequency'])} picks to WaveEq RST: {destination}")
        log(f"WaveEq RST saved: {destination}")
    except Exception as exc:
        set_status(f"WaveEq RST export failed: {exc}", False)
        log(traceback.format_exc())

rst_export_btn.on_click(export_curve_rst)



# ---------------------------------------------------------------------------
# MASWavesPy 1D inversion
# ---------------------------------------------------------------------------

from maswavespy import inversion as masw_inversion

uncertainty_pct = W.FloatText(
    value=5.0, description="Curve tolerance (%)", style={"description_width": "135px"}
)
model_h = W.Text(
    value="", description="Layer h (m)", placeholder="e.g. 2, 4, 6",
    style={"description_width": "135px"}, layout=W.Layout(width="100%")
)
model_vs = W.Text(
    value="", description="Initial Vs (m/s)", placeholder="n+1 values; e.g. 180, 260, 400, 600",
    style={"description_width": "135px"}, layout=W.Layout(width="100%")
)
model_vp = W.Text(
    value="", description="Initial Vp (m/s)", placeholder="n+1 values",
    style={"description_width": "135px"}, layout=W.Layout(width="100%")
)
model_rho = W.Text(
    value="", description="Density (kg/m³)", placeholder="n+1 values",
    style={"description_width": "135px"}, layout=W.Layout(width="100%")
)
model_n_unsat = W.IntText(
    value=0, description="Unsaturated layers", style={"description_width": "135px"}
)
model_nu = W.FloatText(
    value=0.35, description="Poisson ratio", style={"description_width": "135px"}
)
model_alpha_sat = W.FloatText(
    value=1500.0, description="Vp saturated (m/s)", style={"description_width": "135px"}
)
model_reversals = W.IntText(
    value=0, description="Allowed reversals", style={"description_width": "135px"}
)
inv_cmin = W.FloatText(value=50.0, description="c test min", style={"description_width": "100px"})
inv_cmax = W.FloatText(value=1000.0, description="c test max", style={"description_width": "100px"})
inv_cstep = W.FloatText(value=1.0, description="c test step", style={"description_width": "100px"})
inv_delta = W.FloatText(value=3.0, description="delta c", style={"description_width": "100px"})
inv_depth = W.FloatText(value=15.0, description="Plot depth (m)", style={"description_width": "115px"})
inv_runs = W.IntText(value=5, description="MC runs", style={"description_width": "100px"})
inv_bs = W.IntText(value=5, description="bs", style={"description_width": "100px"})
inv_bh = W.IntText(value=10, description="bh", style={"description_width": "100px"})
inv_nmax = W.IntText(value=1000, description="N max", style={"description_width": "100px"})

preview_initial_btn = W.Button(
    description="Forward model: initial Vs + theoretical curve",
    icon="eye",
    layout=W.Layout(width="310px", height="36px"),
)
run_inversion_btn = W.Button(
    description="Run Monte Carlo inversion",
    icon="play",
    button_style="primary",
    layout=W.Layout(width="230px", height="38px"),
)
median_btn = W.Button(
    description="Plot Vs–depth relation",
    icon="line-chart",
    layout=W.Layout(width="205px", height="36px"),
)
save_inversion_btn = W.Button(
    description="Save inversion project",
    icon="save",
    layout=W.Layout(width="205px", height="36px"),
)

# ---------------------------------------------------------------------------
# Initial model wizard and editable layer table
# ---------------------------------------------------------------------------

initial_depth = W.FloatText(value=15.0, description="Model depth (m)", style={"description_width": "120px"})
initial_layers = W.IntText(value=10, description="Finite layers", style={"description_width": "120px"})
initial_method = W.Dropdown(
    options=[
        ("Depth conversion: λ/3, Vs ≈ 1.1c", "depth"),
        ("Linear Vs with depth", "linear"),
        ("Homogeneous Vs", "homogeneous"),
    ],
    value="depth",
    description="Model type",
    style={"description_width": "120px"},
    layout=W.Layout(width="420px"),
)
initial_vs_factor = W.FloatText(value=1.1, description="Vs / phase velocity", style={"description_width": "145px"})
initial_rho_default = W.FloatText(value=1800.0, description="Starter density (kg/m³)", style={"description_width": "145px"})
generate_initial_btn = W.Button(
    description="Generate Initial Model",
    icon="cogs",
    button_style="primary",
    layout=W.Layout(width="215px", height="38px"),
)
show_initial_profile_btn = W.Button(
    description="Show Initial Vs–Depth",
    icon="line-chart",
    layout=W.Layout(width="190px", height="36px"),
)
save_initial_btn = W.Button(
    description="Export Initial Model CSV",
    icon="save",
    layout=W.Layout(width="205px", height="36px"),
)
layer_editor = W.VBox([], layout=W.Layout(max_height="430px", overflow_y="auto", border="1px solid #35475c", padding="8px"))
layer_editor_note = W.HTML("No Initial Model generated yet.")


def _format_num(v):
    return f"{float(v):.3f}".rstrip("0").rstrip(".")


def _draw_step_profile(beta, h, title):
    beta = np.asarray(beta, dtype=float)
    h = np.asarray(h, dtype=float)
    if len(beta) != len(h) + 1:
        raise ValueError("Vs array must have one more value than the finite-layer thickness array.")
    z_edges = np.r_[0.0, np.cumsum(h)]
    # Keep a visible interval below the last finite interface for the half-space.
    finite_bottom = float(z_edges[-1])
    max_depth = max(float(inv_depth.value), finite_bottom) + max(1.0, 0.08 * finite_bottom)
    xx = [float(beta[0]), float(beta[0])]
    yy = [0.0, float(z_edges[1])]
    for i in range(1, len(beta)):
        top = float(z_edges[i])
        bottom = float(z_edges[i+1]) if i < len(h) else max_depth
        xx.extend([float(beta[i]), float(beta[i])])
        yy.extend([top, bottom])

    clear_plot()
    with plot_out:
        fig, ax = plt.subplots(figsize=(7.5, 7))
        ax.plot(xx, yy, linewidth=2.3, marker="o", markersize=3)
        ax.set_title(title)
        ax.set_xlabel("Shear wave velocity, Vs (m/s)")
        ax.set_ylabel("Depth (m)")
        ax.set_ylim(max_depth, 0)
        ax.grid(True, linestyle=":", alpha=0.55)
        fig.tight_layout()
        plt.show()


def build_layer_editor(h, beta, alpha, rho):
    rows = []
    header_row = W.HBox([
        W.HTML("<b style='width:70px;display:inline-block'>Layer</b>"),
        W.HTML("<b style='width:112px;display:inline-block'>h (m)</b>"),
        W.HTML("<b style='width:112px;display:inline-block'>Vs (m/s)</b>"),
        W.HTML("<b style='width:112px;display:inline-block'>Vp (m/s)</b>"),
        W.HTML("<b style='width:135px;display:inline-block'>ρ (kg/m³)</b>"),
    ])
    STATE["layer_rows"] = []
    for i in range(len(beta)):
        is_half = (i == len(beta)-1)
        h_widget = W.FloatText(
            value=0.0 if is_half else float(h[i]),
            description="",
            disabled=is_half,
            layout=W.Layout(width="112px"),
        )
        vs_widget = W.FloatText(value=float(beta[i]), description="", layout=W.Layout(width="112px"))
        vp_widget = W.FloatText(value=float(alpha[i]), description="", layout=W.Layout(width="112px"))
        rho_widget = W.FloatText(value=float(rho[i]), description="", layout=W.Layout(width="135px"))
        label = W.HTML(
            f"<span style='width:70px;display:inline-block;font-weight:600'>"
            f"{'Half-space' if is_half else f'Layer {i+1}'}</span>"
        )
        rows.append(W.HBox([label, h_widget, vs_widget, vp_widget, rho_widget]))
        STATE["layer_rows"].append({"h": h_widget, "vs": vs_widget, "vp": vp_widget, "rho": rho_widget})
    layer_editor.children = [header_row] + rows


def generate_initial_model(_):
    try:
        data = get_curve_data()
        f = np.asarray(data["frequency"], dtype=float)
        c = np.asarray(data["velocity"], dtype=float)
        depth = get_float(initial_depth, "Initial model depth")
        n = int(initial_layers.value)
        factor = get_float(initial_vs_factor, "Vs/phase-velocity factor")
        rho0 = get_float(initial_rho_default, "Starter density")
        if depth <= 0 or n < 1 or n > 40:
            raise ValueError("Model depth must be positive and layer count must be between 1 and 40.")
        if factor <= 0 or rho0 <= 0:
            raise ValueError("Vs factor and starter density must be positive.")

        h = np.full(n, depth / n, dtype=float)
        z_mid = np.cumsum(h) - h / 2.0
        if initial_method.value == "depth":
            wavelength = c / f
            z_app = wavelength / 3.0
            vs_app = factor * c
            # Consolidate repeated apparent depths before interpolation.
            unique_z, inverse = np.unique(z_app, return_inverse=True)
            unique_vs = np.array([np.mean(vs_app[inverse == j]) for j in range(len(unique_z))])
            if len(unique_z) < 2:
                raise ValueError("Not enough distinct wavelengths to generate a depth-conversion model.")
            beta_finite = np.interp(z_mid, unique_z, unique_vs, left=unique_vs[0], right=unique_vs[-1])
            beta_half = float(unique_vs[-1])
            if depth > float(np.max(z_app)):
                coverage_note = (
                    f"Model depth ({depth:g} m) exceeds maximum λ/3 apparent depth "
                    f"({np.max(z_app):.2f} m); the deepest Vs value is extrapolated as a constant."
                )
            else:
                coverage_note = f"Maximum apparent λ/3 depth from this curve: {np.max(z_app):.2f} m."
        elif initial_method.value == "linear":
            vmin, vmax = float(np.min(c * factor)), float(np.max(c * factor))
            beta_finite = np.linspace(vmin, vmax, n)
            beta_half = vmax
            coverage_note = "Linear initial model is a user-selected starting parameterization."
        else:
            vconst = float(np.median(c * factor))
            beta_finite = np.full(n, vconst)
            beta_half = vconst
            coverage_note = "Homogeneous initial model is a user-selected starting parameterization."

        beta = np.r_[beta_finite, beta_half]
        # P-wave starting values follow the current unsaturated/saturated settings.
        n_unsat = int(model_n_unsat.value)
        if n_unsat < 0 or n_unsat > n + 1:
            raise ValueError(f"Unsaturated layers must be between 0 and {n+1}.")
        nu = get_float(model_nu, "Poisson ratio")
        if not (0 < nu < 0.5):
            raise ValueError("Poisson ratio must be between 0 and 0.5.")
        vp = np.full(n + 1, get_float(model_alpha_sat, "Saturated Vp"), dtype=float)
        if n_unsat > 0:
            vp[:n_unsat] = np.sqrt((2.0 * (1.0 - nu)) / (1.0 - 2.0 * nu)) * beta[:n_unsat]
        rho = np.full(n + 1, rho0, dtype=float)

        build_layer_editor(h, beta, vp, rho)
        inv_depth.value = depth
        STATE["initial_model"] = {"h": h.copy(), "beta": beta.copy(), "alpha": vp.copy(), "rho": rho.copy()}
        layer_editor_note.value = (
            "<span style='color:#d7c28a'>" + html.escape(coverage_note) + "</span>"
            "<br><span style='color:#9fb2c8;font-size:12px'>"
            "Vp and density are starting assumptions, not values extracted from the Rayleigh curve. "
            "Review/edit every row using site information before Forward Model / Inversion.</span>"
        )
        _draw_step_profile(beta, h, "Initial Shear-Wave Velocity Model")
        set_status(f"Initial model generated: {n} finite layers + half-space. Review/edit the layer table.")
        log(f"Initial model generated with method={initial_method.value}, depth={depth:g} m, finite layers={n}.")
    except Exception as exc:
        set_status(f"Initial model generation failed: {exc}", False)
        log(traceback.format_exc())


def show_initial_vs_depth(_):
    try:
        h, beta, alpha, rho = collect_layer_table()
        _draw_step_profile(beta, h, "Relation of Shear Wave Velocity Variations with Depth — Initial Model")
        set_status("Editable initial Vs-depth model displayed.")
    except Exception as exc:
        set_status(f"Initial model display failed: {exc}", False)
        log(traceback.format_exc())


def export_initial_model(_):
    try:
        h, beta, alpha, rho = collect_layer_table()
        depths = np.r_[np.cumsum(h), np.nan]
        table = pd.DataFrame({
            "layer": list(range(1, len(beta)+1)),
            "layer_bottom_depth_m": depths,
            "thickness_m": np.r_[h, np.nan],
            "Vs_m_s": beta,
            "Vp_m_s": alpha,
            "density_kg_m3": rho,
            "is_halfspace": [False]*len(h) + [True],
        })
        destination = _avoid_overwrite(_default_export_path("_initial_model.csv"))
        table.to_csv(destination, index=False)
        set_status(f"Initial model exported: {destination}")
    except Exception as exc:
        set_status(f"Initial model export failed: {exc}", False)
        log(traceback.format_exc())


generate_initial_btn.on_click(generate_initial_model)
show_initial_profile_btn.on_click(show_initial_vs_depth)
save_initial_btn.on_click(export_initial_model)


def parse_number_list(widget, label):
    raw = widget.value.strip()
    if not raw:
        raise ValueError(f"Enter {label}.")
    try:
        arr = np.array([float(item.strip()) for item in raw.split(",") if item.strip()], dtype=float)
    except Exception as exc:
        raise ValueError(f"{label} must be comma-separated numbers.") from exc
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains no valid finite values.")
    return arr

def collect_layer_table():
    if not STATE.get("layer_rows"):
        raise RuntimeError("Generate the Initial Model first.")
    finite_rows = STATE["layer_rows"][:-1]
    half_row = STATE["layer_rows"][-1]
    h = np.array([float(r["h"].value) for r in finite_rows], dtype=float)
    beta = np.array([float(r["vs"].value) for r in STATE["layer_rows"]], dtype=float)
    alpha = np.array([float(r["vp"].value) for r in STATE["layer_rows"]], dtype=float)
    rho = np.array([float(r["rho"].value) for r in STATE["layer_rows"]], dtype=float)

    n = len(h)
    if n < 1 or np.any(~np.isfinite(h)) or np.any(h <= 0):
        raise ValueError("Every finite layer needs a positive thickness.")
    if len(beta) != n + 1 or len(alpha) != n + 1 or len(rho) != n + 1:
        raise ValueError("The model needs n finite layers plus one half-space row.")
    if np.any(~np.isfinite(beta)) or np.any(beta <= 0):
        raise ValueError("All Vs values (including half-space) must be positive.")
    if np.any(~np.isfinite(alpha)) or np.any(alpha <= 0):
        raise ValueError("All Vp values (including half-space) must be positive.")
    if np.any(~np.isfinite(rho)) or np.any(rho <= 0):
        raise ValueError("All density values (including half-space) must be positive.")

    model_h.value = ", ".join(f"{v:.6g}" for v in h)
    model_vs.value = ", ".join(f"{v:.6g}" for v in beta)
    model_vp.value = ", ".join(f"{v:.6g}" for v in alpha)
    model_rho.value = ", ".join(f"{v:.6g}" for v in rho)
    return h, beta, alpha, rho


def prepare_inversion():
    data = get_curve_data()
    freq = data["frequency"]
    vel = data["velocity"]
    low = data["low"]
    up = data["up"]

    # MASWavesPy InvertDC uses wavelength as its independent variable.
    wavelength = vel / freq
    order = np.argsort(wavelength)
    wavelength = wavelength[order]
    c_obs = vel[order]
    c_low = low[order]
    c_up = up[order]

    h, beta, alpha, rho = collect_layer_table()
    n = len(h)

    n_unsat = int(model_n_unsat.value)
    if n_unsat < 0 or n_unsat > n + 1:
        raise ValueError(f"Unsaturated layers must be between 0 and {n+1}.")
    reversals = int(model_reversals.value)
    if reversals < 0 or reversals > n:
        raise ValueError(f"Allowed reversals must be between 0 and {n}.")

    nu = get_float(model_nu, "Poisson ratio")
    if not (0.0 < nu < 0.5):
        raise ValueError("Poisson ratio must be between 0 and 0.5.")

    c_test = {
        "min": get_float(inv_cmin, "Inversion c min"),
        "max": get_float(inv_cmax, "Inversion c max"),
        "step": get_float(inv_cstep, "Inversion c step"),
        "delta_c": get_float(inv_delta, "delta c"),
    }
    if c_test["min"] <= 0 or c_test["max"] <= c_test["min"] or c_test["step"] <= 0 or c_test["delta_c"] <= 0:
        raise ValueError("Invalid inversion phase-velocity search range.")

    requested_depth = get_float(inv_depth, "Plot depth")
    if requested_depth <= 0:
        raise ValueError("Plot depth must be positive.")
    # The requested depth defines the bottom of the finite-layer model.
    # Add a small plotting interval below it so the half-space is visible.
    finite_model_depth = float(np.sum(h))
    max_depth = max(
        requested_depth,
        finite_model_depth + max(1.0, 0.08 * finite_model_depth),
    )

    initial = {
        "n": n,
        "n_unsat": n_unsat,
        "alpha": alpha,
        "nu_unsat": nu,
        "alpha_sat": get_float(model_alpha_sat, "Saturated Vp"),
        "beta": beta,
        "rho": rho,
        "h": h,
        "reversals": reversals,
    }

    c_test = avoid_fdma_singular_velocity_grid(c_test, initial)
    if c_test["fdma_grid_offset_fraction"]:
        log(
            "FDMA numerical guard shifted the trial-velocity grid minimum from "
            f"{c_test['requested_min']:.10g} to {c_test['min']:.10g} m/s "
            f"({c_test['fdma_grid_offset_fraction']:.3g} of one step) to avoid "
            "an exact layer Vp/Vs singularity."
        )

    inv = masw_inversion.InvertDC(
        site.value.strip() or "Site",
        profile.value.strip() or "Profile",
        c_obs,
        c_low,
        c_up,
        wavelength,
        metadata={
            "source_file": str(STATE["file"]) if STATE["file"] else None,
            "curve_points": int(len(freq)),
            "curve_bounds_source": "editable user curve table",
        },
    )
    STATE["invert"] = inv
    STATE["inversion_initial"] = initial
    STATE["inversion_c_test"] = c_test
    STATE["inversion_max_depth"] = max_depth
    return inv, initial, c_test, max_depth

def preview_initial_model(_):
    try:
        inv, initial, c_test, max_depth = prepare_inversion()
        clear_plot()
        with plot_out:
            inv.view_initial(initial, max_depth, c_test)
            plt.show()
        set_status(
            "Initial model forward response calculated. Check the theoretical "
            "dispersion curve and initial Vs profile before running inversion."
        )
    except Exception as exc:
        set_status(f"Initial model preview failed: {exc}", False)
        log(traceback.format_exc())

def run_monte_carlo(_):
    try:
        inv, initial, c_test, max_depth = prepare_inversion()
        settings = {
            "run": int(inv_runs.value),
            "bs": int(inv_bs.value),
            "bh": int(inv_bh.value),
            "N_max": int(inv_nmax.value),
        }
        if settings["run"] < 1 or settings["bs"] < 1 or settings["bh"] < 1 or settings["N_max"] < 1:
            raise ValueError("MC runs, bs, bh and N max must all be positive integers.")

        set_status(
            "Monte Carlo inversion is running. The Jupyter control may be busy "
            "until MASWavesPy completes the calculation."
        )
        with plot_out:
            plot_out.clear_output(wait=True)
            print("Running MASWavesPy InvertDC.mc_inversion ...")
            inv.mc_inversion(c_test, initial, settings)
            print("Monte Carlo search completed.")

            # Important MASWavesPy post-processing step:
            # mc_inversion fills `profiles`; median_profile(dataset='selected')
            # requires `within_boundaries` to populate `selected` first.
            inv.within_boundaries(runs="all")
            selected_beta = inv.selected.get("beta")
            accepted_count = 0 if selected_beta is None else len(selected_beta)
            print(f"Accepted models inside the picked-curve bounds: {accepted_count}")

            inv.plot_sampled(
                max_depth,
                runs="all",
                figwidth=16,
                figheight=12,
                col_map="viridis",
                colorbar=True,
                DC_yaxis="linear",
                return_axes=False,
                show_exp_dc=True,
            )
            plt.show()

        STATE["invert"] = inv
        selected_beta = inv.selected.get("beta")
        accepted_count = 0 if selected_beta is None else len(selected_beta)
        if accepted_count:
            set_status(
                f"Monte Carlo inversion completed: {accepted_count} accepted models. "
                "You can now plot the Vs–depth relation."
            )
        else:
            set_status(
                "Inversion completed, but no sampled model fell completely inside "
                "the picked-curve uncertainty bounds. The median accepted Vs profile "
                "cannot be calculated yet. Review the curve bounds/model/search settings.",
                False,
            )
        log(f"Inversion settings: {settings}")
    except Exception as exc:
        set_status(f"Inversion failed: {exc}", False)
        log(traceback.format_exc())

final_vs_editor = W.Text(
    value="", description="Final Vs (m/s)",
    placeholder="n+1 values, including half-space",
    layout=W.Layout(width="100%"), style={"description_width": "120px"}
)
final_depth_editor = W.Text(
    value="", description="Interface depths (m)",
    placeholder="n increasing depth values",
    layout=W.Layout(width="100%"), style={"description_width": "120px"}
)

fit_bounds_editor = W.Textarea(
    value="", description="Fit bounds", placeholder="layer,vs_min,vs_max,h_min,h_max",
    layout=W.Layout(width="100%", height="140px"), style={"description_width": "100px"},
)
fit_build_bounds_btn = W.Button(description="Build editable bounds", icon="table", layout=W.Layout(width="180px"))
fit_vp_policy = W.Dropdown(options=[("Fixed layer Vp", "fixed"), ("Scale with Vs / keep Vp:Vs", "ratio")],
                           value="fixed", description="Vp policy", style={"description_width": "90px"})
fit_loss = W.Dropdown(options=[("Huber", "huber"), ("Squared", "squared")], value="huber",
                      description="Loss", style={"description_width": "55px"})
fit_iterations = W.IntText(value=35, description="Iterations", style={"description_width": "75px"})
fit_population = W.IntText(value=6, description="Population", style={"description_width": "75px"})
fit_starts = W.IntText(value=3, description="Starts", style={"description_width": "55px"})
fit_seed = W.IntText(value=123, description="Seed", style={"description_width": "50px"})
fit_grid_step = W.FloatText(value=2.0, description="Grid step (m/s)", style={"description_width": "110px"})
fit_run_btn = W.Button(description="Run bounded fit", icon="play", button_style="primary", layout=W.Layout(width="165px"))
fit_use_btn = W.Button(description="Use fit as final", icon="check", button_style="success", layout=W.Layout(width="165px"))
fit_export_btn = W.Button(description="Export fit diagnostics", icon="save", layout=W.Layout(width="190px"))
fit_export_path = W.Text(value="", description="Fit output base", placeholder="Optional path without extension",
                         layout=W.Layout(width="min(720px, 100%)"), style={"description_width": "115px"})

def _curve_fit_signature(data):
    digest = hashlib.sha256()
    for key in ("frequency", "velocity", "low", "up"):
        values = np.ascontiguousarray(data[key], dtype="<f8")
        digest.update(key.encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()

def build_fit_bounds(_=None):
    try:
        h, beta, alpha, rho = collect_layer_table()
        rows = ["layer,vs_min,vs_max,h_min,h_max"]
        for i, vs in enumerate(beta):
            if i < len(h):
                rows.append(f"{i+1},{vs*.7:.6g},{vs*1.3:.6g},{h[i]*.5:.6g},{h[i]*1.5:.6g}")
            else:
                rows.append(f"{i+1},{vs*.7:.6g},{vs*1.3:.6g},,")
        fit_bounds_editor.value = "\n".join(rows)
        set_status("Editable fit bounds built from the initial model. Review every bound before fitting.")
    except Exception as exc:
        set_status(f"Could not build fit bounds: {exc}", False)

def _read_fit_bounds(n):
    lines = fit_bounds_editor.value.splitlines()
    for index, line in enumerate(lines):
        if line.strip():
            if line.lstrip().startswith("#"):
                lines[index] = line.lstrip()[1:].lstrip()
            break
    frame = pd.read_csv(io.StringIO("\n".join(lines)), comment="#")
    required = ["layer", "vs_min", "vs_max", "h_min", "h_max"]
    if any(col not in frame for col in required) or len(frame) != n + 1:
        raise ValueError(f"Fit bounds need {n+1} layer rows and columns {', '.join(required)}.")
    if list(pd.to_numeric(frame["layer"], errors="coerce")) != list(range(1, n + 2)):
        raise ValueError("Fit-bound layer numbers must run from 1 through the half-space.")
    vs_bounds = frame[["vs_min", "vs_max"]].to_numpy(dtype=float)
    h_bounds = frame.iloc[:n][["h_min", "h_max"]].to_numpy(dtype=float)
    if not np.all(np.isfinite(vs_bounds)) or not np.all(np.isfinite(h_bounds)):
        raise ValueError("All Vs bounds and finite-layer thickness bounds must be numeric.")
    return vs_bounds, h_bounds

def _plot_bounded_fit(result, title="Bounded FDMA fit"):
    lam = np.asarray(result["wavelength_m"], dtype=float)
    order = np.argsort(lam)
    obs = np.asarray(result["observed_m_s"])[order]
    pred = np.asarray(result["predicted_m_s"])[order]
    lo = np.asarray(result["lower_m_s"])[order]
    hi = np.asarray(result["upper_m_s"])[order]
    beta = np.asarray(result["beta"], dtype=float)
    z = np.asarray(result["z"], dtype=float)
    bottom = max(float(z[-1]) * 1.35, float(z[-1]) + 1.0)
    clear_plot()
    with plot_out:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        axes[0].fill_between(lam[order], lo, hi, alpha=.2, label="User bounds")
        axes[0].plot(lam[order], obs, ".", label="Observed")
        axes[0].plot(lam[order], pred, "-", label="FDMA")
        axes[0].set(xlabel="Observed wavelength (m)", ylabel="Phase velocity (m/s)")
        axes[0].legend()
        axes[1].axhline(0, color="0.4", linewidth=1)
        axes[1].plot(lam[order], pred - obs, ".-")
        axes[1].set(xlabel="Observed wavelength (m)", ylabel="Residual (m/s)")
        axes[2].plot(np.repeat(beta, 2), np.r_[0, np.repeat(z, 2), bottom])
        axes[2].invert_yaxis()
        axes[2].set(xlabel="Vs (m/s)", ylabel="Depth (m)")
        for ax in axes:
            ax.grid(alpha=.25)
        fig.suptitle(title)
        fig.tight_layout()
        plt.show()

def run_bounded_fit(_=None):
    try:
        data = get_curve_data()
        h, beta, alpha, rho = collect_layer_table()
        vs_bounds, h_bounds = _read_fit_bounds(len(h))
        set_status("Running bounded FDMA fit. The notebook kernel may be busy until it finishes.")
        result = fit_bounded_profile(
            data["frequency"], data["velocity"], data["low"], data["up"],
            {"h": h, "beta": beta, "alpha": alpha, "rho": rho}, vs_bounds, h_bounds,
            vp_policy=fit_vp_policy.value, loss=fit_loss.value, seed=int(fit_seed.value),
            maxiter=int(fit_iterations.value), popsize=int(fit_population.value),
            grid_step=get_float(fit_grid_step, "FDMA grid step"), starts=int(fit_starts.value),
        )
        result["curve_signature"] = _curve_fit_signature(data)
        result["curve_source"] = STATE.get("curve_input_source")
        result["curve_scope"] = STATE.get("curve_scope")
        STATE["bounded_fit"] = result
        batch = STATE.get("batch")
        shot = STATE.get("batch_selected")
        if batch and STATE.get("curve_scope") == "shot" and shot in batch["records"]:
            batch["records"][shot]["bounded_fit"] = result
        _plot_bounded_fit(result)
        set_status(f"Bounded fit complete: curve RMSE {result['metrics']['rmse_m_s']:.2f} m/s. "
                   "Review residuals, bounds and model assumptions before selecting it as final.")
        log(f"Bounded fit: {result['metrics']}; optimizer={result['optimizer']}.")
    except Exception as exc:
        set_status(f"Bounded fit failed: {exc}", False)
        log(traceback.format_exc())

def use_bounded_fit(_=None):
    try:
        result = STATE.get("bounded_fit")
        if not result or result.get("curve_signature") != _curve_fit_signature(get_curve_data()):
            raise RuntimeError("Run a bounded fit for the current applied curve first.")
        STATE["final_profile"] = {"beta": list(result["beta"]), "z": list(result["z"])}
        STATE["final_profile_method"] = "bounded"
        final_vs_editor.value = ", ".join(f"{v:.4f}" for v in result["beta"])
        final_depth_editor.value = ", ".join(f"{v:.4f}" for v in result["z"])
        set_status("Bounded fit selected as the current final profile. Review it before adding it to a section.")
    except Exception as exc:
        set_status(f"Could not select bounded fit: {exc}", False)

def export_bounded_fit(_=None):
    try:
        result = STATE.get("bounded_fit")
        if not result:
            raise RuntimeError("Run a bounded fit first.")
        base_text = fit_export_path.value.strip().strip('"')
        base = Path(base_text).expanduser() if base_text else (STATE.get("project_path") or Path.cwd() / "masw-studio.maswproj")
        base.parent.mkdir(parents=True, exist_ok=True)
        report = _avoid_overwrite(base.with_name(base.stem + ".bounded-fit.json"))
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        curve_path = report.with_suffix(".csv")
        pd.DataFrame({k: result[k] for k in ("frequency_hz", "wavelength_m", "observed_m_s", "lower_m_s", "upper_m_s", "predicted_m_s", "residual_m_s")}).to_csv(curve_path, index=False)
        model_path = report.with_name(report.stem + "-model.csv")
        pd.DataFrame({"layer": np.arange(1, len(result["beta"]) + 1),
                      "thickness_m": np.r_[result["h"], np.nan], "interface_depth_m": np.r_[result["z"], np.nan],
                      "Vs_m_s": result["beta"], "Vp_m_s": result["alpha"], "density_kg_m3": result["rho"]}).to_csv(model_path, index=False)
        set_status(f"Fit diagnostics exported: {report}, {curve_path.name}, {model_path.name}")
    except Exception as exc:
        set_status(f"Fit export failed: {exc}", False)
        log(traceback.format_exc())

fit_build_bounds_btn.on_click(build_fit_bounds)
fit_run_btn.on_click(run_bounded_fit)
fit_use_btn.on_click(use_bounded_fit)
fit_export_btn.on_click(export_bounded_fit)
apply_final_model_btn = W.Button(
    description="Apply final-model edits + forward check",
    icon="check",
    button_style="success",
    layout=W.Layout(width="300px", height="36px"),
)
save_final_model_btn = W.Button(
    description="Export final Vs model CSV",
    icon="save",
    layout=W.Layout(width="200px", height="36px"),
)


def plot_median_profile(_):
    try:
        inv = STATE.get("invert")
        initial = STATE.get("inversion_initial")
        c_test = STATE.get("inversion_c_test")
        max_depth = STATE.get("inversion_max_depth")
        if inv is None or inv.profiles.get("beta") is None:
            raise RuntimeError("Run Monte Carlo inversion first.")
        selected_beta = inv.selected.get("beta")
        if selected_beta is None or len(selected_beta) == 0:
            raise RuntimeError(
                "No model was accepted within the selected curve bounds. "
                "Review the edited lower/upper curve bounds or search settings."
            )

        median = inv.median_profile(q=[10, 90], dataset="selected")
        STATE["median_profile"] = median
        STATE["final_profile"] = {"beta": list(median["beta"]), "z": list(median["z"])}
        STATE["final_profile_method"] = "monte_carlo"
        final_vs_editor.value = ", ".join(f"{v:.4f}" for v in median["beta"])
        final_depth_editor.value = ", ".join(f"{v:.4f}" for v in median["z"])

        clear_plot()
        with plot_out:
            # Public MASWavesPy plotting method: profile plus theoretical-vs-observed DC.
            inv.plot_profile(
                median, max_depth, c_test, initial,
                col="crimson", up_low=True, DC_yaxis="linear",
                return_axes=False, return_ct=False,
            )
            fig = plt.gcf()
            fig.suptitle("Median Inversion Model — Vs Variation with Depth", y=1.02)
            plt.show()
        set_status(
            f"Median inversion model displayed from {len(inv.selected['beta'])} accepted models. "
            "You can edit Vs and layer-interface depths below."
        )
    except Exception as exc:
        set_status(f"Median profile unavailable: {exc}", False)
        log(traceback.format_exc())


def apply_final_model_edits(_):
    try:
        if STATE.get("final_profile_method") == "bounded":
            fit = STATE.get("bounded_fit")
            if not fit:
                raise RuntimeError("The bounded fit is no longer available.")
            beta = parse_number_list(final_vs_editor, "final Vs values")
            z = parse_number_list(final_depth_editor, "final interface depths")
            n = len(fit["h"])
            if len(beta) != n + 1 or len(z) != n or np.any(beta <= 0) or np.any(z <= 0) or np.any(np.diff(z) <= 0):
                raise ValueError(f"Enter {n+1} positive Vs values and {n} increasing positive interface depths.")
            h = np.diff(np.r_[0.0, z])
            alpha = np.asarray(fit["alpha"], dtype=float)
            if fit["settings"]["vp_policy"] == "ratio":
                alpha = alpha / np.asarray(fit["beta"], dtype=float) * beta
            predicted = forward_fdma(fit["wavelength_m"], alpha, beta, fit["rho"], h,
                                     step=fit["settings"]["final_step_m_s"])
            edited = dict(fit, beta=beta.tolist(), h=h.tolist(), z=z.tolist(), predicted_m_s=predicted.tolist())
            STATE["final_profile"] = {"beta": beta.tolist(), "z": z.tolist()}
            _plot_bounded_fit(edited, "Edited final model · FDMA forward check")
            set_status("Edited bounded-fit profile applied; the FDMA response was recalculated.")
            return
        inv = STATE.get("invert")
        if inv is None or STATE.get("median_profile") is None:
            raise RuntimeError("Run inversion and plot the median profile first.")
        beta = parse_number_list(final_vs_editor, "final Vs values")
        z = parse_number_list(final_depth_editor, "final interface depths")
        n = int(STATE["inversion_initial"]["n"])
        if len(beta) != n + 1 or len(z) != n:
            raise ValueError(f"Final model needs {n+1} Vs values and {n} interface depths.")
        if np.any(beta <= 0) or np.any(z <= 0) or np.any(np.diff(z) <= 0):
            raise ValueError("Vs must be positive and interface depths must increase strictly.")
        profile = {"beta": beta.tolist(), "z": z.tolist()}
        STATE["final_profile"] = profile
        clear_plot()
        with plot_out:
            inv.plot_profile(
                profile, STATE["inversion_max_depth"], STATE["inversion_c_test"],
                STATE["inversion_initial"], col="darkorange", up_low=False,
                DC_yaxis="linear", return_axes=False, return_ct=False,
            )
            fig = plt.gcf()
            fig.suptitle("Edited Final Model — Forward Dispersion Check", y=1.02)
            plt.show()
        set_status("Edited final model applied. MASWavesPy recalculated the theoretical dispersion response.")
    except Exception as exc:
        set_status(f"Final model edit failed: {exc}", False)
        log(traceback.format_exc())


def export_final_model(_):
    try:
        profile = STATE.get("final_profile")
        if not profile:
            raise RuntimeError("Plot the median model or apply final-model edits first.")
        beta = np.asarray(profile["beta"], dtype=float)
        z = np.asarray(profile["z"], dtype=float)
        h = np.diff(np.r_[0.0, z])
        table = pd.DataFrame({
            "layer": np.arange(1, len(beta)+1),
            "interface_depth_m": np.r_[z, np.nan],
            "thickness_m": np.r_[h, np.nan],
            "Vs_m_s": beta,
            "is_halfspace": [False]*len(h) + [True],
        })
        destination = _avoid_overwrite(_default_export_path("_final_vs_model.csv"))
        table.to_csv(destination, index=False)
        set_status(f"Final Vs model exported: {destination}")
    except Exception as exc:
        set_status(f"Final model export failed: {exc}", False)
        log(traceback.format_exc())

apply_final_model_btn.on_click(apply_final_model_edits)
save_final_model_btn.on_click(export_final_model)

def save_inversion_project(_):
    try:
        inv = STATE.get("invert")
        if inv is None:
            raise RuntimeError("No inversion project is available.")
        destination = _default_export_path("_maswavespy_inversion.p").with_suffix("")
        inv.save_to_pickle(str(destination))
        set_status(f"Inversion project saved: {destination}.p")
        log(f"Saved inversion object: {destination}.p")
    except Exception as exc:
        set_status(f"Could not save inversion project: {exc}", False)
        log(traceback.format_exc())

preview_initial_btn.on_click(preview_initial_model)
run_inversion_btn.on_click(run_monte_carlo)
median_btn.on_click(plot_median_profile)
save_inversion_btn.on_click(save_inversion_project)

initial_model_panel = W.VBox([
    W.HTML("<b>7 · Initial Model (WaveEq-style)</b>"),
    W.HTML(
        "<span style='color:#d8c38e;font-size:12px'>"
        "Depth-conversion starting model follows the common approximation Vs ≈ 1.1 × phase velocity "
        "and depth ≈ wavelength/3. This is an initial parameterization, not a final depth-of-investigation "
        "claim. Values below the largest apparent wavelength depth are extrapolated.</span>"
    ),
    W.HBox([initial_depth, initial_layers, initial_method], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([initial_vs_factor, initial_rho_default, model_n_unsat, model_nu, model_alpha_sat], layout=W.Layout(flex_flow="row wrap")),
    generate_initial_btn,
    layer_editor_note,
    layer_editor,
    W.HBox([show_initial_profile_btn, preview_initial_btn, save_initial_btn], layout=W.Layout(flex_flow="row wrap")),
    W.HTML(
        "<span style='color:#9fb2c8;font-size:12px'>"
        "Edit each layer row before forwarding: h, Vs, Vp and density. The final row is the half-space "
        "(no finite thickness). Starter density is a provisional assumption, not a site measurement. "
        "Unsaturated layers = 0 means fully saturated; n+1 means fully unsaturated. During inversion, "
        "MASWavesPy recalculates Vp using Poisson ratio for unsaturated layers and the scalar saturated Vp "
        "for saturated layers; row-wise Vp values are used in the initial forward check.</span>"
    ),
])

inversion_panel = W.VBox([
    W.HTML("<b>8 · Forward calculation and Inversion</b>"),
    W.HTML(
        "<span style='color:#9fb2c8;font-size:12px'>"
        "First run Forward model from the Initial Model tab and inspect the theoretical dispersion curve. "
        "Then run Monte Carlo inversion. The picked-curve lower/upper bounds are used for model selection.</span>"
    ),
    W.HBox([inv_cmin, inv_cmax, inv_cstep, inv_delta], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([inv_runs, inv_bs, inv_bh, inv_nmax], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([run_inversion_btn, median_btn, save_inversion_btn], layout=W.Layout(flex_flow="row wrap")),
    W.HTML("<hr><b>Alternative · bounded 1D FDMA fit</b>"),
    W.HTML("<span style='color:#d8c38e;font-size:12px'>"
           "Fit one reviewed mode using explicit Vs/thickness bounds. Vp and density are assumptions; "
           "fixed Vp or the initial Vp/Vs ratio can be selected. The fit is not a uniqueness or depth-resolution estimate. "
           "Build and review bounds after generating the initial model.</span>"),
    fit_build_bounds_btn, fit_bounds_editor,
    W.HBox([fit_vp_policy, fit_loss], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([fit_iterations, fit_population, fit_starts, fit_seed, fit_grid_step], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([fit_run_btn, fit_use_btn, fit_export_btn], layout=W.Layout(flex_flow="row wrap")),
    fit_export_path,
    W.HTML(
        "<span style='color:#d8c38e;font-size:12px'>"
        "A curve tolerance is not automatically inferred. Review and edit lower/upper bounds in the Picking tab. "
        "This version performs one-dimensional inversion for one dispersion curve; it does not run CMP-based 2D inversion.</span>"
    ),
])

vsz_depths = W.Text(
    value="5, 10, 15, 20, 30",
    description="Depths for Vsz (m)",
    placeholder="e.g. 5, 10, 15, 30",
    layout=W.Layout(width="100%"),
    style={"description_width": "120px"},
)
vsz_calculate_btn = W.Button(
    description="Calculate time-averaged Vs (Vsz)",
    icon="calculator",
    layout=W.Layout(width="280px", height="36px"),
)
vsz_output = W.HTML("<span style='color:#9fb2c8'>No Vsz calculation yet.</span>")

def calculate_vsz(_):
    try:
        profile = STATE.get("final_profile")
        if not profile:
            raise RuntimeError("Run inversion and create a final model first.")
        depths = parse_number_list(vsz_depths, "Vsz calculation depths")
        if np.any(depths <= 0):
            raise ValueError("All Vsz depths must be positive.")
        values = time_averaged_vs(depths, profile["beta"], profile["z"])
        rows = "".join(
            f"<tr><td style='padding:4px 12px'>{d:g} m</td><td style='padding:4px 12px;text-align:right'>{v:.1f} m/s</td></tr>"
            for d, v in zip(depths, values)
        )
        deepest_interface = float(np.max(profile["z"])) if len(profile["z"]) else 0.0
        extrap_note = (
            "Depths greater than the deepest finite interface are extrapolated using the half-space Vs."
            if np.any(depths > deepest_interface) else
            "All requested depths fall within the finite-layer model."
        )
        vsz_output.value = (
            "<table style='border-collapse:collapse'><thead><tr>"
            "<th style='padding:4px 12px;text-align:left'>Depth</th>"
            "<th style='padding:4px 12px;text-align:right'>Vsz</th>"
            "</tr></thead><tbody>" + rows + "</tbody></table>"
            f"<div style='color:#9fb2c8;font-size:12px;margin-top:5px'>{html.escape(extrap_note)}</div>"
        )
        set_status("Time-averaged shear-wave velocities calculated from the final layered profile.")
    except Exception as exc:
        set_status(f"Vsz calculation failed: {exc}", False)
        log(traceback.format_exc())

vsz_calculate_btn.on_click(calculate_vsz)

results_panel = W.VBox([
    W.HTML("<b>9 · Inversion Results and Final Model Editing</b>"),
    W.HTML("<span style='color:#9fb2c8;font-size:12px'>After inversion, view the median accepted model, edit the Vs values or layer-interface depths, then run a new theoretical forward check.</span>"),
    final_vs_editor,
    final_depth_editor,
    W.HBox([apply_final_model_btn, save_final_model_btn], layout=W.Layout(flex_flow="row wrap")),
    W.HTML("<b>Time-averaged shear-wave velocity calculations</b>"),
    vsz_depths,
    vsz_calculate_btn,
    vsz_output,
])

section_profile_name = W.Text(value="", description="Profile ID", placeholder="shot113 / station name", style={"description_width": "95px"}, layout=W.Layout(width="320px"))
section_x = W.FloatText(value=0.0, description="Line x / CMP (m)", style={"description_width": "110px"})
section_x_step = W.FloatText(value=1.0, description="x cell (m)", style={"description_width": "90px"})
section_z_step = W.FloatText(value=0.25, description="depth cell (m)", style={"description_width": "105px"})
section_z_max = W.FloatText(value=0.0, description="Max depth (m; 0=auto)", style={"description_width": "145px"})
section_profile_select = W.Dropdown(options=[], description="Saved profile", style={"description_width": "100px"}, layout=W.Layout(width="340px"))
section_add_btn = W.Button(description="Add current 1D Vs model", icon="plus", layout=W.Layout(width="220px", height="36px"))
section_remove_btn = W.Button(description="Remove selected", icon="trash", layout=W.Layout(width="175px", height="36px"))
section_build_btn = W.Button(description="Build 2D Vs section", icon="th-large", button_style="primary", layout=W.Layout(width="200px", height="36px"))
section_export_btn = W.Button(description="Export section CSV", icon="download", layout=W.Layout(width="175px", height="36px"))
section_export_path = W.Text(value="", description="CSV path", placeholder="masw-vs-section-2d.csv", layout=W.Layout(width="100%"), style={"description_width": "80px"})
section_status = W.HTML("<span style='color:#9fb2c8'>Add separate reviewed 1D profiles at their correct line coordinates. The section interpolates only between saved stations.</span>")


def refresh_section_profiles():
    profiles = STATE.get("vs_section_profiles", [])
    section_profile_select.options = [(f"{p['profile_id']} · x={p['x_m']:g} m", p["profile_id"]) for p in profiles]
    if profiles and section_profile_select.value not in {p["profile_id"] for p in profiles}:
        section_profile_select.value = profiles[-1]["profile_id"]
    if not profiles:
        section_profile_select.value = None


def add_current_vs_profile(_=None):
    try:
        final = STATE.get("final_profile")
        if not final:
            raise RuntimeError("Complete a 1D inversion, review its median model, and apply the final model first.")
        name = section_profile_name.value.strip() or f"profile-{len(STATE['vs_section_profiles']) + 1}"
        if any(p["profile_id"] == name for p in STATE["vs_section_profiles"]):
            raise ValueError(f"Profile ID {name!r} already exists. Use a unique ID for each result.")
        x = get_float(section_x, "Profile x coordinate")
        z = np.asarray(final["z"], dtype=float).reshape(-1)
        vs = np.asarray(final["beta"], dtype=float).reshape(-1)
        if len(vs) != len(z) + 1 or np.any(vs <= 0) or np.any(z <= 0) or np.any(np.diff(z) <= 0):
            raise ValueError("The final 1D model needs positive Vs values and increasing finite interfaces.")
        STATE["vs_section_profiles"].append({"profile_id": name, "x_m": x, "z_m": z.tolist(), "vs_m_s": vs.tolist()})
        refresh_section_profiles()
        section_status.value = f"<span style='color:#d8fff0'>Saved {html.escape(name)} at x={x:g} m with {len(vs)} layers. Save the project to keep this profile.</span>"
    except Exception as exc:
        section_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"


def remove_section_profile(_=None):
    profile_id = section_profile_select.value
    if not profile_id:
        section_status.value = "<span style='color:#ffb4b4'>Select a saved profile first.</span>"
        return
    STATE["vs_section_profiles"] = [p for p in STATE["vs_section_profiles"] if p["profile_id"] != profile_id]
    STATE["vs_section"] = None
    refresh_section_profiles()
    section_status.value = f"<span style='color:#d8fff0'>Removed {html.escape(str(profile_id))}; rebuild the section to update it.</span>"


def build_2d_vs_section(_=None):
    try:
        if len(STATE.get("vs_section_profiles", [])) < 2:
            raise ValueError("Save at least two independent 1D profiles at different line coordinates.")
        zmax = get_float(section_z_max, "Maximum section depth")
        section = build_vs_section(
            STATE["vs_section_profiles"], x_step_m=get_float(section_x_step, "x cell spacing"),
            z_step_m=get_float(section_z_step, "depth cell spacing"),
            z_max_m=None if zmax == 0 else zmax,
        )
        STATE["vs_section"] = section
        clear_plot()
        with plot_out:
            fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
            image = ax.pcolormesh(section["x_m"], section["z_m"], section["vs_m_s"], shading="nearest", cmap="viridis")
            fig.colorbar(image, ax=ax, label="Vs (m/s)")
            ax.set(xlabel="Line coordinate x (m)", ylabel="Depth (m)", title="MASW 2D shear-wave velocity section")
            ax.invert_yaxis()
            plt.show()
        section_status.value = (f"<span style='color:#d8fff0'>Built {len(section['x_m'])} × {len(section['z_m'])} Vs grid from "
                               f"{len(STATE['vs_section_profiles'])} reviewed 1D profiles. The section is interpolated between the outer profile locations only.</span>")
    except Exception as exc:
        section_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"


def export_2d_vs_section(_=None):
    try:
        section = STATE.get("vs_section")
        if section is None:
            raise RuntimeError("Build the 2D Vs section first.")
        path = Path(section_export_path.value.strip().strip('"')).expanduser()
        if not path.name:
            base = STATE.get("project_path") or Path.cwd() / "masw-studio.maswproj"
            path = base.with_suffix(".vs-section-2d.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        xx, zz = np.meshgrid(section["x_m"], section["z_m"])
        table = np.column_stack([xx.ravel(), zz.ravel(), section["vs_m_s"].ravel()])
        np.savetxt(path, table, delimiter=",", header="x_m,depth_m,vs_m_s", comments="")
        section_status.value = f"<span style='color:#d8fff0'>Exported {len(table)} section cells: {html.escape(str(path))}</span>"
    except Exception as exc:
        section_status.value = f"<span style='color:#ffb4b4'>{html.escape(str(exc))}</span>"


section_add_btn.on_click(add_current_vs_profile)
section_remove_btn.on_click(remove_section_profile)
section_build_btn.on_click(build_2d_vs_section)
section_export_btn.on_click(export_2d_vs_section)

vs_section_panel = W.VBox([
    W.HTML("<b>10 · Assemble reviewed 1D Vs profiles into a 2D line section</b>"),
    W.HTML("<span style='color:#ffcf7a;font-size:12px'><b>This is an interpolated 2D section assembled from separate 1D inversions, not a coupled 2D surface-wave inversion.</b> When selecting a batch shot, x is prefilled with the midpoint of its source and active receiver aperture as a station estimate; confirm or replace it with your surveyed CMP. Multiple shots at the same x are combined by median. True 2D needs well-sampled CMP gathers, curve picks at each CMP, and dedicated joint inversion.</span>"),
    W.HBox([section_profile_name, section_x, section_add_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    W.HBox([section_profile_select, section_remove_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    W.HBox([section_x_step, section_z_step, section_z_max, section_build_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    section_status,
    W.HBox([section_export_path, section_export_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
])


def apply_processing(_):
    try:
        build_processed_traces()
    except Exception as exc:
        set_status(f"Processing failed: {exc}", False)
        log(traceback.format_exc())



# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

file_row = W.HBox([file_path, browse_btn], layout=W.Layout(align_items="center", flex_flow="row wrap"))
acquisition = W.VBox([
    W.HTML("<b>1 · Input and geometry</b>"),
    file_row,
    W.HBox([site, profile, direction], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([dx, x1, fs, f_pick_min], layout=W.Layout(flex_flow="row wrap")),
    load_btn,
    W.HTML("<b>MASW Studio project</b> — saves traces, geometry, processing settings, editable dispersion picks, and model inputs."),
    W.HBox([project_path, open_project_btn, save_project_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
])

conditioning = W.VBox([
    W.HTML("<b>2 · Signal conditioning</b>"),
    W.HTML("<span style='color:#9fb2c8;font-size:12px'>"
           "Filter values of 0 disable that filter. Filtering is zero-phase "
           "Butterworth and is applied to a copy of the imported traces.</span>"),
    W.HBox([highpass, lowpass, remove_mean], layout=W.Layout(flex_flow="row wrap")),
    apply_processing_btn,
])

wavefield_panel = W.VBox([
    W.HTML("<b>3 · Wavefield QC</b>"),
    W.HBox([du, normalize_display, fill_wiggles, translated_display, display_polarity],
           layout=W.Layout(flex_flow="row wrap")),
    W.HBox([display_gain_power, display_agc_ms, display_clip],
           layout=W.Layout(flex_flow="row wrap")),
    preview_btn,
])

dispersion_panel = W.VBox([
    W.HTML("<b>4 · Dispersion imaging</b>"),
    W.HBox([ct_min, ct_max, ct_step], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([f_min, f_max], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([dispersion_method, dispersion_taper], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([dispersion_time_start, dispersion_time_end], layout=W.Layout(flex_flow="row wrap")),
    W.HTML("<span style='color:#9fb2c8;font-size:12px'>Phase-shift gives equal weight to each trace phase. The FK-like beamformer retains relative trace amplitudes and normalizes each frequency row for display. Both use the same trace window and speed grid. Taper is a Tukey edge taper; 0 disables it. This comparison is not HRFK/Capon.</span>"),
    W.HBox([image_btn, compare_image_btn], layout=W.Layout(flex_flow="row wrap")),
])

batch_panel = W.VBox([
    W.HTML("<b>5 · Multi-shot processing and 1D curve combination</b>"),
    W.HTML(
        "<span style='color:#9fb2c8;font-size:12px'>"
        "Select SEG-2 shots from one survey profile. Receiver coordinates and source locations are checked for each shot; receiver layouts may vary. "
        "For an interior source, the longer one-sided receiver subset is used when at least four channels remain, with the selection shown for review. "
        "Different sample rates are anti-aliased and resampled to the lowest common input rate. Pick each shot curve, edit/apply it in the Picking tab, then combine at least two curves.</span>"
    ),
    batch_paths,
    W.HBox([batch_browse_btn, batch_import_btn], layout=W.Layout(flex_flow="row wrap")),
    batch_status,
    W.HBox([batch_shot_select, batch_image_btn, batch_compare_btn, batch_picker_btn, batch_cmp_btn, batch_station_group_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    W.HTML("<span style='color:#d8c38e;font-size:12px'>Pick and review each shot curve first. Yes averages picks whose frequencies match within the tolerance and sets bounds from the between-shot spread. No overlays the curves separately and does not send a composite to inversion.</span>"),
    batch_combine_shots,
    W.HBox([batch_average_same_frequency, batch_freq_tol, batch_std, batch_combine_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
])

first_break_panel = W.VBox([
    W.HTML("<b>6 · First-break refraction picks</b>"),
    W.HTML("<span style='color:#9fb2c8;font-size:12px'>STA/LTA proposes onset times for the selected shot. Review the traces and manually edit the CSV table; only rows marked accepted=true are measured picks. Enter the source trigger correction per shot if needed; the inversion uses travel_time_s minus shot_time_correction_s. Keep source and receiver coordinates consistent with the field survey.</span>"),
    W.HBox([fb_sta, fb_lta, fb_threshold, fb_dead, fb_min_time], layout=W.Layout(flex_flow="row wrap")),
    W.HBox([fb_suggest_btn, fb_save_btn, fb_plot_btn], layout=W.Layout(flex_flow="row wrap")),
    fb_status,
    fb_table,
    W.HBox([fb_path, fb_export_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    W.HTML("<b>2D P-wave travel-time tomography (optional pyGIMLi engine)</b>"),
    W.HTML("<span style='color:#9fb2c8;font-size:12px'>Uses only accepted picks. This solves first-arrival 2D tomography, separate from the MASW Vs inversion. Check source timing, reciprocal consistency, ray coverage and fit; χ² alone does not validate the model.</span>"),
    W.HBox([ref_max_iter, ref_cell_area, ref_sec_nodes, ref_lambda], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    W.HBox([ref_gradient, ref_v_top, ref_v_bottom, ref_invert_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    ref_python_path,
    W.HBox([ref_export_path, ref_export_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
])

picker_panel = W.VBox([
    W.HTML("<b>5 · Picking and curve editing</b>"),
    W.HTML("<span style='color:#9fb2c8;font-size:12px'>"
           "Open the native MASWavesPy picker or load an existing curve CSV. "
           "Review the frequency/velocity rows and remove unwanted points before applying. "
           "If the CSV follows several modal branches, isolate one branch before 1D inversion; "
           "the program will not decide which mode is the fundamental for you.</span>"),
    picker_btn,
    W.HBox([curve_csv_path, curve_csv_browse_btn, curve_csv_import_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    W.HBox([curve_csv_min_hz, curve_csv_max_hz, curve_csv_filter_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    W.HBox([curve_keep_min_hz, curve_keep_max_hz, curve_keep_range_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
    curve_help,
    curve_editor,
    W.HBox([apply_curve_edits_btn, show_curve_btn, export_btn], layout=W.Layout(flex_flow="row wrap")),
    export_path,
    W.HBox([rst_export_path, rst_export_btn], layout=W.Layout(flex_flow="row wrap", align_items="center")),
])

phase_curve_panel = W.VBox([
    W.HTML("<b>6 · Show Phase Velocity Curve (1D)</b>"),
    W.HTML("<span style='color:#9fb2c8;font-size:12px'>This step displays the curve after picking/editing. It is the experimental phase-velocity-versus-frequency curve used by the Initial Model and Inversion stages.</span>"),
    show_curve_btn,
])

tabs = W.Tab(children=[
    acquisition, conditioning, wavefield_panel, dispersion_panel, batch_panel, picker_panel,
    phase_curve_panel, initial_model_panel, inversion_panel, results_panel,
    vs_section_panel,
])
for i, name in enumerate([
    "Input & Geometry",
    "Processing",
    "Wavefield QC",
    "Dispersion",
    "Multi-shot 1D",
    "Picking & Editing",
    "Phase Velocity 1D",
    "Initial Model",
    "Forward & Inversion",
    "Final Results",
    "MASW 2D Vs Section",
]):
    tabs.set_title(i, name)

app = W.VBox([
    header,
    status,
    tabs,
    W.HTML("<b>Visualization</b>"),
    plot_out,
    W.HTML("<b>Activity log</b>"),
    log_out,
], layout=W.Layout(width="100%", gap="8px"))

display(app)

if os.environ.get("MASW_STUDIO_SKIP_AUTOSTART") != "1":
    project_path.value = str(Path(__file__).with_name("مشروع-tezt-16shots.maswproj"))
    if Path(project_path.value).is_file():
        open_full_project()
        tabs.selected_index = 2
        preview_wavefield(None)

print("MASW Studio ready. Use the tabs and buttons; no analysis code cells are needed.")

