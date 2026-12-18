"""Build a transparent 2D MASW Vs section from reviewed independent 1D models."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay, QhullError


def time_averaged_vs(depths_m, vs_m_s, interface_depths_m):
    """Compute VsZ = Z / sum(thickness_i / Vs_i), including the half-space."""
    depths = np.asarray(depths_m, dtype=float).reshape(-1)
    vs = np.asarray(vs_m_s, dtype=float).reshape(-1)
    interfaces = np.asarray(interface_depths_m, dtype=float).reshape(-1)
    if (not len(depths) or len(vs) != len(interfaces) + 1 or np.any(depths <= 0)
            or np.any(vs <= 0) or np.any(interfaces <= 0) or np.any(np.diff(interfaces) <= 0)
            or not all(np.all(np.isfinite(a)) for a in (depths, vs, interfaces))):
        raise ValueError("Use positive finite depths/Vs and increasing interface depths.")
    tops = np.r_[0.0, interfaces]
    bottoms = np.r_[interfaces, np.inf]
    thickness = np.maximum(0.0, np.minimum(depths[:, None], bottoms) - tops)
    return depths / np.sum(thickness / vs, axis=1)


def build_vs_section(profiles, *, x_step_m=1.0, z_step_m=0.25, z_max_m=None):
    """Sample layered profiles, then interpolate laterally only between stations.

    Each profile contains ``x_m``, finite interface depths ``z_m`` and one more
    Vs value than interface depths (the last value is the half-space). No
    lateral extrapolation is done outside the outer profile stations.
    """
    if len(profiles) < 2:
        raise ValueError("At least two independent 1D profiles at different x locations are required.")
    dx, dz = float(x_step_m), float(z_step_m)
    if dx <= 0 or dz <= 0:
        raise ValueError("Section cell spacing must be positive.")
    prepared = []
    for i, profile in enumerate(profiles, start=1):
        x = float(profile["x_m"])
        z = np.asarray(profile["z_m"], dtype=float)
        vs = np.asarray(profile["vs_m_s"], dtype=float)
        if not np.isfinite(x) or z.ndim != 1 or vs.ndim != 1 or len(vs) != len(z) + 1:
            raise ValueError(f"Profile {i} has invalid station, interfaces, or layer velocities.")
        if not np.all(np.isfinite(z)) or not np.all(np.isfinite(vs)) or np.any(z <= 0) or np.any(np.diff(z) <= 0) or np.any(vs <= 0):
            raise ValueError(f"Profile {i} must have increasing positive depths and positive finite Vs.")
        prepared.append((x, z, vs))
    prepared.sort(key=lambda p: p[0])
    xmin, xmax = prepared[0][0], prepared[-1][0]
    if np.isclose(xmin, xmax):
        raise ValueError("Profiles must occupy at least two distinct x locations.")
    min_model_depth = min(p[1][-1] if len(p[1]) else 0.0 for p in prepared)
    if min_model_depth <= 0:
        raise ValueError("Every profile must include at least one finite layer boundary.")
    zmax = min_model_depth if z_max_m is None else float(z_max_m)
    if not np.isfinite(zmax) or zmax <= 0 or zmax > min_model_depth + 1e-9:
        raise ValueError(f"Depth must be positive and no deeper than the shallowest model bottom ({min_model_depth:g} m).")

    x_grid = np.arange(xmin, xmax, dx, dtype=float)
    if len(x_grid) == 0 or not np.isclose(x_grid[0], xmin):
        x_grid = np.r_[xmin, x_grid]
    if not np.isclose(x_grid[-1], xmax):
        x_grid = np.r_[x_grid, xmax]
    z_grid = np.arange(0.0, zmax, dz, dtype=float)
    if len(z_grid) == 0 or z_grid[0] != 0:
        z_grid = np.r_[0.0, z_grid]
    if not np.isclose(z_grid[-1], zmax):
        z_grid = np.r_[z_grid, zmax]

    unique_x = np.unique([p[0] for p in prepared])
    station_vs = np.empty((len(z_grid), len(unique_x)), dtype=float)
    for j, x in enumerate(unique_x):
        at_x = [p for p in prepared if np.isclose(p[0], x)]
        sampled = []
        for _, interfaces, velocities in at_x:
            layer_index = np.searchsorted(interfaces, z_grid, side="right")
            sampled.append(velocities[layer_index])
        station_vs[:, j] = np.median(np.asarray(sampled), axis=0)
    section = np.vstack([np.interp(x_grid, unique_x, station_vs[k]) for k in range(len(z_grid))])
    if not np.all(np.isfinite(section)):
        raise RuntimeError("Section interpolation produced non-finite values.")
    return {"x_m": x_grid, "z_m": z_grid, "vs_m_s": section}


def build_vs_volume(profiles, *, x_step_m=1.0, y_step_m=1.0, z_step_m=0.25, z_max_m=None):
    """Interpolate Vs from non-collinear 1D stations into an x-y-z volume.

    This is a transparent spatial interpolation of independently inverted 1D
    profiles, not a coupled 3D surface-wave inversion. Values outside the
    horizontal convex hull are NaN; no spatial extrapolation is performed.
    Duplicate station coordinates are collapsed by the median at each depth.
    """
    if len(profiles) < 3:
        raise ValueError("3D interpolation requires at least three distinct, non-collinear station coordinates (x,y).")
    dx, dy, dz = float(x_step_m), float(y_step_m), float(z_step_m)
    if not np.all(np.isfinite([dx, dy, dz])) or min(dx, dy, dz) <= 0:
        raise ValueError("3D cell spacing must be positive and finite.")
    prepared=[]
    for i,p in enumerate(profiles, start=1):
        x,y=float(p["x_m"]),float(p["y_m"])
        z=np.asarray(p["z_m"],dtype=float).reshape(-1)
        vs=np.asarray(p["vs_m_s"],dtype=float).reshape(-1)
        if (not np.all(np.isfinite([x,y])) or not np.all(np.isfinite(z)) or not np.all(np.isfinite(vs))
                or len(vs)!=len(z)+1 or len(z)<1 or np.any(z<=0) or np.any(np.diff(z)<=0) or np.any(vs<=0)):
            raise ValueError(f"3D profile {i} has invalid x/y, interfaces, or Vs values.")
        prepared.append((x,y,z,vs))
    xy=np.unique(np.asarray([[p[0],p[1]] for p in prepared],dtype=float),axis=0)
    if len(xy)<3:
        raise ValueError("3D needs at least three distinct station coordinates; add another survey line or a non-collinear station.")
    min_depth=min(float(p[2][-1]) for p in prepared)
    zmax=min_depth if z_max_m is None else float(z_max_m)
    if not np.isfinite(zmax) or zmax<=0 or zmax>min_depth+1e-9:
        raise ValueError(f"Maximum 3D depth must be positive and no deeper than the shallowest model bottom ({min_depth:g} m).")
    x_grid=np.arange(float(xy[:,0].min()),float(xy[:,0].max()),dx)
    y_grid=np.arange(float(xy[:,1].min()),float(xy[:,1].max()),dy)
    x_grid=np.r_[x_grid,xy[:,0].max()] if not len(x_grid) or not np.isclose(x_grid[-1],xy[:,0].max()) else x_grid
    y_grid=np.r_[y_grid,xy[:,1].max()] if not len(y_grid) or not np.isclose(y_grid[-1],xy[:,1].max()) else y_grid
    z_grid=np.arange(0.,zmax,dz)
    z_grid=np.r_[z_grid,zmax] if not len(z_grid) or not np.isclose(z_grid[-1],zmax) else z_grid
    sampled=np.empty((len(z_grid),len(prepared)),dtype=float)
    for j,(_,_,interfaces,velocities) in enumerate(prepared):
        sampled[:,j]=velocities[np.searchsorted(interfaces,z_grid,side="right")]
    # Consolidate repeated shot profiles at the same station before triangulation.
    stations=np.unique(np.asarray([[p[0],p[1]] for p in prepared]),axis=0)
    station_values=np.empty((len(z_grid),len(stations)),dtype=float)
    for j,xy0 in enumerate(stations):
        ids=[i for i,p in enumerate(prepared) if np.allclose([p[0],p[1]],xy0,rtol=0,atol=1e-8)]
        station_values[:,j]=np.median(sampled[:,ids],axis=1)
    try:
        triangulation=Delaunay(stations)
    except QhullError as exc:
        raise ValueError("Station coordinates are collinear or geometrically degenerate; 3D requires at least three non-collinear x-y locations.") from exc
    X,Y=np.meshgrid(x_grid,y_grid,indexing="xy")
    query=np.column_stack((X.ravel(),Y.ravel()))
    volume=np.empty((len(z_grid),len(y_grid),len(x_grid)),dtype=float)
    for iz in range(len(z_grid)):
        interp=LinearNDInterpolator(triangulation,station_values[iz],fill_value=np.nan)
        volume[iz]=interp(query).reshape(len(y_grid),len(x_grid))
    if not np.any(np.isfinite(volume)):
        raise RuntimeError("No 3D cells fall inside the station coverage hull.")
    return {"x_m":x_grid,"y_m":y_grid,"z_m":z_grid,"vs_m_s":volume}
