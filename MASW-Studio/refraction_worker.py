"""Run pyGIMLi in a separate compatible Python environment for MASW Studio."""
from __future__ import annotations

import json
import sys
import numpy as np
from pathlib import Path

from refraction_tomography import invert_first_arrivals


def main(input_path, output_path):
    job = json.loads(Path(input_path).read_text(encoding="utf-8"))
    settings = job["settings"]
    _, manager, velocity, chi2 = invert_first_arrivals(
        job["picks"], max_iterations=settings["max_iterations"],
        cell_area_m2=settings["cell_area_m2"], secondary_nodes=settings["secondary_nodes"],
        regularization_lambda=settings["regularization_lambda"],
        use_gradient=settings["use_gradient"], v_top_m_s=settings["v_top_m_s"],
        v_bottom_m_s=settings["v_bottom_m_s"],
    )
    mesh = manager.paraDomain
    centers = np.asarray(mesh.cellCenters(), dtype=float)
    if centers.ndim != 2 or centers.shape[0] != len(velocity):
        import pygimli as pg
        centers = np.asarray([[pg.x(p), pg.y(p)] for p in mesh.cellCenters()], dtype=float)
    cells = np.column_stack([centers[:, 0], centers[:, 1], velocity])
    np.savez_compressed(output_path, refraction_velocity_cells=cells, chi2=np.asarray([chi2]))
    print(f"pyGIMLi finished: {len(job['picks'])} input rows; {len(velocity)} model cells; chi2={chi2:.6g}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: refraction_worker.py INPUT.json OUTPUT.npz")
    main(sys.argv[1], sys.argv[2])
