# -*- coding: utf-8 -*-
"""Small standalone checks for the picked-curve CSV importer."""
from pathlib import Path
import tempfile

from curve_io import read_dispersion_csv


def main():
    with tempfile.TemporaryDirectory(prefix="masw-curve-import-") as folder:
        csv_path = Path(folder) / "curve.csv"
        csv_path.write_text(
            "frequency_Hz,phase_velocity_m_s,wavelength_m\n"
            "20.0,350,17.5\n"
            "20.000000000000004,340,17.0\n"
            "30.0,280,9.33\n",
            encoding="utf-8",
        )
        data, source, warnings = read_dispersion_csv(csv_path)
        assert len(data["frequency"]) == 3
        assert source == str(csv_path.resolve())
        assert warnings and "Repeated frequency bins" in warnings[0]
        assert any("frequency gap(s)" in warning for warning in warnings)

        bounded = Path(folder) / "bounded.csv"
        bounded.write_text(
            "frequency,velocity,lower_bound,upper_bound\n18,400,380,420\n21,320,300,340\n",
            encoding="utf-8",
        )
        data2, _, warnings2 = read_dispersion_csv(bounded)
        assert len(data2["frequency"]) == 2 and not warnings2
        assert (data2["low"] <= data2["velocity"]).all()
        assert (data2["velocity"] <= data2["up"]).all()
    print("CSV schema, uncertainty bounds, and near-duplicate warning PASS")


if __name__ == "__main__":
    main()
