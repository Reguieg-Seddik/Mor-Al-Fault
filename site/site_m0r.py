"""M0-R at the Smeaheia site: same reduced physics, site vertical stress and storage."""
from __future__ import annotations
import json
from pathlib import Path
from paper1.recalibrated_model import RecalibratedFaultModel

ROOT = Path(__file__).resolve().parents[1]
DEPTH = 1260.0
DENSITY = 22.25e6 / (9.81 * DEPTH)   # gives Sv = 22.25 MPa (Rahman et al., 2021)
STORAGE = 2.2e-10


def generic_m0r() -> RecalibratedFaultModel:
    cal = json.loads((ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json").read_text())
    return RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"],
                                  depth_m=DEPTH, bulk_density_kg_m3=DENSITY, specific_storage_pa_inverse=STORAGE)


def site_m0r() -> RecalibratedFaultModel:
    cal = json.loads((ROOT / "site" / "outputs" / "site_m0r_calibration.json").read_text())
    return RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"],
                                  depth_m=DEPTH, bulk_density_kg_m3=DENSITY, specific_storage_pa_inverse=STORAGE)
