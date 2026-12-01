"""Row construction (stress mapping) for the Smeaheia site case."""
from __future__ import annotations
import math

SV_MPA = 22.25


def site_row(case_id: str, config: dict, x: dict) -> dict:
    """config: architecture, juxtaposition, fault_rock; x: continuous inputs (sigma_h given via ratio)."""
    row = {"case_id": case_id,
           "configuration_id": f"{config['fault_hydraulic_architecture']}__{config['well_fault_relation']}__{config['structural_continuity']}__normal",
           "stress_regime": "normal", **config, **x}
    sv = SV_MPA
    sh = float(x["horizontal_vertical_stress_ratio"]) * sv
    p = float(x["initial_pressure_mpa"])
    d = math.radians(float(x["fault_dip_deg"]))
    n = sh * math.sin(d) ** 2 + sv * math.cos(d) ** 2
    s = (sv - sh) * math.sin(d) * math.cos(d)
    row.update({
        "vertical_total_stress_mpa_compression_positive": sv,
        "horizontal_total_stress_mpa_compression_positive": sh,
        "ogs_initial_effective_sigma_xx_mpa_tension_positive": -(sh - p),
        "ogs_initial_effective_sigma_yy_mpa_tension_positive": -(sv - p),
        "initial_fault_normal_effective_mpa_compression_positive": n - p,
        "initial_fault_shear_mpa": s,
        "derived_initial_coulomb_margin_mpa": float(x["friction_coefficient"]) * (n - p) + float(x["cohesion_mpa"]) - abs(s),
        "fault_intrinsic_permeability_m2": 10.0 ** float(x["fault_log10_transmissivity_m2"]),
    })
    return {k: (str(v) if not isinstance(v, str) else v) for k, v in row.items()}
