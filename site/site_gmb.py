"""Site GMB for the Smeaheia / Vette fault case.

Categorical factors (published geological alternatives), stored in the four
generic Configuration slots so that the learners and acquisition code are
reused unchanged:

* slot ``structural_continuity`` = fault rock (Rahman et al., 2021, Table 1):
  cohesionless, sognefjord_fragments, draupne_smear, rodby_smear;
* slot ``well_fault_relation`` = cross-fault juxtaposition at the Alpha
  closure: self_juxtaposed (reservoir against reservoir) or bounding
  (footwall reservoir against hanging-wall shale, 150 m throw);
* slot ``fault_hydraulic_architecture`` = dip interpretation at reservoir
  depth: moderate (45.25 +/- 2 x 4 deg, Rahman et al., 2021) or steep
  (55-70 deg, Michie et al., 2021);
* slot ``stress_regime`` = normal (single level).

Continuous inputs are the generic nine, with site ranges: published mean +/-
two standard deviations where Rahman et al. (2021) give a distribution.
Admissibility (input-only): strictly positive initial Coulomb margin and a
well pressure below the initial minimum horizontal stress (no tensile
fracturing at the injector).
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np

from paper1.gmb import Configuration
from paper1.qmc import halton, scale_unit
from paper1.reduced_model import Scenario

SV = 22.25
FAULT_ROCK = ("cohesionless", "sognefjord_fragments", "draupne_smear", "rodby_smear")
JUXTAPOSITION = ("self_juxtaposed", "bounding")
DIP_INTERPRETATION = ("moderate_dip", "steep_dip")
NAMES = ("fault_dip_deg", "friction_coefficient", "cohesion_mpa", "reservoir_log10_permeability_m2",
         "fault_log10_transmissivity_m2", "initial_pressure_mpa", "horizontal_vertical_stress_ratio",
         "well_fault_distance_m", "injection_intensity_mpa")


def mu(deg: float) -> float:
    return math.tan(math.radians(deg))


ROCK_RANGES = {  # (friction, cohesion MPa): mean +/- 2 sd of Rahman et al. (2021) Table 2
    "cohesionless": ((0.45, 0.70), (0.0, 0.0)),        # phi = 31 deg (mu 0.60); 0.45 (SGR 40 %, Michie et al.) to 0.70
    "sognefjord_fragments": ((mu(10.5), mu(28.5)), (1.77, 8.25)),
    "draupne_smear": ((mu(11.35), mu(31.91)), (1.83, 6.03)),
    "rodby_smear": ((mu(11.35), mu(31.91)), (5.61, 8.01)),
}


def configurations() -> list[Configuration]:
    return [Configuration(d, j, r, "normal") for d, j, r in product(DIP_INTERPRETATION, JUXTAPOSITION, FAULT_ROCK)]


def ranges(c: Configuration) -> dict[str, tuple[float, float]]:
    fr, co = ROCK_RANGES[c.structural_continuity]
    return {
        "fault_dip_deg": (37.25, 53.25) if c.fault_hydraulic_architecture == "moderate_dip" else (55.0, 70.0),
        "friction_coefficient": fr,
        "cohesion_mpa": co,
        "reservoir_log10_permeability_m2": (math.log10(200e-15), math.log10(2000e-15)),
        "fault_log10_transmissivity_m2": (-19.0, -17.2),
        "initial_pressure_mpa": (10.48 - 2 * 1.32, 10.48 + 2 * 1.32),
        "horizontal_vertical_stress_ratio": ((16.85 - 2 * 0.95) / SV, (16.85 + 2 * 0.95) / SV),
        "well_fault_distance_m": (200.0, 2000.0),
        "injection_intensity_mpa": (0.0, 9.0),
    }


def initial_margin(s: Scenario) -> float:
    sh = s.horizontal_vertical_stress_ratio * SV
    d = math.radians(s.fault_dip_deg)
    n = sh * math.sin(d) ** 2 + SV * math.cos(d) ** 2
    t = (SV - sh) * math.sin(d) * math.cos(d)
    return s.friction_coefficient * (n - s.initial_pressure_mpa) + s.cohesion_mpa - abs(t)


def admissible(s: Scenario, eps: float = 1e-12) -> bool:
    sh = s.horizontal_vertical_stress_ratio * SV
    return initial_margin(s) > eps and s.initial_pressure_mpa + s.injection_intensity_mpa < sh


def scenario_from_unit(c: Configuration, unit) -> Scenario:
    r = ranges(c)
    return Scenario(configuration=c, **{n: scale_unit(float(u), *r[n]) for n, u in zip(NAMES, unit)})


def generate(configs, per_configuration: int, *, skip: int) -> list[Scenario]:
    out = []
    for i, c in enumerate(configs):
        cursor, got = skip + i * (per_configuration * 7 + 97), 0
        while got < per_configuration:
            block = halton(max(16, per_configuration - got), len(NAMES), skip=cursor)
            cursor += len(block)
            for u in block:
                s = scenario_from_unit(c, u)
                if admissible(s):
                    out.append(s)
                    got += 1
                    if got == per_configuration:
                        break
    return out


def as_row(case_id: str, s: Scenario) -> dict:
    from site_rows import site_row
    c = s.configuration
    x = {n: getattr(s, n) for n in NAMES}
    return site_row(case_id, {"fault_hydraulic_architecture": c.fault_hydraulic_architecture,
                              "well_fault_relation": c.well_fault_relation,
                              "structural_continuity": c.structural_continuity}, x)
