"""M0-R: reduced fault model recalibrated against the OGS sentinel campaign.

Two corrections of the M0 physics identified by the six-case OpenGeoSys
sentinel campaign:

1. Stress path.  M0 uses regime-independent stress-path coefficients, so its
   margin loss per MPa of fault pressure is about 0.5 in both regimes, whereas
   OGS gives about 0.2 on steep normal faults and about 0.7 on shallow reverse
   faults.  M0-R uses the uniaxial-strain poroelastic stress path
   (Hillis 2001; Altmann et al. 2010): the horizontal total stress changes by
   gamma * dp and the vertical total stress is unchanged.  Projected onto the
   fault, the normal stress rises by gamma*dp*sin^2(dip) and the shear stress
   (sigma_v - sigma_h) sin cos changes by -gamma*dp*sin*cos.  The regime
   dependence follows from the fault orientation and the sign of the initial
   shear: shear unloads on normal faults and loads on reverse faults.

2. Pressure transfer.  M0 lets conductive faults dissipate pressure, which
   underestimates the fault pressure by a factor of two to five for conductive
   faults.  In OGS the maximum fault pressure is set by diffusion through the
   reservoir from the well to the fault.  M0-R uses a one-dimensional
   diffusion transfer ratio erfc(d / (2 sqrt(kappa * t_eff))) with
   kappa = k / (eta * S_s) and t_eff = time_factor * horizon.

The two scalar coefficients (gamma, time_factor) are fitted on the twelve
production-mesh sentinel runs only and then frozen; validation uses
independent OGS runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, erfc, radians, sin, sqrt

from .reduced_model import ModelResult, Scenario

YEAR_S = 365.25 * 86_400.0


@dataclass(frozen=True)
class RecalibratedFaultModel:
    stress_path_coefficient: float = 0.55
    time_factor: float = 0.75
    horizon_s: float = 2.0 * YEAR_S
    fluid_viscosity_pa_s: float = 1.0e-3
    specific_storage_pa_inverse: float = 1.5e-10
    depth_m: float = 2000.0
    bulk_density_kg_m3: float = 2300.0
    gravity_m_s2: float = 9.81

    benchmark_name = "M0-R"

    @property
    def vertical_stress_mpa(self) -> float:
        return self.bulk_density_kg_m3 * self.gravity_m_s2 * self.depth_m / 1.0e6

    def transfer_ratio(self, scenario: Scenario) -> float:
        k = 10.0 ** scenario.reservoir_log10_permeability_m2
        kappa = k / (self.fluid_viscosity_pa_s * self.specific_storage_pa_inverse)
        length = 2.0 * sqrt(kappa * self.time_factor * self.horizon_s)
        return float(erfc(scenario.well_fault_distance_m / length))

    def tractions(self, scenario: Scenario, dp: float) -> tuple[float, float]:
        sv = self.vertical_stress_mpa
        sh = sv * scenario.horizontal_vertical_stress_ratio + self.stress_path_coefficient * dp
        d = radians(scenario.fault_dip_deg)
        normal = sh * sin(d) ** 2 + sv * cos(d) ** 2
        shear = (sv - sh) * sin(d) * cos(d)
        return normal, shear

    def margin(self, scenario: Scenario, dp: float) -> float:
        normal, shear = self.tractions(scenario, dp)
        return (scenario.friction_coefficient * (normal - scenario.initial_pressure_mpa - dp)
                + scenario.cohesion_mpa - abs(shear))

    def evaluate(self, scenario: Scenario) -> ModelResult:
        dp = self.transfer_ratio(scenario) * scenario.injection_intensity_mpa
        initial = self.margin(scenario, 0.0)
        final = self.margin(scenario, dp)
        return ModelResult(margin_mpa=final, initial_margin_mpa=initial, failed=final <= 0.0,
                           critical_segment=0, critical_time_fraction=1.0,
                           maximum_pressure_increase_mpa=dp, segment_count=1)
