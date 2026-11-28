"""Transparent reduced benchmarks for incipient fault slip.

The implementation is intentionally reduced. It is suitable for algorithmic
experiments and invariant tests, not for site-specific safety claims.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, exp, log10, radians, sin

import numpy as np

from .gmb import Configuration


@dataclass(frozen=True, slots=True)
class Scenario:
    configuration: Configuration
    fault_dip_deg: float
    friction_coefficient: float
    cohesion_mpa: float
    reservoir_log10_permeability_m2: float
    fault_log10_transmissivity_m2: float
    initial_pressure_mpa: float
    horizontal_vertical_stress_ratio: float
    well_fault_distance_m: float
    injection_intensity_mpa: float

    def with_control(self, injection_intensity_mpa: float) -> "Scenario":
        return replace(self, injection_intensity_mpa=injection_intensity_mpa)


@dataclass(frozen=True, slots=True)
class ModelResult:
    margin_mpa: float
    initial_margin_mpa: float
    failed: bool
    critical_segment: int
    critical_time_fraction: float
    maximum_pressure_increase_mpa: float
    segment_count: int


class ReducedFaultModel:
    """Monotone M0 benchmark with configuration-dependent mechanisms."""

    benchmark_name = "M0"

    def __init__(
        self,
        *,
        depth_m: float = 2000.0,
        bulk_density_kg_m3: float = 2300.0,
        gravity_m_s2: float = 9.81,
        time_steps: int = 41,
        pressure_amplitude_scale: float = 1.0,
        normal_stress_path_scale: float = 1.0,
        shear_stress_path_scale: float = 1.0,
    ) -> None:
        if pressure_amplitude_scale <= 0.0:
            raise ValueError("pressure_amplitude_scale must be positive")
        if normal_stress_path_scale <= 0.0:
            raise ValueError("normal_stress_path_scale must be positive")
        if shear_stress_path_scale <= 0.0:
            raise ValueError("shear_stress_path_scale must be positive")
        self.vertical_stress_mpa = bulk_density_kg_m3 * gravity_m_s2 * depth_m / 1.0e6
        self.times = np.linspace(0.0, 1.0, time_steps)
        self.pressure_amplitude_scale = pressure_amplitude_scale
        self.normal_stress_path_scale = normal_stress_path_scale
        self.shear_stress_path_scale = shear_stress_path_scale

    @staticmethod
    def _segment_offsets(configuration: Configuration) -> tuple[float, ...]:
        return {
            "single_planar": (0.0,),
            "segmented": (-10.0, 0.0, 10.0),
            "relay_connected": (-15.0, 15.0),
        }[configuration.structural_continuity]

    @staticmethod
    def _segment_pressure_factors(configuration: Configuration) -> tuple[float, ...]:
        return {
            "single_planar": (1.0,),
            "segmented": (0.88, 1.0, 0.92),
            "relay_connected": (1.08, 0.82),
        }[configuration.structural_continuity]

    @staticmethod
    def _hydraulic_factor(configuration: Configuration) -> float:
        architecture = {
            "sealing": 1.20,
            "intermediate": 1.00,
            "conductive": 0.72,
        }[configuration.fault_hydraulic_architecture]
        relation = {
            "distal": 0.38,
            "proximal": 0.92,
            "closed_compartment": 1.35,
        }[configuration.well_fault_relation]
        return architecture * relation

    def _stress_path(self, configuration: Configuration) -> tuple[float, float]:
        beta_n = {
            "sealing": 0.32,
            "intermediate": 0.25,
            "conductive": 0.18,
        }[configuration.fault_hydraulic_architecture]
        beta_tau = 0.045 if configuration.stress_regime == "normal" else -0.045
        return (
            self.normal_stress_path_scale * beta_n,
            self.shear_stress_path_scale * beta_tau,
        )

    def _initial_tractions(self, scenario: Scenario, dip_deg: float) -> tuple[float, float]:
        sigma_v = self.vertical_stress_mpa
        sigma_h = sigma_v * scenario.horizontal_vertical_stress_ratio
        dip = radians(dip_deg)
        normal = sigma_h * sin(dip) ** 2 + sigma_v * cos(dip) ** 2
        shear = (sigma_v - sigma_h) * sin(dip) * cos(dip)
        return normal, shear

    @staticmethod
    def _time_constant(scenario: Scenario) -> float:
        permeability_scale = 10.0 ** (scenario.reservoir_log10_permeability_m2 + 14.0)
        distance_scale = max(scenario.well_fault_distance_m / 800.0, 0.15)
        architecture_scale = {
            "sealing": 1.25,
            "intermediate": 1.0,
            "conductive": 0.72,
        }[scenario.configuration.fault_hydraulic_architecture]
        return max(0.08, distance_scale * architecture_scale / max(permeability_scale, 0.04))

    def _pressure_history(self, scenario: Scenario, segment_factor: float) -> np.ndarray:
        tau = self._time_constant(scenario)
        transient = 1.0 - np.exp(-self.times / tau)
        transmissivity = 10.0 ** scenario.fault_log10_transmissivity_m2
        # Conductive faults dissipate pressure; sealing faults retain it.
        dissipation = 1.0 / (1.0 + (transmissivity / 1.0e-16) ** 0.22)
        # Preserve an architecture effect after transmissivity is varied within its regime.
        dissipation = 0.45 + 1.15 * dissipation
        amplitude = (
            scenario.injection_intensity_mpa
            * self._hydraulic_factor(scenario.configuration)
            * segment_factor
            * dissipation
            * self.pressure_amplitude_scale
        )
        return amplitude * transient

    def _traction_history(
        self,
        scenario: Scenario,
        sigma_n0: float,
        tau0: float,
        delta_p: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return total normal and shear tractions along the pressure history."""

        beta_n, beta_tau = self._stress_path(scenario.configuration)
        return sigma_n0 + beta_n * delta_p, tau0 + beta_tau * delta_p

    def evaluate(self, scenario: Scenario) -> ModelResult:
        offsets = self._segment_offsets(scenario.configuration)
        pressure_factors = self._segment_pressure_factors(scenario.configuration)
        best_margin = float("inf")
        initial_margin = float("inf")
        critical_segment = -1
        critical_time_index = 0
        maximum_pressure = 0.0

        for segment, (offset, pressure_factor) in enumerate(zip(offsets, pressure_factors)):
            dip = min(85.0, max(5.0, scenario.fault_dip_deg + offset))
            sigma_n0, tau0 = self._initial_tractions(scenario, dip)
            local_initial = (
                scenario.friction_coefficient * (sigma_n0 - scenario.initial_pressure_mpa)
                + scenario.cohesion_mpa
                - abs(tau0)
            )
            initial_margin = min(initial_margin, local_initial)

            delta_p = self._pressure_history(scenario, pressure_factor)
            sigma_n, tau = self._traction_history(
                scenario, sigma_n0, tau0, delta_p
            )
            margin = (
                scenario.friction_coefficient
                * (sigma_n - scenario.initial_pressure_mpa - delta_p)
                + scenario.cohesion_mpa
                - np.abs(tau)
            )
            local_time_index = int(np.argmin(margin))
            local_margin = float(margin[local_time_index])
            maximum_pressure = max(maximum_pressure, float(np.max(delta_p)))
            if local_margin < best_margin:
                best_margin = local_margin
                critical_segment = segment
                critical_time_index = local_time_index

        return ModelResult(
            margin_mpa=best_margin,
            initial_margin_mpa=initial_margin,
            failed=best_margin <= 0.0,
            critical_segment=critical_segment,
            critical_time_fraction=float(self.times[critical_time_index]),
            maximum_pressure_increase_mpa=maximum_pressure,
            segment_count=len(offsets),
        )

    def is_preoperationally_admissible(self, scenario: Scenario, minimum_margin_mpa: float = 0.5) -> bool:
        return self.evaluate(scenario.with_control(0.0)).initial_margin_mpa >= minimum_margin_mpa


class PressureReliefFaultModel(ReducedFaultModel):
    """M1 benchmark with morphology-dependent hydraulic pressure relief.

    The M0 pressure response is retained up to an opening threshold. Across a
    narrow transition, a transmissivity jump drains both stored and excess
    pressure; afterwards pressure grows only weakly with further injection. The
    smooth transition can create bounded failure windows in the control
    variable. Hydraulic opening is a benchmark mechanism and is not interpreted
    as mechanical fault slip.
    """

    benchmark_name = "M1"

    def __init__(
        self,
        *,
        opening_threshold_scale: float = 1.6,
        post_open_retention: float = 0.4,
        post_open_slope: float = 0.05,
        opening_width_mpa: float = 0.75,
        **kwargs: float,
    ) -> None:
        super().__init__(**kwargs)
        if opening_threshold_scale <= 0.0:
            raise ValueError("opening_threshold_scale must be positive")
        if not 0.0 <= post_open_retention <= 1.0:
            raise ValueError("post_open_retention must lie in [0, 1]")
        if not 0.0 <= post_open_slope <= 1.0:
            raise ValueError("post_open_slope must lie in [0, 1]")
        if opening_width_mpa <= 0.0:
            raise ValueError("opening_width_mpa must be positive")
        self.opening_threshold_scale = opening_threshold_scale
        self.post_open_retention = post_open_retention
        self.post_open_slope = post_open_slope
        self.opening_width_mpa = opening_width_mpa

    def _relief_threshold(self, scenario: Scenario) -> float:
        threshold = {
            "sealing": 6.5,
            "intermediate": 8.0,
            "conductive": 10.5,
        }[scenario.configuration.fault_hydraulic_architecture]
        threshold += {
            "distal": 1.5,
            "proximal": 0.0,
            "closed_compartment": -1.5,
        }[scenario.configuration.well_fault_relation]
        return self.opening_threshold_scale * threshold

    def _pressure_history(self, scenario: Scenario, segment_factor: float) -> np.ndarray:
        unrelieved = super()._pressure_history(scenario, segment_factor)
        threshold = self._relief_threshold(scenario)
        # Segment pressure factors alter when local opening begins.
        local_threshold = threshold / max(segment_factor, 0.25)
        post_open = (
            self.post_open_retention * local_threshold
            + self.post_open_slope * np.maximum(unrelieved - local_threshold, 0.0)
        )
        lower = local_threshold - 0.5 * self.opening_width_mpa
        transition = np.clip(
            (unrelieved - lower) / self.opening_width_mpa,
            0.0,
            1.0,
        )
        smoothstep = transition**2 * (3.0 - 2.0 * transition)
        return (1.0 - smoothstep) * unrelieved + smoothstep * post_open


class StateDependentStressPathFaultModel(ReducedFaultModel):
    """M2 benchmark with a pressure-dependent poromechanical stress path.

    Pressure remains monotone.  Above a morphology-dependent transition,
    increasing normal support and shear relaxation alter the traction path.
    This creates a non-monotone Coulomb margin through a mechanism distinct
    from the hydraulic pressure relief used in M1.
    """

    benchmark_name = "M2"

    def __init__(
        self,
        *,
        stress_transition_scale: float = 1.0,
        stress_transition_width_mpa: float = 1.0,
        normal_stiffening_gain: float = 0.95,
        shear_relaxation_fraction: float = 0.55,
        **kwargs: float,
    ) -> None:
        super().__init__(**kwargs)
        if stress_transition_scale <= 0.0:
            raise ValueError("stress_transition_scale must be positive")
        if stress_transition_width_mpa <= 0.0:
            raise ValueError("stress_transition_width_mpa must be positive")
        if normal_stiffening_gain < 0.0:
            raise ValueError("normal_stiffening_gain must be non-negative")
        if not 0.0 <= shear_relaxation_fraction <= 1.0:
            raise ValueError("shear_relaxation_fraction must lie in [0, 1]")
        self.stress_transition_scale = stress_transition_scale
        self.stress_transition_width_mpa = stress_transition_width_mpa
        self.normal_stiffening_gain = normal_stiffening_gain
        self.shear_relaxation_fraction = shear_relaxation_fraction

    def _stress_transition(self, scenario: Scenario) -> float:
        threshold = {
            "sealing": 6.0,
            "intermediate": 7.5,
            "conductive": 9.0,
        }[scenario.configuration.fault_hydraulic_architecture]
        threshold += {
            "distal": 1.0,
            "proximal": 0.0,
            "closed_compartment": -1.0,
        }[scenario.configuration.well_fault_relation]
        return self.stress_transition_scale * threshold

    def _traction_history(
        self,
        scenario: Scenario,
        sigma_n0: float,
        tau0: float,
        delta_p: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        beta_n, beta_tau = self._stress_path(scenario.configuration)
        lower = self._stress_transition(scenario) - 0.5 * self.stress_transition_width_mpa
        transition = np.clip(
            (delta_p - lower) / self.stress_transition_width_mpa, 0.0, 1.0
        )
        smoothstep = transition**2 * (3.0 - 2.0 * transition)
        effective_beta_n = beta_n + self.normal_stiffening_gain * smoothstep
        effective_beta_tau = beta_tau * (
            1.0 - self.shear_relaxation_fraction * smoothstep
        )
        return (
            sigma_n0 + effective_beta_n * delta_p,
            tau0 + effective_beta_tau * delta_p,
        )


def make_reduced_model(benchmark: str = "M0") -> ReducedFaultModel:
    """Construct a named benchmark while keeping model selection explicit."""

    normalised = benchmark.upper()
    if normalised == "M0":
        return ReducedFaultModel()
    if normalised == "M1":
        return PressureReliefFaultModel()
    if normalised == "M2":
        return StateDependentStressPathFaultModel()
    raise ValueError(f"Unknown reduced benchmark: {benchmark!r}")

