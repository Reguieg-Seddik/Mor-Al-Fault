"""Conditional sampling for the fixed-dimensional reduced GMB."""

from __future__ import annotations

from dataclasses import fields
from typing import Iterable, Mapping

import numpy as np

from .gmb import Configuration, DIMENSION_ORDER, category_codebook
from .qmc import halton, scale_unit
from .reduced_model import ReducedFaultModel, Scenario


CONTINUOUS_NAMES = (
    "fault_dip_deg",
    "friction_coefficient",
    "cohesion_mpa",
    "reservoir_log10_permeability_m2",
    "fault_log10_transmissivity_m2",
    "initial_pressure_mpa",
    "horizontal_vertical_stress_ratio",
    "well_fault_distance_m",
    "injection_intensity_mpa",
)


def conditional_ranges(configuration: Configuration) -> dict[str, tuple[float, float]]:
    dip = (50.0, 75.0) if configuration.stress_regime == "normal" else (20.0, 40.0)
    stress_ratio = (0.55, 0.85) if configuration.stress_regime == "normal" else (1.15, 1.60)
    transmissivity = {
        "sealing": (-19.0, -17.2),
        "intermediate": (-17.2, -15.2),
        "conductive": (-15.2, -13.2),
    }[configuration.fault_hydraulic_architecture]
    distance = {
        "distal": (1500.0, 3000.0),
        "proximal": (200.0, 800.0),
        "closed_compartment": (450.0, 1200.0),
    }[configuration.well_fault_relation]
    return {
        "fault_dip_deg": dip,
        "friction_coefficient": (0.45, 0.75),
        "cohesion_mpa": (0.0, 2.0),
        "reservoir_log10_permeability_m2": (-15.0, -12.5),
        "fault_log10_transmissivity_m2": transmissivity,
        "initial_pressure_mpa": (16.0, 24.0),
        "horizontal_vertical_stress_ratio": stress_ratio,
        "well_fault_distance_m": distance,
        "injection_intensity_mpa": (0.0, 18.0),
    }


def scenario_from_unit(configuration: Configuration, unit: np.ndarray) -> Scenario:
    if unit.shape != (len(CONTINUOUS_NAMES),):
        raise ValueError(f"Expected {len(CONTINUOUS_NAMES)} unit coordinates, got {unit.shape}")
    ranges = conditional_ranges(configuration)
    values = {
        name: scale_unit(float(value), *ranges[name])
        for name, value in zip(CONTINUOUS_NAMES, unit)
    }
    return Scenario(configuration=configuration, **values)


def generate_scenarios(
    configurations: Iterable[Configuration],
    per_configuration: int,
    *,
    skip: int = 0,
    admissible_only: bool = True,
    model: ReducedFaultModel | None = None,
    minimum_initial_margin_mpa: float = 0.5,
) -> list[Scenario]:
    """Generate a balanced conditional QMC design.

    Rejected pre-operational states are replaced deterministically by later
    Halton points. No operational failure result is used in the filtering.
    """

    configurations = list(configurations)
    model = model or ReducedFaultModel()
    output: list[Scenario] = []
    dimension = len(CONTINUOUS_NAMES)
    for config_index, configuration in enumerate(configurations):
        accepted = 0
        cursor = skip + config_index * (per_configuration * 7 + 97)
        attempts = 0
        while accepted < per_configuration:
            block = halton(max(16, per_configuration - accepted), dimension, skip=cursor)
            cursor += len(block)
            for unit in block:
                scenario = scenario_from_unit(configuration, unit)
                attempts += 1
                if not admissible_only or model.is_preoperationally_admissible(
                    scenario, minimum_margin_mpa=minimum_initial_margin_mpa
                ):
                    output.append(scenario)
                    accepted += 1
                    if accepted == per_configuration:
                        break
            if attempts > per_configuration * 100:
                raise RuntimeError(f"Could not produce admissible scenarios for {configuration.identifier}")
    return output


def encode_scenarios(
    scenarios: Iterable[Scenario],
    configurations: Iterable[Configuration] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, int]]]:
    """Return range-normalised continuous inputs and integer categories."""

    scenarios = list(scenarios)
    configurations = list(configurations or {s.configuration for s in scenarios})
    codebook = category_codebook(configurations)
    continuous = np.empty((len(scenarios), len(CONTINUOUS_NAMES)), dtype=float)
    categorical = np.empty((len(scenarios), len(DIMENSION_ORDER)), dtype=int)
    for row, scenario in enumerate(scenarios):
        ranges = conditional_ranges(scenario.configuration)
        for column, name in enumerate(CONTINUOUS_NAMES):
            lower, upper = ranges[name]
            continuous[row, column] = (getattr(scenario, name) - lower) / (upper - lower)
        categorical[row] = [
            codebook[name][getattr(scenario.configuration, name)] for name in DIMENSION_ORDER
        ]
    return continuous, categorical, codebook


def evaluate_scenarios(model: ReducedFaultModel, scenarios: Iterable[Scenario]) -> np.ndarray:
    return np.asarray([model.evaluate(scenario).margin_mpa for scenario in scenarios], dtype=float)

