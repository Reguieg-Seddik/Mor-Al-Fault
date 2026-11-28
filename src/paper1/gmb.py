"""Enumeration and validation of categorical geological configurations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Iterable, Mapping

from .config_io import load_yaml_compatible


DIMENSION_ORDER = (
    "fault_hydraulic_architecture",
    "well_fault_relation",
    "structural_continuity",
    "stress_regime",
)


@dataclass(frozen=True, slots=True)
class Configuration:
    fault_hydraulic_architecture: str
    well_fault_relation: str
    structural_continuity: str
    stress_regime: str

    @property
    def identifier(self) -> str:
        values = (
            self.fault_hydraulic_architecture,
            self.well_fault_relation,
            self.structural_continuity,
            self.stress_regime,
        )
        return "__".join(values)

    def as_tuple(self) -> tuple[str, str, str, str]:
        return tuple(getattr(self, name) for name in DIMENSION_ORDER)

    def as_dict(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in DIMENSION_ORDER}


def default_gmb_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "gmb.yaml"


def enumerate_configurations(
    gmb_path: str | Path | None = None,
    fixed_states: Mapping[str, str] | None = None,
) -> list[Configuration]:
    """Enumerate exact configurations, optionally fixing selected dimensions."""

    data = load_yaml_compatible(gmb_path or default_gmb_path())
    dimensions = data["dimensions"]
    fixed_states = dict(fixed_states or {})
    unknown = set(fixed_states) - set(DIMENSION_ORDER)
    if unknown:
        raise ValueError(f"Unknown fixed dimensions: {sorted(unknown)}")

    levels: list[Iterable[str]] = []
    for name in DIMENSION_ORDER:
        declared = list(dimensions[name])
        if name in fixed_states:
            state = fixed_states[name]
            if state not in declared:
                raise ValueError(f"Invalid state {state!r} for dimension {name!r}")
            levels.append([state])
        else:
            levels.append(declared)

    return [Configuration(*values) for values in product(*levels)]


def category_codebook(configurations: Iterable[Configuration]) -> dict[str, dict[str, int]]:
    configs = list(configurations)
    return {
        name: {level: index for index, level in enumerate(sorted({getattr(c, name) for c in configs}))}
        for name in DIMENSION_ORDER
    }

