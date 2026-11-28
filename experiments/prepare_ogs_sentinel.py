"""Select the six consequence-blind OGS sentinel cases and audit their mapping."""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path


ARCHITECTURES = ("sealing", "intermediate", "conductive")
STRESS_REGIMES = ("normal", "reverse")
EXPECTED_CELLS = set(product(ARCHITECTURES, STRESS_REGIMES))
NUMERIC_FIELDS = (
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


def select_cases(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected = [
        row
        for row in rows
        if row["stratum"] == "S1_balanced_consequence_blind"
        and row["structural_continuity"] == "single_planar"
        and row["well_fault_relation"] == "proximal"
    ]
    cells = {
        (row["fault_hydraulic_architecture"], row["stress_regime"])
        for row in selected
    }
    if len(selected) != 6 or cells != EXPECTED_CELLS:
        raise ValueError(
            "Sentinel selection must contain exactly one consequence-blind "
            "proximal single-planar case for every architecture/regime cell."
        )
    return sorted(
        selected,
        key=lambda row: (
            ARCHITECTURES.index(row["fault_hydraulic_architecture"]),
            STRESS_REGIMES.index(row["stress_regime"]),
        ),
    )


def derive_stress_mapping(
    row: dict[str, str],
    *,
    depth_m: float = 2000.0,
    density_kg_m3: float = 2300.0,
    gravity_m_s2: float = 9.81,
) -> dict[str, float]:
    """Map the reduced compression-positive state to OGS tension-positive stress."""

    sigma_v = density_kg_m3 * gravity_m_s2 * depth_m / 1.0e6
    ratio = float(row["horizontal_vertical_stress_ratio"])
    sigma_h = ratio * sigma_v
    pressure = float(row["initial_pressure_mpa"])
    dip = math.radians(float(row["fault_dip_deg"]))
    normal_total = sigma_h * math.sin(dip) ** 2 + sigma_v * math.cos(dip) ** 2
    shear = (sigma_v - sigma_h) * math.sin(dip) * math.cos(dip)
    normal_effective = normal_total - pressure
    margin = (
        float(row["friction_coefficient"]) * normal_effective
        + float(row["cohesion_mpa"])
        - abs(shear)
    )
    return {
        "vertical_total_stress_mpa_compression_positive": sigma_v,
        "horizontal_total_stress_mpa_compression_positive": sigma_h,
        "ogs_initial_effective_sigma_xx_mpa_tension_positive": -(sigma_h - pressure),
        "ogs_initial_effective_sigma_yy_mpa_tension_positive": -(sigma_v - pressure),
        "initial_fault_normal_effective_mpa_compression_positive": normal_effective,
        "initial_fault_shear_mpa": shear,
        "derived_initial_coulomb_margin_mpa": margin,
        "provisional_injection_pressure_bc_mpa": pressure
        + float(row["injection_intensity_mpa"]),
    }


def derive_fracture_property_mapping(row: dict[str, str]) -> dict[str, object]:
    """Expose the legacy square-metre field as intrinsic permeability.

    The historical field name says ``transmissivity``, but its declared unit
    and sampled range are those of intrinsic permeability.  Renaming the
    locked reduced-model input would invalidate the confirmatory registry, so
    the correction is made explicitly at the numerical-transfer boundary.
    """

    log10_permeability = float(row["fault_log10_transmissivity_m2"])
    return {
        "fault_intrinsic_permeability_m2": 10.0**log10_permeability,
        "fault_property_legacy_field": "fault_log10_transmissivity_m2",
        "fault_property_interpretation": (
            "log10 intrinsic fracture permeability in m2; legacy name retained "
            "only for locked reduced-model compatibility"
        ),
        "ogs_fracture_permeability_model": "isotropic constant permeability",
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", type=Path, default=root / "numerical_gate" / "case_manifest.csv"
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=root / "numerical_gate" / "ogs_sentinel_manifest.csv",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=root / "numerical_gate" / "ogs_sentinel_manifest.json",
    )
    args = parser.parse_args()

    with args.source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = select_cases(rows)
    records: list[dict[str, object]] = []
    for row in selected:
        record: dict[str, object] = dict(row)
        for field in NUMERIC_FIELDS:
            record[field] = float(row[field])
        record.update(derive_stress_mapping(row))
        record.update(derive_fracture_property_mapping(row))
        records.append(record)

    blockers = [
        "Freeze domain, layer, fault and finite-completion dimensions plus the pressure-ramp duration, then pass boundary-size sensitivity.",
        "Review and test the provisional fault-tip connectivity mapping for sealing, intermediate and conductive architectures against a permeability-only sensitivity.",
        "Freeze porosity, storage, Biot coefficient, elastic constants, fracture stiffness and the initial aperture independently of intrinsic fracture permeability.",
        "Freeze simulation duration, time-step sequence, mesh family, convergence tolerances and mass-balance threshold.",
        "Confirm from OGS output conventions that the exported sigma field is effective stress before Coulomb post-processing.",
    ]
    payload = {
        "schema_version": "0.1.0",
        "selection_status": "frozen_for_sentinel_development",
        "simulation_status": "blocked_pending_physical_mapping",
        "selection_rule": (
            "Use the S1 consequence-blind case with well_fault_relation=proximal "
            "and structural_continuity=single_planar in each exact "
            "fault_hydraulic_architecture x stress_regime cell."
        ),
        "provisional_baseline": "ogs_sentinel_baseline_v0.json",
        "reduced_outputs_used_for_selection": False,
        "case_count": len(records),
        "cases": records,
        "resolved_mapping": {
            "depth_m": 2000.0,
            "bulk_density_kg_m3": 2300.0,
            "gravity_m_s2": 9.81,
            "reduced_stress_sign": "compression_positive",
            "ogs_stress_sign": "tension_positive",
            "biot_coefficient_for_initial_mapping": 1.0,
            "fault_orientation": "dip measured from horizontal in the 2D section",
            "failure_metric": "mu * sigma_normal_effective + cohesion - abs(tau)",
            "legacy_fault_field_interpretation": (
                "fault_log10_transmissivity_m2 is log10 intrinsic fracture "
                "permeability in m2"
            ),
            "ogs_fault_property": "isotropic constant permeability",
            "initial_aperture_coupling": (
                "independent parameter; no cubic-law conversion imposed"
            ),
        },
        "provisional_mapping_not_yet_authorized": {
            "injection_pressure_bc_mpa": "initial_pressure_mpa + injection_intensity_mpa * ramp(t)",
            "well_representation": (
                "finite vertical completion centred in the reservoir at "
                "x = -well_fault_distance_m"
            ),
            "architecture_tip_connections": {
                "sealing": 0,
                "intermediate": 1,
                "conductive": 2,
            },
        },
        "blocking_items": blockers,
        "ready_to_generate_ogs_projects": False,
    }

    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    csv_fields = list(records[0])
    with args.csv_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(records)
    args.json_output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"selected={len(records)}, unique_cells={len(EXPECTED_CELLS)}, "
        "ready_to_generate_ogs_projects=False"
    )


if __name__ == "__main__":
    main()
