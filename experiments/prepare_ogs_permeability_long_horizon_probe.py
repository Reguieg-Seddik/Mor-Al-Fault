"""Prepare a 25-year S1-025 fault-permeability architecture probe."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from build_ogs_sentinel_dryrun import build_project, read_case
from prepare_ogs_long_horizon import STAGE_ENDS, YEAR, schedule
from prepare_ogs_permeability_only_probe import ARCHITECTURE_LOG10_K


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-mesh-dir",
        type=Path,
        default=root / "numerical_gate" / "long_horizon_production_s1_025" / "candidate",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "numerical_gate" / "permeability_long_horizon_probe_s1_025",
    )
    args = parser.parse_args()

    source = args.source_mesh_dir.resolve()
    output_root = args.output_root.resolve()
    row = read_case(root / "numerical_gate" / "ogs_sentinel_manifest.csv")
    baseline = json.loads(
        (root / "numerical_gate" / "ogs_sentinel_baseline_v0.json").read_text(
            encoding="utf-8"
        )
    )
    assets = (
        "sentinel_s1_025_quadratic.vtu",
        "sentinel_s1_025_well.vtu",
        "sentinel_s1_025.gml",
    )
    for asset in assets:
        if not (source / asset).is_file():
            raise FileNotFoundError(source / asset)

    sampled_log10 = float(row["fault_log10_transmissivity_m2"])
    pairs = schedule("candidate")
    metadata = {
        "case_id": "S1-025",
        "status": "construction_sensitivity_not_geological_validation",
        "purpose": (
            "test whether the unresolved one-day fault-permeability contrast "
            "emerges over the validated 25-year ramp-and-hold horizon"
        ),
        "duration_years": 25.0,
        "ramp_years": 1.0,
        "time_step_pairs": [
            {"repeat": repeat, "delta_t_s": dt} for repeat, dt in pairs
        ],
        "fixed_output_times_s": STAGE_ENDS,
        "tip_connections": 0,
        "reference": {
            "architecture": "intermediate",
            "log10_permeability_m2": sampled_log10,
            "directory": str(source),
            "prefix": "sentinel_s1_025_25y_candidate",
            "reuse_basis": (
                "identical production mesh, S1-025 inputs, candidate time grid, "
                "zero tip drains and one-year pressure ramp"
            ),
        },
        "interpretation_warning": (
            "This remains a construction sensitivity. Geological meaning and "
            "conditional parameter ranges require expert review."
        ),
        "cases": {},
    }

    for architecture, declared_log10 in ARCHITECTURE_LOG10_K.items():
        log10_k = sampled_log10 if declared_log10 is None else declared_log10
        directory = output_root / architecture
        directory.mkdir(parents=True, exist_ok=True)
        for asset in assets:
            shutil.copy2(source / asset, directory / asset)
        prefix = f"sentinel_s1_025_permeability_25y_{architecture}"
        project = directory / f"{prefix}.prj"
        case = dict(row)
        case["fault_intrinsic_permeability_m2"] = str(10.0**log10_k)
        build_project(
            project,
            case,
            baseline,
            pressure_step_mpa=float(row["injection_intensity_mpa"]),
            output_prefix=prefix,
            duration_seconds=25 * YEAR,
            well_mesh_file="sentinel_s1_025_well.vtu",
            heterogeneous_materials=True,
            pressure_ramp_seconds=YEAR,
            time_step_pairs=pairs,
            fixed_output_times=STAGE_ENDS,
            hydraulic_tip_connections=0,
        )
        metadata["cases"][architecture] = {
            "log10_permeability_m2": log10_k,
            "permeability_m2": 10.0**log10_k,
            "directory": str(directory),
            "project": str(project),
            "prefix": prefix,
            "reuses_reference": architecture == "intermediate",
        }

    (output_root / "probe.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"prepared={output_root}, steps={sum(n for n, _ in pairs)}")


if __name__ == "__main__":
    main()
