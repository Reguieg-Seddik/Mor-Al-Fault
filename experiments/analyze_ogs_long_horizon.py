"""Compare the coarse and fine 25-year S1-025 time grids."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import meshio
import numpy as np

from analyze_ogs_sentinel_dryrun import parse_solver_log
from analyze_ogs_stress_projection import coulomb_margin_pa


TIME_PATTERN = re.compile(r"_ts_(\d+)_t_([0-9.eE+-]+)\.vtu$")


def case_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        return next(row for row in csv.DictReader(stream) if row["case_id"] == "S1-025")


def outputs(directory: Path, prefix: str) -> dict[float, Path]:
    result: dict[float, Path] = {}
    for path in directory.glob(f"{prefix}_ts_*_t_*.vtu"):
        match = TIME_PATTERN.search(path.name)
        if match:
            result[float(match.group(2))] = path
    return result


def metrics(path: Path, row: dict[str, str]) -> dict[str, float]:
    read_path = path.resolve()
    if os.name == "nt" and len(str(read_path)) >= 248:
        read_path = Path("\\\\?\\" + str(read_path))
    mesh = meshio.read(read_path)
    try:
        line_index = next(i for i, block in enumerate(mesh.cells) if block.type == "line3")
    except StopIteration as exc:
        raise ValueError(f"No quadratic fracture block in {path}") from exc
    lines = mesh.cells[line_index].data
    pressure = np.asarray(mesh.point_data["pressure_interpolated"]).reshape(-1)
    fault_pressure = np.mean(pressure[lines], axis=1)
    stress = np.asarray(mesh.cell_data["fracture_stress_avg"][line_index])
    margin = coulomb_margin_pa(
        stress,
        float(row["friction_coefficient"]),
        float(row["cohesion_mpa"]) * 1.0e6,
    )
    p0 = float(row["initial_pressure_mpa"]) * 1.0e6
    return {
        "maximum_fault_pressure_increase_pa": float(np.max(fault_pressure - p0)),
        "minimum_coulomb_margin_pa": float(np.min(margin)),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        type=Path,
        default=root / "numerical_gate" / "long_horizon_time_probe_s1_025",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=root / "numerical_gate" / "ogs_s1_025_long_horizon_time_report.json",
    )
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    schedule_data = json.loads((run_root / "schedule.json").read_text(encoding="utf-8"))
    row = case_row(root / "numerical_gate" / "ogs_sentinel_manifest.csv")
    paths = {
        level: outputs(run_root / level, f"sentinel_s1_025_25y_{level}")
        for level in ("coarse", "fine")
    }
    common_times = sorted(set(paths["coarse"]) & set(paths["fine"]))
    common_times = [time for time in common_times if time > 0.0]
    if not common_times:
        raise ValueError("No common positive output times")

    pressure_tolerance = schedule_data["acceptance_thresholds_prespecified_before_runs"][
        "maximum_fault_pressure_relative_change"
    ]
    margin_tolerance = schedule_data["acceptance_thresholds_prespecified_before_runs"][
        "minimum_coulomb_margin_absolute_change_pa"
    ]
    comparisons = []
    for time in common_times:
        coarse = metrics(paths["coarse"][time], row)
        fine = metrics(paths["fine"][time], row)
        pressure_relative = abs(
            coarse["maximum_fault_pressure_increase_pa"]
            - fine["maximum_fault_pressure_increase_pa"]
        ) / max(abs(fine["maximum_fault_pressure_increase_pa"]), 1.0)
        margin_absolute = abs(
            coarse["minimum_coulomb_margin_pa"] - fine["minimum_coulomb_margin_pa"]
        )
        comparisons.append(
            {
                "time_s": time,
                "time_years": time / (365.25 * 86_400.0),
                "coarse": coarse,
                "fine": fine,
                "fault_pressure_relative_change": pressure_relative,
                "minimum_margin_absolute_change_pa": margin_absolute,
                "status": (
                    "pass"
                    if pressure_relative <= pressure_tolerance
                    and margin_absolute <= margin_tolerance
                    else "fail"
                ),
            }
        )

    solvers = {}
    for level in ("coarse", "fine"):
        solvers[level] = parse_solver_log(
            (run_root / level / "ogs.log").read_text(encoding="utf-8")
        )
    no_rejections = all(
        solver["completed"] and solver["rejected_steps"] == 0
        for solver in solvers.values()
    )
    report = {
        "case_id": "S1-025",
        "purpose": "development-only 25-year ramp-and-hold time-grid convergence probe",
        "scope_warning": schedule_data["scope_warning"],
        "mesh_scale": schedule_data["mesh_scale"],
        "pressure_step_mpa": schedule_data["pressure_step_mpa"],
        "acceptance_thresholds_prespecified_before_runs": schedule_data[
            "acceptance_thresholds_prespecified_before_runs"
        ],
        "solvers": solvers,
        "number_of_common_positive_output_times": len(common_times),
        "maximum_fault_pressure_relative_change": max(
            item["fault_pressure_relative_change"] for item in comparisons
        ),
        "maximum_minimum_margin_absolute_change_pa": max(
            item["minimum_margin_absolute_change_pa"] for item in comparisons
        ),
        "comparisons": comparisons,
        "status": (
            "pass"
            if no_rejections and all(item["status"] == "pass" for item in comparisons)
            else "fail"
        ),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "number_of_common_positive_output_times",
                    "maximum_fault_pressure_relative_change",
                    "maximum_minimum_margin_absolute_change_pa",
                    "status",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
