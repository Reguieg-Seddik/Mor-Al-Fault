"""Audit the completed production-mesh 25-year S1-025 execution.

This report deliberately separates solver completion from convergence.  The
comparison with the development fine run is diagnostic because it changes both
mesh and time grid; it cannot be used as a formal acceptance test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_ogs_long_horizon import case_row, metrics, outputs
from analyze_ogs_sentinel_dryrun import parse_solver_log


DAY = 86_400.0
YEAR = 365.25 * DAY


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        type=Path,
        default=root / "numerical_gate" / "long_horizon_production_s1_025",
    )
    parser.add_argument(
        "--development-root",
        type=Path,
        default=root / "numerical_gate" / "long_horizon_time_probe_s1_025",
    )
    parser.add_argument(
        "--first-day-32-dir",
        type=Path,
        default=(
            root
            / "numerical_gate"
            / "early_ramp_production_check_s1_025"
            / "steps_32"
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=(
            root
            / "numerical_gate"
            / "ogs_s1_025_long_horizon_production_report.json"
        ),
    )
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    candidate_dir = run_root / "candidate"
    schedule_data = json.loads((run_root / "schedule.json").read_text(encoding="utf-8"))
    row = case_row(root / "numerical_gate" / "ogs_sentinel_manifest.csv")
    production_paths = outputs(candidate_dir, "sentinel_s1_025_25y_candidate")
    expected_times = [float(value) for value in schedule_data["fixed_output_times_s"]]
    missing_times = [time for time in expected_times if time not in production_paths]

    production_metrics = [
        {
            "time_s": time,
            "time_years": time / YEAR,
            **metrics(production_paths[time], row),
        }
        for time in expected_times
        if time in production_paths
    ]

    development_dir = args.development_root.resolve() / "fine"
    development_paths = outputs(development_dir, "sentinel_s1_025_25y_fine")
    diagnostic_comparisons = []
    for item in production_metrics:
        time = item["time_s"]
        if time not in development_paths:
            continue
        reference = metrics(development_paths[time], row)
        pressure_relative = abs(
            item["maximum_fault_pressure_increase_pa"]
            - reference["maximum_fault_pressure_increase_pa"]
        ) / max(abs(reference["maximum_fault_pressure_increase_pa"]), 1.0)
        margin_absolute = abs(
            item["minimum_coulomb_margin_pa"]
            - reference["minimum_coulomb_margin_pa"]
        )
        diagnostic_comparisons.append(
            {
                "time_s": time,
                "production_candidate": {
                    key: item[key]
                    for key in (
                        "maximum_fault_pressure_increase_pa",
                        "minimum_coulomb_margin_pa",
                    )
                },
                "development_fine": reference,
                "fault_pressure_relative_difference": pressure_relative,
                "minimum_margin_absolute_difference_pa": margin_absolute,
                "acceptance_use": "diagnostic_only_mesh_and_time_grid_both_change",
            }
        )

    first_day_32_paths = outputs(
        args.first_day_32_dir.resolve(), "sentinel_s1_025_ramp_day1_steps_32"
    )
    first_day_32 = metrics(first_day_32_paths[DAY], row)
    first_day_64 = next(item for item in production_metrics if item["time_s"] == DAY)
    pressure_32_64 = abs(
        first_day_32["maximum_fault_pressure_increase_pa"]
        - first_day_64["maximum_fault_pressure_increase_pa"]
    ) / max(abs(first_day_64["maximum_fault_pressure_increase_pa"]), 1.0)
    margin_32_64 = abs(
        first_day_32["minimum_coulomb_margin_pa"]
        - first_day_64["minimum_coulomb_margin_pa"]
    )

    solver = parse_solver_log((candidate_dir / "ogs.log").read_text(encoding="utf-8"))
    execution_pass = (
        solver["completed"]
        and solver["accepted_steps"] == schedule_data["levels"]["candidate"]["number_of_steps"]
        and solver["rejected_steps"] == 0
        and not missing_times
    )
    report = {
        "case_id": "S1-025",
        "purpose": "production-mesh execution audit of the 168-step 25-year candidate",
        "mesh_scale": schedule_data["mesh_scale"],
        "pressure_step_mpa": schedule_data["pressure_step_mpa"],
        "solver": solver,
        "expected_positive_output_times_s": expected_times,
        "missing_output_times_s": missing_times,
        "production_metrics": production_metrics,
        "first_day_production_mesh_check": {
            "steps_32": first_day_32,
            "steps_64": {
                key: first_day_64[key]
                for key in (
                    "maximum_fault_pressure_increase_pa",
                    "minimum_coulomb_margin_pa",
                )
            },
            "fault_pressure_relative_change_32_to_64": pressure_32_64,
            "minimum_margin_absolute_change_pa": margin_32_64,
            "pressure_threshold": 0.02,
            "status": "pass" if pressure_32_64 <= 0.02 and margin_32_64 <= 100_000.0 else "fail",
            "steps_128_status": "not_run",
        },
        "diagnostic_comparison_with_development_fine": diagnostic_comparisons,
        "scope_warning": (
            "Solver completion is not a convergence or geological-validity result. "
            "Production-mesh 64-versus-128 first-day refinement, all-step mass "
            "balance, domain sensitivity and the six-case sentinel remain required."
        ),
        "status": "execution_pass_convergence_pending" if execution_pass else "execution_fail",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "solver": solver,
                "number_of_positive_outputs": len(production_metrics),
                "missing_output_times_s": missing_times,
                "first_day_32_to_64_pressure_change": pressure_32_64,
                "final_metrics": production_metrics[-1] if production_metrics else None,
                "status": report["status"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
