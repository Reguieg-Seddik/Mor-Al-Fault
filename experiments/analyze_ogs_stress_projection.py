"""Audit the controlled +0.1 MPa OGS stress-projection test for S1-025."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from analyze_ogs_sentinel_dryrun import parse_solver_log, read_case, sha256


def coulomb_margin_pa(
    fracture_stress: np.ndarray, friction: float, cohesion_pa: float
) -> np.ndarray:
    """Use OGS local stress order (tangential, normal), tension positive."""
    return friction * (-fracture_stress[:, 1]) + cohesion_pa - np.abs(
        fracture_stress[:, 0]
    )


def parameter_value(project: ET.Element, name: str) -> float:
    for parameter in project.findall("./parameters/parameter"):
        if parameter.findtext("name") == name:
            text = parameter.findtext("value") or parameter.findtext("values")
            if text is None:
                break
            return float(text.split()[0])
    raise KeyError(name)


def evaluate_projection_checks(metrics: dict[str, float], solver: dict[str, object]) -> dict[str, bool]:
    return {
        "solver_completed": bool(solver["completed"]),
        "one_step_accepted": solver["accepted_steps"] == 1,
        "no_step_rejected": solver["rejected_steps"] == 0,
        "well_pressure_step_imposed": metrics["well_pressure_step_error_pa"] <= 1.0,
        "pressure_reaches_fault": metrics["max_fault_pressure_increase_pa"] > 100.0,
        "effective_normal_stress_becomes_less_compressive": (
            metrics["min_fault_normal_stress_change_pa"] > 0.0
        ),
        "coulomb_margin_responds_in_destabilizing_direction": (
            metrics["minimum_margin_change_pa"] < -1.0
        ),
        "control_step_remains_pre_failure": metrics["minimum_final_margin_pa"] > 0.0,
    }


def analyze(directory: Path, manifest: Path) -> dict[str, object]:
    try:
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("run this audit in the qualified OGS Python environment") from exc

    project_path = directory / "sentinel_s1_025_projection.prj"
    result_path = directory / "sentinel_s1_025_projection_ts_1_t_86400.000000.vtu"
    well_mesh_path = directory / "sentinel_s1_025_well.vtu"
    log_path = directory / "ogs.log"
    for path in (project_path, result_path, well_mesh_path, log_path, manifest):
        if not path.is_file():
            raise FileNotFoundError(path)

    case = read_case(manifest)
    project = ET.parse(project_path).getroot()
    p0 = parameter_value(project, "p0")
    p_in = parameter_value(project, "p_in")
    requested_step = p_in - p0
    grid = pv.read(result_path)
    line_ids = np.flatnonzero(grid.celltypes == 21)
    if line_ids.size == 0:
        raise ValueError("no quadratic fracture cells in projection result")

    pressure = np.asarray(grid.point_data["pressure_interpolated"])
    stress = np.asarray(grid.cell_data["fracture_stress_avg"])[line_ids]
    centres = grid.cell_centers().points[line_ids]
    fault_pressure = np.array(
        [pressure[grid.get_cell(int(cell_id)).point_ids].mean() for cell_id in line_ids]
    )

    initial_stress = np.array(
        [
            -float(case["initial_fault_shear_mpa"]) * 1.0e6,
            -float(case["initial_fault_normal_effective_mpa_compression_positive"])
            * 1.0e6,
        ]
    )
    friction = float(case["friction_coefficient"])
    cohesion = float(case["cohesion_mpa"]) * 1.0e6
    initial_margin = float(
        coulomb_margin_pa(initial_stress[None, :], friction, cohesion)[0]
    )
    final_margin = coulomb_margin_pa(stress, friction, cohesion)
    critical = int(np.argmin(final_margin))
    stress_change = stress - initial_stress

    metrics = {
        "requested_well_pressure_step_pa": float(requested_step),
        "realized_max_pressure_step_pa": float(np.max(pressure - p0)),
        "well_pressure_step_error_pa": float(abs(np.max(pressure - p0) - requested_step)),
        "max_fault_pressure_increase_pa": float(np.max(fault_pressure - p0)),
        "min_fault_pressure_change_pa": float(np.min(fault_pressure - p0)),
        "min_fault_normal_stress_change_pa": float(np.min(stress_change[:, 1])),
        "max_fault_normal_stress_change_pa": float(np.max(stress_change[:, 1])),
        "min_fault_shear_stress_change_pa": float(np.min(stress_change[:, 0])),
        "max_fault_shear_stress_change_pa": float(np.max(stress_change[:, 0])),
        "initial_coulomb_margin_pa": initial_margin,
        "minimum_final_margin_pa": float(final_margin[critical]),
        "minimum_margin_change_pa": float(final_margin[critical] - initial_margin),
        "maximum_displacement_m": float(
            np.max(np.linalg.norm(grid.point_data["displacement"], axis=1))
        ),
        "maximum_fracture_jump_m": float(
            np.max(
                np.linalg.norm(
                    np.asarray(grid.cell_data["local_jump_w_avg"])[line_ids], axis=1
                )
            )
        ),
    }
    solver = parse_solver_log(log_path.read_text(encoding="utf-8"))
    checks = evaluate_projection_checks(metrics, solver)
    return {
        "schema_version": "0.1.0",
        "case_id": case["case_id"],
        "purpose": "controlled pressure-to-effective-stress and Coulomb-margin projection test",
        "scope_warning": (
            "This semantic test validates field ordering, signs, units and well-BC mapping "
            "for one small step. It is not mesh convergence, a failure prediction or the "
            "six-case scientific sentinel."
        ),
        "check_provenance": (
            "post-diagnostic engineering semantic checks; not preregistered scientific thresholds"
        ),
        "stress_semantics": {
            "fracture_stress_component_0": "local tangential effective stress, Pa",
            "fracture_stress_component_1": "local normal effective stress, Pa, tension positive",
            "coulomb_margin": "mu*(-sigma_normal_OGS)+cohesion-abs(tau_OGS)",
        },
        "critical_fracture_cell_centre_m": centres[critical].tolist(),
        "solver": solver,
        "metrics": metrics,
        "checks": checks,
        "status": "pass" if all(checks.values()) else "fail",
        "sha256": {
            "project": sha256(project_path),
            "well_submesh": sha256(well_mesh_path),
            "result": sha256(result_path),
            "solver_log": sha256(log_path),
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--directory",
        type=Path,
        default=root / "numerical_gate" / "stress_projection_s1_025",
    )
    parser.add_argument(
        "--manifest", type=Path, default=root / "numerical_gate" / "ogs_sentinel_manifest.csv"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "numerical_gate" / "stress_projection_s1_025_report.json",
    )
    args = parser.parse_args()
    report = analyze(args.directory, args.manifest)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"case={report['case_id']}, status={report['status']}, report={args.output}")


if __name__ == "__main__":
    main()
