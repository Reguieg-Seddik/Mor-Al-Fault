"""Audit the no-injection OGS construction dry-run for sentinel S1-025."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


DEFAULT_THRESHOLDS = {
    # Engineering regression tolerances, fixed after the first diagnostic run.
    # They are not preregistered scientific acceptance thresholds.
    "max_pressure_residual_pa": 1.0,
    "max_displacement_residual_m": 1.0e-9,
    "max_jump_residual_m": 1.0e-9,
    "max_aperture_residual_m": 1.0e-9,
    "max_stress_residual_pa": 1.0,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_solver_log(text: str) -> dict[str, object]:
    matches = re.findall(
        r"accepted steps are\s+(\d+), and the rejected steps are\s+(\d+)", text
    )
    if not matches:
        raise ValueError("accepted/rejected step summary is absent from OGS log")
    accepted, rejected = map(int, matches[-1])
    iterations = [int(value) for value in re.findall(r"Iteration #(\d+) started", text)]
    version = re.search(r"OpenGeoSys-6 version ([0-9]+\.[0-9]+\.[0-9]+(?:\.[A-Za-z0-9_-]+)?)", text)
    return {
        "ogs_version": version.group(1) if version else "unknown",
        "completed": "OGS completed" in text,
        "accepted_steps": accepted,
        "rejected_steps": rejected,
        "nonlinear_iterations": max(iterations, default=0),
    }


def read_case(path: Path, case_id: str = "S1-025") -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["case_id"] == case_id]
    if len(rows) != 1:
        raise ValueError(f"expected one {case_id} row, found {len(rows)}")
    return rows[0]


def evaluate_checks(metrics: dict[str, float], solver: dict[str, object]) -> dict[str, bool]:
    return {
        "solver_completed": bool(solver["completed"]),
        "one_step_accepted": solver["accepted_steps"] == 1,
        "no_step_rejected": solver["rejected_steps"] == 0,
        "pressure_equilibrium": metrics["max_pressure_residual_pa"]
        <= DEFAULT_THRESHOLDS["max_pressure_residual_pa"],
        "displacement_equilibrium": metrics["max_displacement_residual_m"]
        <= DEFAULT_THRESHOLDS["max_displacement_residual_m"],
        "fracture_jump_equilibrium": metrics["max_jump_residual_m"]
        <= DEFAULT_THRESHOLDS["max_jump_residual_m"],
        "aperture_equilibrium": metrics["max_aperture_residual_m"]
        <= DEFAULT_THRESHOLDS["max_aperture_residual_m"],
        "bulk_stress_equilibrium": metrics["max_bulk_stress_residual_pa"]
        <= DEFAULT_THRESHOLDS["max_stress_residual_pa"],
        "fracture_stress_equilibrium": metrics["max_fracture_stress_residual_pa"]
        <= DEFAULT_THRESHOLDS["max_stress_residual_pa"],
    }


def analyze(directory: Path, manifest: Path) -> dict[str, object]:
    try:
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover - environment-dependent message
        raise RuntimeError("run this audit in the qualified OGS Python environment") from exc

    result_path = directory / "sentinel_s1_025_dryrun_ts_1_t_86400.000000.vtu"
    mesh_path = directory / "sentinel_s1_025_quadratic.vtu"
    project_path = directory / "sentinel_s1_025_dryrun.prj"
    log_path = directory / "ogs.log"
    for path in (result_path, mesh_path, project_path, log_path, manifest):
        if not path.is_file():
            raise FileNotFoundError(path)

    case = read_case(manifest)
    grid = pv.read(result_path)
    line_mask = grid.celltypes == 21  # VTK_QUADRATIC_EDGE
    triangle_mask = grid.celltypes == 22  # VTK_QUADRATIC_TRIANGLE
    if int(line_mask.sum()) == 0 or int(triangle_mask.sum()) == 0:
        raise ValueError("quadratic fracture and matrix cells are both required")

    p0 = float(case["initial_pressure_mpa"]) * 1.0e6
    pressure = np.asarray(grid.point_data["pressure_interpolated"])
    displacement = np.asarray(grid.point_data["displacement"])
    jump = np.asarray(grid.cell_data["local_jump_w_avg"])[line_mask]
    aperture = np.asarray(grid.cell_data["fracture_aperture_avg"])[line_mask]
    fracture_stress = np.asarray(grid.cell_data["fracture_stress_avg"])[line_mask]
    bulk_stress = np.asarray(grid.cell_data["sigma_avg"])[triangle_mask]

    aperture0 = 1.0e-4
    fracture_target = np.array(
        [
            -float(case["initial_fault_shear_mpa"]) * 1.0e6,
            -float(case["initial_fault_normal_effective_mpa_compression_positive"])
            * 1.0e6,
        ]
    )
    sigma_x = float(case["ogs_initial_effective_sigma_xx_mpa_tension_positive"]) * 1e6
    sigma_y = float(case["ogs_initial_effective_sigma_yy_mpa_tension_positive"]) * 1e6
    bulk_target = np.array([sigma_x, sigma_y, sigma_x, 0.0])

    metrics = {
        "max_pressure_residual_pa": float(np.max(np.abs(pressure - p0))),
        "max_displacement_residual_m": float(
            np.max(np.linalg.norm(displacement, axis=1))
        ),
        "max_jump_residual_m": float(np.max(np.linalg.norm(jump, axis=1))),
        "max_aperture_residual_m": float(np.max(np.abs(aperture - aperture0))),
        "max_bulk_stress_residual_pa": float(
            np.max(np.abs(bulk_stress - bulk_target))
        ),
        "max_fracture_stress_residual_pa": float(
            np.max(np.abs(fracture_stress - fracture_target))
        ),
    }
    solver = parse_solver_log(log_path.read_text(encoding="utf-8"))
    checks = evaluate_checks(metrics, solver)
    return {
        "schema_version": "0.1.0",
        "case_id": case["case_id"],
        "purpose": "no-injection construction and initial-equilibrium regression test",
        "scope_warning": (
            "A pass validates mesh/project construction and sign conventions only; "
            "it is not the six-case scientific sentinel or the numerical transfer gate."
        ),
        "threshold_provenance": (
            "engineering regression tolerances fixed after the first diagnostic run; "
            "not preregistered scientific thresholds"
        ),
        "local_fracture_convention": (
            "OGS shear is the negative of the manifest-positive shear for the generated "
            "lower-to-upper fault orientation; normal stress is tension-positive"
        ),
        "mesh": {
            "points": int(grid.n_points),
            "quadratic_fracture_cells": int(line_mask.sum()),
            "quadratic_matrix_cells": int(triangle_mask.sum()),
        },
        "solver": solver,
        "thresholds": DEFAULT_THRESHOLDS,
        "metrics": metrics,
        "checks": checks,
        "status": "pass" if all(checks.values()) else "fail",
        "sha256": {
            "project": sha256(project_path),
            "quadratic_mesh": sha256(mesh_path),
            "result": sha256(result_path),
            "solver_log": sha256(log_path),
        },
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--directory", type=Path, default=root / "numerical_gate" / "dryrun_s1_025"
    )
    parser.add_argument(
        "--manifest", type=Path, default=root / "numerical_gate" / "ogs_sentinel_manifest.csv"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "numerical_gate" / "dryrun_s1_025_report.json",
    )
    args = parser.parse_args()
    report = analyze(args.directory, args.manifest)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"case={report['case_id']}, status={report['status']}, "
        f"report={args.output}"
    )


if __name__ == "__main__":
    main()
