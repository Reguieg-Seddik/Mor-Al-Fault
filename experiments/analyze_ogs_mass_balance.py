"""Check the discrete hydraulic mass balance of the OGS LIE sentinel run.

The check mirrors the pressure equation assembled by OGS 6.5.9.  For every
accepted time step it compares the sum of the nodal hydraulic reactions
(`VolumetricFlowRate`) with the increment of matrix and fracture fluid content.
All quantities are per unit out-of-plane thickness in the 2-D model.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import meshio
import numpy as np
from numpy.polynomial.legendre import leggauss


CASE_ID = "S1-025"
TIME_PATTERN = re.compile(r"_ts_(\d+)_t_([0-9.eE+-]+)\.vtu$")


def read_mesh(path: Path) -> meshio.Mesh:
    read_path = path.resolve()
    if os.name == "nt" and len(str(read_path)) >= 248:
        read_path = Path("\\\\?\\" + str(read_path))
    return meshio.read(read_path)


def read_case(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["case_id"] == CASE_ID]
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one {CASE_ID} row, found {len(rows)}")
    return rows[0]


def ordered_outputs(run_dir: Path, prefix: str) -> list[tuple[int, float, Path]]:
    outputs: list[tuple[int, float, Path]] = []
    for path in run_dir.glob(f"{prefix}_ts_*_t_*.vtu"):
        match = TIME_PATTERN.search(path.name)
        if match:
            outputs.append((int(match.group(1)), float(match.group(2)), path))
    outputs.sort()
    if len(outputs) < 2:
        raise ValueError("At least the initial state and one time step are required")
    return outputs


def triangle_areas(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a = points[triangles[:, 1], :2] - points[triangles[:, 0], :2]
    b = points[triangles[:, 2], :2] - points[triangles[:, 0], :2]
    return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def triangle_volumetric_strain_integrals(
    points: np.ndarray,
    triangles: np.ndarray,
    displacement_increment: np.ndarray,
) -> np.ndarray:
    """Integrate div(du) exactly for straight-sided quadratic triangles."""
    corners = points[triangles[:, :3], :2]
    jacobian = np.empty((len(triangles), 2, 2), dtype=float)
    jacobian[:, :, 0] = corners[:, 1] - corners[:, 0]
    jacobian[:, :, 1] = corners[:, 2] - corners[:, 0]
    determinant = np.linalg.det(jacobian)
    if np.any(np.abs(determinant) <= 1.0e-20):
        raise ValueError("Degenerate quadratic triangle in displacement integration")
    # Derivatives of the six quadratic shape functions at the centroid.  The
    # divergence is linear, so its centroid value equals its element average.
    gradient_reference = np.array(
        [
            [-1.0 / 3.0, -1.0 / 3.0],
            [1.0 / 3.0, 0.0],
            [0.0, 1.0 / 3.0],
            [0.0, -4.0 / 3.0],
            [4.0 / 3.0, 4.0 / 3.0],
            [-4.0 / 3.0, 0.0],
        ]
    )
    inverse_transpose = np.linalg.inv(jacobian).transpose(0, 2, 1)
    gradient_physical = np.einsum(
        "nij,kj->nki", inverse_transpose, gradient_reference
    )
    nodal_displacement = np.asarray(displacement_increment)[triangles, :2]
    divergence_at_centroid = np.sum(
        nodal_displacement[:, :, 0] * gradient_physical[:, :, 0]
        + nodal_displacement[:, :, 1] * gradient_physical[:, :, 1],
        axis=1,
    )
    return 0.5 * np.abs(determinant) * divergence_at_centroid


def matrix_storage_and_biot(
    baseline: dict[str, object],
    number_of_triangles: int,
    material_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-triangle storage and Biot coefficient.

    OGS group parameters use material ID 1 for the reservoir and ID 2 for the
    surrounding rock.  Homogeneous legacy controls retain the reservoir values
    on every triangle when no material IDs are supplied.
    """
    reservoir = baseline["reservoir"]
    if material_ids is None:
        return (
            np.full(number_of_triangles, float(reservoir["specific_storage_pa_inverse"])),
            np.full(number_of_triangles, float(reservoir["biot_coefficient"])),
        )
    ids = np.asarray(material_ids).reshape(-1)
    if ids.size != number_of_triangles:
        raise ValueError(
            f"Expected {number_of_triangles} triangle material IDs, found {ids.size}"
        )
    unknown = sorted(set(ids.tolist()) - {1, 2})
    if unknown:
        raise ValueError(f"Unsupported triangle MaterialIDs: {unknown}")
    surrounding = baseline["surrounding_rock"]
    storage = np.where(
        ids == 1,
        float(reservoir["specific_storage_pa_inverse"]),
        float(surrounding["specific_storage_pa_inverse"]),
    )
    biot = np.where(
        ids == 1,
        float(reservoir["biot_coefficient"]),
        float(surrounding["biot_coefficient"]),
    )
    return storage, biot


def fluid_content_increment(
    previous: meshio.Mesh,
    current: meshio.Mesh,
    baseline: dict[str, object],
    material_ids: np.ndarray | None = None,
    strain_source: str = "auto",
) -> dict[str, float | str]:
    points = current.points
    triangles = current.cells_dict["triangle6"]
    lines = current.cells_dict["line3"]
    area = triangle_areas(points, triangles)

    fracture = baseline["fracture_interface"]
    storage, biot = matrix_storage_and_biot(
        baseline, len(triangles), material_ids
    )
    fracture_storage = float(fracture["specific_storage_pa_inverse"])
    fracture_biot = float(fracture["biot_coefficient"])

    pressure_increment = (
        np.asarray(current.point_data["pressure"])
        - np.asarray(previous.point_data["pressure"])
    ).reshape(-1)
    matrix_pressure = float(
        np.sum(storage * area * np.mean(pressure_increment[triangles[:, :3]], axis=1))
    )

    if strain_source not in {"auto", "displacement", "epsilon"}:
        raise ValueError(f"Unsupported strain source: {strain_source}")
    use_displacement = strain_source == "displacement" or (
        strain_source == "auto"
        and "displacement" in current.point_data
        and "displacement" in previous.point_data
    )
    if use_displacement:
        displacement_increment = np.asarray(
            current.point_data["displacement"]
        ) - np.asarray(previous.point_data["displacement"])
        strain_integral = triangle_volumetric_strain_integrals(
            points, triangles, displacement_increment
        )
        matrix_biot = float(np.sum(biot * strain_integral))
        strain_source_used = "quadratic_displacement_divergence"
    else:
        strain_increment = np.asarray(current.point_data["epsilon"]) - np.asarray(
            previous.point_data["epsilon"]
        )
        volumetric_strain_increment = np.sum(strain_increment[:, :3], axis=1)
        matrix_biot = float(
            np.sum(
                biot
                * area
                * np.mean(volumetric_strain_increment[triangles[:, :3]], axis=1)
            )
        )
        strain_source_used = "nodal_epsilon_extrapolation"

    aperture = np.asarray(current.point_data["fracture_aperture"]).reshape(-1)
    aperture_previous = np.asarray(
        previous.point_data["fracture_aperture"]
    ).reshape(-1)
    gauss_points, gauss_weights = leggauss(4)
    fracture_pressure = 0.0
    fracture_biot_increment = 0.0
    for node_ids in lines:
        length = float(
            np.linalg.norm(points[node_ids[1], :2] - points[node_ids[0], :2])
        )
        jacobian = length / 2.0
        for xi, weight in zip(gauss_points, gauss_weights):
            quadratic_shape = np.array(
                [0.5 * xi * (xi - 1.0), 0.5 * xi * (xi + 1.0), 1.0 - xi**2]
            )
            linear_shape = np.array([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)])
            current_aperture = float(quadratic_shape @ aperture[node_ids])
            previous_aperture = float(
                quadratic_shape @ aperture_previous[node_ids]
            )
            pressure_change = float(
                linear_shape @ pressure_increment[node_ids[:2]]
            )
            fracture_pressure += (
                weight
                * jacobian
                * current_aperture
                * fracture_storage
                * pressure_change
            )
            fracture_biot_increment += (
                weight
                * jacobian
                * fracture_biot
                * (current_aperture - previous_aperture)
            )

    total = matrix_pressure + matrix_biot + fracture_pressure + fracture_biot_increment
    return {
        "matrix_pressure_storage_m2": matrix_pressure,
        "matrix_biot_storage_m2": matrix_biot,
        "matrix_strain_source": strain_source_used,
        "fracture_pressure_storage_m2": fracture_pressure,
        "fracture_biot_storage_m2": fracture_biot_increment,
        "total_storage_increment_m2": total,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument(
        "--report",
        type=Path,
        default=root / "numerical_gate" / "ogs_s1_025_mass_balance_report.json",
    )
    parser.add_argument("--closure-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--free-residual-tolerance", type=float, default=1.0e-6)
    parser.add_argument(
        "--heterogeneous-materials",
        action="store_true",
        help="Use triangle MaterialIDs 1/2 for reservoir/surrounding properties.",
    )
    parser.add_argument(
        "--material-mesh",
        type=Path,
        help="Mesh carrying triangle MaterialIDs; defaults to the run directory mesh.",
    )
    parser.add_argument(
        "--strain-source",
        choices=("auto", "displacement", "epsilon"),
        default="auto",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    baseline = json.loads(
        (root / "numerical_gate" / "ogs_sentinel_baseline_v0.json").read_text(
            encoding="utf-8"
        )
    )
    row = read_case(root / "numerical_gate" / "ogs_sentinel_manifest.csv")
    outputs = ordered_outputs(run_dir, args.prefix)
    material_ids = None
    material_mesh_path = None
    if args.heterogeneous_materials:
        material_mesh_path = (
            args.material_mesh.resolve()
            if args.material_mesh
            else run_dir / "sentinel_s1_025_quadratic.vtu"
        )
        material_mesh = read_mesh(material_mesh_path)
        try:
            material_ids = material_mesh.cell_data_dict["MaterialIDs"]["triangle6"]
        except KeyError as error:
            raise ValueError(
                f"No triangle6 MaterialIDs found in {material_mesh_path}"
            ) from error

    half_width = float(baseline["geometry"]["domain_width_m"]) / 2.0
    completion_half = float(baseline["geometry"]["completion_length_m"]) / 2.0
    well_x = -float(row["well_fault_distance_m"])
    records: list[dict[str, float | int | str]] = []

    for (step_previous, time_previous, path_previous), (
        step,
        time,
        path,
    ) in zip(outputs, outputs[1:]):
        if step != step_previous + 1:
            raise ValueError(
                "Mass balance requires consecutive saved time steps because nodal "
                f"VolumetricFlowRate is instantaneous; found {step_previous} -> {step}."
            )
        previous = read_mesh(path_previous)
        current = read_mesh(path)
        dt = time - time_previous
        if dt <= 0.0:
            raise ValueError("Output times must be strictly increasing")

        components = fluid_content_increment(
            previous,
            current,
            baseline,
            material_ids=material_ids,
            strain_source=args.strain_source,
        )
        storage_rate = components["total_storage_increment_m2"] / dt
        reaction = np.asarray(current.point_data["VolumetricFlowRate"]).reshape(-1)
        points = current.points
        well_nodes = (np.abs(points[:, 0] - well_x) <= 1.0e-6) & (
            np.abs(points[:, 1]) <= completion_half + 1.0e-6
        )
        left_nodes = np.abs(points[:, 0] + half_width) <= 1.0e-6
        free_nodes = ~(well_nodes | left_nodes)
        reaction_total = float(np.sum(reaction))
        scale = max(abs(reaction_total), abs(storage_rate), 1.0e-30)
        closure = abs(reaction_total - storage_rate) / scale
        free_residual = float(np.sum(np.abs(reaction[free_nodes]))) / scale
        record: dict[str, float | int | str] = {
            "step": step,
            "previous_step": step_previous,
            "time_s": time,
            "dt_s": dt,
            **components,
            "storage_rate_m2_s": storage_rate,
            "reaction_total_m2_s": reaction_total,
            "well_reaction_m2_s": float(np.sum(reaction[well_nodes])),
            "left_reaction_m2_s": float(np.sum(reaction[left_nodes])),
            "free_node_residual_l1_m2_s": float(np.sum(np.abs(reaction[free_nodes]))),
            "relative_closure_error": closure,
            "relative_free_node_residual": free_residual,
            "status": (
                "pass"
                if closure <= args.closure_tolerance
                and free_residual <= args.free_residual_tolerance
                else "fail"
            ),
        }
        records.append(record)

    report = {
        "case_id": CASE_ID,
        "run_directory": str(run_dir),
        "output_prefix": args.prefix,
        "method": (
            "OGS nodal VolumetricFlowRate reactions versus matrix and fracture "
            "fluid-content increments, integrated consistently with the LIE-HM "
            "pressure equation; values are per unit out-of-plane thickness"
        ),
        "matrix_material_mode": (
            "MaterialIDs group parameters" if material_ids is not None else "homogeneous reservoir"
        ),
        "material_mesh": str(material_mesh_path) if material_mesh_path else None,
        "requested_strain_source": args.strain_source,
        "acceptance_thresholds_prespecified_before_production_run": {
            "maximum_relative_closure_error": args.closure_tolerance,
            "maximum_relative_free_node_residual": args.free_residual_tolerance,
        },
        "number_of_checked_steps": len(records),
        "maximum_relative_closure_error": max(
            float(record["relative_closure_error"]) for record in records
        ),
        "maximum_relative_free_node_residual": max(
            float(record["relative_free_node_residual"]) for record in records
        ),
        "status": "pass" if all(record["status"] == "pass" for record in records) else "fail",
        "steps": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "case_id",
        "number_of_checked_steps",
        "maximum_relative_closure_error",
        "maximum_relative_free_node_residual",
        "status",
    )}, indent=2))


if __name__ == "__main__":
    main()
