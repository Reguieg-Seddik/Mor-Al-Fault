"""OGS single-case runner, version 2: optional closed compartment and extra patch sizes.

Identical to ogs_case_runner.run_case (same mesh construction, materials,
time schedule, post-processing and failure metric) with two additions:

* ``compartment=True`` represents the GMB state *closed compartment*: the
  reservoir layer is truncated laterally at x = -2d (behind the injector, at
  the same distance d as the fault ahead of it) and at x = +d (beyond the
  fault); outside this interval the reservoir is replaced by the low-permeability
  surrounding rock, and the far-field Dirichlet pressure condition on the left
  boundary is removed.  This is the same no-flow geometry as the image well at
  3d used for closed compartments in the literature benchmark L1.  The fault
  keeps its architecture-dependent permeability, so conductive faults can still
  carry pressure along dip out of the compartment.
* ``patches`` adds patch lengths to the failure metric (200 m for the
  patch-size sensitivity requested in review); the primary metric (100 m) and
  its computation are unchanged.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from analyze_ogs_long_horizon import metrics, outputs
from analyze_ogs_sentinel_dryrun import parse_solver_log
from build_ogs_sentinel_dryrun import (
    build_gmsh_mesh,
    build_project,
    run_command,
    write_geometry,
    write_well_submesh,
)
from ogs_patch_metric import patch_metrics
from run_ogs_sentinel_campaign import schedule, to_meshio_readable

DAY = 86_400.0
YEAR = 365.25 * DAY
STEM = "sentinel_s1_025"


def compartment_bounds(row: dict) -> tuple[float, float]:
    d = float(row["well_fault_distance_m"])
    return -2.0 * d, d


def build_gmsh_mesh_compartment(path: Path, row: dict, baseline: dict, mesh_scale: float = 1.0) -> None:
    """build_gmsh_mesh with two vertical no-flow cuts of the reservoir layer."""
    import gmsh

    geometry = baseline["geometry"]
    half_width = float(geometry["domain_width_m"]) / 2.0
    half_height = float(geometry["domain_height_m"]) / 2.0
    reservoir_half = float(geometry["reservoir_thickness_m"]) / 2.0
    caprock_top = reservoir_half + float(geometry["caprock_thickness_m"])
    completion_half = float(geometry["completion_length_m"]) / 2.0
    fault_half = float(geometry["fault_length_m"]) / 2.0
    dip = math.radians(float(row["fault_dip_deg"]))
    unit = (math.cos(dip), math.sin(dip))
    fault_endpoints = [(-fault_half * unit[0], -fault_half * unit[1]),
                       (fault_half * unit[0], fault_half * unit[1])]
    well_x = -float(row["well_fault_distance_m"])
    left, right = compartment_bounds(row)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("sentinel_s1_025")
        rectangle = gmsh.model.occ.addRectangle(-half_width, -half_height, 0.0, 2.0 * half_width, 2.0 * half_height)
        tool_curves = []
        for y in (-reservoir_half, reservoir_half, caprock_top):
            a = gmsh.model.occ.addPoint(-half_width, y, 0.0)
            b = gmsh.model.occ.addPoint(half_width, y, 0.0)
            tool_curves.append((1, gmsh.model.occ.addLine(a, b)))
        for x in (left, right):
            a = gmsh.model.occ.addPoint(x, -reservoir_half, 0.0)
            b = gmsh.model.occ.addPoint(x, reservoir_half, 0.0)
            tool_curves.append((1, gmsh.model.occ.addLine(a, b)))
        fault_points = [gmsh.model.occ.addPoint(x, y, 0.0) for x, y in fault_endpoints]
        tool_curves.append((1, gmsh.model.occ.addLine(*fault_points)))
        well_points = [gmsh.model.occ.addPoint(well_x, -completion_half, 0.0),
                       gmsh.model.occ.addPoint(well_x, completion_half, 0.0)]
        tool_curves.append((1, gmsh.model.occ.addLine(*well_points)))
        gmsh.model.occ.fragment([(2, rectangle)], tool_curves)
        gmsh.model.occ.synchronize()

        fault_curves, well_curves = [], []
        for _, tag in gmsh.model.getEntities(1):
            cx, cy, _ = gmsh.model.occ.getCenterOfMass(1, tag)
            fault_distance = abs(unit[1] * cx - unit[0] * cy)
            along_fault = unit[0] * cx + unit[1] * cy
            if fault_distance < 1.0e-6 and abs(along_fault) <= fault_half + 1.0e-6:
                fault_curves.append(tag)
            if abs(cx - well_x) < 1.0e-6 and abs(cy) <= completion_half + 1.0e-6:
                well_curves.append(tag)
        if not fault_curves or not well_curves:
            raise RuntimeError("Could not recover embedded fault and well curves")
        reservoir_surfaces, surrounding_surfaces = [], []
        for _, tag in gmsh.model.getEntities(2):
            cx, cy, _ = gmsh.model.occ.getCenterOfMass(2, tag)
            if -reservoir_half < cy < reservoir_half and left < cx < right:
                reservoir_surfaces.append(tag)
            else:
                surrounding_surfaces.append(tag)
        gmsh.model.addPhysicalGroup(1, fault_curves, 1)
        gmsh.model.setPhysicalName(1, 1, "fault")
        gmsh.model.addPhysicalGroup(2, reservoir_surfaces, 2)
        gmsh.model.setPhysicalName(2, 2, "reservoir")
        gmsh.model.addPhysicalGroup(2, surrounding_surfaces, 3)
        gmsh.model.setPhysicalName(2, 3, "surrounding")
        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance, "CurvesList", fault_curves + well_curves)
        threshold = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMin", 20.0 * mesh_scale)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMax", 250.0 * mesh_scale)
        gmsh.model.mesh.field.setNumber(threshold, "DistMin", 50.0)
        gmsh.model.mesh.field.setNumber(threshold, "DistMax", 1000.0)
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.reverse(gmsh.model.getEntities(2))
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def remove_far_field_pressure(prj: Path) -> None:
    root = ET.parse(prj).getroot()
    bcs = root.findall("./process_variables/process_variable")[0].find("boundary_conditions")
    removed = 0
    for item in list(bcs.findall("boundary_condition")):
        g = item.find("geometry")
        if g is not None and g.text == "PLY_LEFT":
            bcs.remove(item)
            removed += 1
    if removed != 1:
        raise RuntimeError(f"expected one far-field pressure condition, found {removed}")
    ET.indent(root, space="    ")
    prj.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))


def run_case(row: dict, q_mpa: float, *, directory: Path, mesh_scale: float,
             output_times_s: list[float], stage_repeats: list[int], ramp_seconds: float,
             baseline: dict, compartment: bool = False, patches=(50.0, 100.0, 200.0),
             threads: int = 1, keep_vtu: bool = False) -> dict:
    directory = directory.resolve()
    result_path = directory / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    directory.mkdir(parents=True, exist_ok=True)
    gml = directory / f"{STEM}.gml"
    msh = directory / f"{STEM}.msh"
    linear = directory / f"{STEM}_linear.vtu"
    quadratic = directory / f"{STEM}_quadratic.vtu"
    well_raw = directory / f"{STEM}_well_raw.vtu"
    well = directory / f"{STEM}_well.vtu"
    write_geometry(gml, row, baseline)
    if compartment:
        build_gmsh_mesh_compartment(msh, row, baseline, mesh_scale=mesh_scale)
    else:
        build_gmsh_mesh(msh, row, baseline, mesh_scale=mesh_scale)
    run_command(["GMSH2OGS", "-i", str(msh), "-o", str(linear)], directory)
    to_meshio_readable(linear)
    run_command(["createQuadraticMesh", "-i", str(linear), "-o", str(quadratic)], directory)
    write_well_submesh(well_raw, row, baseline, linear)
    run_command(["identifySubdomains", "-f", "-m", str(quadratic), "-s", "1e-6",
                 "-o", str(directory / f"{STEM}_"), str(well_raw)], directory)
    (directory / f"{STEM}_{STEM}_well_raw.vtu").replace(well)
    pairs = schedule(output_times_s, stage_repeats)
    prefix = f"{STEM}_run"
    prj = directory / f"{prefix}.prj"
    build_project(prj, row, baseline, pressure_step_mpa=q_mpa, output_prefix=prefix,
                  duration_seconds=output_times_s[-1], well_mesh_file=well.name,
                  heterogeneous_materials=True, pressure_ramp_seconds=ramp_seconds,
                  time_step_pairs=pairs, fixed_output_times=output_times_s)
    if compartment:
        remove_far_field_pressure(prj)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    started = time.time()
    completed = subprocess.run(["ogs", "-o", str(directory), str(prj)], cwd=directory,
                               capture_output=True, text=True, check=False)
    runtime = time.time() - started
    log = completed.stdout + "\n" + completed.stderr
    (directory / "ogs.log").write_text(log, encoding="utf-8")
    solver = parse_solver_log(log) if completed.returncode == 0 else {"completed": False}
    series = []
    if completed.returncode == 0:
        for t, path in sorted(outputs(directory, prefix).items()):
            if t <= 0.0:
                continue
            to_meshio_readable(path)
            m = metrics(path, row)
            point = {"time_s": t, "time_years": t / YEAR,
                     "maximum_fault_pressure_increase_mpa": m["maximum_fault_pressure_increase_pa"] / 1e6,
                     "minimum_coulomb_margin_mpa": m["minimum_coulomb_margin_pa"] / 1e6}
            point.update(patch_metrics(path, row, patches=patches))
            series.append(point)
    final = series[-1] if series else None
    payload = {
        "case_id": row["case_id"], "configuration_id": row["configuration_id"],
        "injection_intensity_mpa": q_mpa, "mesh_scale": mesh_scale, "compartment": compartment,
        "compartment_bounds_m": list(compartment_bounds(row)) if compartment else None,
        "horizon_years": output_times_s[-1] / YEAR, "runtime_seconds": runtime,
        "returncode": completed.returncode, "solver": solver, "ogs_series": series,
        "ogs_final": final,
        "ogs_reactivated_element": None if final is None else bool(final["minimum_coulomb_margin_mpa"] <= 0.0),
        "ogs_reactivated": None if final is None else bool(final["patch100_minimum_margin_mpa"] <= 0.0),
    }
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not keep_vtu:
        for heavy in list(directory.glob("*.vtu")) + list(directory.glob("*.msh")):
            heavy.unlink()
    return payload
