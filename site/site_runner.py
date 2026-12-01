"""OpenGeoSys runner for the Smeaheia / Vette fault site case.

Same LIE hydro-mechanical process, template, post-processing and patch metric
as the generic campaigns (experiments/ogs_case_runner.py); the site version
changes only the geometry and the material/stress inputs:

* domain from 900 m above to 3,100 m below the reservoir centre (the top lies
  near the sea floor), 12 km wide;
* the injector is in the footwall (x = +d), where the Alpha closure lies;
* the hanging-wall reservoir is offset downwards by the throw of the
  configuration: 0 m (self-juxtaposed) or 150 m (bounding fault, footwall
  reservoir juxtaposed against shale);
* far-field initial pressure on both lateral boundaries;
* site materials and stresses from site/smeaheia_baseline_v1.json and the row.

The fault line is generated exactly as in the generic runner (lower endpoint
to upper endpoint, dipping west), so the OGS shear-sign convention and the
Coulomb post-processing are unchanged.
"""

from __future__ import annotations

import copy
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

from analyze_ogs_long_horizon import metrics, outputs  # noqa: E402
from analyze_ogs_sentinel_dryrun import parse_solver_log  # noqa: E402
from build_ogs_sentinel_dryrun import build_project, run_command  # noqa: E402
from ogs_patch_metric import patch_metrics  # noqa: E402
from run_ogs_sentinel_campaign import schedule, to_meshio_readable  # noqa: E402

DAY = 86_400.0
YEAR = 365.25 * DAY
STEM = "sentinel_s1_025"
BASELINE = json.loads((ROOT / "site" / "smeaheia_baseline_v1.json").read_text(encoding="utf-8"))
THROW_M = {"self_juxtaposed": 0.0, "bounding": 150.0}


def throw_of(row: dict) -> float:
    return THROW_M[row["well_fault_relation"]]


def write_geometry(path: Path, row: dict, baseline: dict) -> None:
    g = baseline["geometry"]
    hw = float(g["domain_width_m"]) / 2.0
    top, bottom = float(g["domain_top_m"]), float(g["domain_bottom_m"])
    ch = float(g["completion_length_m"]) / 2.0
    fh = float(g["fault_length_m"]) / 2.0
    dip = math.radians(float(row["fault_dip_deg"]))
    wx = float(row["well_fault_distance_m"])
    pts = [(-hw, bottom, "POINT_BOTTOM_LEFT"), (-hw, top, "POINT_TOP_LEFT"), (hw, top, "POINT_TOP_RIGHT"),
           (hw, bottom, "POINT_BOTTOM_RIGHT"), (-fh * math.cos(dip), -fh * math.sin(dip), "POINT_FAULT_A"),
           (fh * math.cos(dip), fh * math.sin(dip), "POINT_FAULT_B"), (wx, -ch, "POINT_WELL_BOTTOM"),
           (wx, ch, "POINT_WELL_TOP")]
    px = "\n".join(f'        <point id="{i}" x="{x:.17g}" y="{z:.17g}" z="0" name="{n}"/>'
                   for i, (x, z, n) in enumerate(pts))
    path.write_text(f'''<?xml version="1.0" encoding="utf-8"?>
<OpenGeoSysGLI>
    <name>{STEM}</name>
    <points>
{px}
    </points>
    <polylines>
        <polyline id="0" name="PLY_LEFT"><pnt>0</pnt><pnt>1</pnt></polyline>
        <polyline id="1" name="PLY_TOP"><pnt>1</pnt><pnt>2</pnt></polyline>
        <polyline id="2" name="PLY_RIGHT"><pnt>2</pnt><pnt>3</pnt></polyline>
        <polyline id="3" name="PLY_BOTTOM"><pnt>3</pnt><pnt>0</pnt></polyline>
        <polyline id="4" name="PLY_FAULT"><pnt>4</pnt><pnt>5</pnt></polyline>
        <polyline id="5" name="PLY_WELL"><pnt>6</pnt><pnt>7</pnt></polyline>
        <polyline id="6" name="PLY_DOMAIN"><pnt>0</pnt><pnt>1</pnt><pnt>2</pnt><pnt>3</pnt><pnt>0</pnt></polyline>
    </polylines>
    <surfaces>
        <surface id="0" name="SURF_DOMAIN">
            <element p1="0" p2="2" p3="1"/>
            <element p1="2" p2="0" p3="3"/>
        </surface>
    </surfaces>
</OpenGeoSysGLI>
''', encoding="utf-8")


def build_mesh(path: Path, row: dict, baseline: dict, mesh_scale: float) -> None:
    import gmsh

    g = baseline["geometry"]
    hw = float(g["domain_width_m"]) / 2.0
    top, bottom = float(g["domain_top_m"]), float(g["domain_bottom_m"])
    rh = float(g["reservoir_thickness_m"]) / 2.0
    cap = rh + float(g["caprock_thickness_m"])
    ch = float(g["completion_length_m"]) / 2.0
    fh = float(g["fault_length_m"]) / 2.0
    dip = math.radians(float(row["fault_dip_deg"]))
    u = (math.cos(dip), math.sin(dip))
    wx = float(row["well_fault_distance_m"])
    T = throw_of(row)

    def fault_x(y: float) -> float:
        return y / math.tan(dip)

    def side(x: float, y: float) -> float:  # > 0 footwall (east/below), < 0 hanging wall
        return u[1] * x - u[0] * y

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(STEM)
        rect = gmsh.model.occ.addRectangle(-hw, bottom, 0.0, 2 * hw, top - bottom)
        tools = []
        occ = gmsh.model.occ

        def seg(x0, y0, x1, y1):
            tools.append((1, occ.addLine(occ.addPoint(x0, y0, 0), occ.addPoint(x1, y1, 0))))

        for y in (-rh, rh, cap):  # footwall horizons: fault to east boundary
            seg(fault_x(y), y, hw, y)
        for y in (-rh - T, rh - T, cap - T):  # hanging-wall horizons: west boundary to fault
            seg(-hw, y, fault_x(y), y)
        seg(-fh * u[0], -fh * u[1], fh * u[0], fh * u[1])
        seg(wx, -ch, wx, ch)
        occ.fragment([(2, rect)], tools)
        occ.synchronize()
        fault_c, well_c = [], []
        for _, tag in gmsh.model.getEntities(1):
            cx, cy, _ = occ.getCenterOfMass(1, tag)
            if abs(u[1] * cx - u[0] * cy) < 1e-6 and abs(u[0] * cx + u[1] * cy) <= fh + 1e-6:
                fault_c.append(tag)
            if abs(cx - wx) < 1e-6 and abs(cy) <= ch + 1e-6:
                well_c.append(tag)
        if not fault_c or not well_c:
            raise RuntimeError("could not recover fault or well curves")
        res, sur = [], []
        for _, tag in gmsh.model.getEntities(2):
            cx, cy, _ = occ.getCenterOfMass(2, tag)
            fw = side(cx, cy) > 0
            lo, hi = (-rh, rh) if fw else (-rh - T, rh - T)
            (res if lo < cy < hi else sur).append(tag)
        gmsh.model.addPhysicalGroup(1, fault_c, 1)
        gmsh.model.addPhysicalGroup(2, res, 2)
        gmsh.model.addPhysicalGroup(2, sur, 3)
        f = gmsh.model.mesh.field
        dist = f.add("Distance")
        f.setNumbers(dist, "CurvesList", fault_c + well_c)
        th = f.add("Threshold")
        f.setNumber(th, "InField", dist)
        f.setNumber(th, "SizeMin", 20.0 * mesh_scale)
        f.setNumber(th, "SizeMax", 250.0 * mesh_scale)
        f.setNumber(th, "DistMin", 50.0)
        f.setNumber(th, "DistMax", 1000.0)
        f.setAsBackgroundMesh(th)
        for k in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
            gmsh.option.setNumber(k, 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.reverse(gmsh.model.getEntities(2))
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def write_well_submesh(path: Path, row: dict, baseline: dict, linear: Path) -> None:
    import meshio
    import numpy as np

    half = float(baseline["geometry"]["completion_length_m"]) / 2.0
    x = float(row["well_fault_distance_m"])
    bulk = meshio.read(linear)
    m = (np.abs(bulk.points[:, 0] - x) <= 1e-6) & (np.abs(bulk.points[:, 1]) <= half + 1e-6)
    p = bulk.points[m]
    if len(p) < 2:
        raise RuntimeError("fewer than two nodes on the completion")
    p = p[np.argsort(p[:, 1])]
    meshio.write_points_cells(path, p, [("line", np.column_stack([np.arange(len(p) - 1), np.arange(1, len(p))]))])


def site_project(prj: Path, row: dict, baseline: dict) -> None:
    """Post-edit the generic project: fluid density, solid density, far-field BC on both sides."""
    root = ET.parse(prj).getroot()
    for prm in root.findall("./parameters/parameter"):
        if prm.findtext("name") == "rho_sr":
            prm.find("value").text = "2233"
    pbcs = root.findall("./process_variables/process_variable")[0].find("boundary_conditions")
    items = pbcs.findall("boundary_condition")
    left = next(i for i in items if i.findtext("geometry") == "PLY_LEFT")
    right = copy.deepcopy(left)
    right.find("geometry").text = "PLY_RIGHT"
    pbcs.insert(list(pbcs).index(left) + 1, right)
    ET.indent(root, space="    ")
    prj.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))


def run_case(row: dict, q_mpa: float, *, directory: Path, mesh_scale: float, output_times_s: list[float],
             stage_repeats: list[int], ramp_seconds: float, baseline: dict = BASELINE, threads: int = 1,
             keep_vtu: bool = False) -> dict:
    directory = directory.resolve()
    rp = directory / "result.json"
    if rp.exists():
        return json.loads(rp.read_text(encoding="utf-8"))
    directory.mkdir(parents=True, exist_ok=True)
    gml, msh = directory / f"{STEM}.gml", directory / f"{STEM}.msh"
    linear, quad = directory / f"{STEM}_linear.vtu", directory / f"{STEM}_quadratic.vtu"
    well_raw, well = directory / f"{STEM}_well_raw.vtu", directory / f"{STEM}_well.vtu"
    write_geometry(gml, row, baseline)
    build_mesh(msh, row, baseline, mesh_scale)
    run_command(["GMSH2OGS", "-i", str(msh), "-o", str(linear)], directory)
    to_meshio_readable(linear)
    run_command(["createQuadraticMesh", "-i", str(linear), "-o", str(quad)], directory)
    write_well_submesh(well_raw, row, baseline, linear)
    run_command(["identifySubdomains", "-f", "-m", str(quad), "-s", "1e-6", "-o", str(directory / f"{STEM}_"),
                 str(well_raw)], directory)
    (directory / f"{STEM}_{STEM}_well_raw.vtu").replace(well)
    pairs = schedule(output_times_s, stage_repeats)
    prefix = f"{STEM}_run"
    prj = directory / f"{prefix}.prj"
    build_project(prj, row, baseline, pressure_step_mpa=q_mpa, output_prefix=prefix,
                  duration_seconds=output_times_s[-1], well_mesh_file=well.name, heterogeneous_materials=True,
                  pressure_ramp_seconds=ramp_seconds, time_step_pairs=pairs, fixed_output_times=output_times_s)
    site_project(prj, row, baseline)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    t0 = time.time()
    cp = subprocess.run(["ogs", "-o", str(directory), str(prj)], cwd=directory, capture_output=True, text=True,
                        check=False)
    runtime = time.time() - t0
    log = cp.stdout + "\n" + cp.stderr
    (directory / "ogs.log").write_text(log, encoding="utf-8")
    solver = parse_solver_log(log) if cp.returncode == 0 else {"completed": False}
    series = []
    if cp.returncode == 0:
        for t, p in sorted(outputs(directory, prefix).items()):
            if t <= 0.0:
                continue
            to_meshio_readable(p)
            m = metrics(p, row)
            pt = {"time_s": t, "time_years": t / YEAR,
                  "maximum_fault_pressure_increase_mpa": m["maximum_fault_pressure_increase_pa"] / 1e6,
                  "minimum_coulomb_margin_mpa": m["minimum_coulomb_margin_pa"] / 1e6}
            pt.update(patch_metrics(p, row))
            series.append(pt)
    final = series[-1] if series else None
    payload = {"case_id": row["case_id"], "configuration_id": row["configuration_id"],
               "injection_intensity_mpa": q_mpa, "mesh_scale": mesh_scale, "throw_m": throw_of(row),
               "horizon_years": output_times_s[-1] / YEAR, "runtime_seconds": runtime,
               "returncode": cp.returncode, "solver": solver, "ogs_series": series, "ogs_final": final,
               "ogs_reactivated_element": None if final is None else bool(final["minimum_coulomb_margin_mpa"] <= 0),
               "ogs_reactivated": None if final is None else bool(final["patch100_minimum_margin_mpa"] <= 0)}
    rp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not keep_vtu:
        for h in list(directory.glob("*.vtu")) + list(directory.glob("*.msh")):
            h.unlink()
    return payload
