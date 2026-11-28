"""Generic single-case OGS HYDRO_MECHANICS_WITH_LIE runner.

Same construction functions and post-processing as the six-case sentinel
campaign (run_ogs_sentinel_campaign.py); the mesh scale, time schedule and
output times are passed explicitly so that a cheaper screening fidelity can be
declared in a locked registry and checked against the sentinel runs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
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


def run_case(row: dict[str, str], q_mpa: float, *, directory: Path, mesh_scale: float,
             output_times_s: list[float], stage_repeats: list[int], ramp_seconds: float,
             baseline: dict, threads: int = 1, keep_vtu: bool = False) -> dict:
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
    build_project(directory / f"{prefix}.prj", row, baseline, pressure_step_mpa=q_mpa,
                  output_prefix=prefix, duration_seconds=output_times_s[-1],
                  well_mesh_file=well.name, heterogeneous_materials=True,
                  pressure_ramp_seconds=ramp_seconds, time_step_pairs=pairs,
                  fixed_output_times=output_times_s)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    started = time.time()
    completed = subprocess.run(["ogs", "-o", str(directory), str(directory / f"{prefix}.prj")],
                               cwd=directory, capture_output=True, text=True, check=False)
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
            point.update(patch_metrics(path, row))
            series.append(point)
    final = series[-1] if series else None
    payload = {
        "case_id": row["case_id"], "configuration_id": row["configuration_id"],
        "injection_intensity_mpa": q_mpa, "mesh_scale": mesh_scale,
        "horizon_years": output_times_s[-1] / YEAR, "runtime_seconds": runtime,
        "returncode": completed.returncode, "solver": solver, "ogs_series": series,
        "ogs_final": final,
        "ogs_reactivated_element": None if final is None else bool(final["minimum_coulomb_margin_mpa"] <= 0.0),
        "ogs_reactivated": None if final is None else bool(final["patch100_minimum_margin_mpa"] <= 0.0),
    }
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if not keep_vtu:
        for heavy in directory.glob("*.vtu"):
            heavy.unlink()
        for heavy in directory.glob("*.msh"):
            heavy.unlink()
    return payload
