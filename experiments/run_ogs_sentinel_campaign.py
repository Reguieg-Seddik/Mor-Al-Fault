"""Six-case OGS sentinel campaign over a reduced two-year horizon.

Builds and runs one OGS HYDRO_MECHANICS_WITH_LIE project per (case, injection
level) declared in the locked registry, by reusing the unchanged construction
functions of build_ogs_sentinel_dryrun.py. Only tool names (Linux binaries) and
the case selection differ from the S1-025 workflow. Internal file labels keep
the historical ``sentinel_s1_025`` stem; every case has its own directory.

The OGS result is compared with the reduced M0 benchmark at the same injection
intensity. M0 is the monotone base model without pressure relief or
state-dependent stress paths, i.e. the reduced physics that OGS can be
compared with directly.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
    read_case,
    run_command,
    write_geometry,
    write_well_submesh,
)
from paper1.config_io import load_yaml_compatible
from paper1.gmb import Configuration
from paper1.reduced_model import ReducedFaultModel, Scenario
from registry_lock import verify_lock

DAY = 86_400.0
YEAR = 365.25 * DAY
STEM = "sentinel_s1_025"


def to_meshio_readable(path: Path) -> None:
    """Rewrite a VTU in place as inline zlib-compressed binary (lossless).

    The Linux OGS 6.5.9 tools write base64 appended data that meshio 5.3
    misreads; VTK re-encoding preserves every array exactly.
    """
    import vtk

    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(reader.GetOutput())
    writer.SetDataModeToBinary()
    writer.SetCompressorTypeToZLib()
    writer.SetHeaderTypeToUInt64()
    writer.Write()


def schedule(stage_ends_s: list[float], repeats: list[int]) -> list[tuple[int, float]]:
    starts = [0.0, *stage_ends_s[:-1]]
    return [(n, (end - start) / n) for start, end, n in zip(starts, stage_ends_s, repeats)]


def reduced_m0(row: dict[str, str], q_mpa: float) -> dict[str, float]:
    cfg = Configuration(*(row[k] for k in (
        "fault_hydraulic_architecture", "well_fault_relation",
        "structural_continuity", "stress_regime")))
    keys = ("fault_dip_deg", "friction_coefficient", "cohesion_mpa",
            "reservoir_log10_permeability_m2", "fault_log10_transmissivity_m2",
            "initial_pressure_mpa", "horizontal_vertical_stress_ratio",
            "well_fault_distance_m")
    scenario = Scenario(configuration=cfg, injection_intensity_mpa=q_mpa,
                        **{k: float(row[k]) for k in keys})
    result = ReducedFaultModel().evaluate(scenario)
    return {
        "margin_mpa": float(result.margin_mpa),
        "initial_margin_mpa": float(result.initial_margin_mpa),
        "maximum_pressure_increase_mpa": float(result.maximum_pressure_increase_mpa),
        "failed": bool(result.margin_mpa <= 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_sentinel_campaign_v1.yaml")
    parser.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_sentinel_campaign_v1.lock.json")
    parser.add_argument("--case", required=True)
    parser.add_argument("--level", required=True, choices=("nominal", "upper"))
    parser.add_argument("--output-root", type=Path, default=ROOT / "numerical_gate" / "sentinel_campaign_v1")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    verify_lock(args.registry.resolve(), args.lock.resolve())
    registry = load_yaml_compatible(args.registry)
    if args.case not in registry["cases"]:
        raise ValueError(f"{args.case} is not a registered case")

    row = read_case(ROOT / "numerical_gate" / "ogs_sentinel_manifest.csv", args.case)
    baseline = json.loads((ROOT / "numerical_gate" / "ogs_sentinel_baseline_v0.json").read_text(encoding="utf-8"))
    q = float(row["injection_intensity_mpa"]) if args.level == "nominal" else float(registry["upper_injection_mpa"])

    directory = (args.output_root / f"{args.case}_{args.level}").resolve()
    result_path = directory / "result.json"
    if result_path.exists():
        raise FileExistsError(f"Refusing to overwrite {result_path}")
    directory.mkdir(parents=True, exist_ok=True)

    gml = directory / f"{STEM}.gml"
    msh = directory / f"{STEM}.msh"
    linear = directory / f"{STEM}_linear.vtu"
    quadratic = directory / f"{STEM}_quadratic.vtu"
    well_raw = directory / f"{STEM}_well_raw.vtu"
    well = directory / f"{STEM}_well.vtu"
    write_geometry(gml, row, baseline)
    build_gmsh_mesh(msh, row, baseline, mesh_scale=float(registry["mesh_scale"]))
    run_command(["GMSH2OGS", "-i", str(msh), "-o", str(linear)], directory)
    to_meshio_readable(linear)
    run_command(["createQuadraticMesh", "-i", str(linear), "-o", str(quadratic)], directory)
    write_well_submesh(well_raw, row, baseline, linear)
    run_command(["identifySubdomains", "-f", "-m", str(quadratic), "-s", "1e-6",
                 "-o", str(directory / f"{STEM}_"), str(well_raw)], directory)
    generated = directory / f"{STEM}_{STEM}_well_raw.vtu"
    generated.replace(well)

    stage_ends = [float(x) for x in registry["output_times_s"]]
    pairs = schedule(stage_ends, [int(x) for x in registry["stage_repeats"]])
    prefix = f"{STEM}_{args.case.replace('-', '').lower()}_{args.level}"
    build_project(
        directory / f"{prefix}.prj", row, baseline,
        pressure_step_mpa=q,
        output_prefix=prefix,
        duration_seconds=stage_ends[-1],
        well_mesh_file=well.name,
        heterogeneous_materials=True,
        pressure_ramp_seconds=float(registry["ramp_seconds"]),
        time_step_pairs=pairs,
        fixed_output_times=stage_ends,
    )
    if args.build_only:
        print(f"built {directory}")
        return

    env_threads = str(args.threads)
    os.environ["OMP_NUM_THREADS"] = env_threads
    started = time.time()
    log = run_command_long(["ogs", "-o", str(directory), str(directory / f"{prefix}.prj")], directory)
    runtime = time.time() - started
    (directory / "ogs.log").write_text(log, encoding="utf-8")
    solver = parse_solver_log(log)
    series = []
    for t, path in sorted(outputs(directory, prefix).items()):
        if t <= 0.0:
            continue
        to_meshio_readable(path)
        m = metrics(path, row)
        series.append({"time_s": t, "time_years": t / YEAR,
                       "maximum_fault_pressure_increase_mpa": m["maximum_fault_pressure_increase_pa"] / 1e6,
                       "minimum_coulomb_margin_mpa": m["minimum_coulomb_margin_pa"] / 1e6})
    final = series[-1] if series else None
    reduced = reduced_m0(row, q)
    payload = {
        "case_id": args.case,
        "configuration_id": row["configuration_id"],
        "level": args.level,
        "injection_intensity_mpa": q,
        "mesh_scale": float(registry["mesh_scale"]),
        "horizon_years": stage_ends[-1] / YEAR,
        "runtime_seconds": runtime,
        "threads": int(env_threads),
        "solver": solver,
        "ogs_series": series,
        "ogs_final": final,
        "ogs_reactivated": None if final is None else bool(final["minimum_coulomb_margin_mpa"] <= 0.0),
        "reduced_m0": reduced,
    }
    result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for heavy in directory.glob(f"{prefix}_ts_*.vtu"):
        if heavy.name.endswith(f"_t_{stage_ends[-1]:.6f}.vtu") or "_ts_0_" in heavy.name:
            continue
        heavy.unlink()
    print(json.dumps({k: payload[k] for k in ("case_id", "level", "runtime_seconds", "ogs_final", "reduced_m0")}))


def run_command_long(command: list[str], cwd: Path) -> str:
    import subprocess
    completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    output = completed.stdout + "\n" + completed.stderr
    if completed.returncode != 0:
        (cwd / "ogs_failed.log").write_text(output, encoding="utf-8")
        raise RuntimeError(f"OGS failed ({completed.returncode}) in {cwd}")
    return output


if __name__ == "__main__":
    main()
