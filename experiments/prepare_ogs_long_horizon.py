"""Prepare coarse/fine 25-year ramp-and-hold projects for S1-025."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from build_ogs_sentinel_dryrun import build_project, read_case, run_command


DAY = 86_400.0
YEAR = 365.25 * DAY
STAGE_ENDS = [DAY, 7 * DAY, 30 * DAY, 90 * DAY, 180 * DAY, YEAR,
              2 * YEAR, 5 * YEAR, 25 * YEAR]
COARSE_REPEATS = [8, 6, 6, 6, 6, 6, 6, 6, 10]


def schedule(level: str) -> list[tuple[int, float]]:
    if level not in {"coarse", "fine", "candidate"}:
        raise ValueError(level)
    fine_repeats = [2 * n for n in COARSE_REPEATS]
    if level == "coarse":
        repeats = COARSE_REPEATS
    elif level == "fine":
        repeats = fine_repeats
    else:
        repeats = [64, *fine_repeats[1:]]
    starts = [0.0, *STAGE_ENDS[:-1]]
    return [
        (repeat, (end - start) / repeat)
        for start, end, repeat in zip(starts, STAGE_ENDS, repeats)
    ]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-mesh-dir",
        type=Path,
        default=root / "numerical_gate" / "convergence_s1_025" / "mesh_coarse",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "numerical_gate" / "long_horizon_time_probe_s1_025",
    )
    parser.add_argument(
        "--mesh-scale",
        type=float,
        default=2.0,
        help="Mesh-size scale used to create the supplied mesh assets.",
    )
    parser.add_argument("--ogs-bin", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=("coarse", "fine", "candidate"),
        default=("coarse", "fine", "candidate"),
    )
    parser.add_argument(
        "--output-every-step",
        action="store_true",
        help="Write every accepted step, required for integrated mass-balance auditing.",
    )
    args = parser.parse_args()
    if args.run and args.ogs_bin is None:
        parser.error("--ogs-bin is required with --run")
    if args.mesh_scale <= 0.0:
        parser.error("--mesh-scale must be positive")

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

    metadata = {
        "case_id": "S1-025",
        "purpose": (
            "25-year candidate-grid preparation on the production mesh"
            if args.mesh_scale == 0.75
            else "development-only 25-year time-grid convergence probe"
        ),
        "mesh_source": str(source),
        "mesh_scale": args.mesh_scale,
        "duration_years": 25.0,
        "ramp_years": 1.0,
        "pressure_step_mpa": float(row["injection_intensity_mpa"]),
        "fixed_output_times_s": STAGE_ENDS,
        "output_every_step": args.output_every_step,
        "acceptance_thresholds_prespecified_before_runs": {
            "maximum_fault_pressure_relative_change": 0.02,
            "minimum_coulomb_margin_absolute_change_pa": 100_000.0,
        },
        "levels": {},
        "scope_warning": (
            "Running the candidate on the production mesh checks execution and the "
            "selected time grid, but does not by itself establish domain convergence "
            "or validate the six-case sentinel."
            if args.mesh_scale == 0.75
            else
            "This is a coarse-mesh development probe. Passing selects a candidate "
            "time grid; it does not establish production-mesh or domain convergence."
        ),
    }

    for level in args.levels:
        directory = output_root / level
        directory.mkdir(parents=True, exist_ok=True)
        for asset in assets:
            shutil.copy2(source / asset, directory / asset)
        pairs = schedule(level)
        prefix = f"sentinel_s1_025_25y_{level}"
        project = directory / f"{prefix}.prj"
        build_project(
            project,
            row,
            baseline,
            pressure_step_mpa=float(row["injection_intensity_mpa"]),
            output_prefix=prefix,
            duration_seconds=25 * YEAR,
            well_mesh_file="sentinel_s1_025_well.vtu",
            heterogeneous_materials=True,
            pressure_ramp_seconds=YEAR,
            time_step_pairs=pairs,
            fixed_output_times=STAGE_ENDS,
            output_every_step=args.output_every_step,
            selected_output_variables=(
                [
                    "pressure",
                    "displacement",
                    "epsilon",
                    "fracture_aperture",
                    "VolumetricFlowRate",
                ]
                if args.output_every_step
                else None
            ),
        )
        metadata["levels"][level] = {
            "number_of_steps": sum(repeat for repeat, _ in pairs),
            "time_step_pairs": [
                {"repeat": repeat, "delta_t_s": dt} for repeat, dt in pairs
            ],
            "project": str(project),
        }
        if args.run:
            log = run_command(
                [str(args.ogs_bin.resolve() / "ogs.exe"), "-o", str(directory), str(project)],
                directory,
            )
            (directory / "ogs.log").write_text(log, encoding="utf-8")

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "schedule.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"prepared={output_root}, levels={args.levels}, "
        f"candidate_steps={sum(n for n, _ in schedule('candidate'))}, "
        f"output_every_step={args.output_every_step}, run={args.run}"
    )


if __name__ == "__main__":
    main()
