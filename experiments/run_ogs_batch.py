"""Run a list of OGS cases (manifest rows x injection levels) with two workers.

Fidelity settings come from a locked registry block; resumable (finished
cases with result.json are skipped by ogs_case_runner.run_case).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import load_yaml_compatible
from registry_lock import verify_lock


def _one(row, q, directory, fidelity, baseline):
    from ogs_case_runner import run_case
    try:
        r = run_case(row, q, directory=directory, mesh_scale=float(fidelity["mesh_scale"]),
                     output_times_s=[float(x) for x in fidelity["output_times_s"]],
                     stage_repeats=[int(x) for x in fidelity["stage_repeats"]],
                     ramp_seconds=float(fidelity["ramp_seconds"]), baseline=baseline)
        return row["case_id"], r.get("ogs_final"), r.get("runtime_seconds")
    except Exception as exc:  # recorded, never silently dropped
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "error.txt").write_text(repr(exc), encoding="utf-8")
        return row["case_id"], None, repr(exc)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--q-column", default="injection_intensity_mpa")
    p.add_argument("--fixed-q", type=float)
    p.add_argument("--suffix", default="")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int)
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    reg = load_yaml_compatible(a.registry)
    fidelity = reg["screening_fidelity"]
    baseline = json.loads((ROOT / "numerical_gate" / "ogs_sentinel_baseline_v0.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(a.manifest.open(encoding="utf-8")))
    rows = rows[a.start: None if a.count is None else a.start + a.count]
    jobs = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for row in rows:
            q = a.fixed_q if a.fixed_q is not None else float(row[a.q_column])
            d = a.output_root / f"{row['case_id']}{a.suffix}"
            if (d / "result.json").exists():
                continue
            jobs.append(ex.submit(_one, row, q, d, fidelity, baseline))
        for f in as_completed(jobs):
            cid, final, rt = f.result()
            print(cid, "OK" if final else "FAIL", rt, flush=True)


if __name__ == "__main__":
    main()
