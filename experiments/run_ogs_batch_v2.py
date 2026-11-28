"""Run OGS cases with ogs_case_runner_v2 (closed compartment, extra patch sizes).

The fidelity block ("screening_fidelity" or "production_fidelity") is read from
a locked registry; resumable (finished cases are skipped).  With --upper the
injection is the registry's upper bound instead of the manifest value.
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


def _one(row, q, directory, fidelity, baseline, compartment):
    from ogs_case_runner_v2 import run_case
    try:
        r = run_case(row, q, directory=directory, mesh_scale=float(fidelity["mesh_scale"]),
                     output_times_s=[float(x) for x in fidelity["output_times_s"]],
                     stage_repeats=[int(x) for x in fidelity["stage_repeats"]],
                     ramp_seconds=float(fidelity["ramp_seconds"]), baseline=baseline,
                     compartment=compartment)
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
    p.add_argument("--fidelity", choices=("screening_fidelity", "production_fidelity"), default="screening_fidelity")
    p.add_argument("--compartment", action="store_true")
    p.add_argument("--upper", action="store_true")
    p.add_argument("--suffix", default="")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    reg = load_yaml_compatible(a.registry)
    fidelity = reg[a.fidelity]
    baseline = json.loads((ROOT / "numerical_gate" / "ogs_sentinel_baseline_v0.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(a.manifest.open(encoding="utf-8")))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        jobs = []
        for row in rows:
            q = float(reg["upper_injection_mpa"]) if a.upper else float(row["injection_intensity_mpa"])
            d = a.output_root / f"{row['case_id']}{a.suffix}"
            if (d / "result.json").exists():
                continue
            jobs.append(ex.submit(_one, row, q, d, fidelity, baseline, a.compartment))
        for f in as_completed(jobs):
            cid, final, rt = f.result()
            print(cid, "OK" if final else "FAIL", rt, flush=True)


if __name__ == "__main__":
    main()
