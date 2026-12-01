"""Resumable batch runner for the Smeaheia site campaign (failures recorded, never dropped)."""
from __future__ import annotations
import argparse, csv, json, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "site"), str(ROOT / "experiments")]
from registry_lock import verify_lock

REG = ROOT / "experiments" / "smeaheia_site_campaign_v1.yaml"
LOCK = ROOT / "experiments" / "smeaheia_site_campaign_v1.lock.json"


def upper_q(row):
    return min(9.0, float(row["horizontal_total_stress_mpa_compression_positive"]) - float(row["initial_pressure_mpa"]) - 0.1)


def _one(row, q, d, fid):
    from site_runner import run_case
    try:
        r = run_case(row, q, directory=d, mesh_scale=float(fid["mesh_scale"]),
                     output_times_s=[float(x) for x in fid["output_times_s"]],
                     stage_repeats=[int(x) for x in fid["stage_repeats"]], ramp_seconds=float(fid["ramp_seconds"]))
        return row["case_id"], r.get("ogs_final"), r.get("runtime_seconds")
    except Exception as exc:
        d.mkdir(parents=True, exist_ok=True)
        (d / "error.txt").write_text(repr(exc), encoding="utf-8")
        return row["case_id"], None, repr(exc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--fidelity", default="screening_fidelity")
    p.add_argument("--upper", action="store_true")
    p.add_argument("--suffix", default="")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    verify_lock(REG, LOCK)
    fid = json.loads(REG.read_text())[a.fidelity]
    rows = list(csv.DictReader(a.manifest.open(encoding="utf-8")))
    with ProcessPoolExecutor(a.workers) as ex:
        jobs = []
        for row in rows:
            d = a.output_root / f"{row['case_id']}{a.suffix}"
            if (d / "result.json").exists():
                continue
            q = upper_q(row) if a.upper else float(row["injection_intensity_mpa"])
            jobs.append(ex.submit(_one, row, q, d, fid))
        for f in as_completed(jobs):
            cid, fin, rt = f.result()
            print(cid, "OK" if fin else "FAIL", rt, flush=True)


if __name__ == "__main__":
    main()
