"""Re-evaluate the 12 production-mesh sentinel runs with the patch metric.

Reads the retained final-time VTU of each run; no simulation is repeated.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from ogs_patch_metric import patch_metrics


def main() -> None:
    out = ROOT / "numerical_gate" / "ogs_sentinel_campaign_v1_patch_metric.json"
    if out.exists():
        raise FileExistsError(out)
    rows = {r["case_id"]: r for r in csv.DictReader((ROOT / "numerical_gate" / "ogs_sentinel_manifest.csv").open())}
    runs = json.loads((ROOT / "numerical_gate" / "ogs_sentinel_campaign_v1_analysis.json").read_text())["runs"]
    res = []
    for r in runs:
        d = ROOT / "numerical_gate" / "sentinel_campaign_v1" / f"{r['case_id']}_{r['level']}"
        vtu = next(d.glob("*_ts_88_t_63115200.000000.vtu"))
        m = patch_metrics(vtu, rows[r["case_id"]])
        res.append({"case_id": r["case_id"], "level": r["level"], "injection_intensity_mpa": r["injection_intensity_mpa"],
                    **m, "m0_margin_mpa": r["m0_margin_mpa"], "m0_pressure_increase_mpa": r["m0_pressure_increase_mpa"],
                    "m0_initial_margin_mpa": r["m0_initial_margin_mpa"]})
    out.write_text(json.dumps({"status": "sentinel_patch_metric_v1", "metric": "minimum over the fault of the 100 m patch-averaged Coulomb margin (50 m as sensitivity)", "runs": res}, indent=2) + "\n")
    print("written")


if __name__ == "__main__":
    main()
