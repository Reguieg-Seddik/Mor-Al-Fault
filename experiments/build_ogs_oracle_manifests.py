"""Consequence-blind manifests for the OGS-oracle campaign (v1).

OGS-representable sub-GMB: every hydraulic architecture x {distal, proximal}
x stress regime with single-planar continuity (12 configurations).  Closed
compartments (no-flow compartment boundaries) and segmented or relay
geometries (several embedded fractures) are not represented by the current
OGS model and are excluded.  Points are balanced conditional Halton points
filtered only by the strict pre-operational margin (g0 > 0), exactly as in the
synthetic campaigns; no operational output is used.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import load_yaml_compatible
from paper1.gmb import Configuration
from paper1.scenario_generator import CONTINUOUS_NAMES, generate_scenarios
from prepare_ogs_sentinel import derive_fracture_property_mapping, derive_stress_mapping
from registry_lock import verify_lock


def configurations(reg: dict) -> list[Configuration]:
    sub = reg["sub_gmb"]
    return [Configuration(a, w, "single_planar", s)
            for a in sub["fault_hydraulic_architecture"]
            for w in sub["well_fault_relation"]
            for s in sub["stress_regime"]]


def rows_for(scenarios, prefix: str) -> list[dict]:
    out = []
    for i, s in enumerate(scenarios):
        c = s.configuration
        row = {"case_id": f"{prefix}-{i:04d}", "configuration_id": c.identifier,
               "fault_hydraulic_architecture": c.fault_hydraulic_architecture,
               "well_fault_relation": c.well_fault_relation,
               "structural_continuity": c.structural_continuity, "stress_regime": c.stress_regime}
        for k in CONTINUOUS_NAMES:
            row[k] = getattr(s, k)
        row.update(derive_stress_mapping({k: str(v) for k, v in row.items()}))
        row.update(derive_fracture_property_mapping({k: str(v) for k, v in row.items()}))
        out.append(row)
    return out


def write(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_oracle_campaign_v1.yaml")
    p.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_oracle_campaign_v1.lock.json")
    p.add_argument("--out", type=Path, default=ROOT / "numerical_gate" / "ogs_oracle_v1")
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    reg = load_yaml_compatible(a.registry)
    cfgs = configurations(reg)
    a.out.mkdir(parents=True, exist_ok=True)
    eps = float(reg["strict_initial_margin_epsilon_mpa"])
    test = generate_scenarios(cfgs, int(reg["test_per_configuration"]), skip=int(reg["test_skip"]),
                              minimum_initial_margin_mpa=eps)
    write(a.out / "test_manifest.csv", rows_for(test, "T"))
    for r in range(int(reg["replicates"])):
        pool = generate_scenarios(cfgs, int(reg["pool_per_configuration"]),
                                  skip=int(reg["pool_skip_base"]) + r * int(reg["pool_stride"]),
                                  minimum_initial_margin_mpa=eps)
        write(a.out / f"pool_{r:02d}_manifest.csv", rows_for(pool, f"P{r:02d}"))
    print("manifests written", len(test))


if __name__ == "__main__":
    main()
