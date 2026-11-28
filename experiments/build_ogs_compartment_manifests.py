"""Manifests for the closed-compartment OGS campaign (v1).

* six closed-compartment sentinels: the S1 consequence-blind case of each
  architecture x regime cell with single-planar continuity (same selection rule
  as the open-reservoir sentinels; no reduced-model output used);
* a closed-compartment test set (40 per configuration) and twelve
  closed-compartment pool parts (30 per configuration), balanced conditional
  Halton points filtered only by the strict pre-operational margin g0 > 0.

The open-reservoir test set and pools of ogs_oracle_v1 are reused unchanged;
together they form the 18-configuration sub-GMB of the campaign.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import load_yaml_compatible
from paper1.gmb import Configuration
from paper1.scenario_generator import generate_scenarios
from build_ogs_oracle_manifests import rows_for, write
from prepare_ogs_sentinel import derive_fracture_property_mapping, derive_stress_mapping
from registry_lock import verify_lock


def closed_configurations(reg: dict) -> list[Configuration]:
    sub = reg["closed_sub_gmb"]
    return [Configuration(a, "closed_compartment", "single_planar", s)
            for a in sub["fault_hydraulic_architecture"] for s in sub["stress_regime"]]


def sentinel_rows(reg: dict) -> list[dict]:
    rows = list(csv.DictReader((ROOT / "numerical_gate" / "case_manifest.csv").open(encoding="utf-8")))
    out = []
    for a in reg["closed_sub_gmb"]["fault_hydraulic_architecture"]:
        for s in reg["closed_sub_gmb"]["stress_regime"]:
            sel = [r for r in rows if r["stratum"] == "S1_balanced_consequence_blind"
                   and r["structural_continuity"] == "single_planar"
                   and r["well_fault_relation"] == "closed_compartment"
                   and r["fault_hydraulic_architecture"] == a and r["stress_regime"] == s]
            if len(sel) != 1:
                raise ValueError(f"expected one sentinel for {a}/{s}, found {len(sel)}")
            row = {k: sel[0][k] for k in ("case_id", "configuration_id", "fault_hydraulic_architecture",
                                         "well_fault_relation", "structural_continuity", "stress_regime",
                                         "fault_dip_deg", "friction_coefficient", "cohesion_mpa",
                                         "reservoir_log10_permeability_m2", "fault_log10_transmissivity_m2",
                                         "initial_pressure_mpa", "horizontal_vertical_stress_ratio",
                                         "well_fault_distance_m", "injection_intensity_mpa")}
            row.update(derive_stress_mapping(row))
            row.update(derive_fracture_property_mapping(row))
            out.append(row)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_compartment_campaign_v1.yaml")
    p.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_compartment_campaign_v1.lock.json")
    p.add_argument("--out", type=Path, default=ROOT / "numerical_gate" / "ogs_compartment_v1")
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    reg = load_yaml_compatible(a.registry)
    cfgs = closed_configurations(reg)
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "sentinel_manifest.csv", sentinel_rows(reg))
    eps = float(reg["strict_initial_margin_epsilon_mpa"])
    test = generate_scenarios(cfgs, int(reg["test_per_configuration"]), skip=int(reg["test_skip"]),
                              minimum_initial_margin_mpa=eps)
    write(a.out / "test_manifest.csv", rows_for(test, "TC"))
    for r in range(int(reg["replicates"])):
        pool = generate_scenarios(cfgs, int(reg["pool_per_configuration"]),
                                  skip=int(reg["pool_skip_base"]) + r * int(reg["pool_stride"]),
                                  minimum_initial_margin_mpa=eps)
        write(a.out / f"pool_{r:02d}_manifest.csv", rows_for(pool, f"PC{r:02d}"))
    print("closed-compartment manifests written", len(test))


if __name__ == "__main__":
    main()
