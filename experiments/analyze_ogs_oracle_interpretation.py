"""Interpretation diagnostics on the OGS-oracle campaign (post hoc, descriptive).

1. Per-factor transfer correlations exp(-phi_k) of the per-factor GP fitted to
   the 480 independent OGS test runs (200 likelihood evaluations), with the
   same fit on the M0-R residual, and the LVGP latent positions for contrast.
2. Allocation of Active-U evaluations (beyond the common initial design) per
   configuration, compared with the OGS failure prevalence per configuration.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json, load_yaml_compatible
from paper1.gmb import DIMENSION_ORDER
from paper1.latent_gp import LatentVariableGaussianProcess
from paper1.mixed_gp import MixedGaussianProcess
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.scenario_generator import encode_scenarios
from build_ogs_oracle_manifests import configurations
from run_ogs_oracle_al import load_set

CAMPAIGN = ROOT / "numerical_gate" / "ogs_oracle_v1"


def main() -> None:
    out = ROOT / "numerical_gate" / "ogs_oracle_v1_interpretation_analysis.json"
    if out.exists():
        raise FileExistsError(out)
    reg = load_yaml_compatible(ROOT / "experiments" / "ogs_oracle_campaign_v1.yaml")
    cal = json.loads((ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json").read_text())
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    cfgs = configurations(reg)
    s, y, ids = load_set(CAMPAIGN / "test_manifest.csv", CAMPAIGN / "runs", "ogs", m0r)
    xc, xk, codebook = encode_scenarios(s, cfgs)
    prior = np.asarray([m0r.evaluate(v).margin_mpa for v in s])
    result = {"n": len(y), "codebook": codebook, "factors": list(DIMENSION_ORDER)}
    for label, target in (("ogs_margin", y), ("ogs_minus_m0r", y - prior)):
        gp = MixedGaussianProcess.fit_factor_budgeted(xc, xk, target, evaluation_budget=200)
        pen = np.asarray(gp.category_penalty, dtype=float)
        result[label] = {"lengthscale": float(gp.lengthscale),
                         "transfer_correlation": {f: float(np.exp(-p)) for f, p in zip(DIMENSION_ORDER, pen)
                                                  if len(np.unique(xk[:, DIMENSION_ORDER.index(f)])) > 1}}
    levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
    lv = LatentVariableGaussianProcess.fit_budgeted(xc, xk, y, category_levels=levels, evaluation_budget=200)
    result["lvgp_latent_positions"] = {f: np.asarray(e).tolist() for f, e in zip(DIMENSION_ORDER, lv.embeddings)}
    result["lvgp_level_distances"] = {f: [[float(np.linalg.norm(np.asarray(e)[i] - np.asarray(e)[j])) for j in range(len(e))] for i in range(len(e))]
                                      for f, e in zip(DIMENSION_ORDER, lv.embeddings)}
    # allocation
    al = json.loads((ROOT / "outputs" / "ogs_oracle_al_v1_results.json").read_text())
    top = max(int(b) for b in reg["budgets"])
    alloc = {}
    prevalence = {}
    for r in range(int(reg["replicates"])):
        rows = {row["case_id"]: row for row in csv.DictReader((CAMPAIGN / f"pool_{r:02d}_manifest.csv").open())}
        for cid, row in rows.items():
            p = CAMPAIGN / "runs" / cid / "result.json"
            if p.exists():
                res = json.loads(p.read_text())
                if res.get("ogs_final"):
                    prevalence.setdefault(row["configuration_id"], []).append(res["ogs_final"]["patch100_minimum_margin_mpa"] <= 0)
        run = next(x for x in al["raw_runs"] if x["replicate"] == r and x["budget"] == top)
        for method in ("mor_al_fault", "balanced_qmc", "mor_al_fault_m0r"):
            for cid in run["selected_case_ids"][method][int(reg["initial_design_size"]):]:
                alloc.setdefault(method, {}).setdefault(rows[cid]["configuration_id"], 0)
                alloc[method][rows[cid]["configuration_id"]] += 1
    n_extra = int(reg["replicates"]) * (top - int(reg["initial_design_size"]))
    result["allocation_share"] = {m: {c: v / n_extra for c, v in d.items()} for m, d in alloc.items()}
    result["pool_prevalence_by_configuration"] = {c: float(np.mean(v)) for c, v in prevalence.items()}
    dump_json(out, {"status": "ogs_oracle_v1_interpretation", "result": result})
    print(json.dumps({k: v for k, v in result.items() if k != "lvgp_latent_positions"}, indent=1))


if __name__ == "__main__":
    main()
