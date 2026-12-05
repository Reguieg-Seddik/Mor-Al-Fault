"""Post-hoc analysis (not registered): recall against number of coupled runs.

For the three OpenGeoSys campaigns (open-reservoir ablation, closed
compartments, Smeaheia site), the selection orders stored by the frozen
campaigns are replayed at every batch step from the common start to the top
budget, and a margin-ranking arm is added: after the common start, the runs
with the smallest |M0-R margin| (site M0-R at Smeaheia), with the same
per-factor GP on the residual for prediction.  No new OpenGeoSys run is made.

Arms: zero-mean QMC, zero-mean Active-U, M0-R + QMC, M0-R + random,
M0-R + Active-U, M0-R + margin ranking.
Evaluation sets as in the campaigns: extended set (open reservoirs), closed
test runs (compartments), all test runs (site).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments"), str(ROOT / "site")]

from paper1.config_io import load_yaml_compatible
from paper1.mixed_gp import MixedGaussianProcess
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.scenario_generator import encode_scenarios

ARMS = ("balanced_qmc", "mor_al_fault", "m0r_qmc", "m0r_random", "m0r_active_u", "m0r_margin")
PRIOR = {"m0r_qmc", "m0r_random", "m0r_active_u", "m0r_margin"}


def recall(truth, pred):
    f = truth <= 0
    return float(np.sum((pred <= 0) & f) / max(np.sum(f), 1))


def margin_order(low, initial, top):
    sel = list(initial)
    s = set(sel)
    sel += [int(i) for i in np.argsort(np.abs(low), kind="stable") if int(i) not in s]
    return sel[:top]


def curves(xc, xk, y, low, ev_c, ev_k, ev_y, ev_low, orders, steps, ev):
    out = {}
    for arm, order in orders.items():
        vals = []
        for b in steps:
            idx = order[:b]
            if arm in PRIOR:
                gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], y[idx] - low[idx], evaluation_budget=ev)
                pred = ev_low + gp.predict(ev_c, ev_k)
            else:
                gp = MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], y[idx], evaluation_budget=ev)
                pred = gp.predict(ev_c, ev_k)
            vals.append(recall(ev_y, pred))
        out[arm] = vals
    return out


def ids_to_idx(ids, index):
    return [index[c] for c in ids]


def ablation(ev):
    from build_ogs_oracle_manifests import configurations
    from run_ogs_oracle_al import load_set
    reg = load_yaml_compatible(ROOT / "experiments" / "ogs_physics_ablation_v1.yaml")
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    cfgs = configurations(reg)
    root = ROOT / "numerical_gate" / "ogs_oracle_v1"
    res = json.loads((ROOT / "outputs" / "ogs_physics_ablation_v1_results.json").read_text())
    top = max(int(b) for b in reg["budgets"])
    stored = {r["replicate"]: r["selected_case_ids"] for r in res["raw_runs"] if r["budget"] == top}
    sets = {"test": load_set(root / "test_manifest.csv", root / "runs", "ogs", m0r)}
    for r in range(int(reg["replicates"])):
        sets[f"pool_{r:02d}"] = load_set(root / f"pool_{r:02d}_manifest.csv", root / "runs", "ogs", m0r)
    enc = {n: encode_scenarios(s[0], cfgs)[:2] for n, s in sets.items()}
    low = {n: np.asarray([m0r.evaluate(x).margin_mpa for x in s[0]]) for n, s in sets.items()}
    init, batch = int(reg["initial_design_size"]), int(reg["batch_size"])
    steps = list(range(init, top + 1, batch))
    reps = []
    for r in range(int(reg["replicates"])):
        own = f"pool_{r:02d}"
        scen, y, ids = sets[own]
        index = {c: i for i, c in enumerate(ids)}
        orders = {a: ids_to_idx(stored[r][a], index) for a in ARMS if a != "m0r_margin"}
        orders["m0r_margin"] = margin_order(low[own], orders["balanced_qmc"][:init], top)
        others = [n for n in sets if n != own]
        ev_c = np.vstack([enc[n][0] for n in others]); ev_k = np.vstack([enc[n][1] for n in others])
        ev_y = np.concatenate([sets[n][1] for n in others]); ev_low = np.concatenate([low[n] for n in others])
        reps.append(curves(*enc[own], y, low[own], ev_c, ev_k, ev_y, ev_low, orders, steps, ev))
        print("ablation", r, flush=True)
    return {"steps": steps, "replicates": reps, "evaluation": "extended set", "failures": int(np.sum(ev_y <= 0))}


def compartment(ev):
    from run_ogs_compartment_al import combine, configurations18
    from run_ogs_oracle_al import load_set
    reg = load_yaml_compatible(ROOT / "experiments" / "ogs_compartment_campaign_v1.yaml")
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    cfgs = configurations18(reg)
    o_root, c_root = ROOT / "numerical_gate" / "ogs_oracle_v1", ROOT / "numerical_gate" / "ogs_compartment_v1"
    res = json.loads((ROOT / "outputs" / "ogs_compartment_campaign_v1_results.json").read_text())
    top = max(int(b) for b in reg["budgets"])
    stored = {r["replicate"]: r["selected_case_ids"] for r in res["raw_runs"] if r["budget"] == top}
    test = combine(load_set(o_root / "test_manifest.csv", o_root / "runs", "ogs", m0r),
                   load_set(c_root / "test_manifest.csv", c_root / "runs", "ogs", m0r))
    closed = np.asarray([s.configuration.well_fault_relation == "closed_compartment" for s in test[0]])
    t_c, t_k, _ = encode_scenarios(test[0], cfgs)
    t_low = np.asarray([m0r.evaluate(s).margin_mpa for s in test[0]])
    init, batch = int(reg["initial_design_size"]), int(reg["batch_size"])
    steps = list(range(init, top + 1, batch))
    reps = []
    for r in range(int(reg["replicates"])):
        scen, y, ids = combine(load_set(o_root / f"pool_{r:02d}_manifest.csv", o_root / "runs", "ogs", m0r),
                               load_set(c_root / f"pool_{r:02d}_manifest.csv", c_root / "runs", "ogs", m0r))
        xc, xk, _ = encode_scenarios(scen, cfgs)
        low = np.asarray([m0r.evaluate(s).margin_mpa for s in scen])
        index = {c: i for i, c in enumerate(ids)}
        orders = {a: ids_to_idx(stored[r][a], index) for a in ARMS if a != "m0r_margin"}
        orders["m0r_margin"] = margin_order(low, orders["balanced_qmc"][:init], top)
        reps.append(curves(xc, xk, y, low, t_c[closed], t_k[closed], test[1][closed], t_low[closed], orders, steps, ev))
        print("compartment", r, flush=True)
    return {"steps": steps, "replicates": reps, "evaluation": "closed-compartment test runs",
            "failures": int(np.sum(test[1][closed] <= 0))}


def site(ev):
    from run_site_al import encode, load
    from site_gmb import configurations
    from site_m0r import site_m0r
    reg = json.loads((ROOT / "experiments" / "smeaheia_site_campaign_v1.yaml").read_text())
    m = site_m0r()
    cfgs = configurations()
    M, runs = ROOT / "site" / "manifests", ROOT / "site" / "runs"
    res = json.loads((ROOT / "site" / "outputs" / "smeaheia_site_campaign_v1_results.json").read_text())
    top = max(int(b) for b in reg["budgets"])
    stored = {r["replicate"]: r["selected_case_ids"] for r in res["raw_runs"] if r["budget"] == top}
    t_s, t_y, _ = load(M / "test_manifest.csv", runs, "ogs", m)
    t_c, t_k = encode(t_s, cfgs)
    t_low = np.asarray([m.evaluate(s).margin_mpa for s in t_s])
    init, batch = int(reg["initial_design_size"]), int(reg["batch_size"])
    steps = list(range(init, top + 1, batch))
    reps = []
    for r in range(int(reg["replicates"])):
        scen, y, ids = load(M / f"pool_{r:02d}_manifest.csv", runs, "ogs", m)
        xc, xk = encode(scen, cfgs)
        low = np.asarray([m.evaluate(s).margin_mpa for s in scen])
        index = {c: i for i, c in enumerate(ids)}
        orders = {a: ids_to_idx(stored[r][a], index) for a in ARMS if a != "m0r_margin"}
        orders["m0r_margin"] = ids_to_idx(stored[r]["m0r_physics_only"], index)
        reps.append(curves(xc, xk, y, low, t_c, t_k, t_y, t_low, orders, steps, ev))
        print("site", r, flush=True)
    return {"steps": steps, "replicates": reps, "evaluation": "all site test runs", "failures": int(np.sum(t_y <= 0))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--campaign", choices=("ablation", "compartment", "site"), required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    out = {"ablation": ablation, "compartment": compartment, "site": site}[a.campaign](50)
    reps = out["replicates"]
    out["mean"] = {arm: np.mean([r[arm] for r in reps], axis=0).round(4).tolist() for arm in ARMS}
    out["status"] = "posthoc_not_registered"
    a.output.write_text(json.dumps(out, indent=1))
    print(json.dumps({"steps": out["steps"], "mean": out["mean"]}))


if __name__ == "__main__":
    main()
