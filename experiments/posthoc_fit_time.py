"""Post-hoc (not registered): wall time of one GP fit, per-factor GP (50 evaluations) vs LVGP (200),
on the first 72 runs selected by M0-R + Active-U in replicate 0 of the open-reservoir ablation
(the residual OGS - M0-R), single thread, median of 5 repeats."""
import json, sys, time, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from paper1.config_io import load_yaml_compatible
from paper1.latent_gp import LatentVariableGaussianProcess
from paper1.mixed_gp import MixedGaussianProcess
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.scenario_generator import encode_scenarios
from build_ogs_oracle_manifests import configurations
from run_ogs_oracle_al import load_set
reg = load_yaml_compatible(ROOT / "experiments" / "ogs_physics_ablation_v1.yaml")
cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
root = ROOT / "numerical_gate" / "ogs_oracle_v1"
scen, y, ids = load_set(root / "pool_00_manifest.csv", root / "runs", "ogs", m0r)
xc, xk, _ = encode_scenarios(scen, configurations(reg))
res = json.loads((ROOT / "outputs" / "ogs_physics_ablation_v1_results.json").read_text())["raw_runs"]
sel = next(r for r in res if r["replicate"] == 0 and r["budget"] == 72)["selected_case_ids"]["m0r_active_u"]
idx = [ids.index(c) for c in sel]
r = y[idx] - np.array([m0r.evaluate(scen[i]).margin_mpa for i in idx])
levels = tuple(int(np.max(xk[:, f])) + 1 for f in range(xk.shape[1]))
def t(f):
    ts = []
    for _ in range(5):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))
a = t(lambda: MixedGaussianProcess.fit_factor_budgeted(xc[idx], xk[idx], r, evaluation_budget=50))
b = t(lambda: LatentVariableGaussianProcess.fit_budgeted(xc[idx], xk[idx], r, category_levels=levels, evaluation_budget=200))
out = {"status": "posthoc_not_registered", "n_runs": len(idx), "per_factor_gp_50_eval_s": a, "lvgp_200_eval_s": b, "ratio": b / a}
(ROOT / "outputs" / "posthoc" / "fit_time.json").write_text(json.dumps(out, indent=1)); print(out)
