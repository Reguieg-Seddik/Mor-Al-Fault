"""Paired contrasts of the OGS physics-prior ablation (post-hoc analysis code).

Primary (registry): m0r_active_u minus m0r_qmc, held-out recall at B = 72 on
the extended held-out set, 12 paired replicates, exact two-sided sign-flip
test (4096 patterns) and paired bootstrap (50000 resamples). Secondary
contrasts are descriptive. Output is never overwritten.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json, load_yaml_compatible
from registry_lock import verify_lock
from run_confirmatory_study import paired_bootstrap_interval

ARMS = ("balanced_qmc", "random_continuation", "mor_al_fault", "lvgp_active_u",
        "m0r_qmc", "m0r_random", "m0r_active_u", "m0r_lvgp_active_u")
METRICS = ("recall", "precision", "f1", "rmse_margin_mpa", "selected_failures")
CONTRASTS = [
    ("m0r_active_u", "m0r_qmc"),            # primary at B = 72, extended, recall
    ("m0r_active_u", "m0r_random"),
    ("m0r_active_u", "m0r_lvgp_active_u"),
    ("m0r_active_u", "M0-R screen"),
    ("m0r_active_u", "mor_al_fault"),
    ("m0r_qmc", "M0-R screen"),
    ("m0r_random", "M0-R screen"),
    ("m0r_lvgp_active_u", "M0-R screen"),
    ("mor_al_fault", "balanced_qmc"),
    ("mor_al_fault", "random_continuation"),
    ("mor_al_fault", "lvgp_active_u"),
]


def sign_flip_p(d):
    d = np.asarray(d, dtype=float)
    obs = abs(d.mean())
    count = 0
    for signs in itertools.product((1, -1), repeat=len(d)):
        count += abs((d * np.asarray(signs)).mean()) >= obs - 1e-12
    return count / 2 ** len(d)


def value(row, scope, arm, metric):
    if arm == "M0-R screen":
        s = row["screens_without_ogs"][scope]["M0-R"]
        return float(s.get(metric, 0.0))
    return float(row[f"methods_{scope}"][arm][metric])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--registry", type=Path, default=ROOT / "experiments" / "ogs_physics_ablation_v1.yaml")
    p.add_argument("--lock", type=Path, default=ROOT / "experiments" / "ogs_physics_ablation_v1.lock.json")
    p.add_argument("--results", type=Path, default=ROOT / "outputs" / "ogs_physics_ablation_v1_results.json")
    p.add_argument("--output", type=Path, default=ROOT / "numerical_gate" / "ogs_physics_ablation_v1_analysis.json")
    a = p.parse_args()
    verify_lock(a.registry.resolve(), a.lock.resolve())
    if a.output.exists():
        raise FileExistsError(a.output)
    reg = load_yaml_compatible(a.registry)
    d = json.loads(a.results.read_text(encoding="utf-8"))
    seed = int(reg["analysis"]["bootstrap_seed"])
    out = {"missing_runs": d["missing_runs"], "scopes": {}}
    for scope in ("extended", "test"):
        sblock = {}
        for b in reg["budgets"]:
            rows = sorted([r for r in d["raw_runs"] if int(r["budget"]) == int(b)], key=lambda r: r["replicate"])
            block = {
                "n_replicates": len(rows),
                "held_out_size": [r["extended_size"] for r in rows] if scope == "extended" else None,
                "held_out_failures": [r["extended_failures"] for r in rows] if scope == "extended" else None,
                "mean": {m: {k: float(np.mean([value(r, scope, m, k) for r in rows])) for k in METRICS} for m in ARMS},
                "per_replicate_recall": {m: [value(r, scope, m, "recall") for r in rows] for m in ARMS},
                "screens_without_ogs": {
                    n: {k: float(np.mean([r["screens_without_ogs"][scope][n][k] for r in rows]))
                        for k in ("recall", "precision", "f1")} for n in ("M0", "M0-R")},
                "wins_over_m0r_screen_recall": {m: int(sum(value(r, scope, m, "recall") > value(r, scope, "M0-R screen", "recall") for r in rows)) for m in ARMS},
                "contrasts": {},
            }
            for x, y in CONTRASTS:
                for metric in ("recall", "precision", "f1"):
                    diff = np.asarray([value(r, scope, x, metric) - value(r, scope, y, metric) for r in rows])
                    block["contrasts"][f"{x} minus {y} | {metric}"] = {
                        "mean": float(diff.mean()), "per_replicate": diff.tolist(),
                        "positive": int(np.sum(diff > 0)), "zero": int(np.sum(diff == 0)), "negative": int(np.sum(diff < 0)),
                        "paired_bootstrap_95": paired_bootstrap_interval(diff, resamples=50000, seed=seed),
                        "exact_sign_flip_p": sign_flip_p(diff)}
                    seed += 1
            sblock[str(b)] = block
        out["scopes"][scope] = sblock
    prim = out["scopes"]["extended"]["72"]["contrasts"]["m0r_active_u minus m0r_qmc | recall"]
    out["primary"] = {"contrast": "m0r_active_u minus m0r_qmc | recall | B = 72 | extended", **prim,
                      "met": bool(prim["exact_sign_flip_p"] < 0.05 and (prim["paired_bootstrap_95"][0] > 0 or prim["paired_bootstrap_95"][1] < 0))}
    dump_json(a.output, {"status": "ogs_physics_ablation_v1_analysis", "result": out})
    ext = out["scopes"]["extended"]
    for b in ("48", "72"):
        print(f"--- extended B = {b}")
        for m in ARMS:
            mm = ext[b]["mean"][m]
            print(f"{m:22s} recall {mm['recall']:.3f} prec {mm['precision']:.3f} f1 {mm['f1']:.3f} sel {mm['selected_failures']:.1f}")
        print("screens", ext[b]["screens_without_ogs"])
        for k, c in ext[b]["contrasts"].items():
            if k.endswith("recall") or k.endswith("f1"):
                print(f"{k:55s} {c['mean']:+.4f} {c['paired_bootstrap_95']} p={c['exact_sign_flip_p']:.4f} +{c['positive']}/0{c['zero']}/-{c['negative']}")
    print("PRIMARY", out["primary"]["mean"], out["primary"]["paired_bootstrap_95"], out["primary"]["exact_sign_flip_p"], "met" if out["primary"]["met"] else "not met")


if __name__ == "__main__":
    main()
