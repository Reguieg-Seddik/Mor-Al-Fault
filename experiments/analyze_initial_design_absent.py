"""Post-review paired analysis for failures in initially absent configurations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import dump_json
from run_confirmatory_study import paired_bootstrap_interval, sign_flip_pvalue


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "outputs" / "initial_design_sensitivity_v1_results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "initial_design_absent_postreview_analysis_v1.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite analysis: {args.output}")
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    comparators = ("balanced_qmc", "random_continuation", "lvgp_active_u", "factor_sur")
    contrasts: dict[str, object] = {}
    seed = 20261109
    for budget in (150, 300):
        rows = [row for row in payload["raw_runs"] if row["d0"] == 30 and row["budget"] == budget]
        for comparator in comparators:
            differences = np.asarray([
                float(row["methods"]["active_u"]["absent_configuration_recall"])
                - float(row["methods"][comparator]["absent_configuration_recall"])
                for row in rows
            ])
            key = f"D0_30_B{budget}_active_u_minus_{comparator}_absent_configuration_recall"
            contrasts[key] = {
                "n": len(differences),
                "mean_difference": float(np.mean(differences)),
                "paired_bootstrap_95_interval": paired_bootstrap_interval(differences, resamples=50000, seed=seed),
                "two_sided_sign_flip_pvalue": sign_flip_pvalue(differences, permutations=200000, seed=seed + 1000),
            }
            seed += 1
    dump_json(
        args.output,
        {
            "status": "complete_post_review_analysis",
            "source": str(args.input.relative_to(ROOT)).replace("\\", "/"),
            "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "scope": "paired absent-configuration recall contrasts requested after review",
            "multiplicity": "unadjusted descriptive intervals",
            "contrasts": contrasts,
        },
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
