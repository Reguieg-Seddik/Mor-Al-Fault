"""Inferential analysis of the frozen secondary factorial ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper1.config_io import dump_json

EXPECTED_INPUT_SHA256 = "E02257FC42A8154D710490C9DA5DBB87728A375BBE14256B908B01D1F9389F6C"
CONTRASTS = (
    ("cca_strict_minus_raw", "cca", "strict_preoperational_g0_gt_0", "raw_defined_domain"),
    ("stratified_minus_unstratified", "initial_design", "morphology_stratified", "unstratified"),
    ("active_u_minus_random", "selection", "active_u", "random"),
    ("diversity_minus_active_u", "selection", "active_u_diversity", "active_u"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "outputs" / "factorial_ablation_v1_results.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "factorial_ablation_v1_analysis.json",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=50000)
    parser.add_argument("--sign-flip-permutations", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=20261321)
    return parser.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def describe(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def paired_bootstrap_interval(values: np.ndarray, *, resamples: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=float)
    for start in range(0, resamples, 2000):
        count = min(2000, resamples - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        means[start : start + count] = np.mean(values[indices], axis=1)
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


def two_sided_sign_flip_pvalue(
    values: np.ndarray, *, permutations: int, seed: int
) -> float:
    observed = abs(float(np.mean(values)))
    rng = np.random.default_rng(seed)
    exceedances = 0
    completed = 0
    while completed < permutations:
        count = min(5000, permutations - completed)
        signs = rng.choice((-1.0, 1.0), size=(count, len(values)))
        permuted = np.abs(np.mean(signs * values, axis=1))
        exceedances += int(np.sum(permuted >= observed - 1.0e-15))
        completed += count
    return (exceedances + 1.0) / (permutations + 1.0)


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get)
    count = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, key in enumerate(ordered):
        candidate = min(1.0, (count - rank) * pvalues[key])
        running = max(running, candidate)
        adjusted[key] = running
    return adjusted


def instance_contrast(
    records: list[dict[str, object]],
    *,
    factor: str,
    positive: str,
    negative: str,
    metric: str,
) -> float:
    positive_values = [
        float(record["metrics"][metric])
        for record in records
        if record[factor] == positive
    ]
    negative_values = [
        float(record["metrics"][metric])
        for record in records
        if record[factor] == negative
    ]
    if not positive_values or not negative_values:
        raise RuntimeError(f"Empty contrast level for {factor}: {positive} minus {negative}")
    return float(np.mean(positive_values) - np.mean(negative_values))


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite analysis output: {args.output}")
    if sha256(args.input) != EXPECTED_INPUT_SHA256:
        raise RuntimeError("Frozen factorial-ablation input hash mismatch")
    source = json.loads(args.input.read_text(encoding="utf-8"))
    if source["status"] != "complete_frozen_secondary_factorial_ablation":
        raise RuntimeError("Input is not the complete frozen factorial ablation")

    raw = source["raw_runs"]
    grouped: dict[tuple[str, int, int], list[dict[str, object]]] = defaultdict(list)
    for record in raw:
        grouped[
            (str(record["benchmark"]), int(record["budget"]), int(record["repeat"]))
        ].append(record)

    results: dict[str, object] = {}
    raw_contrasts: list[dict[str, object]] = []
    pvalues: dict[str, float] = {}
    analysis_index = 0
    for benchmark in ("M1", "M2"):
        results[benchmark] = {}
        for budget in (150, 300):
            results[benchmark][str(budget)] = {}
            repeats = sorted(
                repeat
                for candidate_benchmark, candidate_budget, repeat in grouped
                if candidate_benchmark == benchmark and candidate_budget == budget
            )
            for contrast_name, factor, positive, negative in CONTRASTS:
                values = np.asarray(
                    [
                        instance_contrast(
                            grouped[(benchmark, budget, repeat)],
                            factor=factor,
                            positive=positive,
                            negative=negative,
                            metric="recall",
                        )
                        for repeat in repeats
                    ]
                )
                key = f"{benchmark}|{budget}|{contrast_name}"
                pvalue = two_sided_sign_flip_pvalue(
                    values,
                    permutations=args.sign_flip_permutations,
                    seed=args.seed + 1000 + analysis_index,
                )
                pvalues[key] = pvalue
                results[benchmark][str(budget)][contrast_name] = {
                    **describe(values),
                    "paired_bootstrap_95_interval": paired_bootstrap_interval(
                        values,
                        resamples=args.bootstrap_resamples,
                        seed=args.seed + analysis_index,
                    ),
                    "two_sided_sign_flip_pvalue_unadjusted": pvalue,
                    "instance_count": len(values),
                }
                for repeat, value in zip(repeats, values):
                    raw_contrasts.append(
                        {
                            "benchmark": benchmark,
                            "budget": budget,
                            "repeat": repeat,
                            "contrast": contrast_name,
                            "recall_difference": float(value),
                        }
                    )
                analysis_index += 1

    adjusted = holm_adjust(pvalues)
    for key, adjusted_pvalue in adjusted.items():
        benchmark, budget, contrast_name = key.split("|")
        results[benchmark][budget][contrast_name][
            "holm_adjusted_pvalue_across_16_tests"
        ] = adjusted_pvalue

    output = {
        "status": "complete_posthoc_inference_for_frozen_secondary_ablation",
        "scope": (
            "Paired recall contrasts with unadjusted percentile-bootstrap intervals "
            "and Holm-adjusted two-sided sign-flip p-values across 16 secondary tests"
        ),
        "confirmatory_role": False,
        "input": str(args.input.resolve()),
        "input_sha256": sha256(args.input),
        "bootstrap_resamples": args.bootstrap_resamples,
        "sign_flip_permutations": args.sign_flip_permutations,
        "seed": args.seed,
        "summary": results,
        "raw_instance_contrasts": raw_contrasts,
    }
    dump_json(args.output, output)
    significant = [
        key for key, value in adjusted.items() if value < 0.05
    ]
    print(
        f"completed 16 contrasts; Holm-significant={len(significant)}: "
        + ", ".join(significant)
    )


if __name__ == "__main__":
    main()
