"""Pooled recall versus number of reference evaluations (budget-curve campaign)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = [
    ("minimal_active_u", "Active-U, per-factor GP", "#2a78d6", "o"),
    ("lvgp_active_u", "LVGP Active-U", "#eb6834", "s"),
    ("factor_sur", "Approximate SUR", "#1baf7a", "D"),
    ("random_continuation", "Random continuation", "#eda100", "^"),
    ("balanced_qmc", "Balanced QMC", "#e87ba4", "v"),
]
INK, MUTED = "#2b2b2b", "#8a8a85"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text(encoding="utf-8"))["result"]
    budgets = result["budgets"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for key, label, color, marker in METHODS:
        ax.plot(budgets, result["pooled_mean_recall"][key], color=color, lw=2, marker=marker,
                ms=6, mec="white", mew=1.0, label=label)
    for target in (0.75, 0.80):
        ax.axhline(target, color=MUTED, lw=0.9, ls="--")
        ax.text(budgets[-1], target + 0.002, f"target recall {target:.2f}", va="bottom", ha="right", fontsize=8, color=MUTED)
    ax.set_xlabel("Reference evaluations (including the 90-point initial design)", fontsize=9, color=INK)
    ax.set_ylabel("Pooled held-out recall", fontsize=9, color=INK)
    ax.grid(axis="y", color="#e6e6e2", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.0))
    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
