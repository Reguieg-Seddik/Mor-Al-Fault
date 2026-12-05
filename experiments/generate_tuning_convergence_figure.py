"""Paired recall versus GP tuning allowance for the five harmonized methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

METHODS = [
    ("minimal_active_u", "Active-U, per-factor GP", "#2a78d6", "o"),
    ("lvgp_active_u", "LVGP Active-U", "#eb6834", "s"),
    ("factor_sur", "Approximate SUR", "#1baf7a", "D"),
    ("random_continuation", "Random continuation", "#eda100", "^"),
    ("balanced_qmc", "Balanced QMC", "#e87ba4", "v"),
]
INK = "#2b2b2b"
MUTED = "#8a8a85"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text(encoding="utf-8"))["result"]
    allowances = result["allowances"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, budget in zip(axes, (150, 300)):
        block = result[f"B{budget}"]
        for key, label, color, marker in METHODS:
            values = [block[str(t)]["pooled_recall"][key] for t in allowances]
            ax.plot(allowances, values, color=color, lw=2, marker=marker, ms=7,
                    mec="white", mew=1.2, label=label)
        ax.axvline(50, color=MUTED, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xticks(allowances)
        ax.set_xticklabels([str(t) for t in allowances])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"({'a' if budget == 150 else 'b'}) B = {budget}", fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Marginal-likelihood evaluations (log scale)", fontsize=9, color=INK)
        ax.grid(axis="y", color="#e6e6e2", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=INK)
    axes[0].set_ylabel("Pooled held-out recall", fontsize=9, color=INK)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
