"""Forest plot of harmonized Active-U-minus-comparator recall contrasts.

Left panel: minimal_method_campaign_v1 (12 likelihood evaluations).
Right panel: minimal_method_campaign_v2_tuning50 (50 likelihood evaluations).
Reads only merged, frozen result JSON files; performs no new computation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMPARATORS = [
    ("balanced_qmc", "Balanced QMC"),
    ("random_continuation", "Random continuation"),
    ("factor_sur", "Approximate SUR"),
    ("lvgp_active_u", "LVGP Active-U"),
]
BUDGETS = [(150, "#2a78d6", "o", -0.12), (300, "#eb6834", "s", 0.12)]
INK = "#2b2b2b"
MUTED = "#8a8a85"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["secondary_contrasts"]


def panel(ax, contrasts: dict, title: str) -> None:
    for budget, color, marker, offset in BUDGETS:
        for row, (key, _) in enumerate(COMPARATORS):
            c = contrasts[f"B{budget}_minimal_active_u_minus_{key}_recall"]
            lo, hi = c["bootstrap_95_interval"]
            y = row + offset
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(c["mean_difference"], y, marker=marker, ms=8, color=color, ls="none",
                    mec="white", mew=1.5, label=f"B = {budget}" if row == 0 else None)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(range(len(COMPARATORS)))
    ax.set_yticklabels([label for _, label in COMPARATORS], color=INK)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.grid(axis="x", color="#e6e6e2", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    v1, v2 = load(args.v1), load(args.v2)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharex=True, sharey=True)
    panel(axes[0], v1, "(a) 12 likelihood evaluations")
    panel(axes[1], v2, "(b) 50 likelihood evaluations")
    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_xlabel("Paired recall difference, Mor-AL-Fault minus comparator", fontsize=9, color=INK)
    axes[1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.output, dpi=300)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
