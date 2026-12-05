"""Figure for the OGS-oracle campaign: independent validation and active learning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#2b2b2b"
MUTED = "#8a8a85"
GRID = "#e6e6e2"
REGIME = {"normal": ("#2a78d6", "o", "Normal fault"), "reverse": ("#eb6834", "s", "Reverse fault")}
ARMS = [
    ("balanced_qmc", "Balanced QMC", "#e87ba4"),
    ("random_continuation", "Random", "#eda100"),
    ("lvgp_active_u", "LVGP Active-U", "#eb6834"),
    ("mor_al_fault", "Active-U, per-factor GP", "#2a78d6"),
    ("mor_al_fault_m0r", "Mor-AL-Fault + M0-R prior", "#1baf7a"),
]


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--al-results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    val = json.loads(a.validation.read_text(encoding="utf-8"))
    val = val.get("result", val)
    test = [r for r in val["records"] if r["case_id"].startswith("T-")]
    al = json.loads(a.al_results.read_text(encoding="utf-8"))
    raw = al["raw_runs"] if "raw_runs" in al else al["raw"]

    fig = plt.figure(figsize=(10.5, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.35], wspace=0.32)
    ogs = np.array([r["ogs"] for r in test])
    lo, hi = min(ogs.min(), min(r["m0"] for r in test)) - 1, max(ogs.max(), max(r["m0"] for r in test)) + 1
    for i, (key, title) in enumerate((("m0", "(a) M0 (original reduced model)"), ("m0r", "(b) M0-R (recalibrated)"))):
        ax = fig.add_subplot(gs[0, i])
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=1)
        for reg, (col, mk, lab) in REGIME.items():
            sel = [r for r in test if r["regime"] == reg]
            ax.scatter([r[key] for r in sel], [r["ogs"] for r in sel], s=14, c=col, marker=mk,
                       edgecolors="white", linewidths=0.5, label=lab, zorder=2)
        err = np.sqrt(np.mean((ogs - np.array([r[key] for r in test])) ** 2))
        ax.text(0.04, 0.95, f"RMSE {err:.2f} MPa", transform=ax.transAxes, fontsize=8, color=INK, va="top")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        style(ax)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Reduced-model margin (MPa)", fontsize=9, color=INK)
        if i == 0:
            ax.set_ylabel("OGS patch margin (MPa)", fontsize=9, color=INK)
            ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    ax = fig.add_subplot(gs[0, 2])
    budgets = sorted({int(r["budget"]) for r in raw})
    width = 0.15
    for j, (arm, lab, col) in enumerate(ARMS):
        for k, b in enumerate(budgets):
            vals = np.array([r["methods"][arm]["recall"] for r in raw if int(r["budget"]) == b])
            x = k + (j - 2) * width
            ax.bar(x, vals.mean(), width * 0.9, color=col, label=lab if k == 0 else None, zorder=2)
            ax.scatter(np.full(len(vals), x), vals, s=7, color=INK, alpha=0.55, zorder=3, linewidths=0)
    ax.set_xticks(range(len(budgets)))
    ax.set_xticklabels([f"B = {b}" for b in budgets])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Held-out recall (480 OGS runs)", fontsize=9, color=INK)
    ax.set_title("(c) Active learning with OGS as oracle", fontsize=10, color=INK, loc="left")
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    fig.savefig(a.output, dpi=300, bbox_inches="tight")
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
