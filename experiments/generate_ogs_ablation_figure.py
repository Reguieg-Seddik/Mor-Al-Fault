"""Figure for the OGS physics-prior ablation (post-hoc)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#2b2b2b", "#8a8a85", "#e6e6e2"
RULES = [("QMC", "balanced_qmc", "m0r_qmc", "#e87ba4"),
         ("Random", "random_continuation", "m0r_random", "#eda100"),
         ("Active-U (per-factor GP)", "mor_al_fault", "m0r_active_u", "#2a78d6"),
         ("Active-U (LVGP)", "lvgp_active_u", "m0r_lvgp_active_u", "#eb6834")]
CONTRASTS = [("m0r_active_u minus m0r_qmc | recall", "M0-R+Active-U − M0-R+QMC (primary)"),
             ("m0r_active_u minus m0r_random | recall", "M0-R+Active-U − M0-R+random"),
             ("m0r_active_u minus m0r_lvgp_active_u | recall", "M0-R+Active-U − M0-R+LVGP"),
             ("m0r_active_u minus M0-R screen | recall", "M0-R+Active-U − M0-R screen"),
             ("m0r_qmc minus M0-R screen | recall", "M0-R+QMC − M0-R screen"),
             ("mor_al_fault minus balanced_qmc | recall", "Active-U − QMC (no prior)")]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    res = json.loads(a.analysis.read_text())["result"]["scopes"]["extended"]
    fig = plt.figure(figsize=(8.6, 7.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.55)

    ax = fig.add_subplot(gs[0, 0])
    width = 0.105
    for k, b in enumerate(("48", "72")):
        blk = res[b]
        for j, (lab, plain, prior, col) in enumerate(RULES):
            for q, (arm, filled) in enumerate(((plain, False), (prior, True))):
                x = k + (q * 4 + j - 3.5) * width
                vals = np.asarray(blk["per_replicate_recall"][arm])
                ax.bar(x, vals.mean(), width * 0.86, color=col if filled else "white", edgecolor=col, lw=1.2,
                       label=(lab if filled else None) if k == 0 else None, zorder=2)
                ax.scatter(np.full(len(vals), x), vals, s=5, color=INK, alpha=0.5, zorder=3, linewidths=0)
        scr = blk["screens_without_ogs"]["M0-R"]["recall"]
        ax.plot([k - 0.47, k + 0.47], [scr, scr], color=INK, lw=1.1, ls="--", zorder=4,
                label="M0-R screen, no OGS run" if k == 0 else None)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["B = 48", "B = 72"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Held-out recall (≈ 4440 OGS runs)", fontsize=9, color=INK)
    ax.set_title("(a) Held-out recall by selection rule: open bars without prior, filled bars with M0-R as GP mean",
                 fontsize=9.5, color=INK, loc="left")
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=5)

    ax = fig.add_subplot(gs[1, 0])
    blk = res["72"]["contrasts"]
    ys = np.arange(len(CONTRASTS))[::-1]
    for y, (key, lab) in zip(ys, CONTRASTS):
        c = blk[key]
        lo, hi = c["paired_bootstrap_95"]
        sig = c["exact_sign_flip_p"] < 0.05 and (lo > 0 or hi < 0)
        col = "#2a78d6" if sig else MUTED
        ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([c["mean"]], [y], s=26, color=col, zorder=3, edgecolors="white", linewidths=0.6)
        ax.annotate(f"{c['mean']:+.3f}, p = {c['exact_sign_flip_p']:.3f}".replace("p = 0.000", "p < 0.001"),
                    xy=(1.02, y), xycoords=("axes fraction", "data"), va="center", fontsize=7, color=INK)
    ax.axvline(0, color=MUTED, lw=0.9, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in CONTRASTS], fontsize=7.5)
    ax.set_xlim(-0.06, 0.27)
    ax.set_ylim(-0.6, len(CONTRASTS) - 0.4)
    ax.set_xticks([-0.05, 0, 0.05, 0.1, 0.15, 0.2])
    ax.set_xlabel("Paired recall difference at B = 72 (12 pools)", fontsize=9, color=INK)
    ax.set_title("(b) Paired contrasts, bootstrap 95% interval", fontsize=9.5, color=INK, loc="left")
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.savefig(a.output, dpi=300, bbox_inches="tight")
    print("wrote", a.output)


if __name__ == "__main__":
    main()
