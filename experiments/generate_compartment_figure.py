"""Figure of the closed-compartment campaign: recall on the closed-compartment test runs.

Left: mean recall per arm at B = 72 and B = 108 with paired-bootstrap 95% intervals
over the twelve replicates; the frozen M0-R screen (no coupled run) is a reference line.
Right: per-replicate recall of M0-R + Active-U against M0-R + QMC at B = 108.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "outputs" / "ogs_compartment_campaign_v1_results.json"
OUT = ROOT / "figures" / "ogs_compartment_recall.png"
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
C72, C108, CREF = "#93b4dc", "#1d4ed8", "#c2410c"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

ARMS = [("random_continuation", "Random, zero mean"), ("balanced_qmc", "QMC, zero mean"),
        ("lvgp_active_u", "LVGP + Active-U, zero mean"), ("mor_al_fault", "Per-factor GP + Active-U, zero mean"),
        ("m0r_qmc", "M0-R mean + QMC"), ("m0r_random", "M0-R mean + random"),
        ("m0r_lvgp_active_u", "M0-R mean + LVGP + Active-U"), ("ko_active_u", "Scaled M0-R mean + Active-U"),
        ("m0r_active_u", "M0-R mean + Active-U (LOO choice)")]


def ci(v, seed=20266001, b=20000):
    v = np.asarray(v, float)
    m = v[np.random.default_rng(seed).integers(0, len(v), size=(b, len(v)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def main() -> None:
    d = json.loads(RES.read_text())
    raw = d["raw_runs"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [2.2, 1]})
    y = np.arange(len(ARMS))
    for off, b, col in ((-0.17, 72, C72), (0.17, 108, C108)):
        R = [r for r in raw if r["budget"] == b]
        for i, (arm, _) in enumerate(ARMS):
            v = [r["methods"][arm]["closed"]["recall"] for r in R]
            lo, hi = ci(v)
            ax.plot([lo, hi], [i + off] * 2, color=col, lw=2, solid_capstyle="round")
            ax.plot(np.mean(v), i + off, "o", ms=4.5, color=col, mec="white", mew=1.0,
                    label=f"B = {b}" if i == 0 else None)
    m0r = np.mean([r["screens_without_ogs"]["M0-R"]["closed"]["recall"] for r in raw])
    ax.axvline(m0r, color=CREF, lw=1, ls="--")
    ax.text(m0r - 0.01, len(ARMS) - 0.35, "M0-R screen,\nno coupled run", color=CREF, fontsize=7, ha="right", va="top")
    ax.set_yticks(y, [lab for _, lab in ARMS])
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("Recall on closed-compartment test runs")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("(a) Mean recall and 95% interval over 12 replicates", fontsize=8, loc="left", color=INK)
    R = sorted([r for r in raw if r["budget"] == 108], key=lambda r: r["replicate"])
    a = np.array([r["methods"]["m0r_active_u"]["closed"]["recall"] for r in R])
    q = np.array([r["methods"]["m0r_qmc"]["closed"]["recall"] for r in R])
    bx.plot([0.45, 1.0], [0.45, 1.0], color=GRID, lw=1)
    rng = np.random.default_rng(1)
    jit = rng.uniform(-0.006, 0.006, size=(2, len(a)))
    bx.plot(q + jit[0], a + jit[1], "o", ms=5, color=C108, mec="white", mew=1.0)
    bx.set_xlim(0.45, 1.0); bx.set_ylim(0.45, 1.0)
    bx.set_xlabel("M0-R mean + QMC")
    bx.set_ylabel("M0-R mean + Active-U")
    bx.set_title("(b) Per replicate, B = 108", fontsize=8, loc="left", color=INK)
    bx.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT, dpi=300)
    print(OUT)


if __name__ == "__main__":
    main()
