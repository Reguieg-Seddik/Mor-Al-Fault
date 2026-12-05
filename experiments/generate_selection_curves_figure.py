"""Figure (post hoc): held-out recall against the number of coupled runs in the three
OpenGeoSys campaigns, from outputs/posthoc/selection_curves_*.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
ARMS = [("balanced_qmc", "zero mean + QMC", "#9aa4ae", "v", "--"),
        ("mor_al_fault", "zero mean + Active-U", "#2a78d6", "o", "--"),
        ("m0r_qmc", "M0-R mean + QMC", "#9aa4ae", "v", "-"),
        ("m0r_random", "M0-R mean + random", "#e3a008", "^", "-"),
        ("m0r_margin", "M0-R mean + smallest |margin|", "#c2410c", "s", "-"),
        ("m0r_active_u", "M0-R mean + Active-U", "#2a78d6", "o", "-")]
PANELS = [("ablation", "(a) Open reservoirs"),
          ("compartment", "(b) Closed compartments"),
          ("site", "(c) Smeaheia (site M0-R)")]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
for ax, (key, title) in zip(axes, PANELS):
    d = json.loads((ROOT / "outputs" / "posthoc" / f"selection_curves_{key}.json").read_text())
    for arm, lab, col, mk, ls in ARMS:
        ax.plot(d["steps"], d["mean"][arm], ls=ls, marker=mk, ms=3, lw=1.3, color=col, label=lab)
    ax.set_title(title, fontsize=8, color=INK, loc="left")
    ax.set_xlabel("Coupled runs")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Mean held-out recall")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.13, 1, 1))
out = ROOT / "figures" / "selection_curves.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=300)
print(out)
