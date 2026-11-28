"""Figures requested in review (corrV1 D7, D8): coupled-model set-up and physical-space view."""

from __future__ import annotations

import csv
import glob
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from paper1.config_io import load_yaml_compatible
from paper1.gmb import Configuration
from paper1.recalibrated_model import RecalibratedFaultModel
from paper1.reduced_model import Scenario
from paper1.scenario_generator import CONTINUOUS_NAMES

FIG = ROOT / "figures"
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
C_RES, C_CAP, C_ROCK = "#9ec5e8", "#c9b79c", "#ece7df"
C_FAIL, C_SAFE, C_MISS = "#c2410c", "#9aa4ae", "#1d4ed8"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def setup_figure() -> None:
    base = json.loads((ROOT / "numerical_gate" / "ogs_sentinel_baseline_v0.json").read_text())
    g = base["geometry"]
    W, H, tr, tc = g["domain_width_m"] / 1e3, g["domain_height_m"] / 1e3, g["reservoir_thickness_m"] / 1e3, g["caprock_thickness_m"] / 1e3
    Lf = g["fault_length_m"] / 1e3
    fig = plt.figure(figsize=(7.2, 5.0))
    ax = fig.add_axes([0.08, 0.45, 0.88, 0.50])
    ax.add_patch(Rectangle((-W / 2, -H / 2), W, H, fc=C_ROCK, ec=MUTED, lw=0.8))
    ax.add_patch(Rectangle((-W / 2, tr / 2), W, tc, fc=C_CAP, ec="none"))
    ax.add_patch(Rectangle((-W / 2, -tr / 2), W, tr, fc=C_RES, ec="none"))
    dip = math.radians(60)
    ax.plot([-Lf / 2 * math.cos(dip), Lf / 2 * math.cos(dip)], [-Lf / 2 * math.sin(dip), Lf / 2 * math.sin(dip)], color=INK, lw=1.8)
    d = 0.6
    ax.plot([-d, -d], [-0.01, 0.01], color=C_FAIL, lw=4)
    ax.annotate("injector, $p_0+q\\,r(t)$", (-d, 0.0), (-3.6, 0.9), color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.annotate("fault (interface elements), dip $\\delta$", (0.45, 0.78), (1.4, 1.35), color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.text(5.8, 0.0, "reservoir 200 m", va="center", ha="right", color=INK)
    ax.text(5.8, tr / 2 + tc / 2, "caprock 300 m", va="center", ha="right", color=INK)
    ax.text(-5.8, -1.4, "surrounding rock ($k=10^{-19}$ m$^2$)", color=MUTED)
    ax.text(-5.85, -0.35, "left edge: $p=p_0$ (open reservoir)", color=INK, fontsize=7, va="top")
    ax.text(0, H / 2 + 0.08, "vertical load $\\sigma_v$ (Neumann)", ha="center", va="bottom", color=INK, fontsize=7)
    ax.text(0, -H / 2 - 0.08, "$u_y=0$", ha="center", va="top", color=INK, fontsize=7)
    ax.text(W / 2 + 0.1, 0.0, "$u_x=0$, no flow", rotation=90, va="center", ha="left", color=INK, fontsize=7)
    for x in (-2 * d, d):
        ax.plot([x, x], [-tr / 2, tr / 2], color=C_MISS, lw=1.2, ls="--")
    ax.annotate("closed compartment:\nno-flow cuts at $x=-2d$, $x=+d$", (d, -tr / 2), (1.6, -1.3), color=C_MISS,
                arrowprops=dict(arrowstyle="-", color=C_MISS, lw=0.6))
    ax.annotate("", (-d, -0.3), (0, -0.3), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6))
    ax.text(-d / 2, -0.42, "$d$", ha="center", va="top")
    ax.set_xlim(-W / 2 - 0.5, W / 2 + 0.6); ax.set_ylim(-H / 2 - 0.3, H / 2 + 0.3)
    ax.set_aspect("equal"); ax.set_xlabel("x (km)"); ax.set_ylabel("depth relative to reservoir centre (km)")
    ax.set_title("(a) 12 km x 4 km plane-strain section centred at 2 km depth", loc="left", fontsize=8, color=INK)

    # (b) mesh near the fault (closed-compartment development probe)
    axm = fig.add_axes([0.08, 0.07, 0.52, 0.27])
    import meshio
    vt = sorted(glob.glob(str(ROOT / "numerical_gate" / "dev_compartment_probe" / "S2-004_closed" / "*_t_63115200*.vtu")))
    if vt:
        m = meshio.read(vt[0])
        p = np.asarray(m.point_data["pressure_interpolated"]).ravel() / 1e6
        for b in m.cells:
            if b.type.startswith("triangle"):
                tri = b.data[:, :3]
                axm.tripcolor(m.points[:, 0] / 1e3, m.points[:, 1] / 1e3, tri, p - p.min(), cmap="Blues", shading="gouraud", rasterized=True)
                axm.triplot(m.points[:, 0] / 1e3, m.points[:, 1] / 1e3, tri, color="white", lw=0.15, alpha=0.6)
            if b.type.startswith("line"):
                for e in b.data:
                    axm.plot(m.points[e[:2], 0] / 1e3, m.points[e[:2], 1] / 1e3, color=INK, lw=1.2)
    axm.set_xlim(-2.3, 1.4); axm.set_ylim(-0.6, 0.6); axm.set_aspect("equal")
    axm.set_xlabel("x (km)"); axm.set_title("(b) screening mesh and pressure increase after 2 years (closed compartment)", loc="left", fontsize=8, color=INK)

    axr = fig.add_axes([0.70, 0.10, 0.26, 0.22])
    t = np.linspace(0, 2, 200)
    axr.plot(t, np.minimum(t, 1.0), color=INK, lw=1.2)
    axr.set_xlabel("time (years)"); axr.set_ylabel("$r(t)$")
    axr.set_title("(c) pressure-controlled injection", loc="left", fontsize=8, color=INK)
    axr.set_yticks([0, 1]); axr.set_xticks([0, 1, 2])
    fig.savefig(FIG / "ogs_model_setup.png", dpi=300)
    plt.close(fig)


def physical_space_figure() -> None:
    cal = load_yaml_compatible(ROOT / "numerical_gate" / "recalibrated_m0r_calibration.json")
    m0r = RecalibratedFaultModel(stress_path_coefficient=cal["stress_path_coefficient"], time_factor=cal["time_factor"])
    base = ROOT / "numerical_gate" / "ogs_oracle_v1"
    recs = {}
    for man in [base / "test_manifest.csv"] + [base / f"pool_{r:02d}_manifest.csv" for r in range(12)]:
        for row in csv.DictReader(man.open()):
            p = base / "runs" / row["case_id"] / "result.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())
            if not r.get("ogs_final"):
                continue
            cfg = Configuration(row["fault_hydraulic_architecture"], row["well_fault_relation"], row["structural_continuity"], row["stress_regime"])
            s = Scenario(configuration=cfg, **{k: float(row[k]) for k in CONTINUOUS_NAMES})
            recs[row["case_id"]] = (s, r["ogs_final"]["patch100_minimum_margin_mpa"], m0r.evaluate(s).margin_mpa)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
    for ax, regime in zip(axes[:2], ("normal", "reverse")):
        sel = [v for v in recs.values() if v[0].configuration.stress_regime == regime]
        d = np.array([v[0].well_fault_distance_m for v in sel]) / 1e3
        q = np.array([v[0].injection_intensity_mpa for v in sel])
        y = np.array([v[1] for v in sel]); g = np.array([v[2] for v in sel])
        ax.scatter(d[y > 0], q[y > 0], s=2, c=C_SAFE, lw=0, alpha=0.5, label="stable (OGS)", rasterized=True)
        ax.scatter(d[y <= 0], q[y <= 0], s=7, c=C_FAIL, lw=0, label="reactivated (OGS)")
        miss = (y <= 0) & (g > 0)
        ax.scatter(d[miss], q[miss], s=22, facecolors="none", edgecolors=C_MISS, lw=0.9, label="missed by M0-R")
        ax.set_title(f"({'a' if regime == 'normal' else 'b'}) {regime} faults: {int(np.sum(y <= 0))} of {len(y)} reactivate",
                     loc="left", fontsize=8, color=INK)
        ax.set_xlabel("well-fault distance (km)")
    axes[0].set_ylabel("injection overpressure $q$ (MPa)")
    res = json.loads((ROOT / "outputs" / "ogs_physics_ablation_v1_results.json").read_text())["raw_runs"]
    row = next(x for x in res if x["replicate"] == 0 and x["budget"] == 72)
    ax = axes[2]
    for arm, col, mk, lab in (("balanced_qmc", MUTED, "s", "QMC"), ("mor_al_fault", C_FAIL, "o", "Active-$U$ (no prior)")):
        ids = row["selected_case_ids"][arm][24:]
        d = np.array([recs[i][0].well_fault_distance_m for i in ids if i in recs]) / 1e3
        q = np.array([recs[i][0].injection_intensity_mpa for i in ids if i in recs])
        ax.scatter(d, q, s=10, marker=mk, facecolors="none" if arm == "balanced_qmc" else col, edgecolors=col, lw=0.7, label=lab)
    ax.set_title("(c) 48 runs chosen after $D_0$ (pool 0)", loc="left", fontsize=8, color=INK)
    ax.set_xlabel("well-fault distance (km)")
    for a in axes:
        a.grid(color=GRID, lw=0.4)
    h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = axes[2].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=5, frameon=False, fontsize=7, markerscale=1.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "ogs_physical_space.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    setup_figure()
    physical_space_figure()
    print("figures written")
