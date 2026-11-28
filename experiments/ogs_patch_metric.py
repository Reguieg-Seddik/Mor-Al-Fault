"""Patch-averaged Coulomb margin on the OGS fault.

The minimum over individual fracture elements is controlled by a stress
concentration at the reservoir/underburden material contrast and is not mesh
converged (a single element can lie 2--3 MPa below its neighbours).  The
screening quantity is therefore the minimum over the fault of the
length-weighted mean margin on a sliding patch of length L centred on each
element (L = 100 m primary, 50 m sensitivity).  Same stress field, sign
convention and Coulomb expression as the element metric.
"""

from __future__ import annotations

import os
from pathlib import Path

import meshio
import numpy as np

from analyze_ogs_stress_projection import coulomb_margin_pa


def fault_profile(path: Path, row: dict):
    read_path = path.resolve()
    if os.name == "nt" and len(str(read_path)) >= 248:
        read_path = Path("\\\\?\\" + str(read_path))
    mesh = meshio.read(read_path)
    li = next(i for i, b in enumerate(mesh.cells) if b.type == "line3")
    lines = mesh.cells[li].data
    pts = mesh.points[lines]
    centre = pts.mean(axis=1)[:, :2]
    length = np.linalg.norm(pts[:, 1, :2] - pts[:, 0, :2], axis=1)
    direction = centre[np.argmax(np.linalg.norm(centre, axis=1))]
    direction = direction / np.linalg.norm(direction)
    s = centre @ direction
    stress = np.asarray(mesh.cell_data["fracture_stress_avg"][li])
    margin = coulomb_margin_pa(stress, float(row["friction_coefficient"]), float(row["cohesion_mpa"]) * 1e6) / 1e6
    pressure = np.asarray(mesh.point_data["pressure_interpolated"]).reshape(-1)
    dp = np.mean(pressure[lines], axis=1) / 1e6 - float(row["initial_pressure_mpa"])
    order = np.argsort(s)
    return s[order], length[order], margin[order], dp[order], centre[order]


def patch_minimum(s, length, values, patch_m):
    out = np.empty_like(values)
    for i, si in enumerate(s):
        w = length * (np.abs(s - si) <= patch_m / 2.0)
        out[i] = np.sum(w * values) / np.sum(w)
    j = int(np.argmin(out))
    return float(out[j]), j


def patch_metrics(path: Path, row: dict, patches=(50.0, 100.0)) -> dict:
    s, length, margin, dp, centre = fault_profile(path, row)
    out = {"element_minimum_margin_mpa": float(np.min(margin)),
           "element_minimum_depth_m": float(centre[int(np.argmin(margin)), 1]),
           "maximum_fault_pressure_increase_mpa": float(np.max(dp)),
           "fault_elements": int(len(s))}
    for p in patches:
        value, j = patch_minimum(s, length, margin, p)
        out[f"patch{int(p)}_minimum_margin_mpa"] = value
        out[f"patch{int(p)}_minimum_depth_m"] = float(centre[j, 1])
    return out
