"""Build a quadratic OGS LIE mesh and no-injection dry-run for sentinel S1-025."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


CASE_ID = "S1-025"


def ogs_initial_fracture_stress(row: dict[str, str]) -> tuple[float, float]:
    """Return OGS local (shear, normal) effective stress in Pa.

    The generated fault line is oriented from its lower to its upper endpoint.
    With that element orientation, the OGS LIE local tangential basis is opposite
    to the positive shear convention used in the sentinel manifest.  The normal
    component follows the OGS tension-positive convention.
    """
    shear_pa = -float(row["initial_fault_shear_mpa"]) * 1.0e6
    normal_pa = (
        -float(row["initial_fault_normal_effective_mpa_compression_positive"])
        * 1.0e6
    )
    return shear_pa, normal_pa


def injection_pressure_pa(row: dict[str, str], pressure_step_mpa: float) -> float:
    if pressure_step_mpa < 0.0:
        raise ValueError("the controlled projection step must be non-negative")
    return (float(row["initial_pressure_mpa"]) + pressure_step_mpa) * 1.0e6


TEMPLATE_URL = (
    "https://raw.githubusercontent.com/ufz/ogs/6.5.9/Tests/Data/"
    "LIE/HydroMechanics/single_fracture_constK.prj"
)
TEMPLATE_SHA256 = "45e79acc1ae8a7503e68a69a0644e1cad118be997aadc41bc857c5e9446d82a4"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_case(path: Path, case_id: str = CASE_ID) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        matches = [row for row in csv.DictReader(stream) if row["case_id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {case_id} row, found {len(matches)}")
    return matches[0]


def override_domain_size(
    baseline: dict[str, object],
    *,
    width_m: float | None = None,
    height_m: float | None = None,
) -> dict[str, object]:
    """Return a copied baseline with optional external-domain dimensions."""
    result = copy.deepcopy(baseline)
    geometry = result["geometry"]
    width = float(geometry["domain_width_m"] if width_m is None else width_m)
    height = float(geometry["domain_height_m"] if height_m is None else height_m)
    if width <= 0.0 or height <= 0.0:
        raise ValueError("domain dimensions must be positive")
    if height <= float(geometry["fault_length_m"]):
        raise ValueError("domain height must exceed the fault length")
    geometry["domain_width_m"] = width
    geometry["domain_height_m"] = height
    return result


def write_geometry(path: Path, row: dict[str, str], baseline: dict[str, object]) -> None:
    geometry = baseline["geometry"]
    half_width = float(geometry["domain_width_m"]) / 2.0
    half_height = float(geometry["domain_height_m"]) / 2.0
    completion_half = float(geometry["completion_length_m"]) / 2.0
    fault_half = float(geometry["fault_length_m"]) / 2.0
    dip = math.radians(float(row["fault_dip_deg"]))
    fault_dx = fault_half * math.cos(dip)
    fault_dz = fault_half * math.sin(dip)
    well_x = -float(row["well_fault_distance_m"])
    points = [
        (-half_width, -half_height, "POINT_BOTTOM_LEFT"),
        (-half_width, half_height, "POINT_TOP_LEFT"),
        (half_width, half_height, "POINT_TOP_RIGHT"),
        (half_width, -half_height, "POINT_BOTTOM_RIGHT"),
        (-fault_dx, -fault_dz, "POINT_FAULT_A"),
        (fault_dx, fault_dz, "POINT_FAULT_B"),
        (well_x, -completion_half, "POINT_WELL_BOTTOM"),
        (well_x, completion_half, "POINT_WELL_TOP"),
    ]
    point_xml = "\n".join(
        f'        <point id="{index}" x="{x:.17g}" y="{z:.17g}" z="0" name="{name}"/>'
        for index, (x, z, name) in enumerate(points)
    )
    text = f'''<?xml version="1.0" encoding="utf-8"?>
<OpenGeoSysGLI>
    <name>sentinel_s1_025</name>
    <points>
{point_xml}
    </points>
    <polylines>
        <polyline id="0" name="PLY_LEFT"><pnt>0</pnt><pnt>1</pnt></polyline>
        <polyline id="1" name="PLY_TOP"><pnt>1</pnt><pnt>2</pnt></polyline>
        <polyline id="2" name="PLY_RIGHT"><pnt>2</pnt><pnt>3</pnt></polyline>
        <polyline id="3" name="PLY_BOTTOM"><pnt>3</pnt><pnt>0</pnt></polyline>
        <polyline id="4" name="PLY_FAULT"><pnt>4</pnt><pnt>5</pnt></polyline>
        <polyline id="5" name="PLY_WELL"><pnt>6</pnt><pnt>7</pnt></polyline>
        <polyline id="6" name="PLY_DOMAIN"><pnt>0</pnt><pnt>1</pnt><pnt>2</pnt><pnt>3</pnt><pnt>0</pnt></polyline>
    </polylines>
    <surfaces>
        <surface id="0" name="SURF_DOMAIN">
            <element p1="0" p2="2" p3="1"/>
            <element p1="2" p2="0" p3="3"/>
        </surface>
    </surfaces>
</OpenGeoSysGLI>
'''
    path.write_text(text, encoding="utf-8")


def build_gmsh_mesh(
    path: Path,
    row: dict[str, str],
    baseline: dict[str, object],
    mesh_scale: float = 1.0,
) -> None:
    import gmsh

    if mesh_scale <= 0.0:
        raise ValueError("mesh_scale must be positive")

    geometry = baseline["geometry"]
    half_width = float(geometry["domain_width_m"]) / 2.0
    half_height = float(geometry["domain_height_m"]) / 2.0
    reservoir_half = float(geometry["reservoir_thickness_m"]) / 2.0
    caprock_top = reservoir_half + float(geometry["caprock_thickness_m"])
    completion_half = float(geometry["completion_length_m"]) / 2.0
    fault_half = float(geometry["fault_length_m"]) / 2.0
    dip = math.radians(float(row["fault_dip_deg"]))
    unit = (math.cos(dip), math.sin(dip))
    fault_endpoints = [(-fault_half * unit[0], -fault_half * unit[1]),
                       (fault_half * unit[0], fault_half * unit[1])]
    well_x = -float(row["well_fault_distance_m"])

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.model.add("sentinel_s1_025")
        rectangle = gmsh.model.occ.addRectangle(
            -half_width, -half_height, 0.0, 2.0 * half_width, 2.0 * half_height
        )

        tool_curves: list[tuple[int, int]] = []
        for y in (-reservoir_half, reservoir_half, caprock_top):
            a = gmsh.model.occ.addPoint(-half_width, y, 0.0)
            b = gmsh.model.occ.addPoint(half_width, y, 0.0)
            tool_curves.append((1, gmsh.model.occ.addLine(a, b)))
        fault_points = [gmsh.model.occ.addPoint(x, y, 0.0) for x, y in fault_endpoints]
        fault_seed = gmsh.model.occ.addLine(*fault_points)
        tool_curves.append((1, fault_seed))
        well_points = [
            gmsh.model.occ.addPoint(well_x, -completion_half, 0.0),
            gmsh.model.occ.addPoint(well_x, completion_half, 0.0),
        ]
        well_seed = gmsh.model.occ.addLine(*well_points)
        tool_curves.append((1, well_seed))
        gmsh.model.occ.fragment([(2, rectangle)], tool_curves)
        gmsh.model.occ.synchronize()

        fault_curves: list[int] = []
        well_curves: list[int] = []
        for _, tag in gmsh.model.getEntities(1):
            cx, cy, _ = gmsh.model.occ.getCenterOfMass(1, tag)
            fault_distance = abs(unit[1] * cx - unit[0] * cy)
            along_fault = unit[0] * cx + unit[1] * cy
            if fault_distance < 1.0e-6 and abs(along_fault) <= fault_half + 1.0e-6:
                fault_curves.append(tag)
            if abs(cx - well_x) < 1.0e-6 and abs(cy) <= completion_half + 1.0e-6:
                well_curves.append(tag)
        if not fault_curves or not well_curves:
            raise RuntimeError("Could not recover embedded fault and well curves")

        reservoir_surfaces: list[int] = []
        surrounding_surfaces: list[int] = []
        for _, tag in gmsh.model.getEntities(2):
            _, cy, _ = gmsh.model.occ.getCenterOfMass(2, tag)
            if -reservoir_half < cy < reservoir_half:
                reservoir_surfaces.append(tag)
            else:
                surrounding_surfaces.append(tag)
        # GMSH2OGS maps physical IDs 1, 2 and 3 to MaterialIDs 0, 1 and 2.
        gmsh.model.addPhysicalGroup(1, fault_curves, 1)
        gmsh.model.setPhysicalName(1, 1, "fault")
        gmsh.model.addPhysicalGroup(2, reservoir_surfaces, 2)
        gmsh.model.setPhysicalName(2, 2, "reservoir")
        gmsh.model.addPhysicalGroup(2, surrounding_surfaces, 3)
        gmsh.model.setPhysicalName(2, 3, "surrounding")

        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(
            distance, "CurvesList", fault_curves + well_curves
        )
        threshold = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMin", 20.0 * mesh_scale)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMax", 250.0 * mesh_scale)
        gmsh.model.mesh.field.setNumber(threshold, "DistMin", 50.0)
        gmsh.model.mesh.field.setNumber(threshold, "DistMax", 1000.0)
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.mesh.generate(2)
        # OCC creates the section with the opposite normal to the orientation
        # expected by OGS in the x-y plane. Reverse all 2D elements before
        # conversion; checkMesh verifies this again after conversion.
        gmsh.model.mesh.reverse(gmsh.model.getEntities(2))
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def write_well_submesh(
    path: Path,
    row: dict[str, str],
    baseline: dict[str, object],
    linear_bulk_mesh: Path,
) -> None:
    """Extract every linear bulk-mesh edge along the finite completion."""
    import meshio
    import numpy as np

    half = float(baseline["geometry"]["completion_length_m"]) / 2.0
    x = -float(row["well_fault_distance_m"])
    bulk = meshio.read(linear_bulk_mesh)
    mask = (np.abs(bulk.points[:, 0] - x) <= 1.0e-6) & (
        np.abs(bulk.points[:, 1]) <= half + 1.0e-6
    )
    points = bulk.points[mask]
    if len(points) < 2:
        raise RuntimeError("fewer than two bulk nodes found on the completion")
    points = points[np.argsort(points[:, 1])]
    lines = np.column_stack(
        [np.arange(len(points) - 1, dtype=int), np.arange(1, len(points), dtype=int)]
    )
    meshio.write_points_cells(path, points, [("line", lines)])


def set_parameter(root: ET.Element, name: str, value: str) -> None:
    for parameter in root.findall("./parameters/parameter"):
        if parameter.findtext("name") == name:
            target = parameter.find("value")
            if target is None:
                target = parameter.find("values")
            if target is None:
                raise ValueError(f"Parameter {name} has no value(s) element")
            target.text = value
            return
    raise KeyError(name)


def set_group_parameter(
    root: ET.Element, name: str, values_by_material_id: dict[int, float]
) -> None:
    """Replace a scalar parameter by a MaterialIDs-based cell parameter."""
    for parameter in root.findall("./parameters/parameter"):
        if parameter.findtext("name") != name:
            continue
        for child in list(parameter):
            if child.tag != "name":
                parameter.remove(child)
        ET.SubElement(parameter, "type").text = "Group"
        ET.SubElement(parameter, "group_id_property").text = "MaterialIDs"
        for material_id, value in sorted(values_by_material_id.items()):
            item = ET.SubElement(parameter, "index_values")
            ET.SubElement(item, "index").text = str(material_id)
            ET.SubElement(item, "value").text = f"{value:.17g}"
        return
    raise KeyError(name)


def configure_hydraulic_tip_connections(root: ET.Element, count: int) -> None:
    """Add idealized initial-pressure drains at zero, one or two fault tips.

    The one-tip convention uses the upper endpoint ``POINT_FAULT_B``.  These
    conditions are a construction sensitivity for far-field connectivity, not
    a claim that an internal point drain is a site-realistic fault termination.
    """
    if count not in (0, 1, 2):
        raise ValueError("hydraulic tip connection count must be 0, 1 or 2")
    pressure_bcs = root.findall("./process_variables/process_variable")[0].find(
        "boundary_conditions"
    )
    for geometry_name in ("POINT_FAULT_B", "POINT_FAULT_A")[:count]:
        item = ET.SubElement(pressure_bcs, "boundary_condition")
        ET.SubElement(item, "geometrical_set").text = "sentinel_s1_025"
        ET.SubElement(item, "geometry").text = geometry_name
        ET.SubElement(item, "type").text = "Dirichlet"
        ET.SubElement(item, "component").text = "0"
        ET.SubElement(item, "parameter").text = "p_out"


def build_project(
    path: Path,
    row: dict[str, str],
    baseline: dict[str, object],
    *,
    pressure_step_mpa: float = 0.0,
    output_prefix: str = "sentinel_s1_025_dryrun",
    duration_seconds: float = 86400.0,
    well_mesh_file: str | None = None,
    time_steps: int = 1,
    output_every_step: bool = False,
    heterogeneous_materials: bool = False,
    pressure_ramp_seconds: float | None = None,
    time_step_pairs: list[tuple[int, float]] | None = None,
    fixed_output_times: list[float] | None = None,
    selected_output_variables: list[str] | None = None,
    hydraulic_tip_connections: int = 0,
) -> None:
    if duration_seconds <= 0.0:
        raise ValueError("duration_seconds must be positive")
    if time_steps < 1:
        raise ValueError("time_steps must be at least one")
    if pressure_ramp_seconds is not None and pressure_ramp_seconds <= 0.0:
        raise ValueError("pressure_ramp_seconds must be positive")
    if time_step_pairs is not None:
        if not time_step_pairs or any(repeat < 1 or dt <= 0.0 for repeat, dt in time_step_pairs):
            raise ValueError("time_step_pairs must contain positive repeat/dt pairs")
        scheduled_duration = sum(repeat * dt for repeat, dt in time_step_pairs)
        if not math.isclose(scheduled_duration, duration_seconds, rel_tol=1.0e-12, abs_tol=1.0e-6):
            raise ValueError("time_step_pairs must sum to duration_seconds")
    data = urllib.request.urlopen(TEMPLATE_URL, timeout=30).read()
    if sha256_bytes(data) != TEMPLATE_SHA256:
        raise RuntimeError("OGS 6.5.9 constK template hash mismatch")
    root = ET.fromstring(data)
    root.find("mesh").text = "sentinel_s1_025_quadratic.vtu"
    if well_mesh_file is not None:
        bulk_mesh = root.find("mesh")
        mesh_index = list(root).index(bulk_mesh)
        root.remove(bulk_mesh)
        meshes = ET.Element("meshes")
        ET.SubElement(meshes, "mesh").text = "sentinel_s1_025_quadratic.vtu"
        ET.SubElement(meshes, "mesh").text = well_mesh_file
        root.insert(mesh_index, meshes)
    root.find("geometry").text = "sentinel_s1_025.gml"
    root.find("./processes/process/integration_order").text = "4"
    for item in root.findall(".//geometrical_set"):
        item.text = "sentinel_s1_025"

    output = root.find("./time_loop/output")
    output.find("prefix").text = output_prefix
    output_variables_element = output.find("variables")
    if selected_output_variables is not None:
        if not selected_output_variables:
            raise ValueError("selected_output_variables must not be empty")
        for variable in list(output_variables_element):
            output_variables_element.remove(variable)
        for name in selected_output_variables:
            ET.SubElement(output_variables_element, "variable").text = name
    elif not any(
        variable.text == "VolumetricFlowRate"
        for variable in output_variables_element.findall("variable")
    ):
        ET.SubElement(output_variables_element, "variable").text = "VolumetricFlowRate"
    time_stepping = root.find("./time_loop/processes/process/time_stepping")
    time_stepping.find("t_end").text = f"{duration_seconds:.12g}"
    timesteps = time_stepping.find("timesteps")
    for pair in list(timesteps):
        timesteps.remove(pair)
    selected_pairs = time_step_pairs or [(time_steps, duration_seconds / time_steps)]
    for repeat, delta_t in selected_pairs:
        pair = ET.SubElement(timesteps, "pair")
        ET.SubElement(pair, "repeat").text = str(repeat)
        ET.SubElement(pair, "delta_t").text = f"{delta_t:.12g}"
    total_steps = sum(repeat for repeat, _ in selected_pairs)
    output_pair = output.find("./timesteps/pair")
    output_pair.find("repeat").text = "1"
    output_pair.find("each_steps").text = "1" if output_every_step else str(total_steps)
    if fixed_output_times:
        fixed = output.find("fixed_output_times")
        if fixed is None:
            fixed = ET.Element("fixed_output_times")
            output.insert(list(output).index(output.find("timesteps")), fixed)
        fixed.text = " ".join(f"{time:.12g}" for time in fixed_output_times)
    convergence = root.find("./time_loop/processes/process/convergence_criterion")
    convergence.find("type").text = "PerComponentDeltaX"
    old_abstols = convergence.find("abstols")
    if old_abstols is not None:
        convergence.remove(old_abstols)
    ET.SubElement(convergence, "abstols").text = (
        "1e-3 1e-10 1e-10 1e-12 1e-12 1e-12 1e-12"
    )
    ET.SubElement(convergence, "reltols").text = (
        "1e-8 1e-8 1e-8 1e-8 1e-8 1e-8 1e-8"
    )

    reservoir = baseline["reservoir"]
    fluid = baseline["fluid"]
    fracture = baseline["fracture_interface"]
    pressure_pa = float(row["initial_pressure_mpa"]) * 1.0e6
    set_parameter(root, "rho_fr", str(fluid["density_kg_m3"]))
    set_parameter(root, "mu", str(fluid["dynamic_viscosity_pa_s"]))
    set_parameter(root, "rho_sr", "2300")
    reservoir_permeability = 10.0 ** float(row["reservoir_log10_permeability_m2"])
    if heterogeneous_materials:
        surrounding = baseline["surrounding_rock"]
        set_group_parameter(root, "phi", {1: reservoir["porosity"], 2: surrounding["porosity"]})
        set_group_parameter(
            root,
            "k",
            {1: reservoir_permeability, 2: surrounding["intrinsic_permeability_m2"]},
        )
        set_group_parameter(
            root,
            "S",
            {
                1: reservoir["specific_storage_pa_inverse"],
                2: surrounding["specific_storage_pa_inverse"],
            },
        )
        set_group_parameter(
            root,
            "biot_m",
            {1: reservoir["biot_coefficient"], 2: surrounding["biot_coefficient"]},
        )
        set_group_parameter(
            root,
            "E",
            {1: reservoir["young_modulus_pa"], 2: surrounding["young_modulus_pa"]},
        )
        set_group_parameter(
            root,
            "nu",
            {1: reservoir["poisson_ratio"], 2: surrounding["poisson_ratio"]},
        )
    else:
        set_parameter(root, "phi", str(reservoir["porosity"]))
        set_parameter(root, "k", str(reservoir_permeability))
        set_parameter(root, "S", str(reservoir["specific_storage_pa_inverse"]))
        set_parameter(root, "biot_m", str(reservoir["biot_coefficient"]))
        set_parameter(root, "E", str(reservoir["young_modulus_pa"]))
        set_parameter(root, "nu", str(reservoir["poisson_ratio"]))
    set_parameter(root, "aperture0", str(fracture["initial_aperture_m"]))
    set_parameter(root, "S_f", str(fracture["specific_storage_pa_inverse"]))
    set_parameter(root, "biot_f", str(fracture["biot_coefficient"]))
    set_parameter(root, "Kn", str(fracture["normal_stiffness_pa_per_m"]))
    set_parameter(root, "Ks", str(fracture["shear_stiffness_pa_per_m"]))
    set_parameter(root, "p0", f"{pressure_pa:.12g}")
    set_parameter(root, "p_in", f"{injection_pressure_pa(row, pressure_step_mpa):.12g}")
    if pressure_ramp_seconds is not None:
        p_in = next(
            parameter
            for parameter in root.findall("./parameters/parameter")
            if parameter.findtext("name") == "p_in"
        )
        for child in list(p_in):
            if child.tag != "name":
                p_in.remove(child)
        ET.SubElement(p_in, "type").text = "Function"
        pressure_step_pa = pressure_step_mpa * 1.0e6
        ET.SubElement(p_in, "expression").text = (
            f"{pressure_pa:.12g} + {pressure_step_pa:.12g} * pressure_ramp(t)"
        )
        curves = ET.Element("curves")
        curve = ET.SubElement(curves, "curve")
        ET.SubElement(curve, "name").text = "pressure_ramp"
        ET.SubElement(curve, "coords").text = f"0 {pressure_ramp_seconds:.12g}"
        ET.SubElement(curve, "values").text = "0 1"
        root.append(curves)
    set_parameter(root, "p_out", f"{pressure_pa:.12g}")
    sigma_x = float(row["ogs_initial_effective_sigma_xx_mpa_tension_positive"]) * 1e6
    sigma_y = float(row["ogs_initial_effective_sigma_yy_mpa_tension_positive"]) * 1e6
    set_parameter(root, "effective_stress0", f"{sigma_x:.12g} {sigma_y:.12g} {sigma_x:.12g} 0")
    tau, sigma_n = ogs_initial_fracture_stress(row)
    set_parameter(root, "fracture_effective_stress0", f"{tau:.12g} {sigma_n:.12g}")
    set_parameter(root, "load", f"{-float(row['vertical_total_stress_mpa_compression_positive']) * 1e6:.12g}")

    fracture_medium = next(m for m in root.findall("./media/medium") if m.get("id") == "0")
    permeability = next(
        p for p in fracture_medium.findall("./properties/property")
        if p.findtext("name") == "permeability"
    )
    permeability.find("value").text = row["fault_intrinsic_permeability_m2"]
    matrix_medium = next(m for m in root.findall("./media/medium") if m.get("id") == "1")
    surrounding_medium = copy.deepcopy(matrix_medium)
    surrounding_medium.set("id", "2")
    root.find("media").append(surrounding_medium)

    pressure_bcs = root.findall("./process_variables/process_variable")[0].find("boundary_conditions")
    pressure_bc_items = pressure_bcs.findall("boundary_condition")
    if well_mesh_file is None:
        pressure_bc_items[0].find("geometry").text = "PLY_WELL"
    else:
        for tag in ("geometrical_set", "geometry", "component"):
            element = pressure_bc_items[0].find(tag)
            if element is not None:
                pressure_bc_items[0].remove(element)
        pressure_bc_items[0].insert(1, ET.Element("mesh"))
        pressure_bc_items[0].find("mesh").text = Path(well_mesh_file).stem
    pressure_bc_items[1].find("geometry").text = "PLY_LEFT"
    configure_hydraulic_tip_connections(root, hydraulic_tip_connections)
    displacement_bc_items = root.findall("./process_variables/process_variable")[1].find("boundary_conditions").findall("boundary_condition")
    for item, geometry_name in zip(
        displacement_bc_items, ("PLY_BOTTOM", "PLY_LEFT", "PLY_RIGHT", "PLY_TOP")
    ):
        item.find("geometry").text = geometry_name
    jump_bc_items = root.findall("./process_variables/process_variable")[2].find("boundary_conditions").findall("boundary_condition")
    jump_bc_items[0].find("geometry").text = "POINT_FAULT_B"
    jump_bc_items[1].find("geometry").text = "POINT_FAULT_A"
    test_definition = root.find("test_definition")
    if test_definition is not None:
        root.remove(test_definition)
    ET.indent(root, space="    ")
    path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))


def run_command(command: list[str], cwd: Path) -> str:
    completed = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, check=False, timeout=600
    )
    output = completed.stdout + "\n" + completed.stderr
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed ({completed.returncode}): {command}\n{output}")
    return output


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--ogs-bin", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "numerical_gate" / "dryrun_s1_025",
    )
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--pressure-step-mpa",
        type=float,
        default=0.0,
        help="Constant pressure increase imposed on the well for the one-step test.",
    )
    parser.add_argument("--duration-seconds", type=float, default=86400.0)
    parser.add_argument("--time-steps", type=int, default=1)
    parser.add_argument(
        "--output-every-step",
        action="store_true",
        help="Write every accepted time step (needed for stepwise mass balance).",
    )
    parser.add_argument(
        "--mesh-scale",
        type=float,
        default=1.0,
        help="Multiplier applied to the nominal 20 m/250 m mesh sizes.",
    )
    parser.add_argument(
        "--domain-width-m",
        type=float,
        help="Override the external-domain width while preserving internal geometry.",
    )
    parser.add_argument(
        "--domain-height-m",
        type=float,
        help="Override the external-domain height while preserving internal geometry.",
    )
    parser.add_argument("--output-prefix", default="sentinel_s1_025_dryrun")
    parser.add_argument(
        "--heterogeneous-materials",
        action="store_true",
        help="Use distinct reservoir and surrounding-rock baseline properties.",
    )
    parser.add_argument(
        "--pressure-ramp-seconds",
        type=float,
        help="Linearly ramp the pressure step over this duration, then hold.",
    )
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.ogs_bin = args.ogs_bin.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    row = read_case(root / "numerical_gate" / "ogs_sentinel_manifest.csv")
    baseline = json.loads(
        (root / "numerical_gate" / "ogs_sentinel_baseline_v0.json").read_text(
            encoding="utf-8"
        )
    )
    baseline = override_domain_size(
        baseline,
        width_m=args.domain_width_m,
        height_m=args.domain_height_m,
    )
    gml = args.output_dir / "sentinel_s1_025.gml"
    msh = args.output_dir / "sentinel_s1_025.msh"
    linear = args.output_dir / "sentinel_s1_025_linear.vtu"
    quadratic = args.output_dir / "sentinel_s1_025_quadratic.vtu"
    well_raw = args.output_dir / "sentinel_s1_025_well_raw.vtu"
    well_identified = args.output_dir / "sentinel_s1_025_well.vtu"
    project = args.output_dir / f"{args.output_prefix}.prj"
    write_geometry(gml, row, baseline)
    build_gmsh_mesh(msh, row, baseline, mesh_scale=args.mesh_scale)
    run_command(
        [str(args.ogs_bin / "GMSH2OGS.exe"), "-i", str(msh), "-o", str(linear)],
        args.output_dir,
    )
    run_command(
        [str(args.ogs_bin / "createQuadraticMesh.exe"), "-i", str(linear), "-o", str(quadratic)],
        args.output_dir,
    )
    write_well_submesh(well_raw, row, baseline, linear)
    run_command(
        [
            str(args.ogs_bin / "identifySubdomains.exe"),
            "-f",
            "-m",
            str(quadratic),
            "-s",
            "1e-6",
            "-o",
            str(args.output_dir / "sentinel_s1_025_"),
            str(well_raw),
        ],
        args.output_dir,
    )
    generated_well = args.output_dir / "sentinel_s1_025_sentinel_s1_025_well_raw.vtu"
    if not generated_well.is_file():
        raise RuntimeError(f"identifySubdomains did not create {generated_well}")
    generated_well.replace(well_identified)
    build_project(
        project,
        row,
        baseline,
        pressure_step_mpa=args.pressure_step_mpa,
        output_prefix=args.output_prefix,
        duration_seconds=args.duration_seconds,
        well_mesh_file=well_identified.name,
        time_steps=args.time_steps,
        output_every_step=args.output_every_step,
        heterogeneous_materials=args.heterogeneous_materials,
        pressure_ramp_seconds=args.pressure_ramp_seconds,
    )
    run_command(
        [str(args.ogs_bin / "checkMesh.exe"), str(quadratic)],
        args.output_dir,
    )
    if args.run:
        log = run_command(
            [str(args.ogs_bin / "ogs.exe"), "-o", str(args.output_dir), str(project)],
            args.output_dir,
        )
        (args.output_dir / "ogs.log").write_text(log, encoding="utf-8")
    (args.output_dir / "construction_metadata.json").write_text(
        json.dumps(
            {
                "case_id": CASE_ID,
                "domain_width_m": baseline["geometry"]["domain_width_m"],
                "domain_height_m": baseline["geometry"]["domain_height_m"],
                "mesh_scale": args.mesh_scale,
                "pressure_step_mpa": args.pressure_step_mpa,
                "duration_seconds": args.duration_seconds,
                "time_steps": args.time_steps,
                "heterogeneous_materials": args.heterogeneous_materials,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"case={CASE_ID}, project={project}, mesh={quadratic}, "
        f"solver_run={args.run}"
    )


if __name__ == "__main__":
    main()
