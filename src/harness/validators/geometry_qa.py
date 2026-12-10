"""Tier 1 deterministic CAD, mesh, and 2D Z-slice FDM geometry QA validator.

Performs hard physics-grounded checks against the active :class:`CalibrationProfile`
(default: Bambu Lab P2S 0.4 mm hardened nozzle, 256^3 mm build volume, 245x245x250 mm
safe AMS envelope, 18x28 mm front-left cutter exclusion zone) and emits a strict
:class:`harness.contracts.GeometryQAReport` plus a fast (<200 ms) Pillow diagnostic
map ``renders/sheet4_footprint.png``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import shapely
from shapely.geometry.base import BaseGeometry

from harness.cad_lib.profiles import (
    has_incompatible_monolithic_materials,
    load_calibration_profile,
    normalize_material_id,
)
from harness.config import IterationFiles
from harness.contracts import (
    CalibrationProfile,
    GeometryQAReport,
    MaterialId,
    QAFinding,
    Severity,
)
from harness.io_atomic import sha256_file
from harness.mesh.io import load_mesh_cad_mm
from harness.mesh.slicing import build_manifold_with_repair
from harness.render.panels import render_footprint_map
from harness.validators.geometry_checks import (
    analyze_envelope_and_cutter,
    analyze_overhangs,
    analyze_stability,
    analyze_z_slices,
    check_brep_step,
    count_mesh_solids,
)
from harness.validators.structural_checks import analyze_structural_protrusions


def _resolve_status(findings: Sequence[QAFinding]) -> tuple[Literal["pass", "warn", "fail"], bool]:
    has_hard_fail = any(f.severity in (Severity.FAIL, Severity.CRITICAL) for f in findings)
    if has_hard_fail:
        return ("fail", False)
    if any(f.severity is Severity.WARN for f in findings):
        return ("warn", True)
    return ("pass", True)


def run_geometry_qa(
    model_path: Path | str,
    *,
    step_path: Path | str | None = None,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    part_materials: Sequence[str | MaterialId] | None = None,
    ams_mode: bool = True,
    plate_coordinates: bool = False,
    slice_step_mm: float = 0.4,
    render_footprint: bool = True,
    footprint_out_path: Path | str | None = None,
    profile: CalibrationProfile | None = None,
    design_load_n: float | None = None,
    structural_exempt: bool | None = None,
) -> GeometryQAReport:
    """Execute Tier 1 deterministic CAD + mesh + Z-slice FDM QA and return ``GeometryQAReport``."""
    m_path = Path(model_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Model file not found: {m_path}")

    s_path = Path(step_path) if step_path is not None else None
    cal = profile or load_calibration_profile()
    mat_id = normalize_material_id(material)
    resolved_part_mats = (
        [normalize_material_id(m) for m in part_materials] if part_materials else [mat_id]
    )

    findings: list[QAFinding] = []

    # 1. Optional OCCT B-Rep validation (.step)
    step_res = check_brep_step(s_path)
    findings.extend(step_res.findings)

    # 2. Monolithic PLA + PETG-CF incompatibility hard-fail
    mixed_incompatible = has_incompatible_monolithic_materials(resolved_part_mats)
    if mixed_incompatible:
        findings.append(
            QAFinding(
                code="MIXED_INCOMPATIBLE_MATERIALS",
                severity=Severity.CRITICAL,
                message=(
                    f"Incompatible polymers {sorted(set(resolved_part_mats))} cannot be printed "
                    "in a single monolithic body/plate (PLA and PETG-CF do not bond and require "
                    "conflicting nozzle/bed temperatures)."
                ),
                suggestion=(
                    "Split into separate mechanically joined parts printed on separate plates, "
                    "or use PLA Basic across all AMS slots."
                ),
            )
        )

    # 3. Load mesh & run watertightness / manifold repair cascade
    model_sha256 = sha256_file(m_path)
    raw_mesh = load_mesh_cad_mm(m_path, process=True)
    mesh, manifold, is_watertight, is_manifold, repairs_applied = build_manifold_with_repair(
        raw_mesh
    )
    solid_count = step_res.solid_count or count_mesh_solids(mesh, manifold)

    if repairs_applied:
        findings.append(
            QAFinding(
                code="MESH_REPAIRS_APPLIED",
                severity=Severity.INFO,
                message=f"Applied automatic mesh repairs: {', '.join(repairs_applied)}.",
            )
        )
    if not is_manifold:
        findings.append(
            QAFinding(
                code="NON_MANIFOLD_MESH",
                severity=Severity.FAIL,
                message="Mesh is non-manifold after trimesh + manifold3d repair cascade.",
                suggestion="Eliminate self-intersections, zero-thickness faces, or open shells.",
            )
        )
    elif not is_watertight:
        findings.append(
            QAFinding(
                code="NON_WATERTIGHT_MESH",
                severity=Severity.FAIL,
                message="Mesh is not watertight (contains open boundary edges).",
                suggestion="Close open surface boundaries before slicing.",
            )
        )

    # 4. Bounding box, build volume, safe AMS envelope, and cutter exclusion zone
    env_res = analyze_envelope_and_cutter(
        mesh,
        profile=cal,
        ams_mode=ams_mode,
        plate_coordinates=plate_coordinates,
    )
    findings.extend(env_res.findings)

    # 5. Material thresholds & bed-aware overhang analysis
    oh_res = analyze_overhangs(mesh, env_res.z_min_mm, material=mat_id, profile=cal)
    findings.extend(oh_res.findings)

    # 6. Layered 2D Z-slice analyzer (walls, floating islands, bridges/cantilevers)
    volume_mm3 = float(manifold.volume()) if manifold is not None else abs(float(mesh.volume))
    volume_cm3 = round(max(0.0, volume_mm3) / 1000.0, 4)

    slice_res = analyze_z_slices(
        mesh,
        manifold,
        z_min_mm=env_res.z_min_mm,
        z_max_mm=float(env_res.bbox_max_mm[2]),
        material=mat_id,
        profile=cal,
        slice_step_mm=slice_step_mm,
    )
    findings.extend(slice_res.findings)

    # 7. Bed contact footprint & tipping stability (A_0, H_0, CoM in H_0, H/r_min, auto-brim)
    stab_res = analyze_stability(
        mesh,
        manifold,
        z_min_mm=env_res.z_min_mm,
        height_mm=float(env_res.bbox_mm[2]),
        profile=cal,
    )
    findings.extend(stab_res.findings)

    # 7b. Fast structural screening for fragile cantilevered protrusions, Z-layer bending & roots
    struct_res = analyze_structural_protrusions(
        mesh,
        manifold,
        material=mat_id,
        profile=cal,
        step_path=s_path,
        model_path=m_path,
        z_slices=slice_res.slices,
        design_load_n=design_load_n,
        structural_exempt=structural_exempt,
    )
    findings.extend(struct_res.findings)

    status, ok = _resolve_status(findings)

    # 8. Fast 2D Pillow footprint & stability diagnostic image
    footprint_image_str: str | None = None
    if render_footprint:
        non_empty_geoms = [g for _, g in slice_res.slices if not g.is_empty]
        envelope_geom: BaseGeometry = (
            shapely.unary_union(non_empty_geoms) if non_empty_geoms else stab_res.footprint_geom
        )
        out_img = (
            Path(footprint_out_path)
            if footprint_out_path is not None
            else m_path.parent / IterationFiles.RENDERS_DIR / IterationFiles.SHEET4_FOOTPRINT
        )
        render_footprint_map(
            out_img,
            footprint_geom=stab_res.footprint_geom,
            hull_geom=stab_res.hull_geom,
            envelope_geom=envelope_geom,
            stability=stab_res.summary,
            walls=slice_res.walls,
            overhangs=oh_res.summary,
            floating_islands=slice_res.floating_islands,
            bbox_mm=env_res.bbox_mm,
            status=status,
            is_manifold=is_manifold,
            profile=cal,
        )
        footprint_image_str = str(out_img)

    return GeometryQAReport(
        ok=ok,
        status=status,
        material=mat_id,
        part_materials=resolved_part_mats,
        model_path=str(m_path),
        model_sha256=model_sha256,
        step_path=str(s_path) if s_path is not None else None,
        step_sha256=step_res.step_sha256,
        bbox_mm=env_res.bbox_mm,
        bbox_min_mm=env_res.bbox_min_mm,
        bbox_max_mm=env_res.bbox_max_mm,
        z_min_mm=round(env_res.z_min_mm, 4),
        volume_cm3=volume_cm3,
        triangle_count=len(mesh.faces),
        brep_valid=step_res.brep_valid,
        solid_count=solid_count,
        mixed_incompatible_materials=mixed_incompatible,
        exceeds_build_volume=env_res.exceeds_build_volume,
        exceeds_safe_ams_envelope=env_res.exceeds_safe_ams_envelope,
        intersects_cutter_zone=env_res.intersects_cutter_zone,
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        repairs_applied=repairs_applied,
        walls=slice_res.walls,
        overhangs=oh_res.summary,
        floating_islands=slice_res.floating_islands,
        max_bridge_span_mm=round(slice_res.max_bridge_span_mm, 3),
        max_cantilever_mm=round(slice_res.max_cantilever_mm, 3),
        stability=stab_res.summary,
        footprint_image_path=footprint_image_str,
        findings=findings,
    )


__all__ = [
    "render_footprint_map",
    "run_geometry_qa",
]
