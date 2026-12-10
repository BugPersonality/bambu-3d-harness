"""Parametric FDM joints, alignment pins, dovetails, snap-fits, and bed chamfers.

All returned ``build123d.Part`` solids follow the canonical CAD coordinate contract:
Z-up, right-handed, millimeters. Positive solids rest flat at ``Z_min = 0.0``;
subtractive pocket/socket cutters align their mating mouth at ``Z = 0.0`` with a
``+0.5 mm`` top boolean overshoot to eliminate coplanar OCCT artifacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import build123d as bd

from harness.cad_lib.profiles import get_clearance, normalize_material_id
from harness.contracts import CalibrationProfile, FitClass, MaterialId


@dataclass(frozen=True)
class SnapFitResult:
    """Generated cantilever snap-fit geometry alongside DfAM validation metadata."""

    part: bd.Part
    estimated_strain_pct: float
    xy_oriented: bool
    warnings: list[str] = field(default_factory=list)


def alignment_socket_diameter(
    pin_diameter_mm: float,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    *,
    profile: CalibrationProfile | None = None,
) -> float:
    """Return socket bore diameter (mm) including per-side P2S CAD clearance."""
    if pin_diameter_mm <= 0:
        raise ValueError(f"pin_diameter_mm must be positive, got {pin_diameter_mm}")
    clearance = get_clearance(material, fit, profile=profile)
    return pin_diameter_mm + 2.0 * clearance


def alignment_pin(
    diameter_mm: float = 6.0,
    length_mm: float = 8.0,
    lead_in_chamfer_mm: float = 0.5,
    bottom_chamfer_mm: float = 0.4,
) -> bd.Part:
    """Build a cylindrical alignment pin centered in XY, resting at ``Z = 0.0``.

    Includes a 45-degree top lead-in chamfer (default ``0.5 mm``) for reliable
    hand assembly and an optional bottom 45-degree elephant-foot relief chamfer.
    """
    if diameter_mm <= 0 or length_mm <= 0:
        raise ValueError("diameter_mm and length_mm must be positive")

    radius = diameter_mm / 2.0
    max_chamfer = min(radius * 0.45, length_mm * 0.35)
    top_ch = max(0.0, min(lead_in_chamfer_mm, max_chamfer))
    bot_ch = max(0.0, min(bottom_chamfer_mm, max_chamfer))

    with bd.BuildPart() as bp:
        bd.Cylinder(
            radius=radius,
            height=length_mm,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        )
        if top_ch > 0.01:
            top_edges = bp.edges().filter_by(lambda e: abs(e.center().Z - length_mm) < 0.05)
            if top_edges:
                bd.chamfer(top_edges, length=top_ch)
        if bot_ch > 0.01:
            bot_edges = bp.edges().filter_by(lambda e: abs(e.center().Z) < 0.05)
            if bot_edges:
                bd.chamfer(bot_edges, length=bot_ch)

    part = bp.part
    assert part is not None
    return part


def alignment_socket(
    pin_diameter_mm: float = 6.0,
    depth_mm: float = 8.5,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    lead_in_chamfer_mm: float = 0.5,
    overshoot_mm: float = 0.5,
    *,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a subtractive socket cutter centered in XY with mouth at ``Z = 0.0``.

    The bore extends down to ``Z = -depth_mm`` with per-side clearance applied,
    a 45-degree lead-in cone of ``lead_in_chamfer_mm`` at ``Z = 0.0``, and
    ``+overshoot_mm`` above ``Z = 0.0`` for clean OCCT boolean subtraction.
    """
    if depth_mm <= 0:
        raise ValueError(f"depth_mm must be positive, got {depth_mm}")

    bore_dia = alignment_socket_diameter(pin_diameter_mm, material, fit, profile=profile)
    bore_r = bore_dia / 2.0
    chamfer = max(0.0, min(lead_in_chamfer_mm, depth_mm * 0.4, bore_r * 0.8))

    # Build cutter via revolution in XZ plane: Z from -depth_mm to +overshoot_mm
    pts: list[tuple[float, float]] = [
        (0.0, -depth_mm),
        (bore_r, -depth_mm),
    ]
    if chamfer > 0.01:
        pts.append((bore_r, -chamfer))
        pts.append((bore_r + chamfer, 0.0))
        if overshoot_mm > 0:
            pts.append((bore_r + chamfer, overshoot_mm))
        pts.append((0.0, overshoot_mm))
    else:
        top_z = max(0.0, overshoot_mm)
        pts.append((bore_r, top_z))
        pts.append((0.0, top_z))

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.revolve(axis=bd.Axis.Z)

    part = bp.part
    assert part is not None
    return part


def dovetail_tenon(
    base_width_mm: float = 10.0,
    height_mm: float = 5.0,
    length_mm: float = 15.0,
    angle_deg: float = 60.0,
    lead_in_chamfer_mm: float = 0.5,
) -> bd.Part:
    """Build a sliding dovetail tenon along Y, centered in XY, resting at ``Z = 0.0``.

    ``base_width_mm`` is the narrow neck width at ``Z = 0.0``; the tenon flares
    outward toward ``Z = height_mm`` at ``angle_deg`` from horizontal.
    """
    if base_width_mm <= 0 or height_mm <= 0 or length_mm <= 0:
        raise ValueError("base_width_mm, height_mm, and length_mm must be positive")
    if not (35.0 <= angle_deg <= 85.0):
        raise ValueError(f"angle_deg must be between 35 and 85 degrees, got {angle_deg}")

    flare = height_mm / math.tan(math.radians(angle_deg))
    half_bot = base_width_mm / 2.0
    half_top = half_bot + flare

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(
                    (-half_bot, 0.0),
                    (half_bot, 0.0),
                    (half_top, height_mm),
                    (-half_top, height_mm),
                    close=True,
                )
            bd.make_face()
        bd.extrude(amount=length_mm / 2.0, both=True)
        ch = max(
            0.0,
            min(lead_in_chamfer_mm, height_mm * 0.25, base_width_mm * 0.2, length_mm * 0.2),
        )
        if ch > 0.01:
            front_edges = bp.edges().filter_by(
                lambda e: abs(abs(e.center().Y) - length_mm / 2.0) < 0.05
            )
            if front_edges:
                bd.chamfer(front_edges, length=ch)

    part = bp.part
    assert part is not None
    return part


def dovetail_slot(
    base_width_mm: float = 10.0,
    height_mm: float = 5.0,
    length_mm: float = 15.0,
    angle_deg: float = 60.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    overshoot_mm: float = 0.5,
    *,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a subtractive dovetail slot cutter offset by calibrated P2S clearance.

    Matches :func:`dovetail_tenon` with perpendicular wall clearance applied to both
    slanted flanks, top ceiling, and longitudinal end overshoot.
    """
    if base_width_mm <= 0 or height_mm <= 0 or length_mm <= 0:
        raise ValueError("base_width_mm, height_mm, and length_mm must be positive")
    if not (35.0 <= angle_deg <= 85.0):
        raise ValueError(f"angle_deg must be between 35 and 85 degrees, got {angle_deg}")

    clearance = get_clearance(material, fit, profile=profile)
    tan_angle = math.tan(math.radians(angle_deg))
    # Horizontal offset needed so perpendicular gap along slanted flank equals `clearance`
    dx_flank = clearance / math.sin(math.radians(angle_deg))
    top_z = height_mm + clearance
    bot_z = -max(0.0, overshoot_mm)
    half_bot = base_width_mm / 2.0 + dx_flank
    half_top = base_width_mm / 2.0 + (top_z / tan_angle) + dx_flank
    half_bot_ext = max(0.5, half_bot + (bot_z / tan_angle))

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(
                    (-half_bot_ext, bot_z),
                    (half_bot_ext, bot_z),
                    (half_top, top_z),
                    (-half_top, top_z),
                    close=True,
                )
            bd.make_face()
        bd.extrude(amount=(length_mm / 2.0) + max(0.0, overshoot_mm), both=True)

    part = bp.part
    assert part is not None
    return part


def cantilever_snap_fit(
    length_mm: float = 14.0,
    base_thickness_mm: float = 2.0,
    tip_thickness_mm: float = 1.0,
    width_mm: float = 6.0,
    hook_overhang_mm: float = 1.2,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    orientation: Literal["xy", "z"] = "xy",
) -> SnapFitResult:
    """Build a tapered cantilever snap-fit clip with PETG-CF & XY orientation checks.

    For FDM printability, ``orientation="xy"`` lays the cantilever beam profile flat
    in the XY plane (extruded vertically by ``width_mm`` in Z) so extrusion paths
    carry tensile bending stress along continuous XY filaments instead of across
    weak Z layer lines.
    """
    if length_mm <= 0 or base_thickness_mm <= 0 or tip_thickness_mm <= 0 or width_mm <= 0:
        raise ValueError("Cantilever snap-fit dimensions must be strictly positive")
    if tip_thickness_mm > base_thickness_mm:
        raise ValueError("tip_thickness_mm must be <= base_thickness_mm for tapered snap-fit")
    if hook_overhang_mm <= 0:
        raise ValueError("hook_overhang_mm must be positive")

    mat_id = normalize_material_id(material)
    warnings: list[str] = []

    xy_oriented = orientation == "xy"
    if not xy_oriented:
        warnings.append(
            "Cantilever snap-fit oriented along Z axis: bending loads cross weak Z layer "
            "lines (40-60% weaker). Reorient flat in XY plane."
        )

    if mat_id == str(MaterialId.PETG_CF):
        warnings.append(
            "PETG-CF has low elongation at break (~1-2%) and is prone to brittle fracture "
            "in thin snap-fits. Prefer PLA Basic or threaded/dovetail joints for PETG-CF."
        )

    # Tapered cantilever beam bending strain estimate: eps = 1.5 * h0 * y / (K * L^2)
    taper_ratio = tip_thickness_mm / base_thickness_mm
    k_factor = 1.0 + 0.18 * (1.0 - taper_ratio)  # ~1.09 for 2:1 taper
    strain_pct = (1.5 * base_thickness_mm * hook_overhang_mm / (k_factor * (length_mm**2))) * 100.0

    max_strain_pct = 1.2 if mat_id == str(MaterialId.PETG_CF) else 2.0
    if strain_pct > max_strain_pct:
        warnings.append(
            f"Estimated root bending strain {strain_pct:.2f}% exceeds {max_strain_pct:.1f}% "
            f"safe limit for {mat_id}. Increase beam length or reduce base thickness/overhang."
        )

    # 2D profile in XY: root at X=0 (thickness base_thickness_mm), tip at X=length_mm,
    # retention barb protruding in +Y by hook_overhang_mm with 45 deg lead-in ramp.
    # Clamp strictly so 0 < hook_return_x < hook_peak_x < length_mm even on short beams.
    tip_margin = min(0.5, length_mm * 0.1)
    hook_return_x = min(
        length_mm - 2.0 * tip_margin,
        max(length_mm * 0.45, length_mm - hook_overhang_mm * 2.2),
    )
    hook_peak_x = min(
        length_mm - tip_margin,
        max(hook_return_x + tip_margin, length_mm - hook_overhang_mm * 1.1),
    )

    return_y = tip_thickness_mm + (base_thickness_mm - tip_thickness_mm) * (
        1.0 - hook_return_x / length_mm
    )
    profile_pts = [
        (0.0, 0.0),
        (length_mm, 0.0),
        (length_mm, tip_thickness_mm),
        (hook_peak_x, tip_thickness_mm + hook_overhang_mm),
        (hook_return_x, tip_thickness_mm + hook_overhang_mm),
        (hook_return_x, return_y),
        (0.0, base_thickness_mm),
    ]

    with bd.BuildPart() as bp:
        if xy_oriented:
            with bd.BuildSketch(bd.Plane.XY):
                with bd.BuildLine():
                    bd.Polyline(*profile_pts, close=True)
                bd.make_face()
            bd.extrude(amount=width_mm)
        else:
            # Vertical Z-oriented beam (flagged with warning above)
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    bd.Polyline(*[(y, x) for x, y in profile_pts], close=True)
                bd.make_face()
            bd.extrude(amount=width_mm / 2.0, both=True)

    part = bp.part
    assert part is not None
    # Ensure Z_min == 0.0
    bb = part.bounding_box()
    if abs(bb.min.Z) > 1e-6:
        part = bd.Pos(0.0, 0.0, -bb.min.Z) * part

    return SnapFitResult(
        part=part,
        estimated_strain_pct=round(strain_pct, 3),
        xy_oriented=xy_oriented,
        warnings=warnings,
    )


def apply_bottom_chamfer(
    part: bd.Part,
    chamfer_mm: float = 0.5,
    *,
    z_tol_mm: float = 0.05,
) -> bd.Part:
    """Apply a 45-degree chamfer to bottom bed-contact edges instead of steep fillets.

    45-degree bottom chamfers eliminate elephant-foot binding and overhang curling
    that occur when fillets start near 90 degrees from vertical on the build plate.
    """
    if chamfer_mm <= 0:
        return part
    bb = part.bounding_box()
    z_min = bb.min.Z
    bottom_edges = part.edges().filter_by(
        lambda e: (
            abs(e.bounding_box().min.Z - z_min) <= z_tol_mm
            and abs(e.bounding_box().max.Z - z_min) <= z_tol_mm
        )
    )
    if not bottom_edges:
        return part

    # Safely clamp chamfer length if a feature is thinner than requested chamfer
    z_height = bb.max.Z - bb.min.Z
    safe_chamfer = min(chamfer_mm, z_height * 0.4)
    if safe_chamfer <= 0.01:
        return part

    # Try requested chamfer; fall back gracefully to smaller radius if OCCT rejects tight corners
    for scale in (1.0, 0.7, 0.5):
        attempt = safe_chamfer * scale
        try:
            chamfered = bd.chamfer(bottom_edges, length=attempt)
            if isinstance(chamfered, bd.Part):
                return chamfered
            return bd.Part(chamfered.wrapped)
        except Exception:
            continue
    return part


def safe_edge_radius(edge: bd.Edge) -> float | None:
    """Safely return the radius (mm) of a circular ``build123d.Edge``, or ``None``.

    Avoids the ``build123d`` gotcha where ``hasattr(edge, "radius")`` raises
    ``ValueError: Shape could not be reduced to a circle`` on non-circular edges.
    """
    geom_type = getattr(edge, "geom_type", None)
    geom_name = getattr(geom_type, "name", str(geom_type))
    if geom_type != bd.GeomType.CIRCLE and geom_name != "CIRCLE":
        return None
    try:
        r = float(edge.radius)
    except (AttributeError, ValueError, RuntimeError, TypeError):
        return None
    return r if math.isfinite(r) and r > 0.0 else None


__all__ = [
    "SnapFitResult",
    "alignment_pin",
    "alignment_socket",
    "alignment_socket_diameter",
    "apply_bottom_chamfer",
    "cantilever_snap_fit",
    "dovetail_slot",
    "dovetail_tenon",
    "safe_edge_radius",
]
