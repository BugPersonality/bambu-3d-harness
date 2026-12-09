"""Neodymium magnet pocket cutters (press-fit and pause-print captive).

Subtractive cutters align their top reference face at ``Z = 0.0`` so CAD scripts can
position them directly on any top face via ``Pos(x, y, face_z) * cutter``.
"""

from __future__ import annotations

from dataclasses import dataclass

import build123d as bd

from harness.cad_lib.profiles import get_clearance
from harness.contracts import CalibrationProfile, FitClass, MaterialId


@dataclass(frozen=True)
class CaptiveMagnetPocket:
    """Captive pause-print magnet pocket cutter plus pause-layer Z offset metadata."""

    cutter: bd.Part
    pocket_diameter_mm: float
    pocket_height_mm: float
    top_skin_mm: float
    pause_z_offset_from_top_mm: float


def magnet_pocket_press_fit(
    diameter_mm: float = 6.0,
    thickness_mm: float = 3.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    lead_in_chamfer_mm: float = 0.4,
    depth_clearance_mm: float = 0.15,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a subtractive open-top press-fit disc magnet pocket cutter (mouth at ``Z = 0``)."""
    if diameter_mm <= 0 or thickness_mm <= 0:
        raise ValueError("diameter_mm and thickness_mm must be positive")
    clearance = get_clearance(material, FitClass.PRESS, profile=profile)
    bore_r = (diameter_mm / 2.0) + clearance
    depth = thickness_mm + max(0.0, depth_clearance_mm)
    chamfer = max(0.0, min(lead_in_chamfer_mm, depth * 0.35, bore_r * 0.5))
    top_z = max(0.0, overshoot_mm)

    pts: list[tuple[float, float]] = [
        (0.0, -depth),
        (bore_r, -depth),
    ]
    if chamfer > 0.01:
        pts.append((bore_r, -chamfer))
        pts.append((bore_r + chamfer, 0.0))
        if top_z > 0:
            pts.append((bore_r + chamfer, top_z))
        pts.append((0.0, top_z))
    else:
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


def magnet_pocket_captive(
    diameter_mm: float = 6.0,
    thickness_mm: float = 3.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    top_skin_mm: float = 0.6,
    z_clearance_mm: float = 0.25,
    profile: CalibrationProfile | None = None,
) -> CaptiveMagnetPocket:
    """Build an enclosed captive pause-print disc magnet pocket below ``Z = 0.0``.

    Uses snug XY clearance so the magnet drops cleanly into the pocket during an
    ``M400 U1`` pause without forcing the print head out of alignment, and leaves
    at least ``top_skin_mm`` (default ``0.6 mm``, 3 layers at ``0.2 mm``) of sealing
    skin above the magnet.
    """
    if diameter_mm <= 0 or thickness_mm <= 0:
        raise ValueError("diameter_mm and thickness_mm must be positive")
    if top_skin_mm < 0.4:
        raise ValueError(
            f"top_skin_mm must be >= 0.4 mm (2 layers minimum), got {top_skin_mm:.2f} mm"
        )

    clearance = get_clearance(material, FitClass.SNUG, profile=profile)
    pocket_dia = diameter_mm + 2.0 * clearance
    pocket_height = thickness_mm + max(0.15, z_clearance_mm)

    with (
        bd.BuildPart() as bp,
        bd.Locations((0.0, 0.0, -(top_skin_mm + pocket_height))),
    ):
        bd.Cylinder(
            radius=pocket_dia / 2.0,
            height=pocket_height,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        )

    part = bp.part
    assert part is not None
    return CaptiveMagnetPocket(
        cutter=part,
        pocket_diameter_mm=pocket_dia,
        pocket_height_mm=pocket_height,
        top_skin_mm=top_skin_mm,
        pause_z_offset_from_top_mm=-top_skin_mm,
    )


def magnet_bar_pocket(
    length_mm: float,
    width_mm: float,
    thickness_mm: float,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.PRESS,
    *,
    corner_fillet_mm: float = 0.4,
    depth_clearance_mm: float = 0.15,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a subtractive rectangular bar-magnet pocket cutter with mouth at ``Z = 0.0``."""
    if length_mm <= 0 or width_mm <= 0 or thickness_mm <= 0:
        raise ValueError("length_mm, width_mm, and thickness_mm must be positive")
    clearance = get_clearance(material, fit, profile=profile)
    lx = length_mm + 2.0 * clearance
    ly = width_mm + 2.0 * clearance
    depth = thickness_mm + max(0.0, depth_clearance_mm)
    top_z = max(0.0, overshoot_mm)
    fillet_r = max(0.0, min(corner_fillet_mm, min(lx, ly) * 0.25))

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY.offset(-depth)) as sk:
            bd.Rectangle(lx, ly)
            if fillet_r > 0.05:
                bd.fillet(sk.vertices(), radius=fillet_r)
        bd.extrude(amount=depth + top_z)

    part = bp.part
    assert part is not None
    return part


__all__ = [
    "CaptiveMagnetPocket",
    "magnet_bar_pocket",
    "magnet_pocket_captive",
    "magnet_pocket_press_fit",
]
