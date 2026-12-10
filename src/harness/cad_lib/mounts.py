"""Support-free FDM mounting and horizontal tunnel primitives (keyholes, teardrops, gothic vaults).

All positive solids and subtractive cutters adhere to the P2S 43-degree self-supporting
overhang ceiling so horizontal bores, dispenser tunnels, and blind wall-mount keyholes
print cleanly without supports or bridge sag.
"""

from __future__ import annotations

import math
from typing import Literal

import build123d as bd

from harness.cad_lib.profiles import get_clearance
from harness.contracts import CalibrationProfile, FitClass, MaterialId


def _gothic_arch_points(
    width_mm: float,
    straight_height_mm: float = 0.0,
    *,
    overhang_deg: float = 43.0,
    n_arc: int = 32,
) -> list[tuple[float, float]]:
    """Return closed 2D polyline vertices for a symmetric gothic arch centered in X.

    Flat base lies at ``Y = 0.0`` spanning ``[-width_mm/2, +width_mm/2]``, vertical walls
    rise to ``Y = straight_height_mm``, circular tangent shoulders curve smoothly up to
    ``overhang_deg`` from vertical, and crisp straight tangent slopes meet at the pointed apex
    ``(0.0, straight_height_mm + (width_mm / 2) / sin(overhang_deg))``.
    """
    if width_mm <= 0.0:
        raise ValueError(f"width_mm must be positive, got {width_mm}")
    if straight_height_mm < 0.0:
        raise ValueError(f"straight_height_mm must be >= 0, got {straight_height_mm}")
    if not (25.0 <= overhang_deg <= 60.0):
        raise ValueError(f"overhang_deg must be between 25 and 60 degrees, got {overhang_deg}")
    if n_arc < 4:
        raise ValueError(f"n_arc must be >= 4, got {n_arc}")

    r = width_mm / 2.0
    th = math.radians(overhang_deg)
    apex_y = straight_height_mm + r / math.sin(th)
    half_seg = max(4, n_arc // 2)

    pts: list[tuple[float, float]] = [(-r, 0.0), (r, 0.0)]
    if straight_height_mm > 1e-6:
        pts.append((r, straight_height_mm))

    # Right circular shoulder: angle 0 -> th (avoid duplicating start point)
    for k in range(1, half_seg + 1):
        a = th * (k / half_seg)
        pts.append((r * math.cos(a), straight_height_mm + r * math.sin(a)))

    # Pointed self-supporting gothic apex
    pts.append((0.0, apex_y))

    # Left circular shoulder: angle (pi - th) -> pi
    for k in range(half_seg + 1):
        a = math.pi - th + th * (k / half_seg)
        x_val = r * math.cos(a)
        y_val = straight_height_mm + r * math.sin(a)
        if k == half_seg and straight_height_mm <= 1e-6:
            # Avoid duplicating (-r, 0.0) closing vertex
            continue
        pts.append((x_val, y_val))

    return pts


def gothic_vault_profile(
    width_mm: float,
    straight_height_mm: float = 0.0,
    *,
    overhang_deg: float = 43.0,
    n_arc: int = 32,
) -> bd.Face:
    """Build a support-free gothic vault 2D :class:`build123d.Face` in the XY plane.

    Intended to be placed onto a vertical sketch plane (e.g. ``Plane.YZ`` or ``Plane.XZ``)
    and extruded horizontally to create self-supporting tunnels, dispenser cavities, or arches
    whose ceiling never exceeds ``overhang_deg`` from vertical (default ``43°``).
    """
    pts = _gothic_arch_points(
        width_mm,
        straight_height_mm,
        overhang_deg=overhang_deg,
        n_arc=n_arc,
    )
    with bd.BuildSketch(bd.Plane.XY) as sk:
        with bd.BuildLine():
            bd.Polyline(*pts, close=True)
        bd.make_face()
    faces = list(sk.faces())
    if not faces:
        raise RuntimeError("Failed to construct gothic_vault_profile face")
    return faces[0]


def teardrop_bore(
    diameter_mm: float,
    length_mm: float,
    *,
    apex_angle_deg: float = 45.0,
    axis: Literal["X", "Y"] = "X",
    n_arc: int = 44,
) -> bd.Part:
    """Build a support-free horizontal teardrop bore cutter centered at the origin.

    The circular bore (radius ``diameter_mm / 2``) transitions cleanly into a pointed
    self-supporting ``+Z`` apex whose roof flanks sit at ``apex_angle_deg`` from vertical
    (default ``45°``; use ``43°`` for conservative P2S margin). Extruded symmetrically
    ``[-length_mm/2, +length_mm/2]`` along ``axis`` (``"X"`` or ``"Y"``).
    """
    if diameter_mm <= 0.0 or length_mm <= 0.0:
        raise ValueError("diameter_mm and length_mm must be strictly positive")
    if not (25.0 <= apex_angle_deg <= 60.0):
        raise ValueError(f"apex_angle_deg must be between 25 and 60 degrees, got {apex_angle_deg}")
    axis_norm = axis.upper()
    if axis_norm not in {"X", "Y"}:
        raise ValueError(f"axis must be 'X' or 'Y', got {axis!r}")
    if n_arc < 12:
        raise ValueError(f"n_arc must be >= 12, got {n_arc}")

    r = diameter_mm / 2.0
    th = math.radians(apex_angle_deg)
    # Circular arc from left tangent (pi - th) around bottom (-pi/2) to right tangent (2*pi + th)
    a_start = math.pi - th
    a_end = 2.0 * math.pi + th
    pts: list[tuple[float, float]] = [
        (
            r * math.cos(a_start + (a_end - a_start) * (k / n_arc)),
            r * math.sin(a_start + (a_end - a_start) * (k / n_arc)),
        )
        for k in range(n_arc + 1)
    ]
    # Top apex strictly in +Z (local +Y of Plane.YZ and Plane.XZ)
    pts.append((0.0, r / math.sin(th)))

    sketch_plane = bd.Plane.YZ if axis_norm == "X" else bd.Plane.XZ
    with bd.BuildPart() as bp:
        with bd.BuildSketch(sketch_plane):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.extrude(amount=length_mm / 2.0, both=True)

    part = bp.part
    assert part is not None
    return part


def keyhole_mount_cutter(
    head_diameter_mm: float = 8.5,
    shaft_diameter_mm: float = 4.5,
    head_thickness_mm: float = 3.5,
    slot_travel_mm: float = 8.0,
    back_wall_mm: float = 2.4,
    *,
    blind: bool = True,
    roof_angle_deg: float = 43.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SLIDING,
    overshoot_mm: float = 0.5,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a support-free wall keyhole mount cutter with ``43°`` flared shoulder & blind roof.

    Designed for parts printed flat on their wall-contact back face (``Z = 0.0``):
    - Entry bore centered at ``(0, 0)``; narrow shaft slot extends along ``+Y`` by
      ``slot_travel_mm``.
    - Internal step from ``shaft_diameter_mm`` to ``head_diameter_mm`` flares at
      ``roof_angle_deg`` (default ``43°``) instead of a 90° flat overhang.
    - When ``blind=True``, the top of the head pocket closes via a self-supporting
      ``roof_angle_deg`` peaked vault so zero horizontal bridging or supports are required.
    - Includes ``-overshoot_mm`` protrusion below ``Z = 0.0`` for clean OCCT subtraction.
    """
    if head_diameter_mm <= 0.0 or shaft_diameter_mm <= 0.0:
        raise ValueError("head_diameter_mm and shaft_diameter_mm must be positive")
    if head_diameter_mm <= shaft_diameter_mm + 0.5:
        raise ValueError(
            f"head_diameter_mm ({head_diameter_mm}) must exceed shaft_diameter_mm "
            f"({shaft_diameter_mm}) by at least 0.5 mm"
        )
    if head_thickness_mm <= 0.0 or slot_travel_mm <= 0.0 or back_wall_mm <= 0.0:
        raise ValueError("head_thickness_mm, slot_travel_mm, and back_wall_mm must be positive")
    if not (25.0 <= roof_angle_deg <= 50.0):
        raise ValueError(f"roof_angle_deg must be between 25 and 50 degrees, got {roof_angle_deg}")
    if overshoot_mm < 0.0:
        raise ValueError(f"overshoot_mm must be >= 0, got {overshoot_mm}")

    clearance = get_clearance(material, fit, profile=profile)
    r_head = head_diameter_mm / 2.0 + clearance
    r_shaft = shaft_diameter_mm / 2.0 + clearance
    tan_roof = math.tan(math.radians(roof_angle_deg))

    z_start = -overshoot_mm
    z_flare_bot = back_wall_mm
    flare_h = (r_head - r_shaft) / tan_roof
    z_flare_top = z_flare_bot + flare_h
    z_head_top = z_flare_top + head_thickness_mm
    y_mid = 0.5 * slot_travel_mm

    with bd.BuildPart() as bp:
        # 1. Full-diameter entry cylinder at (0, 0) from back face through head chamber
        with bd.Locations((0.0, 0.0, z_start)):
            bd.Cylinder(
                radius=r_head,
                height=(z_head_top - z_start),
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )

        # 2. Narrow screw-shaft slot along +Y through back_wall_mm
        with bd.BuildSketch(bd.Plane.XY.offset(z_start)), bd.Locations((0.0, y_mid)):
            bd.SlotOverall(slot_travel_mm + 2.0 * r_shaft, 2.0 * r_shaft, rotation=90)
        bd.extrude(amount=(z_flare_bot - z_start))

        # 3. Self-supporting flared loft from shaft slot to full head chamber
        with bd.BuildSketch(bd.Plane.XY.offset(z_flare_bot)), bd.Locations((0.0, y_mid)):
            bd.SlotOverall(slot_travel_mm + 2.0 * r_shaft, 2.0 * r_shaft, rotation=90)
        with bd.BuildSketch(bd.Plane.XY.offset(z_flare_top)), bd.Locations((0.0, y_mid)):
            bd.SlotOverall(slot_travel_mm + 2.0 * r_head, 2.0 * r_head, rotation=90)
        bd.loft(ruled=True)

        # 4. Screw-head travel chamber
        with bd.BuildSketch(bd.Plane.XY.offset(z_flare_top)), bd.Locations((0.0, y_mid)):
            bd.SlotOverall(slot_travel_mm + 2.0 * r_head, 2.0 * r_head, rotation=90)
        bd.extrude(amount=head_thickness_mm)

        # 5. Self-supporting blind roof vault (or clean through-cut overshoot)
        if blind:
            apex_half = 0.04
            roof_h = max(0.2, (r_head - apex_half) / tan_roof)
            with bd.BuildSketch(bd.Plane.XY.offset(z_head_top)), bd.Locations((0.0, y_mid)):
                bd.SlotOverall(slot_travel_mm + 2.0 * r_head, 2.0 * r_head, rotation=90)
            with (
                bd.BuildSketch(bd.Plane.XY.offset(z_head_top + roof_h)),
                bd.Locations((0.0, y_mid)),
            ):
                bd.SlotOverall(
                    slot_travel_mm + 2.0 * apex_half, 2.0 * apex_half, rotation=90
                )
            bd.loft(ruled=True)
        elif overshoot_mm > 0.0:
            with bd.BuildSketch(bd.Plane.XY.offset(z_head_top)), bd.Locations((0.0, y_mid)):
                bd.SlotOverall(slot_travel_mm + 2.0 * r_head, 2.0 * r_head, rotation=90)
            bd.extrude(amount=overshoot_mm)

    part = bp.part
    assert part is not None
    return part


__all__ = [
    "gothic_vault_profile",
    "keyhole_mount_cutter",
    "teardrop_bore",
]
