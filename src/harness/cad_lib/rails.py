"""P2S-calibrated mechanical rails, clamps, DIN clips, and 2020 V-slot/T-slot mounts.

All primitives follow the canonical ``3d-harness`` CAD coordinate contract:
- Z-up, right-handed, millimeters, resting flat at ``Z_min = 0.0``.
- Valid single-solid OCCT B-Rep parts (``BRepCheck_Analyzer`` clean).
- Calibrated per-side clearances loaded from ``workshop/printer-calibration.json``
  via :func:`harness.cad_lib.profiles.load_calibration_profile` and
  :func:`harness.cad_lib.profiles.get_clearance` (with ``xy_hole_compensation = 0.0``).
- Support-free FDM geometry respecting the Bambu Lab P2S 45-degree overhang budget.

Exported builders:
- ``picatinny_rail`` & ``picatinny_clamp`` (MIL-STD-1913 21.2 mm dovetail + 5.23 mm recoil slots)
- ``arca_swiss_plate`` & ``arca_swiss_clamp`` (38 mm 45-degree dovetail tripod quick-release)
- ``din_rail_clip`` (35 mm EN 60715 TS35 snap-on clip with compliant XY flex arm & release tab)
- ``vslot_2020_t_nut`` & ``vslot_2020_bracket`` (2020 extrusion 6 mm V-slot/T-slot hardware)
"""

from __future__ import annotations

import math
from typing import Final

import build123d as bd

from harness.cad_lib.mounts import teardrop_bore
from harness.cad_lib.profiles import (
    get_clearance,
    get_min_wall_mm,
    load_calibration_profile,
)
from harness.contracts import CalibrationProfile, FitClass, MaterialId

# MIL-STD-1913 Picatinny nominal dimensions (mm)
PICATINNY_WIDTH_MM: Final[float] = 21.2
PICATINNY_NECK_WIDTH_MM: Final[float] = 15.6
PICATINNY_BEVEL_HEIGHT_MM: Final[float] = 2.8  # (21.2 - 15.6) / 2 at 45 deg
PICATINNY_SLOT_WIDTH_MM: Final[float] = 5.23
PICATINNY_SLOT_PITCH_MM: Final[float] = 10.0
PICATINNY_SLOT_DEPTH_MM: Final[float] = 3.0

# Arca-Swiss nominal dimensions (mm)
ARCA_SWISS_WIDTH_MM: Final[float] = 38.0
ARCA_SWISS_DOVETAIL_ANGLE_DEG: Final[float] = 45.0

# EN 60715 TS35 DIN rail nominal dimensions (mm)
DIN_TS35_WIDTH_MM: Final[float] = 35.0
DIN_TS35_FLANGE_THICKNESS_MM: Final[float] = 1.5

# 2020 Aluminum Extrusion V-slot / T-slot nominal dimensions (mm)
VSLOT_2020_EXTRUSION_MM: Final[float] = 20.0
VSLOT_2020_SLOT_MOUTH_MM: Final[float] = 6.0
VSLOT_2020_CAVITY_WIDTH_MM: Final[float] = 11.0


def _ensure_part(shape: bd.Shape) -> bd.Part:
    """Wrap any ``build123d`` solid/part cleanly as a ``bd.Part`` resting at ``Z_min = 0.0``."""
    part = shape if isinstance(shape, bd.Part) else bd.Part(shape.wrapped)
    bb = part.bounding_box()
    if abs(float(bb.min.Z)) > 1e-6:
        part = bd.Part((bd.Pos(0.0, 0.0, -float(bb.min.Z)) * part).wrapped)
    return part


def picatinny_rail(
    slots: int = 5,
    *,
    length_mm: float | None = None,
    base_height_mm: float = 3.4,
    slot_width_mm: float = PICATINNY_SLOT_WIDTH_MM,
    slot_pitch_mm: float = PICATINNY_SLOT_PITCH_MM,
    slot_depth_mm: float = PICATINNY_SLOT_DEPTH_MM,
    bottom_chamfer_mm: float = 0.4,
    mounting_hole_diameter_mm: float | None = None,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a MIL-STD-1913 Picatinny rail segment centered in XY, resting at ``Z = 0.0``.

    Profile runs along the ``Y`` axis with standard ``21.2 mm`` 45-degree hexagonal dovetail
    crests, ``15.6 mm`` neck/top flats, and ``5.23 mm`` wide recoil cross-slots on ``10.0 mm``
    pitch.
    """
    if slots < 1:
        raise ValueError(f"slots must be >= 1, got {slots}")
    if base_height_mm < 1.0:
        raise ValueError(f"base_height_mm must be >= 1.0 mm, got {base_height_mm}")
    if slot_width_mm <= 0.0 or slot_pitch_mm <= slot_width_mm:
        raise ValueError("slot_pitch_mm must exceed slot_width_mm > 0")
    if not (0.5 <= slot_depth_mm <= 2.0 * PICATINNY_BEVEL_HEIGHT_MM - 0.8):
        raise ValueError(f"slot_depth_mm out of valid range, got {slot_depth_mm}")

    cal = profile or load_calibration_profile()
    c_snug = get_clearance(material, FitClass.SNUG, profile=cal)

    resolved_length = float(length_mm) if length_mm is not None else float(slots) * slot_pitch_mm
    min_needed = (slots - 1) * slot_pitch_mm + slot_width_mm + 2.0
    if resolved_length < min_needed:
        raise ValueError(
            f"length_mm ({resolved_length:.2f}) too short for {slots} slots "
            f"(minimum {min_needed:.2f} mm)"
        )

    half_w = PICATINNY_WIDTH_MM / 2.0
    half_neck = PICATINNY_NECK_WIDTH_MM / 2.0
    bevel_h = PICATINNY_BEVEL_HEIGHT_MM
    ch = max(0.0, min(bottom_chamfer_mm, base_height_mm * 0.4, 0.8))
    z_neck = base_height_mm
    z_peak = base_height_mm + bevel_h
    z_top = base_height_mm + 2.0 * bevel_h

    # Cross-section in Plane.XZ (local X = world X, local Y = world Z), extruded along Y
    pts: list[tuple[float, float]] = [
        (-(half_neck - ch), 0.0),
        (half_neck - ch, 0.0),
    ]
    if ch > 1e-4:
        pts.append((half_neck, ch))
    pts.extend(
        [
            (half_neck, z_neck),
            (half_w, z_peak),
            (half_neck, z_top),
            (-half_neck, z_top),
            (-half_w, z_peak),
            (-half_neck, z_neck),
        ]
    )
    if ch > 1e-4:
        pts.append((-half_neck, ch))

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.extrude(amount=resolved_length / 2.0, both=True)

        # Cut MIL-STD-1913 5.23 mm recoil cross-slots evenly centered along Y
        slot_z_bottom = z_top - slot_depth_mm
        slot_cut_h = slot_depth_mm + 1.0
        for idx in range(slots):
            y_pos = (idx - 0.5 * (slots - 1)) * slot_pitch_mm
            with bd.Locations(bd.Pos(0.0, y_pos, slot_z_bottom)):
                bd.Box(
                    PICATINNY_WIDTH_MM + 2.0,
                    slot_width_mm,
                    slot_cut_h,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                    mode=bd.Mode.SUBTRACT,
                )

        if mounting_hole_diameter_mm is not None and mounting_hole_diameter_mm > 0.0:
            bore_r = 0.5 * (mounting_hole_diameter_mm + 2.0 * c_snug)
            hole_ys = (
                [0.0]
                if slots == 1
                else [-0.5 * (slots - 1) * slot_pitch_mm, 0.5 * (slots - 1) * slot_pitch_mm]
            )
            for hy in hole_ys:
                with bd.Locations(bd.Pos(0.0, hy, -0.5)):
                    bd.Cylinder(
                        radius=bore_r,
                        height=z_top + 1.0,
                        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                        mode=bd.Mode.SUBTRACT,
                    )

    part = bp.part
    assert part is not None
    return _ensure_part(part)


def picatinny_clamp(
    length_mm: float = 24.0,
    *,
    wall_thickness_mm: float = 4.0,
    top_thickness_mm: float = 4.0,
    jaw_lip_mm: float = 1.8,
    recoil_lug: bool = True,
    split_pinch: bool = True,
    bolt_diameter_mm: float = 4.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a mating P2S-calibrated MIL-STD-1913 Picatinny clamp receiver at ``Z = 0.0``.

    Applies calibrated perpendicular clearance on the 45-degree dovetail flanks
    (``c * sqrt(2)`` horizontal shift), optional central ``5.23 mm`` recoil-slot locking lug,
    and optional top pinch slot with transverse cross-bolt bore.
    """
    if length_mm < 10.0:
        raise ValueError(f"length_mm must be >= 10.0 mm, got {length_mm}")
    cal = profile or load_calibration_profile()
    min_wall = get_min_wall_mm(material, profile=cal)
    c = get_clearance(material, fit, profile=cal)

    eff_wall = max(float(wall_thickness_mm), min_wall * 2.0)
    eff_top = max(float(top_thickness_mm), min_wall * 2.0)
    if jaw_lip_mm < 1.2:
        raise ValueError(f"jaw_lip_mm must be >= 1.2 mm, got {jaw_lip_mm}")

    diag_c = c * math.sqrt(2.0)
    bevel_h = PICATINNY_BEVEL_HEIGHT_MM
    inner_neck_half = PICATINNY_NECK_WIDTH_MM / 2.0 + diag_c
    inner_peak_half = PICATINNY_WIDTH_MM / 2.0 + diag_c

    z_jaw_start = jaw_lip_mm
    z_peak = jaw_lip_mm + bevel_h
    z_dovetail_top = jaw_lip_mm + 2.0 * bevel_h
    z_inner_ceiling = z_dovetail_top + c
    extra_bridge = (bolt_diameter_mm + 4.4) if split_pinch else 0.0
    z_outer_top = z_inner_ceiling + max(eff_top, extra_bridge)
    outer_half_w = inner_peak_half + eff_wall

    # Closed C-wrap outer silhouette in Plane.XZ (local X = world X, local Y = world Z)
    # Channel opens downward at Z=0 with width 2 * inner_neck_half so the rail neck passes in
    pts: list[tuple[float, float]] = [
        (inner_neck_half, 0.0),
        (outer_half_w, 0.0),
        (outer_half_w, z_outer_top),
        (-outer_half_w, z_outer_top),
        (-outer_half_w, 0.0),
        (-inner_neck_half, 0.0),
        (-inner_neck_half, z_jaw_start),
        (-inner_peak_half, z_peak),
        (-inner_neck_half, z_dovetail_top),
        (-inner_neck_half, z_inner_ceiling),
        (inner_neck_half, z_inner_ceiling),
        (inner_neck_half, z_dovetail_top),
        (inner_peak_half, z_peak),
        (inner_neck_half, z_jaw_start),
    ]

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.extrude(amount=length_mm / 2.0, both=True)

        if recoil_lug:
            lug_y = max(2.0, PICATINNY_SLOT_WIDTH_MM - 2.0 * c)
            lug_depth = max(1.2, PICATINNY_SLOT_DEPTH_MM - 1.5 * c)
            lug_x = PICATINNY_NECK_WIDTH_MM + 2.0 * c
            # Anchor top of recoil lug slightly into upper bridge for watertight union
            with bd.Locations(bd.Pos(0.0, 0.0, z_inner_ceiling - lug_depth)):
                bd.Box(
                    lug_x,
                    lug_y,
                    lug_depth + 1.0,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                    mode=bd.Mode.ADD,
                )

        if split_pinch:
            # Top expansion kerf (stopped cleanly below outer top if closed? No, open top flex slot
            # on upper bridge lets cross-bolt pinch both jaws onto the rail!)
            kerf_w = max(1.6, 2.0 * c + 1.2)
            kerf_z0 = z_inner_ceiling - 0.5
            with bd.Locations(bd.Pos(0.0, 0.0, kerf_z0)):
                bd.Box(
                    kerf_w,
                    length_mm + 2.0,
                    z_outer_top - kerf_z0 + 1.0,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                    mode=bd.Mode.SUBTRACT,
                )
            if bolt_diameter_mm > 0.0:
                bolt_z = 0.5 * (z_inner_ceiling + z_outer_top)
                bore = teardrop_bore(
                    diameter_mm=bolt_diameter_mm + 2.0 * c,
                    length_mm=2.0 * outer_half_w + 4.0,
                    axis="X",
                )
                bp.part = bp.part - (bd.Pos(0.0, 0.0, bolt_z) * bore)

    part = bp.part
    assert part is not None
    return _ensure_part(part)


def arca_swiss_plate(
    length_mm: float = 50.0,
    *,
    width_mm: float = ARCA_SWISS_WIDTH_MM,
    height_mm: float = 9.0,
    dovetail_angle_deg: float = ARCA_SWISS_DOVETAIL_ANGLE_DEG,
    lower_lip_mm: float = 1.6,
    dovetail_height_mm: float = 5.0,
    bottom_chamfer_mm: float = 0.4,
    include_quarter_inch_slot: bool = True,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a 38 mm 45-degree dovetail Arca-Swiss tripod quick-release plate at ``Z = 0.0``.

    Printed bottom-down in XY (dovetail flanks taper inward going ``+Z``) for zero overhangs
    and continuous horizontal layer paths along the tripod grip edges.
    """
    if length_mm < 20.0:
        raise ValueError(f"length_mm must be >= 20.0 mm, got {length_mm}")
    if width_mm < 20.0:
        raise ValueError(f"width_mm must be >= 20.0 mm, got {width_mm}")
    if not (35.0 <= dovetail_angle_deg <= 55.0):
        raise ValueError(f"dovetail_angle_deg must be in 35..55 deg, got {dovetail_angle_deg}")
    if height_mm < lower_lip_mm + dovetail_height_mm + 0.5:
        raise ValueError("height_mm must exceed lower_lip_mm + dovetail_height_mm + 0.5 mm")

    cal = profile or load_calibration_profile()
    c_snug = get_clearance(material, FitClass.SNUG, profile=cal)

    half_w = width_mm / 2.0
    dx_bevel = dovetail_height_mm / math.tan(math.radians(dovetail_angle_deg))
    half_top = half_w - dx_bevel
    if half_top < 6.0:
        raise ValueError("Arca-Swiss dovetail geometry collapses top platform below 12 mm width")

    ch = max(0.0, min(bottom_chamfer_mm, lower_lip_mm * 0.45))
    z_lip = lower_lip_mm
    z_dove_top = lower_lip_mm + dovetail_height_mm

    pts: list[tuple[float, float]] = [
        (-(half_w - ch), 0.0),
        (half_w - ch, 0.0),
    ]
    if ch > 1e-4:
        pts.append((half_w, ch))
    pts.extend(
        [
            (half_w, z_lip),
            (half_top, z_dove_top),
            (half_top, height_mm),
            (-half_top, height_mm),
            (-half_top, z_dove_top),
            (-half_w, z_lip),
        ]
    )
    if ch > 1e-4:
        pts.append((-half_w, ch))

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.extrude(amount=length_mm / 2.0, both=True)

        if include_quarter_inch_slot:
            # 1/4"-20 UNC major diameter = 6.35 mm + calibrated snug clearance
            slot_w = 6.35 + 2.0 * c_snug
            slot_len = min(18.0, max(slot_w + 2.0, length_mm * 0.4))
            with bd.BuildSketch(bd.Plane.XY.offset(-0.5)):
                bd.SlotOverall(slot_len, slot_w, rotation=90.0)
            bd.extrude(amount=height_mm + 1.0, mode=bd.Mode.SUBTRACT)

    part = bp.part
    assert part is not None
    return _ensure_part(part)


def arca_swiss_clamp(
    length_mm: float = 42.0,
    *,
    width_mm: float = ARCA_SWISS_WIDTH_MM,
    base_thickness_mm: float = 5.0,
    lower_lip_mm: float = 1.6,
    dovetail_height_mm: float = 5.0,
    dovetail_angle_deg: float = ARCA_SWISS_DOVETAIL_ANGLE_DEG,
    jaw_wall_mm: float = 7.0,
    base_mount_hole_mm: float | None = 6.5,
    lock_bolt_diameter_mm: float | None = 4.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SLIDING,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a mating 38 mm 45-degree Arca-Swiss dovetail receiver clamp resting at ``Z = 0.0``.

    Applies calibrated sliding clearance perpendicular to the 45-degree dovetail jaws so
    :func:`arca_swiss_plate` slides smoothly into the channel with zero interference.
    """
    if length_mm < 20.0:
        raise ValueError(f"length_mm must be >= 20.0 mm, got {length_mm}")
    if base_thickness_mm < 3.0:
        raise ValueError(f"base_thickness_mm must be >= 3.0 mm, got {base_thickness_mm}")
    if not (35.0 <= dovetail_angle_deg <= 55.0):
        raise ValueError(f"dovetail_angle_deg must be in 35..55 deg, got {dovetail_angle_deg}")

    cal = profile or load_calibration_profile()
    min_wall = get_min_wall_mm(material, profile=cal)
    c = get_clearance(material, fit, profile=cal)
    eff_jaw_wall = max(float(jaw_wall_mm), min_wall * 2.5)

    angle_rad = math.radians(dovetail_angle_deg)
    horiz_c = c / math.sin(angle_rad)
    dx_bevel = dovetail_height_mm / math.tan(angle_rad)

    inner_bottom_half = width_mm / 2.0 + horiz_c
    inner_top_half = inner_bottom_half - dx_bevel
    outer_half = inner_bottom_half + eff_jaw_wall

    z_bed = base_thickness_mm
    z_lip = z_bed + lower_lip_mm + c
    z_top = z_lip + dovetail_height_mm

    pts: list[tuple[float, float]] = [
        (-outer_half, 0.0),
        (outer_half, 0.0),
        (outer_half, z_top),
        (inner_top_half, z_top),
        (inner_bottom_half, z_lip),
        (inner_bottom_half, z_bed),
        (-inner_bottom_half, z_bed),
        (-inner_bottom_half, z_lip),
        (-inner_top_half, z_top),
        (-outer_half, z_top),
    ]

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.extrude(amount=length_mm / 2.0, both=True)

        if base_mount_hole_mm is not None and base_mount_hole_mm > 0.0:
            with bd.Locations(bd.Pos(0.0, 0.0, -0.5)):
                bd.Cylinder(
                    radius=0.5 * (base_mount_hole_mm + 2.0 * c),
                    height=z_bed + 1.0,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                    mode=bd.Mode.SUBTRACT,
                )

        if lock_bolt_diameter_mm is not None and lock_bolt_diameter_mm > 0.0:
            bolt_z = z_bed + 0.5 * (z_top - z_bed)
            bore_len = eff_jaw_wall + dx_bevel + 6.0
            bore = teardrop_bore(
                diameter_mm=lock_bolt_diameter_mm + 2.0 * c,
                length_mm=bore_len,
                axis="X",
            )
            bp.part = bp.part - (bd.Pos(inner_bottom_half + 0.5 * eff_jaw_wall, 0.0, bolt_z) * bore)

    part = bp.part
    assert part is not None
    return _ensure_part(part)


def din_rail_clip(
    width_mm: float = 15.0,
    *,
    rail_width_mm: float = DIN_TS35_WIDTH_MM,
    rail_flange_thickness_mm: float = DIN_TS35_FLANGE_THICKNESS_MM,
    back_thickness_mm: float = 5.0,
    flex_arm_thickness_mm: float = 2.4,
    release_tab_length_mm: float = 10.0,
    mounting_hole_diameter_mm: float | None = 3.2,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a 35 mm EN 60715 DIN rail snap-on clip with compliant XY flex arm & release tab.

    Printed flat in the XY plane (extruded in ``+Z`` by ``width_mm``) so continuous XY layer
    paths carry the snap-arm bending stress without Z-layer delamination. Leaves at least
    ``2.2 mm`` of open deflection clearance behind the compliant latch arm even when bolted
    flush against a flat enclosure wall.
    """
    if width_mm < 6.0:
        raise ValueError(f"width_mm must be >= 6.0 mm, got {width_mm}")
    if rail_width_mm < 15.0:
        raise ValueError(f"rail_width_mm must be >= 15.0 mm, got {rail_width_mm}")
    if back_thickness_mm < 3.0:
        raise ValueError(f"back_thickness_mm must be >= 3.0 mm, got {back_thickness_mm}")
    if flex_arm_thickness_mm < 1.6:
        raise ValueError(f"flex_arm_thickness_mm must be >= 1.6 mm, got {flex_arm_thickness_mm}")
    if release_tab_length_mm < 4.0:
        raise ValueError(f"release_tab_length_mm must be >= 4.0 mm, got {release_tab_length_mm}")

    cal = profile or load_calibration_profile()
    c = get_clearance(material, fit, profile=cal)

    half_r = rail_width_mm / 2.0
    pocket_x = rail_flange_thickness_mm + 2.0 * c  # flange slot depth along +X
    hook_wall_x = 3.2
    flange_engage = 3.8  # how far top hook grips over the 4.0 mm TS35 rail flange
    upper_end_wall = 4.2
    min_deflection_gap = 2.2
    eff_back_t = max(float(back_thickness_mm), float(flex_arm_thickness_mm) + min_deflection_gap)
    arm_root_y = -4.0

    # Coordinates in XY:
    # Flat enclosure mounting face at X = -eff_back_t; rail seating plane at X = 0.0.
    # Rail spans Y in [-half_r, +half_r] on +X side of seating plane.
    x_back = -eff_back_t
    x_rail = 0.0
    x_flange_outer = pocket_x
    x_jaw_tip = pocket_x + hook_wall_x

    y_top_inner = half_r + c
    y_top_outer = y_top_inner + upper_end_wall
    y_top_lip = half_r - flange_engage

    y_bot_inner = -(half_r + c)
    y_bot_lip = -(half_r - 2.6)  # spring catch engages 2.6 mm over bottom flange
    y_tab_tip = y_bot_inner - release_tab_length_mm

    # Build as clean boolean union of rigid upper/mid spine + upper C-hook + lower compliant arm
    with bd.BuildPart() as bp:
        # 1. Rigid back spine supporting top hook, mounting bores, and flex arm root.
        # Terminates cleanly at arm_root_y so the flex arm has >= 2.2 mm open deflection space
        # between X = -eff_back_t (wall) and X = -flex_arm_thickness_mm (arm back).
        spine_h = y_top_outer - arm_root_y
        with bd.Locations(bd.Pos(0.5 * (x_back + x_rail), arm_root_y + 0.5 * spine_h, 0.0)):
            bd.Box(
                eff_back_t,
                spine_h,
                width_mm,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )

        # 2. Upper rigid C-hook gripping +Y DIN flange
        hook_pts = [
            (x_rail - 1.0, y_top_inner),
            (x_jaw_tip, y_top_inner),
            (x_jaw_tip, y_top_outer),
            (x_rail - 1.0, y_top_outer),
        ]
        hook_lip_pts = [
            (x_flange_outer, y_top_lip),
            (x_jaw_tip, y_top_lip),
            (x_jaw_tip, y_top_inner + 0.5),
            (x_flange_outer, y_top_inner + 0.5),
        ]
        for poly in (hook_pts, hook_lip_pts):
            with bd.BuildSketch(bd.Plane.XY):
                with bd.BuildLine():
                    bd.Polyline(*poly, close=True)
                bd.make_face()
            bd.extrude(amount=width_mm)

        # 3. Lower compliant cantilever arm + 45-deg snap latch tooth + extended release tab
        arm_x0 = x_rail - flex_arm_thickness_mm
        arm_x1 = x_rail
        latch_pts = [
            # Anchored solidly inside the rigid spine at arm_root_y
            (arm_x0, arm_root_y + 2.0),
            (arm_x1, arm_root_y + 2.0),
            (arm_x1, y_bot_inner),
            # 45-deg snap-in ramp + retaining catch over bottom DIN flange
            (x_flange_outer, y_bot_inner),
            (x_flange_outer, y_bot_lip),
            (x_jaw_tip, y_bot_lip - 1.2),
            (x_jaw_tip, y_bot_inner - 2.2),
            # Taper into the extended release tab protruding past the rail
            (arm_x1 + 2.2, y_bot_inner - 3.6),
            (arm_x1 + 2.2, y_tab_tip),
            (arm_x0, y_tab_tip),
        ]
        with bd.BuildSketch(bd.Plane.XY):
            with bd.BuildLine():
                bd.Polyline(*latch_pts, close=True)
            bd.make_face()
        bd.extrude(amount=width_mm)

        # Optional horizontal mounting bores through rigid upper/mid spine (teardrop along X)
        if mounting_hole_diameter_mm is not None and mounting_hole_diameter_mm > 0.0:
            bore = teardrop_bore(
                diameter_mm=mounting_hole_diameter_mm + 2.0 * c,
                length_mm=eff_back_t + 4.0,
                axis="X",
            )
            for hy in (1.0, 11.0):
                bp.part = bp.part - (
                    bd.Pos(0.5 * (x_back + x_rail), hy, 0.5 * width_mm) * bore
                )

    part = bp.part
    assert part is not None
    return _ensure_part(part)


def vslot_2020_t_nut(
    length_mm: float = 12.0,
    *,
    bolt_diameter_mm: float = 4.0,
    flange_width_mm: float = 10.2,
    neck_width_mm: float = VSLOT_2020_SLOT_MOUTH_MM,
    flange_height_mm: float = 2.4,
    total_height_mm: float = 4.6,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a drop-in / slide-in T-nut for 2020 aluminum extrusion (6 mm V-slot/T-slot).

    Rests flat at ``Z = 0.0`` with 45-degree chamfered shoulders transitioning cleanly from
    the internal cavity flange into the 6 mm slot neck (100% support-free).
    """
    if length_mm < 6.0:
        raise ValueError(f"length_mm must be >= 6.0 mm, got {length_mm}")
    if total_height_mm <= flange_height_mm + 0.8:
        raise ValueError("total_height_mm must exceed flange_height_mm + 0.8 mm")

    cal = profile or load_calibration_profile()
    c = get_clearance(material, fit, profile=cal)

    eff_flange_half = max(3.5, 0.5 * (flange_width_mm - 2.0 * c))
    eff_neck_half = max(2.2, 0.5 * (neck_width_mm - 2.0 * c))
    if eff_flange_half <= eff_neck_half + 0.4:
        raise ValueError("flange_width_mm must exceed neck_width_mm after clearance")

    shoulder_dx = eff_flange_half - eff_neck_half
    z_shoulder_top = min(total_height_mm - 0.6, flange_height_mm + shoulder_dx)

    pts: list[tuple[float, float]] = [
        (-eff_flange_half, 0.0),
        (eff_flange_half, 0.0),
        (eff_flange_half, flange_height_mm),
        (eff_neck_half, z_shoulder_top),
        (eff_neck_half, total_height_mm),
        (-eff_neck_half, total_height_mm),
        (-eff_neck_half, z_shoulder_top),
        (-eff_flange_half, flange_height_mm),
    ]

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
        bd.extrude(amount=length_mm / 2.0, both=True)

        if bolt_diameter_mm > 0.0:
            with bd.Locations(bd.Pos(0.0, 0.0, -0.5)):
                bd.Cylinder(
                    radius=0.5 * (bolt_diameter_mm + 2.0 * c),
                    height=total_height_mm + 1.0,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                    mode=bd.Mode.SUBTRACT,
                )

    part = bp.part
    assert part is not None
    return _ensure_part(part)


def vslot_2020_bracket(
    leg_length_mm: float = 28.0,
    *,
    width_mm: float = VSLOT_2020_EXTRUSION_MM,
    plate_thickness_mm: float = 4.5,
    gusset_thickness_mm: float = 4.0,
    bolt_diameter_mm: float = 5.0,
    include_slot_keys: bool = True,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    fit: FitClass | str = FitClass.SNUG,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a 90-degree L-bracket for 2020 V-slot/T-slot extrusion resting flat at ``Z = 0.0``.

    Printed flat on its side (L-profile in XY, extruded ``+Z`` by ``width_mm``) so continuous
    XY layers wrap around the 90-degree corner and structural gusset. Includes M5 teardrop
    mounting bores and optional 45-degree self-supporting 6 mm slot anti-rotation alignment keys.
    """
    if leg_length_mm < 18.0:
        raise ValueError(f"leg_length_mm must be >= 18.0 mm, got {leg_length_mm}")
    if width_mm < 12.0:
        raise ValueError(f"width_mm must be >= 12.0 mm, got {width_mm}")

    cal = profile or load_calibration_profile()
    min_wall = get_min_wall_mm(material, profile=cal)
    c = get_clearance(material, fit, profile=cal)

    t = max(float(plate_thickness_mm), min_wall * 2.0)
    gt = max(float(gusset_thickness_mm), min_wall * 1.5)
    gt = min(gt, width_mm * 0.4)

    # L-bracket profile in XY plane (outer mating faces at X = 0 and Y = 0)
    l_pts: list[tuple[float, float]] = [
        (0.0, 0.0),
        (leg_length_mm, 0.0),
        (leg_length_mm, t),
        (t, t),
        (t, leg_length_mm),
        (0.0, leg_length_mm),
    ]
    gusset_pts: list[tuple[float, float]] = [
        (t - 0.5, t - 0.5),
        (leg_length_mm - 1.0, t - 0.5),
        (t - 0.5, leg_length_mm - 1.0),
    ]

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            with bd.BuildLine():
                bd.Polyline(*l_pts, close=True)
            bd.make_face()
        bd.extrude(amount=width_mm)

        # Flush bottom-side structural gusset rib on Z=0 (zero overhang, full corner stiffness)
        with bd.BuildSketch(bd.Plane.XY):
            with bd.BuildLine():
                bd.Polyline(*gusset_pts, close=True)
            bd.make_face()
        bd.extrude(amount=gt)

        # Optional 6 mm anti-rotation slot keys centered on Z = width_mm / 2 with 45-deg bottom ramp
        if include_slot_keys:
            key_w = max(3.6, VSLOT_2020_SLOT_MOUTH_MM - 2.0 * c)
            key_depth = 1.5
            z_mid = 0.5 * width_mm
            z_k0 = z_mid - 0.5 * key_w
            z_k1 = z_mid + 0.5 * key_w
            z_ramp_start = max(0.0, z_k0 - key_depth)

            # Key on -Y outer face (protruding in -Y along X leg, clear of the bolt hole)
            key_x_start = t + 1.5
            key_x_end = min(leg_length_mm - 2.0, t + 9.0)
            if key_x_end - key_x_start >= 3.0:
                # Profile in YZ plane: local X = world Y, local Y = world Z
                key_y_pts = [
                    (0.5, z_ramp_start),
                    (0.5, z_k1),
                    (-key_depth, z_k1),
                    (-key_depth, z_k0),
                    (0.0, z_ramp_start),
                ]
                with bd.BuildSketch(bd.Plane.YZ.offset(key_x_start)):
                    with bd.BuildLine():
                        bd.Polyline(*key_y_pts, close=True)
                    bd.make_face()
                bd.extrude(amount=key_x_end - key_x_start)

                # Symmetric key on -X outer face (protruding in -X along Y leg)
                # Profile in XZ plane: local X = world X, local Y = world Z
                key_x_pts = [
                    (0.5, z_ramp_start),
                    (0.5, z_k1),
                    (-key_depth, z_k1),
                    (-key_depth, z_k0),
                    (0.0, z_ramp_start),
                ]
                with bd.BuildSketch(bd.Plane.XZ.offset(-key_x_start)):
                    with bd.BuildLine():
                        bd.Polyline(*key_x_pts, close=True)
                    bd.make_face()
                bd.extrude(amount=-(key_x_end - key_x_start))

        # Support-free teardrop mounting bores centered along each leg (clear of corner & keys)
        if bolt_diameter_mm > 0.0:
            hole_pos = max(t + bolt_diameter_mm + 2.5, leg_length_mm - 9.5)
            bore_d = bolt_diameter_mm + 2.0 * c
            bore_y = teardrop_bore(diameter_mm=bore_d, length_mm=t + 6.0, axis="Y")
            bore_x = teardrop_bore(diameter_mm=bore_d, length_mm=t + 6.0, axis="X")
            bp.part = bp.part - (bd.Pos(hole_pos, 0.5 * t, 0.5 * width_mm) * bore_y)
            bp.part = bp.part - (bd.Pos(0.5 * t, hole_pos, 0.5 * width_mm) * bore_x)

    part = bp.part
    assert part is not None
    return _ensure_part(part)


__all__ = [
    "ARCA_SWISS_DOVETAIL_ANGLE_DEG",
    "ARCA_SWISS_WIDTH_MM",
    "DIN_TS35_FLANGE_THICKNESS_MM",
    "DIN_TS35_WIDTH_MM",
    "PICATINNY_BEVEL_HEIGHT_MM",
    "PICATINNY_NECK_WIDTH_MM",
    "PICATINNY_SLOT_DEPTH_MM",
    "PICATINNY_SLOT_PITCH_MM",
    "PICATINNY_SLOT_WIDTH_MM",
    "PICATINNY_WIDTH_MM",
    "VSLOT_2020_CAVITY_WIDTH_MM",
    "VSLOT_2020_EXTRUSION_MM",
    "VSLOT_2020_SLOT_MOUTH_MM",
    "arca_swiss_clamp",
    "arca_swiss_plate",
    "din_rail_clip",
    "picatinny_clamp",
    "picatinny_rail",
    "vslot_2020_bracket",
    "vslot_2020_t_nut",
]
