"""Support-free FDM hinge and indexed rotational pivot primitives for Bambu Lab P2S.

All hinge geometries print flat on the build plate (``Z_min = 0.0``) without supports,
using calibrated clearances from ``workshop/printer-calibration.json``:

- ``knuckle_pin_hinge``: Multi-knuckle M3 or 1.75 mm filament-pin hinge (pair or single
  leaf) with 45° self-supporting flat-bottom barrels, end chamfers, and horizontal
  45° teardrop pin bores.
- ``detent_visor_pivot``: Indexed rotational visor/lid pivot with dual diametrically
  opposed XY-plane compliant detent arms, 45° V-notches, axial bolt/nut retention, and
  P2S sliding clearances.
- ``print_in_place_hinge``: Captive 45° double-cone print-in-place hinge with exact
  perpendicular calibrated P2S air gap so leaves print assembled without fusing.
"""

from __future__ import annotations

import math
from typing import Literal

import build123d as bd

from harness.cad_lib.fasteners import (
    captive_hex_nut_trap,
    get_hex_nut_spec,
    screw_clearance_bore,
    screw_counterbore_cutter,
)
from harness.cad_lib.joints import apply_bottom_chamfer
from harness.cad_lib.mounts import teardrop_bore
from harness.cad_lib.profiles import (
    get_clearance,
    get_min_wall_mm,
    load_calibration_profile,
)
from harness.contracts import CalibrationProfile, FitClass, MaterialId


def _support_free_barrel_pts(radius_mm: float, n_arc: int = 36) -> list[tuple[float, float]]:
    """Return 2D XZ points for a 45° self-supporting hinge barrel resting flat at ``Z = 0``.

    Circle of radius ``radius_mm`` centered at ``(0, radius_mm)`` with 45° underside
    tangent flanks meeting a flat bed-contact foot at ``Z = 0.0`` (width ``0.828 * r``).
    """
    r = radius_mm
    half_foot = r * (math.sqrt(2.0) - 1.0)
    # Circular arc from -45 deg (right tangent) counterclockwise around top (+90 deg)
    # to 225 deg (left tangent)
    a_start = -math.pi / 4.0
    a_end = 5.0 * math.pi / 4.0
    pts: list[tuple[float, float]] = [(-half_foot, 0.0), (half_foot, 0.0)]
    for k in range(n_arc + 1):
        a = a_start + (a_end - a_start) * (k / n_arc)
        pts.append((r * math.cos(a), r + r * math.sin(a)))
    return pts


def _make_barrel_segment(
    radius_mm: float,
    y_start: float,
    y_end: float,
    *,
    end_chamfer_mm: float = 0.35,
) -> bd.Part:
    """Build one 45° self-supporting barrel segment spanning ``Y in [y_start, y_end]``."""
    seg_len = y_end - y_start
    if seg_len <= 0.2:
        raise ValueError(f"Barrel segment length too short: {seg_len:.3f} mm")

    ch = max(0.0, min(end_chamfer_mm, seg_len * 0.2, radius_mm * 0.18))
    # Right-handed plane with normal = +Y (extrude goes +Y) and sketch +Y = world +Z:
    # z_dir × x_dir = (0, 1, 0) × (-1, 0, 0) = (0, 0, +1) == world +Z!
    pts_full = _support_free_barrel_pts(radius_mm)
    plane_start = bd.Plane(
        origin=(0.0, y_start, 0.0),
        x_dir=(-1.0, 0.0, 0.0),
        z_dir=(0.0, 1.0, 0.0),
    )

    if ch <= 0.05:
        with bd.BuildPart() as bp:
            with bd.BuildSketch(plane_start):
                with bd.BuildLine():
                    bd.Polyline(*pts_full, close=True)
                bd.make_face()
            bd.extrude(amount=seg_len)
        part = bp.part
        assert part is not None
        return part

    pts_bevel = _support_free_barrel_pts(radius_mm - ch)
    # Shift beveled profile up by ch so its center stays at Z = radius_mm
    pts_bevel_centered = [(x, z + ch) for x, z in pts_bevel]
    # Keep bottom flat on Z = 0 on the middle section, chamfered smoothly at both ends
    with bd.BuildPart() as bp:
        # Start bevel loft: y_start -> y_start + ch
        with bd.BuildSketch(plane_start):
            with bd.BuildLine():
                bd.Polyline(*pts_bevel_centered, close=True)
            bd.make_face()
        with bd.BuildSketch(plane_start.offset(ch)):
            with bd.BuildLine():
                bd.Polyline(*pts_full, close=True)
            bd.make_face()
        bd.loft(ruled=True)

        # Middle full section: y_start + ch -> y_end - ch
        mid_len = seg_len - 2.0 * ch
        if mid_len > 1e-4:
            with bd.BuildSketch(plane_start.offset(ch)):
                with bd.BuildLine():
                    bd.Polyline(*pts_full, close=True)
                bd.make_face()
            bd.extrude(amount=mid_len)

        # End bevel loft: y_end - ch -> y_end
        with bd.BuildSketch(plane_start.offset(y_end - y_start - ch)):
            with bd.BuildLine():
                bd.Polyline(*pts_full, close=True)
            bd.make_face()
        with bd.BuildSketch(plane_start.offset(seg_len)):
            with bd.BuildLine():
                bd.Polyline(*pts_bevel_centered, close=True)
            bd.make_face()
        bd.loft(ruled=True)

    part = bp.part
    assert part is not None
    return part


def _make_leaf_plate(
    side: Literal[-1, 1],
    *,
    x_inner: float,
    leaf_width_mm: float,
    total_length_mm: float,
    leaf_thickness_mm: float,
    mounting_holes: int,
    hole_size: str,
    material: str | MaterialId,
    profile: CalibrationProfile,
) -> bd.Part:
    """Build one hinge leaf plate extending outward along ``side * X`` resting at ``Z = 0``."""
    x_outer = x_inner + leaf_width_mm
    cx = side * 0.5 * (x_inner + x_outer)
    corner_r = min(2.0, leaf_width_mm * 0.2, total_length_mm * 0.12)

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY), bd.Locations((cx, 0.0)):
            bd.Rectangle(leaf_width_mm, total_length_mm)
            # Fillet outer corners only
            outer_verts = [
                v for v in bp.vertices() if (v.X * side) > (x_inner + 0.5 * leaf_width_mm)
            ]
            if outer_verts and corner_r > 0.2:
                bd.fillet(outer_verts, radius=corner_r)
        bd.extrude(amount=leaf_thickness_mm)

        if mounting_holes > 0:
            hole_x = side * (x_inner + 0.55 * leaf_width_mm)
            bore = screw_clearance_bore(
                hole_size,
                leaf_thickness_mm + 1.0,
                fit="normal",
                material=material,
                overshoot_mm=0.5,
                profile=profile,
            )
            if mounting_holes == 1:
                y_positions = [0.0]
            else:
                margin = min(7.0, total_length_mm * 0.22)
                span = max(2.0, total_length_mm - 2.0 * margin)
                y_positions = [
                    -0.5 * span + span * (k / (mounting_holes - 1)) for k in range(mounting_holes)
                ]
            for hy in y_positions:
                bd.insert(bd.Pos(hole_x, hy, leaf_thickness_mm) * bore, mode=bd.Mode.SUBTRACT)

    part = bp.part
    assert part is not None
    return part


def knuckle_pin_hinge(
    total_length_mm: float = 40.0,
    leaf_width_mm: float = 16.0,
    leaf_thickness_mm: float = 3.2,
    *,
    knuckle_count: int = 5,
    pin_diameter_mm: float = 3.0,
    knuckle_od_mm: float | None = None,
    leaf: Literal["pair", "leaf_a", "leaf_b"] = "pair",
    mounting_holes: int = 2,
    mounting_screw_size: str = "M3",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Compound | bd.Part:
    """Build a support-free multi-knuckle M3 or filament-pin hinge resting at ``Z = 0.0``.

    Features:
    - Alternating chamfered 45° self-supporting barrel knuckles along Y.
    - Horizontal 45° teardrop pin bore sized for ``pin_diameter_mm`` (e.g. ``3.0 mm`` M3
      bolt/dowel or ``1.75 mm`` filament pin) plus calibrated P2S sliding clearance.
    - Calibrated axial and radial knuckle clearances so ``leaf_a`` and ``leaf_b`` interleave
      with zero overlap and zero supports.
    """
    if total_length_mm < 15.0 or leaf_width_mm < 6.0 or leaf_thickness_mm < 2.0:
        raise ValueError(
            "total_length_mm >= 15, leaf_width_mm >= 6, and leaf_thickness_mm >= 2 required"
        )
    if knuckle_count < 3:
        raise ValueError(f"knuckle_count must be >= 3, got {knuckle_count}")
    if pin_diameter_mm < 1.2:
        raise ValueError(f"pin_diameter_mm must be >= 1.2 mm, got {pin_diameter_mm}")
    if leaf not in {"pair", "leaf_a", "leaf_b"}:
        raise ValueError(f"leaf must be 'pair', 'leaf_a', or 'leaf_b', got {leaf!r}")
    if mounting_holes < 0:
        raise ValueError(f"mounting_holes must be >= 0, got {mounting_holes}")

    cal = profile or load_calibration_profile()
    sliding_clr = get_clearance(material, FitClass.SLIDING, profile=cal)
    min_wall = get_min_wall_mm(material, profile=cal)

    pin_bore_dia = pin_diameter_mm + 2.0 * sliding_clr
    min_od = max(pin_bore_dia + 2.0 * max(1.8, min_wall), leaf_thickness_mm * 2.0)
    od = min_od if knuckle_od_mm is None else float(knuckle_od_mm)
    if od + 1e-6 < pin_bore_dia + 2.0 * min_wall:
        raise ValueError(
            f"knuckle_od_mm={od:.2f} mm leaves wall < {min_wall:.2f} mm around "
            f"{pin_bore_dia:.2f} mm pin bore"
        )

    r_knuckle = od / 2.0
    axial_gap = max(0.25, sliding_clr)
    radial_gap = max(0.30, sliding_clr + 0.05)
    knuckle_len = (total_length_mm - (knuckle_count - 1) * axial_gap) / knuckle_count
    if knuckle_len < 3.0:
        raise ValueError(
            f"Individual knuckle length ({knuckle_len:.2f} mm) < 3.0 mm; increase "
            "total_length_mm or reduce knuckle_count."
        )

    pin_cutter = bd.Pos(0.0, 0.0, r_knuckle) * teardrop_bore(
        diameter_mm=pin_bore_dia,
        length_mm=total_length_mm + 4.0,
        apex_angle_deg=45.0,
        axis="Y",
    )

    def _build_single_leaf(is_leaf_a: bool) -> bd.Part:
        side: Literal[-1, 1] = -1 if is_leaf_a else 1
        x_inner = r_knuckle + radial_gap
        plate = _make_leaf_plate(
            side,
            x_inner=x_inner,
            leaf_width_mm=leaf_width_mm,
            total_length_mm=total_length_mm,
            leaf_thickness_mm=leaf_thickness_mm,
            mounting_holes=mounting_holes,
            hole_size=mounting_screw_size,
            material=material,
            profile=cal,
        )

        with bd.BuildPart() as bp:
            bd.insert(plate)
            for idx in range(knuckle_count):
                owns_knuckle = (idx % 2 == 0) if is_leaf_a else (idx % 2 == 1)
                if not owns_knuckle:
                    continue
                y0 = -0.5 * total_length_mm + idx * (knuckle_len + axial_gap)
                y1 = y0 + knuckle_len
                knuckle_seg = _make_barrel_segment(
                    r_knuckle,
                    y0,
                    y1,
                    end_chamfer_mm=0.35,
                )
                bd.insert(knuckle_seg)

                # Bridge web tying this knuckle cleanly into its leaf plate (recessed slightly
                # inside knuckle_len so end chamfers stay crisp and clear opposite knuckles)
                web_x0 = 0.0 if side > 0 else -(x_inner + 0.6)
                web_x1 = (x_inner + 0.6) if side > 0 else 0.0
                web_w = web_x1 - web_x0
                web_cx = 0.5 * (web_x0 + web_x1)
                with bd.Locations((web_cx, 0.5 * (y0 + y1), 0.0)):
                    bd.Box(
                        web_w,
                        knuckle_len,
                        leaf_thickness_mm,
                        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                    )

            # Subtract full-length 45° teardrop pin bore
            bd.insert(pin_cutter, mode=bd.Mode.SUBTRACT)

        out = bp.part
        assert out is not None
        out = apply_bottom_chamfer(out, chamfer_mm=0.3)
        out.label = "knuckle_hinge_leaf_a" if is_leaf_a else "knuckle_hinge_leaf_b"
        return out

    if leaf == "leaf_a":
        return _build_single_leaf(True)
    if leaf == "leaf_b":
        return _build_single_leaf(False)

    leaf_a = _build_single_leaf(True)
    leaf_b = _build_single_leaf(False)
    return bd.Compound(children=[leaf_a, leaf_b], label="knuckle_pin_hinge")


def detent_visor_pivot(
    outer_diameter_mm: float = 34.0,
    height_mm: float = 10.5,
    *,
    num_positions: int = 5,
    sweep_deg: float = 120.0,
    detent_depth_mm: float = 0.7,
    pivot_screw_size: Literal["M3", "M4", "M5"] = "M4",
    arm_length_mm: float = 16.0,
    arm_width_mm: float = 12.0,
    part: Literal["both", "stator", "rotor", "assembled"] = "both",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Compound | bd.Part:
    """Build an indexed rotational visor/lid pivot with compliant XY detent arms.

    Designed for zero-support printing flat on the P2S build plate (``Z_min = 0.0``)
    so the dual cantilevered spring fingers bend in the strong XY filament plane:

    - **Stator:** Outer circular detent ring with ``num_positions`` symmetric pairs of
      45° V-notches, mounting arm with M3 holes, bottom thrust floor, and underside
      captive hex nut trap for axial preload retention.
    - **Rotor:** Flat-base cap flange + visor arm with dual diametrically opposed
      compliant spring fingers carrying rounded detent bumps, stress-relief flex slots
      (``>= 1.6 mm``), and a counterbored center pivot bolt seat for positive axial
      retention.
    - ``part="both"`` (default): lays stator and rotor side-by-side at ``Z = 0.0``
      ready for printing. Use ``"stator"`` / ``"rotor"`` for direct integration or
      ``"assembled"`` for coaxial fit inspection.
    """
    if outer_diameter_mm < 24.0:
        raise ValueError(f"outer_diameter_mm must be >= 24.0 mm, got {outer_diameter_mm}")
    if height_mm < 6.5:
        raise ValueError(f"height_mm must be >= 6.5 mm, got {height_mm}")
    if num_positions < 2 or num_positions > 12:
        raise ValueError(f"num_positions must be between 2 and 12, got {num_positions}")
    if not (20.0 <= sweep_deg <= 170.0):
        raise ValueError(
            f"sweep_deg must be between 20 and 170 deg (symmetric dual-arm detent ring), "
            f"got {sweep_deg}"
        )
    if not (0.3 <= detent_depth_mm <= 1.4):
        raise ValueError(f"detent_depth_mm must be between 0.3 and 1.4 mm, got {detent_depth_mm}")
    if arm_length_mm < 6.0 or arm_width_mm < 6.0:
        raise ValueError("arm_length_mm and arm_width_mm must be >= 6.0 mm")
    if part not in {"both", "stator", "rotor", "assembled"}:
        raise ValueError(f"part must be 'both', 'stator', 'rotor', or 'assembled', got {part!r}")

    cal = profile or load_calibration_profile()
    sliding_clr = get_clearance(material, FitClass.SLIDING, profile=cal)
    min_wall = get_min_wall_mm(material, profile=cal)

    nut_spec = get_hex_nut_spec(pivot_screw_size)
    r_out = outer_diameter_mm / 2.0
    ring_wall = max(3.4, min_wall * 2.2)
    r_cavity = r_out - ring_wall
    nut_pocket_depth = nut_spec.thickness_mm + 0.5
    stator_floor_h = max(nut_pocket_depth + 1.5, 4.0)
    cavity_depth = height_mm - stator_floor_h
    if cavity_depth < 2.8:
        raise ValueError(
            f"height_mm={height_mm:.2f} mm leaves insufficient detent cavity depth "
            f"({cavity_depth:.2f} mm < 2.8 mm) above {pivot_screw_size} nut floor "
            f"({stator_floor_h:.2f} mm); increase height_mm >= {stator_floor_h + 3.0:.1f} mm"
        )

    # Exact 45° V-notch <-> circular detent bump clearance geometry:
    # Rotor bumps sit at +90° and -90° (anchored cleanly at 0° visor arm & 180° stabilizer)
    # with outer tip at `r_rotor_outer + detent_depth_mm`. For perpendicular clearance
    # `sliding_clr` from BOTH 45° V-notch flanks, the V-notch apex must satisfy:
    #   r_notch_apex = bump_center_r + (bump_r + sliding_clr) * sqrt(2)
    r_rotor_outer = r_cavity - sliding_clr
    bump_r = max(0.85, detent_depth_mm * 1.15)
    bump_tip_r = r_rotor_outer + detent_depth_mm
    bump_center_r = bump_tip_r - bump_r
    r_notch_apex = bump_center_r + (bump_r + sliding_clr) * math.sqrt(2.0)
    if r_out - r_notch_apex < max(1.4, min_wall):
        raise ValueError(
            f"outer_diameter_mm={outer_diameter_mm:.1f} mm leaves insufficient outer wall "
            f"({r_out - r_notch_apex:.2f} mm) outside detent V-notches; increase "
            "outer_diameter_mm or reduce detent_depth_mm"
        )
    # Diamond cutter diagonal half-length: outer vertex at r_notch_apex, inner vertex well
    # inside r_cavity so ONLY the clean 45° V-flanks intersect the cavity wall.
    notch_r = max(2.0, (r_notch_apex - r_cavity) * 1.55)
    notch_center_r = r_notch_apex - notch_r

    # Indexed detent angles centered around +90° (with symmetric opposite pair at -90°)
    if num_positions == 2:
        base_angles = [-0.5 * sweep_deg, 0.5 * sweep_deg]
    else:
        base_angles = [
            -0.5 * sweep_deg + sweep_deg * (k / (num_positions - 1)) for k in range(num_positions)
        ]

    # --- 1. Build Stator (open-top detent ring resting flat on Z = 0.0) ---
    arm_h = min(height_mm, max(4.0, stator_floor_h + 1.0))

    with bd.BuildPart() as bp_stator:
        # Outer cylindrical housing
        bd.Cylinder(
            radius=r_out,
            height=height_mm,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        )
        # Mounting tab along -X with rounded end
        with bd.BuildSketch(bd.Plane.XY):
            with bd.Locations((-(r_out - 2.0 + 0.5 * arm_length_mm), 0.0)):
                bd.Rectangle(arm_length_mm + 2.0, arm_width_mm)
            with bd.Locations((-(r_out + arm_length_mm - 2.0), 0.0)):
                bd.Circle(arm_width_mm / 2.0)
        bd.extrude(amount=arm_h)

        # Internal detent bore cavity (above stator_floor_h)
        with bd.Locations((0.0, 0.0, stator_floor_h)):
            bd.Cylinder(
                radius=r_cavity,
                height=cavity_depth + 0.5,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                mode=bd.Mode.SUBTRACT,
            )

        # Symmetric pairs of 45° V-notches around +90° and -90° on the inner ring wall
        for ang_deg in base_angles:
            for base_pair_deg in (90.0, 270.0):
                notch_ang = base_pair_deg + ang_deg
                theta = math.radians(notch_ang)
                cx = notch_center_r * math.cos(theta)
                cy = notch_center_r * math.sin(theta)
                with (
                    bd.BuildSketch(bd.Plane.XY.offset(stator_floor_h)),
                    bd.Locations((cx, cy)),
                ):
                    bd.RegularPolygon(
                        radius=notch_r,
                        side_count=4,
                        rotation=notch_ang,
                    )
                bd.extrude(amount=cavity_depth + 0.5, mode=bd.Mode.SUBTRACT)

        # Center pivot screw clearance bore + underside captive hex nut trap (axial retention!)
        pivot_bore = screw_clearance_bore(
            pivot_screw_size,
            stator_floor_h + 1.0,
            fit="normal",
            material=material,
            overshoot_mm=0.5,
            profile=cal,
        )
        bd.insert(bd.Pos(0.0, 0.0, stator_floor_h) * pivot_bore, mode=bd.Mode.SUBTRACT)

        nut_trap = captive_hex_nut_trap(
            pivot_screw_size,
            style="drop_in",
            pocket_depth_mm=nut_pocket_depth,
            material=material,
            fit=FitClass.PRESS,
            overshoot_mm=0.5,
            profile=cal,
        )
        # Flip nut trap so mouth sits on underside Z = 0.0
        bd.insert(bd.Rot(180.0, 0.0, 0.0) * nut_trap, mode=bd.Mode.SUBTRACT)

        # Mounting hole on stator arm
        arm_hole = screw_clearance_bore(
            "M3",
            arm_h + 1.0,
            fit="normal",
            material=material,
            overshoot_mm=0.5,
            profile=cal,
        )
        bd.insert(
            bd.Pos(-(r_out + 0.55 * arm_length_mm), 0.0, arm_h) * arm_hole,
            mode=bd.Mode.SUBTRACT,
        )

    stator = bp_stator.part
    assert stator is not None
    stator = apply_bottom_chamfer(stator, chamfer_mm=0.35)
    stator.label = "detent_visor_pivot_stator"

    # --- 2. Build Rotor (flat cap flange + visor arm at Z = 0, compliant spring hub above) ---
    cap_h = max(3.2, min_wall * 2.0)
    hub_h = max(2.4, cavity_depth - sliding_clr)
    spring_t = max(1.8, min_wall * 1.4)
    slot_w = max(1.6, min_wall * 1.2)
    r_spring_in = r_rotor_outer - spring_t
    r_core = r_spring_in - slot_w
    if r_core < 4.2:
        raise ValueError(
            f"outer_diameter_mm={outer_diameter_mm:.1f} mm is too small for compliant spring "
            f"arms + {pivot_screw_size} pivot core (r_core={r_core:.2f} mm < 4.2 mm)"
        )

    def _arc_annulus_pts(
        r_in: float,
        r_ex: float,
        deg_start: float,
        deg_end: float,
        steps: int = 24,
    ) -> list[tuple[float, float]]:
        out_pts = [
            (
                r_ex * math.cos(math.radians(deg_start + (deg_end - deg_start) * (k / steps))),
                r_ex * math.sin(math.radians(deg_start + (deg_end - deg_start) * (k / steps))),
            )
            for k in range(steps + 1)
        ]
        in_pts = [
            (
                r_in * math.cos(math.radians(deg_end - (deg_end - deg_start) * (k / steps))),
                r_in * math.sin(math.radians(deg_end - (deg_end - deg_start) * (k / steps))),
            )
            for k in range(steps + 1)
        ]
        return out_pts + in_pts

    with bd.BuildPart() as bp_rotor:
        # Cap retention flange (overlaps stator rim axially) + visor arm along +X
        bd.Cylinder(
            radius=r_out - 0.5,
            height=cap_h,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        )
        with bd.BuildSketch(bd.Plane.XY):
            with bd.Locations((r_out - 2.0 + 0.5 * arm_length_mm, 0.0)):
                bd.Rectangle(arm_length_mm + 2.0, arm_width_mm)
            with bd.Locations((r_out + arm_length_mm - 2.0, 0.0)):
                bd.Circle(arm_width_mm / 2.0)
        bd.extrude(amount=cap_h)

        # Central pivot boss rising into stator cavity
        with bd.Locations((0.0, 0.0, cap_h)):
            bd.Cylinder(
                radius=r_core,
                height=hub_h,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )

        # Dual symmetric XY-plane cantilevered spring arms anchored cleanly at 0° (+X visor arm)
        # and 180°, sweeping ~80° to rounded detent bumps at +90° and -90° (270°).
        # Through-slots in cap_h on BOTH the inner and outer sides of each flexing arc free
        # the compliant spring finger across the entire stack height (cap_h + hub_h) so it
        # genuinely bends in XY while staying a single zero-overhang solid resting at Z = 0.
        for anchor_deg in (0.0, 180.0):
            tip_deg = anchor_deg + 90.0

            # Anchor root bridge tying central boss to spring arm root at anchor_deg - 15°..+22°
            root_pts = _arc_annulus_pts(
                r_core - 0.8,
                r_rotor_outer,
                anchor_deg - 15.0,
                anchor_deg + 22.0,
                steps=10,
            )
            with bd.BuildSketch(bd.Plane.XY.offset(cap_h)):
                with bd.BuildLine():
                    bd.Polyline(*root_pts, close=True)
                bd.make_face()
            bd.extrude(amount=hub_h)

            # Compliant spring arm spanning from anchor root (anchor_deg + 16°) to tip (+94°)
            arm_pts = _arc_annulus_pts(
                r_spring_in,
                r_rotor_outer,
                anchor_deg + 16.0,
                tip_deg + 4.0,
                steps=22,
            )
            with bd.BuildSketch(bd.Plane.XY.offset(cap_h)):
                with bd.BuildLine():
                    bd.Polyline(*arm_pts, close=True)
                bd.make_face()
            bd.extrude(amount=hub_h)

            # Rounded detent bump at tip angle `tip_deg` (+90° / 270°)
            bx = bump_center_r * math.cos(math.radians(tip_deg))
            by = bump_center_r * math.sin(math.radians(tip_deg))
            with bd.Locations((bx, by, cap_h)):
                bd.Cylinder(
                    radius=bump_r,
                    height=hub_h,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                )

            # Inner through-slot in cap_h freeing the inner wall of the compliant arm
            inner_slot_pts = _arc_annulus_pts(
                r_core + 0.1,
                r_spring_in - 0.05,
                anchor_deg + 26.0,
                tip_deg + 16.0,
                steps=20,
            )
            with bd.BuildSketch(bd.Plane.XY.offset(-0.3)):
                with bd.BuildLine():
                    bd.Polyline(*inner_slot_pts, close=True)
                bd.make_face()
            bd.extrude(amount=cap_h + 0.6, mode=bd.Mode.SUBTRACT)

            # Outer cap relief cut freeing the outer arc of the compliant arm from the cap rim
            outer_relief_pts = _arc_annulus_pts(
                r_rotor_outer + 0.1,
                r_out + 1.0,
                anchor_deg + 30.0,
                tip_deg + 24.0,
                steps=20,
            )
            with bd.BuildSketch(bd.Plane.XY.offset(-0.3)):
                with bd.BuildLine():
                    bd.Polyline(*outer_relief_pts, close=True)
                bd.make_face()
            bd.extrude(amount=cap_h + 0.6, mode=bd.Mode.SUBTRACT)

            # Tip end-clearance slot separating free bump tip from opposite anchor bridge
            tip_slot_pts = _arc_annulus_pts(
                r_core + 0.1,
                r_out + 1.0,
                tip_deg + 12.0,
                tip_deg + 34.0,
                steps=10,
            )
            with bd.BuildSketch(bd.Plane.XY.offset(-0.3)):
                with bd.BuildLine():
                    bd.Polyline(*tip_slot_pts, close=True)
                bd.make_face()
            bd.extrude(amount=cap_h + hub_h + 0.8, mode=bd.Mode.SUBTRACT)

        # Center counterbored axial retention screw seat (entry from Z = 0 outer face)
        cb_cutter = screw_counterbore_cutter(
            pivot_screw_size,
            shaft_depth_mm=cap_h + hub_h + 1.0,
            head_depth_mm=min(cap_h - 1.2, 3.2),
            fit="normal",
            material=material,
            overshoot_mm=0.5,
            profile=cal,
        )
        bd.insert(bd.Rot(180.0, 0.0, 0.0) * cb_cutter, mode=bd.Mode.SUBTRACT)

        # Visor mounting hole on rotor arm
        rotor_arm_hole = screw_clearance_bore(
            "M3",
            cap_h + 1.0,
            fit="normal",
            material=material,
            overshoot_mm=0.5,
            profile=cal,
        )
        bd.insert(
            bd.Pos(r_out + 0.55 * arm_length_mm, 0.0, cap_h) * rotor_arm_hole,
            mode=bd.Mode.SUBTRACT,
        )

    rotor = bp_rotor.part
    assert rotor is not None
    rotor = apply_bottom_chamfer(rotor, chamfer_mm=0.3)
    rotor.label = "detent_visor_pivot_rotor"

    if part == "stator":
        return stator
    if part == "rotor":
        return rotor
    if part == "assembled":
        # Seat rotor bumps into an actual indexed stator notch (0° if present, else middle notch).
        # Note: Rot(180, 0, 0) swaps +90° <-> -90° symmetrically, keeping bumps at ±90°;
        # then Rot(0, 0, assembled_angle_deg) aligns them cleanly into the stator V-notches.
        assembled_angle_deg = (
            0.0
            if any(abs(a) < 1e-6 for a in base_angles)
            else base_angles[len(base_angles) // 2]
        )
        total_z = height_mm + cap_h + 0.15
        rotor_placed = (
            bd.Pos(0.0, 0.0, total_z)
            * bd.Rot(0.0, 0.0, assembled_angle_deg)
            * bd.Rot(180.0, 0.0, 0.0)
            * rotor
        )
        return bd.Compound(children=[stator, rotor_placed], label="detent_visor_pivot_assembled")

    # part == "both": print-ready side-by-side layout at Z = 0.0
    offset_x = r_out + 6.0
    stator_laid = bd.Pos(-offset_x, 0.0, 0.0) * stator
    rotor_laid = bd.Pos(offset_x, 0.0, 0.0) * rotor
    return bd.Compound(children=[stator_laid, rotor_laid], label="detent_visor_pivot")


def print_in_place_hinge(
    total_length_mm: float = 44.0,
    leaf_width_mm: float = 16.0,
    leaf_thickness_mm: float = 4.0,
    *,
    knuckle_count: int = 5,
    knuckle_od_mm: float | None = None,
    air_gap_mm: float | None = None,
    mounting_holes: int = 2,
    mounting_screw_size: str = "M3",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Compound:
    """Build a captive 45° double-cone print-in-place hinge resting flat at ``Z = 0.0``.

    Opposing 45° self-supporting cones interlock alternating knuckles with an exact
    calibrated perpendicular P2S air gap (default ``sliding_clearance + 0.06 mm``,
    minimum ``0.32 mm``) so both leaves print in one piece with zero supports and
    zero inter-leaf fusion.
    """
    if total_length_mm < 24.0 or leaf_width_mm < 8.0 or leaf_thickness_mm < 3.0:
        raise ValueError(
            "total_length_mm >= 24, leaf_width_mm >= 8, and leaf_thickness_mm >= 3 required"
        )
    if knuckle_count < 3:
        raise ValueError(f"knuckle_count must be >= 3, got {knuckle_count}")
    if mounting_holes < 0:
        raise ValueError(f"mounting_holes must be >= 0, got {mounting_holes}")

    cal = profile or load_calibration_profile()
    sliding_clr = get_clearance(material, FitClass.SLIDING, profile=cal)
    min_wall = get_min_wall_mm(material, profile=cal)

    gap = (
        max(0.32, sliding_clr + 0.06)
        if air_gap_mm is None
        else float(air_gap_mm)
    )
    if not (0.20 <= gap <= 0.80):
        raise ValueError(f"air_gap_mm must be between 0.20 and 0.80 mm, got {gap}")

    od = max(8.6, leaf_thickness_mm * 2.1) if knuckle_od_mm is None else float(knuckle_od_mm)
    r_knuckle = od / 2.0
    # Radial space for 45° cone + air gap + outer shell wall
    cone_r_base = r_knuckle - max(1.3, min_wall) - gap * math.sqrt(2.0)
    if cone_r_base < 1.5:
        raise ValueError(
            f"knuckle_od_mm={od:.2f} mm is too small for 45° PIP cones with "
            f"air_gap_mm={gap:.2f} mm (increase knuckle_od_mm or leaf_thickness_mm)"
        )

    knuckle_len = (total_length_mm - (knuckle_count - 1) * gap) / knuckle_count
    cone_r_tip = max(0.7, cone_r_base * 0.35)
    # 45° cone axial protrusion height = (cone_r_base - cone_r_tip), clamped to fit knuckle
    cone_h = min(cone_r_base - cone_r_tip, 0.38 * knuckle_len)
    if cone_h < 0.9:
        raise ValueError(
            f"Insufficient knuckle length ({knuckle_len:.2f} mm) for captive 45° PIP cones; "
            "increase total_length_mm or reduce knuckle_count."
        )
    cone_r_tip = cone_r_base - cone_h

    # Build a 45° frustum cone aligned along +Y or -Y centered at (0, y_face, r_knuckle)
    def _cone_along_y(
        y_base: float,
        direction: Literal[-1, 1],
        r_start: float,
        r_end: float,
        height: float,
    ) -> bd.Part:
        # Build cone along +Z (bottom at Z=0, top at Z=height), then rotate so +Z -> direction*Y
        with bd.BuildPart() as bp_c:
            bd.Cone(
                bottom_radius=r_start,
                top_radius=r_end,
                height=height,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
        cone_part = bp_c.part
        assert cone_part is not None
        # Rot(-90, 0, 0) maps +Z -> +Y; Rot(+90, 0, 0) maps +Z -> -Y
        rot_x = -90.0 if direction > 0 else 90.0
        placed = bd.Pos(0.0, y_base, r_knuckle) * bd.Rot(rot_x, 0.0, 0.0) * cone_part
        return bd.Part(children=list(placed.solids()))

    x_inner = r_knuckle + gap
    plate_a = _make_leaf_plate(
        -1,
        x_inner=x_inner,
        leaf_width_mm=leaf_width_mm,
        total_length_mm=total_length_mm,
        leaf_thickness_mm=leaf_thickness_mm,
        mounting_holes=mounting_holes,
        hole_size=mounting_screw_size,
        material=material,
        profile=cal,
    )
    plate_b = _make_leaf_plate(
        1,
        x_inner=x_inner,
        leaf_width_mm=leaf_width_mm,
        total_length_mm=total_length_mm,
        leaf_thickness_mm=leaf_thickness_mm,
        mounting_holes=mounting_holes,
        hole_size=mounting_screw_size,
        material=material,
        profile=cal,
    )

    knuckle_spans = [
        (
            -0.5 * total_length_mm + idx * (knuckle_len + gap),
            -0.5 * total_length_mm + idx * (knuckle_len + gap) + knuckle_len,
        )
        for idx in range(knuckle_count)
    ]

    # Leaf A owns even knuckles (carry male 45° cones extending across gap into Leaf B)
    with bd.BuildPart() as bp_a:
        bd.insert(plate_a)
        for idx, (y0, y1) in enumerate(knuckle_spans):
            if idx % 2 != 0:
                continue
            bd.insert(_make_barrel_segment(r_knuckle, y0, y1, end_chamfer_mm=0.25))
            # Bridge web tying even knuckle to Leaf A (-X)
            web_w = x_inner + 0.6
            with bd.Locations((-0.5 * web_w, 0.5 * (y0 + y1), 0.0)):
                bd.Box(
                    web_w,
                    knuckle_len,
                    leaf_thickness_mm,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                )
            # Male 45° pivot cone extending in +Y into next knuckle (if exists)
            if idx + 1 < knuckle_count:
                # Start slightly inside knuckle face (-0.3 mm) for watertight union
                r_root = cone_r_base + 0.3
                bd.insert(_cone_along_y(y1 - 0.3, 1, r_root, cone_r_tip, cone_h + 0.3))
            # Male 45° pivot cone extending in -Y into previous knuckle (if exists)
            if idx - 1 >= 0:
                r_root = cone_r_base + 0.3
                bd.insert(_cone_along_y(y0 + 0.3, -1, r_root, cone_r_tip, cone_h + 0.3))

    leaf_a = bp_a.part
    assert leaf_a is not None
    leaf_a = apply_bottom_chamfer(leaf_a, chamfer_mm=0.25)
    leaf_a.label = "pip_hinge_leaf_a"

    # Leaf B owns odd knuckles (carry matching female 45° conical recesses with exact `gap`)
    # For a 45° cone, shifting the outer cone surface radially outward by `gap * sqrt(2)`
    # guarantees exact perpendicular clearance == `gap` at every point on the conical flank!
    radial_offset = gap * math.sqrt(2.0)
    with bd.BuildPart() as bp_b:
        bd.insert(plate_b)
        for idx, (y0, y1) in enumerate(knuckle_spans):
            if idx % 2 != 1:
                continue
            bd.insert(_make_barrel_segment(r_knuckle, y0, y1, end_chamfer_mm=0.25))
            # Bridge web tying odd knuckle to Leaf B (+X)
            web_w = x_inner + 0.6
            with bd.Locations((0.5 * web_w, 0.5 * (y0 + y1), 0.0)):
                bd.Box(
                    web_w,
                    knuckle_len,
                    leaf_thickness_mm,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                )

            # Subtract female 45° conical recess on -Y face (receiving male cone from idx - 1)
            if idx - 1 >= 0:
                # Male cone from idx-1 starts at y_male_base = knuckle_spans[idx-1][1] = y0 - gap
                # At any y >= y0, male radius is r_male(y) = cone_r_base - (y - (y0 - gap)).
                # Female socket radius at y0 must be r_male(y0) + radial_offset, extending axially
                # to y_male_tip + gap = (y0 - gap + cone_h) + gap = y0 + cone_h.
                y_start_cut = y0 - 0.3
                r_cut_start = cone_r_base - (y_start_cut - (y0 - gap)) + radial_offset
                cut_h = cone_h + 0.3
                r_cut_end = max(0.35, r_cut_start - cut_h)
                bd.insert(
                    _cone_along_y(y_start_cut, 1, r_cut_start, r_cut_end, cut_h),
                    mode=bd.Mode.SUBTRACT,
                )

            # Subtract female 45° conical recess on +Y face (receiving male cone from idx + 1)
            if idx + 1 < knuckle_count:
                y_start_cut = y1 + 0.3
                r_cut_start = cone_r_base - ((y1 + gap) - y_start_cut) + radial_offset
                cut_h = cone_h + 0.3
                r_cut_end = max(0.35, r_cut_start - cut_h)
                bd.insert(
                    _cone_along_y(y_start_cut, -1, r_cut_start, r_cut_end, cut_h),
                    mode=bd.Mode.SUBTRACT,
                )

    leaf_b = bp_b.part
    assert leaf_b is not None
    leaf_b = apply_bottom_chamfer(leaf_b, chamfer_mm=0.25)
    leaf_b.label = "pip_hinge_leaf_b"

    return bd.Compound(children=[leaf_a, leaf_b], label="print_in_place_hinge")


__all__ = [
    "detent_visor_pivot",
    "knuckle_pin_hinge",
    "print_in_place_hinge",
]
