"""Structural FDM brackets, cable winding ears, gussets, clamps, and strap loops.

Every primitive prints cleanly on Bambu Lab P2S resting flat at ``Z_min = 0.0``, uses
calibrated clearances from ``workshop/printer-calibration.json``, and enforces conservative
anisotropic FDM structural rules (root fillets, gussets, minimum wall thickness, and
orthotropic cantilever stress assertions under 15 N nominal handling loads):

- ``cable_winding_ear``: Curved/rounded cable-wrap horn with generous root fillet,
  underside gusset, and built-in cantilever bending check (safe under 15 N pull).
- ``gusset_rib``: Triangular or concave-filleted reinforcement rib with nozzle-safe tips.
- ``mounting_ear_tab``: Filleted flange mounting tab with clearance/counterbore/countersink/slot.
- ``gopro_action_flange``: Standard 15 mm 2-prong / 3-prong GoPro action mount with M5
  teardrop bore and captive ISO 4032 M5 hex nut pocket.
- ``split_tube_clamp``: C-clamp or 2-piece tube/rod clamp with M3/M4/M5 pinch ears & nut trap.
- ``strap_slot_loop``: Rounded webbing/Velcro strap pass-through keeper (zero fray).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Final, Literal

import build123d as bd

from harness.cad_lib.fasteners import (
    get_hex_nut_spec,
    screw_clearance_bore,
    screw_counterbore_cutter,
    screw_countersink_cutter,
)
from harness.cad_lib.joints import apply_bottom_chamfer
from harness.cad_lib.mounts import teardrop_bore
from harness.cad_lib.profiles import (
    get_clearance,
    get_min_wall_mm,
    load_calibration_profile,
    normalize_material_id,
)
from harness.contracts import CalibrationProfile, FitClass, MaterialId

# Conservative orthotropic allowable bending stresses (MPa) aligned with P2S workshop truth
_ALLOWABLE_STRESS_MPA: Final[dict[str, tuple[float, float]]] = {
    # material_id: (sigma_xy_allow_mpa, sigma_z_allow_mpa)
    str(MaterialId.PLA_BASIC): (35.0, 14.0),
    str(MaterialId.PLA_PLUS): (35.0, 14.0),
    str(MaterialId.PETG_CF): (40.0, 11.0),
}


@dataclass(frozen=True)
class CableEarStrengthCheck:
    """Orthotropic cantilever beam stress check result for :func:`cable_winding_ear`."""

    passes: bool
    bending_stress_mpa: float
    allowable_stress_mpa: float
    safety_factor: float
    kt_factor: float
    effective_root_thickness_mm: float
    min_required_thickness_mm: float
    material_id: str
    load_crosses_layers: bool


def check_cable_winding_ear_strength(
    *,
    reach_mm: float,
    width_mm: float,
    thickness_mm: float,
    root_fillet_mm: float = 3.5,
    gusset_depth_mm: float = 6.0,
    design_load_n: float = 15.0,
    min_safety_factor: float = 1.5,
    load_crosses_layers: bool = True,
    material: str | MaterialId = MaterialId.PLA_BASIC,
) -> CableEarStrengthCheck:
    """Evaluate orthotropic cantilever bending stress at a cable ear root under ``design_load_n``.

    Uses conservative P2S allowables (PLA: ``14 MPa`` across Z layers / ``35 MPa`` in XY;
    PETG-CF: ``11 MPa`` across Z layers / ``40 MPa`` in XY) and a Peterson-style fillet
    stress-concentration factor ``K_t`` (``2.2`` for sharp roots, down to ``1.15`` when
    ``root_fillet_mm / thickness_mm >= 0.5``).
    """
    if reach_mm <= 0.0 or width_mm <= 0.0 or thickness_mm <= 0.0:
        raise ValueError("reach_mm, width_mm, and thickness_mm must be positive")
    if root_fillet_mm < 0.0 or gusset_depth_mm < 0.0:
        raise ValueError("root_fillet_mm and gusset_depth_mm must be >= 0")
    if design_load_n <= 0.0 or min_safety_factor <= 0.0:
        raise ValueError("design_load_n and min_safety_factor must be positive")

    mat_id = normalize_material_id(material)
    sigma_xy, sigma_z = _ALLOWABLE_STRESS_MPA.get(mat_id, (35.0, 14.0))
    sigma_allow = sigma_z if load_crosses_layers else sigma_xy

    # Stress concentration factor K_t: sharp root -> 2.2, generous fillet (r/t >= 0.5) -> 1.15
    if root_fillet_mm < 0.5:
        kt = 2.2
    else:
        ratio = min(1.0, (root_fillet_mm / max(thickness_mm, 0.1)) / 0.5)
        kt = max(1.15, 2.2 - 1.05 * ratio)

    # Conservative effective root section thickness including half of underside gusset depth
    eff_t = thickness_mm + 0.5 * gusset_depth_mm
    # Rectangular cantilever beam bending: sigma = K_t * 6 * F * L / (b * t^2)
    sigma_mpa = kt * (6.0 * design_load_n * reach_mm) / (width_mm * (eff_t**2))
    fos = sigma_allow / max(sigma_mpa, 1e-9)

    min_eff_t = math.sqrt(
        (kt * 6.0 * design_load_n * reach_mm * min_safety_factor) / (width_mm * sigma_allow)
    )
    min_req_t = max(1.6, min_eff_t - 0.5 * gusset_depth_mm)

    return CableEarStrengthCheck(
        passes=fos >= min_safety_factor,
        bending_stress_mpa=round(sigma_mpa, 3),
        allowable_stress_mpa=sigma_allow,
        safety_factor=round(fos, 3),
        kt_factor=round(kt, 3),
        effective_root_thickness_mm=round(eff_t, 3),
        min_required_thickness_mm=round(min_req_t, 2),
        material_id=mat_id,
        load_crosses_layers=load_crosses_layers,
    )


def cable_winding_ear(
    reach_mm: float = 18.0,
    width_mm: float = 16.0,
    thickness_mm: float = 6.0,
    *,
    hook_lip_mm: float = 7.0,
    root_fillet_mm: float = 3.5,
    gusset_depth_mm: float = 6.0,
    base_plate_thickness_mm: float = 4.0,
    design_load_n: float = 15.0,
    min_safety_factor: float = 1.5,
    load_crosses_layers: bool = True,
    strict: bool = True,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a robust curved cable-winding horn with root fillet, gusset, and 15 N stress check.

    Printed flat in the XY plane (extruded in ``+Z`` by ``width_mm``, resting at ``Z = 0.0``)
    so continuous XY extrusions carry pull loads along the entire horn and gusset. The flat
    mounting base lies at ``X = 0.0`` for direct boolean union onto enclosures or brackets.

    When ``strict=True`` (default), raises ``ValueError`` if the ear fails the cantilever
    bending check under ``design_load_n`` (default ``15.0 N``) or lacks a root fillet.
    """
    if base_plate_thickness_mm < 2.0:
        raise ValueError(
            f"base_plate_thickness_mm must be >= 2.0 mm, got {base_plate_thickness_mm}"
        )
    if hook_lip_mm < 2.0:
        raise ValueError(f"hook_lip_mm must be >= 2.0 mm, got {hook_lip_mm}")

    cal = profile or load_calibration_profile()
    min_wall = get_min_wall_mm(material, profile=cal)
    if thickness_mm < max(2.4, min_wall * 1.5):
        raise ValueError(
            f"thickness_mm={thickness_mm:.2f} mm is too thin for a load-bearing cable ear "
            f"(minimum {max(2.4, min_wall * 1.5):.2f} mm)"
        )

    strength = check_cable_winding_ear_strength(
        reach_mm=reach_mm,
        width_mm=width_mm,
        thickness_mm=thickness_mm,
        root_fillet_mm=root_fillet_mm,
        gusset_depth_mm=gusset_depth_mm,
        design_load_n=design_load_n,
        min_safety_factor=min_safety_factor,
        load_crosses_layers=load_crosses_layers,
        material=material,
    )
    if strict:
        if root_fillet_mm < 1.5:
            raise ValueError(
                f"cable_winding_ear requires root_fillet_mm >= 1.5 mm to avoid brittle root "
                f"stress concentration (got {root_fillet_mm:.2f} mm)"
            )
        if not strength.passes:
            raise ValueError(
                f"cable_winding_ear fails {design_load_n:.1f} N cantilever stress check for "
                f"{strength.material_id}: sigma={strength.bending_stress_mpa:.2f} MPa > "
                f"allowable {strength.allowable_stress_mpa:.1f} MPa / FoS {min_safety_factor:.1f} "
                f"(FoS={strength.safety_factor:.2f}). Increase thickness_mm >= "
                f"{strength.min_required_thickness_mm:.2f} mm, width_mm, or gusset_depth_mm."
            )

    # 2D profile in XY plane:
    # - Mounting base pad along X in [0, base_t], spanning Y from bottom gusset foot to top pad
    # - Underside 45° gusset from (base_t, -gusset_depth) up to (base_t + gusset_x, 0)
    # - Horizontal/curved arm extending to X = base_t + reach_mm, rising into rounded hook lip (+Y)
    base_t = base_plate_thickness_mm
    gusset_x = min(gusset_depth_mm, reach_mm * 0.55)
    y_bot_pad = -(gusset_depth_mm + 3.0)
    y_top_pad = thickness_mm + root_fillet_mm + 3.5

    x_arm_end = base_t + reach_mm
    x_hook_inner = max(base_t + root_fillet_mm + 2.0, x_arm_end - thickness_mm)
    y_hook_top = thickness_mm + hook_lip_mm

    pts: list[tuple[float, float]] = [
        (0.0, y_bot_pad),
        (base_t, y_bot_pad),
        (base_t, -gusset_depth_mm),
        (base_t + gusset_x, 0.0),
        (x_arm_end, 0.0),
        (x_arm_end, y_hook_top),
        (x_hook_inner, y_hook_top),
        (x_hook_inner, thickness_mm),
        (base_t, thickness_mm),
        (base_t, y_top_pad),
        (0.0, y_top_pad),
    ]

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY) as sk:
            with bd.BuildLine():
                bd.Polyline(*pts, close=True)
            bd.make_face()
            # Fillet inner concave cable saddle + root corner generously
            root_verts = [
                v
                for v in sk.vertices()
                if (abs(v.X - base_t) < 0.05 and abs(v.Y - thickness_mm) < 0.05)
                or (abs(v.X - x_hook_inner) < 0.05 and abs(v.Y - thickness_mm) < 0.05)
            ]
            safe_root_r = min(
                root_fillet_mm,
                (x_hook_inner - base_t) * 0.42,
                hook_lip_mm * 0.6,
            )
            if root_verts and safe_root_r > 0.3:
                bd.fillet(root_verts, radius=safe_root_r)

            # Round outer hook tip & outer bottom elbow so cables never snag or chafe
            tip_verts = [
                v
                for v in sk.vertices()
                if abs(v.X - x_arm_end) < 0.05
                or (abs(v.X - x_hook_inner) < 0.05 and abs(v.Y - y_hook_top) < 0.05)
            ]
            tip_r = min(thickness_mm * 0.42, hook_lip_mm * 0.45, 2.5)
            if tip_verts and tip_r > 0.3:
                bd.fillet(tip_verts, radius=tip_r)

        bd.extrude(amount=width_mm)

        # Smooth top edge chamfer along cable contact faces (preserve Z = 0 flat bed adhesion)
        top_edges = bp.edges().filter_by(lambda e: abs(e.center().Z - width_mm) < 0.05)
        edge_ch = min(0.8, thickness_mm * 0.14, width_mm * 0.12)
        if top_edges and edge_ch > 0.15:
            with contextlib.suppress(Exception):
                bd.chamfer(top_edges, length=edge_ch)

    part = bp.part
    assert part is not None
    part = apply_bottom_chamfer(part, chamfer_mm=0.35)
    part.label = "cable_winding_ear"
    return part


def gusset_rib(
    length_x_mm: float = 15.0,
    height_z_mm: float = 15.0,
    thickness_mm: float = 3.0,
    *,
    concave_radius_mm: float = 0.0,
    tip_flat_mm: float = 1.2,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a triangular or concave-scalloped structural reinforcement rib.

    Sits in the ``(+X, +Z)`` right-angle corner resting at ``Z_min = 0.0`` and ``X_min = 0.0``,
    centered symmetrically in Y (``[-thickness_mm/2, +thickness_mm/2]``). Includes small
    ``tip_flat_mm`` nozzle-safe flat tips so the 0.4 mm nozzle never prints a razor edge.
    """
    if length_x_mm < 4.0 or height_z_mm < 4.0:
        raise ValueError("length_x_mm and height_z_mm must be >= 4.0 mm")
    if tip_flat_mm < 0.0:
        raise ValueError(f"tip_flat_mm must be >= 0, got {tip_flat_mm}")
    if concave_radius_mm < 0.0:
        raise ValueError(f"concave_radius_mm must be >= 0, got {concave_radius_mm}")

    cal = profile or load_calibration_profile()
    min_wall = get_min_wall_mm(material, profile=cal)
    if thickness_mm + 1e-6 < min_wall:
        raise ValueError(
            f"gusset_rib thickness_mm={thickness_mm:.2f} mm is below minimum wall "
            f"{min_wall:.2f} mm for {normalize_material_id(material)}"
        )

    tip = min(tip_flat_mm, length_x_mm * 0.25, height_z_mm * 0.25)

    # Sketch in Plane.XZ (sketch +X = world +X, sketch +Y = world +Z, extrude both along Y)
    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                p0 = (0.0, 0.0)
                p1 = (length_x_mm, 0.0)
                p2 = (length_x_mm, tip)
                p3 = (tip, height_z_mm)
                p4 = (0.0, height_z_mm)

                bd.Line(p0, p1)
                if tip > 1e-4:
                    bd.Line(p1, p2)
                start_diag = p2 if tip > 1e-4 else p1
                end_diag = p3 if tip > 1e-4 else p4

                # Optional concave scalloped hypotenuse for reduced corner stress concentration
                chord = math.hypot(end_diag[0] - start_diag[0], end_diag[1] - start_diag[1])
                if concave_radius_mm > 0.55 * chord:
                    # Midpoint pushed inward toward origin (0, 0) along inward normal
                    mx = 0.5 * (start_diag[0] + end_diag[0])
                    mz = 0.5 * (start_diag[1] + end_diag[1])
                    sagitta = concave_radius_mm - math.sqrt(
                        max(1e-6, concave_radius_mm**2 - (0.5 * chord) ** 2)
                    )
                    max_sag = min(length_x_mm, height_z_mm) * 0.28
                    sagitta = min(sagitta, max_sag)
                    nx = -(end_diag[1] - start_diag[1]) / chord  # inward normal (-X, -Z)
                    nz = (end_diag[0] - start_diag[0]) / chord
                    if nx * mx + nz * mz > 0:
                        nx, nz = -nx, -nz
                    bd.ThreePointArc(start_diag, (mx + nx * sagitta, mz + nz * sagitta), end_diag)
                else:
                    bd.Line(start_diag, end_diag)

                if tip > 1e-4:
                    bd.Line(p3, p4)
                bd.Line(p4, p0)
            bd.make_face()
        bd.extrude(amount=thickness_mm / 2.0, both=True)

    part = bp.part
    assert part is not None
    part.label = "gusset_rib"
    return part


def mounting_ear_tab(
    screw_size: str = "M4",
    thickness_mm: float = 4.0,
    *,
    reach_mm: float = 12.0,
    width_mm: float | None = None,
    bore_style: Literal["clearance", "counterbore", "countersink", "slot"] = "clearance",
    slot_length_mm: float = 4.0,
    root_fillet_mm: float = 3.0,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a filleted mounting flange tab with calibrated metric screw bore/counterbore.

    Extends along ``+X`` from mounting wall plane ``X = 0.0`` with semicircular outer tip
    centered at ``(reach_mm, 0)``, generous concave root fillets against ``X = 0.0``, and
    flat bottom resting at ``Z = 0.0``.
    """
    if thickness_mm < 2.0 or reach_mm < 5.0:
        raise ValueError("thickness_mm >= 2.0 and reach_mm >= 5.0 required")
    if bore_style not in {"clearance", "counterbore", "countersink", "slot"}:
        raise ValueError(
            f"bore_style must be 'clearance', 'counterbore', 'countersink', or 'slot', "
            f"got {bore_style!r}"
        )

    cal = profile or load_calibration_profile()
    # Measure bore/head diameter via fasteners.py to auto-size safe flange width
    probe_bore = screw_clearance_bore(
        screw_size,
        thickness_mm + 1.0,
        fit="normal",
        material=material,
        overshoot_mm=0.5,
        profile=cal,
    )
    bore_dia = probe_bore.bounding_box().size.X

    min_width = max(bore_dia * 2.5, bore_dia + 6.0)
    resolved_width = min_width if width_mm is None else float(width_mm)
    if resolved_width < bore_dia + 2.4:
        raise ValueError(
            f"width_mm={resolved_width:.2f} mm leaves insufficient wall around {screw_size} "
            f"bore ({bore_dia:.2f} mm)"
        )

    tip_r = resolved_width / 2.0
    if reach_mm < tip_r * 0.7:
        raise ValueError(f"reach_mm ({reach_mm:.2f}) too short for width_mm ({resolved_width:.2f})")

    r_root = max(0.0, min(root_fillet_mm, reach_mm * 0.45))
    backing_x = max(2.0, r_root + 1.0)

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY) as sk:
            # Small integral root backing bar at X in [0, backing_x] so root fillets form cleanly
            with bd.Locations((0.5 * backing_x, 0.0)):
                bd.Rectangle(backing_x, resolved_width + 2.0 * r_root)
            # Tab stem from X = 0 to X = reach_mm
            with bd.Locations((0.5 * reach_mm, 0.0)):
                bd.Rectangle(reach_mm, resolved_width)
            # Rounded outer boss centered at (reach_mm, 0)
            with bd.Locations((reach_mm, 0.0)):
                bd.Circle(tip_r)

            if r_root > 0.3:
                inner_corners = [
                    v
                    for v in sk.vertices()
                    if abs(v.X - backing_x) < 0.1 and abs(abs(v.Y) - tip_r) < 0.1
                ]
                if inner_corners:
                    with contextlib.suppress(Exception):
                        bd.fillet(inner_corners, radius=min(r_root, reach_mm - backing_x - 0.5))
        bd.extrude(amount=thickness_mm)

        # Cut requested fastener bore centered at (reach_mm, 0)
        if bore_style == "clearance":
            bd.insert(bd.Pos(reach_mm, 0.0, thickness_mm) * probe_bore, mode=bd.Mode.SUBTRACT)
        elif bore_style == "counterbore":
            cb = screw_counterbore_cutter(
                screw_size,
                shaft_depth_mm=thickness_mm + 1.0,
                head_depth_mm=min(thickness_mm * 0.55, 3.2),
                fit="normal",
                material=material,
                overshoot_mm=0.5,
                profile=cal,
            )
            bd.insert(bd.Pos(reach_mm, 0.0, thickness_mm) * cb, mode=bd.Mode.SUBTRACT)
        elif bore_style == "countersink":
            cs = screw_countersink_cutter(
                screw_size,
                shaft_depth_mm=thickness_mm + 1.0,
                fit="normal",
                material=material,
                overshoot_mm=0.5,
                profile=cal,
            )
            bd.insert(bd.Pos(reach_mm, 0.0, thickness_mm) * cs, mode=bd.Mode.SUBTRACT)
        else:
            # Adjustable elongated mounting slot along X
            slot_travel = max(1.0, min(slot_length_mm, reach_mm - backing_x - bore_dia * 0.5))
            with bd.BuildSketch(bd.Plane.XY.offset(-0.5)), bd.Locations((reach_mm, 0.0)):
                bd.SlotOverall(slot_travel + bore_dia, bore_dia)
            bd.extrude(amount=thickness_mm + 1.0, mode=bd.Mode.SUBTRACT)

    part = bp.part
    assert part is not None
    part = apply_bottom_chamfer(part, chamfer_mm=0.35)
    part.label = f"mounting_ear_tab_{screw_size.lower()}"
    return part


def gopro_action_flange(
    prongs: Literal[2, 3] = 3,
    *,
    include_nut_pocket: bool = True,
    center_height_mm: float = 11.5,
    base_thickness_mm: float = 3.0,
    teardrop_bore_enabled: bool = True,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a standard 15 mm GoPro 2-prong or 3-prong action mount flange resting at ``Z = 0``.

    - Standard 15.0 mm 3-prong stack width (``2.85 mm`` calibrated prongs with ``3.225 mm``
      gaps so injection-molded 3.0 mm GoPro fingers slide cleanly without binding).
    - ``Ø 15.0 mm`` rounded prong ears centered at ``Z = center_height_mm``.
    - Horizontal M5 through-bore (45° self-supporting teardrop when ``teardrop_bore_enabled=True``).
    - Optional recessed ISO 4032 M5 captive hex nut pocket on the outer ``+Y`` prong face
      (automatically widens outer prong wall to retain full nut seating depth).
    """
    if prongs not in (2, 3):
        raise ValueError(f"prongs must be 2 or 3, got {prongs!r}")
    if center_height_mm < 9.5 or base_thickness_mm < 2.0:
        raise ValueError("center_height_mm >= 9.5 and base_thickness_mm >= 2.0 required")

    cal = profile or load_calibration_profile()
    snug_clr = get_clearance(material, FitClass.SNUG, profile=cal)
    sliding_clr = get_clearance(material, FitClass.SLIDING, profile=cal)

    # Standard 15.0 mm GoPro nominal stack: 3 prongs + 2 gaps = 15.0 mm
    gap_w = 3.0 + max(0.18, 0.8 * sliding_clr)  # ~3.22 mm
    prong_t = (15.0 - 2.0 * gap_w) / 3.0  # ~2.85 mm (3*prong_t + 2*gap_w == 15.0 mm exact!)
    pitch_y = prong_t + gap_w

    ear_r = 7.5
    base_x = 18.0
    m5_nut = get_hex_nut_spec("M5")
    nut_flats = m5_nut.across_flats_mm + 2.0 * snug_clr
    nut_circum_r = nut_flats / math.sqrt(3.0)
    nut_pocket_depth = m5_nut.thickness_mm + 0.4

    # Y centers of prongs (symmetric around Y = 0)
    prong_ys = [-pitch_y, 0.0, pitch_y] if prongs == 3 else [-0.5 * pitch_y, 0.5 * pitch_y]

    # When include_nut_pocket=True, extend the outermost +Y prong outward by nut_pocket_depth + 1.0
    # (standard GoPro tripod/helmet flange has a captive M5 hex boss on one outer face)
    nut_boss_extra = (nut_pocket_depth + 0.6) if include_nut_pocket else 0.0
    y_min_stack = prong_ys[0] - 0.5 * prong_t
    y_max_stack = prong_ys[-1] + 0.5 * prong_t + nut_boss_extra
    base_y = max(15.0, y_max_stack - y_min_stack + 2.0)
    base_cy = 0.5 * (y_min_stack + y_max_stack)

    with bd.BuildPart() as bp:
        # Flat mounting base resting on Z = 0.0
        with bd.BuildSketch(bd.Plane.XY), bd.Locations((0.0, base_cy)):
            bd.RectangleRounded(base_x, base_y, radius=2.0)
        bd.extrude(amount=base_thickness_mm)

        # Build each vertical ear prong in Plane.XZ (normal = -Y) extruded along Y
        for idx, py in enumerate(prong_ys):
            is_nut_prong = include_nut_pocket and idx == (len(prong_ys) - 1)
            this_y0 = py - 0.5 * prong_t
            this_t = prong_t + (nut_boss_extra if is_nut_prong else 0.0)
            plane_y = bd.Plane(
                origin=(0.0, this_y0, 0.0),
                x_dir=(-1.0, 0.0, 0.0),
                z_dir=(0.0, 1.0, 0.0),
            )
            with bd.BuildSketch(plane_y):
                with bd.Locations((0.0, center_height_mm)):
                    bd.Circle(ear_r)
                with bd.Locations((0.0, 0.5 * center_height_mm)):
                    bd.Rectangle(2.0 * ear_r, center_height_mm)
            bd.extrude(amount=this_t)

        # Horizontal M5 through-bore along Y at (0, *, center_height_mm)
        bore_span = (y_max_stack - y_min_stack) + 6.0
        m5_bore_dia = 5.3 + snug_clr
        if teardrop_bore_enabled:
            m5_cutter = bd.Pos(0.0, base_cy, center_height_mm) * teardrop_bore(
                diameter_mm=m5_bore_dia,
                length_mm=bore_span,
                apex_angle_deg=45.0,
                axis="Y",
            )
        else:
            m5_cutter = bd.Pos(0.0, base_cy, center_height_mm) * bd.Cylinder(
                radius=m5_bore_dia / 2.0,
                height=bore_span,
                rotation=(90.0, 0.0, 0.0),
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.CENTER),
                mode=bd.Mode.PRIVATE,
            )
        bd.insert(m5_cutter, mode=bd.Mode.SUBTRACT)

        # Captive M5 ISO 4032 hex nut pocket recessed from +Y outer face
        if include_nut_pocket:
            plane_nut = bd.Plane(
                origin=(0.0, y_max_stack + 0.4, center_height_mm),
                x_dir=(1.0, 0.0, 0.0),
                z_dir=(0.0, -1.0, 0.0),
            )
            with bd.BuildSketch(plane_nut):
                bd.RegularPolygon(radius=nut_circum_r, side_count=6)
            bd.extrude(amount=nut_pocket_depth + 0.4, mode=bd.Mode.SUBTRACT)

    part = bp.part
    assert part is not None
    part = apply_bottom_chamfer(part, chamfer_mm=0.35)
    part.label = f"gopro_action_flange_{prongs}prong"
    return part


def split_tube_clamp(
    tube_diameter_mm: float = 20.0,
    width_mm: float = 14.0,
    *,
    wall_thickness_mm: float = 4.0,
    style: Literal["c_clamp", "two_piece"] = "c_clamp",
    screw_size: Literal["M3", "M4", "M5"] = "M4",
    pinch_gap_mm: float = 2.0,
    ear_length_mm: float | None = None,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Part | bd.Compound:
    """Build a C-clamp or 2-piece tube/rod clamp with M3/M4/M5 pinch ears & hex nut trap.

    Printed flat with the tube axis along ``Z`` (resting at ``Z = 0.0``) so continuous XY
    filament loops carry clamping hoop tension without layer delamination.
    """
    if tube_diameter_mm < 6.0:
        raise ValueError(f"tube_diameter_mm must be >= 6.0 mm, got {tube_diameter_mm}")
    if width_mm < 8.0 or wall_thickness_mm < 2.4:
        raise ValueError("width_mm >= 8.0 and wall_thickness_mm >= 2.4 required")
    if style not in {"c_clamp", "two_piece"}:
        raise ValueError(f"style must be 'c_clamp' or 'two_piece', got {style!r}")
    if pinch_gap_mm < 1.0:
        raise ValueError(f"pinch_gap_mm must be >= 1.0 mm, got {pinch_gap_mm}")

    cal = profile or load_calibration_profile()
    snug_clr = get_clearance(material, FitClass.SNUG, profile=cal)
    nut_spec = get_hex_nut_spec(screw_size)

    r_in = tube_diameter_mm / 2.0 + snug_clr
    r_out = r_in + wall_thickness_mm

    ear_t = max(wall_thickness_mm + 1.5, nut_spec.thickness_mm + 2.2)
    resolved_ear_len = (
        max(10.0, nut_spec.across_corners_mm + 3.0)
        if ear_length_mm is None
        else float(ear_length_mm)
    )
    if width_mm < nut_spec.across_corners_mm + 2.0:
        raise ValueError(
            f"width_mm={width_mm:.2f} mm is too narrow for {screw_size} hex nut trap "
            f"(minimum {nut_spec.across_corners_mm + 2.0:.2f} mm)"
        )

    bolt_x = r_out + 0.5 * resolved_ear_len
    bolt_z = 0.5 * width_mm
    bolt_probe = screw_clearance_bore(
        screw_size,
        10.0,
        fit="normal",
        material=material,
        overshoot_mm=0.0,
        profile=cal,
    )
    bolt_dia = bolt_probe.bounding_box().size.X

    nut_flats = nut_spec.across_flats_mm + 2.0 * snug_clr
    nut_circum_r = nut_flats / math.sqrt(3.0)
    nut_depth = nut_spec.thickness_mm + 0.4

    ear_y_outer = 0.5 * pinch_gap_mm + ear_t

    def _apply_pinch_ear_features(bp_ctx: bd.BuildPart, x_sign: Literal[-1, 1]) -> None:
        _ = bp_ctx
        bx = x_sign * bolt_x
        # Horizontal teardrop bolt bore through both pinch ears along Y
        bore = bd.Pos(bx, 0.0, bolt_z) * teardrop_bore(
            diameter_mm=bolt_dia,
            length_mm=2.0 * ear_y_outer + 4.0,
            apex_angle_deg=45.0,
            axis="Y",
        )
        bd.insert(bore, mode=bd.Mode.SUBTRACT)

        # Captive hex nut trap recessed into the +Y outer pinch ear face
        nut_plane = bd.Plane(
            origin=(bx, ear_y_outer + 0.4, bolt_z),
            x_dir=(1.0, 0.0, 0.0),
            z_dir=(0.0, -1.0, 0.0),
        )
        with bd.BuildPart() as bp_nut:
            with bd.BuildSketch(nut_plane):
                bd.RegularPolygon(radius=nut_circum_r, side_count=6)
            bd.extrude(amount=nut_depth + 0.4)
        assert bp_nut.part is not None
        bd.insert(bp_nut.part, mode=bd.Mode.SUBTRACT)

    with bd.BuildPart() as bp:
        # Main ring + pinch ear bosses
        with bd.BuildSketch(bd.Plane.XY):
            bd.Circle(r_out)
            ear_sides: tuple[Literal[-1, 1], ...] = (1,) if style == "c_clamp" else (-1, 1)
            for sgn in ear_sides:
                ex_center = sgn * (r_in + 0.5 * (wall_thickness_mm + resolved_ear_len))
                ex_len = wall_thickness_mm + resolved_ear_len
                with bd.Locations((ex_center, 0.0)):
                    bd.Rectangle(ex_len, 2.0 * ear_y_outer)
            # Subtract inner tube bore
            bd.Circle(r_in, mode=bd.Mode.SUBTRACT)
            # Subtract pinch split slot(s)
            if style == "c_clamp":
                slot_len = r_out + resolved_ear_len + 2.0
                with bd.Locations((0.5 * slot_len, 0.0)):
                    bd.Rectangle(slot_len, pinch_gap_mm, mode=bd.Mode.SUBTRACT)
            else:
                full_span = 2.0 * (r_out + resolved_ear_len + 2.0)
                bd.Rectangle(full_span, pinch_gap_mm, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=width_mm)

        if style == "c_clamp":
            _apply_pinch_ear_features(bp, 1)
        else:
            _apply_pinch_ear_features(bp, 1)
            _apply_pinch_ear_features(bp, -1)

    part = bp.part
    assert part is not None
    if style == "c_clamp":
        out = apply_bottom_chamfer(part, chamfer_mm=0.35)
        out.label = f"split_tube_clamp_c_{round(tube_diameter_mm)}mm"
        return out

    # two_piece yields two cleanly separated half-shells resting flat at Z = 0.0
    halves = [
        apply_bottom_chamfer(bd.Part(children=[s]), chamfer_mm=0.35) for s in part.solids()
    ]
    for idx, h in enumerate(halves):
        h.label = f"split_tube_clamp_half_{idx + 1}"
    return bd.Compound(
        children=halves,
        label=f"split_tube_clamp_2pc_{round(tube_diameter_mm)}mm",
    )


def strap_slot_loop(
    strap_width_mm: float = 25.0,
    strap_thickness_mm: float = 3.0,
    *,
    bar_thickness_mm: float = 4.5,
    wall_thickness_mm: float = 4.0,
    edge_fillet_mm: float | None = None,
    base_flange: bool = True,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> bd.Part:
    """Build a rounded webbing/Velcro strap pass-through loop resting flat at ``Z = 0.0``.

    Printed flat in the XY plane so continuous perimeter loops surround the strap slot
    for maximum pull strength with zero overhangs or supports. All strap-contact bar
    edges are generously filleted/rounded so webbing and Velcro straps glide without fraying.
    """
    if strap_width_mm < 6.0 or strap_thickness_mm < 1.0:
        raise ValueError("strap_width_mm >= 6.0 and strap_thickness_mm >= 1.0 required")
    if bar_thickness_mm < 2.4 or wall_thickness_mm < 2.0:
        raise ValueError("bar_thickness_mm >= 2.4 and wall_thickness_mm >= 2.0 required")

    cal = profile or load_calibration_profile()
    sliding_clr = get_clearance(material, FitClass.SLIDING, profile=cal)
    min_wall = get_min_wall_mm(material, profile=cal)
    if wall_thickness_mm + 1e-6 < min_wall or bar_thickness_mm + 1e-6 < min_wall:
        raise ValueError(
            f"bar_thickness_mm and wall_thickness_mm must be >= {min_wall:.2f} mm"
        )

    slot_w = strap_width_mm + 2.0 * max(0.5, sliding_clr)
    slot_h = strap_thickness_mm + max(0.8, 2.0 * sliding_clr)
    outer_w = slot_w + 2.0 * wall_thickness_mm
    base_bar_t = (bar_thickness_mm + 1.5) if base_flange else bar_thickness_mm
    outer_h = slot_h + bar_thickness_mm + base_bar_t
    slot_cy = 0.5 * (base_bar_t - bar_thickness_mm)

    slot_r = min(slot_h * 0.45, 1.5)
    outer_r = min(wall_thickness_mm * 0.6, bar_thickness_mm * 0.6, 2.5)
    height_z = max(bar_thickness_mm, 5.0)
    fillet_r = (
        min(bar_thickness_mm * 0.35, height_z * 0.32, 1.6)
        if edge_fillet_mm is None
        else float(edge_fillet_mm)
    )
    if fillet_r < 0.0:
        raise ValueError(f"edge_fillet_mm must be >= 0, got {fillet_r}")

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            bd.RectangleRounded(outer_w, outer_h, radius=outer_r)
            with bd.Locations((0.0, slot_cy)):
                bd.RectangleRounded(slot_w, slot_h, radius=slot_r, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=height_z)

        # Round top inner & outer bar edges so webbing straps glide smoothly without fraying
        if fillet_r > 0.2:
            top_edges = bp.edges().filter_by(lambda e: abs(e.center().Z - height_z) < 0.05)
            for scale in (1.0, 0.7, 0.45):
                try:
                    if top_edges:
                        bd.fillet(top_edges, radius=fillet_r * scale)
                    break
                except Exception:
                    continue

    part = bp.part
    assert part is not None
    part = apply_bottom_chamfer(part, chamfer_mm=0.4)
    part.label = f"strap_slot_loop_{round(strap_width_mm)}mm"
    return part


__all__ = [
    "CableEarStrengthCheck",
    "cable_winding_ear",
    "check_cable_winding_ear_strength",
    "gopro_action_flange",
    "gusset_rib",
    "mounting_ear_tab",
    "split_tube_clamp",
    "strap_slot_loop",
]
