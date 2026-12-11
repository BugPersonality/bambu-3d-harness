"""25 mm desk-edge C-clamp cable clip (PLA Basic, white)."""

from __future__ import annotations

from math import isfinite

import build123d as bd

from harness.cad_lib.joints import apply_bottom_chamfer
from harness.cad_lib.profiles import get_clearance, get_min_wall_mm
from harness.contracts import FitClass

DESK_THICKNESS_MM = 25.0
CLIP_WIDTH_MM = 22.0
CABLE_SLOT_DIA_MM = 5.5
COMB_HEIGHT_MM = 11.5
ANCHOR_HOLE_DIA_MM = 4.0


def build_part(
    material: str = "pla_basic", *, parameters: dict[str, float] | None = None
) -> bd.Part:
    """Build a side-lying desk-edge C-clamp cable organizer clip.

    Laid flat on its side in XY (extruded along Z) so all walls are 0-degree vertical
    and continuous XY filament loops carry C-clamp clamping flexure without Z-layer shear.
    """
    params = parameters or {}
    desk_thickness = params.get("desk_thickness_mm", DESK_THICKNESS_MM)
    clip_width = params.get("clip_width_mm", CLIP_WIDTH_MM)
    cable_slot_dia = params.get("cable_slot_dia_mm", CABLE_SLOT_DIA_MM)
    comb_height = params.get("comb_height_mm", COMB_HEIGHT_MM)
    if not all(
        isfinite(value) and value > 0
        for value in (desk_thickness, clip_width, cable_slot_dia, comb_height)
    ):
        raise ValueError("Clip dimensions must be finite and positive")

    snug = get_clearance(material, FitClass.SNUG)
    sliding = get_clearance(material, FitClass.SLIDING)
    min_wall = get_min_wall_mm(material)

    jaw_gap = desk_thickness + 2.0 * snug
    wall = max(5.0, min_wall * 4.0)
    spine = max(8.4, min_wall * 7.0)
    jaw_depth = 30.0
    total_x = jaw_depth + spine
    half_gap = jaw_gap / 2.0
    y_bot = -(half_gap + wall)
    y_jaw_top = half_gap + wall
    y_top = y_jaw_top + comb_height

    slot_r = (cable_slot_dia + 2.0 * sliding) / 2.0
    throat_w = cable_slot_dia * 0.78
    slot_y = y_top - slot_r - 2.2
    slot_xs = (10.5, 25.5)

    with bd.BuildPart() as bp:
        with bd.BuildSketch(bd.Plane.XY):
            # Main outer envelope (C-clamp body + top cable comb)
            with bd.Locations((total_x / 2.0, (y_bot + y_top) / 2.0)):
                bd.Rectangle(total_x, y_top - y_bot)
            # Desk-edge opening on -X side
            with bd.Locations((jaw_depth / 2.0 - 2.0, 0.0)):
                bd.Rectangle(jaw_depth + 4.0, jaw_gap, mode=bd.Mode.SUBTRACT)
            # Two snap-in circular cable pockets with upper retention throats
            for sx in slot_xs:
                with bd.Locations((sx, slot_y)):
                    bd.Circle(radius=slot_r, mode=bd.Mode.SUBTRACT)
                with bd.Locations((sx, (slot_y + y_top + 2.0) / 2.0)):
                    bd.Rectangle(throat_w, (y_top + 2.0) - slot_y, mode=bd.Mode.SUBTRACT)
            # Nominal 4.0 mm zip-tie / strain-relief anchor hole through spine
            with bd.Locations((jaw_depth + spine / 2.0, 0.0)):
                bd.Circle(radius=ANCHOR_HOLE_DIA_MM / 2.0, mode=bd.Mode.SUBTRACT)
        bd.extrude(amount=clip_width)

        # Apply 3D fillets LAST after all boolean subtractions and extrusion
        vert_edges = bp.edges().filter_by(bd.Axis.Z)
        outer_and_inner = vert_edges.filter_by(
            lambda e: (
                float(e.center().Y) <= y_jaw_top + 0.5
                or abs(float(e.center().X)) < 0.5
                or abs(float(e.center().X) - total_x) < 0.5
            )
        )
        throat_vert = vert_edges.filter_by(
            lambda e: (
                5.0 < float(e.center().X) < (total_x - 5.0) and float(e.center().Y) > slot_y + 0.5
            )
        )
        if outer_and_inner:
            bd.fillet(outer_and_inner, radius=2.0)
        if throat_vert:
            bd.fillet(throat_vert, radius=0.8)

    part = bp.part
    assert part is not None
    bb = part.bounding_box()
    part = (
        bd.Pos(
            -0.5 * (bb.min.X + bb.max.X),
            -0.5 * (bb.min.Y + bb.max.Y),
            -bb.min.Z,
        )
        * part
    )
    # 45-degree bottom bed-contact chamfer (elephant-foot relief)
    part = apply_bottom_chamfer(part, chamfer_mm=0.5)
    part.label = "desk_edge_cable_clip"
    return part
