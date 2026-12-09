"""Day-1 Bambu P2S calibration coupon and Risk-First fit-test crop coupon builders."""

from __future__ import annotations

import build123d as bd

from harness.cad_lib.joints import apply_bottom_chamfer
from harness.cad_lib.profiles import normalize_material_id
from harness.contracts import MaterialId

P2S_NOMINAL_HOLES_MM: tuple[float, ...] = (4.0, 6.0, 8.0)
P2S_CLEARANCE_STEPS_MM: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)
P2S_WALL_STEPS_MM: tuple[float, ...] = (0.8, 1.2, 1.6)
P2S_GAUGE_PIN_DIAMETER_MM: float = 6.0


def build_p2s_calibration_coupon(
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    include_pin: bool = True,
    engrave_labels: bool = True,
) -> bd.Compound | bd.Part:
    """Build a compact ~10-minute Day-1 Bambu Lab P2S calibration coupon.

    Features included on a chamfered ``78 x 46 x 4.5 mm`` base plate (resting at ``Z = 0``):
    - Nominal accuracy through-holes: ``Ø 4.0 / 6.0 / 8.0 mm``.
    - Clearance step sockets for the ``Ø 6.0 mm`` gauge pin: per-side clearances
      ``0.10 / 0.15 / 0.20 / 0.25 / 0.30 mm`` (bore diameters ``6.20 .. 6.60 mm``).
    - Standing thin-wall calibration ribs: ``0.8 / 1.2 / 1.6 mm`` thick × ``10.0 mm`` long
      × ``4.5 mm`` tall.
    - Clean debossed nominal index markings on the top face (depth ``0.35 mm``,
      sized to avoid fragile sub-0.45 mm slivers).
    - Optional matching ``Ø 6.0 mm`` flanged gauge pin positioned cleanly next to the plate.
    """
    mat_id = normalize_material_id(material)
    plate_x = 78.0
    plate_y = 46.0
    plate_z = 4.5

    nominal_x_positions = (-26.0, -12.0, 4.0)
    nominal_y = 13.5

    clearance_x_positions = (-28.0, -14.0, 0.0, 14.0, 28.0)
    clearance_y = -9.5

    wall_x_positions = (18.0, 24.0, 30.5)
    wall_y_center = 13.5
    wall_len = 10.0
    wall_height = 4.5

    with bd.BuildPart() as bp:
        # Rounded base plate resting flat on Z = 0
        with bd.BuildSketch(bd.Plane.XY):
            bd.RectangleRounded(plate_x, plate_y, radius=2.5)
        bd.extrude(amount=plate_z)

        # Row 1: nominal 4 / 6 / 8 mm precision through-holes
        for x_pos, dia in zip(nominal_x_positions, P2S_NOMINAL_HOLES_MM, strict=True):
            with bd.Locations((x_pos, nominal_y, plate_z)):
                bd.Hole(radius=dia / 2.0, depth=plate_z)

        # Row 2: clearance step sockets for Ø 6.0 mm gauge pin (0.10 .. 0.30 mm per side)
        for x_pos, clearance in zip(clearance_x_positions, P2S_CLEARANCE_STEPS_MM, strict=True):
            socket_dia = P2S_GAUGE_PIN_DIAMETER_MM + 2.0 * clearance
            with bd.Locations((x_pos, clearance_y, plate_z)):
                bd.Hole(radius=socket_dia / 2.0, depth=plate_z)

        # Row 3: standing thin-wall calibration ribs (0.8 / 1.2 / 1.6 mm)
        for x_pos, thickness in zip(wall_x_positions, P2S_WALL_STEPS_MM, strict=True):
            with bd.Locations((x_pos, wall_y_center, plate_z)):
                bd.Box(
                    thickness,
                    wall_len,
                    wall_height,
                    align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                )

        # Debossed nominal step indicators (open-geometry slots & crisp material tag)
        # Uses wide bar notches next to each clearance socket (1..5 notches) + bold debossed
        # label so no tiny closed letter counters trigger sub-0.45 mm wall warnings.
        if engrave_labels:
            deboss_depth = 0.35
            # Tactile 1..5 index bars below each clearance hole (1.0 mm wide, 2.0 mm pitch)
            for idx, x_pos in enumerate(clearance_x_positions, start=1):
                bar_pitch = 1.8
                start_x = x_pos - 0.5 * (idx - 1) * bar_pitch
                for k in range(idx):
                    bx = start_x + k * bar_pitch
                    with bd.Locations((bx, -18.5, plate_z - deboss_depth)):
                        bd.Box(
                            0.85,
                            2.4,
                            deboss_depth + 0.2,
                            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                            mode=bd.Mode.SUBTRACT,
                        )

            # Bold stencil-safe tag in the central solid band (Y = +1.5 mm, Z = plate_z)
            tag_text = "P2S CF" if mat_id == str(MaterialId.PETG_CF) else "P2S PLA"
            with (
                bd.BuildSketch(bd.Plane.XY.offset(plate_z)),
                bd.Locations((-11.0, 1.5)),
            ):
                bd.Text(
                    tag_text,
                    font_size=6.0,
                    font_style=bd.FontStyle.BOLD,
                    align=(bd.Align.CENTER, bd.Align.CENTER),
                )
            bd.extrude(amount=-deboss_depth, mode=bd.Mode.SUBTRACT)

    plate = bp.part
    assert plate is not None
    plate = apply_bottom_chamfer(plate, chamfer_mm=0.4)
    plate.label = f"p2s_coupon_plate_{mat_id}"

    if not include_pin:
        return plate

    # Build matching Ø 6.0 mm flanged gauge pin cleanly beside the plate
    pin_x = plate_x / 2.0 + 10.0  # 39 + 10 = 49 mm (4 mm gap from plate edge to 12 mm base)
    base_r = 6.0
    base_h = 4.0
    pin_r = P2S_GAUGE_PIN_DIAMETER_MM / 2.0
    pin_h = 10.0

    with bd.BuildPart() as bp_pin:
        with bd.Locations((pin_x, 0.0, 0.0)):
            bd.Cylinder(
                radius=base_r,
                height=base_h,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
        with bd.Locations((pin_x, 0.0, base_h)):
            bd.Cylinder(
                radius=pin_r,
                height=pin_h,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
        top_edge = bp_pin.edges().filter_by(lambda e: abs(e.center().Z - (base_h + pin_h)) < 0.05)
        if top_edge:
            bd.chamfer(top_edge, length=0.5)

    pin = bp_pin.part
    assert pin is not None
    pin = apply_bottom_chamfer(pin, chamfer_mm=0.4)
    pin.label = "p2s_gauge_pin_6mm"

    return bd.Compound(children=[plate, pin], label=f"p2s_calibration_coupon_{mat_id}")


def build_fit_test_coupon(
    part: bd.Shape,
    crop_bbox_mm: tuple[float, float, float, float, float, float],
    *,
    pad_mm: float = 0.0,
    seat_on_bed: bool = True,
    center_xy: bool = True,
) -> bd.Part | bd.Compound:
    """Extract a compact 10-minute Risk-First fit-test coupon from a larger CAD part.

    Intersects ``part`` with the axis-aligned bounding box
    ``(xmin, ymin, zmin, xmax, ymax, zmax)`` (optionally expanded by ``pad_mm``),
    then optionally seats the cropped fragment flat at ``Z_min = 0.0`` and centers
    it in XY for immediate P2S test printing.
    """
    xmin, ymin, zmin, xmax, ymax, zmax = crop_bbox_mm
    if not (xmin < xmax and ymin < ymax and zmin < zmax):
        raise ValueError(
            f"Invalid crop_bbox_mm {crop_bbox_mm!r}: expected xmin<xmax, ymin<ymax, zmin<zmax"
        )
    if pad_mm < 0:
        raise ValueError(f"pad_mm must be >= 0, got {pad_mm}")

    x0, x1 = xmin - pad_mm, xmax + pad_mm
    y0, y1 = ymin - pad_mm, ymax + pad_mm
    z0, z1 = zmin - pad_mm, zmax + pad_mm

    crop_box = bd.Pos((x0 + x1) / 2.0, (y0 + y1) / 2.0, z0) * bd.Box(
        x1 - x0,
        y1 - y0,
        z1 - z0,
        align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
    )

    cropped = part.intersect(crop_box)
    solids = list(cropped.solids()) if cropped is not None else []
    total_volume = sum(float(s.volume) for s in solids)
    if not solids or total_volume <= 1e-6:
        raise ValueError(
            f"Fit-test crop box {crop_bbox_mm!r} does not intersect part geometry"
        )

    combined: bd.Shape = (
        bd.Part(solids[0].wrapped) if len(solids) == 1 else bd.Compound(children=solids)
    )
    bb = combined.bounding_box()
    dx = -0.5 * (bb.min.X + bb.max.X) if center_xy else 0.0
    dy = -0.5 * (bb.min.Y + bb.max.Y) if center_xy else 0.0
    dz = -bb.min.Z if seat_on_bed else 0.0

    if abs(dx) > 1e-9 or abs(dy) > 1e-9 or abs(dz) > 1e-9:
        combined = bd.Pos(dx, dy, dz) * combined

    if len(solids) == 1:
        result = bd.Part(combined.solids()[0].wrapped)
        result.label = "fit_test_coupon"
        return result

    comp = bd.Compound(children=list(combined.solids()), label="fit_test_coupon")
    return comp


__all__ = [
    "P2S_CLEARANCE_STEPS_MM",
    "P2S_GAUGE_PIN_DIAMETER_MM",
    "P2S_NOMINAL_HOLES_MM",
    "P2S_WALL_STEPS_MM",
    "build_fit_test_coupon",
    "build_p2s_calibration_coupon",
]
