"""CNC Kitchen / Ruthex M2-M5 heat-set brass insert bosses and pocket cutters.

Enforces minimum radial wall thickness around heat-set bosses (preventing hoop-stress
cracking, especially in stiff PETG-CF) and includes a 45-degree self-centering top
lead-in chamfer (default ``0.4 mm``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import build123d as bd

from harness.cad_lib.profiles import normalize_material_id
from harness.contracts import MaterialId

InsertSize = Literal["M2", "M3", "M4", "M5"]


@dataclass(frozen=True)
class HeatSetInsertSpec:
    """Calibrated CNC Kitchen / Ruthex brass heat-set insert dimensions (mm)."""

    size: InsertSize
    nominal_od_mm: float
    hole_diameter_mm: float
    insert_length_mm: float
    min_hole_depth_mm: float
    min_radial_wall_mm: float
    lead_in_chamfer_mm: float = 0.4


_INSERT_TABLE: dict[InsertSize, tuple[float, float, float, float, float, float, float]] = {
    # size: (nominal_od, pla_hole, petg_cf_hole, insert_len, min_depth, pla_wall, petg_cf_wall)
    "M2": (3.2, 3.38, 3.42, 4.0, 4.6, 1.5, 1.6),
    "M3": (4.0, 4.22, 4.28, 5.7, 6.3, 1.8, 2.0),
    "M4": (5.6, 5.82, 5.88, 8.1, 8.7, 2.0, 2.2),
    "M5": (6.4, 6.62, 6.68, 9.5, 10.2, 2.2, 2.4),
}


def get_insert_spec(
    size: InsertSize,
    material: str | MaterialId = MaterialId.PLA_BASIC,
) -> HeatSetInsertSpec:
    """Return calibrated CNC Kitchen heat-set insert dimensions for ``size`` and ``material``."""
    key = size.upper()
    if key not in _INSERT_TABLE:
        raise ValueError(
            f"Unsupported insert size {size!r}; expected one of {sorted(_INSERT_TABLE)}"
        )
    typed_key: InsertSize = key
    nom_od, pla_hole, cf_hole, ins_len, min_depth, pla_wall, cf_wall = _INSERT_TABLE[typed_key]
    mat_id = normalize_material_id(material)
    is_cf = mat_id == str(MaterialId.PETG_CF)
    return HeatSetInsertSpec(
        size=typed_key,
        nominal_od_mm=nom_od,
        hole_diameter_mm=cf_hole if is_cf else pla_hole,
        insert_length_mm=ins_len,
        min_hole_depth_mm=min_depth,
        min_radial_wall_mm=cf_wall if is_cf else pla_wall,
        lead_in_chamfer_mm=0.4,
    )


def heat_set_insert_pocket(
    size: InsertSize = "M3",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    depth_mm: float | None = None,
    lead_in_chamfer_mm: float = 0.4,
    overshoot_mm: float = 0.5,
) -> bd.Part:
    """Build a subtractive heat-set insert bore cutter with mouth at ``Z = 0.0``.

    Includes a ``lead_in_chamfer_mm`` (default ``0.4 mm``) 45-degree top entry cone
    so the brass insert self-centers cleanly during soldering-iron installation.
    """
    spec = get_insert_spec(size, material)
    bore_depth = spec.min_hole_depth_mm if depth_mm is None else depth_mm
    if bore_depth < spec.insert_length_mm:
        raise ValueError(
            f"Insert pocket depth {bore_depth:.2f} mm is shallower than {spec.size} "
            f"insert length {spec.insert_length_mm:.2f} mm"
        )

    bore_r = spec.hole_diameter_mm / 2.0
    chamfer = max(0.0, min(lead_in_chamfer_mm, bore_r * 0.6, bore_depth * 0.25))
    top_z = max(0.0, overshoot_mm)

    pts: list[tuple[float, float]] = [
        (0.0, -bore_depth),
        (bore_r, -bore_depth),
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


def heat_set_insert_boss(
    size: InsertSize = "M3",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    outer_diameter_mm: float | None = None,
    height_mm: float | None = None,
    bottom_floor_mm: float = 2.0,
    lead_in_chamfer_mm: float = 0.4,
) -> bd.Part:
    """Build a solid cylindrical boss with validated radial wall thickness and insert bore.

    Raises ``ValueError`` if ``outer_diameter_mm`` yields less than the required
    minimum radial wall thickness around the heat-set insert.
    """
    spec = get_insert_spec(size, material)
    min_od = spec.hole_diameter_mm + 2.0 * spec.min_radial_wall_mm
    od = min_od if outer_diameter_mm is None else outer_diameter_mm
    radial_wall = (od - spec.hole_diameter_mm) / 2.0
    if radial_wall + 1e-6 < spec.min_radial_wall_mm:
        raise ValueError(
            f"{spec.size} heat-set boss radial wall {radial_wall:.2f} mm is below minimum "
            f"{spec.min_radial_wall_mm:.2f} mm for {normalize_material_id(material)} "
            f"(outer_diameter_mm must be >= {min_od:.2f} mm)"
        )

    min_height = spec.min_hole_depth_mm + max(0.0, bottom_floor_mm)
    total_height = min_height if height_mm is None else height_mm
    if total_height < spec.min_hole_depth_mm:
        raise ValueError(
            f"Boss height {total_height:.2f} mm is shorter than required pocket depth "
            f"{spec.min_hole_depth_mm:.2f} mm"
        )

    cutter = heat_set_insert_pocket(
        size,
        material,
        depth_mm=spec.min_hole_depth_mm,
        lead_in_chamfer_mm=lead_in_chamfer_mm,
        overshoot_mm=0.5,
    )

    with bd.BuildPart() as bp:
        bd.Cylinder(
            radius=od / 2.0,
            height=total_height,
            align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
        )
        bd.insert(bd.Pos(0.0, 0.0, total_height) * cutter, mode=bd.Mode.SUBTRACT)

    part = bp.part
    assert part is not None
    return part


__all__ = [
    "HeatSetInsertSpec",
    "InsertSize",
    "get_insert_spec",
    "heat_set_insert_boss",
    "heat_set_insert_pocket",
]
