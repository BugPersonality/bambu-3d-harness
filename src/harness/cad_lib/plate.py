"""2D build-plate packing and Bambu Lab P2S Print-by-Object clearance validation.

Uses verified Bambu Lab P2S hardware constants (``extruder_clearance_radius_mm = 72.0``,
``height_to_rod_mm = 32.5``, ``dist_to_rod_mm = 36.5``, front-left cutter exclusion zone
``[-128, -110] × [-128, -100] mm`` in canonical centered plate coordinates).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
from shapely.geometry import box as shapely_box

from harness.config import (
    BUILD_VOLUME_X_MM,
    BUILD_VOLUME_Y_MM,
    CUTTER_EXCLUSION_X_MM,
    CUTTER_EXCLUSION_Y_MM,
    SAFE_AMS_ENVELOPE_X_MM,
    SAFE_AMS_ENVELOPE_Y_MM,
)
from harness.mesh.threemf import ThreeMFObjectSpec, ThreeMFPartSpec

DEFAULT_EXTRUDER_CLEARANCE_RADIUS_MM: Final[float] = 72.0
DEFAULT_EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM: Final[float] = 32.5
DEFAULT_EXTRUDER_CLEARANCE_DIST_TO_ROD_MM: Final[float] = 36.5
DEFAULT_EXTRUDER_CLEARANCE_HEIGHT_TO_LID_MM: Final[float] = 256.0


@dataclass(frozen=True)
class PlatePartInput:
    """Lightweight part footprint descriptor for plate packing and PbO validation."""

    name: str
    size_xy_mm: tuple[float, float]
    height_mm: float = 10.0
    center_xy_mm: tuple[float, float] = (0.0, 0.0)
    color_key: str | None = None
    group_id: str | None = None


@dataclass(frozen=True)
class PlacedPart:
    """Single placed part returned by :func:`pack_plate_2d`."""

    name: str
    index: int
    center_xy_mm: tuple[float, float]
    size_xy_mm: tuple[float, float]
    height_mm: float
    rotated_90: bool
    translation_xy_mm: tuple[float, float]
    group_id: str | None = None
    color_key: str | None = None

    @property
    def bbox_xy_mm(self) -> tuple[float, float, float, float]:
        """Return ``(min_x, min_y, max_x, max_y)`` in mm."""
        hx = 0.5 * self.size_xy_mm[0]
        hy = 0.5 * self.size_xy_mm[1]
        cx, cy = self.center_xy_mm
        return (cx - hx, cy - hy, cx + hx, cy + hy)


@dataclass(frozen=True)
class PrintByObjectCollision:
    """Pairwise toolhead or gantry-rod collision detected in Print-by-Object validation."""

    object_a: str
    object_b: str
    actual_gap_mm: float
    required_clearance_mm: float
    reason: str


@dataclass(frozen=True)
class PrintByObjectCheckResult:
    """Result of :func:`validate_print_by_object_clearance` against P2S clearances."""

    ok: bool
    collisions: list[PrintByObjectCollision] = field(default_factory=list)
    min_pairwise_gap_mm: float | None = None
    exceeds_height_to_rod: list[str] = field(default_factory=list)
    outside_plate: list[str] = field(default_factory=list)
    intersects_cutter_zone: list[str] = field(default_factory=list)
    recommended_print_order: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _ExtractedFootprint:
    name: str
    index: int
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    height_mm: float
    color_key: str | None = None
    group_id: str | None = None

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def depth(self) -> float:
        return self.max_y - self.min_y

    @property
    def center_xy(self) -> tuple[float, float]:
        return (0.5 * (self.min_x + self.max_x), 0.5 * (self.min_y + self.max_y))


def _mesh_bounds_xyz(mesh: Any) -> tuple[float, float, float, float, float, float]:
    mod = getattr(type(mesh), "__module__", "")
    cls_name = type(mesh).__name__
    if mod.startswith("manifold3d") and cls_name == "Manifold":
        bb = mesh.bounding_box()  # (min_x, min_y, min_z, max_x, max_y, max_z)
        return (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]), float(bb[4]), float(bb[5]))
    if hasattr(mesh, "vertices"):
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        bmin = verts.min(axis=0)
        bmax = verts.max(axis=0)
        return (
            float(bmin[0]),
            float(bmin[1]),
            float(bmin[2]),
            float(bmax[0]),
            float(bmax[1]),
            float(bmax[2]),
        )
    if hasattr(mesh, "bounding_box"):
        bb = mesh.bounding_box()
        return (
            float(bb.min.X),
            float(bb.min.Y),
            float(bb.min.Z),
            float(bb.max.X),
            float(bb.max.Y),
            float(bb.max.Z),
        )
    raise TypeError(f"Unsupported geometry type for plate footprint extraction: {type(mesh)!r}")


def _extract_footprint(item: Any, index: int) -> _ExtractedFootprint:
    if isinstance(item, PlacedPart):
        min_x, min_y, max_x, max_y = item.bbox_xy_mm
        return _ExtractedFootprint(
            name=item.name,
            index=index,
            min_x=min_x,
            min_y=min_y,
            max_x=max_x,
            max_y=max_y,
            height_mm=float(item.height_mm),
            color_key=item.color_key,
            group_id=item.group_id,
        )
    if isinstance(item, PlatePartInput):
        w, d = float(item.size_xy_mm[0]), float(item.size_xy_mm[1])
        cx, cy = float(item.center_xy_mm[0]), float(item.center_xy_mm[1])
        return _ExtractedFootprint(
            name=item.name,
            index=index,
            min_x=cx - 0.5 * w,
            min_y=cy - 0.5 * d,
            max_x=cx + 0.5 * w,
            max_y=cy + 0.5 * d,
            height_mm=float(item.height_mm),
            color_key=item.color_key,
            group_id=item.group_id,
        )
    if isinstance(item, ThreeMFObjectSpec):
        tx, ty, tz = item.transform_mm
        bmins_x, bmins_y, bmins_z = [], [], []
        bmaxs_x, bmaxs_y, bmaxs_z = [], [], []
        for part in item.parts:
            x0, y0, z0, x1, y1, z1 = _mesh_bounds_xyz(part.mesh)
            bmins_x.append(x0 + tx)
            bmins_y.append(y0 + ty)
            bmins_z.append(z0 + tz)
            bmaxs_x.append(x1 + tx)
            bmaxs_y.append(y1 + ty)
            bmaxs_z.append(z1 + tz)
        color_key = item.parts[0].color_hex or f"slot_{item.parts[0].extruder}"
        return _ExtractedFootprint(
            name=item.name,
            index=index,
            min_x=min(bmins_x),
            min_y=min(bmins_y),
            max_x=max(bmaxs_x),
            max_y=max(bmaxs_y),
            height_mm=max(bmaxs_z) - min(bmins_z),
            color_key=color_key,
        )
    if isinstance(item, ThreeMFPartSpec):
        x0, y0, z0, x1, y1, z1 = _mesh_bounds_xyz(item.mesh)
        return _ExtractedFootprint(
            name=item.name,
            index=index,
            min_x=x0,
            min_y=y0,
            max_x=x1,
            max_y=y1,
            height_mm=z1 - z0,
            color_key=item.color_hex or f"slot_{item.extruder}",
        )
    if isinstance(item, Mapping):
        name = str(item.get("name") or f"part_{index}")
        h = float(item.get("height_mm", 10.0))
        map_color_key: str | None = (
            str(item["color_key"]) if item.get("color_key") is not None else None
        )
        group_id: str | None = (
            str(item["group_id"]) if item.get("group_id") is not None else None
        )
        if "bbox_xy_mm" in item:
            x0, y0, x1, y1 = (float(v) for v in item["bbox_xy_mm"])
        else:
            sx, sy = (float(v) for v in item["size_xy_mm"])
            cx, cy = (float(v) for v in item.get("center_xy_mm", (0.0, 0.0)))
            x0, y0, x1, y1 = cx - 0.5 * sx, cy - 0.5 * sy, cx + 0.5 * sx, cy + 0.5 * sy
        return _ExtractedFootprint(
            name=name,
            index=index,
            min_x=x0,
            min_y=y0,
            max_x=x1,
            max_y=y1,
            height_mm=h,
            color_key=map_color_key,
            group_id=group_id,
        )
    if isinstance(item, tuple) and len(item) in (3, 4):
        if len(item) == 4:
            name, w, d, h = str(item[0]), float(item[1]), float(item[2]), float(item[3])
        else:
            name, w, d, h = f"part_{index}", float(item[0]), float(item[1]), float(item[2])
        return _ExtractedFootprint(
            name=name,
            index=index,
            min_x=-0.5 * w,
            min_y=-0.5 * d,
            max_x=0.5 * w,
            max_y=0.5 * d,
            height_mm=h,
        )

    # build123d Shape, trimesh.Trimesh, or manifold3d.Manifold
    x0, y0, z0, x1, y1, z1 = _mesh_bounds_xyz(item)
    raw_label = getattr(item, "label", None)
    name = str(raw_label).strip() if raw_label else f"part_{index}"
    return _ExtractedFootprint(
        name=name,
        index=index,
        min_x=x0,
        min_y=y0,
        max_x=x1,
        max_y=y1,
        height_mm=max(0.0, z1 - z0),
    )


def _cutter_zone_box(
    build_volume_xy: tuple[float, float],
    cutter_zone_xy: tuple[float, float],
    centered_plate: bool,
) -> tuple[float, float, float, float]:
    bx, by = float(build_volume_xy[0]), float(build_volume_xy[1])
    cx, cy = float(cutter_zone_xy[0]), float(cutter_zone_xy[1])
    if centered_plate:
        return (-0.5 * bx, -0.5 * by, -0.5 * bx + cx, -0.5 * by + cy)
    return (0.0, 0.0, cx, cy)


def _rect_intersects(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    tol: float = 1e-6,
) -> bool:
    return (
        a[0] < b[2] - tol
        and a[2] > b[0] + tol
        and a[1] < b[3] - tol
        and a[3] > b[1] + tol
    )


def validate_print_by_object_clearance(
    objects: Sequence[Any],
    *,
    build_volume_xy: tuple[float, float] = (BUILD_VOLUME_X_MM, BUILD_VOLUME_Y_MM),
    cutter_zone_xy: tuple[float, float] = (CUTTER_EXCLUSION_X_MM, CUTTER_EXCLUSION_Y_MM),
    extruder_clearance_radius_mm: float = DEFAULT_EXTRUDER_CLEARANCE_RADIUS_MM,
    height_to_rod_mm: float = DEFAULT_EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM,
    dist_to_rod_mm: float = DEFAULT_EXTRUDER_CLEARANCE_DIST_TO_ROD_MM,
    height_to_lid_mm: float = DEFAULT_EXTRUDER_CLEARANCE_HEIGHT_TO_LID_MM,
    centered_plate: bool = True,
) -> PrintByObjectCheckResult:
    """Validate Print-by-Object spacing against real Bambu Lab P2S toolhead & gantry clearances.

    Checks:
    - Canonical centered plate bounds ``[-bx/2, +bx/2] × [-by/2, +by/2]`` (or ``[0, bx]``).
    - Front-left cutter exclusion zone ``[-128, -110] × [-128, -100]``.
    - Pairwise 2D toolhead XY clearance ``>= extruder_clearance_radius_mm`` (default ``72.0 mm``).
    - Gantry-rod height/Y collision rule: whenever two objects BOTH exceed ``height_to_rod_mm``
      (``32.5 mm``), they must have Y-axis separation ``>= dist_to_rod_mm`` (``36.5 mm``) so
      the X-gantry rod never strikes the first tall object while printing the second.
    """
    if extruder_clearance_radius_mm <= 0.0:
        raise ValueError("extruder_clearance_radius_mm must be positive")
    if height_to_rod_mm <= 0.0 or dist_to_rod_mm <= 0.0:
        raise ValueError("height_to_rod_mm and dist_to_rod_mm must be positive")

    fps = [_extract_footprint(obj, i) for i, obj in enumerate(objects)]
    if not fps:
        return PrintByObjectCheckResult(ok=True)

    bx, by = float(build_volume_xy[0]), float(build_volume_xy[1])
    if centered_plate:
        plate_min_x, plate_max_x = -0.5 * bx, 0.5 * bx
        plate_min_y, plate_max_y = -0.5 * by, 0.5 * by
    else:
        plate_min_x, plate_max_x = 0.0, bx
        plate_min_y, plate_max_y = 0.0, by

    cutter_rect = _cutter_zone_box(build_volume_xy, cutter_zone_xy, centered_plate)

    outside_plate: list[str] = []
    intersects_cutter: list[str] = []
    exceeds_rod: list[str] = []
    warnings: list[str] = []
    collisions: list[PrintByObjectCollision] = []

    polys = []
    for fp in fps:
        polys.append(shapely_box(fp.min_x, fp.min_y, fp.max_x, fp.max_y))
        if (
            fp.min_x < plate_min_x - 0.1
            or fp.max_x > plate_max_x + 0.1
            or fp.min_y < plate_min_y - 0.1
            or fp.max_y > plate_max_y + 0.1
        ):
            outside_plate.append(fp.name)
        if _rect_intersects((fp.min_x, fp.min_y, fp.max_x, fp.max_y), cutter_rect):
            intersects_cutter.append(fp.name)
        if fp.height_mm > height_to_rod_mm + 1e-6:
            exceeds_rod.append(fp.name)
        if fp.height_mm > height_to_lid_mm + 1e-6:
            warnings.append(
                f"Object {fp.name!r} height {fp.height_mm:.1f} mm exceeds "
                f"height_to_lid_mm={height_to_lid_mm:.1f} mm."
            )

    min_gap: float | None = None
    n = len(fps)
    for i in range(n):
        for j in range(i + 1, n):
            fa, fb = fps[i], fps[j]
            gap = float(polys[i].distance(polys[j]))
            if min_gap is None or gap < min_gap:
                min_gap = gap

            if gap < extruder_clearance_radius_mm - 1e-6:
                collisions.append(
                    PrintByObjectCollision(
                        object_a=fa.name,
                        object_b=fb.name,
                        actual_gap_mm=round(gap, 3),
                        required_clearance_mm=extruder_clearance_radius_mm,
                        reason=(
                            f"2D gap {gap:.1f} mm < P2S extruder clearance radius "
                            f"{extruder_clearance_radius_mm:.1f} mm (Bambu Studio rc=193)."
                        ),
                    )
                )

            # Gantry-rod rule: if both objects exceed height_to_rod_mm, the X-gantry
            # sweeps across Y when moving to the second tall object.
            if min(fa.height_mm, fb.height_mm) > height_to_rod_mm + 1e-6:
                y_gap = max(0.0, max(fa.min_y - fb.max_y, fb.min_y - fa.max_y))
                if y_gap < dist_to_rod_mm - 1e-6:
                    collisions.append(
                        PrintByObjectCollision(
                            object_a=fa.name,
                            object_b=fb.name,
                            actual_gap_mm=round(y_gap, 3),
                            required_clearance_mm=dist_to_rod_mm,
                            reason=(
                                f"Both objects exceed height_to_rod_mm={height_to_rod_mm:.1f} mm "
                                f"({fa.height_mm:.1f} & {fb.height_mm:.1f} mm) with Y separation "
                                f"{y_gap:.1f} mm < dist_to_rod_mm={dist_to_rod_mm:.1f} mm."
                            ),
                        )
                    )

    if len(exceeds_rod) == 1 and n > 1:
        warnings.append(
            f"Object {exceeds_rod[0]!r} exceeds height_to_rod_mm={height_to_rod_mm:.1f} mm; "
            "it MUST be printed last in Print-by-Object sequence."
        )
    elif len(exceeds_rod) > 1:
        warnings.append(
            f"Multiple objects ({', '.join(exceeds_rod)}) exceed "
            f"height_to_rod_mm={height_to_rod_mm:.1f} mm; order front-to-back along Y."
        )

    # Recommended order: shortest first (then front-to-back Y for ties)
    ordered = sorted(fps, key=lambda f: (f.height_mm, f.min_y, f.min_x))
    recommended_order = [f.name for f in ordered]

    exceeds_lid = any(f.height_mm > height_to_lid_mm + 1e-6 for f in fps)
    ok = (
        not collisions
        and not outside_plate
        and not intersects_cutter
        and not exceeds_lid
    )
    return PrintByObjectCheckResult(
        ok=ok,
        collisions=collisions,
        min_pairwise_gap_mm=round(min_gap, 3) if min_gap is not None else None,
        exceeds_height_to_rod=exceeds_rod,
        outside_plate=outside_plate,
        intersects_cutter_zone=intersects_cutter,
        recommended_print_order=recommended_order,
        warnings=warnings,
    )


def _pack_rectangles_maxrects(
    rects: Sequence[tuple[int, float, float]],
    bin_w: float,
    bin_h: float,
    margin_mm: float,
    *,
    allow_rotation: bool = True,
    blocked_rects: Sequence[tuple[float, float, float, float]] = (),
) -> list[tuple[int, float, float, float, float, bool]] | None:
    """Deterministic MaxRects Best-Short-Side-Fit 2D packer in ``[0, bin_w] × [0, bin_h]``.

    Input ``rects`` are ``(item_id, width, height)``; returns placed tuples
    ``(item_id, x, y, placed_w, placed_h, rotated_90)`` or ``None`` if infeasible.
    """
    free_rects: list[tuple[float, float, float, float]] = [(0.0, 0.0, bin_w, bin_h)]

    def _prune_free(free_list: list[tuple[float, float, float, float]]) -> list[
        tuple[float, float, float, float]
    ]:
        pruned: list[tuple[float, float, float, float]] = []
        for idx_a, ra in enumerate(free_list):
            if ra[2] - ra[0] <= 1e-6 or ra[3] - ra[1] <= 1e-6:
                continue
            contained = False
            for idx_b, rb in enumerate(free_list):
                if idx_a == idx_b:
                    continue
                if (
                    ra[0] >= rb[0] - 1e-6
                    and ra[1] >= rb[1] - 1e-6
                    and ra[2] <= rb[2] + 1e-6
                    and ra[3] <= rb[3] + 1e-6
                ):
                    if (
                        abs(ra[0] - rb[0]) <= 1e-6
                        and abs(ra[1] - rb[1]) <= 1e-6
                        and abs(ra[2] - rb[2]) <= 1e-6
                        and abs(ra[3] - rb[3]) <= 1e-6
                        and idx_a < idx_b
                    ):
                        continue
                    contained = True
                    break
            if not contained:
                pruned.append(ra)
        return pruned

    def _split_around(
        free_list: list[tuple[float, float, float, float]],
        occ: tuple[float, float, float, float],
    ) -> list[tuple[float, float, float, float]]:
        ox0, oy0, ox1, oy1 = occ
        next_free: list[tuple[float, float, float, float]] = []
        for fx0, fy0, fx1, fy1 in free_list:
            if not _rect_intersects((fx0, fy0, fx1, fy1), occ):
                next_free.append((fx0, fy0, fx1, fy1))
                continue
            if ox0 > fx0 + 1e-6:
                next_free.append((fx0, fy0, ox0, fy1))
            if ox1 < fx1 - 1e-6:
                next_free.append((ox1, fy0, fx1, fy1))
            if oy0 > fy0 + 1e-6:
                next_free.append((fx0, fy0, fx1, oy0))
            if oy1 < fy1 - 1e-6:
                next_free.append((fx0, oy1, fx1, fy1))
        return _prune_free(next_free)

    for b in blocked_rects:
        free_rects = _split_around(free_rects, b)

    # Sort largest side / area first for tight deterministic packing
    sorted_items = sorted(rects, key=lambda r: (-max(r[1], r[2]), -(r[1] * r[2]), r[0]))
    placed: list[tuple[int, float, float, float, float, bool]] = []

    for item_id, w, h in sorted_items:
        best_score: tuple[float, float, float, float] | None = None
        best_choice: tuple[float, float, float, float, bool] | None = None

        orientations = [(w, h, False)]
        if allow_rotation and abs(w - h) > 1e-6:
            orientations.append((h, w, True))

        for fx0, fy0, fx1, fy1 in free_rects:
            fw = fx1 - fx0
            fh = fy1 - fy0
            for ow, oh, rot in orientations:
                if ow <= fw + 1e-6 and oh <= fh + 1e-6:
                    leftover_x = fw - ow
                    leftover_y = fh - oh
                    short_side = min(leftover_x, leftover_y)
                    long_side = max(leftover_x, leftover_y)
                    score = (short_side, long_side, fy0, fx0)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_choice = (fx0, fy0, ow, oh, rot)

        if best_choice is None:
            return None

        px, py, pw, ph, rot = best_choice
        placed.append((item_id, px, py, pw, ph, rot))
        # Expand occupied footprint by margin_mm so adjacent rectangles keep exact gap
        occ_rect = (
            max(0.0, px - margin_mm),
            max(0.0, py - margin_mm),
            min(bin_w, px + pw + margin_mm),
            min(bin_h, py + ph + margin_mm),
        )
        free_rects = _split_around(free_rects, occ_rect)

    return placed


def pack_plate_2d(
    parts: Sequence[Any],
    *,
    margin_mm: float = 6.0,
    mode: Literal["by_layer", "by_object"] = "by_layer",
    plate_size_xy: tuple[float, float] = (SAFE_AMS_ENVELOPE_X_MM, SAFE_AMS_ENVELOPE_Y_MM),
    build_volume_xy: tuple[float, float] = (BUILD_VOLUME_X_MM, BUILD_VOLUME_Y_MM),
    cutter_zone_xy: tuple[float, float] = (CUTTER_EXCLUSION_X_MM, CUTTER_EXCLUSION_Y_MM),
    extruder_clearance_radius_mm: float = DEFAULT_EXTRUDER_CLEARANCE_RADIUS_MM,
    avoid_cutter_zone: bool = True,
    center_xy: bool = True,
    allow_rotation: bool = True,
) -> list[PlacedPart]:
    """Deterministically pack 2D part footprints onto a Bambu Lab P2S build plate.

    - Respects ``plate_size_xy`` (default ``245×245 mm`` safe AMS envelope) clamped to
      ``build_volume_xy`` (``256×256 mm``).
    - Centers the resulting layout on ``(0, 0)`` when ``center_xy=True``.
    - Keeps every part clear of the front-left cutter exclusion zone
      ``[-128, -110] × [-128, -100]`` when ``avoid_cutter_zone=True``.
    - In ``mode="by_object"``, groups same-color accessories tightly (``margin_mm``) while
      enforcing real P2S ``extruder_clearance_radius_mm`` (``72.0 mm``) between distinct groups.
    """
    if margin_mm < 0.0:
        raise ValueError(f"margin_mm must be >= 0, got {margin_mm}")
    if mode not in {"by_layer", "by_object"}:
        raise ValueError(f"mode must be 'by_layer' or 'by_object', got {mode!r}")

    fps = [_extract_footprint(p, i) for i, p in enumerate(parts)]
    if not fps:
        return []

    bx, by = float(build_volume_xy[0]), float(build_volume_xy[1])
    px = min(float(plate_size_xy[0]), bx)
    py = min(float(plate_size_xy[1]), by)
    if px <= 0.0 or py <= 0.0:
        raise ValueError("plate_size_xy and build_volume_xy must be positive")

    cutter_rect = _cutter_zone_box((bx, by), cutter_zone_xy, centered_plate=True)

    # Helper to finalize raw [0..bin] coordinates into centered plate coordinates avoiding cutter
    def _finalize_positions(
        raw_boxes: list[tuple[_ExtractedFootprint, float, float, float, float, bool, str | None]],
    ) -> list[PlacedPart]:
        min_x = min(b[1] for b in raw_boxes)
        min_y = min(b[2] for b in raw_boxes)
        max_x = max(b[1] + b[3] for b in raw_boxes)
        max_y = max(b[2] + b[4] for b in raw_boxes)

        if center_xy:
            shift_x = -0.5 * (min_x + max_x)
            shift_y = -0.5 * (min_y + max_y)
        else:
            shift_x = -0.5 * px
            shift_y = -0.5 * py

        shifted = [
            (fp, x + shift_x, y + shift_y, w, h, rot, gid)
            for fp, x, y, w, h, rot, gid in raw_boxes
        ]

        # If any part overlaps the front-left cutter zone, nudge positively inside bounds
        if avoid_cutter_zone:
            hits_cutter = any(
                _rect_intersects((x, y, x + w, y + h), cutter_rect)
                for _, x, y, w, h, _, _ in shifted
            )
            if hits_cutter:
                max_x_s = max(x + w for _, x, _, w, _, _, _ in shifted)
                max_y_s = max(y + h for _, _, y, _, h, _, _ in shifted)
                room_x = 0.5 * px - max_x_s
                room_y = 0.5 * py - max_y_s
                need_x = max(
                    (
                        cutter_rect[2] - x + 0.5
                        for _, x, y, w, h, _, _ in shifted
                        if _rect_intersects((x, y, x + w, y + h), cutter_rect)
                    ),
                    default=0.0,
                )
                need_y = max(
                    (
                        cutter_rect[3] - y + 0.5
                        for _, x, y, w, h, _, _ in shifted
                        if _rect_intersects((x, y, x + w, y + h), cutter_rect)
                    ),
                    default=0.0,
                )
                # Pick smallest legal positive shift in X or Y that clears cutter zone
                dx_nudge, dy_nudge = 0.0, 0.0
                if need_x <= room_x + 1e-6 and (need_x <= need_y or need_y > room_y + 1e-6):
                    dx_nudge = need_x
                elif need_y <= room_y + 1e-6:
                    dy_nudge = need_y
                if dx_nudge > 0.0 or dy_nudge > 0.0:
                    shifted = [
                        (fp, x + dx_nudge, y + dy_nudge, w, h, rot, gid)
                        for fp, x, y, w, h, rot, gid in shifted
                    ]

        out: list[PlacedPart] = []
        for fp, x, y, w, h, rot, gid in shifted:
            cx_new = x + 0.5 * w
            cy_new = y + 0.5 * h
            orig_cx, orig_cy = fp.center_xy
            out.append(
                PlacedPart(
                    name=fp.name,
                    index=fp.index,
                    center_xy_mm=(round(cx_new, 6), round(cy_new, 6)),
                    size_xy_mm=(round(w, 6), round(h, 6)),
                    height_mm=fp.height_mm,
                    rotated_90=rot,
                    translation_xy_mm=(round(cx_new - orig_cx, 6), round(cy_new - orig_cy, 6)),
                    group_id=gid,
                    color_key=fp.color_key,
                )
            )
        out.sort(key=lambda p: p.index)
        return out

    if mode == "by_layer":
        rects = [(fp.index, fp.width, fp.depth) for fp in fps]
        fp_by_idx = {fp.index: fp for fp in fps}

        placed_raw = _pack_rectangles_maxrects(
            rects, px, py, margin_mm, allow_rotation=allow_rotation
        )
        if placed_raw is None:
            raise ValueError(
                f"Cannot pack {len(fps)} parts onto {px:.0f}x{py:.0f} mm plate "
                f"with {margin_mm:.1f} mm margin."
            )

        raw_boxes = [
            (fp_by_idx[i], x, y, w, h, rot, fp_by_idx[i].group_id)
            for i, x, y, w, h, rot in placed_raw
        ]
        result = _finalize_positions(raw_boxes)

        # If global shift couldn't clear cutter zone, re-pack with front-left cutter corner blocked
        if avoid_cutter_zone and any(
            _rect_intersects(p.bbox_xy_mm, cutter_rect) for p in result
        ):
            # Map cutter_rect into [0..px] × [0..py] assuming plate centered on (0,0)
            cx0 = max(0.0, cutter_rect[0] + 0.5 * px)
            cy0 = max(0.0, cutter_rect[1] + 0.5 * py)
            cx1 = max(0.0, cutter_rect[2] + 0.5 * px + 0.5)
            cy1 = max(0.0, cutter_rect[3] + 0.5 * py + 0.5)
            blocked = [(cx0, cy0, cx1, cy1)] if cx1 > cx0 and cy1 > cy0 else []
            placed_avoid = _pack_rectangles_maxrects(
                rects,
                px,
                py,
                margin_mm,
                allow_rotation=allow_rotation,
                blocked_rects=blocked,
            )
            if placed_avoid is None:
                raise ValueError(
                    f"Cannot pack {len(fps)} parts onto {px:.0f}x{py:.0f} mm plate "
                    "while avoiding the front-left cutter exclusion zone."
                )
            # Keep exact non-recentered plate coordinates matching blocked corner
            out_avoid: list[PlacedPart] = []
            for i, x, y, w, h, rot in placed_avoid:
                fp = fp_by_idx[i]
                cx_new = (x - 0.5 * px) + 0.5 * w
                cy_new = (y - 0.5 * py) + 0.5 * h
                orig_cx, orig_cy = fp.center_xy
                out_avoid.append(
                    PlacedPart(
                        name=fp.name,
                        index=fp.index,
                        center_xy_mm=(round(cx_new, 6), round(cy_new, 6)),
                        size_xy_mm=(round(w, 6), round(h, 6)),
                        height_mm=fp.height_mm,
                        rotated_90=rot,
                        translation_xy_mm=(
                            round(cx_new - orig_cx, 6),
                            round(cy_new - orig_cy, 6),
                        ),
                        group_id=fp.group_id,
                        color_key=fp.color_key,
                    )
                )
            out_avoid.sort(key=lambda p: p.index)
            return out_avoid

        return result

    # mode == "by_object":
    # Group parts sharing an explicit group_id or color_key into compact Print-by-Object envelopes
    grouped: dict[str, list[_ExtractedFootprint]] = {}
    for fp in fps:
        if fp.group_id:
            key = fp.group_id
        elif fp.color_key:
            key = f"color_{fp.color_key}"
        else:
            key = f"obj_{fp.index}"
        grouped.setdefault(key, []).append(fp)

    group_keys = list(grouped.keys())
    group_layouts: dict[
        str, tuple[float, float, list[tuple[_ExtractedFootprint, float, float, float, float, bool]]]
    ] = {}

    for gkey in group_keys:
        members = grouped[gkey]
        if len(members) == 1:
            m = members[0]
            group_layouts[gkey] = (m.width, m.depth, [(m, 0.0, 0.0, m.width, m.depth, False)])
            continue
        sub_rects = [(m.index, m.width, m.depth) for m in members]
        sub_by_idx = {m.index: m for m in members}
        # Pack group members tightly within plate width (trying compact square-ish strips)
        sub_placed = _pack_rectangles_maxrects(
            sub_rects, px, py, margin_mm, allow_rotation=allow_rotation
        )
        if sub_placed is None:
            raise ValueError(
                f"Cannot pack Print-by-Object group {gkey!r} ({len(members)} parts) "
                f"within {px:.0f}x{py:.0f} mm."
            )
        gw = max(x + w for _, x, _, w, _, _ in sub_placed)
        gh = max(y + h for _, _, y, _, h, _ in sub_placed)
        sub_items = [
            (sub_by_idx[i], x, y, w, h, rot) for i, x, y, w, h, rot in sub_placed
        ]
        group_layouts[gkey] = (gw, gh, sub_items)

    group_rects = [
        (g_idx, group_layouts[gkey][0], group_layouts[gkey][1])
        for g_idx, gkey in enumerate(group_keys)
    ]
    placed_groups = _pack_rectangles_maxrects(
        group_rects,
        px,
        py,
        margin_mm=max(margin_mm, extruder_clearance_radius_mm),
        allow_rotation=False,
    )
    if placed_groups is None:
        raise ValueError(
            f"Cannot pack {len(group_keys)} Print-by-Object group(s) onto "
            f"{px:.0f}x{py:.0f} mm plate with {extruder_clearance_radius_mm:.1f} mm "
            "P2S toolhead clearance. Consolidate parts or split onto a second plate."
        )

    raw_boxes_pbo: list[
        tuple[_ExtractedFootprint, float, float, float, float, bool, str | None]
    ] = []
    for g_idx, gx, gy, _, _, _ in placed_groups:
        gkey = group_keys[g_idx]
        _, _, members_placed = group_layouts[gkey]
        for fp, lx, ly, lw, lh, lrot in members_placed:
            raw_boxes_pbo.append((fp, gx + lx, gy + ly, lw, lh, lrot, gkey))

    result_pbo = _finalize_positions(raw_boxes_pbo)
    if avoid_cutter_zone and any(_rect_intersects(p.bbox_xy_mm, cutter_rect) for p in result_pbo):
        raise ValueError(
            "Print-by-Object layout intersects front-left cutter exclusion zone "
            "and cannot be shifted within plate bounds."
        )
    return result_pbo


__all__ = [
    "DEFAULT_EXTRUDER_CLEARANCE_DIST_TO_ROD_MM",
    "DEFAULT_EXTRUDER_CLEARANCE_HEIGHT_TO_LID_MM",
    "DEFAULT_EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM",
    "DEFAULT_EXTRUDER_CLEARANCE_RADIUS_MM",
    "PlacedPart",
    "PlatePartInput",
    "PrintByObjectCheckResult",
    "PrintByObjectCollision",
    "pack_plate_2d",
    "validate_print_by_object_clearance",
]
