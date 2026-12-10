"""Pure in-memory FDM geometry analysis checks for Tier 1 Geometry QA.

All mesh, envelope, overhang, Z-slice, bridge/cantilever, and stability analyzers
operate purely on in-memory ``trimesh.Trimesh`` / ``manifold3d.Manifold`` geometry
and a :class:`harness.contracts.CalibrationProfile` — with zero Pillow rendering
and zero disk output side effects.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import manifold3d
import numpy as np
import shapely
import trimesh
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from harness import config as _harness_config
from harness.cad_lib.profiles import (
    default_calibration_profile,
    get_bridge_limit_mm,
    get_min_wall_mm,
    get_overhang_thresholds,
    normalize_material_id,
)
from harness.config import (
    AUTO_BRIM_MAX_ASPECT_RATIO,
    AUTO_BRIM_MIN_FOOTPRINT_MM2,
    BED_FOOTPRINT_Z_MAX_MM,
    CANTILEVER_MAX_MM,
    NOZZLE_DIAMETER_MM,
    WALL_HARD_FAIL_MM,
    WALL_WARN_MM,
)
from harness.contracts import (
    CalibrationProfile,
    FloatingIsland,
    OverhangSummary,
    QAFinding,
    Severity,
    SolidStabilitySummary,
    StabilitySummary,
    Vec3,
    WallThicknessSummary,
)
from harness.io_atomic import sha256_file
from harness.mesh.slicing import (
    MIN_PERSISTENT_THIN_Z_SPAN_MM,
    MIN_STANDALONE_THIN_AREA_MM2,
    cross_section_to_shapely,
    filter_persistent_thin_regions,
    iter_polygons,
    morphological_thin_regions,
)

OVERHANG_HIGH_RISK_MIN_AREA_MM2: float = 5.0
OVERHANG_WARN_MIN_AREA_MM2: float = 25.0
PLATE_BOUNDS_TOL_MM: float = 0.2
DEFAULT_P2S_EXTRUDER_CLEARANCE_RADIUS_MM: float = 72.0
DEFAULT_MAX_SLICES: int = 300
DEFAULT_SLICE_RESERVE: int = 60
MAX_HORIZONTAL_LEVELS: int = 120
DEFAULT_PURGE_EXCLUSION_Y_MM: float = 12.0
DEFAULT_WRAPPING_EXCLUDE_RECT_MM: tuple[float, float, float, float] = (
    153.0,
    235.0,
    216.0,
    256.0,
)
DEFAULT_MIN_SLOT_GAP_MM: float = 0.45
MIN_SLOT_AREA_MM2: float = 0.12
MIN_SLOT_CORE_AREA_MM2: float = 0.03
SLOT_CORE_EROSION_MM: float = 0.02
MIN_SLOT_CONTACT_RATIO: float = 0.70
MIN_SLOT_LONG_DIM_MM: float = 1.0
SLOT_GAP_EPS_MM: float = 0.005


@dataclass(frozen=True)
class BRepStepCheckResult:
    """Outcome of optional OCCT STEP B-Rep validation."""

    brep_valid: bool | None
    step_sha256: str | None
    solid_count: int
    findings: list[QAFinding] = field(default_factory=list)


@dataclass(frozen=True)
class CutterZoneCheckResult:
    """Outcome of checking part XY footprint against the front-left cutter exclusion zone."""

    intersects: bool
    shiftable: bool = False
    recommended_offset_xy_mm: tuple[float, float] | None = None

    def __bool__(self) -> bool:
        return self.intersects


@dataclass(frozen=True)
class EnvelopeCheckResult:
    """Bounding box, build-volume, safe AMS envelope, centered plate bounds, and bed zones."""

    bbox_mm: Vec3
    bbox_min_mm: Vec3
    bbox_max_mm: Vec3
    z_min_mm: float
    exceeds_build_volume: bool
    exceeds_safe_ams_envelope: bool
    intersects_cutter_zone: bool
    recommended_plate_offset_xy_mm: tuple[float, float] | None = None
    plate_centering_ok: bool = True
    recenter_shift_xy_mm: tuple[float, float] | None = None
    intersects_purge_zone: bool = False
    intersects_wrapping_zone: bool = False
    findings: list[QAFinding] = field(default_factory=list)


@dataclass(frozen=True)
class OverhangCheckResult:
    """Bed-aware overhang classification summary and findings."""

    summary: OverhangSummary
    findings: list[QAFinding] = field(default_factory=list)


@dataclass(frozen=True)
class NarrowSlotSummary:
    """Detected narrow 2D air slot / compliant flex gap below minimum FDM clearance."""

    z_mm: float
    estimated_width_mm: float
    area_mm2: float
    location_cad_mm: Vec3


@dataclass(frozen=True)
class ZSliceCheckResult:
    """Layered 2D Z-slice analysis: walls, floating islands, bridges, cantilevers, and slots."""

    slices: list[tuple[float, BaseGeometry]]
    walls: WallThicknessSummary
    floating_islands: list[FloatingIsland]
    max_bridge_span_mm: float
    max_cantilever_mm: float
    findings: list[QAFinding] = field(default_factory=list)
    narrow_slots: list[NarrowSlotSummary] = field(default_factory=list)


@dataclass(frozen=True)
class StabilityCheckResult:
    """Bed contact footprint, convex support hull, CoM projection, and brim findings."""

    footprint_geom: BaseGeometry
    hull_geom: BaseGeometry
    summary: StabilitySummary
    findings: list[QAFinding] = field(default_factory=list)


def resolve_wall_thresholds_mm(profile: CalibrationProfile) -> tuple[float, float]:
    """Return ``(hard_fail_mm, warn_mm)`` wall thresholds derived from nozzle diameter."""
    if abs(profile.nozzle_diameter_mm - NOZZLE_DIAMETER_MM) < 1e-6:
        return (WALL_HARD_FAIL_MM, WALL_WARN_MM)
    scale = profile.nozzle_diameter_mm / NOZZLE_DIAMETER_MM
    return (round(WALL_HARD_FAIL_MM * scale, 3), round(WALL_WARN_MM * scale, 3))


def resolve_min_slot_gap_mm(
    material: str,
    profile: CalibrationProfile,
) -> float:
    """Return minimum safe 2D air-slot / flex-gap width (mm) below which beads may fuse."""
    mat_id = normalize_material_id(material)
    mat_cal = profile.materials.get(mat_id)
    for owner in (mat_cal, profile):
        if owner is None:
            continue
        raw = getattr(owner, "print_in_place_gap_mm", None)
        if (
            isinstance(raw, (int, float))
            and not isinstance(raw, bool)
            and math.isfinite(raw)
            and raw > 0.05
        ):
            return round(float(raw), 3)
    if abs(profile.nozzle_diameter_mm - NOZZLE_DIAMETER_MM) < 1e-6:
        return DEFAULT_MIN_SLOT_GAP_MM
    scale = profile.nozzle_diameter_mm / NOZZLE_DIAMETER_MM
    return round(DEFAULT_MIN_SLOT_GAP_MM * scale, 3)


def _estimate_slot_width_mm(slot_poly: Polygon, upper_width_mm: float) -> float:
    """Estimate maximum inscribed width (mm) of a 2D slot polygon via erosion binary search."""
    lo = 0.01
    hi = max(lo, 0.5 * upper_width_mm)
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if slot_poly.buffer(-mid).is_empty:
            hi = mid
        else:
            lo = mid
    return round(2.0 * hi, 3)


def _slice_signature(
    geom: BaseGeometry,
) -> tuple[float, float, float, float, float, float, int, int] | None:
    if geom.is_empty:
        return None
    polys = iter_polygons(geom)
    if not polys:
        return None
    b = geom.bounds
    return (
        round(float(geom.area), 3),
        round(float(geom.length), 3),
        round(float(b[0]), 2),
        round(float(b[1]), 2),
        round(float(b[2]), 2),
        round(float(b[3]), 2),
        len(polys),
        sum(len(p.interiors) for p in polys),
    )


def detect_narrow_slots_2d(
    geom: BaseGeometry,
    min_slot_gap_mm: float = DEFAULT_MIN_SLOT_GAP_MM,
) -> list[Polygon]:
    """Detect narrow 2D air slots / flex gaps (width < ``min_slot_gap_mm``) via mitre closing.

    Computes ``geom.buffer(+r).buffer(-r).difference(geom)`` with mitre joins (which
    eliminates 90-degree concave L-bracket corner spandrels) and filters out exterior
    rounded fillets, tessellation slivers, and tiny acute V-notch apexes by requiring:
    - Non-degenerate area (``>= MIN_SLOT_AREA_MM2``) and eroded core area
    - High solid-wall boundary contact ratio (``>= MIN_SLOT_CONTACT_RATIO``)
    - Minimum longitudinal span (``>= MIN_SLOT_LONG_DIM_MM``)
    """
    if geom.is_empty or min_slot_gap_mm <= 0.05:
        return []
    radius = max(0.01, (min_slot_gap_mm - SLOT_GAP_EPS_MM) / 2.0)
    try:
        closed = geom.buffer(radius, join_style="mitre", mitre_limit=2.0).buffer(
            -radius, join_style="mitre", mitre_limit=2.0
        )
        gap_diff = closed.difference(geom)
    except Exception:
        return []
    if gap_diff.is_empty:
        return []

    solid_boundary_band = geom.boundary.buffer(0.03)
    slots: list[Polygon] = []
    for comp in iter_polygons(gap_diff):
        if comp.area < MIN_SLOT_AREA_MM2:
            continue
        core = comp.buffer(-SLOT_CORE_EROSION_MM)
        if core.is_empty or core.area < MIN_SLOT_CORE_AREA_MM2:
            continue
        perim = float(comp.boundary.length)
        if perim <= 1e-6:
            continue
        contact_len = float(comp.boundary.intersection(solid_boundary_band).length)
        if (contact_len / perim) < MIN_SLOT_CONTACT_RATIO:
            continue
        mrr = comp.minimum_rotated_rectangle
        if isinstance(mrr, Polygon) and len(mrr.exterior.coords) >= 4:
            coords = list(mrr.exterior.coords)
            e1 = float(Point(coords[0]).distance(Point(coords[1])))
            e2 = float(Point(coords[1]).distance(Point(coords[2])))
            long_dim = max(e1, e2)
        else:
            bx0, by0, bx1, by1 = comp.bounds
            long_dim = max(bx1 - bx0, by1 - by0)
        if long_dim < MIN_SLOT_LONG_DIM_MM:
            continue
        slots.append(comp)
    return slots


def resolve_purge_exclusion_y_mm(profile: CalibrationProfile | None = None) -> float:
    """Return front purge strip depth ``Y in [0, y_mm]`` in bed coords (default 12.0 mm)."""
    if profile is not None:
        prof_val = getattr(profile, "purge_exclusion_y_mm", None)
        if (
            isinstance(prof_val, (int, float))
            and not isinstance(prof_val, bool)
            and math.isfinite(prof_val)
            and prof_val >= 0.0
        ):
            return float(prof_val)
    for attr in ("PURGE_EXCLUSION_Y_MM", "purge_exclusion_y_mm"):
        cfg_val = getattr(_harness_config, attr, None)
        if (
            isinstance(cfg_val, (int, float))
            and not isinstance(cfg_val, bool)
            and math.isfinite(cfg_val)
            and cfg_val >= 0.0
        ):
            return float(cfg_val)
    return DEFAULT_PURGE_EXCLUSION_Y_MM


def resolve_wrapping_exclude_rect_mm(
    profile: CalibrationProfile | None = None,
) -> tuple[float, float, float, float] | None:
    """Return P2S rear-right ``wrapping_exclude_area`` ``(x0, y0, x1, y1)`` in bed coords."""

    def _parse_rect(raw: object) -> tuple[float, float, float, float] | None:
        if raw is None or isinstance(raw, (str, bytes)):
            return None
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            return None
        vals: list[float] = []
        for item in raw:
            if (
                not isinstance(item, (int, float))
                or isinstance(item, bool)
                or not math.isfinite(item)
            ):
                return None
            vals.append(float(item))
        if vals[2] <= vals[0] or vals[3] <= vals[1]:
            return None
        return (vals[0], vals[1], vals[2], vals[3])

    if profile is not None and hasattr(profile, "wrapping_exclude_rect_mm"):
        prof_raw = getattr(profile, "wrapping_exclude_rect_mm", None)
        if prof_raw is None:
            return None
        parsed = _parse_rect(prof_raw)
        if parsed is not None:
            return parsed
    for attr in ("WRAPPING_EXCLUDE_RECT_MM", "wrapping_exclude_rect_mm"):
        cfg_raw = getattr(_harness_config, attr, None)
        parsed = _parse_rect(cfg_raw)
        if parsed is not None:
            return parsed
    return DEFAULT_WRAPPING_EXCLUDE_RECT_MM


def _dedupe_slice_geometries(geoms: Sequence[BaseGeometry]) -> list[BaseGeometry]:
    """Deduplicate geometrically identical 2D Z-slices while keeping every unique profile."""
    buckets: dict[
        tuple[float, float, float, float, float, float, int, int], list[BaseGeometry]
    ] = {}
    unique: list[BaseGeometry] = []
    for g in geoms:
        if g.is_empty or g.area < MIN_STANDALONE_THIN_AREA_MM2:
            continue
        polys = iter_polygons(g)
        if not polys:
            continue
        b = g.bounds
        key = (
            round(float(g.area), 3),
            round(float(g.length), 3),
            round(float(b[0]), 2),
            round(float(b[1]), 2),
            round(float(b[2]), 2),
            round(float(b[3]), 2),
            len(polys),
            sum(len(p.interiors) for p in polys),
        )
        bucket = buckets.get(key)
        if bucket is not None:
            is_dup = False
            for rep in bucket:
                try:
                    if float(g.symmetric_difference(rep).area) <= 1e-3:
                        is_dup = True
                        break
                except Exception:
                    continue
            if is_dup:
                continue
            bucket.append(g)
        else:
            buckets[key] = [g]
        unique.append(g)
    return unique


def estimate_min_wall_mm(
    slices: list[tuple[float, BaseGeometry]],
    *,
    fail_geoms: list[BaseGeometry] | None = None,
    warn_geoms: list[BaseGeometry] | None = None,
    target_geoms: list[BaseGeometry] | None = None,
    target_mm: float = 1.2,
    hard_fail_mm: float = WALL_HARD_FAIL_MM,
    warn_mm: float = WALL_WARN_MM,
) -> float | None:
    """Estimate minimum wall thickness (mm) across all active Z-slices via pruning search."""
    non_empty = [g for _, g in slices if not g.is_empty and g.area >= MIN_STANDALONE_THIN_AREA_MM2]
    if not non_empty:
        return None

    upper_w: float | None = None
    lower_w = 0.05
    active_geoms: list[BaseGeometry] = []

    if fail_geoms:
        upper_w = hard_fail_mm
        active_geoms = _dedupe_slice_geometries(fail_geoms) or list(fail_geoms)
    elif warn_geoms:
        lower_w = hard_fail_mm
        upper_w = warn_mm
        active_geoms = _dedupe_slice_geometries(warn_geoms) or list(warn_geoms)
    elif target_geoms:
        lower_w = warn_mm
        upper_w = target_mm
        active_geoms = _dedupe_slice_geometries(target_geoms) or list(target_geoms)
    else:
        # All slices exceed target_mm: deduplicate identical prismatic cross-sections,
        # then bracket the global minimum across every unique slice (no [:4] / [:10] truncation).
        unique_slices = _dedupe_slice_geometries(non_empty) or non_empty
        lower_w = target_mm
        for w in (2.5, 4.0, 8.0, 16.0, 32.0):
            if w <= target_mm:
                continue
            hits = [g for g in unique_slices if morphological_thin_regions(g, w)]
            if hits:
                upper_w = w
                active_geoms = hits
                break
            lower_w = w

    if upper_w is None:
        min_dim = min(
            min(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]) for g in non_empty
        )
        return round(float(min_dim), 3)

    # Pruning binary search: slices without thin regions at `mid` cannot be the global minimum.
    lo = lower_w
    hi = upper_w
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        narrower = [g for g in active_geoms if morphological_thin_regions(g, mid)]
        if narrower:
            active_geoms = narrower
            hi = mid
        else:
            lo = mid
    return round(hi, 3)


def _effective_slice_step_mm(
    height_mm: float,
    *,
    slice_step_mm: float = 0.4,
    max_slices: int = DEFAULT_MAX_SLICES,
) -> float:
    """Compute effective Z-slice step guaranteed ``<= 1.0 mm`` whenever ``slice_step_mm <= 1.0``."""
    if not math.isfinite(height_mm) or height_mm <= 0.0:
        return slice_step_mm
    effective_max = max(max_slices, math.ceil(height_mm) + DEFAULT_SLICE_RESERVE)
    reg_budget = max(1, effective_max - DEFAULT_SLICE_RESERVE)
    return max(slice_step_mm, height_mm / reg_budget)


def build_slice_heights(
    mesh: trimesh.Trimesh,
    z_min: float,
    z_max: float,
    slice_step_mm: float = 0.4,
    max_slices: int = DEFAULT_MAX_SLICES,
) -> list[float]:
    """Generate deterministic Z-slice elevations prioritizing downward bridge ceilings."""
    height = z_max - z_min
    if not (math.isfinite(z_min) and math.isfinite(z_max) and math.isfinite(height)):
        return []
    if height <= 1e-4:
        return []

    first_z = z_min + min(0.10, height * 0.25)
    top_z = z_max - min(0.08, height * 0.25)
    if top_z <= first_z:
        return [0.5 * (z_min + z_max)]

    effective_step = _effective_slice_step_mm(
        height, slice_step_mm=slice_step_mm, max_slices=max_slices
    )
    n_reg = max(2, math.ceil((top_z - first_z) / effective_step) + 1)
    z_set: list[float] = [float(z) for z in np.linspace(first_z, top_z, n_reg)]

    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)

    def _area_ranked_z_levels(mask: np.ndarray) -> list[float]:
        if not np.any(mask):
            return []
        level_areas: dict[float, float] = {}
        face_zs = np.mean(tris[mask, :, 2], axis=1)
        face_areas = areas[mask]
        for fz, fa in zip(face_zs, face_areas, strict=True):
            if not (math.isfinite(fz) and math.isfinite(fa)) or fa <= 0.0:
                continue
            rz = round(float(fz), 2)
            level_areas[rz] = level_areas.get(rz, 0.0) + float(fa)
        ranked = sorted(level_areas.items(), key=lambda item: (-item[1], item[0]))
        return [z_lvl for z_lvl, _ in ranked]

    # Prioritize downward-facing bridge/cantilever ceilings (nz < -0.98) by descending area first,
    # then fill remaining slots (up to MAX_HORIZONTAL_LEVELS = 120) with upward flat faces.
    down_levels = _area_ranked_z_levels(normals[:, 2] < -0.98)
    up_levels = _area_ranked_z_levels(normals[:, 2] > 0.98)

    selected_hz: list[float] = list(down_levels[:MAX_HORIZONTAL_LEVELS])
    if len(selected_hz) < MAX_HORIZONTAL_LEVELS:
        for uz in up_levels:
            if len(selected_hz) >= MAX_HORIZONTAL_LEVELS:
                break
            if any(abs(uz - ez) < 0.02 for ez in selected_hz):
                continue
            selected_hz.append(uz)

    for hz in selected_hz:
        for offset in (-0.08, 0.08):
            cand = float(hz) + offset
            if z_min + 0.04 < cand < z_max - 0.04:
                z_set.append(cand)

    z_set.sort()
    deduped: list[float] = []
    for z in z_set:
        if not deduped or (z - deduped[-1]) >= 0.04:
            deduped.append(z)
    return deduped


def check_brep_step(step_path: Path | None) -> BRepStepCheckResult:
    """Validate optional ``.step`` file via OCCT ``BRepCheck_Analyzer`` (lazy OCCT import)."""
    if step_path is None or not step_path.is_file():
        return BRepStepCheckResult(brep_valid=None, step_sha256=None, solid_count=0)

    step_sha256 = sha256_file(step_path)
    findings: list[QAFinding] = []
    try:
        import build123d as bd
        from OCP.BRepCheck import BRepCheck_Analyzer

        step_shape = bd.import_step(str(step_path))
        analyzer_valid = bool(BRepCheck_Analyzer(step_shape.wrapped).IsValid())
        solid_count = len(list(step_shape.solids()))
        if not analyzer_valid:
            findings.append(
                QAFinding(
                    code="BREP_INVALID",
                    severity=Severity.FAIL,
                    message="OCCT BRepCheck_Analyzer reported invalid B-Rep topology in STEP file.",
                    suggestion=(
                        "Inspect fillets/chamfers and overlapping boolean faces in model.py."
                    ),
                )
            )
        if solid_count == 0:
            findings.append(
                QAFinding(
                    code="NO_SOLIDS",
                    severity=Severity.FAIL,
                    message="STEP file contains zero closed B-Rep solids.",
                    suggestion="Ensure sketch extrusions/booleans produce a closed solid body.",
                )
            )
        return BRepStepCheckResult(
            brep_valid=analyzer_valid and solid_count > 0,
            step_sha256=step_sha256,
            solid_count=solid_count,
            findings=findings,
        )
    except Exception as exc:
        findings.append(
            QAFinding(
                code="STEP_LOAD_ERROR",
                severity=Severity.FAIL,
                message=f"Failed to import STEP file via OCCT: {exc}",
            )
        )
        return BRepStepCheckResult(
            brep_valid=False,
            step_sha256=step_sha256,
            solid_count=0,
            findings=findings,
        )


def count_mesh_solids(mesh: trimesh.Trimesh, manifold: manifold3d.Manifold | None) -> int:
    """Count disconnected solid bodies in ``manifold`` (or via scipy face-adjacency graph)."""
    if manifold is not None:
        try:
            return max(1, len(manifold.decompose()))
        except Exception:
            pass
    try:
        comps = trimesh.graph.connected_components(
            mesh.face_adjacency,
            nodes=np.arange(len(mesh.faces)),
            engine="scipy",
        )
        return max(1, len(comps))
    except Exception:
        return 1


def _footprint_hits_rect_at_translation(
    verts_xy: np.ndarray,
    faces: np.ndarray,
    dx: float,
    dy: float,
    rect_x0: float,
    rect_y0: float,
    rect_x1: float,
    rect_y1: float,
) -> bool:
    """Return True if shifted XY mesh intersects ``[rect_x0, rect_x1] x [rect_y0, rect_y1]``."""
    if rect_x1 <= rect_x0 or rect_y1 <= rect_y0 or len(verts_xy) == 0:
        return False
    px = verts_xy[:, 0] + dx
    py = verts_xy[:, 1] + dy

    if np.any(
        (px > rect_x0 + 1e-4)
        & (px < rect_x1 - 1e-4)
        & (py > rect_y0 + 1e-4)
        & (py < rect_y1 - 1e-4)
    ):
        return True

    if (
        float(px.max()) > rect_x0 + 1e-4
        and float(px.min()) < rect_x1 - 1e-4
        and float(py.max()) > rect_y0 + 1e-4
        and float(py.min()) < rect_y1 - 1e-4
    ):
        zone_rect = box(rect_x0, rect_y0, rect_x1, rect_y1)
        tris_2d = np.stack([px, py], axis=1)[faces]
        tri_xmin = tris_2d[:, :, 0].min(axis=1)
        tri_xmax = tris_2d[:, :, 0].max(axis=1)
        tri_ymin = tris_2d[:, :, 1].min(axis=1)
        tri_ymax = tris_2d[:, :, 1].max(axis=1)
        candidates = np.where(
            (tri_xmax > rect_x0)
            & (tri_xmin < rect_x1)
            & (tri_ymax > rect_y0)
            & (tri_ymin < rect_y1)
        )[0]
        for idx in candidates:
            poly = Polygon(tris_2d[idx])
            if (
                poly.is_valid
                and poly.intersects(zone_rect)
                and poly.intersection(zone_rect).area > 1e-4
            ):
                return True
    return False


def _footprint_hits_cutter_at_translation(
    verts_xy: np.ndarray,
    faces: np.ndarray,
    dx: float,
    dy: float,
    cut_x: float,
    cut_y: float,
) -> bool:
    """Return True if XY mesh shifted by ``(dx, dy)`` intersects ``[0, cut_x] x [0, cut_y]``."""
    return _footprint_hits_rect_at_translation(verts_xy, faces, dx, dy, 0.0, 0.0, cut_x, cut_y)


def check_purge_zone_intersection(
    mesh: trimesh.Trimesh,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    *,
    build_volume_xy: tuple[float, float],
    purge_y_mm: float = DEFAULT_PURGE_EXCLUSION_Y_MM,
) -> CutterZoneCheckResult:
    """Check whether XY footprint encroaches on the front purge strip ``Y in [0, purge_y_mm]``."""
    build_x, build_y = build_volume_xy
    if purge_y_mm <= 0.0:
        return CutterZoneCheckResult(intersects=False)

    verts_xy = np.asarray(mesh.vertices[:, :2], dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    dx_plate = build_x / 2.0
    dy_plate = build_y / 2.0

    if not _footprint_hits_rect_at_translation(
        verts_xy, faces, dx_plate, dy_plate, 0.0, 0.0, build_x, purge_y_mm
    ):
        return CutterZoneCheckResult(intersects=False)

    py_min = float(bbox_min[1]) + dy_plate
    py_max = float(bbox_max[1]) + dy_plate
    max_shift_y = max(0.0, build_y - py_max)
    need_y = max(0.0, purge_y_mm - py_min)
    if need_y <= max_shift_y + 1e-4:
        sy = min(need_y, max_shift_y)
        if not _footprint_hits_rect_at_translation(
            verts_xy, faces, dx_plate, dy_plate + sy, 0.0, 0.0, build_x, purge_y_mm
        ):
            return CutterZoneCheckResult(
                intersects=True,
                shiftable=True,
                recommended_offset_xy_mm=(0.0, _normalize_zero(sy, 2)),
            )

    return CutterZoneCheckResult(intersects=True, shiftable=False)


def check_wrapping_zone_intersection(
    mesh: trimesh.Trimesh,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    *,
    build_volume_xy: tuple[float, float],
    wrapping_rect_mm: tuple[float, float, float, float] | None = DEFAULT_WRAPPING_EXCLUDE_RECT_MM,
) -> CutterZoneCheckResult:
    """Check whether XY footprint encroaches on the rear-right P2S ``wrapping_exclude_area``."""
    if wrapping_rect_mm is None:
        return CutterZoneCheckResult(intersects=False)
    wx0, wy0, wx1, wy1 = wrapping_rect_mm
    if wx1 <= wx0 or wy1 <= wy0:
        return CutterZoneCheckResult(intersects=False)

    build_x, build_y = build_volume_xy
    verts_xy = np.asarray(mesh.vertices[:, :2], dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    dx_plate = build_x / 2.0
    dy_plate = build_y / 2.0

    if not _footprint_hits_rect_at_translation(
        verts_xy, faces, dx_plate, dy_plate, wx0, wy0, wx1, wy1
    ):
        return CutterZoneCheckResult(intersects=False)

    px_min = float(bbox_min[0]) + dx_plate
    px_max = float(bbox_max[0]) + dx_plate
    py_min = float(bbox_min[1]) + dy_plate
    py_max = float(bbox_max[1]) + dy_plate

    def _fits(sx: float, sy: float) -> bool:
        return (
            px_min + sx >= -1e-4
            and px_max + sx <= build_x + 1e-4
            and py_min + sy >= -1e-4
            and py_max + sy <= build_y + 1e-4
        )

    candidates: list[tuple[float, float]] = []
    # 1. Shift -Y (toward front, below wy0)
    need_neg_y = py_max - wy0
    if (
        need_neg_y > 0.0
        and _fits(0.0, -need_neg_y)
        and not _footprint_hits_rect_at_translation(
            verts_xy, faces, dx_plate, dy_plate - need_neg_y, wx0, wy0, wx1, wy1
        )
    ):
        candidates.append((0.0, -need_neg_y))
    # 2. Shift -X (toward left, below wx0)
    need_neg_x = px_max - wx0
    if (
        need_neg_x > 0.0
        and _fits(-need_neg_x, 0.0)
        and not _footprint_hits_rect_at_translation(
            verts_xy, faces, dx_plate - need_neg_x, dy_plate, wx0, wy0, wx1, wy1
        )
    ):
        candidates.append((-need_neg_x, 0.0))
    # 3. Shift +X (toward right, past wx1)
    need_pos_x = wx1 - px_min
    if (
        need_pos_x > 0.0
        and _fits(need_pos_x, 0.0)
        and not _footprint_hits_rect_at_translation(
            verts_xy, faces, dx_plate + need_pos_x, dy_plate, wx0, wy0, wx1, wy1
        )
    ):
        candidates.append((need_pos_x, 0.0))

    if candidates:
        best_sx, best_sy = min(candidates, key=lambda pair: math.hypot(pair[0], pair[1]))
        return CutterZoneCheckResult(
            intersects=True,
            shiftable=True,
            recommended_offset_xy_mm=(_normalize_zero(best_sx, 2), _normalize_zero(best_sy, 2)),
        )

    return CutterZoneCheckResult(intersects=True, shiftable=False)


def _normalize_zero(value: float, digits: int = 2) -> float:
    rounded = round(float(value), digits)
    return 0.0 if abs(rounded) < 1e-9 else rounded


def check_cutter_zone_intersection(
    mesh: trimesh.Trimesh,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    *,
    plate_coordinates: bool = False,
    build_volume_xy: tuple[float, float],
    cutter_zone_xy: tuple[float, float],
) -> CutterZoneCheckResult:
    """Check whether XY projection encroaches on the front-left filament cutter keep-out zone.

    Evaluates the mesh in **canonical centered plate coordinates**
    ``[-build_x/2, +build_x/2] x [-build_y/2, +build_y/2]`` against the front-left
    cutter exclusion corner ``[-build_x/2, -build_x/2 + cut_x] x [-build_y/2, -build_y/2 + cut_y]``
    (e.g. ``[-128, -110] x [-128, -100]`` on P2S), with NO silent per-part auto-recentering.

    When ``plate_coordinates=False`` (default) and the footprint clips the cutter zone,
    also tests whether a valid bed-contained XY shift exists inside
    ``[-build_x/2, +build_x/2] x [-build_y/2, +build_y/2]`` avoiding the cutter corner and
    returns the smallest recommended XY shift.

    Pass ``plate_coordinates=True`` to evaluate explicit placement strictly (never
    downgraded to shiftable).
    """
    build_x, build_y = build_volume_xy
    cut_x, cut_y = cutter_zone_xy
    if cut_x <= 0.0 or cut_y <= 0.0:
        return CutterZoneCheckResult(intersects=False)

    verts_xy = np.asarray(mesh.vertices[:, :2], dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    xmin, ymin = float(bbox_min[0]), float(bbox_min[1])
    xmax, ymax = float(bbox_max[0]), float(bbox_max[1])

    # Fixed transform mapping canonical centered [-bx/2, +bx/2] x [-by/2, +by/2]
    # onto plate-corner frame [0, bx] x [0, by] where cutter zone is [0, cut_x] x [0, cut_y].
    dx_plate = build_x / 2.0
    dy_plate = build_y / 2.0

    if plate_coordinates is True:
        hits = _footprint_hits_cutter_at_translation(
            verts_xy, faces, dx_plate, dy_plate, cut_x, cut_y
        )
        return CutterZoneCheckResult(intersects=hits, shiftable=False)

    if not _footprint_hits_cutter_at_translation(
        verts_xy, faces, dx_plate, dy_plate, cut_x, cut_y
    ):
        return CutterZoneCheckResult(intersects=False)

    width = xmax - xmin
    depth = ymax - ymin
    if width > build_x + 1e-4 or depth > build_y + 1e-4:
        return CutterZoneCheckResult(intersects=True, shiftable=False)

    px_min = xmin + dx_plate
    px_max = xmax + dx_plate
    py_min = ymin + dy_plate
    py_max = ymax + dy_plate
    max_shift_x = max(0.0, build_x - px_max)
    max_shift_y = max(0.0, build_y - py_max)

    def _fits_on_plate(sx: float, sy: float) -> bool:
        return (
            px_min + sx >= -1e-4
            and px_max + sx <= build_x + 1e-4
            and py_min + sy >= -1e-4
            and py_max + sy <= build_y + 1e-4
        )

    valid_shifts: list[tuple[float, float]] = []

    need_x = max(0.0, cut_x - px_min)
    if need_x <= max_shift_x + 1e-4:
        sx = min(need_x, max_shift_x)
        if _fits_on_plate(sx, 0.0) and not _footprint_hits_cutter_at_translation(
            verts_xy, faces, dx_plate + sx, dy_plate, cut_x, cut_y
        ):
            valid_shifts.append((sx, 0.0))

    need_y = max(0.0, cut_y - py_min)
    if need_y <= max_shift_y + 1e-4:
        sy = min(need_y, max_shift_y)
        if _fits_on_plate(0.0, sy) and not _footprint_hits_cutter_at_translation(
            verts_xy, faces, dx_plate, dy_plate + sy, cut_x, cut_y
        ):
            valid_shifts.append((0.0, sy))

    if (
        not valid_shifts
        and (max_shift_x > 1e-4 or max_shift_y > 1e-4)
        and _fits_on_plate(max_shift_x, max_shift_y)
        and not _footprint_hits_cutter_at_translation(
            verts_xy,
            faces,
            dx_plate + max_shift_x,
            dy_plate + max_shift_y,
            cut_x,
            cut_y,
        )
    ):
        lo, hi = 0.0, 1.0
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            if not _fits_on_plate(mid * max_shift_x, mid * max_shift_y) or (
                _footprint_hits_cutter_at_translation(
                    verts_xy,
                    faces,
                    dx_plate + mid * max_shift_x,
                    dy_plate + mid * max_shift_y,
                    cut_x,
                    cut_y,
                )
            ):
                lo = mid
            else:
                hi = mid
        valid_shifts.append((hi * max_shift_x, hi * max_shift_y))

    if valid_shifts:
        best_sx, best_sy = min(valid_shifts, key=lambda pair: math.hypot(pair[0], pair[1]))
        return CutterZoneCheckResult(
            intersects=True,
            shiftable=True,
            recommended_offset_xy_mm=(_normalize_zero(best_sx, 2), _normalize_zero(best_sy, 2)),
        )

    return CutterZoneCheckResult(intersects=True, shiftable=False)


def analyze_envelope_and_cutter(
    mesh: trimesh.Trimesh,
    *,
    profile: CalibrationProfile,
    ams_mode: bool = True,
    plate_coordinates: bool = False,
) -> EnvelopeCheckResult:
    """Validate part bounding box against ``profile`` build volume, AMS envelope, and cutter."""
    bx, by, bz = profile.build_volume_mm
    sx, sy, sz = profile.safe_ams_envelope_mm
    cx, cy = profile.cutter_exclusion_zone_mm

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)):
        raise ValueError("Mesh bounding box contains non-finite (NaN/Inf) coordinates")
    bmin = bounds[0]
    bmax = bounds[1]
    bext = bmax - bmin

    bbox_mm: Vec3 = (
        round(float(bext[0]), 4),
        round(float(bext[1]), 4),
        round(float(bext[2]), 4),
    )
    bbox_min_mm: Vec3 = (
        round(float(bmin[0]), 4),
        round(float(bmin[1]), 4),
        round(float(bmin[2]), 4),
    )
    bbox_max_mm: Vec3 = (
        round(float(bmax[0]), 4),
        round(float(bmax[1]), 4),
        round(float(bmax[2]), 4),
    )
    z_min_mm = float(bmin[2])

    findings: list[QAFinding] = []
    exceeds_build_volume = bool(
        bext[0] > bx + 1e-4 or bext[1] > by + 1e-4 or bext[2] > bz + 1e-4
    )
    if exceeds_build_volume:
        findings.append(
            QAFinding(
                code="EXCEEDS_BUILD_VOLUME",
                severity=Severity.FAIL,
                message=(
                    f"Part dimensions {bbox_mm[0]:.1f} x {bbox_mm[1]:.1f} x {bbox_mm[2]:.1f} mm "
                    f"exceed {profile.printer_model} build volume "
                    f"({bx:.0f} x {by:.0f} x {bz:.0f} mm)."
                ),
                metric_value=max(bbox_mm),
                threshold_value=max(bx, by, bz),
                suggestion="Scale down or split the part with alignment pins/dovetails.",
            )
        )

    half_x = bx / 2.0
    half_y = by / 2.0
    over_neg_x = max(0.0, (-half_x) - float(bmin[0]))
    over_pos_x = max(0.0, float(bmax[0]) - half_x)
    over_neg_y = max(0.0, (-half_y) - float(bmin[1]))
    over_pos_y = max(0.0, float(bmax[1]) - half_y)
    off_center_exceeds_plate = any(
        ov > PLATE_BOUNDS_TOL_MM for ov in (over_neg_x, over_pos_x, over_neg_y, over_pos_y)
    )
    plate_centering_ok = not exceeds_build_volume and not off_center_exceeds_plate
    recenter_shift_xy: tuple[float, float] | None = None
    if off_center_exceeds_plate and not exceeds_build_volume:
        shift_x = _normalize_zero(-0.5 * (float(bmin[0]) + float(bmax[0])), 2)
        shift_y = _normalize_zero(-0.5 * (float(bmin[1]) + float(bmax[1])), 2)
        recenter_shift_xy = (shift_x, shift_y)
        overhang_parts: list[str] = []
        if over_pos_x > PLATE_BOUNDS_TOL_MM:
            overhang_parts.append(f"+{over_pos_x:.1f} mm +X")
        if over_neg_x > PLATE_BOUNDS_TOL_MM:
            overhang_parts.append(f"+{over_neg_x:.1f} mm -X")
        if over_pos_y > PLATE_BOUNDS_TOL_MM:
            overhang_parts.append(f"+{over_pos_y:.1f} mm +Y")
        if over_neg_y > PLATE_BOUNDS_TOL_MM:
            overhang_parts.append(f"+{over_neg_y:.1f} mm -Y")
        overhang_desc = ", ".join(overhang_parts)
        max_overhang = max(over_neg_x, over_pos_x, over_neg_y, over_pos_y)
        findings.append(
            QAFinding(
                code="OFF_CENTER_EXCEEDS_PLATE",
                severity=Severity.FAIL,
                message=(
                    f"Part XY coordinates X=[{float(bmin[0]):.1f}, {float(bmax[0]):.1f}], "
                    f"Y=[{float(bmin[1]):.1f}, {float(bmax[1]):.1f}] mm protrude beyond "
                    f"canonical centered {profile.printer_model} plate "
                    f"[-{half_x:g}, +{half_x:g}] x [-{half_y:g}, +{half_y:g}] mm "
                    f"({overhang_desc})."
                ),
                location_cad_mm=(
                    round(0.5 * (float(bmin[0]) + float(bmax[0])), 3),
                    round(0.5 * (float(bmin[1]) + float(bmax[1])), 3),
                    round(max(0.0, z_min_mm), 3),
                ),
                metric_value=round(max_overhang, 3),
                threshold_value=round(max(half_x, half_y), 3),
                suggestion=(
                    f"Center geometry on XY (0, 0) by translating "
                    f"({shift_x:+.1f}, {shift_y:+.1f}, 0.0) mm (or export with center_xy=True)."
                ),
            )
        )

    exceeds_safe_ams_envelope = bool(
        bext[0] > sx + 1e-4 or bext[1] > sy + 1e-4 or bext[2] > sz + 1e-4
    )
    if exceeds_safe_ams_envelope and not exceeds_build_volume:
        findings.append(
            QAFinding(
                code="EXCEEDS_SAFE_AMS_ENVELOPE",
                severity=Severity.WARN,
                message=(
                    f"Part dimensions {bbox_mm[0]:.1f} x {bbox_mm[1]:.1f} x {bbox_mm[2]:.1f} mm "
                    f"exceed safe AMS envelope ({sx:.0f} x {sy:.0f} x {sz:.0f} mm)."
                ),
                metric_value=max(bbox_mm),
                threshold_value=min(sx, sy, sz),
                suggestion="Verify brim/prime-tower clearance and front-left cutter zone on plate.",
            )
        )

    cutter_res = (
        check_cutter_zone_intersection(
            mesh,
            bmin,
            bmax,
            plate_coordinates=plate_coordinates,
            build_volume_xy=(bx, by),
            cutter_zone_xy=(cx, cy),
        )
        if ams_mode
        else CutterZoneCheckResult(intersects=False)
    )
    intersects_cutter_zone = bool(cutter_res.intersects)
    cutter_x_lo, cutter_x_hi = -half_x, -half_x + cx
    cutter_y_lo, cutter_y_hi = -half_y, -half_y + cy
    cutter_center_cad = (
        round(-half_x + cx / 2.0, 3),
        round(-half_y + cy / 2.0, 3),
        round(max(0.0, z_min_mm), 3),
    )
    if cutter_res.intersects:
        if cutter_res.shiftable and cutter_res.recommended_offset_xy_mm is not None:
            ox, oy = cutter_res.recommended_offset_xy_mm
            findings.append(
                QAFinding(
                    code="CUTTER_EXCLUSION_ZONE",
                    severity=Severity.WARN,
                    message=(
                        f"XY footprint encroaches on the {profile.printer_model} "
                        f"front-left filament-cutter exclusion zone "
                        f"(X in [{cutter_x_lo:g}, {cutter_x_hi:g}], "
                        f"Y in [{cutter_y_lo:g}, {cutter_y_hi:g}] mm), but fits inside the "
                        f"{bx:.0f} x {by:.0f} mm plate with XY offset ({ox:+.1f}, {oy:+.1f}) mm."
                    ),
                    location_cad_mm=cutter_center_cad,
                    suggestion=(
                        f"Shift placement by ({ox:+.1f}, {oy:+.1f}) mm on the build plate "
                        f"to clear the front-left {cx:.0f} x {cy:.0f} mm cutter zone."
                    ),
                )
            )
        else:
            findings.append(
                QAFinding(
                    code="CUTTER_EXCLUSION_ZONE",
                    severity=Severity.FAIL,
                    message=(
                        f"Part XY footprint encroaches on the {profile.printer_model} front-left "
                        f"filament-cutter exclusion zone "
                        f"(X in [{cutter_x_lo:g}, {cutter_x_hi:g}], "
                        f"Y in [{cutter_y_lo:g}, {cutter_y_hi:g}] mm)."
                    ),
                    location_cad_mm=cutter_center_cad,
                    suggestion=(
                        "Shift placement away from the front-left corner or reduce XY footprint."
                    ),
                )
            )

    purge_y_mm = resolve_purge_exclusion_y_mm(profile)
    purge_res = check_purge_zone_intersection(
        mesh,
        bmin,
        bmax,
        build_volume_xy=(bx, by),
        purge_y_mm=purge_y_mm,
    )
    intersects_purge_zone = bool(purge_res.intersects)
    if purge_res.intersects:
        purge_y_lo = -half_y
        purge_y_hi = -half_y + purge_y_mm
        purge_center_cad = (
            round(
                max(-half_x, min(half_x, 0.5 * (float(bmin[0]) + float(bmax[0])))),
                3,
            ),
            round(0.5 * (purge_y_lo + purge_y_hi), 3),
            round(max(0.0, z_min_mm), 3),
        )
        if purge_res.shiftable and purge_res.recommended_offset_xy_mm is not None:
            pox, poy = purge_res.recommended_offset_xy_mm
            purge_suggestion = (
                f"Shift placement by ({pox:+.1f}, {poy:+.1f}) mm (+Y) on the build plate "
                f"to clear the front {purge_y_mm:g} mm nozzle purge strip."
            )
        else:
            purge_suggestion = (
                f"Reorient or reduce Y depth to keep geometry clear of the front "
                f"{purge_y_mm:g} mm purge strip (bed Y in [0, {purge_y_mm:g}] mm)."
            )
        findings.append(
            QAFinding(
                code="PURGE_EXCLUSION_ZONE",
                severity=Severity.WARN,
                message=(
                    f"XY footprint encroaches on the {profile.printer_model} front nozzle "
                    f"purge strip (bed Y in [0, {purge_y_mm:g}] mm / centered "
                    f"Y in [{purge_y_lo:g}, {purge_y_hi:g}] mm)."
                ),
                location_cad_mm=purge_center_cad,
                metric_value=round(float(bmin[1]) + half_y, 2),
                threshold_value=purge_y_mm,
                suggestion=purge_suggestion,
            )
        )

    wrap_rect = resolve_wrapping_exclude_rect_mm(profile)
    wrap_res = check_wrapping_zone_intersection(
        mesh,
        bmin,
        bmax,
        build_volume_xy=(bx, by),
        wrapping_rect_mm=wrap_rect,
    )
    intersects_wrapping_zone = bool(wrap_res.intersects)
    if wrap_res.intersects and wrap_rect is not None:
        wx0, wy0, wx1, wy1 = wrap_rect
        w_cad_x0, w_cad_x1 = wx0 - half_x, wx1 - half_x
        w_cad_y0, w_cad_y1 = wy0 - half_y, wy1 - half_y
        wrap_center_cad = (
            round(0.5 * (w_cad_x0 + w_cad_x1), 3),
            round(0.5 * (w_cad_y0 + w_cad_y1), 3),
            round(max(0.0, z_min_mm), 3),
        )
        if wrap_res.shiftable and wrap_res.recommended_offset_xy_mm is not None:
            wox, woy = wrap_res.recommended_offset_xy_mm
            wrap_suggestion = (
                f"Shift placement by ({wox:+.1f}, {woy:+.1f}) mm on the build plate "
                f"to clear the rear-right P2S wrapping exclude zone "
                f"(X in [{w_cad_x0:g}, {w_cad_x1:g}], Y in [{w_cad_y0:g}, {w_cad_y1:g}] mm)."
            )
        else:
            wrap_suggestion = (
                "Reorient or reduce XY footprint to stay clear of the rear-right P2S "
                f"wrapping exclude zone (bed X in [{wx0:g}, {wx1:g}], Y in [{wy0:g}, {wy1:g}] mm)."
            )
        findings.append(
            QAFinding(
                code="WRAPPING_EXCLUSION_ZONE",
                severity=Severity.WARN,
                message=(
                    f"XY footprint encroaches on the {profile.printer_model} rear-right "
                    f"wrapping exclude zone (bed X in [{wx0:g}, {wx1:g}], "
                    f"Y in [{wy0:g}, {wy1:g}] mm / centered "
                    f"X in [{w_cad_x0:g}, {w_cad_x1:g}], Y in [{w_cad_y0:g}, {w_cad_y1:g}] mm)."
                ),
                location_cad_mm=wrap_center_cad,
                suggestion=wrap_suggestion,
            )
        )

    if z_min_mm < -BED_FOOTPRINT_Z_MAX_MM:
        findings.append(
            QAFinding(
                code="BELOW_BED_PLANE",
                severity=Severity.FAIL,
                message=(
                    f"Part extends below the build plate (Z_min = {z_min_mm:.3f} mm < "
                    f"-{BED_FOOTPRINT_Z_MAX_MM:.2f} mm); CAD artifacts must sit flat at "
                    "Z_min = 0.0 mm."
                ),
                location_cad_mm=(
                    round(0.5 * (float(bmin[0]) + float(bmax[0])), 3),
                    round(0.5 * (float(bmin[1]) + float(bmax[1])), 3),
                    round(z_min_mm, 3),
                ),
                metric_value=round(z_min_mm, 4),
                threshold_value=0.0,
                suggestion="Translate geometry upward so Z_min = 0.0 mm (seat_on_bed=True).",
            )
        )

    return EnvelopeCheckResult(
        bbox_mm=bbox_mm,
        bbox_min_mm=bbox_min_mm,
        bbox_max_mm=bbox_max_mm,
        z_min_mm=z_min_mm,
        exceeds_build_volume=exceeds_build_volume,
        exceeds_safe_ams_envelope=exceeds_safe_ams_envelope,
        intersects_cutter_zone=intersects_cutter_zone,
        recommended_plate_offset_xy_mm=cutter_res.recommended_offset_xy_mm,
        plate_centering_ok=plate_centering_ok,
        recenter_shift_xy_mm=recenter_shift_xy,
        intersects_purge_zone=intersects_purge_zone,
        intersects_wrapping_zone=intersects_wrapping_zone,
        findings=findings,
    )


def _cluster_overhang_regions_3d(
    points: np.ndarray,
    weights: np.ndarray,
    *,
    voxel_mm: float = 2.0,
    cluster_radius_mm: float = 5.0,
    limit: int = 32,
) -> list[Vec3]:
    """Compute area-weighted, spatially deduplicated 3D cluster centroids for overhang faces."""
    if len(points) == 0 or len(weights) == 0:
        return []
    finite_mask = np.all(np.isfinite(points), axis=1) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(finite_mask):
        return []
    pts = points[finite_mask]
    wts = weights[finite_mask]

    # Step 1: Fast O(N) voxel aggregation so dense meshes (100k+ tris) reduce in milliseconds
    keys = np.floor(pts / voxel_mm).astype(np.int64)
    _uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    n_vox = len(_uniq)
    vox_w = np.zeros(n_vox, dtype=np.float64)
    vox_wx = np.zeros(n_vox, dtype=np.float64)
    vox_wy = np.zeros(n_vox, dtype=np.float64)
    vox_wz = np.zeros(n_vox, dtype=np.float64)
    np.add.at(vox_w, inv, wts)
    np.add.at(vox_wx, inv, pts[:, 0] * wts)
    np.add.at(vox_wy, inv, pts[:, 1] * wts)
    np.add.at(vox_wz, inv, pts[:, 2] * wts)

    voxels: list[tuple[float, float, float, float]] = []
    for i in range(n_vox):
        w = float(vox_w[i])
        if w > 0.0:
            voxels.append((w, float(vox_wx[i] / w), float(vox_wy[i] / w), float(vox_wz[i] / w)))
    # Largest-area voxels seed clusters first (deterministic tie-break on rounded coords)
    voxels.sort(
        key=lambda item: (-item[0], round(item[1], 3), round(item[2], 3), round(item[3], 3))
    )

    # Step 2: Greedy area-weighted spatial clustering within ``cluster_radius_mm``
    radius_sq = cluster_radius_mm * cluster_radius_mm
    # Each cluster: [total_w, sum_wx, sum_wy, sum_wz]
    clusters: list[list[float]] = []
    for w, x, y, z in voxels:
        best_idx = -1
        best_dist_sq = radius_sq
        for c_idx, cl in enumerate(clusters):
            cw = cl[0]
            cx, cy, cz = cl[1] / cw, cl[2] / cw, cl[3] / cw
            d_sq = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
            if d_sq <= best_dist_sq:
                best_dist_sq = d_sq
                best_idx = c_idx
        if best_idx >= 0:
            cl = clusters[best_idx]
            cl[0] += w
            cl[1] += w * x
            cl[2] += w * y
            cl[3] += w * z
        else:
            clusters.append([w, w * x, w * y, w * z])

    clusters.sort(key=lambda cl: (-cl[0], round(cl[1] / cl[0], 3), round(cl[2] / cl[0], 3)))
    out: list[Vec3] = []
    for cl in clusters[:limit]:
        cw = cl[0]
        out.append(
            (
                _normalize_zero(cl[1] / cw, 2),
                _normalize_zero(cl[2] / cw, 2),
                _normalize_zero(cl[3] / cw, 2),
            )
        )
    return out


def analyze_overhangs(
    mesh: trimesh.Trimesh,
    z_min: float,
    *,
    material: str,
    profile: CalibrationProfile,
    bed_band_z_mm: float = BED_FOOTPRINT_Z_MAX_MM,
) -> OverhangCheckResult:
    """Compute bed-aware overhang angles for downward triangles above ``min(z_min, 0) + bed_band``.

    Outward triangle normal ``n_z < 0`` has overhang angle from vertical
    ``theta = arcsin(clamp(-n_z, 0, 1))`` (verified empirically: 60-deg flare -> ``n_z = -0.866``).
    """
    mat_id = normalize_material_id(material)
    safe_angle_deg, warn_max_angle_deg = get_overhang_thresholds(mat_id, profile=profile)

    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)
    centroids_z = centroids[:, 2]
    total_tris = max(1, len(normals))

    bed_cutoff = min(z_min, 0.0) + bed_band_z_mm
    above_bed = centroids_z > bed_cutoff
    downward = above_bed & (normals[:, 2] < -1e-6) & (areas > 1e-6)

    if not np.any(downward):
        summary = OverhangSummary(
            material=mat_id,
            safe_angle_deg=safe_angle_deg,
            warn_max_angle_deg=warn_max_angle_deg,
            bed_band_z_mm=bed_band_z_mm,
            max_overhang_angle_deg=0.0,
            warn_area_mm2=0.0,
            high_risk_area_mm2=0.0,
            warn_triangle_ratio=0.0,
            high_risk_triangle_ratio=0.0,
            high_risk_regions_cad_mm=[],
        )
        return OverhangCheckResult(summary=summary, findings=[])

    neg_nz = np.clip(-normals[downward, 2], 0.0, 1.0)
    angles_deg = np.degrees(np.arcsin(neg_nz))
    down_areas = areas[downward]
    down_centroids = centroids[downward]

    # Small tolerance 0.25 deg avoids floating-point jitter right on 45.0 deg chamfers
    high_mask = angles_deg > (warn_max_angle_deg + 0.25)
    warn_mask = (angles_deg > (safe_angle_deg + 0.25)) & (~high_mask)

    high_risk_regions = (
        _cluster_overhang_regions_3d(down_centroids[high_mask], down_areas[high_mask])
        if np.any(high_mask)
        else []
    )

    def _representative_overhang_point(mask: np.ndarray) -> Vec3 | None:
        if not np.any(mask):
            return None
        pts = down_centroids[mask]
        wts = down_areas[mask]
        best_pt = pts[int(np.argmax(wts))]
        if not np.all(np.isfinite(best_pt)):
            return None
        return (
            round(float(best_pt[0]), 3),
            round(float(best_pt[1]), 3),
            round(float(best_pt[2]), 3),
        )

    summary = OverhangSummary(
        material=mat_id,
        safe_angle_deg=safe_angle_deg,
        warn_max_angle_deg=warn_max_angle_deg,
        bed_band_z_mm=bed_band_z_mm,
        max_overhang_angle_deg=round(float(np.max(angles_deg)), 2),
        warn_area_mm2=round(float(np.sum(down_areas[warn_mask])), 3),
        high_risk_area_mm2=round(float(np.sum(down_areas[high_mask])), 3),
        warn_triangle_ratio=round(float(np.sum(warn_mask)) / total_tris, 6),
        high_risk_triangle_ratio=round(float(np.sum(high_mask)) / total_tris, 6),
        high_risk_regions_cad_mm=high_risk_regions,
    )

    findings: list[QAFinding] = []
    if summary.high_risk_area_mm2 > OVERHANG_HIGH_RISK_MIN_AREA_MM2:
        findings.append(
            QAFinding(
                code="OVERHANG_HIGH_RISK",
                severity=Severity.WARN,
                message=(
                    f"High-risk overhang area {summary.high_risk_area_mm2:.1f} mm^2 exceeds "
                    f"{warn_max_angle_deg:.0f} deg (max {summary.max_overhang_angle_deg:.1f} deg) "
                    f"for {mat_id}."
                ),
                location_cad_mm=_representative_overhang_point(high_mask),
                metric_value=summary.max_overhang_angle_deg,
                threshold_value=warn_max_angle_deg,
                suggestion=(
                    "Add 45-deg chamfers/ribs, reorient part, or enable Tree (Auto) supports."
                ),
            )
        )
    elif summary.warn_area_mm2 > OVERHANG_WARN_MIN_AREA_MM2:
        findings.append(
            QAFinding(
                code="OVERHANG_WARN",
                severity=Severity.WARN,
                message=(
                    f"Moderate overhang area {summary.warn_area_mm2:.1f} mm^2 in "
                    f"{safe_angle_deg:.0f}-{warn_max_angle_deg:.0f} deg range for {mat_id}."
                ),
                location_cad_mm=_representative_overhang_point(warn_mask),
                metric_value=summary.max_overhang_angle_deg,
                threshold_value=safe_angle_deg,
                suggestion="Verify cooling or soften overhang angle to <= safe threshold.",
            )
        )

    return OverhangCheckResult(summary=summary, findings=findings)


def measure_bridges_and_cantilevers(
    prev_geom: BaseGeometry,
    curr_geom: BaseGeometry,
    dz_mm: float,
    safe_angle_deg: float,
) -> tuple[float, float]:
    """Return ``(max_bridge_span_mm, max_cantilever_mm)`` between consecutive Z-slices."""
    if prev_geom.is_empty or curr_geom.is_empty or dz_mm <= 0.0:
        return (0.0, 0.0)

    reach = dz_mm * math.tan(math.radians(safe_angle_deg))
    supported = prev_geom.buffer(max(0.05, reach))
    unsupported = curr_geom.difference(supported)
    if unsupported.is_empty:
        return (0.0, 0.0)

    max_bridge = 0.0
    max_cantilever = 0.0
    support_band = supported.buffer(0.15)

    for comp in iter_polygons(unsupported):
        if comp.area < 0.5:
            continue
        if comp.buffer(-0.15).is_empty:
            continue
        touch = comp.boundary.intersection(support_band)
        if touch.is_empty:
            continue

        clusters = iter_polygons(touch.buffer(0.75))
        if len(clusters) >= 2:
            pair_max = 0.0
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    d = float(clusters[i].distance(clusters[j]))
                    span = d + 1.5
                    if span > pair_max:
                        pair_max = span
            mrr = comp.minimum_rotated_rectangle
            if isinstance(mrr, Polygon) and len(mrr.exterior.coords) >= 4:
                coords = list(mrr.exterior.coords)
                edge1 = Point(coords[0]).distance(Point(coords[1]))
                edge2 = Point(coords[1]).distance(Point(coords[2]))
                max_span_bound = max(edge1, edge2)
                pair_max = min(pair_max, max_span_bound)
            if pair_max > max_bridge:
                max_bridge = pair_max
        else:
            if comp.boundary.length > 1e-6 and touch.length >= 0.75 * comp.boundary.length:
                mrr = comp.minimum_rotated_rectangle
                if isinstance(mrr, Polygon) and len(mrr.exterior.coords) >= 4:
                    coords = list(mrr.exterior.coords)
                    edge1 = float(Point(coords[0]).distance(Point(coords[1])))
                    edge2 = float(Point(coords[1]).distance(Point(coords[2])))
                    enclosed_span = min(edge1, edge2) + 2.0 * max(0.05, reach)
                    if enclosed_span > max_bridge:
                        max_bridge = enclosed_span
            else:
                ext_coords = list(comp.exterior.coords)
                if ext_coords:
                    cant_reach = max(float(Point(pt).distance(touch)) for pt in ext_coords)
                    if cant_reach > max_cantilever:
                        max_cantilever = cant_reach

    return (max_bridge, max_cantilever)


def compute_com(mesh: trimesh.Trimesh) -> tuple[float, float, float]:
    """Return 3D center of mass in CAD mm (watertight tetrahedral integral with safe fallback)."""
    try:
        com = np.asarray(mesh.center_mass, dtype=np.float64)
        if com.shape == (3,) and np.all(np.isfinite(com)):
            return (float(com[0]), float(com[1]), float(com[2]))
    except Exception:
        pass
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    mean = verts.mean(axis=0)
    return (float(mean[0]), float(mean[1]), float(mean[2]))


def dedupe_points_3d(points: list[Vec3], tol_mm: float = 2.0, limit: int = 32) -> list[Vec3]:
    """Spatially deduplicate 3D diagnostic coordinates to keep JSON reports compact."""
    kept: list[Vec3] = []
    tol_sq = tol_mm * tol_mm
    for pt in points:
        if len(kept) >= limit:
            break
        if all(
            (pt[0] - k[0]) ** 2 + (pt[1] - k[1]) ** 2 + (pt[2] - k[2]) ** 2 > tol_sq
            for k in kept
        ):
            kept.append((round(pt[0], 2), round(pt[1], 2), round(pt[2], 2)))
    return kept


def analyze_z_slices(
    mesh: trimesh.Trimesh,
    manifold: manifold3d.Manifold | None,
    *,
    z_min_mm: float,
    z_max_mm: float,
    material: str,
    profile: CalibrationProfile,
    slice_step_mm: float = 0.4,
    bed_band_z_mm: float = BED_FOOTPRINT_Z_MAX_MM,
) -> ZSliceCheckResult:
    """Slice ``manifold`` along Z and analyze wall thickness, islands, bridges, and cantilevers."""
    mat_id = normalize_material_id(material)
    safe_angle_deg, _ = get_overhang_thresholds(mat_id, profile=profile)
    wall_target_mm = get_min_wall_mm(mat_id, profile=profile)
    bridge_limit_mm = get_bridge_limit_mm(mat_id, profile=profile)
    wall_hard_fail_mm, wall_warn_mm = resolve_wall_thresholds_mm(profile)
    min_slot_gap_mm = resolve_min_slot_gap_mm(mat_id, profile)

    slices: list[tuple[float, BaseGeometry]] = []
    if manifold is not None:
        z_levels = build_slice_heights(mesh, z_min_mm, z_max_mm, slice_step_mm=slice_step_mm)
        for z in z_levels:
            cs = manifold.slice(z)
            geom = cross_section_to_shapely(cs)
            slices.append((z, geom))

    raw_fail: list[tuple[float, Polygon]] = []
    raw_warn: list[tuple[float, Polygon]] = []
    raw_target: list[tuple[float, Polygon]] = []
    raw_narrow_slots: list[tuple[float, Polygon]] = []
    slice_geom_by_z: dict[float, BaseGeometry] = {}
    floating_islands: list[FloatingIsland] = []
    max_bridge_span_mm = 0.0
    max_cantilever_mm = 0.0

    # Whole part starting above bed band
    if z_min_mm > bed_band_z_mm and slices:
        first_z, first_geom = slices[0]
        for comp in iter_polygons(first_geom):
            c = comp.centroid
            floating_islands.append(
                FloatingIsland(
                    layer_z_mm=round(z_min_mm, 3),
                    centroid_cad_mm=(round(float(c.x), 3), round(float(c.y), 3), round(first_z, 3)),
                    area_mm2=round(float(comp.area), 3),
                )
            )

    height_span = max(0.0, z_max_mm - z_min_mm)
    eff_step = _effective_slice_step_mm(
        height_span, slice_step_mm=slice_step_mm, max_slices=DEFAULT_MAX_SLICES
    )
    max_bridge_dz = max(2.0, 1.5 * eff_step)

    prev_z: float | None = None
    prev_geom: BaseGeometry | None = None
    prev_slot_sig: tuple[float, float, float, float, float, float, int, int] | None = None
    prev_slot_geom: BaseGeometry | None = None
    prev_slot_polys: list[Polygon] = []
    for z, geom in slices:
        if not geom.is_empty:
            slice_geom_by_z[z] = geom
            for p in morphological_thin_regions(geom, wall_hard_fail_mm):
                raw_fail.append((z, p))
            for p in morphological_thin_regions(geom, wall_warn_mm):
                raw_warn.append((z, p))
            for p in morphological_thin_regions(geom, wall_target_mm):
                raw_target.append((z, p))

            # Reuse existing Z-slice polygons for 2D narrow flex-slot detection (cache prismatic)
            sig = _slice_signature(geom)
            reuse_prev_slots = False
            if sig is not None and sig == prev_slot_sig and prev_slot_geom is not None:
                try:
                    if float(geom.symmetric_difference(prev_slot_geom).area) <= 1e-4:
                        reuse_prev_slots = True
                except Exception:
                    reuse_prev_slots = False
            if reuse_prev_slots:
                slot_polys = prev_slot_polys
            else:
                slot_polys = detect_narrow_slots_2d(geom, min_slot_gap_mm)
                prev_slot_sig = sig
                prev_slot_geom = geom
                prev_slot_polys = slot_polys
            for sp in slot_polys:
                raw_narrow_slots.append((z, sp))

        if prev_geom is not None and prev_z is not None and not geom.is_empty:
            if z > z_min_mm + bed_band_z_mm:
                prev_tol = prev_geom.buffer(0.05) if not prev_geom.is_empty else Polygon()
                for comp in iter_polygons(geom):
                    if comp.area < 0.05:
                        continue
                    if prev_tol.is_empty or not comp.intersects(prev_tol):
                        c = comp.centroid
                        pt_3d = (round(float(c.x), 3), round(float(c.y), 3), round(float(z), 3))
                        already_logged = any(
                            abs(fi.centroid_cad_mm[0] - pt_3d[0]) < 1.0
                            and abs(fi.centroid_cad_mm[1] - pt_3d[1]) < 1.0
                            and abs(fi.layer_z_mm - z) < 0.6
                            for fi in floating_islands
                        )
                        if not already_logged:
                            floating_islands.append(
                                FloatingIsland(
                                    layer_z_mm=round(float(z), 3),
                                    centroid_cad_mm=pt_3d,
                                    area_mm2=round(float(comp.area), 3),
                                )
                            )

            dz = z - prev_z
            if 0.0 < dz <= max_bridge_dz and not prev_geom.is_empty:
                b_span, cant = measure_bridges_and_cantilevers(prev_geom, geom, dz, safe_angle_deg)
                if b_span > max_bridge_span_mm:
                    max_bridge_span_mm = b_span
                if cant > max_cantilever_mm:
                    max_cantilever_mm = cant

        prev_z = z
        prev_geom = geom

    # Vertical-persistence filter: reject single-slice < 1.5 mm^2 grazing chamfer/crest slivers
    max_z_gap = max(1.5, 2.2 * eff_step)
    eff_min_z_span = (
        min(MIN_PERSISTENT_THIN_Z_SPAN_MM, max(0.15, height_span * 0.5))
        if height_span > 0.0
        else MIN_PERSISTENT_THIN_Z_SPAN_MM
    )

    kept_fail = filter_persistent_thin_regions(
        raw_fail, min_z_span_mm=eff_min_z_span, max_z_gap_mm=max_z_gap
    )
    kept_warn = filter_persistent_thin_regions(
        raw_warn, min_z_span_mm=eff_min_z_span, max_z_gap_mm=max_z_gap
    )
    kept_target = filter_persistent_thin_regions(
        raw_target, min_z_span_mm=eff_min_z_span, max_z_gap_mm=max_z_gap
    )
    # Narrow 2D flex slots must persist vertically across >= 2 slices (min_single_area_mm2=inf
    # prevents single-slice 43-45 deg roof-ridge peaks of teardrops/keyholes/vaults from firing).
    kept_slots = filter_persistent_thin_regions(
        raw_narrow_slots,
        min_single_area_mm2=math.inf,
        min_z_span_mm=eff_min_z_span,
        max_z_gap_mm=max_z_gap,
    )

    def _ordered_candidate_geoms(kept: list[tuple[float, Polygon]]) -> list[BaseGeometry]:
        if not kept:
            return []
        unique_zs = sorted({z for z, _ in kept})
        # Prefer interior slices of persistent runs first so transition slivers do not bias width
        mid = len(unique_zs) // 2
        reordered = unique_zs[mid:] + list(reversed(unique_zs[:mid]))
        return [slice_geom_by_z[z] for z in reordered if z in slice_geom_by_z]

    hard_fail_count = len(kept_fail)
    warn_count = len(kept_warn)
    below_target_count = len(kept_target)
    fail_geoms = _ordered_candidate_geoms(kept_fail)
    warn_geoms = _ordered_candidate_geoms(kept_warn)
    target_geoms = _ordered_candidate_geoms(kept_target)

    raw_thin_pts: list[Vec3] = []
    for kept_group in (kept_fail, kept_warn, kept_target):
        for z, p in kept_group:
            pt = p.representative_point()
            raw_thin_pts.append((float(pt.x), float(pt.y), float(z)))

    min_detected_mm = estimate_min_wall_mm(
        slices,
        fail_geoms=fail_geoms,
        warn_geoms=warn_geoms,
        target_geoms=target_geoms,
        target_mm=wall_target_mm,
        hard_fail_mm=wall_hard_fail_mm,
        warn_mm=wall_warn_mm,
    )
    thin_pts_dedup = dedupe_points_3d(raw_thin_pts, tol_mm=2.0, limit=32)

    walls = WallThicknessSummary(
        min_detected_mm=min_detected_mm,
        hard_fail_count=hard_fail_count,
        warn_count=warn_count,
        below_target_count=below_target_count,
        target_mm=wall_target_mm,
        sample_layers_checked=len(slices),
        thin_regions_cad_mm=thin_pts_dedup,
    )

    findings: list[QAFinding] = []
    if hard_fail_count > 0:
        findings.append(
            QAFinding(
                code="THIN_WALL_HARD_FAIL",
                severity=Severity.FAIL,
                message=(
                    f"Detected {hard_fail_count} slice regions thinner than "
                    f"{wall_hard_fail_mm:.2f} mm (min detected {min_detected_mm or 0.0:.2f} mm); "
                    f"unprintable on {profile.nozzle_diameter_mm:g} mm nozzle."
                ),
                location_cad_mm=thin_pts_dedup[0] if thin_pts_dedup else None,
                metric_value=min_detected_mm,
                threshold_value=wall_hard_fail_mm,
                suggestion=f"Thicken wall features to >= {wall_target_mm:.1f} mm.",
            )
        )
    elif warn_count > 0:
        findings.append(
            QAFinding(
                code="THIN_WALL_WARN",
                severity=Severity.WARN,
                message=(
                    f"Detected {warn_count} slice regions thinner than {wall_warn_mm:.2f} mm "
                    f"(2-perimeter floor; min detected {min_detected_mm or 0.0:.2f} mm)."
                ),
                location_cad_mm=thin_pts_dedup[0] if thin_pts_dedup else None,
                metric_value=min_detected_mm,
                threshold_value=wall_warn_mm,
                suggestion=f"Increase structural walls to >= {wall_target_mm:.1f} mm for {mat_id}.",
            )
        )
    elif below_target_count > 0:
        findings.append(
            QAFinding(
                code="THIN_WALL_BELOW_TARGET",
                severity=Severity.INFO,
                message=(
                    f"Detected {below_target_count} slice regions below structural target "
                    f"{wall_target_mm:.1f} mm for {mat_id} "
                    f"(min detected {min_detected_mm or 0.0:.2f} mm)."
                ),
                location_cad_mm=thin_pts_dedup[0] if thin_pts_dedup else None,
                metric_value=min_detected_mm,
                threshold_value=wall_target_mm,
                suggestion=(
                    f"Consider thickening structural features to >= {wall_target_mm:.1f} mm "
                    f"for {mat_id}."
                ),
            )
        )

    for island in floating_islands:
        findings.append(
            QAFinding(
                code="FLOATING_ISLAND",
                severity=Severity.FAIL,
                message=(
                    f"Unsupported floating island ({island.area_mm2:.2f} mm^2) starts in mid-air "
                    f"at ({island.centroid_cad_mm[0]:.1f}, {island.centroid_cad_mm[1]:.1f}, "
                    f"{island.layer_z_mm:.2f}) mm."
                ),
                location_cad_mm=island.centroid_cad_mm,
                metric_value=island.area_mm2,
                suggestion=(
                    "Connect feature to build plate/main body, reorient, or add explicit supports."
                ),
            )
        )

    if max_bridge_span_mm > bridge_limit_mm:
        findings.append(
            QAFinding(
                code="BRIDGE_SPAN_WARN",
                severity=Severity.WARN,
                message=(
                    f"Unsupported bridge span {max_bridge_span_mm:.1f} mm exceeds "
                    f"{bridge_limit_mm:.1f} mm recommended limit for {mat_id}."
                ),
                metric_value=round(max_bridge_span_mm, 2),
                threshold_value=bridge_limit_mm,
                suggestion="Add intermediate ribs, 45-deg chamfers, or tree supports.",
            )
        )

    if max_cantilever_mm > CANTILEVER_MAX_MM:
        findings.append(
            QAFinding(
                code="CANTILEVER_WARN",
                severity=Severity.WARN,
                message=(
                    f"Unsupported cantilever {max_cantilever_mm:.1f} mm exceeds "
                    f"{CANTILEVER_MAX_MM:.1f} mm threshold."
                ),
                metric_value=round(max_cantilever_mm, 2),
                threshold_value=CANTILEVER_MAX_MM,
                suggestion="Add a 45-deg gusset/chamfer underneath or reorient the part.",
            )
        )

    narrow_slot_summaries: list[NarrowSlotSummary] = []
    if kept_slots:
        # Deduplicate spatially across Z while preserving the narrowest slot diagnostics
        slot_candidates: list[NarrowSlotSummary] = []
        for z_slot, sp in kept_slots:
            est_w = _estimate_slot_width_mm(sp, min_slot_gap_mm)
            if est_w >= min_slot_gap_mm:
                continue
            rp = sp.representative_point()
            slot_candidates.append(
                NarrowSlotSummary(
                    z_mm=round(float(z_slot), 3),
                    estimated_width_mm=est_w,
                    area_mm2=round(float(sp.area), 3),
                    location_cad_mm=(
                        round(float(rp.x), 3),
                        round(float(rp.y), 3),
                        round(float(z_slot), 3),
                    ),
                )
            )
        if slot_candidates:
            slot_candidates.sort(
                key=lambda s: (s.estimated_width_mm, -s.area_mm2, s.z_mm)
            )
            narrow_slot_summaries = slot_candidates[:32]
            worst = narrow_slot_summaries[0]
            findings.append(
                QAFinding(
                    code="NARROW_SLOT_FUSION_RISK",
                    severity=Severity.WARN,
                    message=(
                        f"Detected {len(slot_candidates)} narrow 2D air slot/flex gap region(s) "
                        f"below {min_slot_gap_mm:.2f} mm FDM clearance "
                        f"(narrowest ~{worst.estimated_width_mm:.2f} mm at Z={worst.z_mm:.2f} mm, "
                        f"XY=({worst.location_cad_mm[0]:.1f}, {worst.location_cad_mm[1]:.1f}) mm); "
                        f"risk of bead fusion on {profile.nozzle_diameter_mm:g} mm nozzle."
                    ),
                    location_cad_mm=worst.location_cad_mm,
                    metric_value=worst.estimated_width_mm,
                    threshold_value=min_slot_gap_mm,
                    suggestion=(
                        f"Widen compliant flex slots / air gaps to >= {min_slot_gap_mm:.2f} mm "
                        f"(>= 0.50 mm recommended for {profile.nozzle_diameter_mm:g} mm nozzle) "
                        "or verify sliced toolpaths with G-code PIP QA."
                    ),
                )
            )

    return ZSliceCheckResult(
        slices=slices,
        walls=walls,
        floating_islands=floating_islands,
        max_bridge_span_mm=max_bridge_span_mm,
        max_cantilever_mm=max_cantilever_mm,
        findings=findings,
        narrow_slots=narrow_slot_summaries,
    )


def _manifold_solid_to_trimesh(solid: manifold3d.Manifold) -> trimesh.Trimesh:
    """Convert a single decomposed ``manifold3d.Manifold`` into a ``trimesh.Trimesh``."""
    m_out = solid.to_mesh()
    verts = np.asarray(m_out.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(m_out.tri_verts, dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _evaluate_solid_stability(
    solid_index: int,
    solid_mesh: trimesh.Trimesh,
    solid_manifold: manifold3d.Manifold | None,
    *,
    z_min_mm: float,
    height_mm: float,
    bed_band_z_mm: float,
) -> tuple[SolidStabilitySummary, BaseGeometry, BaseGeometry, Vec3]:
    """Evaluate tipping stability and brim criteria for a single connected solid."""
    if solid_manifold is not None and abs(z_min_mm) <= bed_band_z_mm and height_mm > 1e-6:
        foot_z = z_min_mm + min(0.10, max(0.02, height_mm * 0.2))
        footprint_geom: BaseGeometry = cross_section_to_shapely(solid_manifold.slice(foot_z))
    else:
        footprint_geom = Polygon()

    bed_area = float(footprint_geom.area) if not footprint_geom.is_empty else 0.0
    hull_geom: BaseGeometry = footprint_geom.convex_hull if bed_area > 1e-6 else Polygon()

    com_cad = compute_com(solid_mesh)
    com_2d = Point(com_cad[0], com_cad[1])
    com_inside = bool(
        not hull_geom.is_empty and hull_geom.area > 1e-6 and hull_geom.covers(com_2d)
    )

    support_radius_mm = 0.0
    aspect_ratio: float | None = None
    if com_inside:
        support_radius_mm = max(0.0, float(com_2d.distance(hull_geom.boundary)))
        if support_radius_mm > 1e-6:
            ratio = height_mm / support_radius_mm
            if math.isfinite(ratio):
                aspect_ratio = round(ratio, 3)

    auto_brim_recommended = bool(
        (not com_inside)
        or (bed_area < AUTO_BRIM_MIN_FOOTPRINT_MM2)
        or (aspect_ratio is not None and aspect_ratio > AUTO_BRIM_MAX_ASPECT_RATIO)
    )

    solid_summary = SolidStabilitySummary(
        solid_index=solid_index,
        bed_contact_area_mm2=round(bed_area, 3),
        height_mm=round(max(0.0, height_mm), 3),
        support_radius_mm=round(support_radius_mm, 3),
        aspect_ratio=aspect_ratio,
        com_inside_support_hull=com_inside,
        auto_brim_recommended=auto_brim_recommended,
    )
    com_rounded: Vec3 = (
        round(com_cad[0], 3),
        round(com_cad[1], 3),
        round(com_cad[2], 3),
    )
    return solid_summary, footprint_geom, hull_geom, com_rounded


def _resolve_extruder_clearance_radius_mm() -> float:
    for attr in (
        "P2S_EXTRUDER_CLEARANCE_RADIUS_MM",
        "EXTRUDER_CLEARANCE_RADIUS_MM",
        "extruder_clearance_radius_mm",
    ):
        val = getattr(_harness_config, attr, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0.0:
            return float(val)
    return DEFAULT_P2S_EXTRUDER_CLEARANCE_RADIUS_MM


def _solid_supported_from_below(
    solid_idx: int,
    solid_m: manifold3d.Manifold,
    solid_bb: tuple[float, float, float, float, float, float],
    all_solids: list[tuple[manifold3d.Manifold, tuple[float, float, float, float, float, float]]],
) -> bool:
    """Return True if another disconnected solid physically supports ``solid_m`` from below."""
    xmin, ymin, zmin, xmax, ymax, zmax = solid_bb
    height = max(0.0, zmax - zmin)
    foot_z = zmin + min(0.10, max(0.02, height * 0.2))
    bottom_geom: BaseGeometry | None = None
    for other_idx, (other_m, other_bb) in enumerate(all_solids):
        if other_idx == solid_idx:
            continue
        o_xmin, o_ymin, o_zmin, o_xmax, o_ymax, o_zmax = other_bb
        if o_zmax < zmin - 0.25 or o_zmin >= zmin - 0.02:
            continue
        if o_xmax < xmin - 0.15 or o_xmin > xmax + 0.15:
            continue
        if o_ymax < ymin - 0.15 or o_ymin > ymax + 0.15:
            continue
        if bottom_geom is None:
            try:
                bottom_geom = cross_section_to_shapely(solid_m.slice(foot_z))
            except Exception:
                bottom_geom = box(xmin, ymin, xmax, ymax)
        if bottom_geom.is_empty:
            continue
        probe_z = min(o_zmax - 0.02, max(o_zmin + 0.02, zmin - 0.05))
        try:
            other_geom = cross_section_to_shapely(other_m.slice(probe_z))
        except Exception:
            other_geom = box(o_xmin, o_ymin, o_xmax, o_ymax)
        if not other_geom.is_empty and bottom_geom.intersects(other_geom.buffer(0.15)):
            return True
    return False


def analyze_stability(
    mesh: trimesh.Trimesh,
    manifold: manifold3d.Manifold | None,
    *,
    z_min_mm: float,
    height_mm: float,
    bed_band_z_mm: float = BED_FOOTPRINT_Z_MAX_MM,
    profile: CalibrationProfile | None = None,
) -> StabilityCheckResult:
    """Compute bed contact footprint, convex support hull, CoM stability, and brim advisory.

    On multi-body plates (``len(manifold.decompose()) > 1``), evaluates each disconnected
    solid independently so tall or tipping parts cannot hide behind wide neighboring solids,
    populating ``StabilitySummary.per_solid`` and emitting explicit ``FLOATING_SOLID`` and
    multi-solid ``PRINT_BY_OBJECT_CLEARANCE`` advisories.
    """
    cal = profile or default_calibration_profile()
    decomposed: list[manifold3d.Manifold] = []
    if manifold is not None:
        try:
            raw_solids = [s for s in manifold.decompose() if not s.is_empty()]
            if raw_solids:
                # Deterministic ordering by spatial bbox min then descending volume
                def _solid_sort_key(sol: manifold3d.Manifold) -> tuple[float, float, float, float]:
                    bb = sol.bounding_box()
                    return (
                        round(float(bb[0]), 2),
                        round(float(bb[1]), 2),
                        round(float(bb[2]), 2),
                        -round(float(sol.volume()), 2),
                    )

                decomposed = sorted(raw_solids, key=_solid_sort_key)
        except Exception:
            decomposed = []

    if len(decomposed) <= 1:
        single_summary, footprint_geom, hull_geom, com_rounded = _evaluate_solid_stability(
            0,
            mesh,
            manifold,
            z_min_mm=z_min_mm,
            height_mm=height_mm,
            bed_band_z_mm=bed_band_z_mm,
        )
        per_solid = [single_summary] if manifold is not None else []
        summary = StabilitySummary(
            bed_contact_area_mm2=single_summary.bed_contact_area_mm2,
            com_cad_mm=com_rounded,
            com_inside_support_hull=single_summary.com_inside_support_hull,
            min_hull_radius_mm=single_summary.support_radius_mm,
            height_to_radius_ratio=single_summary.aspect_ratio,
            auto_brim_recommended=single_summary.auto_brim_recommended,
            per_solid=per_solid,
        )

        findings: list[QAFinding] = []
        if z_min_mm > bed_band_z_mm:
            findings.append(
                QAFinding(
                    code="FLOATING_SOLID",
                    severity=Severity.FAIL,
                    message=(
                        f"Solid #0 starts in mid-air at Z_min={z_min_mm:.2f} mm "
                        f"(> {bed_band_z_mm:.2f} mm bed band) with no support from below."
                    ),
                    location_cad_mm=(com_rounded[0], com_rounded[1], round(z_min_mm, 3)),
                    metric_value=round(z_min_mm, 3),
                    threshold_value=bed_band_z_mm,
                    suggestion="Seat geometry on the build plate (Z_min = 0.0 mm).",
                )
            )
        if not single_summary.com_inside_support_hull:
            findings.append(
                QAFinding(
                    code="COM_OUTSIDE_SUPPORT_HULL",
                    severity=Severity.FAIL,
                    message=(
                        f"Projected 3D Center of Mass ({com_rounded[0]:.1f}, "
                        f"{com_rounded[1]:.1f}) mm lies outside bed support convex hull "
                        f"(contact area {single_summary.bed_contact_area_mm2:.1f} mm^2); "
                        "part will tip over."
                    ),
                    location_cad_mm=com_rounded,
                    metric_value=single_summary.bed_contact_area_mm2,
                    suggestion=(
                        "Reorient part onto a wider flat face, add a base flange, "
                        "or split geometry."
                    ),
                )
            )
        elif single_summary.auto_brim_recommended:
            findings.append(
                QAFinding(
                    code="AUTO_BRIM_RECOMMENDED",
                    severity=Severity.WARN,
                    message=(
                        f"Auto-brim recommended (bed contact area "
                        f"{single_summary.bed_contact_area_mm2:.1f} mm^2, "
                        f"H/r_min={single_summary.aspect_ratio})."
                    ),
                    metric_value=single_summary.bed_contact_area_mm2,
                    threshold_value=AUTO_BRIM_MIN_FOOTPRINT_MM2,
                    suggestion="Enable 5 mm outer brim (0.1 mm gap) in Bambu Studio.",
                )
            )

        return StabilityCheckResult(
            footprint_geom=footprint_geom,
            hull_geom=hull_geom,
            summary=summary,
            findings=findings,
        )

    # Multi-solid plate: evaluate each connected body independently
    per_solid_summaries: list[SolidStabilitySummary] = []
    solid_coms: list[Vec3] = []
    solid_bboxes: list[tuple[float, float, float, float, float, float]] = []
    solid_xy_hulls: list[BaseGeometry] = []
    non_empty_footprints: list[BaseGeometry] = []
    non_empty_hulls: list[BaseGeometry] = []

    for s_idx, solid_m in enumerate(decomposed):
        solid_mesh = _manifold_solid_to_trimesh(solid_m)
        bb_raw = solid_m.bounding_box()
        bb_tuple = (
            float(bb_raw[0]),
            float(bb_raw[1]),
            float(bb_raw[2]),
            float(bb_raw[3]),
            float(bb_raw[4]),
            float(bb_raw[5]),
        )
        solid_bboxes.append(bb_tuple)
        s_z_min = bb_tuple[2]
        s_height = max(0.0, bb_tuple[5] - s_z_min)
        s_sum, s_foot, s_hull, s_com = _evaluate_solid_stability(
            s_idx,
            solid_mesh,
            solid_m,
            z_min_mm=s_z_min,
            height_mm=s_height,
            bed_band_z_mm=bed_band_z_mm,
        )
        per_solid_summaries.append(s_sum)
        solid_coms.append(s_com)
        if not s_foot.is_empty:
            non_empty_footprints.append(s_foot)
        if not s_hull.is_empty:
            non_empty_hulls.append(s_hull)
        verts_xy = np.asarray(solid_mesh.vertices[:, :2], dtype=np.float64)
        if len(verts_xy) >= 3:
            xy_hull = MultiPoint(verts_xy).convex_hull
        else:
            xy_hull = box(bb_tuple[0], bb_tuple[1], bb_tuple[3], bb_tuple[4])
        solid_xy_hulls.append(xy_hull)

    footprint_geom = (
        shapely.unary_union(non_empty_footprints) if non_empty_footprints else Polygon()
    )
    hull_geom = shapely.unary_union(non_empty_hulls) if non_empty_hulls else Polygon()

    total_bed_area = round(sum(s.bed_contact_area_mm2 for s in per_solid_summaries), 3)
    all_com_inside = all(s.com_inside_support_hull for s in per_solid_summaries)
    worst_radius = round(min(s.support_radius_mm for s in per_solid_summaries), 3)
    valid_ratios = [s.aspect_ratio for s in per_solid_summaries if s.aspect_ratio is not None]
    worst_aspect: float | None = max(valid_ratios) if (all_com_inside and valid_ratios) else None
    any_brim = any(s.auto_brim_recommended for s in per_solid_summaries)

    tipping_solids = [
        (s, solid_coms[s.solid_index])
        for s in per_solid_summaries
        if not s.com_inside_support_hull
    ]
    whole_com = compute_com(mesh)
    report_com: Vec3 = (
        tipping_solids[0][1]
        if tipping_solids
        else (round(whole_com[0], 3), round(whole_com[1], 3), round(whole_com[2], 3))
    )

    summary = StabilitySummary(
        bed_contact_area_mm2=total_bed_area,
        com_cad_mm=report_com,
        com_inside_support_hull=all_com_inside,
        min_hull_radius_mm=worst_radius,
        height_to_radius_ratio=worst_aspect,
        auto_brim_recommended=any_brim,
        per_solid=per_solid_summaries,
    )

    findings = []

    # Explicit per-solid floating check for disconnected solids with z_min > bed_band_z_mm
    solids_with_bb = list(zip(decomposed, solid_bboxes, strict=True))
    for s_idx, (solid_m, s_bb) in enumerate(solids_with_bb):
        s_z_min = s_bb[2]
        if s_z_min > bed_band_z_mm and not _solid_supported_from_below(
            s_idx, solid_m, s_bb, solids_with_bb
        ):
            s_com = solid_coms[s_idx]
            findings.append(
                QAFinding(
                    code="FLOATING_SOLID",
                    severity=Severity.FAIL,
                    message=(
                        f"Disconnected solid #{s_idx} starts in mid-air at "
                        f"Z_min={s_z_min:.2f} mm (> {bed_band_z_mm:.2f} mm) "
                        f"at ({s_com[0]:.1f}, {s_com[1]:.1f}, {s_z_min:.2f}) mm "
                        "with no support from below."
                    ),
                    location_cad_mm=(s_com[0], s_com[1], round(s_z_min, 3)),
                    metric_value=round(s_z_min, 3),
                    threshold_value=bed_band_z_mm,
                    suggestion=(
                        "Seat the disconnected solid onto Z=0.0 mm or merge it into the main body."
                    ),
                )
            )

    for tip_solid, tip_com in tipping_solids:
        findings.append(
            QAFinding(
                code="COM_OUTSIDE_SUPPORT_HULL",
                severity=Severity.FAIL,
                message=(
                    f"Solid #{tip_solid.solid_index} projected 3D Center of Mass "
                    f"({tip_com[0]:.1f}, {tip_com[1]:.1f}) mm lies outside its bed support "
                    f"convex hull (contact area {tip_solid.bed_contact_area_mm2:.1f} mm^2); "
                    "part will tip over."
                ),
                location_cad_mm=tip_com,
                metric_value=tip_solid.bed_contact_area_mm2,
                suggestion=(
                    "Reorient the unstable solid onto a wider flat face, add a base flange, "
                    "or split geometry."
                ),
            )
        )

    brim_solids = [
        (s, solid_coms[s.solid_index])
        for s in per_solid_summaries
        if s.com_inside_support_hull and s.auto_brim_recommended
    ]
    if brim_solids:
        worst_brim_solid, worst_brim_com = max(
            brim_solids,
            key=lambda pair: (
                pair[0].aspect_ratio if pair[0].aspect_ratio is not None else -1.0,
                -pair[0].bed_contact_area_mm2,
            ),
        )
        brim_ids = ", ".join(f"#{s.solid_index}" for s, _ in brim_solids)
        findings.append(
            QAFinding(
                code="AUTO_BRIM_RECOMMENDED",
                severity=Severity.WARN,
                message=(
                    f"Auto-brim recommended for {len(brim_solids)}/{len(per_solid_summaries)} "
                    f"plate solid(s) ({brim_ids}); worst solid #{worst_brim_solid.solid_index} "
                    f"has contact area {worst_brim_solid.bed_contact_area_mm2:.1f} mm^2, "
                    f"H/r_min={worst_brim_solid.aspect_ratio}."
                ),
                location_cad_mm=worst_brim_com,
                metric_value=worst_brim_solid.bed_contact_area_mm2,
                threshold_value=AUTO_BRIM_MIN_FOOTPRINT_MM2,
                suggestion="Enable 5 mm outer brim (0.1 mm gap) in Bambu Studio.",
            )
        )

    # Multi-solid Print-by-Object clearance advisory against P2S 72 mm toolhead radius
    clearance_radius_mm = _resolve_extruder_clearance_radius_mm()
    min_pair_dist = float("inf")
    closest_pair = (0, 1)
    for i in range(len(solid_xy_hulls)):
        for j in range(i + 1, len(solid_xy_hulls)):
            dist = float(solid_xy_hulls[i].distance(solid_xy_hulls[j]))
            if dist < min_pair_dist:
                min_pair_dist = dist
                closest_pair = (i, j)
    if math.isfinite(min_pair_dist):
        bx, by, _ = cal.build_volume_mm
        plate_area_mm2 = max(1.0, bx * by)
        union_xy_area = float(shapely.unary_union(solid_xy_hulls).area)
        util_pct = round(100.0 * union_xy_area / plate_area_mm2, 1)
        ci, cj = closest_pair
        mid_loc: Vec3 = (
            round(0.5 * (solid_coms[ci][0] + solid_coms[cj][0]), 3),
            round(0.5 * (solid_coms[ci][1] + solid_coms[cj][1]), 3),
            round(max(0.0, z_min_mm), 3),
        )
        if min_pair_dist < clearance_radius_mm:
            findings.append(
                QAFinding(
                    code="PRINT_BY_OBJECT_CLEARANCE",
                    severity=Severity.WARN,
                    message=(
                        f"Multi-solid plate ({len(decomposed)} solids, {util_pct:.1f}% of "
                        f"{bx:g}x{by:g} mm bed): minimum pairwise XY clearance is "
                        f"{min_pair_dist:.1f} mm (solids #{ci}/#{cj}) < "
                        f"{clearance_radius_mm:.1f} mm {cal.printer_model} toolhead radius. "
                        "Print-by-Object will collide (-63); use 'by layer' or separate objects."
                    ),
                    location_cad_mm=mid_loc,
                    metric_value=round(min_pair_dist, 2),
                    threshold_value=clearance_radius_mm,
                    suggestion=(
                        "Slice with print_sequence='by layer', group close same-color objects, "
                        f"or space distinct objects >= {clearance_radius_mm:.0f} mm in XY for "
                        "Print by Object."
                    ),
                )
            )
        else:
            findings.append(
                QAFinding(
                    code="PRINT_BY_OBJECT_CLEARANCE",
                    severity=Severity.INFO,
                    message=(
                        f"Multi-solid plate ({len(decomposed)} solids, {util_pct:.1f}% of "
                        f"{bx:g}x{by:g} mm bed): minimum pairwise XY clearance is "
                        f"{min_pair_dist:.1f} mm >= {clearance_radius_mm:.1f} mm "
                        f"{cal.printer_model} toolhead radius (Print-by-Object XY spacing OK)."
                    ),
                    location_cad_mm=mid_loc,
                    metric_value=round(min_pair_dist, 2),
                    threshold_value=clearance_radius_mm,
                )
            )

    return StabilityCheckResult(
        footprint_geom=footprint_geom,
        hull_geom=hull_geom,
        summary=summary,
        findings=findings,
    )


__all__ = [
    "DEFAULT_MAX_SLICES",
    "DEFAULT_MIN_SLOT_GAP_MM",
    "DEFAULT_P2S_EXTRUDER_CLEARANCE_RADIUS_MM",
    "DEFAULT_PURGE_EXCLUSION_Y_MM",
    "DEFAULT_SLICE_RESERVE",
    "DEFAULT_WRAPPING_EXCLUDE_RECT_MM",
    "MAX_HORIZONTAL_LEVELS",
    "MIN_SLOT_AREA_MM2",
    "MIN_SLOT_CONTACT_RATIO",
    "MIN_SLOT_CORE_AREA_MM2",
    "MIN_SLOT_LONG_DIM_MM",
    "OVERHANG_HIGH_RISK_MIN_AREA_MM2",
    "OVERHANG_WARN_MIN_AREA_MM2",
    "PLATE_BOUNDS_TOL_MM",
    "SLOT_CORE_EROSION_MM",
    "SLOT_GAP_EPS_MM",
    "BRepStepCheckResult",
    "CutterZoneCheckResult",
    "EnvelopeCheckResult",
    "NarrowSlotSummary",
    "OverhangCheckResult",
    "StabilityCheckResult",
    "ZSliceCheckResult",
    "analyze_envelope_and_cutter",
    "analyze_overhangs",
    "analyze_stability",
    "analyze_z_slices",
    "build_slice_heights",
    "check_brep_step",
    "check_cutter_zone_intersection",
    "check_purge_zone_intersection",
    "check_wrapping_zone_intersection",
    "compute_com",
    "count_mesh_solids",
    "dedupe_points_3d",
    "detect_narrow_slots_2d",
    "estimate_min_wall_mm",
    "measure_bridges_and_cantilevers",
    "resolve_min_slot_gap_mm",
    "resolve_purge_exclusion_y_mm",
    "resolve_wall_thresholds_mm",
    "resolve_wrapping_exclude_rect_mm",
]
