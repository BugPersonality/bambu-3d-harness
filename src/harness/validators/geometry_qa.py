"""Tier 1 deterministic CAD, mesh, and 2D Z-slice FDM geometry QA validator.

Performs hard physics-grounded checks for Bambu Lab P2S (0.4 mm hardened nozzle,
256^3 mm build volume, 245x245x250 mm safe AMS envelope, 18x28 mm front-left cutter
exclusion zone) and emits a strict :class:`harness.contracts.GeometryQAReport`
plus a fast (<200 ms) Pillow diagnostic map ``renders/sheet4_footprint.png``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import build123d as bd
import manifold3d
import numpy as np
import shapely
import trimesh
from OCP.BRepCheck import BRepCheck_Analyzer
from PIL import Image, ImageDraw
from shapely.geometry import (
    GeometryCollection,
    MultiPolygon,
    Point,
    Polygon,
    box,
)
from shapely.geometry.base import BaseGeometry

from harness.cad_lib.export import compute_file_sha256, gltf_to_cad_points, load_mesh_file
from harness.cad_lib.profiles import (
    get_bridge_limit_mm,
    get_min_wall_mm,
    get_overhang_thresholds,
    has_incompatible_monolithic_materials,
    load_calibration_profile,
    normalize_material_id,
)
from harness.config import (
    AUTO_BRIM_MAX_ASPECT_RATIO,
    AUTO_BRIM_MIN_FOOTPRINT_MM2,
    BED_FOOTPRINT_Z_MAX_MM,
    BUILD_VOLUME_X_MM,
    BUILD_VOLUME_Y_MM,
    BUILD_VOLUME_Z_MM,
    CANTILEVER_MAX_MM,
    CUTTER_EXCLUSION_X_MM,
    CUTTER_EXCLUSION_Y_MM,
    SAFE_AMS_ENVELOPE_X_MM,
    SAFE_AMS_ENVELOPE_Y_MM,
    SAFE_AMS_ENVELOPE_Z_MM,
    WALL_HARD_FAIL_MM,
    WALL_WARN_MM,
    IterationFiles,
)
from harness.contracts import (
    CalibrationProfile,
    FloatingIsland,
    GeometryQAReport,
    MaterialId,
    OverhangSummary,
    QAFinding,
    Severity,
    StabilitySummary,
    Vec3,
    WallThicknessSummary,
)

# Minimum area thresholds to filter sub-pixel numerical slivers and 45-deg wedge tips
_MIN_THIN_AREA_MM2 = 0.10
_MIN_THIN_CORE_AREA_MM2 = 0.04
_MIN_STANDALONE_THIN_AREA_MM2 = 0.02
_THIN_CORE_EROSION_MM = 0.02
_WALL_EPS_MM = 0.005


def _iter_polygons(geom: BaseGeometry) -> list[Polygon]:
    """Extract all non-empty ``Polygon`` components from any Shapely geometry."""
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-9 else []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for sub in geom.geoms:
            out.extend(_iter_polygons(sub))
        return out
    return []


def _cross_section_to_shapely(cs: manifold3d.CrossSection) -> BaseGeometry:
    """Convert a ``manifold3d.CrossSection`` (CCW outers, CW holes) into a valid Shapely area.

    Sorting contours from largest to smallest absolute signed area and folding with
    ``symmetric_difference`` handles arbitrary nested holes and islands-inside-holes.
    """
    raw_rings = cs.to_polygons()
    if not raw_rings:
        return Polygon()

    rings_with_area: list[tuple[float, Polygon]] = []
    for ring in raw_rings:
        if len(ring) < 3:
            continue
        arr = np.asarray(ring, dtype=np.float64)
        x = arr[:, 0]
        y = arr[:, 1]
        signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        if abs(signed_area) <= 1e-9:
            continue
        poly = Polygon(arr)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 1e-9:
            continue
        rings_with_area.append((abs(signed_area), poly))

    if not rings_with_area:
        return Polygon()

    rings_with_area.sort(key=lambda item: item[0], reverse=True)
    geom: BaseGeometry = rings_with_area[0][1]
    for _, poly in rings_with_area[1:]:
        geom = geom.symmetric_difference(poly)
    if not geom.is_valid:
        geom = geom.buffer(0)
    # 5-micron topology-preserving simplification dramatically speeds up shapely mitre
    # openings on finely tessellated curves/text while remaining 80x finer than 0.4 mm nozzle.
    simplified = geom.simplify(0.005, preserve_topology=True)
    if not simplified.is_empty and simplified.is_valid:
        return simplified
    return geom


def _morphological_thin_regions(geom: BaseGeometry, width_mm: float) -> list[Polygon]:
    """Return genuinely thin polygon regions (width < ``width_mm``) via mitre opening."""
    if geom.is_empty or width_mm <= 0.02:
        return []
    half = max(0.005, (width_mm - _WALL_EPS_MM) / 2.0)

    thin_polys: list[Polygon] = []
    # Check standalone components that vanish completely under erosion (e.g. Ø 0.30 mm pin)
    for src_comp in _iter_polygons(geom):
        if src_comp.area < _MIN_STANDALONE_THIN_AREA_MM2:
            continue
        comp_eroded = src_comp.buffer(-half, join_style="mitre", mitre_limit=2.0)
        if comp_eroded.is_empty:
            thin_polys.append(src_comp)
            continue
        comp_opened = comp_eroded.buffer(half, join_style="mitre", mitre_limit=2.0)
        lost = src_comp.difference(comp_opened)
        if lost.is_empty:
            continue
        for comp in _iter_polygons(lost):
            if comp.area < _MIN_THIN_AREA_MM2:
                continue
            core = comp.buffer(-_THIN_CORE_EROSION_MM)
            if core.area < _MIN_THIN_CORE_AREA_MM2:
                continue
            thin_polys.append(comp)
    return thin_polys


def _estimate_min_wall_mm(
    slices: list[tuple[float, BaseGeometry]],
    *,
    fail_geoms: list[BaseGeometry] | None = None,
    warn_geoms: list[BaseGeometry] | None = None,
    target_geoms: list[BaseGeometry] | None = None,
    target_mm: float = 1.2,
) -> float | None:
    """Estimate minimum feature wall thickness (mm) across Z-slices via binary search."""
    non_empty = [g for _, g in slices if not g.is_empty and g.area >= _MIN_STANDALONE_THIN_AREA_MM2]
    if not non_empty:
        return None

    upper_w: float | None = None
    lower_w = 0.05
    candidate_geoms: list[BaseGeometry] = []

    if fail_geoms:
        upper_w = WALL_HARD_FAIL_MM
        candidate_geoms = fail_geoms[:4]
    elif warn_geoms:
        lower_w = WALL_HARD_FAIL_MM
        upper_w = WALL_WARN_MM
        candidate_geoms = warn_geoms[:4]
    elif target_geoms:
        lower_w = WALL_WARN_MM
        upper_w = target_mm
        candidate_geoms = target_geoms[:4]
    else:
        # Sample up to 10 evenly spaced slices for thick-wall estimation
        step = max(1, len(non_empty) // 10)
        sampled = non_empty[::step][:10]
        lower_w = target_mm
        for w in (2.5, 4.0, 8.0, 16.0, 32.0):
            if w <= target_mm:
                continue
            hits = [g for g in sampled if _morphological_thin_regions(g, w)]
            if hits:
                upper_w = w
                candidate_geoms = hits[:4]
                break
            lower_w = w

    if upper_w is None:
        min_dim = min(
            min(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]) for g in non_empty
        )
        return round(float(min_dim), 3)

    lo = lower_w
    hi = upper_w
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if any(_morphological_thin_regions(g, mid) for g in candidate_geoms):
            hi = mid
        else:
            lo = mid
    return round(hi, 3)


def _load_mesh(model_path: Path) -> trimesh.Trimesh:
    """Load an STL/3MF/OBJ/GLB/GLTF file as a single ``trimesh.Trimesh`` in CAD Z-up mm."""
    mesh = load_mesh_file(model_path, process=True)
    if model_path.suffix.lower() in {".glb", ".gltf"}:
        cad_verts = gltf_to_cad_points(np.asarray(mesh.vertices, dtype=np.float64))
        mesh = trimesh.Trimesh(
            vertices=cad_verts,
            faces=np.asarray(mesh.faces, dtype=np.int64),
            process=True,
        )
    return mesh


def _fill_triangular_pinholes(tm: trimesh.Trimesh) -> bool:
    """Close simple 3-edge triangular pinholes without requiring optional ``networkx``."""
    faces = np.asarray(tm.faces, dtype=np.int64)
    if len(faces) == 0:
        return False
    # Directed half-edges (u, v): boundary half-edges have no opposite (v, u)
    half_edges: set[tuple[int, int]] = set()
    for a, b, c in faces:
        half_edges.add((int(a), int(b)))
        half_edges.add((int(b), int(c)))
        half_edges.add((int(c), int(a)))
    boundary_next: dict[int, list[int]] = {}
    for u, v in half_edges:
        if (v, u) not in half_edges:
            # Missing cap face needs opposite direction (v -> u)
            boundary_next.setdefault(v, []).append(u)

    if not boundary_next:
        return False

    new_tris: list[tuple[int, int, int]] = []
    visited: set[tuple[int, int]] = set()
    for start_v, nexts in boundary_next.items():
        if len(nexts) != 1:
            continue
        v1 = nexts[0]
        if (start_v, v1) in visited:
            continue
        n2 = boundary_next.get(v1, [])
        if len(n2) != 1:
            continue
        v2 = n2[0]
        n3 = boundary_next.get(v2, [])
        if len(n3) == 1 and n3[0] == start_v and len({start_v, v1, v2}) == 3:
            new_tris.append((start_v, v1, v2))
            visited.update({(start_v, v1), (v1, v2), (v2, start_v)})

    if not new_tris:
        return False

    combined_faces = np.vstack([faces, np.asarray(new_tris, dtype=np.int64)])
    tm.faces = combined_faces
    return True


def _build_manifold_with_repair(
    mesh: trimesh.Trimesh,
) -> tuple[trimesh.Trimesh, manifold3d.Manifold | None, bool, bool, list[str]]:
    """Verify watertightness/manifoldness and run a trimesh -> manifold3d repair cascade."""
    repairs: list[str] = []
    tm = mesh.copy()

    def _try_manifold(
        candidate: trimesh.Trimesh, *, merge_mesh: bool = False
    ) -> manifold3d.Manifold:
        m_mesh = manifold3d.Mesh(
            vert_properties=np.asarray(candidate.vertices, dtype=np.float32),
            tri_verts=np.asarray(candidate.faces, dtype=np.uint32),
        )
        if merge_mesh:
            m_mesh.merge()
        return manifold3d.Manifold(m_mesh)

    manifold = _try_manifold(tm)
    is_valid_manifold = (
        manifold.status() == manifold3d.Error.NoError
        and not manifold.is_empty()
        and float(manifold.volume()) > 0.0
    )

    if not tm.is_watertight or not is_valid_manifold:
        # Step 1: trimesh cleanup (degenerate faces, duplicate vertices/faces)
        orig_v = len(tm.vertices)
        orig_f = len(tm.faces)
        tm.merge_vertices()
        tm.update_faces(tm.nondegenerate_faces())
        tm.update_faces(tm.unique_faces())
        tm.remove_unreferenced_vertices()
        if len(tm.vertices) != orig_v or len(tm.faces) != orig_f:
            repairs.append("trimesh_deduplicate_and_clean")

        # Step 2: winding / inversion / normals
        orig_vol = float(tm.volume)
        trimesh.repair.fix_winding(tm)
        trimesh.repair.fix_inversion(tm)
        trimesh.repair.fix_normals(tm)
        if orig_vol < 0.0 and float(tm.volume) > 0.0:
            repairs.append("trimesh_fix_inversion")
        elif not is_valid_manifold:
            repairs.append("trimesh_fix_normals")

        # Step 3: hole filling (guard optional networkx dependency, fallback to pinhole filler)
        if not tm.is_watertight:
            try:
                filled = bool(trimesh.repair.fill_holes(tm))
                if filled or tm.is_watertight:
                    repairs.append("trimesh_fill_holes")
            except (ImportError, ModuleNotFoundError):
                if _fill_triangular_pinholes(tm):
                    repairs.append("pinhole_fill")

        # Retry manifold3d directly
        manifold = _try_manifold(tm, merge_mesh=False)
        is_valid_manifold = (
            manifold.status() == manifold3d.Error.NoError
            and not manifold.is_empty()
            and float(manifold.volume()) > 0.0
        )

        # Step 4: manifold3d vertex merge cascade
        if not is_valid_manifold:
            merged_manifold = _try_manifold(tm, merge_mesh=True)
            if (
                merged_manifold.status() == manifold3d.Error.NoError
                and not merged_manifold.is_empty()
                and float(merged_manifold.volume()) > 0.0
            ):
                manifold = merged_manifold
                is_valid_manifold = True
                repairs.append("manifold3d_merge")
                m_out = manifold.to_mesh()
                tm = trimesh.Trimesh(
                    vertices=np.asarray(m_out.vert_properties[:, :3], dtype=np.float64),
                    faces=np.asarray(m_out.tri_verts, dtype=np.int64),
                    process=False,
                )

    is_watertight = bool(tm.is_watertight or is_valid_manifold)
    return tm, (manifold if is_valid_manifold else None), is_watertight, is_valid_manifold, repairs


def _build_slice_heights(
    mesh: trimesh.Trimesh,
    z_min: float,
    z_max: float,
    slice_step_mm: float = 0.4,
    max_slices: int = 120,
) -> list[float]:
    """Generate deterministic Z-slice elevations including critical horizontal-face transitions."""
    height = z_max - z_min
    if height <= 1e-4:
        return []

    first_z = z_min + min(0.10, height * 0.25)
    top_z = z_max - min(0.08, height * 0.25)
    if top_z <= first_z:
        return [0.5 * (z_min + z_max)]

    # Regular uniform grid capped to keep slicing fast on tall parts
    effective_step = max(slice_step_mm, height / max(1, max_slices - 20))
    n_reg = max(2, math.ceil((top_z - first_z) / effective_step) + 1)
    z_set: list[float] = [float(z) for z in np.linspace(first_z, top_z, n_reg)]

    # Discover horizontal triangle elevations (potential ledges, islands, bridges, thin tops)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.float64)
    horiz_mask = np.abs(normals[:, 2]) > 0.98
    if np.any(horiz_mask):
        horiz_z = np.mean(tris[horiz_mask, :, 2], axis=1)
        unique_z = np.unique(np.round(horiz_z, 2))
        # Cap transition samples to at most 40 unique levels
        if len(unique_z) > 40:
            idx = np.linspace(0, len(unique_z) - 1, 40, dtype=int)
            unique_z = unique_z[idx]
        for hz in unique_z:
            for offset in (-0.08, 0.08):
                cand = float(hz) + offset
                if z_min + 0.04 < cand < z_max - 0.04:
                    z_set.append(cand)

    # Sort and deduplicate slices closer than 0.04 mm
    z_set.sort()
    deduped: list[float] = []
    for z in z_set:
        if not deduped or (z - deduped[-1]) >= 0.04:
            deduped.append(z)
    return deduped


def _analyze_overhangs(
    mesh: trimesh.Trimesh,
    z_min: float,
    material: str,
    safe_angle_deg: float,
    warn_max_angle_deg: float,
) -> OverhangSummary:
    """Compute bed-aware overhang angles for downward-facing triangles above ``z_min + 0.15 mm``.

    Outward triangle normal ``n_z < 0`` has overhang angle from vertical
    ``theta = arcsin(clamp(-n_z, 0, 1))`` (verified empirically: 60-deg flare -> ``n_z = -0.866``).
    """
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    centroids_z = np.asarray(mesh.triangles_center[:, 2], dtype=np.float64)
    total_tris = max(1, len(normals))

    bed_cutoff = min(z_min, 0.0) + BED_FOOTPRINT_Z_MAX_MM
    above_bed = centroids_z > bed_cutoff
    downward = above_bed & (normals[:, 2] < -1e-6) & (areas > 1e-6)

    if not np.any(downward):
        return OverhangSummary(
            material=material,
            safe_angle_deg=safe_angle_deg,
            warn_max_angle_deg=warn_max_angle_deg,
            bed_band_z_mm=BED_FOOTPRINT_Z_MAX_MM,
            max_overhang_angle_deg=0.0,
            warn_area_mm2=0.0,
            high_risk_area_mm2=0.0,
            warn_triangle_ratio=0.0,
            high_risk_triangle_ratio=0.0,
        )

    neg_nz = np.clip(-normals[downward, 2], 0.0, 1.0)
    angles_deg = np.degrees(np.arcsin(neg_nz))
    down_areas = areas[downward]

    # Small tolerance 0.25 deg avoids floating-point jitter right on 45.0 deg chamfers
    high_mask = angles_deg > (warn_max_angle_deg + 0.25)
    warn_mask = (angles_deg > (safe_angle_deg + 0.25)) & (~high_mask)

    return OverhangSummary(
        material=material,
        safe_angle_deg=safe_angle_deg,
        warn_max_angle_deg=warn_max_angle_deg,
        bed_band_z_mm=BED_FOOTPRINT_Z_MAX_MM,
        max_overhang_angle_deg=round(float(np.max(angles_deg)), 2),
        warn_area_mm2=round(float(np.sum(down_areas[warn_mask])), 3),
        high_risk_area_mm2=round(float(np.sum(down_areas[high_mask])), 3),
        warn_triangle_ratio=round(float(np.sum(warn_mask)) / total_tris, 6),
        high_risk_triangle_ratio=round(float(np.sum(high_mask)) / total_tris, 6),
    )


def _check_cutter_zone_intersection(
    mesh: trimesh.Trimesh,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    plate_coordinates: bool = False,
) -> bool:
    """Check whether XY projection encroaches on P2S front-left ``18 x 28 mm`` cutter zone.

    By default (``plate_coordinates=False``), CAD parts are evaluated centered on the
    ``256 x 256 mm`` P2S build plate at ``(128, 128)`` matching Bambu Studio auto-placement.
    Pass ``plate_coordinates=True`` to evaluate explicit ``[0..256]^2`` plate coordinates.
    """
    verts_xy = np.asarray(mesh.vertices[:, :2], dtype=np.float64)
    xmin, ymin = float(bbox_min[0]), float(bbox_min[1])
    xmax, ymax = float(bbox_max[0]), float(bbox_max[1])

    if plate_coordinates is True:
        px = verts_xy[:, 0]
        py = verts_xy[:, 1]
    else:
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        px = verts_xy[:, 0] - cx + (BUILD_VOLUME_X_MM / 2.0)
        py = verts_xy[:, 1] - cy + (BUILD_VOLUME_Y_MM / 2.0)

    # Bounded fast vertex check against [0, 18] x [0, 28]
    if np.any(
        (px > -1e-4)
        & (px < CUTTER_EXCLUSION_X_MM - 1e-4)
        & (py > -1e-4)
        & (py < CUTTER_EXCLUSION_Y_MM - 1e-4)
    ):
        return True

    cutter_rect = box(0.0, 0.0, CUTTER_EXCLUSION_X_MM, CUTTER_EXCLUSION_Y_MM)
    if (
        float(px.max()) > 0.0
        and float(px.min()) < CUTTER_EXCLUSION_X_MM
        and float(py.max()) > 0.0
        and float(py.min()) < CUTTER_EXCLUSION_Y_MM
    ):
        tris_2d = np.stack([px, py], axis=1)[np.asarray(mesh.faces, dtype=np.int64)]
        tri_xmin = tris_2d[:, :, 0].min(axis=1)
        tri_xmax = tris_2d[:, :, 0].max(axis=1)
        tri_ymin = tris_2d[:, :, 1].min(axis=1)
        tri_ymax = tris_2d[:, :, 1].max(axis=1)
        candidates = np.where(
            (tri_xmax > 0.0)
            & (tri_xmin < CUTTER_EXCLUSION_X_MM)
            & (tri_ymax > 0.0)
            & (tri_ymin < CUTTER_EXCLUSION_Y_MM)
        )[0]
        for idx in candidates:
            poly = Polygon(tris_2d[idx])
            if (
                poly.is_valid
                and poly.intersects(cutter_rect)
                and poly.intersection(cutter_rect).area > 1e-4
            ):
                return True
    return False


def _measure_bridges_and_cantilevers(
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

    for comp in _iter_polygons(unsupported):
        if comp.area < 0.5:
            continue
        if comp.buffer(-0.15).is_empty:
            continue
        touch = comp.boundary.intersection(support_band)
        if touch.is_empty:
            # Completely disconnected -> handled by floating island detector
            continue

        # Group contact boundary pieces into distinct support clusters (merge within 1.5 mm)
        clusters = _iter_polygons(touch.buffer(0.75))
        if len(clusters) >= 2:
            # Bridge spanning between >= 2 separate support attachments
            # Measure largest clear span between any pair of support clusters
            pair_max = 0.0
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    d = float(clusters[i].distance(clusters[j]))
                    # Add back buffer margin (2 * 0.75 = 1.5 mm) clamped to component span
                    span = d + 1.5
                    if span > pair_max:
                        pair_max = span
            # Clamp by minimum rotated rectangle length of unsupported bridge component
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
            # Enclosed perimeter-supported cavity ceiling (e.g. hollow box roof):
            # slicer bridges across the shortest spanning dimension of the cavity.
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
                # Cantilever attached on only one side -> measure max overhang reach from support
                ext_coords = list(comp.exterior.coords)
                if ext_coords:
                    cant_reach = max(float(Point(pt).distance(touch)) for pt in ext_coords)
                    if cant_reach > max_cantilever:
                        max_cantilever = cant_reach

    return (max_bridge, max_cantilever)


def _compute_com(mesh: trimesh.Trimesh) -> tuple[float, float, float]:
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


def _dedupe_points_3d(points: list[Vec3], tol_mm: float = 2.0, limit: int = 32) -> list[Vec3]:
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


def render_footprint_map(
    out_path: Path,
    *,
    footprint_geom: BaseGeometry,
    hull_geom: BaseGeometry,
    envelope_geom: BaseGeometry,
    stability: StabilitySummary,
    walls: WallThicknessSummary,
    overhangs: OverhangSummary,
    floating_islands: Sequence[FloatingIsland],
    bbox_mm: Vec3,
    status: Literal["pass", "warn", "fail"],
    is_manifold: bool,
    size_px: int = 900,
) -> Path:
    """Render a fast (<200 ms) Pillow 2D bed-footprint, CoM stability & defect map PNG."""
    img = Image.new("RGBA", (size_px, size_px), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    header_h = 64
    footer_h = 64
    margin = 48
    plot_size = size_px - header_h - footer_h - 2 * margin

    # Determine world XY viewport bounds covering envelope, footprint, and CoM
    xs: list[float] = [stability.com_cad_mm[0]]
    ys: list[float] = [stability.com_cad_mm[1]]
    for geom in (envelope_geom, footprint_geom, hull_geom):
        if not geom.is_empty:
            gx0, gy0, gx1, gy1 = geom.bounds
            xs.extend([gx0, gx1])
            ys.extend([gy0, gy1])
    for island in floating_islands:
        xs.append(island.centroid_cad_mm[0])
        ys.append(island.centroid_cad_mm[1])
    for pt in walls.thin_regions_cad_mm:
        xs.append(pt[0])
        ys.append(pt[1])

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 10.0) * 1.25
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    scale = plot_size / span

    def _to_px(x_mm: float, y_mm: float) -> tuple[float, float]:
        px = margin + (plot_size / 2.0) + (x_mm - cx) * scale
        py = header_h + margin + (plot_size / 2.0) - (y_mm - cy) * scale
        return (px, py)

    # 10 mm reference grid
    grid_step = 10.0 if span <= 160.0 else 20.0
    gx_start = math.floor((cx - span / 2.0) / grid_step) * grid_step
    gx_end = math.ceil((cx + span / 2.0) / grid_step) * grid_step
    gy_start = math.floor((cy - span / 2.0) / grid_step) * grid_step
    gy_end = math.ceil((cy + span / 2.0) / grid_step) * grid_step

    gx = gx_start
    while gx <= gx_end + 1e-6:
        p0 = _to_px(gx, cy - span / 2.0)
        p1 = _to_px(gx, cy + span / 2.0)
        draw.line([p0, p1], fill=(30, 41, 59, 255), width=1)
        gx += grid_step
    gy = gy_start
    while gy <= gy_end + 1e-6:
        p0 = _to_px(cx - span / 2.0, gy)
        p1 = _to_px(cx + span / 2.0, gy)
        draw.line([p0, p1], fill=(30, 41, 59, 255), width=1)
        gy += grid_step

    def _draw_geom(
        geom: BaseGeometry,
        fill: tuple[int, int, int, int] | None,
        outline: tuple[int, int, int, int],
        width: int = 2,
    ) -> None:
        for poly in _iter_polygons(geom):
            ext = [_to_px(float(x), float(y)) for x, y in poly.exterior.coords]
            if len(ext) >= 3:
                if fill is not None:
                    draw.polygon(ext, fill=fill)
                draw.line(ext, fill=outline, width=width)
            for interior in poly.interiors:
                hole = [_to_px(float(x), float(y)) for x, y in interior.coords]
                if len(hole) >= 3:
                    draw.polygon(hole, fill=(15, 23, 42, 230))
                    draw.line(hole, fill=outline, width=max(1, width - 1))

    # 1. Full XY shadow outline of part
    _draw_geom(envelope_geom, fill=(71, 85, 105, 70), outline=(148, 163, 184, 180), width=1)
    # 2. Convex support hull H_0
    _draw_geom(hull_geom, fill=(56, 189, 248, 35), outline=(56, 189, 248, 220), width=2)
    # 3. Bed-contact footprint P_0 (emerald)
    _draw_geom(footprint_geom, fill=(16, 185, 129, 170), outline=(52, 211, 153, 255), width=2)

    # 4. Thin-wall markers (magenta)
    for tx, ty, _tz in walls.thin_regions_cad_mm:
        px, py = _to_px(tx, ty)
        r = 6
        draw.ellipse(
            [(px - r, py - r), (px + r, py + r)],
            fill=(236, 72, 153, 210),
            outline=(255, 255, 255, 220),
        )

    # 5. Floating island markers (red diamonds)
    for island in floating_islands:
        px, py = _to_px(island.centroid_cad_mm[0], island.centroid_cad_mm[1])
        r = 8
        draw.polygon(
            [(px, py - r), (px + r, py), (px, py + r), (px - r, py)],
            fill=(239, 68, 68, 230),
            outline=(255, 255, 255, 255),
        )

    # 6. Projected 3D Center of Mass crosshair
    com_px, com_py = _to_px(stability.com_cad_mm[0], stability.com_cad_mm[1])
    com_color = (34, 197, 94, 255) if stability.com_inside_support_hull else (239, 68, 68, 255)
    draw.line([(com_px - 14, com_py), (com_px + 14, com_py)], fill=com_color, width=3)
    draw.line([(com_px, com_py - 14), (com_px, com_py + 14)], fill=com_color, width=3)
    draw.ellipse([(com_px - 7, com_py - 7), (com_px + 7, com_py + 7)], outline=com_color, width=2)
    draw.text((com_px + 12, com_py - 14), "CoM", fill=com_color)

    # Header & footer status banners
    banner_color = {
        "pass": (22, 101, 52, 240),
        "warn": (133, 77, 14, 240),
        "fail": (153, 27, 27, 240),
    }[status]
    draw.rectangle([(0, 0), (size_px, header_h)], fill=banner_color)
    draw.text(
        (20, 14),
        (
            f"TIER 1 GEOMETRY QA [{status.upper()}]  |  "
            f"BBOX: {bbox_mm[0]:.1f} x {bbox_mm[1]:.1f} x {bbox_mm[2]:.1f} mm"
        ),
        fill=(248, 250, 252, 255),
    )
    draw.text(
        (20, 36),
        (
            f"Grid: {grid_step:.0f} mm  |  Emerald=Bed Footprint  "
            "Cyan=Support Hull  Magenta=Thin Wall  Red=Island"
        ),
        fill=(226, 232, 240, 255),
    )

    draw.rectangle([(0, size_px - footer_h), (size_px, size_px)], fill=(30, 41, 59, 255))
    min_w_str = f"{walls.min_detected_mm:.2f}mm" if walls.min_detected_mm is not None else "n/a"
    ratio_str = (
        f"{stability.height_to_radius_ratio:.2f}"
        if stability.height_to_radius_ratio is not None
        else "UNSTABLE"
    )
    com_str = "STABLE" if stability.com_inside_support_hull else "OUTSIDE HULL!"
    brim_str = "BRIM:YES" if stability.auto_brim_recommended else "BRIM:NO"
    draw.text(
        (20, size_px - footer_h + 14),
        f"MANIFOLD:{'PASS' if is_manifold else 'FAIL'} | MIN_WALL:{min_w_str} | "
        f"OVERHANG_MAX:{overhangs.max_overhang_angle_deg:.1f}deg | ISLANDS:{len(floating_islands)}",
        fill=(248, 250, 252, 255),
    )
    draw.text(
        (20, size_px - footer_h + 36),
        (
            f"FOOTPRINT:{stability.bed_contact_area_mm2:.0f}mm2 | "
            f"CoM:{com_str} | H/r:{ratio_str} | {brim_str}"
        ),
        fill=(203, 213, 225, 255),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path), format="PNG")
    return out_path


def run_geometry_qa(
    model_path: Path | str,
    *,
    step_path: Path | str | None = None,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    part_materials: Sequence[str | MaterialId] | None = None,
    ams_mode: bool = True,
    plate_coordinates: bool = False,
    slice_step_mm: float = 0.4,
    render_footprint: bool = True,
    footprint_out_path: Path | str | None = None,
    profile: CalibrationProfile | None = None,
) -> GeometryQAReport:
    """Execute Tier 1 deterministic CAD + mesh + Z-slice FDM QA and return ``GeometryQAReport``."""
    m_path = Path(model_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Model file not found: {m_path}")

    s_path = Path(step_path) if step_path is not None else None
    cal = profile or load_calibration_profile()
    mat_id = normalize_material_id(material)
    resolved_part_mats = (
        [normalize_material_id(m) for m in part_materials] if part_materials else [mat_id]
    )

    findings: list[QAFinding] = []
    has_hard_fail = False
    has_warn = False

    def _add_finding(
        code: str,
        severity: Severity,
        message: str,
        *,
        location: Vec3 | None = None,
        metric: float | None = None,
        threshold: float | None = None,
        suggestion: str = "",
    ) -> None:
        nonlocal has_hard_fail, has_warn
        findings.append(
            QAFinding(
                code=code,
                severity=severity,
                message=message,
                location_cad_mm=location,
                metric_value=metric,
                threshold_value=threshold,
                suggestion=suggestion,
            )
        )
        if severity in (Severity.FAIL, Severity.CRITICAL):
            has_hard_fail = True
        elif severity is Severity.WARN:
            has_warn = True

    # 1. Optional OCCT B-Rep validation (.step)
    brep_valid: bool | None = None
    step_sha256: str | None = None
    solid_count = 0
    if s_path is not None and s_path.is_file():
        step_sha256 = compute_file_sha256(s_path)
        try:
            step_shape = bd.import_step(str(s_path))
            brep_valid = bool(BRepCheck_Analyzer(step_shape.wrapped).IsValid())
            solid_count = len(list(step_shape.solids()))
            if not brep_valid:
                _add_finding(
                    "BREP_INVALID",
                    Severity.FAIL,
                    "OCCT BRepCheck_Analyzer reported invalid B-Rep topology in STEP file.",
                    suggestion=(
                        "Inspect fillets/chamfers and overlapping boolean faces in model.py."
                    ),
                )
            if solid_count == 0:
                _add_finding(
                    "NO_SOLIDS",
                    Severity.FAIL,
                    "STEP file contains zero closed B-Rep solids.",
                    suggestion="Ensure sketch extrusions/booleans produce a closed solid body.",
                )
        except Exception as exc:
            brep_valid = False
            _add_finding(
                "STEP_LOAD_ERROR",
                Severity.FAIL,
                f"Failed to import STEP file via OCCT: {exc}",
            )

    # 2. Monolithic PLA + PETG-CF incompatibility hard-fail
    mixed_incompatible = has_incompatible_monolithic_materials(resolved_part_mats)
    if mixed_incompatible:
        _add_finding(
            "MIXED_INCOMPATIBLE_MATERIALS",
            Severity.CRITICAL,
            f"Incompatible polymers {sorted(set(resolved_part_mats))} cannot be printed in a "
            "single monolithic body/plate (PLA and PETG-CF do not bond and require conflicting "
            "nozzle/bed temperatures).",
            suggestion=(
                "Split into separate mechanically joined parts printed on separate plates, "
                "or use PLA Basic across all AMS slots."
            ),
        )

    # 3. Load mesh & run watertightness / manifold repair cascade
    model_sha256 = compute_file_sha256(m_path)
    raw_mesh = _load_mesh(m_path)
    mesh, manifold, is_watertight, is_manifold, repairs_applied = _build_manifold_with_repair(
        raw_mesh
    )

    if solid_count == 0:
        if manifold is not None:
            try:
                solid_count = max(1, len(manifold.decompose()))
            except Exception:
                solid_count = 0
        if solid_count == 0:
            try:
                comps = trimesh.graph.connected_components(
                    mesh.face_adjacency,
                    nodes=np.arange(len(mesh.faces)),
                    engine="scipy",
                )
                solid_count = max(1, len(comps))
            except Exception:
                solid_count = 1

    if repairs_applied:
        _add_finding(
            "MESH_REPAIRS_APPLIED",
            Severity.INFO,
            f"Applied automatic mesh repairs: {', '.join(repairs_applied)}.",
        )
    if not is_manifold:
        _add_finding(
            "NON_MANIFOLD_MESH",
            Severity.FAIL,
            "Mesh is non-manifold after trimesh + manifold3d repair cascade.",
            suggestion="Eliminate self-intersections, zero-thickness faces, or open shells.",
        )
    elif not is_watertight:
        _add_finding(
            "NON_WATERTIGHT_MESH",
            Severity.FAIL,
            "Mesh is not watertight (contains open boundary edges).",
            suggestion="Close open surface boundaries before slicing.",
        )

    # 4. Bounding box, P2S build volume, safe AMS envelope, and cutter exclusion zone
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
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

    exceeds_build_volume = bool(
        bext[0] > BUILD_VOLUME_X_MM + 1e-4
        or bext[1] > BUILD_VOLUME_Y_MM + 1e-4
        or bext[2] > BUILD_VOLUME_Z_MM + 1e-4
    )
    if exceeds_build_volume:
        _add_finding(
            "EXCEEDS_BUILD_VOLUME",
            Severity.FAIL,
            f"Part dimensions {bbox_mm[0]:.1f} x {bbox_mm[1]:.1f} x {bbox_mm[2]:.1f} mm exceed "
            f"Bambu Lab P2S build volume ({BUILD_VOLUME_X_MM:.0f} x {BUILD_VOLUME_Y_MM:.0f} x "
            f"{BUILD_VOLUME_Z_MM:.0f} mm).",
            metric=max(bbox_mm),
            threshold=BUILD_VOLUME_X_MM,
            suggestion="Scale down or split the part with alignment pins/dovetails.",
        )

    exceeds_safe_ams_envelope = bool(
        bext[0] > SAFE_AMS_ENVELOPE_X_MM + 1e-4
        or bext[1] > SAFE_AMS_ENVELOPE_Y_MM + 1e-4
        or bext[2] > SAFE_AMS_ENVELOPE_Z_MM + 1e-4
    )
    if exceeds_safe_ams_envelope and not exceeds_build_volume:
        _add_finding(
            "EXCEEDS_SAFE_AMS_ENVELOPE",
            Severity.WARN,
            f"Part dimensions {bbox_mm[0]:.1f} x {bbox_mm[1]:.1f} x {bbox_mm[2]:.1f} mm exceed "
            f"safe AMS envelope ({SAFE_AMS_ENVELOPE_X_MM:.0f} x {SAFE_AMS_ENVELOPE_Y_MM:.0f} x "
            f"{SAFE_AMS_ENVELOPE_Z_MM:.0f} mm).",
            metric=max(bbox_mm),
            threshold=SAFE_AMS_ENVELOPE_X_MM,
            suggestion="Verify brim/prime-tower clearance and front-left cutter zone on plate.",
        )

    intersects_cutter_zone = bool(
        ams_mode and _check_cutter_zone_intersection(mesh, bmin, bmax, plate_coordinates)
    )
    if intersects_cutter_zone:
        _add_finding(
            "CUTTER_EXCLUSION_ZONE",
            Severity.FAIL,
            f"Part XY footprint encroaches on the P2S front-left filament-cutter exclusion zone "
            f"(x <= {CUTTER_EXCLUSION_X_MM:.0f} mm, y <= {CUTTER_EXCLUSION_Y_MM:.0f} mm).",
            location=(CUTTER_EXCLUSION_X_MM / 2.0, CUTTER_EXCLUSION_Y_MM / 2.0, max(0.0, z_min_mm)),
            suggestion="Shift placement away from the front-left corner or reduce XY footprint.",
        )

    # 5. Material thresholds & bed-aware overhang analysis
    safe_angle_deg, warn_max_angle_deg = get_overhang_thresholds(mat_id, profile=cal)
    wall_target_mm = get_min_wall_mm(mat_id, profile=cal)
    bridge_limit_mm = get_bridge_limit_mm(mat_id, profile=cal)

    overhangs = _analyze_overhangs(mesh, z_min_mm, mat_id, safe_angle_deg, warn_max_angle_deg)
    if overhangs.high_risk_area_mm2 > 5.0:
        _add_finding(
            "OVERHANG_HIGH_RISK",
            Severity.WARN,
            f"High-risk overhang area {overhangs.high_risk_area_mm2:.1f} mm^2 exceeds "
            f"{warn_max_angle_deg:.0f} deg (max {overhangs.max_overhang_angle_deg:.1f} deg) "
            f"for {mat_id}.",
            metric=overhangs.max_overhang_angle_deg,
            threshold=warn_max_angle_deg,
            suggestion="Add 45-deg chamfers/ribs, reorient part, or enable Tree (Auto) supports.",
        )
    elif overhangs.warn_area_mm2 > 25.0:
        _add_finding(
            "OVERHANG_WARN",
            Severity.WARN,
            f"Moderate overhang area {overhangs.warn_area_mm2:.1f} mm^2 in "
            f"{safe_angle_deg:.0f}-{warn_max_angle_deg:.0f} deg range for {mat_id}.",
            metric=overhangs.max_overhang_angle_deg,
            threshold=safe_angle_deg,
            suggestion="Verify cooling or soften overhang angle to <= safe threshold.",
        )

    # 6. Layered 2D Z-slice analyzer (walls, floating islands, bridges/cantilevers, footprint)
    volume_mm3 = float(manifold.volume()) if manifold is not None else abs(float(mesh.volume))
    volume_cm3 = round(max(0.0, volume_mm3) / 1000.0, 4)

    slices: list[tuple[float, BaseGeometry]] = []
    if manifold is not None:
        z_levels = _build_slice_heights(mesh, z_min_mm, float(bmax[2]), slice_step_mm=slice_step_mm)
        for z in z_levels:
            cs = manifold.slice(z)
            geom = _cross_section_to_shapely(cs)
            slices.append((z, geom))

    hard_fail_count = 0
    warn_count = 0
    below_target_count = 0
    fail_geoms: list[BaseGeometry] = []
    warn_geoms: list[BaseGeometry] = []
    target_geoms: list[BaseGeometry] = []
    raw_thin_pts: list[Vec3] = []
    floating_islands: list[FloatingIsland] = []
    max_bridge_span_mm = 0.0
    max_cantilever_mm = 0.0

    # Check if whole part starts floating above the build plate
    if z_min_mm > BED_FOOTPRINT_Z_MAX_MM and slices:
        first_z, first_geom = slices[0]
        for comp in _iter_polygons(first_geom):
            c = comp.centroid
            floating_islands.append(
                FloatingIsland(
                    layer_z_mm=round(z_min_mm, 3),
                    centroid_cad_mm=(round(float(c.x), 3), round(float(c.y), 3), round(first_z, 3)),
                    area_mm2=round(float(comp.area), 3),
                )
            )

    prev_z: float | None = None
    prev_geom: BaseGeometry | None = None
    for z, geom in slices:
        if not geom.is_empty:
            # Morphological wall thickness checks
            fail_polys = _morphological_thin_regions(geom, WALL_HARD_FAIL_MM)
            if fail_polys:
                hard_fail_count += len(fail_polys)
                fail_geoms.append(geom)
                for p in fail_polys:
                    pt = p.representative_point()
                    raw_thin_pts.append((float(pt.x), float(pt.y), float(z)))

            warn_polys = _morphological_thin_regions(geom, WALL_WARN_MM)
            if warn_polys:
                warn_count += len(warn_polys)
                warn_geoms.append(geom)
                for p in warn_polys:
                    pt = p.representative_point()
                    raw_thin_pts.append((float(pt.x), float(pt.y), float(z)))

            target_polys = _morphological_thin_regions(geom, wall_target_mm)
            if target_polys:
                below_target_count += len(target_polys)
                target_geoms.append(geom)

        if prev_geom is not None and prev_z is not None and not geom.is_empty:
            # Floating island check (above bed band)
            if z > z_min_mm + BED_FOOTPRINT_Z_MAX_MM:
                prev_tol = prev_geom.buffer(0.05) if not prev_geom.is_empty else Polygon()
                for comp in _iter_polygons(geom):
                    if comp.area < 0.05:
                        continue
                    if prev_tol.is_empty or not comp.intersects(prev_tol):
                        c = comp.centroid
                        pt_3d = (round(float(c.x), 3), round(float(c.y), 3), round(float(z), 3))
                        # Avoid double-counting nearly identical transitions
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

            # Bridge & cantilever detection
            dz = z - prev_z
            if 0.0 < dz <= 2.0 and not prev_geom.is_empty:
                b_span, cant = _measure_bridges_and_cantilevers(prev_geom, geom, dz, safe_angle_deg)
                if b_span > max_bridge_span_mm:
                    max_bridge_span_mm = b_span
                if cant > max_cantilever_mm:
                    max_cantilever_mm = cant

        prev_z = z
        prev_geom = geom

    min_detected_mm = _estimate_min_wall_mm(
        slices,
        fail_geoms=fail_geoms,
        warn_geoms=warn_geoms,
        target_geoms=target_geoms,
        target_mm=wall_target_mm,
    )
    thin_pts_dedup = _dedupe_points_3d(raw_thin_pts, tol_mm=2.0, limit=32)

    walls = WallThicknessSummary(
        min_detected_mm=min_detected_mm,
        hard_fail_count=hard_fail_count,
        warn_count=warn_count,
        below_target_count=below_target_count,
        target_mm=wall_target_mm,
        sample_layers_checked=len(slices),
        thin_regions_cad_mm=thin_pts_dedup,
    )

    if hard_fail_count > 0:
        _add_finding(
            "THIN_WALL_HARD_FAIL",
            Severity.FAIL,
            f"Detected {hard_fail_count} slice regions thinner than {WALL_HARD_FAIL_MM:.2f} mm "
            f"(min detected {min_detected_mm or 0.0:.2f} mm); unprintable on 0.4 mm nozzle.",
            location=thin_pts_dedup[0] if thin_pts_dedup else None,
            metric=min_detected_mm,
            threshold=WALL_HARD_FAIL_MM,
            suggestion=f"Thicken wall features to >= {wall_target_mm:.1f} mm.",
        )
    elif warn_count > 0:
        _add_finding(
            "THIN_WALL_WARN",
            Severity.WARN,
            f"Detected {warn_count} slice regions thinner than {WALL_WARN_MM:.2f} mm "
            f"(2-perimeter floor; min detected {min_detected_mm or 0.0:.2f} mm).",
            location=thin_pts_dedup[0] if thin_pts_dedup else None,
            metric=min_detected_mm,
            threshold=WALL_WARN_MM,
            suggestion=f"Increase structural walls to >= {wall_target_mm:.1f} mm for {mat_id}.",
        )
    elif below_target_count > 0:
        _add_finding(
            "THIN_WALL_BELOW_TARGET",
            Severity.INFO,
            f"Detected {below_target_count} slice regions below structural target "
            f"{wall_target_mm:.1f} mm for {mat_id} (min detected {min_detected_mm or 0.0:.2f} mm).",
            location=thin_pts_dedup[0] if thin_pts_dedup else None,
            metric=min_detected_mm,
            threshold=wall_target_mm,
            suggestion=(
                f"Consider thickening structural features to >= {wall_target_mm:.1f} mm "
                f"for {mat_id}."
            ),
        )

    for island in floating_islands:
        _add_finding(
            "FLOATING_ISLAND",
            Severity.FAIL,
            f"Unsupported floating island ({island.area_mm2:.2f} mm^2) starts in mid-air at "
            f"({island.centroid_cad_mm[0]:.1f}, {island.centroid_cad_mm[1]:.1f}, "
            f"{island.layer_z_mm:.2f}) mm.",
            location=island.centroid_cad_mm,
            metric=island.area_mm2,
            suggestion=(
                "Connect feature to build plate/main body, reorient, or add explicit supports."
            ),
        )

    if max_bridge_span_mm > bridge_limit_mm:
        _add_finding(
            "BRIDGE_SPAN_WARN",
            Severity.WARN,
            f"Unsupported bridge span {max_bridge_span_mm:.1f} mm exceeds {bridge_limit_mm:.1f} mm "
            f"recommended limit for {mat_id}.",
            metric=round(max_bridge_span_mm, 2),
            threshold=bridge_limit_mm,
            suggestion="Add intermediate ribs, 45-deg chamfers, or tree supports.",
        )

    if max_cantilever_mm > CANTILEVER_MAX_MM:
        _add_finding(
            "CANTILEVER_WARN",
            Severity.WARN,
            f"Unsupported cantilever {max_cantilever_mm:.1f} mm exceeds {CANTILEVER_MAX_MM:.1f} mm "
            "threshold.",
            metric=round(max_cantilever_mm, 2),
            threshold=CANTILEVER_MAX_MM,
            suggestion="Add a 45-deg gusset/chamfer underneath or reorient the part.",
        )

    # 7. Bed contact footprint & tipping stability (A_0, H_0, CoM in H_0, H/r_min, auto-brim)
    if manifold is not None and z_min_mm <= BED_FOOTPRINT_Z_MAX_MM:
        foot_z = z_min_mm + min(0.10, max(0.02, float(bext[2]) * 0.2))
        footprint_geom: BaseGeometry = _cross_section_to_shapely(manifold.slice(foot_z))
    else:
        footprint_geom = Polygon()

    bed_area = float(footprint_geom.area) if not footprint_geom.is_empty else 0.0
    hull_geom: BaseGeometry = footprint_geom.convex_hull if bed_area > 1e-6 else Polygon()

    com_cad = _compute_com(mesh)
    com_2d = Point(com_cad[0], com_cad[1])
    com_inside = bool(not hull_geom.is_empty and hull_geom.area > 1e-6 and hull_geom.covers(com_2d))

    min_hull_radius_mm = 0.0
    height_to_radius_ratio: float | None = None
    if com_inside:
        min_hull_radius_mm = max(0.0, float(com_2d.distance(hull_geom.boundary)))
        if min_hull_radius_mm > 1e-6:
            ratio = float(bext[2]) / min_hull_radius_mm
            if math.isfinite(ratio):
                height_to_radius_ratio = round(ratio, 3)

    auto_brim_recommended = bool(
        (not com_inside)
        or (bed_area < AUTO_BRIM_MIN_FOOTPRINT_MM2)
        or (
            height_to_radius_ratio is not None
            and height_to_radius_ratio > AUTO_BRIM_MAX_ASPECT_RATIO
        )
    )

    stability = StabilitySummary(
        bed_contact_area_mm2=round(bed_area, 3),
        com_cad_mm=(round(com_cad[0], 3), round(com_cad[1], 3), round(com_cad[2], 3)),
        com_inside_support_hull=com_inside,
        min_hull_radius_mm=round(min_hull_radius_mm, 3),
        height_to_radius_ratio=height_to_radius_ratio,
        auto_brim_recommended=auto_brim_recommended,
    )

    if not com_inside:
        _add_finding(
            "COM_OUTSIDE_SUPPORT_HULL",
            Severity.FAIL,
            f"Projected 3D Center of Mass ({com_cad[0]:.1f}, {com_cad[1]:.1f}) mm lies outside "
            f"bed support convex hull (contact area {bed_area:.1f} mm^2); part will tip over.",
            location=stability.com_cad_mm,
            metric=bed_area,
            suggestion=(
                "Reorient part onto a wider flat face, add a base flange, or split geometry."
            ),
        )
    elif auto_brim_recommended:
        _add_finding(
            "AUTO_BRIM_RECOMMENDED",
            Severity.WARN,
            f"Auto-brim recommended (bed contact area {bed_area:.1f} mm^2, "
            f"H/r_min={height_to_radius_ratio}).",
            metric=bed_area,
            threshold=AUTO_BRIM_MIN_FOOTPRINT_MM2,
            suggestion="Enable 5 mm outer brim (0.1 mm gap) in Bambu Studio.",
        )

    # Resolve final status & ok flag
    if has_hard_fail:
        status: Literal["pass", "warn", "fail"] = "fail"
        ok = False
    elif has_warn:
        status = "warn"
        ok = True
    else:
        status = "pass"
        ok = True

    # 8. Fast 2D Pillow footprint & stability diagnostic image
    footprint_image_str: str | None = None
    if render_footprint:
        non_empty_geoms = [g for _, g in slices if not g.is_empty]
        envelope_geom: BaseGeometry = (
            shapely.unary_union(non_empty_geoms) if non_empty_geoms else footprint_geom
        )
        out_img = (
            Path(footprint_out_path)
            if footprint_out_path is not None
            else m_path.parent / IterationFiles.RENDERS_DIR / IterationFiles.SHEET4_FOOTPRINT
        )
        render_footprint_map(
            out_img,
            footprint_geom=footprint_geom,
            hull_geom=hull_geom,
            envelope_geom=envelope_geom,
            stability=stability,
            walls=walls,
            overhangs=overhangs,
            floating_islands=floating_islands,
            bbox_mm=bbox_mm,
            status=status,
            is_manifold=is_manifold,
        )
        footprint_image_str = str(out_img)

    return GeometryQAReport(
        ok=ok,
        status=status,
        material=mat_id,
        part_materials=resolved_part_mats,
        model_path=str(m_path),
        model_sha256=model_sha256,
        step_path=str(s_path) if s_path is not None else None,
        step_sha256=step_sha256,
        bbox_mm=bbox_mm,
        bbox_min_mm=bbox_min_mm,
        bbox_max_mm=bbox_max_mm,
        z_min_mm=round(z_min_mm, 4),
        volume_cm3=volume_cm3,
        triangle_count=len(mesh.faces),
        brep_valid=brep_valid,
        solid_count=solid_count,
        mixed_incompatible_materials=mixed_incompatible,
        exceeds_build_volume=exceeds_build_volume,
        exceeds_safe_ams_envelope=exceeds_safe_ams_envelope,
        intersects_cutter_zone=intersects_cutter_zone,
        is_watertight=is_watertight,
        is_manifold=is_manifold,
        repairs_applied=repairs_applied,
        walls=walls,
        overhangs=overhangs,
        floating_islands=floating_islands,
        max_bridge_span_mm=round(max_bridge_span_mm, 3),
        max_cantilever_mm=round(max_cantilever_mm, 3),
        stability=stability,
        footprint_image_path=footprint_image_str,
        findings=findings,
    )


__all__ = [
    "render_footprint_map",
    "run_geometry_qa",
]
