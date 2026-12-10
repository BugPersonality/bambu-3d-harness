"""Shared planar mesh slicing, manifold repair, and morphological thin-wall analysis.

Single source of truth used by both Tier 1 Geometry QA (``geometry_qa.py``) and
diagnostic Render Pack sheets (``render_pack.py``) so visual thin-wall overlays
and deterministic QA checks always agree.
"""

from __future__ import annotations

import contextlib
from typing import Literal

import manifold3d
import numpy as np
import shapely
import trimesh
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize

# Minimum area thresholds to filter sub-pixel numerical slivers and 45-deg wedge tips
MIN_THIN_AREA_MM2: float = 0.10
MIN_THIN_CORE_AREA_MM2: float = 0.04
MIN_STANDALONE_THIN_AREA_MM2: float = 0.02
THIN_CORE_EROSION_MM: float = 0.02
WALL_EPS_MM: float = 0.005

# Vertical-persistence thresholds rejecting isolated grazing chamfer/crest slivers (hz ± 0.08 mm)
MIN_SINGLE_SLICE_THIN_AREA_MM2: float = 1.5
MIN_PERSISTENT_THIN_Z_SPAN_MM: float = 0.35
THIN_PERSISTENCE_XY_BUFFER_MM: float = 0.6


def iter_polygons(geom: BaseGeometry) -> list[Polygon]:
    """Extract all non-empty ``Polygon`` components from any Shapely geometry."""
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-9 else []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for sub in geom.geoms:
            out.extend(iter_polygons(sub))
        return out
    return []


def cross_section_to_shapely(
    cs: manifold3d.CrossSection,
    *,
    simplify_tol: float | None = 0.005,
) -> BaseGeometry:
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
    if simplify_tol is not None and simplify_tol > 0.0:
        simplified = geom.simplify(simplify_tol, preserve_topology=True)
        if not simplified.is_empty and simplified.is_valid:
            return simplified
    return geom


def morphological_thin_regions(geom: BaseGeometry, width_mm: float) -> list[Polygon]:
    """Return genuinely thin polygon regions (width < ``width_mm``) via mitre opening.

    Includes per-component vanishing detection (for standalone thin pins) and
    sliver/corner artifact filtering so 90-degree corners and wedge tips do not
    trigger false-positive thin-wall findings or red/amber render overlays.
    """
    if geom.is_empty or width_mm <= 0.02:
        return []
    half = max(0.005, (width_mm - WALL_EPS_MM) / 2.0)

    thin_polys: list[Polygon] = []
    for src_comp in iter_polygons(geom):
        if src_comp.area < MIN_STANDALONE_THIN_AREA_MM2:
            continue
        comp_eroded = src_comp.buffer(-half, join_style="mitre", mitre_limit=2.0)
        if comp_eroded.is_empty:
            thin_polys.append(src_comp)
            continue
        comp_opened = comp_eroded.buffer(half, join_style="mitre", mitre_limit=2.0)
        lost = src_comp.difference(comp_opened)
        if lost.is_empty:
            continue
        for comp in iter_polygons(lost):
            if comp.area < MIN_THIN_AREA_MM2:
                continue
            core = comp.buffer(-THIN_CORE_EROSION_MM)
            if core.area < MIN_THIN_CORE_AREA_MM2:
                continue
            thin_polys.append(comp)
    return thin_polys


def morphological_thin_overlay(geom: BaseGeometry, width_mm: float) -> BaseGeometry:
    """Return unified Shapely geometry of genuine thin regions for 2D overlay rendering."""
    try:
        polys = morphological_thin_regions(geom, width_mm)
    except Exception:
        return Polygon()
    if not polys:
        return Polygon()
    return shapely.unary_union(polys)


def filter_persistent_thin_regions(
    detections: list[tuple[float, Polygon]],
    *,
    min_single_area_mm2: float = MIN_SINGLE_SLICE_THIN_AREA_MM2,
    min_z_span_mm: float = MIN_PERSISTENT_THIN_Z_SPAN_MM,
    xy_buffer_mm: float = THIN_PERSISTENCE_XY_BUFFER_MM,
    max_z_gap_mm: float = 1.5,
) -> list[tuple[float, Polygon]]:
    """Reject isolated single-slice grazing chamfer/crest slivers lacking vertical persistence.

    A thin-region cluster is retained iff either:
    - It persists across ``>= 2`` distinct Z-slices spanning at least ``min_z_span_mm``
      (connected within ``xy_buffer_mm`` in XY across slices at most ``max_z_gap_mm`` apart), OR
    - At least one polygon in the cluster has area ``>= min_single_area_mm2`` (a genuine
      wide thin web/membrane rather than a grazing chamfer or rib-crest tip).
    """
    n = len(detections)
    if n == 0:
        return []

    ordered = sorted(range(n), key=lambda i: detections[i][0])
    zs = [float(detections[i][0]) for i in ordered]
    polys = [detections[i][1] for i in ordered]
    bboxes = [p.bounds for p in polys]

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    buf_sq = xy_buffer_mm * xy_buffer_mm
    for i in range(n):
        zi = zs[i]
        bi = bboxes[i]
        pi = polys[i]
        for j in range(i + 1, n):
            dz = zs[j] - zi
            if dz > max_z_gap_mm:
                break
            if dz <= 1e-6:
                continue
            bj = bboxes[j]
            dx = max(0.0, bi[0] - bj[2], bj[0] - bi[2])
            dy = max(0.0, bi[1] - bj[3], bj[1] - bi[3])
            if dx * dx + dy * dy > buf_sq:
                continue
            if pi.distance(polys[j]) <= xy_buffer_mm:
                _union(i, j)

    groups: dict[int, list[int]] = {}
    for idx in range(n):
        groups.setdefault(_find(idx), []).append(idx)

    kept_flags = [False] * n
    for members in groups.values():
        distinct_z = sorted({round(zs[m], 4) for m in members})
        z_span = (distinct_z[-1] - distinct_z[0]) if len(distinct_z) >= 2 else 0.0
        max_area = max(float(polys[m].area) for m in members)
        if (len(distinct_z) >= 2 and z_span >= min_z_span_mm - 1e-6) or (
            max_area >= min_single_area_mm2
        ):
            for m in members:
                kept_flags[m] = True

    return [(zs[idx], polys[idx]) for idx in range(n) if kept_flags[idx]]


def fill_triangular_pinholes(tm: trimesh.Trimesh) -> bool:
    """Close simple 3-edge triangular pinholes without requiring optional ``networkx``."""
    faces = np.asarray(tm.faces, dtype=np.int64)
    if len(faces) == 0:
        return False
    half_edges: set[tuple[int, int]] = set()
    for a, b, c in faces:
        half_edges.add((int(a), int(b)))
        half_edges.add((int(b), int(c)))
        half_edges.add((int(c), int(a)))
    boundary_next: dict[int, list[int]] = {}
    for u, v in half_edges:
        if (v, u) not in half_edges:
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


def build_manifold_with_repair(
    mesh: trimesh.Trimesh,
) -> tuple[trimesh.Trimesh, manifold3d.Manifold | None, bool, bool, list[str]]:
    """Verify watertightness/manifoldness and run a trimesh -> manifold3d repair cascade."""
    repairs: list[str] = []
    tm = mesh.copy()

    verts_arr = np.asarray(tm.vertices, dtype=np.float64)
    if len(verts_arr) == 0 or len(tm.faces) == 0 or not np.all(np.isfinite(verts_arr)):
        return tm, None, False, False, repairs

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

        if len(tm.vertices) == 0 or len(tm.faces) == 0:
            return mesh.copy(), None, False, False, repairs

        # Step 2: winding / inversion / normals (guard optional networkx dependency)
        orig_vol = float(tm.volume)
        fixed_winding = False
        try:
            trimesh.repair.fix_winding(tm)
            fixed_winding = True
        except (ImportError, ModuleNotFoundError):
            pass
        with contextlib.suppress(ImportError, ModuleNotFoundError):
            trimesh.repair.fix_inversion(tm)
        try:
            trimesh.repair.fix_normals(tm)
            fixed_winding = True
        except (ImportError, ModuleNotFoundError):
            pass
        if orig_vol < 0.0 and float(tm.volume) > 0.0:
            repairs.append("trimesh_fix_inversion")
        elif fixed_winding and not is_valid_manifold:
            repairs.append("trimesh_fix_normals")

        # Step 3: hole filling (guard optional networkx dependency, fallback to pinhole filler)
        if not tm.is_watertight:
            try:
                filled = bool(trimesh.repair.fill_holes(tm))
                if filled or tm.is_watertight:
                    repairs.append("trimesh_fill_holes")
            except (ImportError, ModuleNotFoundError):
                if fill_triangular_pinholes(tm):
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


def build_manifold_safe(mesh: trimesh.Trimesh) -> manifold3d.Manifold | None:
    """Return a valid ``manifold3d.Manifold`` via full repair cascade, or ``None``."""
    try:
        _, manifold, _, _, _ = build_manifold_with_repair(mesh)
        return manifold
    except Exception:
        return None


def slice_plane_to_shapely(
    mesh: trimesh.Trimesh,
    manifold: manifold3d.Manifold | None,
    *,
    axis: Literal["x", "y", "z"],
    value: float,
    simplify_tol: float | None = 0.005,
) -> BaseGeometry:
    """Slice ``mesh`` by an axis-aligned plane via ``manifold3d`` or ``shapely.ops.polygonize``.

    Avoids ``trimesh.Path3D.discrete`` (which requires optional ``networkx``) by rotating
    meshes with proper ``det=+1`` axis permutations for C++ ``manifold3d.slice(...)`` and
    falling back to ``trimesh.intersections.mesh_plane`` + ``shapely.ops.polygonize``.
    """
    if axis == "z" and manifold is not None:
        try:
            return cross_section_to_shapely(manifold.slice(value), simplify_tol=simplify_tol)
        except Exception:
            pass

    if axis in {"x", "y"}:
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        if axis == "x":
            perm_verts = np.ascontiguousarray(verts[:, [1, 2, 0]])
            slice_val = value
        else:
            perm_verts = np.ascontiguousarray(
                np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]]),
                dtype=np.float32,
            )
            slice_val = -value
        try:
            rot_mesh = trimesh.Trimesh(vertices=perm_verts, faces=faces, process=False)
            rot_manifold = build_manifold_safe(rot_mesh)
            if rot_manifold is not None:
                return cross_section_to_shapely(
                    rot_manifold.slice(slice_val), simplify_tol=simplify_tol
                )
        except Exception:
            pass

    if axis == "x":
        origin = np.array([value, 0.0, 0.0], dtype=np.float64)
        normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        idx_h, idx_v = 1, 2
    elif axis == "y":
        origin = np.array([0.0, value, 0.0], dtype=np.float64)
        normal = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        idx_h, idx_v = 0, 2
    else:
        origin = np.array([0.0, 0.0, value], dtype=np.float64)
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        idx_h, idx_v = 0, 1

    try:
        segments = trimesh.intersections.mesh_plane(
            mesh, plane_normal=normal, plane_origin=origin
        )
    except Exception:
        return Polygon()
    if segments is None or len(segments) == 0:
        return Polygon()

    lines = [
        LineString(
            [
                (round(float(seg[0, idx_h]), 4), round(float(seg[0, idx_v]), 4)),
                (round(float(seg[1, idx_h]), 4), round(float(seg[1, idx_v]), 4)),
            ]
        )
        for seg in segments
    ]
    polys: list[tuple[float, Polygon]] = []
    for raw_poly in polygonize(lines):
        poly = raw_poly if raw_poly.is_valid else raw_poly.buffer(0)
        if isinstance(poly, Polygon) and not poly.is_empty and poly.area > 1e-6:
            polys.append((float(poly.area), poly))

    if not polys:
        return Polygon()
    polys.sort(key=lambda item: item[0], reverse=True)
    geom: BaseGeometry = polys[0][1]
    for _, poly in polys[1:]:
        geom = geom.symmetric_difference(poly)
    if not geom.is_valid:
        geom = geom.buffer(0)
    return geom


__all__ = [
    "MIN_PERSISTENT_THIN_Z_SPAN_MM",
    "MIN_SINGLE_SLICE_THIN_AREA_MM2",
    "MIN_STANDALONE_THIN_AREA_MM2",
    "MIN_THIN_AREA_MM2",
    "MIN_THIN_CORE_AREA_MM2",
    "THIN_CORE_EROSION_MM",
    "THIN_PERSISTENCE_XY_BUFFER_MM",
    "WALL_EPS_MM",
    "build_manifold_safe",
    "build_manifold_with_repair",
    "cross_section_to_shapely",
    "fill_triangular_pinholes",
    "filter_persistent_thin_regions",
    "iter_polygons",
    "morphological_thin_overlay",
    "morphological_thin_regions",
    "slice_plane_to_shapely",
]
