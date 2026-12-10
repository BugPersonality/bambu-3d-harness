"""Fast (<200 ms) geometric screening for fragile protrusions, Z-layer bending, and sharp roots.

Wired into Tier 1 :func:`harness.validators.geometry_qa.run_geometry_qa` to catch
slender cantilevered ears, tabs, and ribs (``t < 6.0 mm``, ``L / t >= 2.5``) before
printing, evaluating bending/interlayer stress under a configurable nominal load
(default ``15.0 N`` via ``params.json:design_load_n``, opt-out via
``params.json:structural_exempt = true``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import manifold3d
import numpy as np
import trimesh
from shapely.geometry import Point, Polygon
from shapely.geometry.base import BaseGeometry

from harness.cad_lib.mechanics import (
    DEFAULT_TARGET_FOS,
    LayerOrientation,
    MechanicsCheckResult,
    check_cantilever_ear,
)
from harness.cad_lib.profiles import default_calibration_profile, normalize_material_id
from harness.contracts import CalibrationProfile, QAFinding, Severity, Vec3
from harness.mesh.slicing import cross_section_to_shapely, iter_polygons

DEFAULT_DESIGN_LOAD_N: float = 15.0
MAX_PROTRUSION_THICKNESS_MM: float = 6.0
MIN_PROTRUSION_ASPECT_RATIO: float = 2.5
MIN_PROTRUSION_LENGTH_MM: float = 7.0
MIN_PROTRUSION_AREA_MM2: float = 0.5
MIN_ROOT_FILLET_MM: float = 0.5
MAX_TIP_LIP_THICKNESS_MM: float = 10.0

AxisName = Literal["x", "y", "z"]


@dataclass(frozen=True)
class ProtrusionAssessment:
    """Detected cantilevered protrusion with root fillet and structural mechanics evaluation."""

    axis: AxisName
    direction: Literal[-1, 1]
    length_mm: float
    thickness_mm: float
    width_mm: float
    aspect_ratio: float
    root_fillet_radius_mm: float
    fillet_source: Literal["step_brep", "mesh_dihedral", "none"]
    layer_orientation: LayerOrientation
    root_cad_mm: Vec3
    tip_cad_mm: Vec3
    mechanics: MechanicsCheckResult


@dataclass(frozen=True)
class StructuralCheckResult:
    """Aggregate output of Tier 1 structural protrusion screening."""

    exempt: bool
    design_load_n: float
    protrusions: list[ProtrusionAssessment] = field(default_factory=list)
    findings: list[QAFinding] = field(default_factory=list)


@dataclass
class _ProtrusionTrack:
    u_root: float
    root_parent_area: float
    root_parent_t: float
    u_tip: float
    last_poly: Polygon
    last_area: float
    samples: list[tuple[float, Polygon, float, float, float]]
    closed_by_bulky_end: bool = False


def _load_structural_params(
    model_path: Path | None,
    *,
    design_load_n: float | None,
    structural_exempt: bool | None,
) -> tuple[float, bool]:
    """Resolve ``(design_load_n, structural_exempt)`` from args or sibling ``params.json``."""
    resolved_load = design_load_n
    resolved_exempt = structural_exempt

    if model_path is not None and (resolved_load is None or resolved_exempt is None):
        params_path = model_path.parent / "params.json"
        if params_path.is_file():
            try:
                raw = json.loads(params_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                raw = None
            if isinstance(raw, dict):
                nested = raw.get("parameters")
                params_dict = nested if isinstance(nested, dict) else {}

                if resolved_exempt is None:
                    raw_exempt = params_dict.get("structural_exempt", raw.get("structural_exempt"))
                    if isinstance(raw_exempt, bool):
                        resolved_exempt = raw_exempt

                if resolved_load is None:
                    raw_load = params_dict.get("design_load_n", raw.get("design_load_n"))
                    if (
                        isinstance(raw_load, (int, float))
                        and not isinstance(raw_load, bool)
                        and math.isfinite(raw_load)
                        and raw_load > 0.0
                    ):
                        resolved_load = float(raw_load)

    final_load = (
        float(resolved_load)
        if (
            resolved_load is not None
            and math.isfinite(resolved_load)
            and resolved_load > 0.0
        )
        else DEFAULT_DESIGN_LOAD_N
    )
    final_exempt = bool(resolved_exempt) if resolved_exempt is not None else False
    return (final_load, final_exempt)


def _measure_poly_mrr(poly: Polygon) -> tuple[float, float]:
    """Return ``(min_dim_mm, max_dim_mm)`` of ``poly.minimum_rotated_rectangle``."""
    mrr = poly.minimum_rotated_rectangle
    if isinstance(mrr, Polygon) and len(mrr.exterior.coords) >= 4:
        coords = list(mrr.exterior.coords)
        e1 = float(Point(coords[0]).distance(Point(coords[1])))
        e2 = float(Point(coords[1]).distance(Point(coords[2])))
        return (min(e1, e2), max(e1, e2))
    bx0, by0, bx1, by1 = poly.bounds
    dx, dy = bx1 - bx0, by1 - by0
    return (min(dx, dy), max(dx, dy))


def _build_axis_slice_levels(
    mesh: trimesh.Trimesh,
    axis_idx: int,
    u_min: float,
    u_max: float,
) -> list[float]:
    """Build compact deterministic slice elevations along ``axis_idx`` straddling step faces."""
    span = u_max - u_min
    if not math.isfinite(span) or span < MIN_PROTRUSION_LENGTH_MM:
        return []

    first_u = u_min + min(0.12, span * 0.05)
    last_u = u_max - min(0.12, span * 0.05)
    if last_u <= first_u:
        return []

    step = max(1.8, span / 26.0)
    n_reg = max(4, min(32, math.ceil((last_u - first_u) / step) + 1))
    levels: list[float] = [float(v) for v in np.linspace(first_u, last_u, n_reg)]

    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    perp_mask = (np.abs(normals[:, axis_idx]) > 0.96) & (areas > 0.5)
    if np.any(perp_mask):
        level_areas: dict[float, float] = {}
        face_us = np.mean(tris[perp_mask, :, axis_idx], axis=1)
        for fu, fa in zip(face_us, areas[perp_mask], strict=True):
            if math.isfinite(fu) and math.isfinite(fa):
                ru = round(float(fu), 2)
                level_areas[ru] = level_areas.get(ru, 0.0) + float(fa)
        ranked = sorted(level_areas.items(), key=lambda item: (-item[1], item[0]))[:24]
        for u_lvl, _ in ranked:
            for delta in (-0.12, 0.12):
                cand = u_lvl + delta
                if u_min + 0.05 < cand < u_max - 0.05:
                    levels.append(cand)

    levels.sort()
    deduped: list[float] = []
    for lv in levels:
        if not deduped or (lv - deduped[-1]) >= 0.06:
            deduped.append(lv)
    return deduped


def _slice_axis_with_manifold(
    mesh: trimesh.Trimesh,
    manifold: manifold3d.Manifold,
    axis: AxisName,
    z_slices: Sequence[tuple[float, BaseGeometry]] | None,
) -> list[tuple[float, BaseGeometry]]:
    """Return ordered ``[(u_mm, shapely_geom)]`` slices perpendicular to ``axis``.

    Uses cyclic proper permutations (``det = +1``) so 2D slice coordinates map cleanly:
    - ``axis='z'``: ``(x, y)``
    - ``axis='x'``: ``(y, z)``
    - ``axis='y'``: ``(z, x)``
    """
    if axis == "z" and z_slices:
        non_empty = [(float(z), g) for z, g in z_slices if not g.is_empty]
        if len(non_empty) <= 85:
            return non_empty
        # Preserve slices adjacent to cross-section area transitions + uniform stride
        keep_idx: set[int] = {0, len(non_empty) - 1}
        stride = max(1, len(non_empty) // 40)
        for i in range(0, len(non_empty), stride):
            keep_idx.add(i)
        areas = [float(g.area) for _, g in non_empty]
        for i in range(1, len(non_empty)):
            a0, a1 = areas[i - 1], areas[i]
            if max(a0, a1) > 1.0 and abs(a1 - a0) / max(a0, a1) > 0.12:
                keep_idx.add(i - 1)
                keep_idx.add(i)
        return [non_empty[i] for i in sorted(keep_idx)]

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    axis_idx = {"x": 0, "y": 1, "z": 2}[axis]
    levels = _build_axis_slice_levels(
        mesh, axis_idx, float(bounds[0, axis_idx]), float(bounds[1, axis_idx])
    )
    if not levels:
        return []

    if axis == "z":
        target_manifold = manifold
    else:
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        if axis == "x":
            perm_verts = np.ascontiguousarray(verts[:, [1, 2, 0]])
        else:
            perm_verts = np.ascontiguousarray(verts[:, [2, 0, 1]])
        rot_mesh = manifold3d.Mesh(vert_properties=perm_verts, tri_verts=faces)
        target_manifold = manifold3d.Manifold(rot_mesh)
        if target_manifold.status() != manifold3d.Error.NoError or target_manifold.is_empty():
            rot_mesh.merge()
            target_manifold = manifold3d.Manifold(rot_mesh)
        if target_manifold.status() != manifold3d.Error.NoError or target_manifold.is_empty():
            return []

    out: list[tuple[float, BaseGeometry]] = []
    for u in levels:
        try:
            geom = cross_section_to_shapely(target_manifold.slice(u), simplify_tol=0.01)
        except Exception:
            continue
        if not geom.is_empty:
            out.append((u, geom))
    return out


def _slice_2d_to_cad_3d(axis: AxisName, u: float, p0: float, p1: float) -> Vec3:
    """Map ``(axis, u, p0, p1)`` from cyclic slice coordinates back to CAD ``(x, y, z)``."""
    if axis == "z":
        return (round(p0, 3), round(p1, 3), round(u, 3))
    if axis == "x":
        return (round(u, 3), round(p0, 3), round(p1, 3))
    return (round(p1, 3), round(u, 3), round(p0, 3))


def _scan_direction_tracks(
    ordered_slices: list[tuple[float, list[tuple[Polygon, float, float, float]]]],
    *,
    u_end_bound: float,
) -> list[_ProtrusionTrack]:
    """Track slender cantilevered features protruding in increasing signed ``u`` direction."""
    if len(ordered_slices) < 2:
        return []

    active: list[_ProtrusionTrack] = []
    finished: list[_ProtrusionTrack] = []

    for s_idx in range(1, len(ordered_slices)):
        u_prev, prev_comps = ordered_slices[s_idx - 1]
        u_curr, curr_comps = ordered_slices[s_idx]
        matched_tracks: set[int] = set()

        for poly, t_mm, w_mm, area_mm2 in curr_comps:
            if area_mm2 < MIN_PROTRUSION_AREA_MM2:
                continue

            # 1. Try extending an active protrusion track
            best_idx = -1
            best_overlap = 0.0
            for t_idx, trk in enumerate(active):
                if t_idx in matched_tracks:
                    continue
                if not poly.intersects(trk.last_poly.buffer(0.4)):
                    continue
                ov = float(poly.intersection(trk.last_poly.buffer(0.4)).area)
                if ov > best_overlap:
                    best_overlap = ov
                    best_idx = t_idx

            if best_idx >= 0:
                trk = active[best_idx]
                # If the slice reconnects to a bulky second body, mark closed (strut/bridge)
                is_bulky_end = (
                    area_mm2 >= max(1.7 * trk.last_area, 0.55 * trk.root_parent_area)
                    and t_mm >= MAX_PROTRUSION_THICKNESS_MM
                )
                if is_bulky_end:
                    trk.closed_by_bulky_end = True
                    matched_tracks.add(best_idx)
                    finished.append(trk)
                    continue

                if t_mm < MAX_TIP_LIP_THICKNESS_MM and area_mm2 < 0.7 * trk.root_parent_area:
                    trk.u_tip = u_curr
                    trk.last_poly = poly
                    trk.last_area = area_mm2
                    trk.samples.append((u_curr, poly, t_mm, w_mm, area_mm2))
                    matched_tracks.add(best_idx)
                    continue

            # 2. Otherwise check if this slender component steps down from a bulkier parent body
            if t_mm >= MAX_PROTRUSION_THICKNESS_MM:
                continue

            parent_hit: tuple[Polygon, float, float, float] | None = None
            best_parent_ov = 0.0
            for p_poly, p_t, p_w, p_area in prev_comps:
                if not poly.intersects(p_poly.buffer(0.25)):
                    continue
                ov = float(poly.intersection(p_poly.buffer(0.25)).area)
                if ov > best_parent_ov:
                    best_parent_ov = ov
                    parent_hit = (p_poly, p_t, p_w, p_area)

            if parent_hit is None:
                continue
            _, p_t, _, p_area = parent_hit
            is_step_down = (p_area >= 1.6 * area_mm2 and p_t > t_mm + 0.8) or (
                p_t >= max(t_mm + 1.8, 1.45 * t_mm)
            )
            if not is_step_down:
                continue

            # Walk back over any filleted shoulder flare to locate the true parent root plane
            # and verify the parent body has genuine axial bulk (not a razor-thin rib on a plate).
            u_root = 0.5 * (u_prev + u_curr)
            root_parent_area = p_area
            root_parent_t = p_t
            back_poly = parent_hit[0]
            back_idx = s_idx - 1
            while back_idx >= 1 and (u_curr - ordered_slices[back_idx - 1][0]) <= 6.0:
                u_b, b_comps = ordered_slices[back_idx - 1]
                next_parent: tuple[Polygon, float, float, float] | None = None
                best_b_ov = 0.0
                for bp, bt, bw, ba in b_comps:
                    if back_poly.intersects(bp.buffer(0.25)):
                        b_ov = float(back_poly.intersection(bp.buffer(0.25)).area)
                        if b_ov > best_b_ov:
                            best_b_ov = b_ov
                            next_parent = (bp, bt, bw, ba)
                if next_parent is None:
                    break
                np_poly, np_t, _, np_area = next_parent
                if np_area > 1.35 * root_parent_area or np_t > root_parent_t + 1.5:
                    u_root = 0.5 * (u_b + ordered_slices[back_idx][0])
                    root_parent_area = np_area
                    root_parent_t = np_t
                    back_poly = np_poly
                    back_idx -= 1
                else:
                    break

            # Measure axial depth of the bulkier parent body behind u_root so a thin 1 mm
            # rib sitting on top of a wider base plate is never mistaken for a parent body.
            min_parent_area = max(1.4 * area_mm2, 0.7 * root_parent_area)
            parent_back_u = ordered_slices[back_idx][0]
            probe_idx = back_idx - 1
            probe_poly = back_poly
            while probe_idx >= 0:
                u_p, p_comps = ordered_slices[probe_idx]
                matched_p: Polygon | None = None
                for bp, _bt, _bw, ba in p_comps:
                    if ba >= min_parent_area and probe_poly.intersects(bp.buffer(0.4)):
                        matched_p = bp
                        break
                if matched_p is None:
                    break
                parent_back_u = u_p
                probe_poly = matched_p
                probe_idx -= 1
            parent_axial_span = u_root - parent_back_u
            if parent_axial_span < max(2.2, 0.7 * t_mm):
                continue

            new_track = _ProtrusionTrack(
                u_root=u_root,
                root_parent_area=root_parent_area,
                root_parent_t=root_parent_t,
                u_tip=u_curr,
                last_poly=poly,
                last_area=area_mm2,
                samples=[(u_curr, poly, t_mm, w_mm, area_mm2)],
            )
            active.append(new_track)
            matched_tracks.add(len(active) - 1)

        # Retire unmatched active tracks (protrusion ended in free air!)
        still_active: list[_ProtrusionTrack] = []
        for idx, trk in enumerate(active):
            if idx in matched_tracks:
                if not trk.closed_by_bulky_end:
                    still_active.append(trk)
            else:
                finished.append(trk)
        active = still_active

    # Any tracks remaining at the final slice end in open air at the mesh extremity
    for trk in active:
        if not trk.closed_by_bulky_end:
            if u_end_bound > trk.u_tip and (u_end_bound - trk.u_tip) <= 1.5:
                trk.u_tip = u_end_bound
            finished.append(trk)

    return [t for t in finished if not t.closed_by_bulky_end]


def _inspect_root_fillet_step(
    step_shape: Any,
    axis: AxisName,
    direction: Literal[-1, 1],
    u_root: float,
    root_poly_bounds: tuple[float, float, float, float],
    max_search_u: float,
) -> float | None:
    """Inspect OCCT B-Rep faces in the root zone for a concave blend/fillet radius (mm)."""
    if step_shape is None:
        return None
    try:
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import (
            GeomAbs_BSplineSurface,
            GeomAbs_Cone,
            GeomAbs_Cylinder,
            GeomAbs_Torus,
        )
    except Exception:
        return None

    ax_idx = {"x": 0, "y": 1, "z": 2}[axis]
    p0_min, p1_min, p0_max, p1_max = root_poly_bounds
    pad_t = 3.5

    def _cad_box_contains(bb: Any) -> bool:
        mins = (float(bb.min.X), float(bb.min.Y), float(bb.min.Z))
        maxs = (float(bb.max.X), float(bb.max.Y), float(bb.max.Z))
        u_lo = min(u_root - direction * 0.8, u_root + direction * max_search_u)
        u_hi = max(u_root - direction * 0.8, u_root + direction * max_search_u)
        if maxs[ax_idx] < u_lo or mins[ax_idx] > u_hi:
            return False
        if axis == "z":
            c0_lo, c0_hi, c1_lo, c1_hi = mins[0], maxs[0], mins[1], maxs[1]
        elif axis == "x":
            c0_lo, c0_hi, c1_lo, c1_hi = mins[1], maxs[1], mins[2], maxs[2]
        else:
            c0_lo, c0_hi, c1_lo, c1_hi = mins[2], maxs[2], mins[0], maxs[0]
        return (
            c0_hi >= p0_min - pad_t
            and c0_lo <= p0_max + pad_t
            and c1_hi >= p1_min - pad_t
            and c1_lo <= p1_max + pad_t
        )

    ax_vec = np.zeros(3, dtype=np.float64)
    ax_vec[ax_idx] = float(direction)

    detected_radii: list[float] = []
    try:
        faces = list(step_shape.faces())
    except Exception:
        return None

    for face in faces:
        try:
            fbb = face.bounding_box()
            if not _cad_box_contains(fbb):
                continue
            surf = BRepAdaptor_Surface(face.wrapped)
            stype = surf.GetType()
            if stype not in {
                GeomAbs_Cylinder,
                GeomAbs_Torus,
                GeomAbs_Cone,
                GeomAbs_BSplineSurface,
            }:
                continue
            n_vec = face.normal_at(face.center())
            n_arr = np.array([float(n_vec.X), float(n_vec.Y), float(n_vec.Z)], dtype=np.float64)
            dot_ax = float(np.dot(n_arr, ax_vec))
            # Concave root fillet midpoint normal points between parent wall (+1) and ear flank (0)
            if not (0.18 <= dot_ax <= 0.94):
                continue
            if stype == GeomAbs_Cylinder:
                r = float(surf.Cylinder().Radius())
            elif stype == GeomAbs_Torus:
                r = float(surf.Torus().MinorRadius())
            else:
                mins = (float(fbb.min.X), float(fbb.min.Y), float(fbb.min.Z))
                maxs = (float(fbb.max.X), float(fbb.max.Y), float(fbb.max.Z))
                r = maxs[ax_idx] - mins[ax_idx]
            if 0.25 <= r <= 15.0:
                detected_radii.append(r)
        except Exception:
            continue

    return round(max(detected_radii), 2) if detected_radii else None


def _inspect_root_fillet_mesh(
    mesh: trimesh.Trimesh,
    axis: AxisName,
    direction: Literal[-1, 1],
    u_root: float,
    root_poly_bounds: tuple[float, float, float, float],
    width_mm: float,
    max_search_u: float,
) -> float:
    """Detect root fillet / 45-deg blend presence and estimate radius from mesh face normals."""
    ax_idx = {"x": 0, "y": 1, "z": 2}[axis]
    p0_idx, p1_idx = {"z": (0, 1), "x": (1, 2), "y": (2, 0)}[axis]
    p0_min, p1_min, p0_max, p1_max = root_poly_bounds
    pad_t = 3.5

    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    if len(centers) == 0:
        return 0.0

    du = float(direction) * (centers[:, ax_idx] - u_root)
    in_box = (
        (du >= -0.6)
        & (du <= max_search_u)
        & (centers[:, p0_idx] >= p0_min - pad_t)
        & (centers[:, p0_idx] <= p0_max + pad_t)
        & (centers[:, p1_idx] >= p1_min - pad_t)
        & (centers[:, p1_idx] <= p1_max + pad_t)
        & (areas > 1e-4)
    )
    if not np.any(in_box):
        return 0.0

    dot_ax = float(direction) * normals[in_box, ax_idx]
    local_du = du[in_box]
    local_areas = areas[in_box]

    # Blend/fillet/chamfer triangles at a concave root have normals pitched between
    # the parent face normal (+direction) and ear side faces (0.0): 0.18 <= dot_ax <= 0.92.
    blend_mask = (dot_ax >= 0.18) & (dot_ax <= 0.92) & (local_du >= -0.2)
    if not np.any(blend_mask):
        return 0.0

    blend_area = float(np.sum(local_areas[blend_mask]))
    min_required_area = max(1.2, 0.35 * width_mm)
    if blend_area < min_required_area:
        return 0.0

    blend_du = local_du[blend_mask]
    r_est = float(np.percentile(blend_du, 95))
    return round(max(0.0, min(15.0, r_est)), 2)


def analyze_structural_protrusions(
    mesh: trimesh.Trimesh,
    manifold: manifold3d.Manifold | None,
    *,
    material: str = "pla_basic",
    profile: CalibrationProfile | None = None,
    step_path: Path | None = None,
    model_path: Path | None = None,
    z_slices: Sequence[tuple[float, BaseGeometry]] | None = None,
    design_load_n: float | None = None,
    structural_exempt: bool | None = None,
    target_fos: float = DEFAULT_TARGET_FOS,
) -> StructuralCheckResult:
    """Screen ``mesh``/``manifold`` for fragile protrusions, Z-layer bending, and sharp roots."""
    load_n, exempt = _load_structural_params(
        model_path, design_load_n=design_load_n, structural_exempt=structural_exempt
    )
    if exempt or manifold is None or len(mesh.faces) == 0:
        return StructuralCheckResult(exempt=exempt, design_load_n=load_n)

    cal = profile or default_calibration_profile()
    mat_id = normalize_material_id(material)
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)):
        return StructuralCheckResult(exempt=False, design_load_n=load_n)

    raw_candidates: list[
        tuple[
            AxisName,
            Literal[-1, 1],
            float,  # u_root
            float,  # u_tip
            float,  # length_mm
            float,  # t_stem_mm
            float,  # w_stem_mm
            Polygon,  # root_poly
            Polygon,  # tip_poly
        ]
    ] = []

    for axis in ("x", "y", "z"):
        ax_name: AxisName = axis
        ax_idx = {"x": 0, "y": 1, "z": 2}[ax_name]
        if float(bounds[1, ax_idx] - bounds[0, ax_idx]) < MIN_PROTRUSION_LENGTH_MM:
            continue

        axis_slices = _slice_axis_with_manifold(mesh, manifold, ax_name, z_slices)
        if len(axis_slices) < 2:
            continue

        # Precompute per-slice polygon metrics once for both +axis and -axis scans
        pos_data: list[tuple[float, list[tuple[Polygon, float, float, float]]]] = []
        for u, geom in axis_slices:
            comps: list[tuple[Polygon, float, float, float]] = []
            for poly in iter_polygons(geom):
                area = float(poly.area)
                if area < MIN_PROTRUSION_AREA_MM2:
                    continue
                t_mm, w_mm = _measure_poly_mrr(poly)
                comps.append((poly, t_mm, w_mm, area))
            if comps:
                pos_data.append((u, comps))

        if len(pos_data) < 2:
            continue

        neg_data: list[tuple[float, list[tuple[Polygon, float, float, float]]]] = [
            (-u, comps) for u, comps in reversed(pos_data)
        ]

        for direction, scan_slices, end_bound in (
            (1, pos_data, float(bounds[1, ax_idx])),
            (-1, neg_data, -float(bounds[0, ax_idx])),
        ):
            dir_lit: Literal[-1, 1] = direction  # type: ignore[assignment]
            tracks = _scan_direction_tracks(scan_slices, u_end_bound=end_bound)
            for trk in tracks:
                length_mm = trk.u_tip - trk.u_root
                if length_mm < MIN_PROTRUSION_LENGTH_MM:
                    continue

                thin_samples = [s for s in trk.samples if s[2] < MAX_PROTRUSION_THICKNESS_MM]
                if not thin_samples:
                    continue

                # Measure stem thickness from the slender portion (lower 70% of thin samples
                # so a small root flare or tip lip never biases the critical stem section).
                t_vals = sorted(s[2] for s in thin_samples)
                w_vals = sorted(s[3] for s in thin_samples)
                t_stem = float(t_vals[len(t_vals) // 4])
                w_stem = float(w_vals[len(w_vals) // 2])
                if t_stem <= 0.05 or t_stem >= MAX_PROTRUSION_THICKNESS_MM:
                    continue

                aspect = length_mm / t_stem
                if aspect < MIN_PROTRUSION_ASPECT_RATIO:
                    continue

                # Convert signed u coordinates back to canonical CAD u
                u_root_cad = float(dir_lit) * trk.u_root
                u_tip_cad = float(dir_lit) * trk.u_tip
                raw_candidates.append(
                    (
                        ax_name,
                        dir_lit,
                        u_root_cad,
                        u_tip_cad,
                        length_mm,
                        t_stem,
                        w_stem,
                        thin_samples[0][1],
                        trk.last_poly,
                    )
                )

    if not raw_candidates:
        return StructuralCheckResult(exempt=False, design_load_n=load_n)

    # Lazy-load OCCT STEP B-Rep ONLY when slender protrusion candidates actually exist
    step_shape: Any = None
    if step_path is not None and step_path.is_file():
        try:
            import build123d as bd

            step_shape = bd.import_step(str(step_path))
        except Exception:
            step_shape = None

    assessments: list[ProtrusionAssessment] = []
    for (
        ax_name,
        dir_lit,
        u_root_cad,
        u_tip_cad,
        length_mm,
        t_stem,
        w_stem,
        root_poly,
        tip_poly,
    ) in raw_candidates:
        max_search_u = min(5.0, max(1.5, 0.45 * length_mm))
        r_step = _inspect_root_fillet_step(
            step_shape, ax_name, dir_lit, u_root_cad, root_poly.bounds, max_search_u
        )
        if r_step is not None and r_step >= MIN_ROOT_FILLET_MM:
            fillet_r = r_step
            fillet_src: Literal["step_brep", "mesh_dihedral", "none"] = "step_brep"
        else:
            r_mesh = _inspect_root_fillet_mesh(
                mesh, ax_name, dir_lit, u_root_cad, root_poly.bounds, w_stem, max_search_u
            )
            if r_mesh >= MIN_ROOT_FILLET_MM:
                fillet_r = r_mesh
                fillet_src = "mesh_dihedral"
            else:
                fillet_r = 0.0
                fillet_src = "none"

        layer_orient: LayerOrientation = "z_interlayer" if ax_name == "z" else "xy_inplane"
        mech_res = check_cantilever_ear(
            length_mm=length_mm,
            thickness_mm=t_stem,
            width_mm=w_stem,
            load_n=load_n,
            fillet_radius_mm=fillet_r,
            layer_orientation=layer_orient,
            material=mat_id,
            target_fos=target_fos,
            profile=cal,
        )

        rc = root_poly.centroid
        tc = tip_poly.centroid
        root_cad = _slice_2d_to_cad_3d(ax_name, u_root_cad, float(rc.x), float(rc.y))
        tip_cad = _slice_2d_to_cad_3d(ax_name, u_tip_cad, float(tc.x), float(tc.y))

        assessments.append(
            ProtrusionAssessment(
                axis=ax_name,
                direction=dir_lit,
                length_mm=round(length_mm, 2),
                thickness_mm=round(t_stem, 2),
                width_mm=round(w_stem, 2),
                aspect_ratio=round(length_mm / t_stem, 2),
                root_fillet_radius_mm=fillet_r,
                fillet_source=fillet_src,
                layer_orientation=layer_orient,
                root_cad_mm=root_cad,
                tip_cad_mm=tip_cad,
                mechanics=mech_res,
            )
        )

    # Deduplicate overlapping detections (keeping worst FoS first)
    assessments.sort(key=lambda a: (a.mechanics.fos, -a.aspect_ratio, a.root_cad_mm))
    deduped: list[ProtrusionAssessment] = []
    for item in assessments:
        if any(
            math.dist(item.root_cad_mm, prev.root_cad_mm) < 3.0
            and math.dist(item.tip_cad_mm, prev.tip_cad_mm) < 4.0
            for prev in deduped
        ):
            continue
        deduped.append(item)

    findings: list[QAFinding] = []
    for item in deduped:
        m = item.mechanics
        dir_str = f"{'+' if item.direction > 0 else '-'}{item.axis.upper()}"
        t_req = m.required_dimension_mm or round(item.thickness_mm * 1.5, 2)
        t_req_filleted = m.metrics.get("t_req_filleted_mm", t_req)

        if m.status != "pass":
            sev = Severity.FAIL if m.status == "fail" else Severity.WARN
            findings.append(
                QAFinding(
                    code="FRAGILE_PROTRUSION",
                    severity=sev,
                    message=(
                        f"Slender {dir_str} protrusion (L={item.length_mm:.1f}, "
                        f"t={item.thickness_mm:.2f}, w={item.width_mm:.1f} mm, "
                        f"L/t={item.aspect_ratio:.1f}, K_t={m.kt_factor:.2f}) has "
                        f"FoS={m.fos:.2f} under {load_n:g} N nominal load in {mat_id} "
                        f"(peak {m.stress_mpa:.1f} MPa vs {m.allowable_mpa:.1f} MPa allow)."
                    ),
                    location_cad_mm=item.root_cad_mm,
                    metric_value=m.fos,
                    threshold_value=target_fos,
                    suggestion=(
                        f"Thicken root to t_req >= {t_req:.2f} mm (or >= {t_req_filleted} mm "
                        "with R >= 2.0 mm fillet / 45-deg gusset), or set "
                        "'structural_exempt': true in params.json if non-load-bearing."
                    ),
                )
            )

        if item.layer_orientation == "z_interlayer" and m.fos < target_fos:
            findings.append(
                QAFinding(
                    code="Z_LAYER_BENDING_RISK",
                    severity=Severity.WARN,
                    message=(
                        f"Vertical {dir_str} protrusion (L={item.length_mm:.1f}, "
                        f"t={item.thickness_mm:.2f} mm) bends across weak Z layer lines "
                        f"(sigma_z_allow={m.allowable_mpa:.1f} MPa in {mat_id}, FoS={m.fos:.2f})."
                    ),
                    location_cad_mm=item.root_cad_mm,
                    metric_value=m.stress_mpa,
                    threshold_value=m.allowable_mpa,
                    suggestion=(
                        f"Reorient part so cantilever loads run in-plane (XY), or thicken root "
                        f"to t_req >= {t_req:.2f} mm with a triangular gusset."
                    ),
                )
            )

        if item.root_fillet_radius_mm < MIN_ROOT_FILLET_MM and m.fos < max(3.5, target_fos):
            rec_r = round(max(1.5, 0.5 * item.thickness_mm), 1)
            findings.append(
                QAFinding(
                    code="MISSING_ROOT_FILLET",
                    severity=Severity.WARN,
                    message=(
                        f"Sharp 90-deg root detected on {dir_str} protrusion "
                        f"(L={item.length_mm:.1f}, t={item.thickness_mm:.2f} mm), "
                        f"applying K_t={m.kt_factor:.2f} stress concentration."
                    ),
                    location_cad_mm=item.root_cad_mm,
                    metric_value=item.root_fillet_radius_mm,
                    threshold_value=MIN_ROOT_FILLET_MM,
                    suggestion=(
                        f"Add an R >= {rec_r:.1f} mm root fillet or 45-deg gusset rib "
                        f"(reduces required thickness from {t_req:.2f} mm to ~{t_req_filleted} mm)."
                    ),
                )
            )

    return StructuralCheckResult(
        exempt=False,
        design_load_n=load_n,
        protrusions=deduped,
        findings=findings,
    )


__all__ = [
    "DEFAULT_DESIGN_LOAD_N",
    "MAX_PROTRUSION_THICKNESS_MM",
    "MIN_PROTRUSION_ASPECT_RATIO",
    "MIN_PROTRUSION_LENGTH_MM",
    "MIN_ROOT_FILLET_MM",
    "ProtrusionAssessment",
    "StructuralCheckResult",
    "analyze_structural_protrusions",
]
