"""Deterministic Track A export pipeline: STEP, STL, Bambu 3MF, and glTF 2.0 GLB.

Enforces the frozen cross-stage coordinate contract:
- ``model.step``, ``model.3mf``, ``model.stl``: strictly CAD Z-up, millimeters,
  XY-centered on ``(0, 0)`` within ``[-128, +128]`` (default ``center_xy=True``)
  and seated at ``Z_min = 0.0`` (default ``seat_on_bed=True``).
- ``preview.glb``: strictly glTF 2.0 Y-up, meters (``(x*0.001, z*0.001, -y*0.001)``),
  with exact ``asset.extras`` matching :class:`harness.contracts.GlbAssetExtras` and
  inclusive 0-based ``[first_tri, last_tri]`` B-Rep face ranges.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import build123d as bd
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepLib import BRepLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Dir
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

from harness.cad_lib.joints import safe_edge_radius
from harness.cad_lib.profiles import (
    get_ams_slot_config,
    get_default_ams_slot,
    load_calibration_profile,
    normalize_material_id,
)
from harness.config import (
    MESH_DEFLECTION_MM,
    IterationFiles,
)
from harness.contracts import (
    BRepFaceMeta,
    CalibrationProfile,
    GlbAssetExtras,
    MaterialId,
)
from harness.io_atomic import sha256_file as compute_file_sha256
from harness.mesh.export import IterationExportBundle, PlateSpec
from harness.mesh.glb import (
    CHUNK_TYPE_BIN,
    CHUNK_TYPE_JSON,
    GLB_MAGIC,
    GLB_VERSION,
    apply_z_band_colors_to_mesh,
    normalize_glb,
    read_glb_extras,
    read_glb_json,
    write_glb_from_cad_arrays,
)
from harness.mesh.glb import (
    compute_vertex_normals_from_tris as _compute_vertex_normals_from_tris,
)
from harness.mesh.glb import (
    hex_to_rgba_float as _hex_to_rgba_float,
)
from harness.mesh.io import (
    cad_to_gltf_normals,
    cad_to_gltf_points,
    gltf_to_cad_points,
    load_mesh_file,
)
from harness.mesh.threemf import (
    AmsSlotOverride,
    ThreeMFObjectSpec,
    ThreeMFPartSpec,
    ZColorBand,
    is_valid_ams_slot,
    write_bambu_3mf,
)
from harness.mesh.threemf import inject_bambu_3mf_metadata as _inject_bambu_3mf_metadata

if TYPE_CHECKING:
    import manifold3d


@dataclass(frozen=True)
class BRepTessellation:
    """Native C++ OCCT tessellation arrays in CAD Z-up millimeters with face metadata."""

    vertices_cad_mm: np.ndarray  # (V, 3) float64
    triangles: np.ndarray  # (T, 3) uint32
    normals_cad: np.ndarray  # (V, 3) float64
    vertex_colors: np.ndarray | None  # (V, 4) float32 RGBA or None
    brep_faces: list[BRepFaceMeta]
    bbox_min_cad_mm: tuple[float, float, float]
    bbox_max_cad_mm: tuple[float, float, float]
    bbox_mm: tuple[float, float, float]
    solid_count: int


@dataclass(frozen=True)
class ExportResult:
    """Artifacts, integrity digests, and metadata written by :func:`export_iteration_artifacts`."""

    out_dir: Path
    step_path: Path
    stl_path: Path
    threemf_path: Path
    glb_path: Path
    step_sha256: str
    stl_sha256: str
    threemf_sha256: str
    glb_sha256: str
    bbox_mm: tuple[float, float, float]
    solid_count: int
    triangle_count: int
    glb_extras: GlbAssetExtras
    export_xy_shift_mm: tuple[float, float] = (0.0, 0.0)


def _safe_face_normal(
    face: bd.Face, face_verts: np.ndarray, face_tris_local: np.ndarray
) -> tuple[float, float, float]:
    """Query an outward unit normal on ``face``, falling back to mean triangle normal."""
    try:
        mid = face.position_at(0.5, 0.5)
        n = face.normal_at(mid)
        vec = np.array([float(n.X), float(n.Y), float(n.Z)], dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
            return (float(vec[0]), float(vec[1]), float(vec[2]))
    except Exception:
        pass
    try:
        n = face.normal_at()
        vec = np.array([float(n.X), float(n.Y), float(n.Z)], dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
            return (float(vec[0]), float(vec[1]), float(vec[2]))
    except Exception:
        pass
    v0 = face_verts[face_tris_local[:, 0]]
    v1 = face_verts[face_tris_local[:, 1]]
    v2 = face_verts[face_tris_local[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0).sum(axis=0)
    norm = float(np.linalg.norm(fn))
    if norm > 1e-12:
        fn /= norm
        return (float(fn[0]), float(fn[1]), float(fn[2]))
    return (0.0, 0.0, 1.0)


def _normalize_shapes_list(
    shape: bd.Shape | Sequence[bd.Shape],
) -> list[bd.Shape]:
    """Flatten input shape or sequence of shapes into individual solid/part items."""
    if isinstance(shape, Sequence) and not isinstance(shape, (str, bytes)):
        items = list(shape)
    elif isinstance(shape, bd.Compound) and getattr(shape, "children", None):
        items = [c for c in shape.children if list(c.solids())]
        if not items:
            items = [shape]
    else:
        solids = list(shape.solids())
        if len(solids) > 1:
            items = []
            for idx, sol in enumerate(solids):
                p = bd.Part(sol.wrapped)
                p.label = sol.label or f"part_{idx}"
                if getattr(sol, "color", None) is not None:
                    p.color = sol.color
                items.append(p)
        else:
            items = [shape]
    if not items:
        raise ValueError("Cannot export an empty shape list")
    return items


def tessellate_brep_shape(
    shape: bd.Shape | Sequence[bd.Shape],
    *,
    linear_deflection: float = MESH_DEFLECTION_MM,
    angular_deflection: float = 0.05,
    part_materials: Sequence[str] | None = None,
    part_colors_hex: Sequence[str | None] | None = None,
) -> BRepTessellation:
    """Tessellate a ``build123d`` shape via native C++ OCCT preserving exact ``brep_faces``.

    Vertices are intentionally kept un-welded across topological face seams so
    creased planar/curved normals remain crisp and every ``BRepFaceMeta`` carries
    an exact inclusive 0-based triangle range ``[first_tri, last_tri]``.
    """
    items = _normalize_shapes_list(shape)
    all_verts: list[np.ndarray] = []
    all_norms: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    all_colors: list[np.ndarray] = []
    use_colors = part_colors_hex is not None and any(c is not None for c in part_colors_hex)

    brep_faces: list[BRepFaceMeta] = []
    vert_offset = 0
    tri_offset = 0
    face_id = 0
    total_solids = 0

    for part_idx, item in enumerate(items):
        solids = list(item.solids())
        total_solids += max(1, len(solids))
        mat_id: str | None = None
        if part_materials and part_idx < len(part_materials):
            mat_id = normalize_material_id(part_materials[part_idx])

        color_rgba: tuple[float, float, float, float] = (0.85, 0.87, 0.90, 1.0)
        if use_colors and part_colors_hex and part_idx < len(part_colors_hex):
            c_hex = part_colors_hex[part_idx]
            if c_hex:
                color_rgba = _hex_to_rgba_float(c_hex)

        mesh_gen = BRepMesh_IncrementalMesh(
            item.wrapped, linear_deflection, False, angular_deflection, True
        )
        mesh_gen.Perform()
        BRepLib.EnsureNormalConsistency_s(item.wrapped)

        for face in item.faces():
            loc = TopLoc_Location()
            tri_obj = BRep_Tool.Triangulation_s(face.wrapped, loc)
            if tri_obj is None:
                continue
            n_nodes = int(tri_obj.NbNodes())
            n_tris = int(tri_obj.NbTriangles())
            if n_nodes == 0 or n_tris == 0:
                continue

            trsf = loc.Transformation()
            is_rev = face.wrapped.Orientation() == TopAbs_REVERSED
            flip_winding = bool(is_rev ^ trsf.IsNegative())

            pts = np.empty((n_nodes, 3), dtype=np.float64)
            for i in range(1, n_nodes + 1):
                p = tri_obj.Node(i).Transformed(trsf)
                pts[i - 1, 0] = p.X()
                pts[i - 1, 1] = p.Y()
                pts[i - 1, 2] = p.Z()

            local_tris_list: list[tuple[int, int, int]] = []
            for j in range(1, n_tris + 1):
                n1, n2, n3 = tri_obj.Triangle(j).Get()
                i0, i1, i2 = (n1 - 1, n3 - 1, n2 - 1) if flip_winding else (n1 - 1, n2 - 1, n3 - 1)
                if i0 in (i1, i2) or i1 == i2:
                    continue
                local_tris_list.append((i0, i1, i2))

            if not local_tris_list:
                continue

            local_tris = np.asarray(local_tris_list, dtype=np.uint32)
            tri_norms = _compute_vertex_normals_from_tris(pts, local_tris)

            if tri_obj.HasNormals():
                occt_norms = np.empty((n_nodes, 3), dtype=np.float64)
                for i in range(1, n_nodes + 1):
                    nv = tri_obj.Normal(i)
                    nx, ny, nz = float(nv.X()), float(nv.Y()), float(nv.Z())
                    mag = float(np.sqrt(nx * nx + ny * ny + nz * nz))
                    if mag > 1e-12:
                        d = gp_Dir(nx / mag, ny / mag, nz / mag).Transformed(trsf)
                        occt_norms[i - 1] = (d.X(), d.Y(), d.Z())
                    else:
                        occt_norms[i - 1] = tri_norms[i - 1]
                # Align orientation defensively against geometric triangle normals
                dots = np.sum(occt_norms * tri_norms, axis=1)
                if float(np.mean(dots)) < 0.0:
                    occt_norms = -occt_norms
                norms = occt_norms
            else:
                norms = tri_norms

            global_tris = local_tris + np.uint32(vert_offset)
            first_tri = tri_offset
            last_tri = tri_offset + len(global_tris) - 1

            center_vec = face.center()
            normal_cad = _safe_face_normal(face, pts, local_tris)
            # Ensure face normal agrees with tessellated triangle winding
            mean_tri_n = np.mean(tri_norms, axis=0)
            if float(np.dot(normal_cad, mean_tri_n)) < -0.2:
                normal_cad = (-normal_cad[0], -normal_cad[1], -normal_cad[2])

            geom_type_name = getattr(face.geom_type, "name", str(face.geom_type))
            brep_faces.append(
                BRepFaceMeta(
                    face_id=face_id,
                    first_tri=first_tri,
                    last_tri=last_tri,
                    geom_type=str(geom_type_name),
                    area_mm2=max(0.0, float(face.area)),
                    center_cad_mm=(float(center_vec.X), float(center_vec.Y), float(center_vec.Z)),
                    normal_cad=normal_cad,
                    part_index=part_idx,
                    material_id=mat_id,
                )
            )

            all_verts.append(pts)
            all_norms.append(norms)
            all_tris.append(global_tris)
            if use_colors:
                c_arr = np.tile(np.asarray(color_rgba, dtype=np.float32), (n_nodes, 1))
                all_colors.append(c_arr)

            vert_offset += n_nodes
            tri_offset += len(global_tris)
            face_id += 1

    if not all_verts or not all_tris:
        raise ValueError("OCCT tessellation produced zero triangles")

    vertices = np.vstack(all_verts)
    normals = np.vstack(all_norms)
    triangles = np.vstack(all_tris)
    vertex_colors = np.vstack(all_colors) if use_colors and all_colors else None

    bmin = vertices.min(axis=0)
    bmax = vertices.max(axis=0)
    bext = bmax - bmin

    return BRepTessellation(
        vertices_cad_mm=vertices,
        triangles=triangles,
        normals_cad=normals,
        vertex_colors=vertex_colors,
        brep_faces=brep_faces,
        bbox_min_cad_mm=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max_cad_mm=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        bbox_mm=(float(bext[0]), float(bext[1]), float(bext[2])),
        solid_count=total_solids,
    )


def brep_to_manifold(
    shape: bd.Shape | Sequence[bd.Shape],
    linear_deflection: float = 0.05,
    angular_deflection: float = 0.1,
) -> manifold3d.Manifold:
    """Convert a ``build123d`` B-Rep shape directly into a watertight ``manifold3d.Manifold``.

    Eliminates ad-hoc temporary STL round-trips in Track C CAD+TopOpt hybrid scripts while
    honoring both ``linear_deflection`` (mm) and ``angular_deflection`` (rad).
    """
    import trimesh

    from harness.mesh.slicing import build_manifold_with_repair

    if linear_deflection <= 0.0 or angular_deflection <= 0.0:
        raise ValueError("linear_deflection and angular_deflection must be positive")

    tess = tessellate_brep_shape(
        shape,
        linear_deflection=linear_deflection,
        angular_deflection=angular_deflection,
    )
    tm = trimesh.Trimesh(
        vertices=np.asarray(tess.vertices_cad_mm, dtype=np.float64),
        faces=np.asarray(tess.triangles, dtype=np.int64),
        process=True,
    )
    if float(tm.volume) < 0.0:
        tm.invert()
    _, mf, _, is_mf, _ = build_manifold_with_repair(tm)
    if mf is None or not is_mf or mf.is_empty():
        raise ValueError("Failed to convert B-Rep shape into a watertight manifold3d.Manifold")
    return mf


def _resolve_color_for_slot(
    slot: int,
    cal: CalibrationProfile,
    ams_overrides: dict[int, AmsSlotOverride] | None,
    explicit_hex: str | None = None,
) -> str | None:
    if explicit_hex:
        return explicit_hex
    if ams_overrides and slot in ams_overrides and ams_overrides[slot].color_hex:
        return ams_overrides[slot].color_hex
    try:
        return get_ams_slot_config(slot, profile=cal).color_hex
    except KeyError:
        return None


def export_iteration_artifacts(
    shape: bd.Shape | Sequence[bd.Shape],
    out_dir: Path | str,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    part_slots: Sequence[int] | None = None,
    part_materials: Sequence[str | MaterialId] | None = None,
    part_colors_hex: Sequence[str | None] | None = None,
    linear_deflection: float = MESH_DEFLECTION_MM,
    angular_deflection: float = 0.05,
    seat_on_bed: bool = True,
    center_xy: bool = True,
    z_color_swaps: Sequence[ZColorBand] = (),
    ams_overrides: dict[int, AmsSlotOverride] | None = None,
    print_sequence: str | None = None,
    profile: CalibrationProfile | None = None,
) -> ExportResult:
    """Export canonical Track A artifacts to ``out_dir``: STEP, STL, Bambu 3MF, and GLB.

    - ``model.step``, ``model.stl``, ``model.3mf`` are strictly Z-up millimeters,
      centered on XY ``(0, 0)`` within ``[-128, +128]`` when ``center_xy=True`` and
      seated flat at ``Z_min = 0.0`` when ``seat_on_bed=True``.
    - ``preview.glb`` is strictly glTF 2.0 Y-up meters produced via native C++ OCCT
      tessellation + :func:`normalize_glb`, embedding ``GlbAssetExtras`` and exact
      inclusive ``[first_tri, last_tri]`` ``brep_faces`` metadata.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cal = profile or load_calibration_profile()
    base_mat = normalize_material_id(material)

    raw_items = _normalize_shapes_list(shape)
    compound_raw = bd.Compound(children=raw_items) if len(raw_items) > 1 else raw_items[0]
    bb = compound_raw.bounding_box()
    dx = -0.5 * float(bb.min.X + bb.max.X) if center_xy else 0.0
    dy = -0.5 * float(bb.min.Y + bb.max.Y) if center_xy else 0.0
    dz = -float(bb.min.Z) if seat_on_bed else 0.0

    shift = bd.Pos(dx, dy, dz)
    needs_shift = abs(dx) > 1e-9 or abs(dy) > 1e-9 or abs(dz) > 1e-9

    items: list[bd.Shape] = []
    part_names: list[str] = []
    resolved_slots: list[int] = []
    resolved_materials: list[str] = []
    resolved_colors: list[str | None] = []

    default_slot_cfg = get_default_ams_slot(base_mat, profile=cal)
    default_slot = default_slot_cfg.slot if default_slot_cfg is not None else 1

    for idx, item in enumerate(raw_items):
        shifted = shift * item if needs_shift else item
        label = item.label or f"part_{idx}"
        shifted.label = label
        part_names.append(label)

        slot = int(part_slots[idx]) if part_slots and idx < len(part_slots) else default_slot
        if not is_valid_ams_slot(slot):
            raise ValueError(f"AMS slot index must be in 1..16 or 254 (vt_tray), got {slot}")
        resolved_slots.append(slot)

        if part_materials and idx < len(part_materials):
            p_mat = normalize_material_id(part_materials[idx])
        elif ams_overrides and slot in ams_overrides and ams_overrides[slot].material_id:
            ov_mat = ams_overrides[slot].material_id
            assert ov_mat is not None
            p_mat = normalize_material_id(ov_mat)
        else:
            try:
                p_mat = normalize_material_id(get_ams_slot_config(slot, profile=cal).material_id)
            except KeyError:
                p_mat = base_mat
        resolved_materials.append(p_mat)

        explicit_hex = (
            part_colors_hex[idx]
            if part_colors_hex is not None and idx < len(part_colors_hex)
            else None
        )
        color_hex = _resolve_color_for_slot(slot, cal, ams_overrides, explicit_hex)
        resolved_colors.append(color_hex)

        if color_hex is not None and (
            explicit_hex is not None or getattr(shifted, "color", None) is None
        ):
            shifted.color = bd.Color(color_hex)
        items.append(shifted)

    export_shape: bd.Shape = (
        bd.Compound(children=items, label="harness_assembly") if len(items) > 1 else items[0]
    )

    step_path = out_path / IterationFiles.MODEL_STEP
    stl_path = out_path / IterationFiles.MODEL_STL
    threemf_path = out_path / IterationFiles.MODEL_3MF
    glb_path = out_path / IterationFiles.PREVIEW_GLB

    # 1. Canonical STEP (Z-up, mm)
    bd.export_step(export_shape, str(step_path))

    # 2. High-res binary STL (Z-up, mm)
    bd.export_stl(
        export_shape,
        str(stl_path),
        tolerance=linear_deflection,
        angular_tolerance=angular_deflection,
    )

    # 3. High-res multi-body / Z-band 3MF (Z-up, mm) + Bambu Studio metadata
    if z_color_swaps:
        import trimesh

        obj_specs: list[ThreeMFObjectSpec] = []
        for idx, item in enumerate(items):
            item_tess = tessellate_brep_shape(
                item,
                linear_deflection=linear_deflection,
                angular_deflection=angular_deflection,
            )
            tm = trimesh.Trimesh(
                vertices=item_tess.vertices_cad_mm,
                faces=item_tess.triangles,
                process=True,
            )
            if float(tm.volume) < 0.0:
                tm.invert()
            obj_specs.append(
                ThreeMFObjectSpec(
                    name=part_names[idx],
                    parts=[
                        ThreeMFPartSpec(
                            name=part_names[idx],
                            mesh=tm,
                            extruder=resolved_slots[idx],
                            color_hex=resolved_colors[idx],
                            material_id=resolved_materials[idx],
                        )
                    ],
                )
            )
        write_bambu_3mf(
            obj_specs,
            threemf_path,
            z_color_swaps=z_color_swaps,
            profile=cal,
            ams_overrides=ams_overrides,
            part_colors_hex=resolved_colors,
            print_sequence=print_sequence,
        )
    else:
        mesher = bd.Mesher()
        for item in items:
            mesher.add_shape(
                item,
                linear_deflection=linear_deflection,
                angular_deflection=angular_deflection,
            )
        mesher.write(str(threemf_path))
        _inject_bambu_3mf_metadata(
            threemf_path,
            part_names,
            resolved_slots,
            cal,
            ams_overrides=ams_overrides,
            part_colors_hex=resolved_colors,
            print_sequence=print_sequence,
        )

    # 4. Native C++ OCCT tessellation -> glTF 2.0 preview.glb (Y-up, m, brep_faces)
    tess = tessellate_brep_shape(
        items,
        linear_deflection=linear_deflection,
        angular_deflection=angular_deflection,
        part_materials=resolved_materials,
        part_colors_hex=resolved_colors if len(items) > 1 or any(resolved_colors) else None,
    )
    glb_verts = tess.vertices_cad_mm
    glb_norms = tess.normals_cad
    glb_tris = tess.triangles
    glb_colors = tess.vertex_colors

    if z_color_swaps:
        z_band_rgba = [
            (
                float(b.z_min_mm),
                float(b.z_max_mm),
                _hex_to_rgba_float(
                    _resolve_color_for_slot(b.slot, cal, ams_overrides, b.color_hex) or "#D9DEE6"
                ),
            )
            for b in z_color_swaps
        ]
        default_hex = resolved_colors[0] if resolved_colors and resolved_colors[0] else "#D9DEE6"
        glb_verts, glb_norms, glb_tris, glb_colors = apply_z_band_colors_to_mesh(
            glb_verts,
            glb_norms,
            glb_tris,
            z_band_rgba,
            _hex_to_rgba_float(default_hex),
        )

    glb_extras = normalize_glb(
        (glb_verts, glb_tris),
        glb_path,
        source_coords="cad_z_up_mm",
        normals_cad=glb_norms,
        vertex_colors=glb_colors,
        brep_faces=tess.brep_faces,
        source_format="step",
        generator="3d-harness-occt-glb-exporter",
    )

    return ExportResult(
        out_dir=out_path,
        step_path=step_path,
        stl_path=stl_path,
        threemf_path=threemf_path,
        glb_path=glb_path,
        step_sha256=compute_file_sha256(step_path),
        stl_sha256=compute_file_sha256(stl_path),
        threemf_sha256=compute_file_sha256(threemf_path),
        glb_sha256=compute_file_sha256(glb_path),
        bbox_mm=tess.bbox_mm,
        solid_count=tess.solid_count,
        triangle_count=len(glb_tris),
        glb_extras=glb_extras,
        export_xy_shift_mm=(float(dx), float(dy)),
    )


__all__ = [
    "CHUNK_TYPE_BIN",
    "CHUNK_TYPE_JSON",
    "GLB_MAGIC",
    "GLB_VERSION",
    "BRepTessellation",
    "ExportResult",
    "IterationExportBundle",
    "PlateSpec",
    "brep_to_manifold",
    "cad_to_gltf_normals",
    "cad_to_gltf_points",
    "compute_file_sha256",
    "export_iteration_artifacts",
    "gltf_to_cad_points",
    "load_mesh_file",
    "normalize_glb",
    "read_glb_extras",
    "read_glb_json",
    "safe_edge_radius",
    "tessellate_brep_shape",
    "write_glb_from_cad_arrays",
]
