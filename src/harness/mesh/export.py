"""Mesh / Track C hybrid iteration exporter without mandatory OCCT ``model.step``.

Writes:
- ``model.stl``: binary STL, strictly Z-up millimeters, centered on XY ``(0, 0)``
  (when ``center_xy=True``) and ``Z_min = 0.0`` (when ``seat_on_bed=True``)
- ``model.3mf``: multi-body or composite Bambu Studio OPC 3MF with
  ``Metadata/model_settings.config`` and ``Metadata/project_settings.config``
- ``preview.glb``: strict glTF 2.0 Y-up meters with ``GlbAssetExtras``, creased normals
  (default ``35°``), AMS slot colors, and optional Z-band color swaps
- optional ``non_design.step``: copied verbatim if provided (zero ``OCP``/``build123d`` import)
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import manifold3d
import numpy as np
import trimesh

from harness.cad_lib.profiles import (
    get_ams_slot_config,
    get_default_ams_slot,
    load_calibration_profile,
    normalize_material_id,
)
from harness.config import IterationFiles
from harness.contracts import CalibrationProfile, GlbAssetExtras, MaterialId
from harness.io_atomic import atomic_write_bytes, sha256_file
from harness.mesh.glb import (
    apply_z_band_colors_to_mesh,
    compute_creased_vertices_and_normals,
    compute_vertex_normals_from_tris,
    hex_to_rgba_float,
    normalize_glb,
)
from harness.mesh.slicing import build_manifold_with_repair
from harness.mesh.threemf import (
    THREEMF_CORE_NS,
    AmsSlotOverride,
    IterationExportBundle,
    PlateSpec,
    ThreeMFObjectSpec,
    ThreeMFPartSpec,
    ZColorBand,
    inject_bambu_3mf_metadata,
    is_valid_ams_slot,
    resolve_part_material,
    write_bambu_3mf,
)

_THREEMF_CONTENT_TYPES_XML: bytes = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
    b'  <Default Extension="rels" '
    b'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
    b'  <Default Extension="model" '
    b'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
    b"</Types>\n"
)

_THREEMF_RELS_XML: bytes = (
    b'<?xml version="1.0" encoding="UTF-8"?>\n'
    b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
    b'  <Relationship Target="/3D/3dmodel.model" Id="rel0" '
    b'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
    b"</Relationships>\n"
)

NON_DESIGN_STEP_FILENAME = "non_design.step"


@dataclass(frozen=True)
class MeshExportResult:
    """Artifacts, integrity digests, and mesh QA summary from mesh iteration export."""

    out_dir: Path
    stl_path: Path
    threemf_path: Path
    glb_path: Path
    stl_sha256: str
    threemf_sha256: str
    glb_sha256: str
    bbox_mm: tuple[float, float, float]
    solid_count: int
    triangle_count: int
    is_watertight: bool
    is_manifold: bool
    repairs_applied: list[str]
    glb_extras: GlbAssetExtras
    step_path: Path | None = None
    step_sha256: str | None = None
    non_design_step_path: Path | None = None
    non_design_step_sha256: str | None = None
    export_xy_shift_mm: tuple[float, float] = (0.0, 0.0)


def manifold_to_trimesh(manifold: manifold3d.Manifold) -> trimesh.Trimesh:
    """Convert a ``manifold3d.Manifold`` into a Z-up mm ``trimesh.Trimesh``."""
    if manifold.is_empty():
        raise ValueError("Cannot convert an empty manifold3d.Manifold to Trimesh")
    mesh_data = manifold.to_mesh()
    verts = np.asarray(mesh_data.vert_properties[:, :3], dtype=np.float64)
    tris = np.asarray(mesh_data.tri_verts, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        raise ValueError("manifold3d.Manifold produced zero vertices or triangles")
    if not np.all(np.isfinite(verts)):
        raise ValueError("manifold3d.Manifold contains non-finite (NaN/Inf) vertices")
    return trimesh.Trimesh(vertices=verts, faces=tris, process=False)


def _single_mesh_to_trimesh(item: trimesh.Trimesh | manifold3d.Manifold) -> trimesh.Trimesh:
    if isinstance(item, manifold3d.Manifold):
        return manifold_to_trimesh(item)
    if isinstance(item, trimesh.Trimesh):
        verts = np.asarray(item.vertices, dtype=np.float64)
        faces = np.asarray(item.faces, dtype=np.int64)
        if len(verts) == 0 or len(faces) == 0:
            raise ValueError("Cannot export empty Trimesh")
        if not np.all(np.isfinite(verts)):
            raise ValueError("Trimesh contains non-finite (NaN/Inf) vertices")
        return trimesh.Trimesh(vertices=verts.copy(), faces=faces.copy(), process=False)
    raise TypeError(
        "Each mesh item must be trimesh.Trimesh or manifold3d.Manifold; "
        f"got {type(item).__name__}"
    )


def _normalize_mesh_inputs(
    meshes: trimesh.Trimesh
    | manifold3d.Manifold
    | Sequence[trimesh.Trimesh | manifold3d.Manifold],
) -> list[trimesh.Trimesh]:
    if isinstance(meshes, (trimesh.Trimesh, manifold3d.Manifold)):
        raw_items: list[trimesh.Trimesh | manifold3d.Manifold] = [meshes]
    elif isinstance(meshes, Sequence) and not isinstance(meshes, (str, bytes)):
        raw_items = list(meshes)
    else:
        raise TypeError(
            "Expected trimesh.Trimesh, manifold3d.Manifold, or sequence thereof; "
            f"got {type(meshes).__name__}"
        )
    if not raw_items:
        raise ValueError("Cannot export an empty mesh sequence")
    return [_single_mesh_to_trimesh(item) for item in raw_items]


def _build_multibody_3mf_model_xml(
    parts: Sequence[trimesh.Trimesh],
    part_names: Sequence[str],
) -> bytes:
    """Serialize one or more Z-up mm meshes into a spec-compliant ``3D/3dmodel.model`` XML."""
    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model xmlns="{THREEMF_CORE_NS}" unit="millimeter" xml:lang="en-US">',
        "  <resources>",
    ]
    for idx, (tm, name) in enumerate(zip(parts, part_names, strict=True), start=1):
        verts = np.asarray(tm.vertices, dtype=np.float64)
        faces = np.asarray(tm.faces, dtype=np.int64)
        lines.append(f'    <object id="{idx}" type="model" name={quoteattr(name)}>')
        lines.append("      <mesh>")
        lines.append("        <vertices>")
        lines.extend(
            f'          <vertex x="{vx:.6f}" y="{vy:.6f}" z="{vz:.6f}"/>'
            for vx, vy, vz in verts
        )
        lines.append("        </vertices>")
        lines.append("        <triangles>")
        lines.extend(
            f'          <triangle v1="{int(v1)}" v2="{int(v2)}" v3="{int(v3)}"/>'
            for v1, v2, v3 in faces
        )
        lines.append("        </triangles>")
        lines.append("      </mesh>")
        lines.append("    </object>")
    lines.append("  </resources>")
    lines.append("  <build>")
    for idx in range(1, len(parts) + 1):
        lines.append(f'    <item objectid="{idx}"/>')
    lines.append("  </build>")
    lines.append("</model>")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _write_multibody_3mf(
    threemf_path: Path,
    parts: Sequence[trimesh.Trimesh],
    part_names: list[str],
    part_slots: list[int],
    profile: CalibrationProfile,
    *,
    ams_overrides: dict[int, AmsSlotOverride] | None = None,
    part_colors_hex: Sequence[str | None] | None = None,
    print_sequence: str | None = None,
) -> None:
    """Atomically write multi-body 3MF and inject Bambu Studio slot/profile metadata."""
    model_xml = _build_multibody_3mf_model_xml(parts, part_names)
    threemf_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{threemf_path.name}.", suffix=".tmp", dir=str(threemf_path.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            zout.writestr("[Content_Types].xml", _THREEMF_CONTENT_TYPES_XML)
            zout.writestr("_rels/.rels", _THREEMF_RELS_XML)
            zout.writestr("3D/3dmodel.model", model_xml)
        os.replace(tmp_path, threemf_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    inject_bambu_3mf_metadata(
        threemf_path,
        part_names,
        part_slots,
        profile,
        ams_overrides=ams_overrides,
        part_colors_hex=part_colors_hex,
        print_sequence=print_sequence,
    )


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


def _resolve_z_band_rgba_specs(
    z_color_swaps: Sequence[ZColorBand],
    cal: CalibrationProfile,
    ams_overrides: dict[int, AmsSlotOverride] | None,
) -> list[tuple[float, float, tuple[float, float, float, float]]]:
    specs: list[tuple[float, float, tuple[float, float, float, float]]] = []
    for band in z_color_swaps:
        c_hex = _resolve_color_for_slot(band.slot, cal, ams_overrides, band.color_hex)
        rgba = hex_to_rgba_float(c_hex) if c_hex else (0.85, 0.87, 0.90, 1.0)
        specs.append((float(band.z_min_mm), float(band.z_max_mm), rgba))
    return specs


def export_mesh_iteration_artifacts(
    meshes: trimesh.Trimesh
    | manifold3d.Manifold
    | ThreeMFObjectSpec
    | ThreeMFPartSpec
    | Sequence[trimesh.Trimesh | manifold3d.Manifold | ThreeMFObjectSpec | ThreeMFPartSpec],
    out_dir: Path | str,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    part_names: Sequence[str] | None = None,
    part_slots: Sequence[int] | None = None,
    part_materials: Sequence[str | MaterialId] | None = None,
    part_colors_hex: Sequence[str | None] | None = None,
    seat_on_bed: bool = True,
    center_xy: bool = True,
    crease_angle_deg: float | None = 35.0,
    z_color_swaps: Sequence[ZColorBand] = (),
    ams_overrides: dict[int, AmsSlotOverride] | None = None,
    print_sequence: str | None = None,
    source_format: str = "topopt_mesh",
    profile: CalibrationProfile | None = None,
    non_design_step_path: Path | str | None = None,
    non_design_step_bytes: bytes | None = None,
) -> MeshExportResult:
    """Export canonical mesh/hybrid iteration artifacts (zero ``OCP``/``build123d`` dependency).

    Writes:
    - ``model.stl`` (Z-up mm binary STL)
    - ``model.3mf`` (Z-up mm multi-body / composite OPC 3MF with Bambu Studio metadata)
    - ``preview.glb`` (glTF 2.0 Y-up meters with ``GlbAssetExtras`` and creased normals)
    - ``non_design.step`` (optional; written verbatim if bytes or source path provided)
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cal = profile or load_calibration_profile()
    base_mat = normalize_material_id(material)
    default_slot_cfg = get_default_ams_slot(base_mat, profile=cal)
    default_slot = default_slot_cfg.slot if default_slot_cfg is not None else 1

    # Normalize inputs into either structured ThreeMFObjectSpec groups or flat mesh list
    if isinstance(
        meshes,
        (trimesh.Trimesh, manifold3d.Manifold, ThreeMFObjectSpec, ThreeMFPartSpec),
    ):
        raw_seq: list[Any] = [meshes]
    elif isinstance(meshes, Sequence) and not isinstance(meshes, (str, bytes)):
        raw_seq = list(meshes)
    else:
        raise TypeError(
            "Expected trimesh.Trimesh, manifold3d.Manifold, ThreeMFObjectSpec, ThreeMFPartSpec, "
            f"or sequence thereof; got {type(meshes).__name__}"
        )
    if not raw_seq:
        raise ValueError("Cannot export an empty mesh sequence")

    has_structured_specs = any(
        isinstance(x, (ThreeMFObjectSpec, ThreeMFPartSpec)) for x in raw_seq
    )

    # Flatten into (group_index, group_name, part_name, trimesh, extruder, color_hex, mat_id)
    flat_records: list[tuple[int, str, str, trimesh.Trimesh, int, str | None, str | None]] = []
    flat_idx = 0
    for grp_idx, item in enumerate(raw_seq):
        if isinstance(item, ThreeMFObjectSpec):
            tx, ty, tz = item.transform_mm
            t_vec = np.array([float(tx), float(ty), float(tz)], dtype=np.float64)
            has_t = bool(np.any(np.abs(t_vec) > 1e-12))
            for part in item.parts:
                tm = _single_mesh_to_trimesh(part.mesh)
                if has_t:
                    tm = trimesh.Trimesh(
                        vertices=np.asarray(tm.vertices, dtype=np.float64) + t_vec,
                        faces=np.asarray(tm.faces, dtype=np.int64),
                        process=False,
                    )
                explicit_hex = (
                    part_colors_hex[flat_idx]
                    if part_colors_hex and flat_idx < len(part_colors_hex)
                    else None
                )
                flat_records.append(
                    (
                        grp_idx,
                        item.name,
                        part.name,
                        tm,
                        int(part.extruder),
                        explicit_hex or part.color_hex,
                        normalize_material_id(part.material_id) if part.material_id else None,
                    )
                )
                flat_idx += 1
        elif isinstance(item, ThreeMFPartSpec):
            tm = _single_mesh_to_trimesh(item.mesh)
            explicit_hex = (
                part_colors_hex[flat_idx]
                if part_colors_hex and flat_idx < len(part_colors_hex)
                else None
            )
            flat_records.append(
                (
                    grp_idx,
                    item.name,
                    item.name,
                    tm,
                    int(item.extruder),
                    explicit_hex or item.color_hex,
                    normalize_material_id(item.material_id) if item.material_id else None,
                )
            )
            flat_idx += 1
        else:
            tm = _single_mesh_to_trimesh(item)
            name = (
                str(part_names[flat_idx]).strip()
                if part_names
                and flat_idx < len(part_names)
                and str(part_names[flat_idx]).strip()
                else f"part_{flat_idx}"
            )
            slot = (
                int(part_slots[flat_idx])
                if part_slots and flat_idx < len(part_slots)
                else default_slot
            )
            if not is_valid_ams_slot(slot):
                raise ValueError(
                    f"AMS slot index must be in 1..16 or 254 (vt_tray), got {slot}"
                )
            explicit_hex = (
                part_colors_hex[flat_idx]
                if part_colors_hex and flat_idx < len(part_colors_hex)
                else None
            )
            flat_records.append((grp_idx, name, name, tm, slot, explicit_hex, None))
            flat_idx += 1

    repaired_records: list[tuple[int, str, str, trimesh.Trimesh, int, str | None, str | None]] = []
    all_watertight = True
    all_manifold = True
    repairs_applied: list[str] = []
    total_solids = 0

    for idx, record in enumerate(flat_records):
        grp_idx, grp_name, p_name, part_mesh, slot, explicit_hex, p_mat = record
        if part_slots and idx < len(part_slots) and part_slots[idx] != slot:
            raise ValueError(f"Part {p_name!r} has conflicting slots {slot}, {part_slots[idx]}")
        requested = part_materials[idx] if part_materials and idx < len(part_materials) else None
        if requested is None and p_mat is None and base_mat != MaterialId.PLA_BASIC:
            requested = base_mat
        p_mat = resolve_part_material(slot, cal, ams_overrides, requested, p_mat)
        repaired_tm, manifold, is_wt, is_mf, reps = build_manifold_with_repair(part_mesh)
        if manifold is not None:
            if reps:
                repaired_tm = manifold_to_trimesh(manifold)
            decomposed = manifold.decompose()
            total_solids += max(1, len(decomposed))
        else:
            total_solids += 1
        all_watertight = all_watertight and is_wt
        all_manifold = all_manifold and is_mf
        for r in reps:
            if r not in repairs_applied:
                repairs_applied.append(r)
        repaired_records.append((grp_idx, grp_name, p_name, repaired_tm, slot, explicit_hex, p_mat))

    # Compute uniform global shift across all bodies
    all_mins = np.vstack(
        [np.asarray(r[3].vertices, dtype=np.float64).min(axis=0) for r in repaired_records]
    )
    all_maxs = np.vstack(
        [np.asarray(r[3].vertices, dtype=np.float64).max(axis=0) for r in repaired_records]
    )
    gmin = all_mins.min(axis=0)
    gmax = all_maxs.max(axis=0)

    dx = -0.5 * float(gmin[0] + gmax[0]) if center_xy else 0.0
    dy = -0.5 * float(gmin[1] + gmax[1]) if center_xy else 0.0
    dz = -float(gmin[2]) if seat_on_bed else 0.0
    shift_vec = np.array([dx, dy, dz], dtype=np.float64)
    needs_shift = bool(np.any(np.abs(shift_vec) > 1e-9))

    shifted_parts: list[trimesh.Trimesh] = []
    resolved_names: list[str] = []
    resolved_slots: list[int] = []
    resolved_colors: list[str | None] = []
    grouped_specs: dict[int, tuple[str, list[ThreeMFPartSpec]]] = {}

    for grp_idx, grp_name, p_name, part_tm, slot, explicit_hex, p_mat in repaired_records:
        verts = np.asarray(part_tm.vertices, dtype=np.float64)
        if needs_shift:
            verts = verts + shift_vec
        shifted = trimesh.Trimesh(
            vertices=verts,
            faces=np.asarray(part_tm.faces, dtype=np.int64),
            process=False,
        )
        shifted_parts.append(shifted)
        resolved_names.append(p_name)
        resolved_slots.append(slot)
        color_hex = _resolve_color_for_slot(slot, cal, ams_overrides, explicit_hex)
        resolved_colors.append(color_hex)

        if grp_idx not in grouped_specs:
            grouped_specs[grp_idx] = (grp_name, [])
        grouped_specs[grp_idx][1].append(
            ThreeMFPartSpec(
                name=p_name,
                mesh=shifted,
                extruder=slot,
                color_hex=color_hex,
                material_id=p_mat,
            )
        )

    stl_path = out_path / IterationFiles.MODEL_STL
    threemf_path = out_path / IterationFiles.MODEL_3MF
    glb_path = out_path / IterationFiles.PREVIEW_GLB

    # 1. Binary STL (Z-up mm)
    combined_stl = (
        shifted_parts[0]
        if len(shifted_parts) == 1
        else trimesh.util.concatenate(shifted_parts)
    )
    stl_bytes = combined_stl.export(file_obj=None, file_type="stl")
    if isinstance(stl_bytes, str):
        stl_bytes = stl_bytes.encode("utf-8")
    atomic_write_bytes(stl_path, bytes(stl_bytes))

    # 2. Multi-body / composite OPC 3MF (Z-up mm) + Bambu Studio metadata
    if has_structured_specs or z_color_swaps or ams_overrides:
        obj_specs = [
            ThreeMFObjectSpec(name=g_name, parts=g_parts)
            for _, (g_name, g_parts) in sorted(grouped_specs.items())
        ]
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
        _write_multibody_3mf(
            threemf_path,
            shifted_parts,
            resolved_names,
            resolved_slots,
            cal,
            ams_overrides=ams_overrides,
            part_colors_hex=resolved_colors,
            print_sequence=print_sequence,
        )

    # 3. glTF 2.0 preview.glb (Y-up meters, creased normals, per-part / Z-band COLOR_0)
    glb_verts_list: list[np.ndarray] = []
    glb_norms_list: list[np.ndarray] = []
    glb_tris_list: list[np.ndarray] = []
    glb_colors_list: list[np.ndarray] = []
    z_band_rgba = _resolve_z_band_rgba_specs(z_color_swaps, cal, ams_overrides)
    use_colors = (
        len(shifted_parts) > 1
        or bool(z_band_rgba)
        or any(c is not None for c in resolved_colors)
    )
    v_off = 0

    for idx, part_tm in enumerate(shifted_parts):
        raw_verts = np.asarray(part_tm.vertices, dtype=np.float64)
        raw_tris = np.asarray(part_tm.faces, dtype=np.uint32)
        if crease_angle_deg is not None:
            verts, norms, tris = compute_creased_vertices_and_normals(
                raw_verts, raw_tris, crease_angle_deg=crease_angle_deg
            )
        else:
            verts = raw_verts
            tris = raw_tris
            norms = compute_vertex_normals_from_tris(verts, tris)

        if use_colors:
            c_hex = resolved_colors[idx]
            default_rgba = hex_to_rgba_float(c_hex) if c_hex else (0.85, 0.87, 0.90, 1.0)
            if z_band_rgba:
                verts, norms, tris, cols = apply_z_band_colors_to_mesh(
                    verts, norms, tris, z_band_rgba, default_rgba
                )
            else:
                cols = np.tile(np.asarray(default_rgba, dtype=np.float32), (len(verts), 1))
            glb_colors_list.append(cols)

        glb_verts_list.append(verts)
        glb_norms_list.append(norms)
        glb_tris_list.append(tris + np.uint32(v_off))
        v_off += len(verts)

    all_verts = np.vstack(glb_verts_list)
    all_norms = np.vstack(glb_norms_list)
    all_tris = np.vstack(glb_tris_list)
    all_colors = np.vstack(glb_colors_list) if use_colors and glb_colors_list else None

    glb_extras = normalize_glb(
        (all_verts, all_tris),
        glb_path,
        source_coords="cad_z_up_mm",
        normals_cad=all_norms,
        vertex_colors=all_colors,
        brep_faces=[],
        source_format=source_format,
        generator="3d-harness-mesh-glb-exporter",
    )

    # 4. Optional non_design.step passthrough (zero OCP import)
    nd_step_out: Path | None = None
    nd_step_sha: str | None = None
    if non_design_step_bytes is not None:
        if not non_design_step_bytes:
            raise ValueError("non_design_step_bytes must not be empty")
        nd_step_out = out_path / NON_DESIGN_STEP_FILENAME
        atomic_write_bytes(nd_step_out, non_design_step_bytes)
        nd_step_sha = sha256_file(nd_step_out)
    elif non_design_step_path is not None:
        src_step = Path(non_design_step_path)
        if not src_step.is_file():
            raise FileNotFoundError(f"non_design_step_path not found: {src_step}")
        nd_step_out = out_path / NON_DESIGN_STEP_FILENAME
        if src_step.resolve() != nd_step_out.resolve():
            atomic_write_bytes(nd_step_out, src_step.read_bytes())
        nd_step_sha = sha256_file(nd_step_out)

    bmin = all_verts.min(axis=0)
    bmax = all_verts.max(axis=0)
    bext = bmax - bmin

    return MeshExportResult(
        out_dir=out_path,
        stl_path=stl_path,
        threemf_path=threemf_path,
        glb_path=glb_path,
        stl_sha256=sha256_file(stl_path),
        threemf_sha256=sha256_file(threemf_path),
        glb_sha256=sha256_file(glb_path),
        bbox_mm=(float(bext[0]), float(bext[1]), float(bext[2])),
        solid_count=total_solids,
        triangle_count=len(all_tris),
        is_watertight=all_watertight,
        is_manifold=all_manifold,
        repairs_applied=repairs_applied,
        glb_extras=glb_extras,
        step_path=None,
        step_sha256=None,
        non_design_step_path=nd_step_out,
        non_design_step_sha256=nd_step_sha,
        export_xy_shift_mm=(float(dx), float(dy)),
    )


__all__ = [
    "NON_DESIGN_STEP_FILENAME",
    "IterationExportBundle",
    "MeshExportResult",
    "PlateSpec",
    "export_mesh_iteration_artifacts",
    "manifold_to_trimesh",
]
