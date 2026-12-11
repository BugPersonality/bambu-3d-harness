"""4-sheet diagnostic PNG Render Pack generator (``src/harness/render/render_pack.py``).

Composes four high-contrast 1600×1000 engineering diagnostic PNG sheets in
``iterations/vNNN/renders/`` for independent Tier 3 VLM review:
1. ``sheet1_iso.png`` — Multi-angle isometric hero views + part/material header
2. ``sheet2_ortho_dims.png`` — Top / Front / Right orthographic projections with
   pixel-calibrated Pillow mm dimension callouts and scale bar
3. ``sheet3_sections.png`` — X-mid & Y-mid planar cross-sections plus horizontal
   Z-slices with morphological wall-thickness diagnostics
4. ``sheet4_printability.png`` — Bed-aware overhang heatmap, build-plate footprint/
   CoM/cutter-zone map, and QA status badge + metrics panel

Dual backend:
- Primary (``playwright_studio``): headless Chromium WebGL via
  ``studio/scripts/capture_render_pack.mjs`` + Pillow engineering overlays.
- Fallback (``python_fallback``): pure-Python NumPy Z-buffer rasterizer
  (``harness.render.rasterizer``) + ``manifold3d``/``shapely`` cross-sections.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import manifold3d
import numpy as np
import trimesh
from PIL import Image
from pydantic import ValidationError
from shapely.geometry.base import BaseGeometry

from harness.cad_lib.profiles import (
    get_min_wall_mm,
    get_overhang_thresholds,
    load_calibration_profile,
    normalize_material_id,
)
from harness.config import (
    BED_FOOTPRINT_Z_MAX_MM,
    OVERHANG_PLA_SAFE_DEG,
    OVERHANG_PLA_WARN_MAX_DEG,
    WALL_TARGET_PLA_MM,
    IterationFiles,
    ProjectFiles,
    get_studio_html_path,
    resolve_repo_root,
)
from harness.contracts import (
    CalibrationProfile,
    GeometryQAReport,
    IterationParams,
    MaterialId,
    RenderPackManifest,
    RenderSheetArtifact,
)
from harness.guards._artifact_proofs import resolve_contained
from harness.guards.lock_guard import assert_path_unlocked
from harness.io_atomic import atomic_write_bytes, atomic_write_text, sha256_bytes, sha256_file
from harness.mesh.io import load_mesh_cad_mm
from harness.mesh.slicing import build_manifold_safe, iter_polygons, slice_plane_to_shapely
from harness.project import get_iteration_dir
from harness.render.panels import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_RED,
    BG_CANVAS,
    ColoredSectionLayer,
    draw_axes_triad,
    draw_dimension_callouts,
    draw_header,
    format_mm,
    normalize_zero,
    paste_panel,
    render_2d_section_panel,
    render_bed_footprint_panel,
    render_qa_metrics_panel,
    render_scale_and_specs_panel,
)
from harness.render.playwright_backend import (
    CAPTURE_SCRIPT_REL_PATH,
    STUDIO_FRONT_RIGHT_AZIMUTH_DEG,
    STUDIO_FRONT_RIGHT_ELEVATION_DEG,
    STUDIO_OVERHANG_AZIMUTH_DEG,
    STUDIO_OVERHANG_ELEVATION_DEG,
    try_playwright_captures,
)
from harness.render.rasterizer import (
    RasterViewResult,
    compute_camera_basis,
    extract_mesh_face_colors_rgb,
    rasterize_mesh_view,
)
from harness.validators.geometry_checks import resolve_wall_thresholds_mm

RENDER_SHEET_NAMES: Final[tuple[str, str, str, str]] = (
    IterationFiles.SHEET1_ISO,
    IterationFiles.SHEET2_ORTHO_DIMS,
    IterationFiles.SHEET3_SECTIONS,
    IterationFiles.SHEET4_PRINTABILITY,
)

SHEET5_TARGETED_SLICES: Final[str] = "sheet5_targeted_slices.png"
RENDER_MANIFEST_FILENAME: Final[str] = "render_manifest.json"
_MAX_EXTRA_SLICES: Final[int] = 16

_SHEET_HEADER_H: Final[int] = 72
_SHEET_PAD: Final[int] = 16


@dataclass(frozen=True)
class ExtraSliceSpec:
    """Validated targeted cross-section plane specification for Sheet 5."""

    axis: Literal["x", "y", "z"]
    pos_mm: float
    label: str = ""


def _normalize_extra_slices(
    extra_slices: Sequence[Mapping[str, Any]] | None,
) -> list[ExtraSliceSpec]:
    """Validate and normalize optional targeted cross-section definitions."""
    if not extra_slices:
        return []
    if len(extra_slices) > _MAX_EXTRA_SLICES:
        raise ValueError(
            f"extra_slices supports at most {_MAX_EXTRA_SLICES} slices, got {len(extra_slices)}"
        )
    normalized: list[ExtraSliceSpec] = []
    for idx, item in enumerate(extra_slices):
        if not isinstance(item, Mapping):
            raise ValueError(f"extra_slices[{idx}] must be a mapping with axis and pos_mm")
        raw_axis = str(item.get("axis", "")).strip().lower()
        if raw_axis not in {"x", "y", "z"}:
            raise ValueError(
                f"extra_slices[{idx}].axis must be 'x', 'y', or 'z'; got {item.get('axis')!r}"
            )
        raw_pos = item.get("pos_mm")
        if isinstance(raw_pos, bool) or not isinstance(raw_pos, (int, float)):
            raise ValueError(
                f"extra_slices[{idx}].pos_mm must be a finite number; got {raw_pos!r}"
            )
        pos_mm = float(raw_pos)
        if not math.isfinite(pos_mm):
            raise ValueError(
                f"extra_slices[{idx}].pos_mm must be finite; got {raw_pos!r}"
            )
        pos_mm = normalize_zero(pos_mm)
        label = str(item.get("label", "") or "").strip()
        axis_lit: Literal["x", "y", "z"] = (
            "x" if raw_axis == "x" else ("y" if raw_axis == "y" else "z")
        )
        normalized.append(ExtraSliceSpec(axis=axis_lit, pos_mm=pos_mm, label=label))
    return normalized


@dataclass(frozen=True)
class _ColorBodySource:
    """Single color-grouped sub-mesh & manifold for multi-color Sheet 3 / Sheet 5 slicing."""

    rgb: tuple[int, int, int]
    label: str
    mesh: trimesh.Trimesh
    manifold: manifold3d.Manifold | None


@dataclass(frozen=True)
class _SheetContext:
    mesh: trimesh.Trimesh
    verts: np.ndarray
    tris: np.ndarray
    face_colors_rgb: np.ndarray | None
    bmin: np.ndarray
    bmax: np.ndarray
    ext: np.ndarray
    z_min_mm: float
    vol_cm3: float
    material: str
    profile: CalibrationProfile
    qa_report: GeometryQAReport | None
    safe_deg: float
    warn_deg: float
    wall_target_mm: float
    wall_hard_fail_mm: float
    wall_warn_mm: float
    width: int
    height: int
    header_h: int
    inner_w: int
    inner_h: int
    boxes: tuple[tuple[int, int, int, int], ...]
    meta_sub: str
    pw_captures: dict[str, Image.Image] | None
    color_bodies: tuple[_ColorBodySource, ...] = ()
    color_legend: tuple[tuple[tuple[int, int, int], str], ...] = ()


_VIEW_ASSET_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _hex_to_rgb_tuple(hex_color: str) -> tuple[int, int, int] | None:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 8:
        cleaned = cleaned[:6]
    if len(cleaned) != 6:
        return None
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return None


def _extract_glb_color0_face_colors_rgb(
    model_file: Path, expected_tris: int
) -> np.ndarray | None:
    """Directly read glTF 2.0 ``COLOR_0`` vertex colors from a GLB binary chunk.

    Handles the case where ``trimesh`` loads a primitive containing both ``material``
    and ``COLOR_0`` into ``TextureVisuals`` and drops ``vertex_colors``.
    """
    if model_file.suffix.lower() != ".glb":
        return None
    try:
        raw = model_file.read_bytes()
    except OSError:
        return None
    if len(raw) < 28 or raw[:4] != b"glTF":
        return None

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A or 20 + json_len > len(raw):
        return None
    try:
        doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None

    bin_off = 20 + json_len
    if bin_off + 8 > len(raw):
        return None
    bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
    if bin_type != 0x004E4942 or bin_off + 8 + bin_len > len(raw):
        return None
    bin_buf = raw[bin_off + 8 : bin_off + 8 + bin_len]

    accessors = doc.get("accessors", [])
    views = doc.get("bufferViews", [])
    comp_dtypes: dict[int, tuple[np.dtype[Any], float]] = {
        5121: (np.dtype("<u1"), 1.0),
        5123: (np.dtype("<u2"), 255.0 / 65535.0),
        5125: (np.dtype("<u4"), 1.0),
        5126: (np.dtype("<f4"), 255.0),
    }
    type_counts = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}

    def _read_accessor(acc_idx: int) -> tuple[np.ndarray, int] | None:
        if not (0 <= acc_idx < len(accessors)):
            return None
        acc = accessors[acc_idx]
        bv_idx = acc.get("bufferView")
        if bv_idx is None or not (0 <= bv_idx < len(views)):
            return None
        bv = views[bv_idx]
        comp_type = int(acc.get("componentType", 0))
        acc_type = str(acc.get("type", ""))
        if comp_type not in comp_dtypes or acc_type not in type_counts:
            return None
        dtype, _scale = comp_dtypes[comp_type]
        n_comp = type_counts[acc_type]
        count = int(acc.get("count", 0))
        if count <= 0:
            return None
        byte_off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride") or (dtype.itemsize * n_comp))
        if stride == dtype.itemsize * n_comp:
            n_bytes = count * stride
            if byte_off + n_bytes > len(bin_buf):
                return None
            arr = np.frombuffer(bin_buf, dtype=dtype, count=count * n_comp, offset=byte_off)
            return (arr.reshape(count, n_comp) if n_comp > 1 else arr), comp_type
        return None

    face_chunks: list[np.ndarray] = []
    for mesh_obj in doc.get("meshes", []):
        for prim in mesh_obj.get("primitives", []):
            attrs = prim.get("attributes", {})
            c_idx = attrs.get("COLOR_0")
            if c_idx is None:
                return None
            c_read = _read_accessor(int(c_idx))
            if c_read is None:
                return None
            vc_raw, c_type = c_read
            if vc_raw.ndim != 2 or vc_raw.shape[1] < 3:
                return None
            vc_f = vc_raw[:, :3].astype(np.float32)
            if c_type == 5126:
                if float(vc_f.max()) <= 1.0 + 1e-4:
                    vc_f = vc_f * 255.0
            elif c_type == 5123:
                vc_f = vc_f * (255.0 / 65535.0)

            idx_acc = prim.get("indices")
            if idx_acc is not None:
                i_read = _read_accessor(int(idx_acc))
                if i_read is None:
                    return None
                indices_arr = i_read[0].astype(np.int64).ravel()
                if len(indices_arr) % 3 != 0:
                    return None
                tri_idx = indices_arr.reshape(-1, 3)
            else:
                if len(vc_f) % 3 != 0:
                    return None
                tri_idx = np.arange(len(vc_f), dtype=np.int64).reshape(-1, 3)

            if int(tri_idx.max()) >= len(vc_f):
                return None
            # Assign each triangle its majority/median vertex color cleanly (preserves crisp bands)
            tri_c = vc_f[tri_idx]  # (T, 3, 3)
            face_rgb = np.median(tri_c, axis=1)
            face_chunks.append(np.clip(np.round(face_rgb), 0, 255).astype(np.uint8))

    if not face_chunks:
        return None
    combined = np.vstack(face_chunks)
    if len(combined) != expected_tris:
        return None
    sample = combined[:: max(1, len(combined) // 4096)]
    if len(np.unique(sample, axis=0)) < 2 and len(np.unique(combined, axis=0)) < 2:
        return None
    return combined


def _extract_glb_face_colors_rgb(model_file: Path, expected_tris: int) -> np.ndarray | None:
    """Extract per-face ``(F, 3) uint8`` RGB colors from a multi-color GLB/GLTF file."""
    direct_color0 = _extract_glb_color0_face_colors_rgb(model_file, expected_tris)
    if direct_color0 is not None:
        return direct_color0
    try:
        loaded = trimesh.load(str(model_file), process=False)
    except Exception:
        return None

    geoms: list[trimesh.Trimesh] = []
    if isinstance(loaded, trimesh.Scene):
        for node_name in loaded.graph.nodes_geometry:
            _tf, geom_name = loaded.graph[node_name]
            g = loaded.geometry.get(geom_name)
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0:
                geoms.append(g)
        if not geoms:
            for g in loaded.geometry.values():
                if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0:
                    geoms.append(g)
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
        geoms.append(loaded)

    if not geoms:
        return None

    face_chunks: list[np.ndarray] = []
    for g in geoms:
        n_f = len(g.faces)
        vis = getattr(g, "visual", None)
        chunk: np.ndarray | None = None
        if vis is not None:
            kind = getattr(vis, "kind", None)
            if kind == "face" and getattr(vis, "face_colors", None) is not None:
                arr = np.asarray(vis.face_colors, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[0] == n_f and arr.shape[1] >= 3:
                    chunk = arr[:, :3]
            elif kind == "vertex" and getattr(vis, "vertex_colors", None) is not None:
                arr = np.asarray(vis.vertex_colors, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[0] == len(g.vertices) and arr.shape[1] >= 3:
                    faces_arr = np.asarray(g.faces, dtype=np.int64)
                    chunk = arr[faces_arr, :3].mean(axis=1)
            if chunk is None:
                mat = getattr(vis, "material", None)
                base_col = getattr(mat, "baseColorFactor", None) if mat is not None else None
                if base_col is None and mat is not None:
                    base_col = getattr(mat, "main_color", None)
                if base_col is not None:
                    c_arr = np.asarray(base_col, dtype=np.float32).ravel()
                    if len(c_arr) >= 3 and np.all(np.isfinite(c_arr[:3])):
                        rgb_val = (
                            c_arr[:3] * 255.0
                            if float(c_arr[:3].max()) <= 1.0 + 1e-4
                            else c_arr[:3]
                        )
                        chunk = np.tile(rgb_val[None, :], (n_f, 1))
        if chunk is None:
            chunk = np.tile(np.array([[220.0, 224.0, 232.0]], dtype=np.float32), (n_f, 1))
        if float(chunk.max()) <= 1.0 + 1e-4:
            chunk = chunk * 255.0
        face_chunks.append(np.clip(np.round(chunk), 0, 255).astype(np.uint8))

    combined = np.vstack(face_chunks)
    if len(combined) != expected_tris:
        return None
    sample = combined[:: max(1, len(combined) // 4096)]
    if len(np.unique(sample, axis=0)) < 2 and len(np.unique(combined, axis=0)) < 2:
        return None
    return combined


def _extract_3mf_face_colors_rgb(
    model_file: Path,
    expected_tris: int,
    profile: CalibrationProfile,
) -> np.ndarray | None:
    """Extract per-face ``(F, 3) uint8`` RGB colors from a multi-slot/multi-color Bambu 3MF."""
    slot_rgb: dict[int, tuple[int, int, int]] = {}
    for slot_cfg in profile.ams_slots:
        rgb = _hex_to_rgb_tuple(slot_cfg.color_hex)
        if rgb is not None:
            slot_rgb[int(slot_cfg.slot)] = rgb
    default_palette: dict[int, tuple[int, int, int]] = {
        1: (244, 208, 63),
        2: (242, 244, 248),
        3: (220, 38, 38),
        4: (38, 44, 54),
    }

    try:
        with zipfile.ZipFile(model_file, "r") as zf:
            names = set(zf.namelist())
            # 1. Read optional Metadata/model_settings.config extruder bindings
            part_extruder: dict[str, int] = {}
            if "Metadata/model_settings.config" in names:
                try:
                    ms_root = ET.fromstring(zf.read("Metadata/model_settings.config"))
                    for obj_el in ms_root.findall(".//object"):
                        obj_id = obj_el.attrib.get("id", "")
                        obj_ext: int | None = None
                        for md in obj_el.findall("./metadata"):
                            if md.attrib.get("key") == "extruder":
                                with contextlib.suppress(ValueError):
                                    obj_ext = int(md.attrib.get("value", "1"))
                        if obj_id and obj_ext is not None:
                            part_extruder[obj_id] = obj_ext
                        for part_el in obj_el.findall("./part"):
                            pid = part_el.attrib.get("id", "")
                            p_ext = obj_ext
                            for md in part_el.findall("./metadata"):
                                if md.attrib.get("key") == "extruder":
                                    with contextlib.suppress(ValueError):
                                        p_ext = int(md.attrib.get("value", "1"))
                            if pid and p_ext is not None:
                                part_extruder[pid] = p_ext
                except ET.ParseError:
                    pass

            # 2. Read optional project_settings.config filament_colour list
            if "Metadata/project_settings.config" in names:
                try:
                    ps = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
                    f_cols = ps.get("filament_colour")
                    if isinstance(f_cols, list):
                        for idx, raw_hex in enumerate(f_cols, start=1):
                            if isinstance(raw_hex, str):
                                rgb = _hex_to_rgb_tuple(raw_hex)
                                if rgb is not None:
                                    slot_rgb[idx] = rgb
                except (ValueError, UnicodeDecodeError):
                    pass

            model_xml_names = [
                n for n in sorted(names) if n.endswith(".model") and n.startswith("3D/")
            ]
            if not model_xml_names:
                return None

            color_groups: dict[str, list[tuple[int, int, int]]] = {}
            obj_tris_and_colors: dict[str, np.ndarray] = {}
            obj_components: dict[str, list[str]] = {}
            build_item_ids: list[str] = []

            for xml_name in model_xml_names:
                try:
                    root = ET.fromstring(zf.read(xml_name))
                except ET.ParseError:
                    continue
                for el in root.iter():
                    tag = el.tag.rsplit("}", 1)[-1]
                    if tag == "colorgroup":
                        gid = el.attrib.get("id", "")
                        cols: list[tuple[int, int, int]] = []
                        for cel in el:
                            if cel.tag.rsplit("}", 1)[-1] == "color":
                                rgb = _hex_to_rgb_tuple(cel.attrib.get("color", ""))
                                cols.append(rgb or (220, 224, 232))
                        if gid and cols:
                            color_groups[gid] = cols
                    elif tag == "basematerials":
                        gid = el.attrib.get("id", "")
                        cols = []
                        for bel in el:
                            if bel.tag.rsplit("}", 1)[-1] == "base":
                                rgb = _hex_to_rgb_tuple(bel.attrib.get("displaycolor", ""))
                                cols.append(rgb or (220, 224, 232))
                        if gid and cols:
                            color_groups[gid] = cols

                for obj_el in root.iter():
                    if obj_el.tag.rsplit("}", 1)[-1] != "object":
                        continue
                    oid = obj_el.attrib.get("id", "")
                    obj_pid = obj_el.attrib.get("pid", "")
                    obj_pindex = obj_el.attrib.get("pindex")
                    comps_el = next(
                        (c for c in obj_el if c.tag.rsplit("}", 1)[-1] == "components"), None
                    )
                    if comps_el is not None:
                        child_ids = [
                            comp.attrib.get("objectid", "")
                            for comp in comps_el
                            if comp.tag.rsplit("}", 1)[-1] == "component"
                            and comp.attrib.get("objectid")
                        ]
                        if oid and child_ids:
                            obj_components[oid] = child_ids
                        continue

                    mesh_el = next((c for c in obj_el if c.tag.rsplit("}", 1)[-1] == "mesh"), None)
                    if mesh_el is None:
                        continue
                    tris_el = next(
                        (c for c in mesh_el if c.tag.rsplit("}", 1)[-1] == "triangles"), None
                    )
                    if tris_el is None:
                        continue
                    tri_els = [t for t in tris_el if t.tag.rsplit("}", 1)[-1] == "triangle"]
                    if not tri_els:
                        continue

                    default_col = (232, 236, 242)
                    if oid in part_extruder:
                        ext_idx = part_extruder[oid]
                        default_col = slot_rgb.get(
                            ext_idx, default_palette.get(ext_idx, default_col)
                        )
                    elif obj_pid in color_groups and obj_pindex is not None:
                        try:
                            p_i = int(obj_pindex)
                            if 0 <= p_i < len(color_groups[obj_pid]):
                                default_col = color_groups[obj_pid][p_i]
                        except ValueError:
                            pass

                    rows = np.tile(np.array(default_col, dtype=np.uint8), (len(tri_els), 1))
                    for idx_t, t_el in enumerate(tri_els):
                        t_pid = t_el.attrib.get("pid", obj_pid)
                        t_p1 = t_el.attrib.get("p1")
                        if t_pid in color_groups and t_p1 is not None:
                            try:
                                ci = int(t_p1)
                                if 0 <= ci < len(color_groups[t_pid]):
                                    rows[idx_t] = color_groups[t_pid][ci]
                            except ValueError:
                                pass
                    if oid:
                        obj_tris_and_colors[oid] = rows

                if xml_name == "3D/3dmodel.model":
                    for b_el in root.iter():
                        if b_el.tag.rsplit("}", 1)[-1] == "item":
                            oid = b_el.attrib.get("objectid", "")
                            if oid:
                                build_item_ids.append(oid)

            chunks: list[np.ndarray] = []

            def _collect(oid: str, depth: int = 0) -> None:
                if depth > 32:
                    return
                if oid in obj_tris_and_colors:
                    chunks.append(obj_tris_and_colors[oid])
                elif oid in obj_components:
                    for cid in obj_components[oid]:
                        _collect(cid, depth + 1)

            if build_item_ids:
                for oid in build_item_ids:
                    _collect(oid)
            else:
                for oid in obj_tris_and_colors:
                    chunks.append(obj_tris_and_colors[oid])

            if not chunks:
                return None
            combined = np.vstack(chunks)
            if len(combined) != expected_tris:
                return None
            sample = combined[:: max(1, len(combined) // 4096)]
            if len(np.unique(sample, axis=0)) < 2 and len(np.unique(combined, axis=0)) < 2:
                return None
            return combined
    except (OSError, zipfile.BadZipFile, ValueError):
        return None


def _extract_model_face_colors_rgb(
    model_file: Path,
    mesh: trimesh.Trimesh,
    profile: CalibrationProfile,
) -> np.ndarray | None:
    """Extract per-face ``(F, 3) uint8`` RGB colors for multi-color AMS meshes."""
    direct = extract_mesh_face_colors_rgb(mesh)
    if direct is not None:
        return direct
    n_tris = len(mesh.faces)
    suffix = model_file.suffix.lower()
    if suffix in {".glb", ".gltf"}:
        return _extract_glb_face_colors_rgb(model_file, n_tris)
    if suffix == ".3mf":
        from_3mf = _extract_3mf_face_colors_rgb(model_file, n_tris, profile)
        if from_3mf is not None:
            return from_3mf
        sibling_glb = model_file.parent / IterationFiles.PREVIEW_GLB
        if sibling_glb.is_file():
            return _extract_glb_face_colors_rgb(sibling_glb, n_tris)
    return None


def _extract_3mf_color_labels(
    model_file: Path,
    profile: CalibrationProfile,
) -> dict[tuple[int, int, int], str]:
    """Map filament/body RGB colors from a Bambu 3MF to compact legend labels."""
    slot_rgb: dict[int, tuple[int, int, int]] = {}
    slot_names: dict[int, str] = {}
    for slot_cfg in profile.ams_slots:
        rgb = _hex_to_rgb_tuple(slot_cfg.color_hex)
        if rgb is not None:
            slot_rgb[int(slot_cfg.slot)] = rgb
            name_hint = (slot_cfg.color_name or "").strip()
            slot_names[int(slot_cfg.slot)] = (
                f"S{slot_cfg.slot} {name_hint}" if name_hint else f"Slot {slot_cfg.slot}"
            )

    if model_file.suffix.lower() != ".3mf" or not model_file.is_file():
        return {rgb: slot_names[s] for s, rgb in slot_rgb.items() if s in slot_names}

    slot_part_names: dict[int, list[str]] = {}
    try:
        with zipfile.ZipFile(model_file, "r") as zf:
            names = set(zf.namelist())
            if "Metadata/project_settings.config" in names:
                with contextlib.suppress(ValueError, UnicodeDecodeError):
                    ps = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
                    f_cols = ps.get("filament_colour")
                    if isinstance(f_cols, list):
                        for idx, raw_hex in enumerate(f_cols, start=1):
                            if isinstance(raw_hex, str):
                                rgb = _hex_to_rgb_tuple(raw_hex)
                                if rgb is not None:
                                    slot_rgb[idx] = rgb
                                    slot_names.setdefault(idx, f"Slot {idx}")
            if "Metadata/harness_ams_overrides.json" in names:
                with contextlib.suppress(ValueError, UnicodeDecodeError):
                    ov = json.loads(
                        zf.read("Metadata/harness_ams_overrides.json").decode("utf-8")
                    )
                    slots_map = ov.get("slots", ov) if isinstance(ov, dict) else {}
                    if isinstance(slots_map, dict):
                        for raw_k, raw_v in slots_map.items():
                            if not isinstance(raw_v, dict):
                                continue
                            with contextlib.suppress(ValueError):
                                s_idx = int(raw_k)
                                c_hex = raw_v.get("color_hex")
                                if isinstance(c_hex, str):
                                    rgb = _hex_to_rgb_tuple(c_hex)
                                    if rgb is not None:
                                        slot_rgb[s_idx] = rgb
                                c_name = str(raw_v.get("color_name") or "").strip()
                                if c_name:
                                    slot_names[s_idx] = f"S{s_idx} {c_name}"
            if "Metadata/model_settings.config" in names:
                with contextlib.suppress(ET.ParseError):
                    ms_root = ET.fromstring(zf.read("Metadata/model_settings.config"))
                    for obj_el in ms_root.findall(".//object"):
                        obj_name = ""
                        obj_ext: int | None = None
                        for md in obj_el.findall("./metadata"):
                            k = md.attrib.get("key")
                            if k == "name":
                                obj_name = (md.attrib.get("value") or "").strip()
                            elif k == "extruder":
                                with contextlib.suppress(ValueError):
                                    obj_ext = int(md.attrib.get("value", "1"))
                        parts = obj_el.findall("./part")
                        if not parts and obj_ext is not None and obj_name:
                            slot_part_names.setdefault(obj_ext, []).append(obj_name)
                        for part_el in parts:
                            p_name = obj_name
                            p_ext = obj_ext
                            for md in part_el.findall("./metadata"):
                                k = md.attrib.get("key")
                                if k == "name":
                                    p_name = (md.attrib.get("value") or "").strip() or p_name
                                elif k == "extruder":
                                    with contextlib.suppress(ValueError):
                                        p_ext = int(md.attrib.get("value", "1"))
                            if p_ext is not None and p_name:
                                slot_part_names.setdefault(p_ext, []).append(p_name)
    except (OSError, zipfile.BadZipFile):
        pass

    rgb_labels: dict[tuple[int, int, int], str] = {}
    for slot_idx in sorted(slot_rgb):
        rgb = slot_rgb[slot_idx]
        p_names = list(dict.fromkeys(slot_part_names.get(slot_idx, [])))
        if len(p_names) == 1:
            lbl = f"S{slot_idx} {p_names[0]}"
        else:
            lbl = slot_names.get(slot_idx, f"Slot {slot_idx}")
        rgb_labels.setdefault(rgb, lbl)
    return rgb_labels


def _build_color_body_sources(
    model_file: Path,
    verts: np.ndarray,
    tris: np.ndarray,
    face_colors_rgb: np.ndarray | None,
    profile: CalibrationProfile,
) -> tuple[tuple[_ColorBodySource, ...], tuple[tuple[tuple[int, int, int], str], ...]]:
    """Group multi-color mesh faces into per-color sub-meshes & manifolds (calling thread)."""
    if face_colors_rgb is None or len(face_colors_rgb) != len(tris) or len(tris) == 0:
        return (), ()

    fc = np.asarray(face_colors_rgb, dtype=np.uint8)
    uniq_colors, first_idx, _counts = np.unique(
        fc, axis=0, return_index=True, return_counts=True
    )
    if len(uniq_colors) < 2:
        return (), ()

    if len(uniq_colors) > 12:
        fc_q = (fc // 32) * 32 + 16
        uniq_q, first_q, counts_q = np.unique(
            fc_q, axis=0, return_index=True, return_counts=True
        )
        top_order = np.argsort(-counts_q)[:8]
        keep_order = top_order[np.argsort(first_q[top_order])]
        palette = [(int(uniq_q[i][0]), int(uniq_q[i][1]), int(uniq_q[i][2])) for i in keep_order]
        fc_match = fc_q
    else:
        order = np.argsort(first_idx)
        palette = [
            (int(uniq_colors[i][0]), int(uniq_colors[i][1]), int(uniq_colors[i][2]))
            for i in order
        ]
        fc_match = fc

    label_hints = _extract_3mf_color_labels(model_file, profile)

    def _label_for_rgb(rgb: tuple[int, int, int], idx_1based: int) -> str:
        if rgb in label_hints:
            return label_hints[rgb]
        best_lbl: str | None = None
        best_dist = 18.0
        for h_rgb, h_lbl in label_hints.items():
            d = math.sqrt(
                (rgb[0] - h_rgb[0]) ** 2
                + (rgb[1] - h_rgb[1]) ** 2
                + (rgb[2] - h_rgb[2]) ** 2
            )
            if d < best_dist:
                best_dist = d
                best_lbl = h_lbl
        if best_lbl is not None:
            return best_lbl
        return f"C{idx_1based} #{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"

    sources: list[_ColorBodySource] = []
    legend: list[tuple[tuple[int, int, int], str]] = []
    for idx_c, rgb in enumerate(palette, start=1):
        col_arr = np.array(rgb, dtype=np.uint8)
        mask = np.all(fc_match == col_arr, axis=1)
        sub_tris = tris[mask]
        if len(sub_tris) == 0:
            continue
        used_v, inv = np.unique(sub_tris.reshape(-1), return_inverse=True)
        sub_tm = trimesh.Trimesh(
            vertices=verts[used_v],
            faces=inv.reshape(-1, 3),
            process=False,
        )
        sub_mf = build_manifold_safe(sub_tm)
        lbl = _label_for_rgb(rgb, idx_c)
        sources.append(_ColorBodySource(rgb=rgb, label=lbl, mesh=sub_tm, manifold=sub_mf))
        legend.append((rgb, lbl))

    if len(sources) < 2:
        return (), ()
    return tuple(sources), tuple(legend)


def _slice_multicolor_plane(
    mesh: trimesh.Trimesh,
    unified_geom: BaseGeometry,
    color_bodies: Sequence[_ColorBodySource],
    *,
    axis: Literal["x", "y", "z"],
    value: float,
    face_colors_rgb: np.ndarray | None,
) -> tuple[ColoredSectionLayer, ...]:
    """Slice multi-color bodies along ``axis=value`` with open-shell painted fallback."""
    if not color_bodies:
        return ()

    layers: list[ColoredSectionLayer] = []
    for body in color_bodies:
        g = slice_plane_to_shapely(body.mesh, body.manifold, axis=axis, value=value)
        if not g.is_empty:
            layers.append(ColoredSectionLayer(geom=g, rgb=body.rgb, label=body.label))
    if layers:
        return tuple(layers)

    if unified_geom.is_empty or face_colors_rgb is None or len(face_colors_rgb) != len(mesh.faces):
        return ()

    from shapely.geometry import box as shapely_box
    from shapely.ops import unary_union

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
        segments, face_ids = trimesh.intersections.mesh_plane(
            mesh,
            plane_normal=normal,
            plane_origin=origin,
            return_faces=True,
        )
    except Exception:
        return ()
    if segments is None or len(segments) == 0:
        return ()

    palette_arr = np.array([b.rgb for b in color_bodies], dtype=np.int32)
    seg_mids_2d = 0.5 * (segments[:, 0, [idx_h, idx_v]] + segments[:, 1, [idx_h, idx_v]])
    seg_cols = face_colors_rgb[np.asarray(face_ids, dtype=np.int64)].astype(np.int32)
    diffs = seg_cols[:, None, :] - palette_arr[None, :, :]
    seg_body_idx = np.argmin(np.sum(diffs * diffs, axis=2), axis=1)

    per_body_polys: dict[int, list[BaseGeometry]] = {}
    for poly in iter_polygons(unified_geom):
        px0, py0, px1, py1 = poly.bounds
        in_bb = (
            (seg_mids_2d[:, 0] >= px0 - 0.5)
            & (seg_mids_2d[:, 0] <= px1 + 0.5)
            & (seg_mids_2d[:, 1] >= py0 - 0.5)
            & (seg_mids_2d[:, 1] <= py1 + 0.5)
        )
        sub_idx = np.flatnonzero(in_bb)
        if len(sub_idx) == 0:
            sub_idx = np.arange(len(seg_mids_2d))
        present = np.unique(seg_body_idx[sub_idx])
        if len(present) == 1:
            per_body_polys.setdefault(int(present[0]), []).append(poly)
            continue

        means_u = [
            float(np.mean(seg_mids_2d[sub_idx[seg_body_idx[sub_idx] == b], 0])) for b in present
        ]
        means_v = [
            float(np.mean(seg_mids_2d[sub_idx[seg_body_idx[sub_idx] == b], 1])) for b in present
        ]
        split_v = (max(means_v) - min(means_v)) >= (max(means_u) - min(means_u))
        ordered = sorted(
            zip(present, means_v if split_v else means_u, strict=True),
            key=lambda item: item[1],
        )
        mids = [0.5 * (ordered[i][1] + ordered[i + 1][1]) for i in range(len(ordered) - 1)]
        lo_all = (py0 - 1.0) if split_v else (px0 - 1.0)
        hi_all = (py1 + 1.0) if split_v else (px1 + 1.0)
        cuts = [lo_all, *mids, hi_all]
        for k, (b_idx, _) in enumerate(ordered):
            c0, c1 = cuts[k], cuts[k + 1]
            strip = (
                shapely_box(px0 - 1.0, c0, px1 + 1.0, c1)
                if split_v
                else shapely_box(c0, py0 - 1.0, c1, py1 + 1.0)
            )
            clipped = poly.intersection(strip)
            if not clipped.is_empty:
                per_body_polys.setdefault(int(b_idx), []).append(clipped)

    fallback_layers: list[ColoredSectionLayer] = []
    for b_idx, body in enumerate(color_bodies):
        geoms_b = per_body_polys.get(b_idx)
        if not geoms_b:
            continue
        merged = geoms_b[0] if len(geoms_b) == 1 else unary_union(geoms_b)
        if not merged.is_empty:
            fallback_layers.append(
                ColoredSectionLayer(geom=merged, rgb=body.rgb, label=body.label)
            )
    return tuple(fallback_layers)


def _resolve_view_asset_target(
    iter_dir: Path,
    view_asset: str,
) -> tuple[Path, Path, str | None]:
    """Resolve an optional ``view_asset`` (``'assembly'`` or ``'plates/<name>'``).

    Returns ``(model_file, renders_out_dir, optional_glb_rel_path_from_iter)``.
    Raises ``ValueError`` on traversal/invalid names and ``FileNotFoundError`` if absent.
    """
    raw = view_asset.strip().replace("\\", "/")
    if not raw or "\x00" in raw or raw.startswith("/") or ".." in raw.split("/"):
        raise ValueError(f"Invalid view_asset {view_asset!r}")
    parts = [p for p in raw.split("/") if p]
    if any(p.startswith(".") for p in parts):
        raise ValueError(f"Hidden path segment not allowed in view_asset {view_asset!r}")

    renders_root = iter_dir / IterationFiles.RENDERS_DIR

    # 1. Assembly view
    if raw.lower() == "assembly":
        for name in ("assembly.glb", "assembly.3mf", "assembly.stl"):
            cand = resolve_contained(iter_dir, name)
            if cand is not None and cand.is_file():
                glb_cand = resolve_contained(iter_dir, "assembly.glb")
                glb_rel = "assembly.glb" if (glb_cand is not None and glb_cand.is_file()) else None
                return cand, renders_root / "assembly", glb_rel
        raise FileNotFoundError(
            f"view_asset='assembly' requested, but no assembly.glb/.3mf/.stl found in {iter_dir}"
        )

    # 2. Plate view: "plates/<name>", "plate:<name>", or bare "<name>" inside plates/
    plate_name: str | None = None
    if raw.lower().startswith("plate:"):
        plate_name = raw.split(":", 1)[1].strip()
    elif len(parts) == 2 and parts[0].lower() == "plates":
        plate_name = parts[1]
    elif len(parts) == 1 and (iter_dir / "plates" / parts[0]).is_dir():
        plate_name = parts[0]

    if plate_name is not None:
        if not _VIEW_ASSET_NAME_RE.fullmatch(plate_name):
            raise ValueError(f"Invalid plate name {plate_name!r} in view_asset {view_asset!r}")
        plates_root = iter_dir / "plates"
        plate_dir = resolve_contained(plates_root, plate_name)
        if plate_dir is None or not plate_dir.is_dir():
            raise FileNotFoundError(
                f"Plate directory 'plates/{plate_name}' not found in {iter_dir}"
            )
        for name in (
            IterationFiles.MODEL_3MF,
            IterationFiles.MODEL_STL,
            IterationFiles.PREVIEW_GLB,
        ):
            cand = resolve_contained(plate_dir, name)
            if cand is not None and cand.is_file():
                glb_cand = resolve_contained(plate_dir, IterationFiles.PREVIEW_GLB)
                glb_rel = (
                    f"plates/{plate_name}/{IterationFiles.PREVIEW_GLB}"
                    if (glb_cand is not None and glb_cand.is_file())
                    else None
                )
                return cand, renders_root / "plates" / plate_name, glb_rel
        raise FileNotFoundError(
            f"No renderable mesh (.3mf, .stl, preview.glb) found in plates/{plate_name}"
        )

    # 3. Direct relative asset path in iter_dir (e.g. "assembly.glb", "plates/plate_a/preview.glb")
    direct = resolve_contained(iter_dir, raw)
    if (
        direct is not None
        and direct.is_file()
        and direct.suffix.lower() in {".glb", ".3mf", ".stl"}
    ):
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.rsplit(".", 1)[0]).strip("_") or "asset"
        glb_rel = raw if direct.suffix.lower() == ".glb" else None
        return direct, renders_root / slug, glb_rel

    raise FileNotFoundError(
        f"view_asset {view_asset!r} not found in {iter_dir} "
        "(expected 'assembly', 'plates/<name>', or a valid .glb/.3mf/.stl path)"
    )


def _resolve_iteration_model(iter_dir: Path, explicit: Path | str | None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Model file not found: {p}")
        return p
    for name in (IterationFiles.MODEL_3MF, IterationFiles.MODEL_STL, IterationFiles.PREVIEW_GLB):
        cand = iter_dir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No renderable mesh (.3mf, .stl, or preview.glb) found in {iter_dir}"
    )


def _load_optional_qa(iter_dir: Path) -> GeometryQAReport | None:
    qa_path = iter_dir / IterationFiles.QA_GEOMETRY
    if not qa_path.is_file():
        return None
    try:
        return GeometryQAReport.model_validate_json(qa_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None


def _load_optional_material(iter_dir: Path) -> str:
    params_path = iter_dir / IterationFiles.PARAMS_JSON
    if params_path.is_file():
        try:
            params = IterationParams.model_validate_json(params_path.read_text(encoding="utf-8"))
            return normalize_material_id(params.material)
        except (OSError, ValidationError, ValueError):
            pass
    return str(MaterialId.PLA_BASIC)


def _encode_sheet_png(img: Image.Image) -> tuple[int, int, bytes, str]:
    """Encode a PIL sheet image into PNG bytes and compute its SHA-256 digest."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    return img.width, img.height, png_bytes, sha256_bytes(png_bytes)


def _save_sheet(img: Image.Image, path: Path) -> tuple[int, int, str]:
    width, height, png_bytes, digest = _encode_sheet_png(img)
    atomic_write_bytes(path, png_bytes)
    return width, height, digest


def _sheet_rel_path(out_path: Path, filename: str, project_dir: Path | None) -> str:
    if project_dir is not None and out_path.is_relative_to(project_dir.resolve()):
        return str(out_path.relative_to(project_dir.resolve()))
    return f"{IterationFiles.RENDERS_DIR}/{filename}"


def _try_load_reusable_base_sheets(
    renders_dir: Path,
    *,
    iteration: str,
    model_sha256: str | None,
    project_dir: Path | None,
) -> tuple[list[RenderSheetArtifact], Literal["playwright_studio", "python_fallback"]] | None:
    """Return verified existing base 4-sheet artifacts when bound to ``model_sha256``."""
    if model_sha256 is None:
        return None
    manifest_path = renders_dir / RENDER_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(disk, dict):
        return None
    if disk.get("iteration") != iteration or disk.get("model_sha256") != model_sha256:
        return None

    raw_renderer = disk.get("renderer")
    if raw_renderer not in {"playwright_studio", "python_fallback"}:
        return None
    disk_renderer: Literal["playwright_studio", "python_fallback"] = raw_renderer

    disk_sheets = disk.get("sheets")
    if not isinstance(disk_sheets, dict):
        return None

    base_artifacts: list[RenderSheetArtifact] = []
    for filename in RENDER_SHEET_NAMES:
        out_path = renders_dir / filename
        sheet_key = f"{IterationFiles.RENDERS_DIR}/{filename}"
        expected_sha = disk_sheets.get(sheet_key)
        if not isinstance(expected_sha, str) or not out_path.is_file():
            return None
        try:
            actual_sha = sha256_file(out_path)
            if actual_sha != expected_sha:
                return None
            with Image.open(out_path) as im:
                if im.format != "PNG":
                    return None
                sw, sh = im.size
                if sw <= 0 or sh <= 0:
                    return None
        except (OSError, ValueError):
            return None
        base_artifacts.append(
            RenderSheetArtifact(
                name=filename,
                rel_path=_sheet_rel_path(out_path, filename, project_dir),
                sha256=actual_sha,
                width_px=int(sw),
                height_px=int(sh),
                renderer=disk_renderer,
            )
        )
    return base_artifacts, disk_renderer


def _write_render_manifest_disk(
    renders_dir: Path,
    *,
    manifest: RenderPackManifest,
    renderer_tag: Literal["playwright_studio", "python_fallback"],
    model_sha256: str | None,
    normalized_slices: Sequence[ExtraSliceSpec],
) -> None:
    manifest_disk: dict[str, Any] = {
        "iteration": manifest.iteration,
        "generated_at": manifest.generated_at.isoformat(),
        "renderer": renderer_tag,
        "model_sha256": model_sha256,
        "sheets": {
            f"{IterationFiles.RENDERS_DIR}/{art.name}": art.sha256 for art in manifest.sheets
        },
        "extra_slices": [
            {"axis": spec.axis, "pos_mm": spec.pos_mm, "label": spec.label}
            for spec in normalized_slices
        ],
    }
    atomic_write_text(
        renders_dir / RENDER_MANIFEST_FILENAME,
        json.dumps(manifest_disk, indent=2) + "\n",
    )


def _resolve_playwright_paths(
    resolved_root: Path,
    project_dir: Path | None,
    studio_html_path: Path | str | None,
) -> tuple[Path, Path, Path]:
    html_path = (
        Path(studio_html_path).expanduser().resolve()
        if studio_html_path is not None
        else get_studio_html_path(resolved_root)
    )
    asset_root = resolved_root
    if project_dir is not None:
        resolved_proj = project_dir.resolve()
        if resolved_proj.parent.name == "projects":
            asset_root = resolved_proj.parent.parent
        else:
            for anc in resolved_proj.parents:
                if anc.name == "projects":
                    asset_root = anc.parent
                    break
    studio_dir = (
        resolved_root / "studio"
        if (resolved_root / "studio" / CAPTURE_SCRIPT_REL_PATH).is_file()
        else resolve_repo_root() / "studio"
    )
    return asset_root, studio_dir, html_path


def _compose_sheet1_iso(ctx: _SheetContext) -> Image.Image:
    sheet1 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    draw_header(
        sheet1,
        title="SHEET 1 / 4 — ISOMETRIC HERO VIEWS",
        subtitle=ctx.meta_sub,
        badge_text=ctx.material.upper(),
        badge_color=ACCENT_CYAN,
        header_h=ctx.header_h,
    )
    iso_specs = [
        (
            f"FRONT-RIGHT ISO ({STUDIO_FRONT_RIGHT_AZIMUTH_DEG:g}° / +35°)",
            STUDIO_FRONT_RIGHT_AZIMUTH_DEG,
            STUDIO_FRONT_RIGHT_ELEVATION_DEG,
            "iso",
        ),
        ("BACK-LEFT ISO (135° / +35°)", 135.0, 35.264, "iso_rear_left"),
        ("FRONT-LEFT ISO (225° / +30°)", 225.0, 30.0, None),
        ("UNDERSIDE ISO (-35° / -30°)", -35.0, -30.0, None),
    ]
    for idx, (lbl, az, el, pw_key) in enumerate(iso_specs):
        r_vec, u_vec, c_vec = compute_camera_basis(az, el)
        if ctx.pw_captures is not None and pw_key and pw_key in ctx.pw_captures:
            panel = ctx.pw_captures[pw_key].copy()
            draw_axes_triad(panel, r_vec, u_vec)
            paste_panel(
                sheet1,
                panel,
                ctx.boxes[idx],
                label=f"{lbl[:-1]} WebGL)" if lbl.endswith(")") else f"{lbl} (WebGL)",
                sublabel="CAD Z-up",
            )
        else:
            res = rasterize_mesh_view(
                ctx.verts,
                ctx.tris,
                width=ctx.inner_w,
                height=ctx.inner_h,
                right=r_vec,
                up=u_vec,
                cam_dir=c_vec,
                color_mode="material",
                material=ctx.material,
                z_min_mm=ctx.z_min_mm,
                face_colors_rgb=ctx.face_colors_rgb,
            )
            panel = res.image
            draw_axes_triad(panel, r_vec, u_vec)
            paste_panel(sheet1, panel, ctx.boxes[idx], label=lbl, sublabel="CAD Z-up")
    return sheet1


def _compose_sheet2_ortho(ctx: _SheetContext) -> Image.Image:
    sheet2 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    draw_header(
        sheet2,
        title="SHEET 2 / 4 — ORTHOGRAPHIC PROJECTIONS & MM DIMENSIONS",
        subtitle=ctx.meta_sub,
        badge_text=f"{ctx.ext[0]:.1f}×{ctx.ext[1]:.1f}×{ctx.ext[2]:.1f} mm",
        badge_color=ACCENT_BLUE,
        header_h=ctx.header_h,
    )
    max_ortho_h = max(float(ctx.ext[0]), float(ctx.ext[1]), 1.0)
    max_ortho_v = max(float(ctx.ext[1]), float(ctx.ext[2]), 1.0)
    shared_scale = min(
        (ctx.inner_w * 0.68) / max_ortho_h,
        (ctx.inner_h * 0.68) / max_ortho_v,
    )

    ortho_specs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str, str]] = [
        (
            "TOP VIEW (XY PLANE)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            f"X = {ctx.ext[0]:.2f} mm",
            f"Y = {ctx.ext[1]:.2f} mm",
        ),
        (
            "FRONT VIEW (XZ PLANE)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, -1.0, 0.0]),
            f"X = {ctx.ext[0]:.2f} mm",
            f"Z = {ctx.ext[2]:.2f} mm",
        ),
        (
            "RIGHT VIEW (YZ PLANE)",
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            f"Y = {ctx.ext[1]:.2f} mm",
            f"Z = {ctx.ext[2]:.2f} mm",
        ),
    ]
    # Always render Sheet 2 with the exact 1:1 calibrated orthographic rasterizer so
    # circular features are never aspect-stretched and match the calibrated mm scale bar.
    for idx, (lbl, r_vec, u_vec, c_vec, h_lbl, v_lbl) in enumerate(ortho_specs):
        res = rasterize_mesh_view(
            ctx.verts,
            ctx.tris,
            width=ctx.inner_w,
            height=ctx.inner_h,
            right=r_vec,
            up=u_vec,
            cam_dir=c_vec,
            color_mode="material",
            material=ctx.material,
            z_min_mm=ctx.z_min_mm,
            fixed_scale_px_per_mm=shared_scale,
            face_colors_rgb=ctx.face_colors_rgb,
        )
        panel = res.image
        draw_dimension_callouts(panel, res.screen_bbox_px, horiz_label=h_lbl, vert_label=v_lbl)
        paste_panel(sheet2, panel, ctx.boxes[idx], label=lbl, sublabel="1:1 Ortho")

    specs_panel = render_scale_and_specs_panel(
        ctx.mesh,
        scale_px_per_mm=shared_scale,
        material=ctx.material,
        profile=ctx.profile,
        volume_cm3=ctx.vol_cm3,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    paste_panel(
        sheet2,
        specs_panel,
        ctx.boxes[3],
        label="SCALE BAR & COORDINATE VERIFICATION",
        sublabel="Z-up mm",
    )
    return sheet2


def _compose_sheet3_sections(
    ctx: _SheetContext, manifold: manifold3d.Manifold | None
) -> Image.Image:
    sheet3 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    draw_header(
        sheet3,
        title="SHEET 3 / 4 — CROSS-SECTIONS & WALL-THICKNESS HIGHLIGHTS",
        subtitle=ctx.meta_sub,
        badge_text=f"WALL TARGET >= {ctx.wall_target_mm:.1f} mm",
        badge_color=ACCENT_CYAN,
        header_h=ctx.header_h,
    )
    x_mid = 0.5 * float(ctx.bmin[0] + ctx.bmax[0])
    y_mid = 0.5 * float(ctx.bmin[1] + ctx.bmax[1])
    z_height = max(float(ctx.ext[2]), 1e-4)
    z_max_mm = float(ctx.bmax[2])
    if z_height <= 0.6:
        z_low = ctx.z_min_mm + z_height * 0.25
        z_high = ctx.z_min_mm + z_height * 0.60
    else:
        z_low = min(z_max_mm - 0.05, ctx.z_min_mm + max(0.3, z_height * 0.25))
        z_high = min(z_max_mm - 0.05, ctx.z_min_mm + max(0.5, z_height * 0.55))

    sec_x = slice_plane_to_shapely(ctx.mesh, manifold, axis="x", value=x_mid)
    sec_y = slice_plane_to_shapely(ctx.mesh, manifold, axis="y", value=y_mid)
    sec_z1 = slice_plane_to_shapely(ctx.mesh, manifold, axis="z", value=z_low)
    sec_z2 = slice_plane_to_shapely(ctx.mesh, manifold, axis="z", value=z_high)

    has_multi = bool(ctx.color_bodies)
    sec_x_col = _slice_multicolor_plane(
        ctx.mesh,
        sec_x,
        ctx.color_bodies,
        axis="x",
        value=x_mid,
        face_colors_rgb=ctx.face_colors_rgb,
    )
    sec_y_col = _slice_multicolor_plane(
        ctx.mesh,
        sec_y,
        ctx.color_bodies,
        axis="y",
        value=y_mid,
        face_colors_rgb=ctx.face_colors_rgb,
    )
    sec_z1_col = _slice_multicolor_plane(
        ctx.mesh,
        sec_z1,
        ctx.color_bodies,
        axis="z",
        value=z_low,
        face_colors_rgb=ctx.face_colors_rgb,
    )
    sec_z2_col = _slice_multicolor_plane(
        ctx.mesh,
        sec_z2,
        ctx.color_bodies,
        axis="z",
        value=z_high,
        face_colors_rgb=ctx.face_colors_rgb,
    )

    wall_legend = (
        f"AMS {len(ctx.color_legend)} Colors"
        if has_multi
        else f"Red <{ctx.wall_hard_fail_mm:.2f} | Amb <{ctx.wall_warn_mm:.2f}"
    )
    sec_specs = (
        (
            f"X-MID SECTION (YZ @ X={format_mm(x_mid, 1)} mm)",
            sec_x,
            sec_x_col,
            "Y",
            "Z",
            (float(ctx.bmin[1]), float(ctx.bmin[2]), float(ctx.bmax[1]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"Y-MID SECTION (XZ @ Y={format_mm(y_mid, 1)} mm)",
            sec_y,
            sec_y_col,
            "X",
            "Z",
            (float(ctx.bmin[0]), float(ctx.bmin[2]), float(ctx.bmax[0]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={format_mm(z_low, 2)} mm (25%)",
            sec_z1,
            sec_z1_col,
            "X",
            "Y",
            (float(ctx.bmin[0]), float(ctx.bmin[1]), float(ctx.bmax[0]), float(ctx.bmax[1])),
            wall_legend if has_multi else "XY Wall Check",
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={format_mm(z_high, 2)} mm (55%)",
            sec_z2,
            sec_z2_col,
            "X",
            "Y",
            (float(ctx.bmin[0]), float(ctx.bmin[1]), float(ctx.bmax[0]), float(ctx.bmax[1])),
            wall_legend if has_multi else f"Target >= {ctx.wall_target_mm:.1f} mm",
        ),
    )
    for idx, (lbl, geom, col_layers, h_lbl, v_lbl, bounds_hint, sub) in enumerate(sec_specs):
        panel = render_2d_section_panel(
            geom,
            width=ctx.inner_w,
            height=ctx.inner_h,
            axis_h_label=h_lbl,
            axis_v_label=v_lbl,
            bounds_hint=bounds_hint,
            highlight_walls=True,
            wall_target_mm=ctx.wall_target_mm,
            wall_hard_fail_mm=ctx.wall_hard_fail_mm,
            wall_warn_mm=ctx.wall_warn_mm,
            colored_layers=col_layers if has_multi else None,
            legend_entries=ctx.color_legend if has_multi else None,
        )
        paste_panel(sheet3, panel, ctx.boxes[idx], label=lbl, sublabel=sub)
    return sheet3


def _compose_sheet4_printability(
    ctx: _SheetContext, manifold: manifold3d.Manifold | None
) -> Image.Image:
    qa_status = ctx.qa_report.status.upper() if ctx.qa_report is not None else "NO QA"
    qa_badge_col = (
        ACCENT_EMERALD
        if qa_status == "PASS"
        else (ACCENT_AMBER if qa_status in {"WARN", "NO QA"} else ACCENT_RED)
    )
    sheet4 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    draw_header(
        sheet4,
        title="SHEET 4 / 4 — PRINTABILITY, OVERHANG HEATMAP & QA STATUS",
        subtitle=ctx.meta_sub,
        badge_text=f"QA: {qa_status}",
        badge_color=qa_badge_col,
        header_h=ctx.header_h,
    )

    r_oh1, u_oh1, c_oh1 = compute_camera_basis(
        STUDIO_OVERHANG_AZIMUTH_DEG, STUDIO_OVERHANG_ELEVATION_DEG
    )
    if ctx.pw_captures is not None and "overhang" in ctx.pw_captures:
        oh_top_img = ctx.pw_captures["overhang"].copy()
    else:
        oh_top_img = rasterize_mesh_view(
            ctx.verts,
            ctx.tris,
            width=ctx.inner_w,
            height=ctx.inner_h,
            right=r_oh1,
            up=u_oh1,
            cam_dir=c_oh1,
            color_mode="overhang",
            material=ctx.material,
            safe_angle_deg=ctx.safe_deg,
            warn_max_angle_deg=ctx.warn_deg,
            z_min_mm=ctx.z_min_mm,
        ).image
    paste_panel(
        sheet4,
        oh_top_img,
        ctx.boxes[0],
        label="BED-AWARE OVERHANG HEATMAP — FRONT ISO",
        sublabel=(
            f"Safe <={ctx.safe_deg:.0f}° | Warn {ctx.safe_deg:.0f}-{ctx.warn_deg:.0f}° | "
            f"Red >{ctx.warn_deg:.0f}°"
        ),
    )

    r_oh2, u_oh2, c_oh2 = compute_camera_basis(35.0, -32.0)
    oh_bot_img = rasterize_mesh_view(
        ctx.verts,
        ctx.tris,
        width=ctx.inner_w,
        height=ctx.inner_h,
        right=r_oh2,
        up=u_oh2,
        cam_dir=c_oh2,
        color_mode="overhang",
        material=ctx.material,
        safe_angle_deg=ctx.safe_deg,
        warn_max_angle_deg=ctx.warn_deg,
        z_min_mm=ctx.z_min_mm,
    ).image
    paste_panel(
        sheet4,
        oh_bot_img,
        ctx.boxes[1],
        label="BED-AWARE OVERHANG HEATMAP — UNDERSIDE ISO",
        sublabel=f"Emerald: Bed Z<={BED_FOOTPRINT_Z_MAX_MM:.2f} mm",
    )

    bx, by, _ = ctx.profile.build_volume_mm
    plate_label = ctx.profile.plate_type.replace("_", " ").title()
    foot_panel = render_bed_footprint_panel(
        ctx.mesh,
        manifold,
        ctx.qa_report,
        profile=ctx.profile,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    paste_panel(
        sheet4,
        foot_panel,
        ctx.boxes[2],
        label="BUILD PLATE FOOTPRINT & CoM MAP",
        sublabel=f"{bx:g}×{by:g} mm {plate_label}",
    )

    qa_panel = render_qa_metrics_panel(
        ctx.mesh,
        ctx.qa_report,
        material=ctx.material,
        profile=ctx.profile,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    paste_panel(
        sheet4,
        qa_panel,
        ctx.boxes[3],
        label="TIER 1 QA METRICS & PRINTABILITY GATE",
        sublabel=f"Status: {qa_status}",
    )
    return sheet4


def _compose_sheet5_targeted_slices(
    ctx: _SheetContext,
    manifold: manifold3d.Manifold | None,
    extra_slices: Sequence[ExtraSliceSpec],
    *,
    pre_sliced_geoms: Sequence[BaseGeometry] | None = None,
    pre_sliced_colored: Sequence[tuple[ColoredSectionLayer, ...]] | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> Image.Image:
    """Compose targeted cross-section panels requested for OCCLUDED / deep inspection."""
    sheet5 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    count = len(extra_slices)
    draw_header(
        sheet5,
        title="SHEET 5 — TARGETED CROSS-SECTIONS",
        subtitle=ctx.meta_sub,
        badge_text=f"{count} TARGETED SLICE{'S' if count != 1 else ''}",
        badge_color=ACCENT_CYAN,
        header_h=ctx.header_h,
    )

    if count == 1:
        cols, rows = 1, 1
    elif count == 2:
        cols, rows = 2, 1
    elif count <= 4:
        cols, rows = 2, 2
    elif count <= 6:
        cols, rows = 3, 2
    else:
        cols = math.ceil(math.sqrt(count))
        rows = math.ceil(count / cols)

    pad = _SHEET_PAD
    col_w = (ctx.width - (cols + 1) * pad) // cols
    row_h = (ctx.height - ctx.header_h - (rows + 1) * pad) // rows
    inner_w = max(120, col_w - 4)
    inner_h = max(90, row_h - 34)
    has_multi = bool(ctx.color_bodies)
    wall_legend = (
        f"AMS {len(ctx.color_legend)} Colors"
        if has_multi
        else f"Red <{ctx.wall_hard_fail_mm:.2f} | Amb <{ctx.wall_warn_mm:.2f}"
    )

    # Slice sequentially via manifold3d before optional parallel 2D Shapely/Pillow rendering
    geoms: list[BaseGeometry] = (
        list(pre_sliced_geoms)
        if pre_sliced_geoms is not None
        else [
            slice_plane_to_shapely(ctx.mesh, manifold, axis=spec.axis, value=spec.pos_mm)
            for spec in extra_slices
        ]
    )
    colored_per_slice: list[tuple[ColoredSectionLayer, ...]] = (
        list(pre_sliced_colored)
        if pre_sliced_colored is not None
        else [
            _slice_multicolor_plane(
                ctx.mesh,
                geom,
                ctx.color_bodies,
                axis=spec.axis,
                value=spec.pos_mm,
                face_colors_rgb=ctx.face_colors_rgb,
            )
            for spec, geom in zip(extra_slices, geoms, strict=True)
        ]
    )

    panel_specs: list[
        tuple[
            tuple[int, int, int, int],
            str,
            BaseGeometry,
            tuple[ColoredSectionLayer, ...],
            str,
            str,
            tuple[float, float, float, float],
        ]
    ] = []
    for idx, (spec, geom, col_layers) in enumerate(
        zip(extra_slices, geoms, colored_per_slice, strict=True)
    ):
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (col_w + pad)
        y0 = ctx.header_h + pad + row * (row_h + pad)
        box = (x0, y0, x0 + col_w, y0 + row_h)

        if spec.axis == "x":
            h_lbl, v_lbl, plane_tag = "Y", "Z", "YZ"
            bounds_hint = (
                float(ctx.bmin[1]),
                float(ctx.bmin[2]),
                float(ctx.bmax[1]),
                float(ctx.bmax[2]),
            )
        elif spec.axis == "y":
            h_lbl, v_lbl, plane_tag = "X", "Z", "XZ"
            bounds_hint = (
                float(ctx.bmin[0]),
                float(ctx.bmin[2]),
                float(ctx.bmax[0]),
                float(ctx.bmax[2]),
            )
        else:
            h_lbl, v_lbl, plane_tag = "X", "Y", "XY"
            bounds_hint = (
                float(ctx.bmin[0]),
                float(ctx.bmin[1]),
                float(ctx.bmax[0]),
                float(ctx.bmax[1]),
            )

        coord_str = f"{spec.axis.upper()}={format_mm(spec.pos_mm, 2)} mm"
        if spec.label:
            short_lbl = spec.label if len(spec.label) <= 32 else spec.label[:29] + "..."
            title = f"{short_lbl.upper()} ({plane_tag} @ {coord_str})"
        else:
            title = f"TARGETED {spec.axis.upper()}-SLICE ({plane_tag} @ {coord_str})"

        panel_specs.append((box, title, geom, col_layers, h_lbl, v_lbl, bounds_hint))

    def _render_one(
        item: tuple[
            tuple[int, int, int, int],
            str,
            BaseGeometry,
            tuple[ColoredSectionLayer, ...],
            str,
            str,
            tuple[float, float, float, float],
        ],
    ) -> Image.Image:
        _, _, geom, col_layers, h_lbl, v_lbl, bounds_hint = item
        return render_2d_section_panel(
            geom,
            width=inner_w,
            height=inner_h,
            axis_h_label=h_lbl,
            axis_v_label=v_lbl,
            bounds_hint=bounds_hint,
            highlight_walls=True,
            wall_target_mm=ctx.wall_target_mm,
            wall_hard_fail_mm=ctx.wall_hard_fail_mm,
            wall_warn_mm=ctx.wall_warn_mm,
            colored_layers=col_layers if has_multi else None,
            legend_entries=ctx.color_legend if has_multi else None,
        )

    if executor is not None and len(panel_specs) > 1:
        panel_futs = [executor.submit(_render_one, item) for item in panel_specs]
        rendered_panels = [fut.result() for fut in panel_futs]
    else:
        rendered_panels = [_render_one(item) for item in panel_specs]

    for (box, title, *_), panel in zip(panel_specs, rendered_panels, strict=True):
        paste_panel(sheet5, panel, box, label=title, sublabel=wall_legend)
    return sheet5


def _compose_all_sheets_parallel(
    ctx: _SheetContext,
    manifold: manifold3d.Manifold | None,
    *,
    pw_future: Future[dict[str, Image.Image] | None] | None,
    backend: Literal["auto", "playwright", "python"],
    normalized_slices: Sequence[ExtraSliceSpec],
    proj_label: str,
    iteration: str,
    pool: ThreadPoolExecutor,
) -> tuple[
    list[tuple[str, Image.Image]],
    Literal["playwright_studio", "python_fallback"],
]:
    """Compose diagnostic sheets in parallel while serializing all ``manifold3d`` slicing."""
    iso_specs: tuple[tuple[str, float, float, str | None], ...] = (
        (
            f"FRONT-RIGHT ISO ({STUDIO_FRONT_RIGHT_AZIMUTH_DEG:g}° / +35°)",
            STUDIO_FRONT_RIGHT_AZIMUTH_DEG,
            STUDIO_FRONT_RIGHT_ELEVATION_DEG,
            "iso",
        ),
        ("BACK-LEFT ISO (135° / +35°)", 135.0, 35.264, "iso_rear_left"),
        ("FRONT-LEFT ISO (225° / +30°)", 225.0, 30.0, None),
        ("UNDERSIDE ISO (-35° / -30°)", -35.0, -30.0, None),
    )
    iso_bases = [compute_camera_basis(az, el) for _, az, el, _ in iso_specs]

    max_ortho_h = max(float(ctx.ext[0]), float(ctx.ext[1]), 1.0)
    max_ortho_v = max(float(ctx.ext[1]), float(ctx.ext[2]), 1.0)
    shared_scale = min(
        (ctx.inner_w * 0.68) / max_ortho_h,
        (ctx.inner_h * 0.68) / max_ortho_v,
    )
    ortho_specs: tuple[tuple[str, np.ndarray, np.ndarray, np.ndarray, str, str], ...] = (
        (
            "TOP VIEW (XY PLANE)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            f"X = {ctx.ext[0]:.2f} mm",
            f"Y = {ctx.ext[1]:.2f} mm",
        ),
        (
            "FRONT VIEW (XZ PLANE)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, -1.0, 0.0]),
            f"X = {ctx.ext[0]:.2f} mm",
            f"Z = {ctx.ext[2]:.2f} mm",
        ),
        (
            "RIGHT VIEW (YZ PLANE)",
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            f"Y = {ctx.ext[1]:.2f} mm",
            f"Z = {ctx.ext[2]:.2f} mm",
        ),
    )
    oh_top_basis = compute_camera_basis(STUDIO_OVERHANG_AZIMUTH_DEG, STUDIO_OVERHANG_ELEVATION_DEG)
    oh_bot_basis = compute_camera_basis(35.0, -32.0)

    def _raster_iso(idx: int) -> Image.Image:
        r_vec, u_vec, c_vec = iso_bases[idx]
        res = rasterize_mesh_view(
            ctx.verts,
            ctx.tris,
            width=ctx.inner_w,
            height=ctx.inner_h,
            right=r_vec,
            up=u_vec,
            cam_dir=c_vec,
            color_mode="material",
            material=ctx.material,
            z_min_mm=ctx.z_min_mm,
            face_colors_rgb=ctx.face_colors_rgb,
        )
        panel = res.image
        draw_axes_triad(panel, r_vec, u_vec)
        return panel

    def _raster_ortho(
        r_vec: np.ndarray, u_vec: np.ndarray, c_vec: np.ndarray, h_lbl: str, v_lbl: str
    ) -> Image.Image:
        res: RasterViewResult = rasterize_mesh_view(
            ctx.verts,
            ctx.tris,
            width=ctx.inner_w,
            height=ctx.inner_h,
            right=r_vec,
            up=u_vec,
            cam_dir=c_vec,
            color_mode="material",
            material=ctx.material,
            z_min_mm=ctx.z_min_mm,
            fixed_scale_px_per_mm=shared_scale,
            face_colors_rgb=ctx.face_colors_rgb,
        )
        panel = res.image
        draw_dimension_callouts(panel, res.screen_bbox_px, horiz_label=h_lbl, vert_label=v_lbl)
        return panel

    def _raster_overhang(basis: tuple[np.ndarray, np.ndarray, np.ndarray]) -> Image.Image:
        r_vec, u_vec, c_vec = basis
        return rasterize_mesh_view(
            ctx.verts,
            ctx.tris,
            width=ctx.inner_w,
            height=ctx.inner_h,
            right=r_vec,
            up=u_vec,
            cam_dir=c_vec,
            color_mode="overhang",
            material=ctx.material,
            safe_angle_deg=ctx.safe_deg,
            warn_max_angle_deg=ctx.warn_deg,
            z_min_mm=ctx.z_min_mm,
        ).image

    # Submit GIL-free / C-extension panel work to the pool (overlaps with Chromium subprocess
    # if active), while running Python-loop mesh rasterizations sequentially on a single worker
    # to avoid CPython GIL convoy thrashing across large meshes.
    specs_fut = pool.submit(
        render_scale_and_specs_panel,
        ctx.mesh,
        scale_px_per_mm=shared_scale,
        material=ctx.material,
        profile=ctx.profile,
        volume_cm3=ctx.vol_cm3,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    qa_fut = pool.submit(
        render_qa_metrics_panel,
        ctx.mesh,
        ctx.qa_report,
        material=ctx.material,
        profile=ctx.profile,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )

    # Serialize ALL manifold3d slicing strictly on the calling thread (~50 ms, zero C++ races)
    x_mid = 0.5 * float(ctx.bmin[0] + ctx.bmax[0])
    y_mid = 0.5 * float(ctx.bmin[1] + ctx.bmax[1])
    z_height = max(float(ctx.ext[2]), 1e-4)
    z_max_mm = float(ctx.bmax[2])
    if z_height <= 0.6:
        z_low = ctx.z_min_mm + z_height * 0.25
        z_high = ctx.z_min_mm + z_height * 0.60
    else:
        z_low = min(z_max_mm - 0.05, ctx.z_min_mm + max(0.3, z_height * 0.25))
        z_high = min(z_max_mm - 0.05, ctx.z_min_mm + max(0.5, z_height * 0.55))

    sec_x = slice_plane_to_shapely(ctx.mesh, manifold, axis="x", value=x_mid)
    sec_y = slice_plane_to_shapely(ctx.mesh, manifold, axis="y", value=y_mid)
    sec_z1 = slice_plane_to_shapely(ctx.mesh, manifold, axis="z", value=z_low)
    sec_z2 = slice_plane_to_shapely(ctx.mesh, manifold, axis="z", value=z_high)
    has_multi = bool(ctx.color_bodies)
    sec_x_col = _slice_multicolor_plane(
        ctx.mesh,
        sec_x,
        ctx.color_bodies,
        axis="x",
        value=x_mid,
        face_colors_rgb=ctx.face_colors_rgb,
    )
    sec_y_col = _slice_multicolor_plane(
        ctx.mesh,
        sec_y,
        ctx.color_bodies,
        axis="y",
        value=y_mid,
        face_colors_rgb=ctx.face_colors_rgb,
    )
    sec_z1_col = _slice_multicolor_plane(
        ctx.mesh,
        sec_z1,
        ctx.color_bodies,
        axis="z",
        value=z_low,
        face_colors_rgb=ctx.face_colors_rgb,
    )
    sec_z2_col = _slice_multicolor_plane(
        ctx.mesh,
        sec_z2,
        ctx.color_bodies,
        axis="z",
        value=z_high,
        face_colors_rgb=ctx.face_colors_rgb,
    )
    foot_panel = render_bed_footprint_panel(
        ctx.mesh,
        manifold,
        ctx.qa_report,
        profile=ctx.profile,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    extra_geoms: list[BaseGeometry] = [
        slice_plane_to_shapely(ctx.mesh, manifold, axis=spec.axis, value=spec.pos_mm)
        for spec in normalized_slices
    ]
    extra_colored: list[tuple[ColoredSectionLayer, ...]] = [
        _slice_multicolor_plane(
            ctx.mesh,
            geom,
            ctx.color_bodies,
            axis=spec.axis,
            value=spec.pos_mm,
            face_colors_rgb=ctx.face_colors_rgb,
        )
        for spec, geom in zip(normalized_slices, extra_geoms, strict=True)
    ]

    # Submit pure-Shapely/Pillow 2D section panel renders to the pool (GEOS releases the GIL)
    wall_legend = (
        f"AMS {len(ctx.color_legend)} Colors"
        if has_multi
        else f"Red <{ctx.wall_hard_fail_mm:.2f} | Amb <{ctx.wall_warn_mm:.2f}"
    )
    sec_specs = (
        (
            f"X-MID SECTION (YZ @ X={format_mm(x_mid, 1)} mm)",
            sec_x,
            sec_x_col,
            "Y",
            "Z",
            (float(ctx.bmin[1]), float(ctx.bmin[2]), float(ctx.bmax[1]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"Y-MID SECTION (XZ @ Y={format_mm(y_mid, 1)} mm)",
            sec_y,
            sec_y_col,
            "X",
            "Z",
            (float(ctx.bmin[0]), float(ctx.bmin[2]), float(ctx.bmax[0]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={format_mm(z_low, 2)} mm (25%)",
            sec_z1,
            sec_z1_col,
            "X",
            "Y",
            (float(ctx.bmin[0]), float(ctx.bmin[1]), float(ctx.bmax[0]), float(ctx.bmax[1])),
            wall_legend if has_multi else "XY Wall Check",
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={format_mm(z_high, 2)} mm (55%)",
            sec_z2,
            sec_z2_col,
            "X",
            "Y",
            (float(ctx.bmin[0]), float(ctx.bmin[1]), float(ctx.bmax[0]), float(ctx.bmax[1])),
            wall_legend if has_multi else f"Target >= {ctx.wall_target_mm:.1f} mm",
        ),
    )
    sec_futs = [
        pool.submit(
            render_2d_section_panel,
            geom,
            width=ctx.inner_w,
            height=ctx.inner_h,
            axis_h_label=h_lbl,
            axis_v_label=v_lbl,
            bounds_hint=bounds_hint,
            highlight_walls=True,
            wall_target_mm=ctx.wall_target_mm,
            wall_hard_fail_mm=ctx.wall_hard_fail_mm,
            wall_warn_mm=ctx.wall_warn_mm,
            colored_layers=col_layers if has_multi else None,
            legend_entries=ctx.color_legend if has_multi else None,
        )
        for _, geom, col_layers, h_lbl, v_lbl, bounds_hint, _ in sec_specs
    ]

    # Run all non-Playwright mesh rasterizations cleanly while Chromium + GEOS threads run
    iso_panels: dict[int, Image.Image] = {idx: _raster_iso(idx) for idx in (2, 3)}
    ortho_panels = [
        _raster_ortho(r_vec, u_vec, c_vec, h_lbl, v_lbl)
        for _, r_vec, u_vec, c_vec, h_lbl, v_lbl in ortho_specs
    ]
    oh_bot_img = _raster_overhang(oh_bot_basis)
    oh_top_img: Image.Image | None = None
    if pw_future is None:
        iso_panels[0] = _raster_iso(0)
        iso_panels[1] = _raster_iso(1)
        oh_top_img = _raster_overhang(oh_top_basis)

    # Resolve Playwright capture future (if launched) and render fallback views only if needed
    pw_captures: dict[str, Image.Image] | None = None
    if pw_future is not None:
        pw_captures = pw_future.result()
        if backend == "playwright" and pw_captures is None:
            raise RuntimeError(
                "Playwright render backend requested but studio/dist/index.html or "
                "Playwright Chromium capture failed."
            )
        if pw_captures is None or "iso" not in pw_captures:
            iso_panels[0] = _raster_iso(0)
        if pw_captures is None or "iso_rear_left" not in pw_captures:
            iso_panels[1] = _raster_iso(1)
        if pw_captures is None or "overhang" not in pw_captures:
            oh_top_img = _raster_overhang(oh_top_basis)

    renderer_tag: Literal["playwright_studio", "python_fallback"] = (
        "playwright_studio" if pw_captures is not None else "python_fallback"
    )
    meta_sub = (
        f"Project: {proj_label}  |  Iter: {iteration}  |  Material: {ctx.material}  |  "
        f"BBox: {ctx.ext[0]:.1f}×{ctx.ext[1]:.1f}×{ctx.ext[2]:.1f} mm  |  "
        f"Vol: {ctx.vol_cm3:.2f} cm³  |  Tris: {len(ctx.tris):,}  |  Backend: {renderer_tag}"
    )

    # Compose the 4 base sheets concurrently across threads (thread-local FreeType fonts)
    def _build_sheet1() -> Image.Image:
        sheet1 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
        draw_header(
            sheet1,
            title="SHEET 1 / 4 — ISOMETRIC HERO VIEWS",
            subtitle=meta_sub,
            badge_text=ctx.material.upper(),
            badge_color=ACCENT_CYAN,
            header_h=ctx.header_h,
        )
        for idx, (lbl, _az, _el, pw_key) in enumerate(iso_specs):
            r_vec, u_vec, _ = iso_bases[idx]
            if pw_captures is not None and pw_key and pw_key in pw_captures:
                panel = pw_captures[pw_key].copy()
                draw_axes_triad(panel, r_vec, u_vec)
                paste_panel(
                    sheet1,
                    panel,
                    ctx.boxes[idx],
                    label=f"{lbl[:-1]} WebGL)" if lbl.endswith(")") else f"{lbl} (WebGL)",
                    sublabel="CAD Z-up",
                )
            else:
                paste_panel(
                    sheet1, iso_panels[idx], ctx.boxes[idx], label=lbl, sublabel="CAD Z-up"
                )
        return sheet1

    def _build_sheet2() -> Image.Image:
        sheet2 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
        draw_header(
            sheet2,
            title="SHEET 2 / 4 — ORTHOGRAPHIC PROJECTIONS & MM DIMENSIONS",
            subtitle=meta_sub,
            badge_text=f"{ctx.ext[0]:.1f}×{ctx.ext[1]:.1f}×{ctx.ext[2]:.1f} mm",
            badge_color=ACCENT_BLUE,
            header_h=ctx.header_h,
        )
        for idx, (lbl, *_rest) in enumerate(ortho_specs):
            paste_panel(sheet2, ortho_panels[idx], ctx.boxes[idx], label=lbl, sublabel="1:1 Ortho")
        paste_panel(
            sheet2,
            specs_fut.result(),
            ctx.boxes[3],
            label="SCALE BAR & COORDINATE VERIFICATION",
            sublabel="Z-up mm",
        )
        return sheet2

    def _build_sheet3() -> Image.Image:
        sheet3 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
        draw_header(
            sheet3,
            title="SHEET 3 / 4 — CROSS-SECTIONS & WALL-THICKNESS HIGHLIGHTS",
            subtitle=meta_sub,
            badge_text=f"WALL TARGET >= {ctx.wall_target_mm:.1f} mm",
            badge_color=ACCENT_CYAN,
            header_h=ctx.header_h,
        )
        for idx, (lbl, _, _, _, _, _, sub) in enumerate(sec_specs):
            paste_panel(sheet3, sec_futs[idx].result(), ctx.boxes[idx], label=lbl, sublabel=sub)
        return sheet3

    def _build_sheet4() -> Image.Image:
        qa_status = ctx.qa_report.status.upper() if ctx.qa_report is not None else "NO QA"
        qa_badge_col = (
            ACCENT_EMERALD
            if qa_status == "PASS"
            else (ACCENT_AMBER if qa_status in {"WARN", "NO QA"} else ACCENT_RED)
        )
        sheet4 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
        draw_header(
            sheet4,
            title="SHEET 4 / 4 — PRINTABILITY, OVERHANG HEATMAP & QA STATUS",
            subtitle=meta_sub,
            badge_text=f"QA: {qa_status}",
            badge_color=qa_badge_col,
            header_h=ctx.header_h,
        )
        if pw_captures is not None and "overhang" in pw_captures:
            resolved_oh_top = pw_captures["overhang"].copy()
        else:
            assert oh_top_img is not None
            resolved_oh_top = oh_top_img
        paste_panel(
            sheet4,
            resolved_oh_top,
            ctx.boxes[0],
            label="BED-AWARE OVERHANG HEATMAP — FRONT ISO",
            sublabel=(
                f"Safe <={ctx.safe_deg:.0f}° | Warn {ctx.safe_deg:.0f}-{ctx.warn_deg:.0f}° | "
                f"Red >{ctx.warn_deg:.0f}°"
            ),
        )
        paste_panel(
            sheet4,
            oh_bot_img,
            ctx.boxes[1],
            label="BED-AWARE OVERHANG HEATMAP — UNDERSIDE ISO",
            sublabel=f"Emerald: Bed Z<={BED_FOOTPRINT_Z_MAX_MM:.2f} mm",
        )
        bx, by, _ = ctx.profile.build_volume_mm
        plate_label = ctx.profile.plate_type.replace("_", " ").title()
        paste_panel(
            sheet4,
            foot_panel,
            ctx.boxes[2],
            label="BUILD PLATE FOOTPRINT & CoM MAP",
            sublabel=f"{bx:g}×{by:g} mm {plate_label}",
        )
        paste_panel(
            sheet4,
            qa_fut.result(),
            ctx.boxes[3],
            label="TIER 1 QA METRICS & PRINTABILITY GATE",
            sublabel=f"Status: {qa_status}",
        )
        return sheet4

    s1_fut = pool.submit(_build_sheet1)
    s2_fut = pool.submit(_build_sheet2)
    s3_fut = pool.submit(_build_sheet3)
    s4_fut = pool.submit(_build_sheet4)
    sheets_to_save: list[tuple[str, Image.Image]] = [
        (IterationFiles.SHEET1_ISO, s1_fut.result()),
        (IterationFiles.SHEET2_ORTHO_DIMS, s2_fut.result()),
        (IterationFiles.SHEET3_SECTIONS, s3_fut.result()),
        (IterationFiles.SHEET4_PRINTABILITY, s4_fut.result()),
    ]
    if normalized_slices:
        ctx_with_meta = _SheetContext(
            mesh=ctx.mesh,
            verts=ctx.verts,
            tris=ctx.tris,
            face_colors_rgb=ctx.face_colors_rgb,
            bmin=ctx.bmin,
            bmax=ctx.bmax,
            ext=ctx.ext,
            z_min_mm=ctx.z_min_mm,
            vol_cm3=ctx.vol_cm3,
            material=ctx.material,
            profile=ctx.profile,
            qa_report=ctx.qa_report,
            safe_deg=ctx.safe_deg,
            warn_deg=ctx.warn_deg,
            wall_target_mm=ctx.wall_target_mm,
            wall_hard_fail_mm=ctx.wall_hard_fail_mm,
            wall_warn_mm=ctx.wall_warn_mm,
            width=ctx.width,
            height=ctx.height,
            header_h=ctx.header_h,
            inner_w=ctx.inner_w,
            inner_h=ctx.inner_h,
            boxes=ctx.boxes,
            meta_sub=meta_sub,
            pw_captures=pw_captures,
            color_bodies=ctx.color_bodies,
            color_legend=ctx.color_legend,
        )
        sheets_to_save.append(
            (
                SHEET5_TARGETED_SLICES,
                _compose_sheet5_targeted_slices(
                    ctx_with_meta,
                    manifold,
                    normalized_slices,
                    pre_sliced_geoms=extra_geoms,
                    pre_sliced_colored=extra_colored,
                    executor=pool,
                ),
            )
        )
    return sheets_to_save, renderer_tag


def generate_render_pack_for_iteration_dir(
    iter_dir: Path | str,
    iteration: str = "v001",
    *,
    project_id: str | None = None,
    project_dir: Path | None = None,
    repo_root: Path | None = None,
    model_path: Path | str | None = None,
    view_asset: str | None = None,
    material: str | None = None,
    qa_report: GeometryQAReport | None = None,
    asset_base_url: str | None = None,
    studio_html_path: Path | str | None = None,
    backend: Literal["auto", "playwright", "python"] = "auto",
    sheet_width_px: int = 1600,
    sheet_height_px: int = 1000,
    playwright_timeout_s: int = 45,
    extra_slices: Sequence[Mapping[str, Any]] | None = None,
    slices_only: bool = False,
) -> RenderPackManifest:
    """Generate diagnostic PNG sheets and ``render_manifest.json`` inside ``renders/``."""
    resolved_iter = Path(iter_dir).resolve()
    if not resolved_iter.is_dir():
        raise FileNotFoundError(f"Iteration directory does not exist: {resolved_iter}")

    normalized_slices = _normalize_extra_slices(extra_slices)
    if slices_only and not normalized_slices:
        raise ValueError("slices_only=True requires a non-empty extra_slices list")

    if project_dir is not None and (project_dir / ProjectFiles.STATE).is_file():
        assert_path_unlocked(
            resolved_iter / IterationFiles.RENDERS_DIR,
            project_dir=project_dir,
        )

    resolved_root = (
        Path(repo_root).expanduser().resolve() if repo_root is not None else resolve_repo_root()
    )
    clean_view_asset = (
        view_asset.strip() if isinstance(view_asset, str) and view_asset.strip() else None
    )
    pw_glb_url: str | None = None
    if clean_view_asset and clean_view_asset.lower() != "default" and model_path is None:
        model_file, renders_dir, glb_rel_from_iter = _resolve_view_asset_target(
            resolved_iter, clean_view_asset
        )
        if glb_rel_from_iter is not None and project_id is not None:
            pw_glb_url = f"/projects/{project_id}/iterations/{iteration}/{glb_rel_from_iter}"
        is_sub_asset = True
    else:
        model_file = _resolve_iteration_model(resolved_iter, model_path)
        renders_dir = resolved_iter / IterationFiles.RENDERS_DIR
        is_sub_asset = False

    # MCP holds the project lock during a render. A nested state request would
    # wait on that same lock. Always hand the renderer its exact asset URL.
    if project_id and pw_glb_url is None:
        preview = resolved_iter / IterationFiles.PREVIEW_GLB
        source = (
            preview if not is_sub_asset and model_path is None and preview.is_file()
            else model_file
        ).resolve()
        if source.is_relative_to(resolved_iter):
            relative = source.relative_to(resolved_iter).as_posix()
            pw_glb_url = f"/projects/{project_id}/iterations/{iteration}/{relative}"

    model_sha256: str | None = sha256_file(model_file) if model_file.is_file() else None
    mesh = load_mesh_cad_mm(model_file, process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.faces, dtype=np.int64)
    if not np.all(np.isfinite(verts)):
        raise ValueError(f"Mesh contains non-finite (NaN/Inf) vertices: {model_file}")
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    z_min_mm = float(bmin[2])

    resolved_qa = (
        qa_report
        if qa_report is not None
        else (None if is_sub_asset else _load_optional_qa(resolved_iter))
    )
    resolved_mat = normalize_material_id(
        material
        or (resolved_qa.material if resolved_qa is not None else None)
        or _load_optional_material(resolved_iter)
    )
    cal = load_calibration_profile(repo_root=resolved_root)
    face_colors_rgb = _extract_model_face_colors_rgb(model_file, mesh, cal)
    try:
        safe_deg, warn_deg = get_overhang_thresholds(resolved_mat, profile=cal)
        wall_target_mm = get_min_wall_mm(resolved_mat, profile=cal)
    except KeyError:
        safe_deg, warn_deg = (OVERHANG_PLA_SAFE_DEG, OVERHANG_PLA_WARN_MAX_DEG)
        wall_target_mm = WALL_TARGET_PLA_MM
    wall_hard_fail_mm, wall_warn_mm = resolve_wall_thresholds_mm(cal)

    header_h = _SHEET_HEADER_H
    pad = _SHEET_PAD
    w = max(960, sheet_width_px)
    h = max(640, sheet_height_px)
    col_w = (w - 3 * pad) // 2
    row_h = (h - header_h - 3 * pad) // 2
    inner_w = col_w - 4
    inner_h = row_h - 34

    renders_dir.mkdir(parents=True, exist_ok=True)
    proj_label = project_id or resolved_iter.name
    if is_sub_asset and clean_view_asset:
        proj_label = f"{proj_label} [{clean_view_asset}]"
    boxes = (
        (pad, header_h + pad, pad + col_w, header_h + pad + row_h),
        (2 * pad + col_w, header_h + pad, 2 * pad + 2 * col_w, header_h + pad + row_h),
        (pad, header_h + 2 * pad + row_h, pad + col_w, header_h + 2 * pad + 2 * row_h),
        (
            2 * pad + col_w,
            header_h + 2 * pad + row_h,
            2 * pad + 2 * col_w,
            header_h + 2 * pad + 2 * row_h,
        ),
    )

    # Incremental fast path: when extra_slices is requested and all 4 base sheets +
    # render_manifest.json already exist for this exact model_sha256, skip Playwright
    # and sheets 1-4 and render ONLY sheet5_targeted_slices.png (< 1 s).
    reusable_base = (
        _try_load_reusable_base_sheets(
            renders_dir,
            iteration=iteration,
            model_sha256=model_sha256,
            project_dir=project_dir,
        )
        if normalized_slices
        else None
    )
    use_incremental_fast_path = reusable_base is not None and (
        slices_only or backend != "playwright" or reusable_base[1] == "playwright_studio"
    )
    if use_incremental_fast_path and reusable_base is not None:
        base_artifacts, base_renderer = reusable_base
        manifold = build_manifold_safe(mesh)
        color_bodies, color_legend = _build_color_body_sources(
            model_file, verts, tris, face_colors_rgb, cal
        )
        if resolved_qa is not None:
            vol_cm3 = resolved_qa.volume_cm3
        elif manifold is not None:
            vol_cm3 = round(max(0.0, float(manifold.volume())) / 1000.0, 4)
        elif mesh.is_watertight:
            vol_cm3 = round(abs(float(mesh.volume)) / 1000.0, 4)
        else:
            vol_cm3 = 0.0
        meta_sub = (
            f"Project: {proj_label}  |  Iter: {iteration}  |  Material: {resolved_mat}  |  "
            f"BBox: {ext[0]:.1f}×{ext[1]:.1f}×{ext[2]:.1f} mm  |  Vol: {vol_cm3:.2f} cm³  |  "
            f"Tris: {len(tris):,}  |  Backend: {base_renderer}"
        )
        ctx_s5 = _SheetContext(
            mesh=mesh,
            verts=verts,
            tris=tris,
            face_colors_rgb=face_colors_rgb,
            bmin=bmin,
            bmax=bmax,
            ext=ext,
            z_min_mm=z_min_mm,
            vol_cm3=vol_cm3,
            material=resolved_mat,
            profile=cal,
            qa_report=resolved_qa,
            safe_deg=safe_deg,
            warn_deg=warn_deg,
            wall_target_mm=wall_target_mm,
            wall_hard_fail_mm=wall_hard_fail_mm,
            wall_warn_mm=wall_warn_mm,
            width=w,
            height=h,
            header_h=header_h,
            inner_w=inner_w,
            inner_h=inner_h,
            boxes=boxes,
            meta_sub=meta_sub,
            pw_captures=None,
            color_bodies=color_bodies,
            color_legend=color_legend,
        )
        max_workers = max(2, min(4, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            sheet5_img = _compose_sheet5_targeted_slices(
                ctx_s5,
                manifold,
                normalized_slices,
                executor=pool if len(normalized_slices) > 1 else None,
            )
        out_path = renders_dir / SHEET5_TARGETED_SLICES
        sw, sh, digest = _save_sheet(sheet5_img, out_path)
        sheet5_art = RenderSheetArtifact(
            name=SHEET5_TARGETED_SLICES,
            rel_path=_sheet_rel_path(out_path, SHEET5_TARGETED_SLICES, project_dir),
            sha256=digest,
            width_px=sw,
            height_px=sh,
            renderer="python_fallback",
        )
        manifest = RenderPackManifest(iteration=iteration, sheets=[*base_artifacts, sheet5_art])
        _write_render_manifest_disk(
            renders_dir,
            manifest=manifest,
            renderer_tag=base_renderer,
            model_sha256=model_sha256,
            normalized_slices=normalized_slices,
        )
        return manifest

    if backend == "playwright" and project_id is None:
        raise RuntimeError(
            "Playwright render backend requires project_id so 3D Studio can fetch "
            "iteration artifacts from the loopback asset server."
        )

    max_workers = max(2, min(6, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pw_future: Future[dict[str, Image.Image] | None] | None = None
        if backend in {"auto", "playwright"} and project_id is not None and pw_glb_url:
            asset_root, studio_dir, html_path = _resolve_playwright_paths(
                resolved_root, project_dir, studio_html_path
            )
            pw_scale_prop = "aa_battery" if float(ext[2]) > 60.0 else "coin_eur1"
            pw_future = pool.submit(
                try_playwright_captures,
                repo_root=asset_root,
                studio_dir=studio_dir,
                project_id=project_id,
                iteration=iteration,
                material=resolved_mat,
                asset_base_url=asset_base_url,
                studio_html_path=html_path,
                viewport_width=inner_w,
                viewport_height=inner_h,
                timeout_s=playwright_timeout_s,
                show_plate=True,
                scale_prop=pw_scale_prop,
                glb_rel_url=pw_glb_url,
            )

        manifold = build_manifold_safe(mesh)
        color_bodies, color_legend = _build_color_body_sources(
            model_file, verts, tris, face_colors_rgb, cal
        )
        if resolved_qa is not None:
            vol_cm3 = resolved_qa.volume_cm3
        elif manifold is not None:
            vol_cm3 = round(max(0.0, float(manifold.volume())) / 1000.0, 4)
        elif mesh.is_watertight:
            vol_cm3 = round(abs(float(mesh.volume)) / 1000.0, 4)
        else:
            vol_cm3 = 0.0

        base_ctx = _SheetContext(
            mesh=mesh,
            verts=verts,
            tris=tris,
            face_colors_rgb=face_colors_rgb,
            bmin=bmin,
            bmax=bmax,
            ext=ext,
            z_min_mm=z_min_mm,
            vol_cm3=vol_cm3,
            material=resolved_mat,
            profile=cal,
            qa_report=resolved_qa,
            safe_deg=safe_deg,
            warn_deg=warn_deg,
            wall_target_mm=wall_target_mm,
            wall_hard_fail_mm=wall_hard_fail_mm,
            wall_warn_mm=wall_warn_mm,
            width=w,
            height=h,
            header_h=header_h,
            inner_w=inner_w,
            inner_h=inner_h,
            boxes=boxes,
            meta_sub="",
            pw_captures=None,
            color_bodies=color_bodies,
            color_legend=color_legend,
        )

        sheets_to_save, renderer_tag = _compose_all_sheets_parallel(
            base_ctx,
            manifold,
            pw_future=pw_future,
            backend=backend,
            normalized_slices=normalized_slices,
            proj_label=proj_label,
            iteration=iteration,
            pool=pool,
        )

        if not normalized_slices:
            stale_sheet5 = renders_dir / SHEET5_TARGETED_SLICES
            if stale_sheet5.is_file():
                stale_sheet5.unlink(missing_ok=True)

        # Encode PNG bytes in parallel, then write atomically in deterministic sheet order
        encoded_futs = [
            (filename, pool.submit(_encode_sheet_png, sheet_img))
            for filename, sheet_img in sheets_to_save
        ]
        encoded_results = [(filename, fut.result()) for filename, fut in encoded_futs]

    artifacts: list[RenderSheetArtifact] = []
    for filename, (sw, sh, png_bytes, digest) in encoded_results:
        out_path = renders_dir / filename
        atomic_write_bytes(out_path, png_bytes)
        artifacts.append(
            RenderSheetArtifact(
                name=filename,
                rel_path=_sheet_rel_path(out_path, filename, project_dir),
                sha256=digest,
                width_px=sw,
                height_px=sh,
                renderer=renderer_tag,
            )
        )

    manifest = RenderPackManifest(iteration=iteration, sheets=artifacts)
    _write_render_manifest_disk(
        renders_dir,
        manifest=manifest,
        renderer_tag=renderer_tag,
        model_sha256=model_sha256,
        normalized_slices=normalized_slices,
    )
    return manifest


def generate_render_pack(
    project_dir: Path | str,
    iteration: str,
    *,
    model_path: Path | str | None = None,
    view_asset: str | None = None,
    material: str | None = None,
    qa_report: GeometryQAReport | None = None,
    asset_base_url: str | None = None,
    studio_html_path: Path | str | None = None,
    repo_root: Path | None = None,
    backend: Literal["auto", "playwright", "python"] = "auto",
    sheet_width_px: int = 1600,
    sheet_height_px: int = 1000,
    playwright_timeout_s: int = 45,
    extra_slices: Sequence[Mapping[str, Any]] | None = None,
    slices_only: bool = False,
) -> RenderPackManifest:
    """Generate diagnostic PNG sheets & ``render_manifest.json`` for an iteration."""
    resolved_project = Path(project_dir).resolve()
    iter_dir = get_iteration_dir(resolved_project, iteration)
    return generate_render_pack_for_iteration_dir(
        iter_dir,
        iteration=iteration,
        project_id=resolved_project.name,
        project_dir=resolved_project,
        repo_root=repo_root,
        model_path=model_path,
        view_asset=view_asset,
        material=material,
        qa_report=qa_report,
        asset_base_url=asset_base_url,
        studio_html_path=studio_html_path,
        backend=backend,
        sheet_width_px=sheet_width_px,
        sheet_height_px=sheet_height_px,
        playwright_timeout_s=playwright_timeout_s,
        extra_slices=extra_slices,
        slices_only=slices_only,
    )


__all__ = [
    "RENDER_MANIFEST_FILENAME",
    "RENDER_SHEET_NAMES",
    "SHEET5_TARGETED_SLICES",
    "ExtraSliceSpec",
    "generate_render_pack",
    "generate_render_pack_for_iteration_dir",
]
