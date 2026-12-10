"""Pure-NumPy glTF 2.0 binary (``.glb``) serialization, inspection, and normalization.

Strictly free of ``build123d``, ``OCP``, and ``PIL`` so Track B/C mesh workflows
and topology optimization export valid Y-up meters ``preview.glb`` artifacts
without paying OpenCASCADE startup overhead.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import trimesh

from harness.config import GLB_UNITS, GLB_UP_AXIS
from harness.contracts import BRepFaceMeta, GlbAssetExtras
from harness.io_atomic import atomic_write_bytes
from harness.mesh.io import (
    cad_to_gltf_normals,
    cad_to_gltf_points,
    gltf_to_cad_points,
    load_mesh_file,
)

GLB_MAGIC: Final[bytes] = b"glTF"
GLB_VERSION: Final[int] = 2
CHUNK_TYPE_JSON: Final[bytes] = b"JSON"
CHUNK_TYPE_BIN: Final[bytes] = b"BIN\x00"


def hex_to_rgba_float(color_hex: str) -> tuple[float, float, float, float]:
    """Convert ``#RRGGBB`` or ``#RRGGBBAA`` hex string to normalized RGBA floats."""
    raw = color_hex.lstrip("#")
    r = int(raw[0:2], 16) / 255.0
    g = int(raw[2:4], 16) / 255.0
    b = int(raw[4:6], 16) / 255.0
    a = int(raw[6:8], 16) / 255.0 if len(raw) == 8 else 1.0
    return (r, g, b, a)


def compute_vertex_normals_from_tris(
    vertices: np.ndarray, triangles: np.ndarray
) -> np.ndarray:
    """Compute area-weighted per-vertex unit normals from triangles."""
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    acc = np.zeros_like(v, dtype=np.float64)
    if len(t) == 0:
        acc[:, 2] = 1.0
        return acc
    v0 = v[t[:, 0]]
    v1 = v[t[:, 1]]
    v2 = v[t[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(acc, t[:, 0], fn)
    np.add.at(acc, t[:, 1], fn)
    np.add.at(acc, t[:, 2], fn)
    lengths = np.linalg.norm(acc, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    acc = acc / safe
    zero_mask = lengths[:, 0] <= 1e-12
    if np.any(zero_mask):
        acc[zero_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return acc


def compute_creased_vertices_and_normals(
    vertices: np.ndarray,
    triangles: np.ndarray,
    crease_angle_deg: float = 35.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split vertices across sharp dihedral seams (> ``crease_angle_deg``) for crisp shading.

    Returns ``(out_vertices, out_normals, out_triangles)`` in CAD coordinates while
    preserving exact 0..T-1 triangle ordering. Smooth regions (dihedral <= ``crease_angle_deg``)
    stay welded with area-weighted smooth normals; sharp edges (e.g. 90-degree CAD faces
    joining organic TopOpt ribs) split cleanly to eliminate pillow shading.
    """
    v = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(t) == 0:
        empty_n = compute_vertex_normals_from_tris(v, t)
        return v.copy(), empty_n, np.empty((0, 3), dtype=np.uint32)

    if crease_angle_deg >= 180.0:
        return v.copy(), compute_vertex_normals_from_tris(v, t), t.astype(np.uint32)

    v0 = v[t[:, 0]]
    v1 = v[t[:, 1]]
    v2 = v[t[:, 2]]
    fa = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fa, axis=1, keepdims=True)
    safe_fl = np.where(fl > 1e-12, fl, 1.0)
    fn = np.where(fl > 1e-12, fa / safe_fl, np.array([0.0, 0.0, 1.0], dtype=np.float64))

    if crease_angle_deg <= 0.0:
        out_v = v[t.reshape(-1)].copy()
        out_n = np.repeat(fn, 3, axis=0)
        out_t = np.arange(len(out_v), dtype=np.uint32).reshape(-1, 3)
        return out_v, out_n, out_t

    vn = compute_vertex_normals_from_tris(v, t)
    n_tris = len(t)
    n_verts = len(v)
    flat_vid = t.reshape(-1)
    flat_tid = np.repeat(np.arange(n_tris, dtype=np.int64), 3)

    # Fast path: if every incident face at vertex u lies within crease_angle_deg / 2 of vn[u],
    # all incident face pairs are within crease_angle_deg by the spherical triangle inequality.
    corner_dots = np.sum(fn[flat_tid] * vn[flat_vid], axis=1)
    min_dot_per_vert = np.ones(n_verts, dtype=np.float64)
    np.minimum.at(min_dot_per_vert, flat_vid, corner_dots)

    cos_half = math.cos(math.radians(crease_angle_deg * 0.5))
    crease_vert_mask = min_dot_per_vert < (cos_half - 1e-9)
    if not np.any(crease_vert_mask):
        return v.copy(), vn, t.astype(np.uint32)

    cos_thr = math.cos(math.radians(crease_angle_deg))
    crease_corner_indices = np.flatnonzero(crease_vert_mask[flat_vid])
    crease_corner_vids = flat_vid[crease_corner_indices]
    order = np.argsort(crease_corner_vids, kind="mergesort")
    sorted_corners = crease_corner_indices[order]
    sorted_vids = crease_corner_vids[order]
    unique_vids, split_starts = np.unique(sorted_vids, return_index=True)

    out_tris_flat = flat_vid.astype(np.uint32, copy=True)
    out_norms = vn.copy()
    extra_verts: list[np.ndarray] = []
    extra_norms: list[np.ndarray] = []
    next_vid = n_verts

    n_groups = len(unique_vids)
    for g_idx in range(n_groups):
        vid = int(unique_vids[g_idx])
        s = int(split_starts[g_idx])
        e = int(split_starts[g_idx + 1]) if g_idx + 1 < n_groups else len(sorted_corners)
        c_slice = sorted_corners[s:e]
        t_slice = flat_tid[c_slice]

        u_fn = fn[t_slice]
        u_fa = fa[t_slice]
        compat = (u_fn @ u_fn.T) >= (cos_thr - 1e-9)

        # Compute per-corner smoothed normal over compatible incident faces and deduplicate
        assigned_norms: list[np.ndarray] = []
        assigned_vids: list[int] = []

        for local_i, corner_idx in enumerate(c_slice):
            acc = np.sum(u_fa[compat[local_i]], axis=0)
            norm_len = float(np.linalg.norm(acc))
            cn = acc / norm_len if norm_len > 1e-12 else u_fn[local_i]

            matched_vid: int | None = None
            for prev_n, prev_vid in zip(assigned_norms, assigned_vids, strict=True):
                if float(np.dot(cn, prev_n)) >= 0.999999:
                    matched_vid = prev_vid
                    break

            if matched_vid is None:
                if not assigned_vids:
                    matched_vid = vid
                    out_norms[vid] = cn
                else:
                    matched_vid = next_vid
                    next_vid += 1
                    extra_verts.append(v[vid])
                    extra_norms.append(cn)
                assigned_norms.append(cn)
                assigned_vids.append(matched_vid)

            out_tris_flat[int(corner_idx)] = np.uint32(matched_vid)

    if extra_verts:
        out_verts = np.vstack([v, np.asarray(extra_verts, dtype=np.float64)])
        out_norms = np.vstack([out_norms, np.asarray(extra_norms, dtype=np.float64)])
    else:
        out_verts = v.copy()

    return out_verts, out_norms, out_tris_flat.reshape(-1, 3)


def apply_z_band_colors_to_mesh(
    vertices: np.ndarray,
    normals: np.ndarray,
    triangles: np.ndarray,
    z_band_specs: Sequence[tuple[float, float, tuple[float, float, float, float]]],
    default_rgba: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign crisp per-triangle Z-band RGBA vertex colors, splitting vertices along band seams.

    ``z_band_specs`` is a sequence of ``(z_min_mm, z_max_mm, (r, g, b, a))``.
    Returns ``(out_vertices, out_normals, out_triangles, out_vertex_colors)``.
    """
    v = np.asarray(vertices, dtype=np.float64)
    n = np.asarray(normals, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.uint32).reshape(-1, 3)
    n_tris = len(t)

    if n_tris == 0 or not z_band_specs:
        cols = np.tile(np.asarray(default_rgba, dtype=np.float32), (len(v), 1))
        return v, n, t, cols

    tri_cz = np.mean(v[t, 2], axis=1)
    tri_color_idx = np.zeros(n_tris, dtype=np.int32)  # 0 == default
    palette = [np.asarray(default_rgba, dtype=np.float32)]
    sorted_bands = sorted(enumerate(z_band_specs), key=lambda item: (item[1][0], item[1][1]))
    max_band_top = max(b[1] for _, b in sorted_bands)

    for idx_pos, (_, (z_lo, z_hi, rgba)) in enumerate(sorted_bands, start=1):
        palette.append(np.asarray(rgba, dtype=np.float32))
        if z_hi >= max_band_top - 1e-9:
            mask = (tri_cz >= z_lo - 1e-6) & (tri_cz <= z_hi + 1e-6)
        else:
            mask = (tri_cz >= z_lo - 1e-6) & (tri_cz < z_hi - 1e-6)
        tri_color_idx[mask] = idx_pos

    unique_used = np.unique(tri_color_idx)
    if len(unique_used) == 1:
        cols = np.tile(palette[int(unique_used[0])], (len(v), 1))
        return v, n, t, cols

    # Un-weld only vertices shared across multiple Z-band color indices
    flat_vid = t.reshape(-1).astype(np.int64)
    flat_cidx = np.repeat(tri_color_idx, 3)
    n_verts = len(v)
    min_c = np.full(n_verts, np.iinfo(np.int32).max, dtype=np.int32)
    max_c = np.full(n_verts, -1, dtype=np.int32)
    np.minimum.at(min_c, flat_vid, flat_cidx)
    np.maximum.at(max_c, flat_vid, flat_cidx)

    palette_arr = np.vstack(palette)
    # Default vertex color for non-seam vertices
    vert_cidx = np.where(max_c >= 0, max_c, 0)
    out_cols = palette_arr[vert_cidx]
    seam_mask = (max_c >= 0) & (min_c != max_c)
    if not np.any(seam_mask):
        return v, n, t, out_cols

    out_tris_flat = t.reshape(-1).copy()
    seam_corners = np.flatnonzero(seam_mask[flat_vid])
    extra_v: list[np.ndarray] = []
    extra_n: list[np.ndarray] = []
    extra_c: list[np.ndarray] = []
    vid_color_map: dict[tuple[int, int], int] = {}
    first_color_for_vid: dict[int, int] = {}
    next_vid = n_verts

    for c_pos in seam_corners:
        vid = int(flat_vid[c_pos])
        cidx = int(flat_cidx[c_pos])
        if vid not in first_color_for_vid:
            first_color_for_vid[vid] = cidx
            vid_color_map[(vid, cidx)] = vid
            out_cols[vid] = palette_arr[cidx]
            continue
        key = (vid, cidx)
        mapped = vid_color_map.get(key)
        if mapped is None:
            mapped = next_vid
            next_vid += 1
            vid_color_map[key] = mapped
            extra_v.append(v[vid])
            extra_n.append(n[vid])
            extra_c.append(palette_arr[cidx])
        out_tris_flat[int(c_pos)] = np.uint32(mapped)

    if extra_v:
        out_v = np.vstack([v, np.asarray(extra_v, dtype=np.float64)])
        out_n = np.vstack([n, np.asarray(extra_n, dtype=np.float64)])
        out_cols = np.vstack([out_cols, np.asarray(extra_c, dtype=np.float32)])
    else:
        out_v = v
        out_n = n

    return out_v, out_n, out_tris_flat.reshape(-1, 3), out_cols


def write_glb_from_cad_arrays(
    vertices_cad_mm: np.ndarray,
    triangles: np.ndarray,
    normals_cad: np.ndarray | None,
    out_path: Path,
    extras: GlbAssetExtras,
    *,
    vertex_colors: np.ndarray | None = None,
    generator: str = "3d-harness-glb-exporter",
) -> Path:
    """Write a strict glTF 2.0 binary ``.glb`` (Y-up, meters) with exact ``asset.extras``.

    Preserves exact vertex and triangle ordering (1:1 with ``brep_faces``) and enforces
    4-byte alignment on both the JSON chunk (``0x20`` padding) and BIN chunk (``0x00`` padding).
    """
    verts_cad = np.asarray(vertices_cad_mm, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.uint32).reshape(-1, 3)
    if len(verts_cad) == 0 or len(tris) == 0:
        raise ValueError("Cannot serialize empty mesh to GLB")
    if not np.all(np.isfinite(verts_cad)):
        raise ValueError("Cannot serialize mesh with non-finite (NaN/Inf) vertices to GLB")

    if normals_cad is None:
        norms_cad = compute_vertex_normals_from_tris(verts_cad, tris)
    else:
        norms_cad = np.asarray(normals_cad, dtype=np.float64)

    pos_gltf = np.ascontiguousarray(cad_to_gltf_points(verts_cad), dtype="<f4")
    norm_gltf = np.ascontiguousarray(cad_to_gltf_normals(norms_cad), dtype="<f4")
    idx_flat = np.ascontiguousarray(tris.reshape(-1), dtype="<u4")

    bin_chunks: list[bytes] = []
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    byte_offset = 0

    def _append_view(raw_bytes: bytes, target: int) -> int:
        nonlocal byte_offset
        pad_len = (4 - (len(raw_bytes) % 4)) % 4
        padded = raw_bytes + (b"\x00" * pad_len)
        view_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": byte_offset,
                "byteLength": len(raw_bytes),
                "target": target,
            }
        )
        bin_chunks.append(padded)
        byte_offset += len(padded)
        return view_idx

    # 0: INDICES (ELEMENT_ARRAY_BUFFER = 34963, UNSIGNED_INT = 5125)
    idx_view = _append_view(idx_flat.tobytes(), target=34963)
    accessors.append(
        {
            "bufferView": idx_view,
            "byteOffset": 0,
            "componentType": 5125,
            "count": int(idx_flat.size),
            "type": "SCALAR",
            "min": [int(idx_flat.min())],
            "max": [int(idx_flat.max())],
        }
    )

    # 1: POSITION (ARRAY_BUFFER = 34962, FLOAT = 5126)
    pos_view = _append_view(pos_gltf.tobytes(), target=34962)
    accessors.append(
        {
            "bufferView": pos_view,
            "byteOffset": 0,
            "componentType": 5126,
            "count": len(pos_gltf),
            "type": "VEC3",
            "min": [float(x) for x in pos_gltf.min(axis=0)],
            "max": [float(x) for x in pos_gltf.max(axis=0)],
        }
    )

    # 2: NORMAL (ARRAY_BUFFER = 34962, FLOAT = 5126)
    norm_view = _append_view(norm_gltf.tobytes(), target=34962)
    accessors.append(
        {
            "bufferView": norm_view,
            "byteOffset": 0,
            "componentType": 5126,
            "count": len(norm_gltf),
            "type": "VEC3",
        }
    )

    attributes: dict[str, int] = {"POSITION": 1, "NORMAL": 2}
    base_color_factor = [0.85, 0.87, 0.90, 1.0]

    # Optional 3: COLOR_0 (VEC4 FLOAT)
    if vertex_colors is not None:
        colors_f32 = np.ascontiguousarray(vertex_colors, dtype="<f4")
        if colors_f32.shape != (len(verts_cad), 4):
            raise ValueError(
                f"vertex_colors must have shape ({len(verts_cad)}, 4), got {colors_f32.shape}"
            )
        if not np.all(np.isfinite(colors_f32)):
            raise ValueError("vertex_colors contains non-finite (NaN/Inf) values")
        col_view = _append_view(colors_f32.tobytes(), target=34962)
        accessors.append(
            {
                "bufferView": col_view,
                "byteOffset": 0,
                "componentType": 5126,
                "count": len(colors_f32),
                "type": "VEC4",
            }
        )
        attributes["COLOR_0"] = 3
        base_color_factor = [1.0, 1.0, 1.0, 1.0]

    bin_bytes = b"".join(bin_chunks)
    assert len(bin_bytes) % 4 == 0

    gltf_doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": generator,
            "extras": extras.model_dump(mode="json"),
        },
        "scene": 0,
        "scenes": [{"name": "harness_scene", "nodes": [0]}],
        "nodes": [{"name": "harness_model", "mesh": 0}],
        "materials": [
            {
                "name": "harness_pbr_default",
                "pbrMetallicRoughness": {
                    "baseColorFactor": base_color_factor,
                    "metallicFactor": 0.08,
                    "roughnessFactor": 0.45,
                },
                "doubleSided": False,
            }
        ],
        "meshes": [
            {
                "name": "harness_mesh",
                "primitives": [
                    {
                        "attributes": attributes,
                        "indices": 0,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_bytes)}],
    }

    json_raw = json.dumps(
        gltf_doc, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    json_pad = (4 - (len(json_raw) % 4)) % 4
    json_bytes = json_raw + (b" " * json_pad)

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_length)
    json_header = struct.pack("<I4s", len(json_bytes), CHUNK_TYPE_JSON)
    bin_header = struct.pack("<I4s", len(bin_bytes), CHUNK_TYPE_BIN)

    atomic_write_bytes(out_path, header + json_header + json_bytes + bin_header + bin_bytes)
    return out_path


def read_glb_json(glb_path: Path) -> dict[str, Any]:
    """Read and validate the binary glTF 2.0 container header and JSON chunk."""
    data = glb_path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"GLB file too small ({len(data)} bytes): {glb_path}")
    magic, version, total_length = struct.unpack_from("<4sII", data, 0)
    if magic != GLB_MAGIC:
        raise ValueError(f"Invalid GLB magic {magic!r} in {glb_path}")
    if version != GLB_VERSION:
        raise ValueError(f"Unsupported glTF version {version} in {glb_path}")
    if total_length != len(data):
        raise ValueError(
            f"GLB header length ({total_length}) != file size ({len(data)}) in {glb_path}"
        )
    chunk0_len, chunk0_type = struct.unpack_from("<I4s", data, 12)
    if chunk0_type != CHUNK_TYPE_JSON:
        raise ValueError(f"First GLB chunk must be JSON, got {chunk0_type!r}")
    if chunk0_len % 4 != 0:
        raise ValueError(f"JSON chunk length {chunk0_len} is not 4-byte aligned")
    if 20 + chunk0_len > len(data):
        raise ValueError(
            f"GLB JSON chunk length ({chunk0_len}) exceeds file size ({len(data)}) in {glb_path}"
        )
    json_slice = data[20 : 20 + chunk0_len]
    parsed = json.loads(json_slice.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("GLB JSON chunk did not decode to an object")
    return parsed


def read_glb_extras(glb_path: Path) -> GlbAssetExtras:
    """Parse and Pydantic-validate ``asset.extras`` from a ``preview.glb`` file."""
    doc = read_glb_json(glb_path)
    asset = doc.get("asset")
    if not isinstance(asset, dict) or "extras" not in asset:
        raise ValueError(f"Missing asset.extras in {glb_path}")
    return GlbAssetExtras.model_validate(asset["extras"])


def normalize_glb(
    source: Path | trimesh.Trimesh | tuple[np.ndarray, np.ndarray],
    out_path: Path,
    *,
    source_coords: Literal["cad_z_up_mm", "gltf_y_up_m"] = "cad_z_up_mm",
    target_height_mm: float | None = None,
    seat_on_bed: bool = False,
    normals_cad: np.ndarray | None = None,
    vertex_colors: np.ndarray | None = None,
    brep_faces: list[BRepFaceMeta] | None = None,
    source_format: str = "step",
    generator: str = "3d-harness-glb-exporter",
) -> GlbAssetExtras:
    """Normalize geometry into a strict glTF 2.0 Y-up meters ``.glb`` with ``asset.extras``.

    Supports:
    - Raw ``(vertices, triangles)`` arrays (preserving exact triangle ordering for ``brep_faces``).
    - A ``trimesh.Trimesh`` instance.
    - A mesh file path (``.glb``, ``.stl``, ``.3mf``, ``.obj``) — including Track B Y-up
      downloads when ``source_coords="gltf_y_up_m"``.
    """
    if isinstance(source, Path):
        loaded = load_mesh_file(source, process=False)
        verts_raw = np.asarray(loaded.vertices, dtype=np.float64)
        tris = np.asarray(loaded.faces, dtype=np.uint32)
    elif isinstance(source, trimesh.Trimesh):
        verts_raw = np.asarray(source.vertices, dtype=np.float64)
        tris = np.asarray(source.faces, dtype=np.uint32)
    else:
        verts_raw = np.asarray(source[0], dtype=np.float64)
        tris = np.asarray(source[1], dtype=np.uint32)

    if source_coords == "gltf_y_up_m":
        verts_cad = gltf_to_cad_points(verts_raw)
        norms_cad_resolved = None
    else:
        verts_cad = verts_raw.copy()
        norms_cad_resolved = normals_cad

    scale = 1.0
    if target_height_mm is not None:
        if target_height_mm <= 0:
            raise ValueError(f"target_height_mm must be positive, got {target_height_mm}")
        z_span = float(verts_cad[:, 2].max() - verts_cad[:, 2].min())
        if z_span > 1e-9:
            scale = target_height_mm / z_span
            verts_cad = verts_cad * scale

    z_shift = 0.0
    if seat_on_bed:
        z_shift = -float(verts_cad[:, 2].min())
        verts_cad[:, 2] += z_shift

    transformed_faces: list[BRepFaceMeta] = []
    for fm in brep_faces or []:
        if scale != 1.0 or z_shift != 0.0:
            cx, cy, cz = fm.center_cad_mm
            transformed_faces.append(
                fm.model_copy(
                    update={
                        "center_cad_mm": (cx * scale, cy * scale, cz * scale + z_shift),
                        "area_mm2": fm.area_mm2 * (scale * scale),
                    }
                )
            )
        else:
            transformed_faces.append(fm)

    bmin = verts_cad.min(axis=0)
    bmax = verts_cad.max(axis=0)
    bext = bmax - bmin

    extras = GlbAssetExtras(
        harness_up_axis=GLB_UP_AXIS,
        harness_units=GLB_UNITS,
        source_bbox_mm=(float(bext[0]), float(bext[1]), float(bext[2])),
        source_min_cad_mm=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        source_max_cad_mm=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        brep_faces=transformed_faces,
        triangle_count=len(tris),
        source_format=source_format,
    )

    write_glb_from_cad_arrays(
        vertices_cad_mm=verts_cad,
        triangles=tris,
        normals_cad=norms_cad_resolved,
        out_path=out_path,
        extras=extras,
        vertex_colors=vertex_colors,
        generator=generator,
    )
    return extras


__all__ = [
    "CHUNK_TYPE_BIN",
    "CHUNK_TYPE_JSON",
    "GLB_MAGIC",
    "GLB_VERSION",
    "apply_z_band_colors_to_mesh",
    "compute_creased_vertices_and_normals",
    "compute_vertex_normals_from_tris",
    "hex_to_rgba_float",
    "normalize_glb",
    "read_glb_extras",
    "read_glb_json",
    "write_glb_from_cad_arrays",
]
