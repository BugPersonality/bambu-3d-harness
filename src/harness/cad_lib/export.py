"""Deterministic Track A export pipeline: STEP, STL, Bambu 3MF, and glTF 2.0 GLB.

Enforces the frozen cross-stage coordinate contract:
- ``model.step``, ``model.3mf``, ``model.stl``: strictly CAD Z-up, millimeters, ``Z_min = 0.0``.
- ``preview.glb``: strictly glTF 2.0 Y-up, meters (``(x*0.001, z*0.001, -y*0.001)``),
  with exact ``asset.extras`` matching :class:`harness.contracts.GlbAssetExtras` and
  inclusive 0-based ``[first_tri, last_tri]`` B-Rep face ranges.
"""

from __future__ import annotations

import hashlib
import json
import struct
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import build123d as bd
import lib3mf
import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepLib import BRepLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Dir
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location

from harness.cad_lib.profiles import (
    get_ams_slot_config,
    get_default_ams_slot,
    load_calibration_profile,
    normalize_material_id,
)
from harness.config import (
    GLB_UNITS,
    GLB_UP_AXIS,
    MESH_DEFLECTION_MM,
    IterationFiles,
)
from harness.contracts import (
    BRepFaceMeta,
    CalibrationProfile,
    GlbAssetExtras,
    MaterialId,
)

GLB_MAGIC = b"glTF"
GLB_VERSION = 2
CHUNK_TYPE_JSON = b"JSON"
CHUNK_TYPE_BIN = b"BIN\x00"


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


def compute_file_sha256(path: Path) -> str:
    """Return lowercase 64-char SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cad_to_gltf_points(points_cad_mm: np.ndarray) -> np.ndarray:
    """Convert CAD Z-up millimeters ``(x, y, z)`` to glTF Y-up meters ``(x, z, -y) * 0.001``.

    The underlying linear map has determinant ``+1`` (proper ``-90°`` rotation around X),
    so right-handed triangle winding is preserved identically.
    """
    pts = np.asarray(points_cad_mm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points array, got shape {pts.shape}")
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = pts[:, 0] * 0.001
    out[:, 1] = pts[:, 2] * 0.001
    out[:, 2] = -pts[:, 1] * 0.001
    return out


def cad_to_gltf_normals(normals_cad: np.ndarray) -> np.ndarray:
    """Convert unit normals from CAD Z-up ``(nx, ny, nz)`` to glTF Y-up ``(nx, nz, -ny)``."""
    norms = np.asarray(normals_cad, dtype=np.float64)
    if norms.ndim != 2 or norms.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) normals array, got shape {norms.shape}")
    out = np.empty_like(norms, dtype=np.float64)
    out[:, 0] = norms[:, 0]
    out[:, 1] = norms[:, 2]
    out[:, 2] = -norms[:, 1]
    lengths = np.linalg.norm(out, axis=1, keepdims=True)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    out = out / safe
    # Fallback zero normals to +Y up so glTF normals remain strictly unit-length
    zero_mask = (lengths[:, 0] <= 1e-12)
    if np.any(zero_mask):
        out[zero_mask] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return out


def gltf_to_cad_points(points_gltf_m: np.ndarray) -> np.ndarray:
    """Inverse transform: glTF Y-up meters ``(X, Y, Z)`` -> CAD Z-up mm ``(X, -Z, Y) * 1000``."""
    pts = np.asarray(points_gltf_m, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points array, got shape {pts.shape}")
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = pts[:, 0] * 1000.0
    out[:, 1] = -pts[:, 2] * 1000.0
    out[:, 2] = pts[:, 1] * 1000.0
    return out


def _hex_to_rgba_float(color_hex: str) -> tuple[float, float, float, float]:
    raw = color_hex.lstrip("#")
    r = int(raw[0:2], 16) / 255.0
    g = int(raw[2:4], 16) / 255.0
    b = int(raw[4:6], 16) / 255.0
    a = int(raw[6:8], 16) / 255.0 if len(raw) == 8 else 1.0
    return (r, g, b, a)


def _compute_vertex_normals_from_tris(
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


def write_glb_from_cad_arrays(
    vertices_cad_mm: np.ndarray,
    triangles: np.ndarray,
    normals_cad: np.ndarray | None,
    out_path: Path,
    extras: GlbAssetExtras,
    *,
    vertex_colors: np.ndarray | None = None,
) -> Path:
    """Write a strict glTF 2.0 binary ``.glb`` (Y-up, meters) with exact ``asset.extras``.

    Preserves exact vertex and triangle ordering (1:1 with ``brep_faces``) and enforces
    4-byte alignment on both the JSON chunk (``0x20`` padding) and BIN chunk (``0x00`` padding).
    """
    verts_cad = np.asarray(vertices_cad_mm, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.uint32).reshape(-1, 3)
    if len(verts_cad) == 0 or len(tris) == 0:
        raise ValueError("Cannot serialize empty mesh to GLB")

    if normals_cad is None:
        norms_cad = _compute_vertex_normals_from_tris(verts_cad, tris)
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
            "generator": "3d-harness-occt-glb-exporter",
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

    json_raw = json.dumps(gltf_doc, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    json_pad = (4 - (len(json_raw) % 4)) % 4
    json_bytes = json_raw + (b" " * json_pad)

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<4sII", GLB_MAGIC, GLB_VERSION, total_length)
    json_header = struct.pack("<I4s", len(json_bytes), CHUNK_TYPE_JSON)
    bin_header = struct.pack("<I4s", len(bin_bytes), CHUNK_TYPE_BIN)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + json_header + json_bytes + bin_header + bin_bytes)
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


def _load_3mf_trimesh(path: Path, *, process: bool = True) -> trimesh.Trimesh:
    """Load a ``.3mf`` file via native C++ ``lib3mf`` into a ``trimesh.Trimesh`` (mm)."""
    wrapper = lib3mf.get_wrapper()
    model = wrapper.CreateModel()
    reader = model.QueryReader("3mf")
    reader.ReadFromFile(str(path))

    unit = model.GetUnit()
    unit_scale = {
        lib3mf.ModelUnit.MicroMeter: 0.001,
        lib3mf.ModelUnit.MilliMeter: 1.0,
        lib3mf.ModelUnit.CentiMeter: 10.0,
        lib3mf.ModelUnit.Inch: 25.4,
        lib3mf.ModelUnit.Foot: 304.8,
        lib3mf.ModelUnit.Meter: 1000.0,
    }.get(unit, 1.0)

    all_verts: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    v_off = 0

    def _mat_to_4x4(mat: Any) -> np.ndarray:
        m = np.eye(4, dtype=np.float64)
        for r in range(4):
            for c in range(3):
                m[r, c] = float(mat.Fields[r][c])
        return m

    def _collect_obj(obj: Any, parent_m4: np.ndarray | None = None) -> None:
        nonlocal v_off
        if obj.IsMeshObject():
            mo = model.GetMeshObjectByID(obj.GetResourceID())
            verts_raw = mo.GetVertices()
            tris_raw = mo.GetTriangleIndices()
            if not verts_raw or not tris_raw:
                return
            pts = np.array(
                [[v.Coordinates[0], v.Coordinates[1], v.Coordinates[2]] for v in verts_raw],
                dtype=np.float64,
            )
            flip_winding = False
            if parent_m4 is not None:
                pts = pts @ parent_m4[:3, :3] + parent_m4[3, :3]
                if float(np.linalg.det(parent_m4[:3, :3])) < 0.0:
                    flip_winding = True
            if unit_scale != 1.0:
                pts = pts * unit_scale
            tri_rows = [
                [t.Indices[0], t.Indices[2], t.Indices[1]]
                if flip_winding
                else [t.Indices[0], t.Indices[1], t.Indices[2]]
                for t in tris_raw
            ]
            tris = np.array(tri_rows, dtype=np.int64) + v_off
            all_verts.append(pts)
            all_tris.append(tris)
            v_off += len(pts)
        elif obj.IsComponentsObject():
            co = model.GetComponentsObjectByID(obj.GetResourceID())
            for i in range(co.GetComponentCount()):
                comp = co.GetComponent(i)
                child = comp.GetObjectResource()
                cm = _mat_to_4x4(comp.GetTransform()) if comp.HasTransform() else None
                if parent_m4 is not None and cm is not None:
                    combined: np.ndarray | None = cm @ parent_m4
                else:
                    combined = cm if cm is not None else parent_m4
                _collect_obj(child, combined)

    it = model.GetBuildItems()
    while it.MoveNext():
        bi = it.GetCurrent()
        obj = bi.GetObjectResource()
        m4 = _mat_to_4x4(bi.GetObjectTransform()) if bi.HasObjectTransform() else None
        _collect_obj(obj, m4)

    if not all_verts:
        mo_it = model.GetMeshObjects()
        while mo_it.MoveNext():
            _collect_obj(mo_it.GetCurrent(), None)

    if not all_verts or not all_tris:
        raise ValueError(f"3MF archive contains no mesh geometry: {path}")

    return trimesh.Trimesh(
        vertices=np.vstack(all_verts),
        faces=np.vstack(all_tris),
        process=process,
    )


def load_mesh_file(path: Path | str, *, process: bool = True) -> trimesh.Trimesh:
    """Load ``.3mf`` (via ``lib3mf``), ``.stl``, ``.glb``, or ``.obj`` into ``trimesh.Trimesh``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Mesh file not found: {p}")
    if p.suffix.lower() == ".3mf":
        return _load_3mf_trimesh(p, process=process)
    loaded = trimesh.load(str(p), force="mesh", process=process)
    mesh = loaded.to_mesh() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Mesh file contains no valid triangle geometry: {p}")
    return mesh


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
) -> GlbAssetExtras:
    """Normalize geometry into a strict glTF 2.0 Y-up meters ``.glb`` with ``asset.extras``.

    Supports:
    - Raw ``(vertices, triangles)`` arrays from native OCCT tessellation (preserving exact
      triangle ordering for ``brep_faces``).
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
    )
    return extras


def _inject_bambu_3mf_metadata(
    threemf_path: Path,
    part_names: list[str],
    part_slots: list[int],
    profile: CalibrationProfile,
) -> None:
    """Inject Bambu Studio ``Metadata/model_settings.config`` & ``project_settings.config``."""
    with zipfile.ZipFile(threemf_path, "r") as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}

    model_xml = entries.get("3D/3dmodel.model")
    if model_xml is None:
        return

    root = ET.fromstring(model_xml)
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    build_items = root.findall(".//m:build/m:item", ns)
    object_ids = [item.attrib["objectid"] for item in build_items if "objectid" in item.attrib]
    if not object_ids:
        mesh_objects = [
            obj.attrib["id"]
            for obj in root.findall(".//m:resources/m:object", ns)
            if obj.find("m:mesh", ns) is not None and "id" in obj.attrib
        ]
        object_ids = mesh_objects

    # Build Metadata/model_settings.config
    cfg_root = ET.Element("config")
    for idx, obj_id in enumerate(object_ids):
        name = part_names[idx] if idx < len(part_names) else f"part_{idx}"
        slot = part_slots[idx] if idx < len(part_slots) else 1
        obj_el = ET.SubElement(cfg_root, "object", {"id": str(obj_id)})
        ET.SubElement(obj_el, "metadata", {"key": "name", "value": name})
        ET.SubElement(obj_el, "metadata", {"key": "extruder", "value": str(slot)})
        part_el = ET.SubElement(
            obj_el, "part", {"id": str(obj_id), "subtype": "normal_part"}
        )
        ET.SubElement(part_el, "metadata", {"key": "name", "value": name})
        ET.SubElement(part_el, "metadata", {"key": "extruder", "value": str(slot)})

    plate_el = ET.SubElement(cfg_root, "plate")
    ET.SubElement(plate_el, "metadata", {"key": "plater_id", "value": "1"})
    ET.SubElement(plate_el, "metadata", {"key": "plater_name", "value": "plate_1"})
    for idx, obj_id in enumerate(object_ids):
        inst_el = ET.SubElement(plate_el, "model_instance")
        ET.SubElement(inst_el, "metadata", {"key": "object_id", "value": str(obj_id)})
        ET.SubElement(inst_el, "metadata", {"key": "instance_id", "value": str(idx)})

    ET.indent(cfg_root, space="  ")
    model_settings_bytes = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        + ET.tostring(cfg_root, encoding="utf-8")
    )

    # Build Metadata/project_settings.config (P2S frozen defaults)
    slot_types: list[str] = []
    slot_colors: list[str] = []
    for slot_cfg in sorted(profile.ams_slots, key=lambda s: s.slot):
        mat_label = "PETG-CF" if "petg" in slot_cfg.material_id.lower() else "PLA"
        slot_types.append(mat_label)
        slot_colors.append(slot_cfg.color_hex)

    project_settings = {
        "printer_model": profile.printer_model,
        "nozzle_diameter": [f"{profile.nozzle_diameter_mm:.1f}"],
        "curr_bed_type": "Textured PEI Plate",
        "xy_hole_compensation": f"{profile.xy_hole_compensation_mm:.2f}",
        "xy_contour_compensation": f"{profile.xy_contour_compensation_mm:.2f}",
        "elefant_foot_compensation": f"{profile.elefant_foot_compensation_mm:.2f}",
        "sparse_infill_pattern": profile.default_infill_pattern,
        "sparse_infill_density": f"{profile.default_infill_density_pct}%",
        "flush_multiplier": f"{profile.flush_multiplier:.2f}",
        "filament_type": slot_types or ["PLA"],
        "filament_colour": slot_colors or ["#F4D03F"],
    }
    project_settings_bytes = json.dumps(project_settings, indent=2).encode("utf-8")

    entries["Metadata/model_settings.config"] = model_settings_bytes
    entries["Metadata/project_settings.config"] = project_settings_bytes

    with zipfile.ZipFile(threemf_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in entries.items():
            zout.writestr(name, data)


def export_iteration_artifacts(
    shape: bd.Shape | Sequence[bd.Shape],
    out_dir: Path | str,
    material: str | MaterialId = MaterialId.PLA_BASIC,
    *,
    part_slots: Sequence[int] | None = None,
    part_materials: Sequence[str | MaterialId] | None = None,
    linear_deflection: float = MESH_DEFLECTION_MM,
    angular_deflection: float = 0.05,
    seat_on_bed: bool = True,
    center_xy: bool = False,
    profile: CalibrationProfile | None = None,
) -> ExportResult:
    """Export canonical Track A artifacts to ``out_dir``: STEP, STL, Bambu 3MF, and GLB.

    - ``model.step``, ``model.stl``, ``model.3mf`` are strictly Z-up millimeters
      (seated flat at ``Z_min = 0.0`` when ``seat_on_bed=True``).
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
    dx = -0.5 * (bb.min.X + bb.max.X) if center_xy else 0.0
    dy = -0.5 * (bb.min.Y + bb.max.Y) if center_xy else 0.0
    dz = -bb.min.Z if seat_on_bed else 0.0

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
        if not (1 <= slot <= 4):
            raise ValueError(f"AMS slot index must be in 1..4, got {slot}")
        resolved_slots.append(slot)

        if part_materials and idx < len(part_materials):
            p_mat = normalize_material_id(part_materials[idx])
        else:
            try:
                p_mat = normalize_material_id(get_ams_slot_config(slot, profile=cal).material_id)
            except KeyError:
                p_mat = base_mat
        resolved_materials.append(p_mat)

        color_hex: str | None = None
        try:
            color_hex = get_ams_slot_config(slot, profile=cal).color_hex
        except KeyError:
            color_hex = None
        resolved_colors.append(color_hex)

        if color_hex is not None and getattr(shifted, "color", None) is None:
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

    # 3. High-res multi-body 3MF (Z-up, mm) + Bambu Studio metadata
    mesher = bd.Mesher()
    for item in items:
        mesher.add_shape(
            item,
            linear_deflection=linear_deflection,
            angular_deflection=angular_deflection,
        )
    mesher.write(str(threemf_path))
    _inject_bambu_3mf_metadata(threemf_path, part_names, resolved_slots, cal)

    # 4. Native C++ OCCT tessellation -> glTF 2.0 preview.glb (Y-up, m, brep_faces)
    tess = tessellate_brep_shape(
        items,
        linear_deflection=linear_deflection,
        angular_deflection=angular_deflection,
        part_materials=resolved_materials,
        part_colors_hex=resolved_colors if len(items) > 1 or any(resolved_colors) else None,
    )
    glb_extras = normalize_glb(
        (tess.vertices_cad_mm, tess.triangles),
        glb_path,
        source_coords="cad_z_up_mm",
        normals_cad=tess.normals_cad,
        vertex_colors=tess.vertex_colors,
        brep_faces=tess.brep_faces,
        source_format="step",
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
        triangle_count=len(tess.triangles),
        glb_extras=glb_extras,
    )


__all__ = [
    "BRepTessellation",
    "ExportResult",
    "cad_to_gltf_normals",
    "cad_to_gltf_points",
    "compute_file_sha256",
    "export_iteration_artifacts",
    "gltf_to_cad_points",
    "load_mesh_file",
    "normalize_glb",
    "read_glb_extras",
    "read_glb_json",
    "tessellate_brep_shape",
    "write_glb_from_cad_arrays",
]
