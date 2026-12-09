"""Pure-NumPy coordinate transforms and generic mesh loading (3MF, STL, GLB, GLTF, OBJ).

Strictly zero ``build123d`` / ``OCP`` / ``PIL`` dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lib3mf
import numpy as np
import trimesh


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
    finite_rows = np.all(np.isfinite(out), axis=1)
    valid_rows = finite_rows & (lengths[:, 0] > 1e-12)
    safe = np.where(valid_rows[:, None], lengths, 1.0)
    out = np.where(valid_rows[:, None], out / safe, np.array([0.0, 1.0, 0.0], dtype=np.float64))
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

    def _collect_obj(obj: Any, parent_m4: np.ndarray | None = None, depth: int = 0) -> None:
        nonlocal v_off
        if depth > 64:
            raise ValueError(f"3MF component nesting exceeds safety limit (64): {path}")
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
                _collect_obj(child, combined, depth + 1)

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

    stacked_verts = np.vstack(all_verts)
    if not np.all(np.isfinite(stacked_verts)):
        raise ValueError(f"3MF archive contains non-finite (NaN/Inf) vertices: {path}")

    return trimesh.Trimesh(
        vertices=stacked_verts,
        faces=np.vstack(all_tris),
        process=process,
    )


def load_mesh_file(path: Path | str, *, process: bool = True) -> trimesh.Trimesh:
    """Load ``.3mf`` (via ``lib3mf``), ``.stl``, ``.glb``, ``.gltf``, or ``.obj``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Mesh file not found: {p}")
    if p.suffix.lower() == ".3mf":
        return _load_3mf_trimesh(p, process=process)
    loaded = trimesh.load(str(p), force="mesh", process=process)
    mesh = loaded.to_mesh() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Mesh file contains no valid triangle geometry: {p}")
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if not np.all(np.isfinite(verts)):
        raise ValueError(f"Mesh file contains non-finite (NaN/Inf) vertices: {p}")
    return mesh


def load_mesh_cad_mm(path: Path | str, *, process: bool = True) -> trimesh.Trimesh:
    """Load a mesh file and normalize ``.glb``/``.gltf`` inputs into CAD Z-up millimeters."""
    p = Path(path)
    mesh = load_mesh_file(p, process=process)
    if p.suffix.lower() in {".glb", ".gltf"}:
        cad_verts = gltf_to_cad_points(np.asarray(mesh.vertices, dtype=np.float64))
        mesh = trimesh.Trimesh(
            vertices=cad_verts,
            faces=np.asarray(mesh.faces, dtype=np.int64),
            process=process,
        )
    return mesh


__all__ = [
    "cad_to_gltf_normals",
    "cad_to_gltf_points",
    "gltf_to_cad_points",
    "load_mesh_cad_mm",
    "load_mesh_file",
]
