"""Isosurface extraction, pinned Taubin smoothing, and manifold3d hybrid boolean post-processing.

Pipeline:
1. Zero-padded ``mcubes.marching_cubes(padded_rho, iso_level)`` with exact coordinate map
   ``(verts - 0.5) * (dx, dy, dz) + origin_mm`` (zero half-voxel shift).
2. Outward winding verification & floating dust component pruning.
3. Volume-preserving ``trimesh.smoothing.filter_taubin`` pinning build-bed & ``passive_solid``
   vertices (with automatic manifold-preserving fallback if smoothing introduces defects).
4. Watertight ``manifold3d.Manifold`` repair (``build_manifold_with_repair``).
5. ``boolean_merge_with_interfaces`` (+ ``keep_in_meshes``, - ``keep_out_meshes``) and clean
   seating on ``Z_min = 0.0`` (trimming any sub-zero overhang at ``Z = 0.0``).

Strictly zero ``pyamg``, ``PIL``, ``OCP``, or ``build123d`` imports.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import manifold3d
import numpy as np
import trimesh
from trimesh import smoothing as trimesh_smoothing

from harness.contracts import CalibrationProfile, Vec3
from harness.io_atomic import atomic_write_bytes, sha256_file
from harness.mesh.export import (
    MeshExportResult,
    export_mesh_iteration_artifacts,
    manifold_to_trimesh,
)
from harness.mesh.slicing import build_manifold_with_repair
from harness.topopt.spec import RegionSpec, TopOptDependencyError, TopOptSpec, VoxelGrid

TOPOPT_ORGANIC_STL = "topopt_organic.stl"


def _import_mcubes() -> Any:
    """Import ``mcubes`` (PyMCubes) lazily with clean ``TopOptDependencyError`` if missing."""
    try:
        import mcubes
    except ImportError as exc:
        raise TopOptDependencyError("mcubes") from exc
    return mcubes


@dataclass(frozen=True)
class PostprocessResult:
    """Result of marching-cubes extraction, smoothing, manifold boolean merge, and export."""

    organic_stl_path: Path
    organic_stl_sha256: str
    manifold: manifold3d.Manifold
    mesh: trimesh.Trimesh
    triangle_count: int
    is_watertight: bool
    is_manifold: bool
    bbox_mm: Vec3
    z_min_mm: float
    repairs_applied: list[str]
    mesh_export: MeshExportResult | None = None


def _points_in_region_mask(pts: np.ndarray, region: RegionSpec, tol: float) -> np.ndarray:
    if region.kind == "box":
        lo = region.min_mm
        hi = region.max_mm
        return (
            (pts[:, 0] >= lo[0] - tol)
            & (pts[:, 0] <= hi[0] + tol)
            & (pts[:, 1] >= lo[1] - tol)
            & (pts[:, 1] <= hi[1] + tol)
            & (pts[:, 2] >= lo[2] - tol)
            & (pts[:, 2] <= hi[2] + tol)
        )
    dx = pts[:, 0] - region.center_mm[0]
    dy = pts[:, 1] - region.center_mm[1]
    dz = pts[:, 2] - region.center_mm[2]
    h2 = 0.5 * region.height_mm + tol
    r_lim = region.radius_mm + tol
    if region.axis == "x":
        return (np.abs(dx) <= h2) & (dy * dy + dz * dz <= r_lim * r_lim)
    if region.axis == "y":
        return (np.abs(dy) <= h2) & (dx * dx + dz * dz <= r_lim * r_lim)
    return (np.abs(dz) <= h2) & (dx * dx + dy * dy <= r_lim * r_lim)


def extract_isosurface_mesh(
    xi: np.ndarray,
    grid: VoxelGrid,
    *,
    iso_level: float = 0.5,
    prune_dust_ratio: float = 0.01,
) -> trimesh.Trimesh:
    """Extract watertight outward-wound Z-up mm isosurface from 3D density field ``xi``."""
    mcubes = _import_mcubes()
    field = np.asarray(xi, dtype=np.float64)
    if field.shape != (grid.nx, grid.ny, grid.nz):
        raise ValueError(
            f"Density field shape {field.shape} does not match grid {(grid.nx, grid.ny, grid.nz)}"
        )

    # Zero-pad by 1 voxel on all 6 faces so outer domain faces close cleanly
    padded = np.pad(field, pad_width=1, mode="constant", constant_values=0.0)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*Setting the shape on a NumPy array has been deprecated.*",
            category=DeprecationWarning,
        )
        raw_verts, raw_faces = mcubes.marching_cubes(padded, float(iso_level))

    if len(raw_verts) == 0 or len(raw_faces) == 0:
        raise ValueError(
            f"Marching cubes at iso_level={iso_level} produced empty surface "
            f"(density range [{float(field.min()):.3f}, {float(field.max()):.3f}])"
        )

    # Exact coordinate mapping: padded index 0.5 -> origin_mm, index n + 0.5 -> origin_mm + n*d
    pitch = np.array([grid.dx_mm, grid.dy_mm, grid.dz_mm], dtype=np.float64)
    origin = np.array(grid.origin_mm, dtype=np.float64)
    verts_mm = (np.asarray(raw_verts, dtype=np.float64) - 0.5) * pitch + origin
    faces = np.asarray(raw_faces, dtype=np.int64)

    tm = trimesh.Trimesh(vertices=verts_mm, faces=faces, process=True)
    if len(tm.vertices) == 0 or len(tm.faces) == 0:
        raise ValueError("Isosurface mesh collapsed to empty geometry after vertex deduplication")

    # Enforce outward winding
    if float(tm.volume) < 0.0:
        tm.invert()
    with contextlib.suppress(ImportError, ModuleNotFoundError):
        trimesh.repair.fix_normals(tm)

    # Prune tiny disconnected floating dust speckles
    if prune_dust_ratio > 0.0:
        try:
            components = tm.split(only_watertight=False)
        except Exception:
            components = [tm]
        if len(components) > 1:
            vols = [abs(float(c.volume)) for c in components]
            total_vol = sum(vols)
            max_idx = int(np.argmax(vols))
            kept = [
                comp
                for idx, (comp, vol) in enumerate(zip(components, vols, strict=True))
                if idx == max_idx or (total_vol > 0.0 and vol >= prune_dust_ratio * total_vol)
            ]
            if kept:
                if len(kept) == 1:
                    tm = kept[0]
                else:
                    merged = trimesh.util.concatenate(kept)
                    assert isinstance(merged, trimesh.Trimesh)
                    tm = merged
                if float(tm.volume) < 0.0:
                    tm.invert()

    return tm


def taubin_smooth_pinned(
    mesh: trimesh.Trimesh,
    *,
    spec: TopOptSpec,
    grid: VoxelGrid,
    iterations: int | None = None,
    lamb: float = 0.5,
    nu: float = -0.53,
) -> trimesh.Trimesh:
    """Apply volume-preserving Taubin smoothing while pinning bed and ``passive_solid`` vertices."""
    n_iters = spec.taubin_iterations if iterations is None else int(iterations)
    if n_iters <= 0:
        return mesh.copy()

    orig_verts = np.asarray(mesh.vertices, dtype=np.float64)
    build_axis = {"X": 0, "Y": 1, "Z": 2}[spec.build_direction[1]]
    build_sign = 1 if spec.build_direction.startswith("+") else -1
    build_pitch = (grid.dx_mm, grid.dy_mm, grid.dz_mm)[build_axis]
    bed_tol = 0.15 * build_pitch
    if build_sign > 0:
        base_coord = float(orig_verts[:, build_axis].min())
        pinned = orig_verts[:, build_axis] <= (base_coord + bed_tol)
    else:
        base_coord = float(orig_verts[:, build_axis].max())
        pinned = orig_verts[:, build_axis] >= (base_coord - bed_tol)

    if spec.passive_solid:
        region_tol = 0.25 * min(grid.dx_mm, grid.dy_mm, grid.dz_mm)
        for ps in spec.passive_solid:
            pinned |= _points_in_region_mask(orig_verts, ps.region, region_tol)

    # Also pin vertices touching fixed_regions so mounting faces stay crisp and flat
    if spec.fixed_regions:
        fix_tol = 0.20 * min(grid.dx_mm, grid.dy_mm, grid.dz_mm)
        for fr in spec.fixed_regions:
            pinned |= _points_in_region_mask(orig_verts, fr.region, fix_tol)

    # Try full iterations, falling back cleanly if smoothing causes self-intersection
    candidates = [n_iters]
    if n_iters > 2:
        candidates.append(n_iters // 2)
    candidates.append(0)

    for cand_iters in candidates:
        if cand_iters == 0:
            return mesh.copy()
        tm = mesh.copy()
        for _ in range(cand_iters):
            trimesh_smoothing.filter_taubin(tm, lamb=lamb, nu=nu, iterations=1)
            verts_cur = np.asarray(tm.vertices, dtype=np.float64)
            verts_cur[pinned] = orig_verts[pinned]
            # Prevent unpinned bed-adjacent vertices from curling past the build base plane
            if build_sign > 0:
                past_bed = verts_cur[:, build_axis] < base_coord
            else:
                past_bed = verts_cur[:, build_axis] > base_coord
            if np.any(past_bed):
                verts_cur[past_bed, build_axis] = base_coord
            tm.vertices = verts_cur
        if float(tm.volume) < 0.0:
            tm.invert()
        _, mf, is_wt, is_mf, _ = build_manifold_with_repair(tm)
        if mf is not None and is_wt and is_mf:
            return tm

    return mesh.copy()


def _to_manifold(item: trimesh.Trimesh | manifold3d.Manifold) -> manifold3d.Manifold:
    if isinstance(item, manifold3d.Manifold):
        if item.status() != manifold3d.Error.NoError or item.is_empty():
            raise ValueError(f"Invalid manifold3d.Manifold input: status={item.status()}")
        return item
    _, mf, _, is_mf, _ = build_manifold_with_repair(item)
    if mf is None or not is_mf:
        raise ValueError("Failed to repair Trimesh into a valid watertight manifold3d.Manifold")
    return mf


def boolean_merge_with_interfaces(
    organic_manifold: manifold3d.Manifold,
    *,
    keep_in_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold] = (),
    keep_out_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold] = (),
    seat_on_bed: bool = True,
    trim_sub_zero: bool = True,
    trim_z_plane_mm: float = 0.0,
) -> manifold3d.Manifold:
    """Union ``keep_in_meshes``, subtract ``keep_out_meshes``, trim below base plane, seat Z=0."""
    result = _to_manifold(organic_manifold)

    for item in keep_in_meshes:
        result = result + _to_manifold(item)

    for item in keep_out_meshes:
        result = result - _to_manifold(item)

    if result.status() != manifold3d.Error.NoError or result.is_empty():
        raise ValueError(
            "Hybrid manifold boolean merge produced empty or invalid solid "
            f"(status={result.status()})"
        )

    bb = result.bounding_box()  # (min_x, min_y, min_z, max_x, max_y, max_z)
    z_min = float(bb[2])
    z_max = float(bb[5])

    # Trim any droop protrusion below the build base plane when solid spans across it
    trim_plane = float(trim_z_plane_mm)
    if trim_sub_zero and z_min < (trim_plane - 1e-5) and z_max > (trim_plane + 1e-4):
        result = result.trim_by_plane(np.array([0.0, 0.0, 1.0], dtype=np.float64), trim_plane)
        if result.status() != manifold3d.Error.NoError or result.is_empty():
            raise ValueError(
                f"Trimming sub-base geometry at Z = {trim_plane:g} produced an empty manifold"
            )
        bb = result.bounding_box()
        z_min = float(bb[2])

    if seat_on_bed and abs(z_min) > 1e-6:
        result = result.translate((0.0, 0.0, -z_min))

    return result


def postprocess_topopt_result(
    xi: np.ndarray,
    spec: TopOptSpec,
    grid: VoxelGrid,
    out_dir: Path | str,
    *,
    keep_in_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold] = (),
    keep_out_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold] = (),
    seat_on_bed: bool = True,
    export_iteration_artifacts: bool = False,
    profile: CalibrationProfile | None = None,
    non_design_step_path: Path | str | None = None,
    non_design_step_bytes: bytes | None = None,
) -> PostprocessResult:
    """Convert density field ``xi`` to watertight ``topopt_organic.stl`` (and optional 3MF/GLB)."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_iso = extract_isosurface_mesh(xi, grid, iso_level=spec.iso_level)
    smoothed = taubin_smooth_pinned(raw_iso, spec=spec, grid=grid)

    _repaired_tm, organic_mf, is_wt, is_mf, repairs = build_manifold_with_repair(smoothed)
    if organic_mf is None or not is_mf:
        # Fallback to unsmoothed raw isosurface if smoothing broke manifoldness
        _repaired_tm, organic_mf, is_wt, is_mf, repairs = build_manifold_with_repair(raw_iso)
    if organic_mf is None or not is_mf:
        raise RuntimeError(
            "Failed to construct watertight manifold3d.Manifold from TopOpt isosurface"
        )

    # Preserve full domain height when origin_mm[2] < 0; only trim droop below build base plane
    base_trim_z = min(0.0, float(grid.origin_mm[2]))
    merged_mf = boolean_merge_with_interfaces(
        organic_mf,
        keep_in_meshes=keep_in_meshes,
        keep_out_meshes=keep_out_meshes,
        seat_on_bed=seat_on_bed,
        trim_sub_zero=True,
        trim_z_plane_mm=base_trim_z,
    )
    final_tm = manifold_to_trimesh(merged_mf)
    if float(final_tm.volume) < 0.0:
        final_tm.invert()

    # Write binary topopt_organic.stl (Z-up mm, Z_min = 0.0)
    organic_stl_path = target_dir / TOPOPT_ORGANIC_STL
    stl_bytes = final_tm.export(file_type="stl")
    if isinstance(stl_bytes, str):
        stl_bytes = stl_bytes.encode("utf-8")
    atomic_write_bytes(organic_stl_path, bytes(stl_bytes))

    mesh_export_res: MeshExportResult | None = None
    if export_iteration_artifacts:
        mesh_export_res = export_mesh_iteration_artifacts(
            merged_mf,
            target_dir,
            material=spec.material_id,
            part_names=["topopt_organic"],
            seat_on_bed=seat_on_bed,
            source_format="topopt_mesh",
            profile=profile,
            non_design_step_path=non_design_step_path,
            non_design_step_bytes=non_design_step_bytes,
        )

    bounds = np.asarray(final_tm.bounds, dtype=np.float64)
    bext = bounds[1] - bounds[0]
    bbox_mm: Vec3 = (
        round(float(bext[0]), 4),
        round(float(bext[1]), 4),
        round(float(bext[2]), 4),
    )
    z_min_mm = round(float(bounds[0, 2]), 4)

    is_mf_valid = bool(
        merged_mf.status() == manifold3d.Error.NoError and not merged_mf.is_empty()
    )
    return PostprocessResult(
        organic_stl_path=organic_stl_path,
        organic_stl_sha256=sha256_file(organic_stl_path),
        manifold=merged_mf,
        mesh=final_tm,
        triangle_count=len(final_tm.faces),
        is_watertight=bool(final_tm.is_watertight or is_wt),
        is_manifold=is_mf_valid,
        bbox_mm=bbox_mm,
        z_min_mm=z_min_mm,
        repairs_applied=repairs,
        mesh_export=mesh_export_res,
    )


__all__ = [
    "TOPOPT_ORGANIC_STL",
    "PostprocessResult",
    "boolean_merge_with_interfaces",
    "extract_isosurface_mesh",
    "postprocess_topopt_result",
    "taubin_smooth_pinned",
]
