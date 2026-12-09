"""Pre-conditioned isosurface extraction, pinned smoothing, and manifold3d hybrid post-processing.

Pipeline:
1. Pre-isosurface field conditioning: ``2x`` linear upsampling (``grid_mode=True``), light
   edge-replicated Gaussian smoothing, and calibrated Langelaar overhang re-projection on the
   upsampled grid (eliminating binary ``89.9°`` marching-cubes staircase facets).
2. Build-axis edge-replication padding + outer zero cap before ``mcubes.marching_cubes``
   (eliminating ``k = -1`` bed-band Z-lift on gray base voxels) followed by crisp planar
   build-axis trimming at exact ``[origin_b, origin_b + L_b]`` domain planes.
3. Optional top-and-bottom-pinned volume-preserving Taubin smoothing (preserving ``0`` thin-wall
   hard fails even on thin top crests).
4. Watertight ``manifold3d.Manifold`` repair (``build_manifold_with_repair``).
5. ``boolean_merge_with_interfaces`` (+ ``keep_in_meshes``, - ``keep_out_meshes``) and clean
   seating on ``Z_min = 0.0``.

Strictly zero eager ``pyamg``, ``PIL``, ``OCP``, or ``build123d`` imports (``build123d`` is only
imported lazily when loading a ``.step``/``.stp`` mesh region or interface file).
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
import scipy.ndimage as ndi
import shapely
import trimesh
from shapely.ops import unary_union
from trimesh import smoothing as trimesh_smoothing

from harness.contracts import CalibrationProfile, Vec3
from harness.io_atomic import atomic_write_bytes, sha256_file
from harness.mesh.export import (
    NON_DESIGN_STEP_FILENAME,
    MeshExportResult,
    export_mesh_iteration_artifacts,
    manifold_to_trimesh,
)
from harness.mesh.io import load_mesh_cad_mm
from harness.mesh.slicing import build_manifold_with_repair, cross_section_to_shapely
from harness.topopt.spec import (
    MeshRegion,
    RegionSpec,
    TopOptDependencyError,
    TopOptSpec,
    VoxelGrid,
)

TOPOPT_ORGANIC_STL = "topopt_organic.stl"
DEFAULT_UPSAMPLE_FACTOR = 2
DEFAULT_FIELD_GAUSSIAN_SIGMA = 1.4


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


def load_mesh_or_step_trimesh(
    path: Path | str,
    *,
    step_tolerance_mm: float = 0.1,
) -> trimesh.Trimesh:
    """Load an STL, 3MF, OBJ, GLB, GLTF, or STEP/STP solid into a CAD Z-up mm ``Trimesh``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Mesh/CAD file not found: {p}")
    ext = p.suffix.lower()
    if ext in {".step", ".stp"}:
        import build123d as bd

        shape = bd.import_step(str(p))
        raw_verts, raw_tris = shape.tessellate(float(step_tolerance_mm))
        if not raw_verts or not raw_tris:
            raise ValueError(f"STEP file tessellated to empty mesh: {p}")
        verts = np.array([(v.X, v.Y, v.Z) for v in raw_verts], dtype=np.float64)
        faces = np.array(raw_tris, dtype=np.int64)
        tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        if float(tm.volume) < 0.0:
            tm.invert()
        return tm
    tm = load_mesh_cad_mm(p, process=True)
    if float(tm.volume) < 0.0:
        tm.invert()
    return tm


def mask_points_in_mesh_region(
    pts: np.ndarray,
    region: MeshRegion,
    *,
    tol_xyz: tuple[float, float, float] = (1e-6, 1e-6, 1e-6),
) -> np.ndarray:
    """Exact zero-``rtree`` volumetric point containment mask for a CAD/mesh ``MeshRegion``."""
    n_pts = len(pts)
    mask = np.zeros(n_pts, dtype=bool)
    if n_pts == 0:
        return mask

    tm = load_mesh_or_step_trimesh(region.mesh_path)
    _, mf, _, is_mf, _ = build_manifold_with_repair(tm)
    if mf is None or not is_mf:
        raise ValueError(
            f"MeshRegion {region.mesh_path!r} could not be repaired to a watertight manifold"
        )

    bb = mf.bounding_box()
    dil = float(region.dilation_mm)
    pad_x = float(tol_xyz[0]) + dil
    pad_y = float(tol_xyz[1]) + dil
    pad_z = float(tol_xyz[2]) + dil

    x_lo, y_lo, z_lo = float(bb[0]), float(bb[1]), float(bb[2])
    x_hi, y_hi, z_hi = float(bb[3]), float(bb[4]), float(bb[5])
    if z_hi <= z_lo + 1e-9:
        return mask

    aabb_hit = (
        (pts[:, 0] >= x_lo - pad_x)
        & (pts[:, 0] <= x_hi + pad_x)
        & (pts[:, 1] >= y_lo - pad_y)
        & (pts[:, 1] <= y_hi + pad_y)
        & (pts[:, 2] >= z_lo - pad_z)
        & (pts[:, 2] <= z_hi + pad_z)
    )
    cand_idx = np.flatnonzero(aabb_hit)
    if len(cand_idx) == 0:
        return mask

    cand_pts = pts[cand_idx]
    z_eps = min(1e-4, 0.25 * (z_hi - z_lo))
    xy_pad = max(pad_x, pad_y, 1e-5)

    slice_cache: dict[float, Any] = {}

    def _slice_geom(z_val: float) -> Any:
        z_clamped = min(max(z_val, z_lo + z_eps), z_hi - z_eps)
        key = round(z_clamped, 6)
        if key not in slice_cache:
            slice_cache[key] = cross_section_to_shapely(mf.slice(z_clamped))
        return slice_cache[key]

    z_quant = np.round(cand_pts[:, 2], 5)
    uniq_z = np.unique(z_quant)

    if len(uniq_z) <= 256:
        for z_u in uniq_z:
            zf = float(z_u)
            probe_delta = max(pad_z, z_eps)
            probes = [zf]
            if pad_z > 1e-5 or abs(zf - z_lo) < 1e-3 or abs(zf - z_hi) < 1e-3:
                probes.extend([zf - probe_delta, zf + probe_delta])
            geoms = []
            for zp in probes:
                if zp < z_lo - pad_z - 1e-6 or zp > z_hi + pad_z + 1e-6:
                    continue
                g = _slice_geom(zp)
                if not g.is_empty:
                    geoms.append(g)
            if not geoms:
                continue
            poly = geoms[0] if len(geoms) == 1 else unary_union(geoms)
            poly = poly.buffer(xy_pad)
            if poly.is_empty:
                continue
            sub_local = np.flatnonzero(z_quant == z_u)
            sub_pts = cand_pts[sub_local]
            inside = shapely.contains_xy(poly, sub_pts[:, 0], sub_pts[:, 1])
            mask[cand_idx[sub_local[inside]]] = True
    else:
        n_bins = 128
        span_z = max(z_hi - z_lo, 1e-6)
        bin_w = span_z / float(n_bins)
        bin_ids = np.clip(
            np.floor((cand_pts[:, 2] - z_lo) / bin_w).astype(np.int64),
            0,
            n_bins - 1,
        )
        for bid in np.unique(bin_ids):
            zc = z_lo + (float(bid) + 0.5) * bin_w
            probes = [zc]
            if pad_z > 0.25 * bin_w:
                probes.extend([zc - pad_z, zc + pad_z])
            geoms = [g for zp in probes if not (g := _slice_geom(zp)).is_empty]
            if not geoms:
                continue
            poly = (geoms[0] if len(geoms) == 1 else unary_union(geoms)).buffer(xy_pad)
            if poly.is_empty:
                continue
            sub_local = np.flatnonzero(bin_ids == bid)
            sub_pts = cand_pts[sub_local]
            inside = shapely.contains_xy(poly, sub_pts[:, 0], sub_pts[:, 1])
            mask[cand_idx[sub_local[inside]]] = True

    return mask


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
    if region.kind == "mesh":
        return mask_points_in_mesh_region(pts, region, tol_xyz=(tol, tol, tol))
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
    upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
    gaussian_sigma: float = DEFAULT_FIELD_GAUSSIAN_SIGMA,
    reproject_overhang: bool = True,
) -> trimesh.Trimesh:
    """Extract watertight outward-wound Z-up mm isosurface from conditioned density field ``xi``.

    Conditioning pipeline eliminates binary marching-cubes ``89.9°`` horizontal step facets and
    ``k = -1`` bed-band Z-lift:
    1. ``upsample_factor``-x linear zoom (``grid_mode=True`` preserves exact voxel bounds).
    2. Light edge-replicated Gaussian smoothing (``mode="nearest"`` preserves solid walls/base).
    3. Langelaar overhang re-projection on the upsampled grid (when ``grid.overhang_filter``).
    4. Build-axis edge-replication padding (2 layers) + outer 1-layer zero cap so marching cubes
       extends vertically through both build-axis faces without lifting gray base voxels.
    5. Exact planar manifold trimming at ``[origin_b, origin_b + L_b]``.
    """
    mcubes = _import_mcubes()
    field = np.asarray(xi, dtype=np.float64)
    if field.shape != (grid.nx, grid.ny, grid.nz):
        raise ValueError(
            f"Density field shape {field.shape} does not match grid {(grid.nx, grid.ny, grid.nz)}"
        )
    up_factor = max(1, int(upsample_factor))
    conditioned = np.clip(field, 0.0, 1.0)
    if up_factor > 1:
        conditioned = np.clip(
            ndi.zoom(conditioned, zoom=up_factor, order=1, mode="nearest", grid_mode=True),
            0.0,
            1.0,
        )
    if gaussian_sigma > 0.0:
        conditioned = ndi.gaussian_filter(
            conditioned,
            sigma=float(gaussian_sigma),
            mode="nearest",
        )
    if reproject_overhang and grid.overhang_filter:
        from harness.topopt.solver import langelaar_overhang_forward

        conditioned, _ = langelaar_overhang_forward(
            conditioned,
            build_direction=grid.build_direction,
        )

    # Edge-replicate along build axis so gray k=0 / k=nk-1 voxels extend straight through
    # domain boundary planes before crisp planar trimming (eliminates bed-band Z-lift).
    build_axis = {"X": 0, "Y": 1, "Z": 2}[grid.build_direction[1]]
    rep_pad = 2
    edge_pad_width = tuple((rep_pad, rep_pad) if ax == build_axis else (0, 0) for ax in range(3))
    replicated = np.pad(conditioned, pad_width=edge_pad_width, mode="edge")
    padded = np.pad(replicated, pad_width=1, mode="constant", constant_values=0.0)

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

    # Exact coordinate map: transverse 0.5 -> origin; build-axis 0.5+rep_pad -> origin
    pitch_up = np.array([grid.dx_mm, grid.dy_mm, grid.dz_mm], dtype=np.float64) / float(up_factor)
    offsets = np.array(
        [0.5 + rep_pad if ax == build_axis else 0.5 for ax in range(3)],
        dtype=np.float64,
    )
    origin = np.array(grid.origin_mm, dtype=np.float64)
    verts_mm = (np.asarray(raw_verts, dtype=np.float64) - offsets) * pitch_up + origin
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

    # Crisp planar trimming at exact build-axis domain bounds [origin_b, origin_b + L_b]
    _rep_tm, mf, _is_wt, is_mf, _reps = build_manifold_with_repair(tm)
    if mf is not None and is_mf:
        b_min = float(origin[build_axis])
        b_max = b_min + float(grid.grid_extent_mm[build_axis])
        bb = mf.bounding_box()
        n_lo = np.zeros(3, dtype=np.float64)
        n_lo[build_axis] = 1.0
        n_hi = np.zeros(3, dtype=np.float64)
        n_hi[build_axis] = -1.0

        if float(bb[build_axis]) < b_min - 1e-6 and float(bb[build_axis + 3]) > b_min + 1e-4:
            trimmed_lo = mf.trim_by_plane(n_lo, b_min)
            if trimmed_lo.status() == manifold3d.Error.NoError and not trimmed_lo.is_empty():
                mf = trimmed_lo
                bb = mf.bounding_box()
        if float(bb[build_axis + 3]) > b_max + 1e-6 and float(bb[build_axis]) < b_max - 1e-4:
            trimmed_hi = mf.trim_by_plane(n_hi, -b_max)
            if trimmed_hi.status() == manifold3d.Error.NoError and not trimmed_hi.is_empty():
                mf = trimmed_hi
        tm = manifold_to_trimesh(mf)
        if float(tm.volume) < 0.0:
            tm.invert()

    return tm


def taubin_smooth_pinned(
    mesh: trimesh.Trimesh,
    *,
    spec: TopOptSpec,
    grid: VoxelGrid,
    iterations: int | None = None,
    lamb: float = 0.4,
    nu: float = -0.42,
) -> trimesh.Trimesh:
    """Apply gentle volume-preserving Taubin smoothing pinning bottom, top, and passive regions."""
    n_iters = spec.taubin_iterations if iterations is None else int(iterations)
    if n_iters <= 0:
        return mesh.copy()

    orig_verts = np.asarray(mesh.vertices, dtype=np.float64)
    build_axis = {"X": 0, "Y": 1, "Z": 2}[spec.build_direction[1]]
    build_pitch = (grid.dx_mm, grid.dy_mm, grid.dz_mm)[build_axis]
    bed_tol = 0.15 * build_pitch
    min_coord = float(orig_verts[:, build_axis].min())
    max_coord = float(orig_verts[:, build_axis].max())
    # Pin BOTH bottom bed face and top crest face so thin top crests never collapse into razor walls
    pinned = (orig_verts[:, build_axis] <= (min_coord + bed_tol)) | (
        orig_verts[:, build_axis] >= (max_coord - bed_tol)
    )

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
            # Keep vertices strictly within [min_coord, max_coord] along build axis
            verts_cur[:, build_axis] = np.clip(verts_cur[:, build_axis], min_coord, max_coord)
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
    elif non_design_step_bytes is not None:
        if not non_design_step_bytes:
            raise ValueError("non_design_step_bytes must not be empty")
        atomic_write_bytes(target_dir / NON_DESIGN_STEP_FILENAME, non_design_step_bytes)
    elif non_design_step_path is not None:
        src_step = Path(non_design_step_path)
        if not src_step.is_file():
            raise FileNotFoundError(f"non_design_step_path not found: {src_step}")
        dst_step = target_dir / NON_DESIGN_STEP_FILENAME
        if src_step.resolve() != dst_step.resolve():
            atomic_write_bytes(dst_step, src_step.read_bytes())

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
    "DEFAULT_FIELD_GAUSSIAN_SIGMA",
    "DEFAULT_UPSAMPLE_FACTOR",
    "TOPOPT_ORGANIC_STL",
    "PostprocessResult",
    "boolean_merge_with_interfaces",
    "extract_isosurface_mesh",
    "load_mesh_or_step_trimesh",
    "mask_points_in_mesh_region",
    "postprocess_topopt_result",
    "taubin_smooth_pinned",
]
