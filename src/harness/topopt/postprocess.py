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
from dataclasses import dataclass, field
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
    BuildDirection,
    FixedRegion,
    LoadCase,
    MeshRegion,
    PostprocessOptions,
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
    overhang_area_pct: float = 0.0
    max_overhang_deg: float = 0.0
    component_count: int = 1
    dropped_island_count: int = 0
    bc_connected: bool | None = None
    warnings: list[str] = field(default_factory=list)


def compute_mesh_overhang_metrics(
    mesh: trimesh.Trimesh,
    *,
    build_direction: BuildDirection = "+Z",
    safe_angle_deg: float = 45.0,
    bed_band_mm: float = 0.25,
) -> tuple[float, float]:
    """Return ``(overhang_area_pct, max_overhang_deg)`` excluding bed-contact faces.

    Uses the same outward-normal convention as Tier 1 Geometry QA:
    ``theta = degrees(arcsin(clamp(-(n . build_up), 0, 1)))``.
    """
    if len(mesh.faces) == 0:
        return (0.0, 0.0)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)

    valid_area = areas > 1e-8
    total_area = float(np.sum(areas[valid_area]))
    if total_area <= 0.0:
        return (0.0, 0.0)

    build_axis = {"X": 0, "Y": 1, "Z": 2}[build_direction[1]]
    build_sign = 1.0 if build_direction.startswith("+") else -1.0
    n_build = build_sign * normals[:, build_axis]

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    if build_sign > 0.0:
        above_bed = centroids[:, build_axis] > (float(bounds[0, build_axis]) + float(bed_band_mm))
    else:
        above_bed = centroids[:, build_axis] < (float(bounds[1, build_axis]) - float(bed_band_mm))

    downward = valid_area & above_bed & (n_build < -1e-6)
    if not np.any(downward):
        return (0.0, 0.0)

    angles_deg = np.degrees(np.arcsin(np.clip(-n_build[downward], 0.0, 1.0)))
    over_mask = angles_deg > float(safe_angle_deg)
    over_area = float(np.sum(areas[downward][over_mask]))
    overhang_pct = round(min(100.0, 100.0 * over_area / total_area), 3)
    max_deg = round(float(np.max(angles_deg)), 2)
    return (overhang_pct, max_deg)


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


def _upsample_bool_mask(mask: np.ndarray, up_factor: int) -> np.ndarray:
    """Exact nearest-neighbor integer upsampling matching ``ndi.zoom(..., grid_mode=True)``."""
    arr = np.asarray(mask, dtype=bool)
    if up_factor <= 1:
        return arr.copy()
    return np.repeat(
        np.repeat(np.repeat(arr, up_factor, axis=0), up_factor, axis=1),
        up_factor,
        axis=2,
    )


def _rasterize_keep_in_meshes_to_grid(
    keep_in_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold],
    *,
    origin_mm: np.ndarray,
    pitch_mm: np.ndarray,
    shape: tuple[int, int, int],
) -> np.ndarray:
    """Rasterize CAD ``keep_in_meshes`` into an exact boolean mask on the upsampled grid."""
    nx, ny, nz = shape
    dx, dy, dz = float(pitch_mm[0]), float(pitch_mm[1]), float(pitch_mm[2])
    ox, oy, oz = float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2])
    xs = ox + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = oy + (np.arange(ny, dtype=np.float64) + 0.5) * dy
    zs = oz + (np.arange(nz, dtype=np.float64) + 0.5) * dz

    cad_mask = np.zeros(shape, dtype=bool)
    for item in keep_in_meshes:
        mf = _to_manifold(item)
        bb = mf.bounding_box()
        x_lo, y_lo, z_lo = float(bb[0]), float(bb[1]), float(bb[2])
        x_hi, y_hi, z_hi = float(bb[3]), float(bb[4]), float(bb[5])
        if z_hi <= z_lo + 1e-9:
            continue

        i_idx = np.flatnonzero((xs >= x_lo - 1e-6) & (xs <= x_hi + 1e-6))
        j_idx = np.flatnonzero((ys >= y_lo - 1e-6) & (ys <= y_hi + 1e-6))
        k_idx = np.flatnonzero((zs >= z_lo - 1e-6) & (zs <= z_hi + 1e-6))
        if len(k_idx) == 0:
            z_mid = 0.5 * (z_lo + z_hi)
            nearest_k = int(np.argmin(np.abs(zs - z_mid)))
            if abs(float(zs[nearest_k]) - z_mid) <= 0.5 * dz + 1e-6:
                k_idx = np.array([nearest_k], dtype=np.intp)
        if len(i_idx) == 0 or len(j_idx) == 0 or len(k_idx) == 0:
            continue

        i0, i1 = int(i_idx[0]), int(i_idx[-1]) + 1
        j0, j1 = int(j_idx[0]), int(j_idx[-1]) + 1
        gx2, gy2 = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
        gx_flat = gx2.ravel()
        gy_flat = gy2.ravel()

        z_eps = min(1e-4, 0.25 * (z_hi - z_lo))
        for k_raw in k_idx:
            iz = int(k_raw)
            zc = min(max(float(zs[iz]), z_lo + z_eps), z_hi - z_eps)
            poly = cross_section_to_shapely(mf.slice(zc), simplify_tol=0.005)
            if poly.is_empty:
                continue
            poly_buf = poly.buffer(1e-4)
            if poly_buf.is_empty:
                continue
            inside = shapely.contains_xy(poly_buf, gx_flat, gy_flat).reshape(i1 - i0, j1 - j0)
            cad_mask[i0:i1, j0:j1, iz] |= inside

    return cad_mask


def apply_sdf_interface_collar(
    conditioned: np.ndarray,
    *,
    pitch_mm: tuple[float, float, float] | np.ndarray,
    iso_level: float,
    smooth_interface_transition_mm: float,
    cad_mask: np.ndarray,
    void_mask: np.ndarray | None = None,
    raw_field: np.ndarray | None = None,
) -> np.ndarray:
    """Blend organic density field into CAD keep-in mounts with a polynomial ``smin`` SDF collar.

    Computes physical-mm signed distance fields ``d_org`` (strictly from organic-only voxels
    outside ``cad_mask``, using unblurred ``raw_field`` when supplied so Gaussian bleed inside
    CAD bores cannot masquerade as organic material) and ``d_cad`` via Euclidean distance
    transforms, applies Inigo Quilez's C¹ quadratic polynomial smooth-minimum union with radius
    ``k = smooth_interface_transition_mm`` strictly in the concave junction collar
    (``|d_cad - d_org| < k``), and maps back to ``[0, 1]`` preserving exact ``iso_level`` zero
    crossing while honoring ``void_mask`` keep-out cavities.
    """
    k = float(smooth_interface_transition_mm)
    if k <= 1e-6 or not np.any(cad_mask):
        return conditioned

    org_src = conditioned if raw_field is None else raw_field
    org_inside = org_src >= float(iso_level)
    org_only = org_inside & (~cad_mask)
    if not np.any(org_only):
        return conditioned

    pitch_arr = np.asarray(pitch_mm, dtype=np.float64)
    sampling = (float(pitch_arr[0]), float(pitch_arr[1]), float(pitch_arr[2]))
    h_char = float(np.cbrt(sampling[0] * sampling[1] * sampling[2]))
    half_h = 0.5 * h_char

    d_cad_out = np.asarray(
        ndi.distance_transform_edt(~cad_mask, sampling=sampling), dtype=np.float64
    )
    d_cad_in = np.asarray(
        ndi.distance_transform_edt(cad_mask, sampling=sampling), dtype=np.float64
    )
    d_cad = np.where(cad_mask, -(d_cad_in - half_h), d_cad_out - half_h)

    # Reject coarse-grid staircase fringes clinging to curved CAD mount walls/bores while
    # keeping genuine protruding organic struts intact all the way to the CAD interface.
    fringe_tol = max(2.2 * h_char, 1.5)
    org_seed = org_only & (d_cad_out > fringe_tol)
    if not np.any(org_seed):
        return conditioned
    d_to_seed = np.asarray(
        ndi.distance_transform_edt(~org_seed, sampling=sampling), dtype=np.float64
    )
    org_clean = org_only & (d_to_seed <= fringe_tol + 0.75 * h_char)
    if not np.any(org_clean):
        return conditioned

    d_org_out = np.asarray(
        ndi.distance_transform_edt(~org_clean, sampling=sampling), dtype=np.float64
    )
    d_org_in = np.asarray(
        ndi.distance_transform_edt(org_clean, sampling=sampling), dtype=np.float64
    )
    d_org = np.where(org_clean, -(d_org_in - half_h), d_org_out - half_h)

    # Quadratic polynomial smooth-minimum union between organic-only field and CAD keep-in mount:
    # identical to min(d_org, d_cad) wherever |d_cad - d_org| >= k (zero bloat on exposed CAD faces)
    h_blend = np.clip(0.5 + 0.5 * (d_cad - d_org) / k, 0.0, 1.0)
    d_smin = d_cad * (1.0 - h_blend) + d_org * h_blend - k * h_blend * (1.0 - h_blend)
    collar_gain = np.minimum(d_org, d_cad) - d_smin

    # Map smooth-minimum SDF back to [0, 1] with exact d_smin == 0 -> iso_level
    sigma_w = max(0.75 * h_char, 0.25)
    t = -np.tanh(d_smin / sigma_w)
    iso = float(iso_level)
    collar_density = np.where(
        t >= 0.0,
        iso + (1.0 - iso) * t,
        iso * (1.0 + t),
    )

    # Apply collar strictly inside the smooth-min transition zone (zero global bloat)
    collar_active = collar_gain > 1e-6
    out = np.where(collar_active, np.maximum(conditioned, collar_density), conditioned)
    out = np.clip(out, 0.0, 1.0)
    if void_mask is not None:
        out[void_mask] = 0.0
    return out


def _component_touches_region(
    comp: trimesh.Trimesh,
    region: RegionSpec,
    tol: float,
) -> bool:
    """Return True if a mesh component intersects or lies within ``tol`` of ``region``."""
    if len(comp.vertices) == 0 or len(comp.faces) == 0:
        return False
    lo, hi = region.bounds_mm()
    bmin, bmax = comp.bounds[0], comp.bounds[1]
    if (
        float(bmax[0]) < lo[0] - tol
        or float(bmin[0]) > hi[0] + tol
        or float(bmax[1]) < lo[1] - tol
        or float(bmin[1]) > hi[1] + tol
        or float(bmax[2]) < lo[2] - tol
        or float(bmin[2]) > hi[2] + tol
    ):
        return False
    verts = np.asarray(comp.vertices, dtype=np.float64)
    if bool(np.any(_points_in_region_mask(verts, region, tol))):
        return True
    centers = np.asarray(comp.triangles_center, dtype=np.float64)
    return bool(len(centers) > 0 and np.any(_points_in_region_mask(centers, region, tol)))


def _unpack_bc_regions(
    items: Sequence[FixedRegion | LoadCase | RegionSpec] | None,
    default_prefix: str,
) -> list[tuple[str, RegionSpec]]:
    if not items:
        return []
    out: list[tuple[str, RegionSpec]] = []
    for idx, item in enumerate(items):
        if isinstance(item, (FixedRegion, LoadCase)):
            out.append((item.name, item.region))
        else:
            out.append((f"{default_prefix}_{idx}", item))
    return out


def extract_isosurface_mesh(
    xi: np.ndarray,
    grid: VoxelGrid,
    *,
    iso_level: float = 0.5,
    prune_dust_ratio: float = 0.01,
    upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
    gaussian_sigma: float = DEFAULT_FIELD_GAUSSIAN_SIGMA,
    reproject_overhang: bool = True,
    void_mask: np.ndarray | None = None,
    solid_mask: np.ndarray | None = None,
    fixed_regions: Sequence[FixedRegion | RegionSpec] | None = None,
    load_cases: Sequence[LoadCase | RegionSpec] | None = None,
    base_trim_mm: float = 0.0,
    keep_in_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold] = (),
    smooth_interface_transition_mm: float = 0.0,
    diagnostics: dict[str, Any] | None = None,
) -> trimesh.Trimesh:
    """Extract watertight outward-wound Z-up mm isosurface from conditioned density field ``xi``.

    Conditioning pipeline eliminates binary marching-cubes ``89.9°`` horizontal step facets,
    ``passive_void`` bleed, thin ``passive_solid`` erosion, and ``k = -1`` bed-band Z-lift:
    1. ``upsample_factor``-x linear zoom (``grid_mode=True`` preserves exact voxel bounds).
    2. Mask-aware Gaussian smoothing: clamps upsampled ``void_mask`` to ``0.0`` before and after
       smoothing and protects ``solid_mask >= 0.85`` against erosion.
    3. Langelaar overhang re-projection on the upsampled grid with ``void_mask=void_up``.
    4. Build-axis edge-replication padding (2 layers) + outer 1-layer zero cap before
       marching cubes.
    5. BC-anchored connected component retention (keeps components attached to ``fixed_regions`` or
       ``load_cases``, drops unattached floating islands, warns on disconnected load islands).
    6. Exact planar manifold trimming at ``[origin_b, origin_b + L_b]`` + optional ``base_trim_mm``.
    """
    mcubes = _import_mcubes()
    field = np.asarray(xi, dtype=np.float64)
    expected_shape = (grid.nx, grid.ny, grid.nz)
    if field.shape != expected_shape:
        raise ValueError(f"Density field shape {field.shape} does not match grid {expected_shape}")

    up_factor = max(1, int(upsample_factor))
    void_up: np.ndarray | None = None
    if void_mask is not None:
        vm = np.asarray(void_mask, dtype=bool)
        if vm.shape != expected_shape:
            raise ValueError(f"void_mask shape {vm.shape} does not match grid {expected_shape}")
        if np.any(vm):
            void_up = _upsample_bool_mask(vm, up_factor)

    solid_up: np.ndarray | None = None
    if solid_mask is not None:
        sm = np.asarray(solid_mask, dtype=bool)
        if sm.shape != expected_shape:
            raise ValueError(f"solid_mask shape {sm.shape} does not match grid {expected_shape}")
        if np.any(sm):
            solid_up = _upsample_bool_mask(sm, up_factor)

    conditioned = np.clip(field, 0.0, 1.0)
    if up_factor > 1:
        conditioned = np.clip(
            ndi.zoom(conditioned, zoom=up_factor, order=1, mode="nearest", grid_mode=True),
            0.0,
            1.0,
        )
    xi_up_raw = conditioned.copy()

    # Clamp keep-out void to 0.0 and protect keep-in solid >= 0.85 BEFORE smoothing
    if void_up is not None:
        conditioned[void_up] = 0.0
    if solid_up is not None:
        conditioned[solid_up] = np.maximum(conditioned[solid_up], 0.85)

    if gaussian_sigma > 0.0:
        conditioned = ndi.gaussian_filter(
            conditioned,
            sigma=float(gaussian_sigma),
            mode="nearest",
        )
        # Re-clamp strictly AFTER Gaussian blur so density never bleeds into void or erodes solid
        if solid_up is not None:
            conditioned[solid_up] = np.maximum(
                conditioned[solid_up], np.maximum(0.85, xi_up_raw[solid_up])
            )
        if void_up is not None:
            conditioned[void_up] = 0.0

    # Optional polynomial smooth-min SDF root fillet collar into CAD keep_in mounts
    pitch_up = np.array([grid.dx_mm, grid.dy_mm, grid.dz_mm], dtype=np.float64) / float(up_factor)
    origin = np.array(grid.origin_mm, dtype=np.float64)
    collar_mm = float(smooth_interface_transition_mm)
    if collar_mm > 1e-6:
        cad_mask: np.ndarray | None = None
        if keep_in_meshes:
            cad_mask = _rasterize_keep_in_meshes_to_grid(
                keep_in_meshes,
                origin_mm=origin,
                pitch_mm=pitch_up,
                shape=(conditioned.shape[0], conditioned.shape[1], conditioned.shape[2]),
            )
        elif solid_up is not None:
            cad_mask = solid_up
        if cad_mask is not None and np.any(cad_mask):
            conditioned = apply_sdf_interface_collar(
                conditioned,
                pitch_mm=pitch_up,
                iso_level=float(iso_level),
                smooth_interface_transition_mm=collar_mm,
                cad_mask=cad_mask,
                void_mask=void_up,
                raw_field=xi_up_raw,
            )

    if reproject_overhang and grid.overhang_filter:
        from harness.topopt.solver import langelaar_overhang_forward

        conditioned, _ = langelaar_overhang_forward(
            conditioned,
            build_direction=grid.build_direction,
            void_mask=void_up,
        )
        if void_up is not None:
            conditioned[void_up] = 0.0

    # Edge-replicate along build axis so gray k=0 / k=nk-1 voxels extend straight through
    # domain boundary planes before crisp planar trimming (eliminates bed-band Z-lift).
    build_axis = {"X": 0, "Y": 1, "Z": 2}[grid.build_direction[1]]
    build_sign = 1.0 if grid.build_direction.startswith("+") else -1.0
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
    offsets = np.array(
        [0.5 + rep_pad if ax == build_axis else 0.5 for ax in range(3)],
        dtype=np.float64,
    )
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

    # Connected component filtering: BC-anchored when BCs are provided, else dust pruning
    try:
        components = list(tm.split(only_watertight=False))
    except Exception:
        components = [tm]

    fixed_list = _unpack_bc_regions(fixed_regions, "fixed")
    load_list = _unpack_bc_regions(load_cases, "load")
    comp_warnings: list[str] = []
    bc_connected: bool | None = None
    kept: list[trimesh.Trimesh] = components
    dropped_island_count = 0

    if fixed_list or load_list:
        bc_tol = max(0.75 * max(grid.dx_mm, grid.dy_mm, grid.dz_mm), 0.75)
        fixed_comp_ids: set[int] = set()
        for idx, comp in enumerate(components):
            if any(_component_touches_region(comp, reg, bc_tol) for _, reg in fixed_list):
                fixed_comp_ids.add(idx)

        load_comp_map: dict[str, set[int]] = {}
        all_load_comp_ids: set[int] = set()
        for lc_name, reg in load_list:
            hits = {
                idx
                for idx, comp in enumerate(components)
                if _component_touches_region(comp, reg, bc_tol)
            }
            load_comp_map[lc_name] = hits
            all_load_comp_ids |= hits

        bc_connected = True
        if fixed_list and not fixed_comp_ids:
            bc_connected = False
            comp_warnings.append(
                "No extracted solid component touches any fixed_region support."
            )
        for lc_name, hits in load_comp_map.items():
            if not hits:
                bc_connected = False
                comp_warnings.append(
                    f"LoadCase {lc_name!r} does not touch any extracted solid component."
                )
            elif fixed_list and not (hits & fixed_comp_ids):
                bc_connected = False
                comp_warnings.append(
                    f"LoadCase {lc_name!r} sits on a solid component disconnected from all "
                    "fixed supports (floating load island)."
                )

        anchored_ids = fixed_comp_ids | all_load_comp_ids
        if anchored_ids:
            kept = [components[idx] for idx in sorted(anchored_ids)]
        else:
            vols = [abs(float(c.volume)) for c in components]
            kept = [components[int(np.argmax(vols))]] if components else [tm]
        dropped_island_count = max(0, len(components) - len(kept))
        if dropped_island_count > 0:
            comp_warnings.append(
                f"Pruned {dropped_island_count} disconnected floating island(s) not attached "
                "to any support or load region."
            )
    elif prune_dust_ratio > 0.0 and len(components) > 1:
        vols = [abs(float(c.volume)) for c in components]
        total_vol = sum(vols)
        max_idx = int(np.argmax(vols))
        kept = [
            comp
            for idx, (comp, vol) in enumerate(zip(components, vols, strict=True))
            if idx == max_idx or (total_vol > 0.0 and vol >= prune_dust_ratio * total_vol)
        ]
        dropped_island_count = max(0, len(components) - len(kept))

    if kept and len(kept) != len(components):
        if len(kept) == 1:
            tm = kept[0]
        else:
            merged_tm = trimesh.util.concatenate(kept)
            assert isinstance(merged_tm, trimesh.Trimesh)
            tm = merged_tm
        if float(tm.volume) < 0.0:
            tm.invert()

    if diagnostics is not None:
        diagnostics["component_count"] = max(1, len(kept))
        diagnostics["dropped_island_count"] = dropped_island_count
        diagnostics["bc_connected"] = bc_connected
        diagnostics["warnings"] = comp_warnings

    # Crisp planar trimming at exact build-axis domain bounds [origin_b, origin_b + L_b]
    # plus optional base_trim_mm bottom-lip cleanup (shifted flush back to build base).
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
                bb = mf.bounding_box()

        trim_val = float(base_trim_mm)
        if trim_val > 1e-6:
            span_b = float(bb[build_axis + 3]) - float(bb[build_axis])
            if span_b > trim_val + 0.5:
                shift = [0.0, 0.0, 0.0]
                if build_sign > 0.0:
                    cut_plane = float(bb[build_axis]) + trim_val
                    trimmed_base = mf.trim_by_plane(n_lo, cut_plane)
                    shift[build_axis] = -trim_val
                else:
                    cut_plane = float(bb[build_axis + 3]) - trim_val
                    trimmed_base = mf.trim_by_plane(n_hi, -cut_plane)
                    shift[build_axis] = trim_val
                if (
                    trimmed_base.status() == manifold3d.Error.NoError
                    and not trimmed_base.is_empty()
                ):
                    mf = trimmed_base.translate((shift[0], shift[1], shift[2]))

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
    lamb: float = 0.45,
    nu: float = -0.47,
) -> trimesh.Trimesh:
    """Apply volume-preserving Taubin smoothing masked away from bed, keep-in, keep-out, and BCs."""
    n_iters = spec.taubin_iterations if iterations is None else int(iterations)
    if n_iters <= 0:
        return mesh.copy()

    orig_verts = np.asarray(mesh.vertices, dtype=np.float64)
    build_axis = {"X": 0, "Y": 1, "Z": 2}[spec.build_direction[1]]
    build_pitch = (grid.dx_mm, grid.dy_mm, grid.dz_mm)[build_axis]
    min_pitch = min(grid.dx_mm, grid.dy_mm, grid.dz_mm)
    bed_tol = 0.15 * build_pitch
    min_coord = float(orig_verts[:, build_axis].min())
    max_coord = float(orig_verts[:, build_axis].max())
    # Pin BOTH bottom bed face and top crest face so thin top crests never collapse into razor walls
    pinned = (orig_verts[:, build_axis] <= (min_coord + bed_tol)) | (
        orig_verts[:, build_axis] >= (max_coord - bed_tol)
    )

    if spec.passive_solid:
        solid_tol = max(0.25 * min_pitch, 0.75)
        for ps in spec.passive_solid:
            pinned |= _points_in_region_mask(orig_verts, ps.region, solid_tol)

    # Mask away from passive_void keep-out boundaries so smoothing never encroaches into cavities
    if spec.passive_void:
        void_tol = max(0.50 * min_pitch, 1.0)
        for pv in spec.passive_void:
            pinned |= _points_in_region_mask(orig_verts, pv.region, void_tol)

    # Pin vertices touching fixed_regions and load_cases so mounting/load faces stay crisp
    if spec.fixed_regions:
        fix_tol = max(0.20 * min_pitch, 0.5)
        for fr in spec.fixed_regions:
            pinned |= _points_in_region_mask(orig_verts, fr.region, fix_tol)
    if spec.load_cases:
        load_tol = max(0.20 * min_pitch, 0.5)
        for lc in spec.load_cases:
            pinned |= _points_in_region_mask(orig_verts, lc.region, load_tol)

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


def _rasterize_spec_masks_if_needed(
    spec: TopOptSpec,
    grid: VoxelGrid,
    void_mask: np.ndarray | None,
    solid_mask: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Lazily rasterize passive_void / passive_solid masks when caller omitted them."""
    need_void = void_mask is None and bool(spec.passive_void)
    need_solid = solid_mask is None and bool(spec.passive_solid)
    if not need_void and not need_solid:
        return void_mask, solid_mask

    from harness.topopt.solver import _grid_voxel_centers, _match_voxels_for_region

    centers = _grid_voxel_centers(grid)
    shape = (grid.nx, grid.ny, grid.nz)
    n_elem = grid.nx * grid.ny * grid.nz

    resolved_void = void_mask
    if need_void:
        vm_flat = np.zeros(n_elem, dtype=bool)
        for pv in spec.passive_void:
            vm_flat |= _match_voxels_for_region(
                centers, pv.region, grid, domain_mm=spec.domain_mm
            )
        resolved_void = vm_flat.reshape(shape)

    resolved_solid = solid_mask
    if need_solid:
        sm_flat = np.zeros(n_elem, dtype=bool)
        for ps in spec.passive_solid:
            sm_flat |= _match_voxels_for_region(
                centers, ps.region, grid, domain_mm=spec.domain_mm
            )
        resolved_solid = sm_flat.reshape(shape)

    return resolved_void, resolved_solid


def postprocess_topopt_result(
    xi: np.ndarray,
    spec: TopOptSpec,
    grid: VoxelGrid,
    out_dir: Path | str,
    *,
    keep_in_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold] = (),
    keep_out_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold] = (),
    seat_on_bed: bool = True,
    center_xy: bool = False,
    export_iteration_artifacts: bool = False,
    profile: CalibrationProfile | None = None,
    non_design_step_path: Path | str | None = None,
    non_design_step_bytes: bytes | None = None,
    void_mask: np.ndarray | None = None,
    solid_mask: np.ndarray | None = None,
    base_trim_mm: float | None = None,
    smooth_interface_transition_mm: float | None = None,
    options: PostprocessOptions | None = None,
) -> PostprocessResult:
    """Convert density field ``xi`` to watertight ``topopt_organic.stl`` (and optional 3MF/GLB).

    ``topopt_organic.stl`` is always preserved in ``spec.origin_mm`` domain coordinates so
    downstream CAD hybrids align 1:1. Standalone ``model.*`` / ``preview.glb`` exports honor
    ``center_xy``.
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    resolved_void, resolved_solid = _rasterize_spec_masks_if_needed(
        spec, grid, void_mask, solid_mask
    )
    eff_iso_level = float(options.iso_level if options is not None else spec.iso_level)
    eff_base_trim = float(
        base_trim_mm
        if base_trim_mm is not None
        else (options.base_trim_mm if options is not None else spec.base_trim_mm)
    )
    eff_taubin_iters = (
        int(options.taubin_iterations) if options is not None else int(spec.taubin_iterations)
    )
    eff_smooth_collar = float(
        smooth_interface_transition_mm
        if smooth_interface_transition_mm is not None
        else (
            options.smooth_interface_transition_mm
            if options is not None
            else spec.smooth_interface_transition_mm
        )
    )
    iso_diag: dict[str, Any] = {}

    raw_iso = extract_isosurface_mesh(
        xi,
        grid,
        iso_level=eff_iso_level,
        void_mask=resolved_void,
        solid_mask=resolved_solid,
        fixed_regions=spec.fixed_regions,
        load_cases=spec.load_cases,
        base_trim_mm=eff_base_trim,
        keep_in_meshes=keep_in_meshes,
        smooth_interface_transition_mm=eff_smooth_collar,
        diagnostics=iso_diag,
    )
    smoothed = taubin_smooth_pinned(
        raw_iso, spec=spec, grid=grid, iterations=eff_taubin_iters
    )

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

    # Write binary topopt_organic.stl strictly in spec.origin_mm XY frame (Z_min = 0.0 when seated)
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
            center_xy=center_xy,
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

    overhang_pct, max_overhang_deg = compute_mesh_overhang_metrics(
        final_tm,
        build_direction=spec.build_direction,
        safe_angle_deg=grid.overhang_safe_deg,
    )
    is_mf_valid = bool(
        merged_mf.status() == manifold3d.Error.NoError and not merged_mf.is_empty()
    )
    decomposed_count = max(1, len(merged_mf.decompose())) if is_mf_valid else int(
        iso_diag.get("component_count", 1)
    )
    post_warnings: list[str] = list(iso_diag.get("warnings", []))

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
        overhang_area_pct=overhang_pct,
        max_overhang_deg=max_overhang_deg,
        component_count=decomposed_count,
        dropped_island_count=int(iso_diag.get("dropped_island_count", 0)),
        bc_connected=iso_diag.get("bc_connected"),
        warnings=post_warnings,
    )


__all__ = [
    "DEFAULT_FIELD_GAUSSIAN_SIGMA",
    "DEFAULT_UPSAMPLE_FACTOR",
    "TOPOPT_ORGANIC_STL",
    "PostprocessResult",
    "apply_sdf_interface_collar",
    "boolean_merge_with_interfaces",
    "compute_mesh_overhang_metrics",
    "extract_isosurface_mesh",
    "load_mesh_or_step_trimesh",
    "mask_points_in_mesh_region",
    "postprocess_topopt_result",
    "taubin_smooth_pinned",
]
