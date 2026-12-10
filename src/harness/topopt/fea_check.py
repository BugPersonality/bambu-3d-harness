"""1-step static orthotropic linear FEA sanity-check for Track A CAD parts.

Reuses the vectorized IEEE-754 FP64 orthotropic H8 element stiffness, active-DOF BSR
assembly, and SA-AMG PCG/FGMRES solver from :mod:`harness.topopt.solver` for a single
linear static solve (NO SIMP optimization loop — typically 0.5–2 s).

Evaluates Cauchy stresses ``(sigma_xx, sigma_yy, sigma_zz, tau_yz, tau_xz, tau_xy)`` at
H8 element centers against P2S orthotropic filament allowables (highlighting interlayer
Z-tension delamination risk) and renders a multi-view 3D hotspot heatmap PNG
(``fea_heatmap.png``) using pure NumPy + Pillow.

Gracefully guards optional ``pyamg`` imports so importing this module NEVER fails when
``--extra topopt`` is not installed.
"""

from __future__ import annotations

import argparse
import functools
import io
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from pydantic import Field, field_validator
from scipy.sparse.linalg import cg as scipy_cg

from harness.cad_lib.mechanics import DEFAULT_TARGET_FOS, get_material_mechanics
from harness.cad_lib.profiles import load_calibration_profile, normalize_material_id
from harness.config import IterationFiles
from harness.contracts import CalibrationProfile, HarnessModel, MaterialId, Vec3
from harness.io_atomic import atomic_write_bytes, atomic_write_text, sha256_file
from harness.topopt.solver import (
    FAILURE_MODE_NAMES,
    MAX_REPORTED_FOS,
    PreindexedBSRAssembler,
    _active_node_mask_for_elements,
    _build_sa_amg_preconditioner,
    _discrete_rbm_constraint_rank,
    _grid_node_coords,
    _grid_voxel_centers,
    _import_pyamg,
    _match_nodes_for_region,
    build_rigid_body_modes,
    evaluate_orthotropic_element_stress,
    hex8_center_b_matrix,
    hex8_element_stiffness,
    orthotropic_constitutive_matrix,
)
from harness.topopt.spec import (
    MAX_ACTIVE_VOXELS,
    MAX_TOTAL_GRID_VOXELS,
    BuildDirection,
    FixedRegion,
    LoadCase,
    TopOptDependencyError,
    VoxelGrid,
    get_material_elasticity,
)

FeaVerdict = Literal["PASS", "WARN", "FAIL"]

FEA_REPORT_JSON: Final[str] = "fea_report.json"
FEA_HEATMAP_PNG: Final[str] = "fea_heatmap.png"

# Dark engineering studio palette matching topopt/preview.py
_BG_CANVAS: Final[tuple[int, int, int]] = (15, 17, 23)
_BG_PANEL: Final[tuple[int, int, int]] = (22, 26, 36)
_BG_HEADER: Final[tuple[int, int, int]] = (18, 22, 31)
_BORDER: Final[tuple[int, int, int]] = (52, 62, 82)
_TEXT_PRIMARY: Final[tuple[int, int, int]] = (241, 245, 249)
_TEXT_MUTED: Final[tuple[int, int, int]] = (148, 163, 184)
_BADGE_PASS: Final[tuple[int, int, int]] = (16, 185, 129)
_BADGE_WARN: Final[tuple[int, int, int]] = (217, 119, 6)
_BADGE_FAIL: Final[tuple[int, int, int]] = (220, 38, 38)
_BADGE_BLUE: Final[tuple[int, int, int]] = (59, 130, 246)
_BADGE_SLATE: Final[tuple[int, int, int]] = (71, 85, 105)

_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)


class StructuralFeaSpec(HarnessModel):
    """Validated specification for 1-step static orthotropic FEA sanity-check."""

    material_id: MaterialId = MaterialId.PLA_BASIC
    build_direction: BuildDirection = "+Z"
    voxel_size_mm: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    max_voxels: int = Field(default=MAX_ACTIVE_VOXELS, ge=8, le=MAX_ACTIVE_VOXELS)
    target_fos: float = Field(default=DEFAULT_TARGET_FOS, gt=0.0, allow_inf_nan=False)
    fixed_regions: list[FixedRegion] = Field(min_length=1)
    load_cases: list[LoadCase] = Field(min_length=1)

    @field_validator("material_id", mode="before")
    @classmethod
    def _coerce_material_id(cls, value: object) -> MaterialId:
        if isinstance(value, MaterialId):
            return value
        return MaterialId(normalize_material_id(str(value)))


class LoadCaseFeaMetrics(HarnessModel):
    """Per-load-case static linear FEA stress, displacement, and FoS metrics."""

    name: str = Field(min_length=1)
    force_n: Vec3
    max_displacement_mm: float = Field(ge=0.0)
    max_sigma_z_mpa: float = Field(ge=0.0)
    max_sigma_xy_mpa: float = Field(ge=0.0)
    max_tau_xz_mpa: float = Field(ge=0.0)
    max_von_mises_mpa: float = Field(ge=0.0)
    min_fos: float = Field(ge=0.0)
    governing_failure_mode: str = Field(min_length=1)
    hotspot_cad_mm: Vec3
    cg_iters: int = Field(ge=0)
    rel_residual: float = Field(ge=0.0)


class StructuralFeaReport(HarnessModel):
    """Canonical ``fea_report.json`` artifact persisted in ``iterations/vNNN/``."""

    schema_version: str = "1.0"
    material_id: str = Field(min_length=1)
    build_direction: BuildDirection
    target_fos: float = Field(gt=0.0)
    verdict: FeaVerdict
    min_fos: float = Field(ge=0.0)
    max_displacement_mm: float = Field(ge=0.0)
    max_sigma_z_mpa: float = Field(ge=0.0)
    max_sigma_xy_mpa: float = Field(ge=0.0)
    max_tau_xz_mpa: float = Field(ge=0.0)
    max_von_mises_mpa: float = Field(ge=0.0)
    governing_failure_mode: str = Field(min_length=1)
    governing_load_case: str = Field(min_length=1)
    hotspot_cad_mm: Vec3
    allowables_mpa: dict[str, float]
    grid: VoxelGrid
    active_voxels: int = Field(ge=1)
    active_dofs: int = Field(ge=24)
    fixed_dofs: int = Field(ge=6)
    load_case_results: list[LoadCaseFeaMetrics]
    elapsed_solve_s: float = Field(ge=0.0)
    elapsed_total_s: float = Field(ge=0.0)
    heatmap_path: str | None = None
    warnings: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class StructuralFeaResult:
    """Full in-memory result of 1-step static orthotropic FEA."""

    report: StructuralFeaReport
    grid: VoxelGrid
    active_mask_3d: np.ndarray  # (nx, ny, nz) bool
    element_utilization: np.ndarray  # (n_active_elem,) float64
    element_fos: np.ndarray  # (n_active_elem,) float64
    element_sigma_z_mpa: np.ndarray  # (n_active_elem,) float64
    element_von_mises_mpa: np.ndarray  # (n_active_elem,) float64
    active_voxel_centers_mm: np.ndarray  # (n_active_elem, 3) float64
    heatmap_path: Path | None = None


@dataclass(frozen=True)
class FeaSubprocessResult:
    """Outcome of executing ``python -B -m harness.topopt.fea_check`` in OS sandbox."""

    ok: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    rss_exceeded: bool = False
    peak_rss_mib: float | None = None
    sandbox_backend: str = "audit_hook"
    exec_error: str | None = None
    runner_meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Mesh -> Active H8 Voxel Grid Discretization (Zero rtree, Exact Bounds)
# ---------------------------------------------------------------------------
def _make_fea_voxel_grid(
    *,
    origin_mm: Vec3,
    domain_mm: Vec3,
    nx: int,
    ny: int,
    nz: int,
    active_voxels: int,
    build_direction: BuildDirection,
    overhang_safe_deg: float,
    requested_voxel_size_mm: float,
    auto_fitted_voxel_size_mm: float | None,
    warnings_list: list[str],
) -> VoxelGrid:
    lx, ly, lz = domain_mm
    dx = lx / float(nx)
    dy = ly / float(ny)
    dz = lz / float(nz)
    total = nx * ny * nz
    node_count = (nx + 1) * (ny + 1) * (nz + 1)
    return VoxelGrid(
        nx=nx,
        ny=ny,
        nz=nz,
        dx_mm=dx,
        dy_mm=dy,
        dz_mm=dz,
        origin_mm=origin_mm,
        grid_extent_mm=(lx, ly, lz),
        active_voxels=max(8, active_voxels),
        total_grid_voxels=total,
        passive_void_voxels=max(0, total - active_voxels),
        passive_solid_voxels=active_voxels,
        active_non_void_voxels=active_voxels,
        free_design_voxels=0,
        passive_solid_fraction=1.0,
        free_design_fraction=0.0,
        requested_voxel_size_mm=requested_voxel_size_mm,
        auto_fitted_voxel_size_mm=auto_fitted_voxel_size_mm,
        warnings=list(warnings_list),
        node_count=node_count,
        dof_count=3 * node_count,
        build_direction=build_direction,
        overhang_filter=False,
        overhang_safe_deg=overhang_safe_deg,
        aspect_ratio_build_over_trans=1.0,
    )


def voxelize_mesh_for_fea(
    mesh_or_path: Path | str | Any,
    *,
    voxel_size_mm: float = 2.0,
    max_voxels: int = MAX_ACTIVE_VOXELS,
    build_direction: BuildDirection = "+Z",
    material: str | MaterialId = MaterialId.PLA_BASIC,
    profile: CalibrationProfile | None = None,
) -> tuple[np.ndarray, VoxelGrid, Any, list[str]]:
    """Voxelize a Track A CAD mesh (STL/3MF/OBJ/GLB/STEP or Trimesh) into an H8 active mask.

    Uses ``manifold3d`` Z-slicing + vectorized ``shapely.contains_xy`` (zero ``rtree``).
    Grid spans exact ``[bmin, bmax]`` bounds so planar boundary conditions align cleanly.
    """
    import shapely
    import trimesh

    from harness.mesh.slicing import build_manifold_with_repair, cross_section_to_shapely
    from harness.topopt.postprocess import load_mesh_or_step_trimesh

    if isinstance(mesh_or_path, (Path, str)):
        tm = load_mesh_or_step_trimesh(mesh_or_path)
    elif isinstance(mesh_or_path, trimesh.Trimesh):
        tm = mesh_or_path.copy()
        if float(tm.volume) < 0.0:
            tm.invert()
    else:
        raise TypeError(
            f"Expected mesh file path or trimesh.Trimesh, got {type(mesh_or_path).__name__}"
        )

    if len(tm.vertices) == 0 or len(tm.faces) == 0:
        raise ValueError("Cannot run structural FEA on an empty mesh")

    bounds = np.asarray(tm.bounds, dtype=np.float64)
    if not np.all(np.isfinite(bounds)):
        raise ValueError("Mesh contains non-finite vertex coordinates")

    bmin = bounds[0]
    bmax = bounds[1]
    ext = bmax - bmin
    if float(np.min(ext)) <= 1e-6:
        raise ValueError(f"Degenerate zero-thickness mesh bounding box: {ext.tolist()}")

    origin_mm: Vec3 = (float(bmin[0]), float(bmin[1]), float(bmin[2]))
    domain_mm: Vec3 = (float(ext[0]), float(ext[1]), float(ext[2]))
    mat_el = get_material_elasticity(material, profile=profile)

    req_h = float(voxel_size_mm)
    if not math.isfinite(req_h) or req_h <= 0.0:
        raise ValueError(f"voxel_size_mm must be positive and finite, got {voxel_size_mm}")

    h = req_h
    warnings_list: list[str] = []
    auto_fitted_h: float | None = None

    def _dims_for_pitch(pitch: float) -> tuple[int, int, int]:
        return (
            max(2, round(domain_mm[0] / pitch)),
            max(2, round(domain_mm[1] / pitch)),
            max(2, round(domain_mm[2] / pitch)),
        )

    nx, ny, nz = _dims_for_pitch(h)
    max_total_cap = min(MAX_TOTAL_GRID_VOXELS, max(int(max_voxels) * 3, int(max_voxels)))
    if nx * ny * nz > max_total_cap:
        scale = ((nx * ny * nz) / float(max_total_cap)) ** (1.0 / 3.0) * 1.02
        h = req_h * scale
        for _ in range(25):
            nx, ny, nz = _dims_for_pitch(h)
            if nx * ny * nz <= max_total_cap:
                break
            h *= 1.04
        auto_fitted_h = round(h, 4)
        warnings_list.append(
            f"Auto-fitted FEA voxel_size_mm from {req_h:.2f} mm to {auto_fitted_h:.2f} mm "
            f"to stay within voxel budget ({nx}x{ny}x{nz} grid)."
        )

    _, mf, _, is_mf, _ = build_manifold_with_repair(tm)

    def _rasterize_grid(gx_n: int, gy_n: int, gz_n: int) -> np.ndarray:
        dx = domain_mm[0] / float(gx_n)
        dy = domain_mm[1] / float(gy_n)
        dz = domain_mm[2] / float(gz_n)
        xs = origin_mm[0] + (np.arange(gx_n, dtype=np.float64) + 0.5) * dx
        ys = origin_mm[1] + (np.arange(gy_n, dtype=np.float64) + 0.5) * dy
        gx2, gy2 = np.meshgrid(xs, ys, indexing="ij")
        gx_flat = gx2.ravel()
        gy_flat = gy2.ravel()

        mask = np.zeros((gx_n, gy_n, gz_n), dtype=bool)
        if mf is not None and is_mf:
            z_lo, z_hi = origin_mm[2], origin_mm[2] + domain_mm[2]
            z_eps = min(1e-4, 0.25 * dz)
            for iz in range(gz_n):
                zc = min(max(origin_mm[2] + (iz + 0.5) * dz, z_lo + z_eps), z_hi - z_eps)
                poly = cross_section_to_shapely(mf.slice(zc), simplify_tol=0.005)
                if poly.is_empty:
                    continue
                poly_buf = poly.buffer(1e-4)
                if poly_buf.is_empty:
                    continue
                inside = shapely.contains_xy(poly_buf, gx_flat, gy_flat)
                mask[:, :, iz] = inside.reshape(gx_n, gy_n)
            return mask

        # Non-manifold fallback: slice via trimesh plane polygonization
        from harness.mesh.slicing import slice_plane_to_shapely

        warnings_list.append(
            "Input mesh was not strictly manifold; voxelized via fallback planar slicing."
        )
        for iz in range(gz_n):
            zc = origin_mm[2] + (iz + 0.5) * dz
            poly = slice_plane_to_shapely(tm, None, axis="z", value=zc, simplify_tol=0.005)
            if poly.is_empty:
                continue
            inside = shapely.contains_xy(poly.buffer(1e-4), gx_flat, gy_flat)
            mask[:, :, iz] = inside.reshape(gx_n, gy_n)
        return mask

    active_3d = _rasterize_grid(nx, ny, nz)
    active_count = int(np.sum(active_3d))

    # If active solid count still exceeds max_voxels, coarsen cleanly
    if active_count > int(max_voxels):
        scale = (active_count / float(max_voxels)) ** (1.0 / 3.0) * 1.03
        h = h * scale
        for _ in range(15):
            nx, ny, nz = _dims_for_pitch(h)
            active_3d = _rasterize_grid(nx, ny, nz)
            active_count = int(np.sum(active_3d))
            if active_count <= int(max_voxels):
                break
            h *= 1.05
        auto_fitted_h = round(h, 4)
        warnings_list.append(
            f"Coarsened FEA voxel_size_mm to {auto_fitted_h:.2f} mm "
            f"({active_count:,} active voxels <= {max_voxels:,})."
        )

    if active_count == 0:
        raise ValueError(
            f"Voxelization at voxel_size_mm={h:.2f} mm produced 0 active solid voxels. "
            "Reduce voxel_size_mm for thin-walled geometry."
        )

    grid = _make_fea_voxel_grid(
        origin_mm=origin_mm,
        domain_mm=domain_mm,
        nx=nx,
        ny=ny,
        nz=nz,
        active_voxels=active_count,
        build_direction=build_direction,
        overhang_safe_deg=mat_el.overhang_safe_deg,
        requested_voxel_size_mm=req_h,
        auto_fitted_voxel_size_mm=auto_fitted_h,
        warnings_list=warnings_list,
    )
    return active_3d, grid, tm, warnings_list


def _prune_unanchored_components(
    active_3d: np.ndarray,
    grid: VoxelGrid,
    fixed_regions: Sequence[FixedRegion],
    domain_mm: Vec3,
    warnings_list: list[str],
) -> np.ndarray:
    """Keep 6-connected active voxel components connected to at least one fixed support."""
    struct6 = ndi.generate_binary_structure(rank=3, connectivity=1)
    labels, n_comp = ndi.label(active_3d, structure=struct6)
    if n_comp <= 1:
        return active_3d

    node_coords = _grid_node_coords(grid)
    fixed_nodes_mask = np.zeros(grid.node_count, dtype=bool)
    for fr in fixed_regions:
        nodes = _match_nodes_for_region(node_coords, fr.region, grid, domain_mm=domain_mm)
        fixed_nodes_mask[nodes] = True

    fixed_nodes_3d = fixed_nodes_mask.reshape(grid.nx + 1, grid.ny + 1, grid.nz + 1)
    # Mark voxels touching any fixed node
    elem_touches_fixed = np.zeros((grid.nx, grid.ny, grid.nz), dtype=bool)
    for ox in (0, 1):
        for oy in (0, 1):
            for oz in (0, 1):
                elem_touches_fixed |= fixed_nodes_3d[
                    ox : ox + grid.nx, oy : oy + grid.ny, oz : oz + grid.nz
                ]

    anchored_labels = set(np.unique(labels[active_3d & elem_touches_fixed]).tolist())
    anchored_labels.discard(0)
    if not anchored_labels:
        return active_3d

    kept = np.isin(labels, list(anchored_labels))
    dropped = int(np.sum(active_3d) - np.sum(kept))
    if dropped > 0:
        warnings_list.append(
            f"Pruned {dropped} disconnected voxel(s) from {n_comp - len(anchored_labels)} "
            "floating component(s) not connected to fixed supports."
        )
    return kept


# ---------------------------------------------------------------------------
# 1-Step Static Linear Orthotropic FEA Driver
# ---------------------------------------------------------------------------
def _solve_single_rhs(
    pyamg_mod: Any,
    k_csr: sp.csr_matrix,
    ml_hierarchy: Any,
    m_precond: Any,
    rhs: np.ndarray,
    *,
    rtol: float = 1e-6,
) -> tuple[np.ndarray, int, float]:
    """Solve ``K u = rhs`` via SA-AMG PCG with FGMRES W-cycle fallback."""
    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm <= 1e-15:
        return np.zeros_like(rhs), 0, 0.0

    cg_iters = 0

    def _cb(_xk: np.ndarray) -> None:
        nonlocal cg_iters
        cg_iters += 1

    u_sol, info = scipy_cg(
        k_csr,
        rhs,
        x0=np.zeros_like(rhs),
        rtol=rtol,
        atol=0.0,
        maxiter=400,
        M=m_precond,
        callback=_cb,
    )
    u_arr = np.asarray(u_sol, dtype=np.float64)
    rel_res = float(np.linalg.norm(k_csr @ u_arr - rhs)) / max(rhs_norm, 1e-30)

    if (
        info != 0
        or not np.all(np.isfinite(u_arr))
        or not math.isfinite(rel_res)
        or rel_res > max(1e-4, 20.0 * rtol)
    ):
        w_precond = ml_hierarchy.aspreconditioner(cycle="W")
        res_hist: list[float] = []
        u_fg, fg_info = pyamg_mod.krylov.fgmres(
            k_csr,
            rhs,
            x0=np.zeros_like(rhs),
            tol=rtol,
            restart=40,
            maxiter=6,
            M=w_precond,
            residuals=res_hist,
        )
        u_arr = np.asarray(u_fg, dtype=np.float64)
        cg_iters += max(1, len(res_hist) - 1)
        rel_res = float(np.linalg.norm(k_csr @ u_arr - rhs)) / max(rhs_norm, 1e-30)
        if not np.all(np.isfinite(u_arr)) or not math.isfinite(rel_res) or rel_res > 1e-2:
            raise RuntimeError(
                f"Static FEA linear solve failed to converge (info={fg_info}, "
                f"rel_res={rel_res:.3e}). Check supports, mesh connectivity, and loads."
            )

    return u_arr, cg_iters, rel_res


def _resolve_fea_verdict(min_fos: float, target_fos: float) -> FeaVerdict:
    if min_fos < 1.0:
        return "FAIL"
    if min_fos < target_fos:
        return "WARN"
    return "PASS"


def run_structural_fea(
    *,
    mesh_or_path: Path | str | Any | None = None,
    voxel_mask: np.ndarray | None = None,
    grid: VoxelGrid | None = None,
    fixed_regions: Sequence[FixedRegion | dict[str, Any]],
    load_cases: Sequence[LoadCase | dict[str, Any]],
    material: str | MaterialId = MaterialId.PLA_BASIC,
    build_direction: BuildDirection = "+Z",
    voxel_size_mm: float = 2.0,
    max_voxels: int = MAX_ACTIVE_VOXELS,
    target_fos: float = DEFAULT_TARGET_FOS,
    heatmap_path: Path | str | None = None,
    profile: CalibrationProfile | None = None,
) -> StructuralFeaResult:
    """Run a 1-step static orthotropic linear FEA sanity-check on a Track A mesh or voxel grid.

    Raises :class:`TopOptDependencyError` cleanly if optional ``pyamg`` is unavailable.
    """
    t_total_start = time.perf_counter()
    pyamg = _import_pyamg()

    if (mesh_or_path is None) == (voxel_mask is None):
        raise ValueError("Provide exactly one of mesh_or_path or (voxel_mask + grid)")
    if voxel_mask is not None and grid is None:
        raise ValueError("grid is required when providing voxel_mask directly")

    parsed_fixed = [
        fr if isinstance(fr, FixedRegion) else FixedRegion.model_validate(fr)
        for fr in fixed_regions
    ]
    parsed_loads = [
        lc if isinstance(lc, LoadCase) else LoadCase.model_validate(lc)
        for lc in load_cases
    ]
    spec = StructuralFeaSpec(
        material_id=MaterialId(normalize_material_id(material)),
        build_direction=build_direction,
        voxel_size_mm=voxel_size_mm,
        max_voxels=max_voxels,
        target_fos=target_fos,
        fixed_regions=parsed_fixed,
        load_cases=parsed_loads,
    )

    cal = profile or load_calibration_profile()
    mat_el = get_material_elasticity(spec.material_id, profile=cal)
    mat_mech = get_material_mechanics(spec.material_id, profile=cal)

    warnings_list: list[str] = []
    source_mesh: Any = None
    if mesh_or_path is not None:
        active_3d, resolved_grid, source_mesh, vox_warnings = voxelize_mesh_for_fea(
            mesh_or_path,
            voxel_size_mm=spec.voxel_size_mm,
            max_voxels=spec.max_voxels,
            build_direction=spec.build_direction,
            material=spec.material_id,
            profile=cal,
        )
        warnings_list.extend(vox_warnings)
    else:
        assert voxel_mask is not None and grid is not None
        active_3d = np.asarray(voxel_mask, dtype=bool)
        expected = (grid.nx, grid.ny, grid.nz)
        if active_3d.shape != expected:
            raise ValueError(f"voxel_mask shape {active_3d.shape} does not match grid {expected}")
        if not np.any(active_3d):
            raise ValueError("voxel_mask contains 0 active voxels")
        resolved_grid = grid

    domain_mm = resolved_grid.grid_extent_mm
    active_3d = _prune_unanchored_components(
        active_3d, resolved_grid, spec.fixed_regions, domain_mm, warnings_list
    )
    active_elem_mask = active_3d.ravel()
    active_count = int(np.sum(active_elem_mask))
    if active_count == 0:
        raise ValueError("0 active solid voxels remain connected to fixed supports")

    t_solve_start = time.perf_counter()

    # 1. Discrete Dirichlet BCs & strict 6-DOF rigid-body rank verification
    node_coords = _grid_node_coords(resolved_grid)
    voxel_centers = _grid_voxel_centers(resolved_grid)
    active_node_mask = _active_node_mask_for_elements(resolved_grid, active_elem_mask)

    fixed_mask_n3 = np.zeros((resolved_grid.node_count, 3), dtype=bool)
    for fr in spec.fixed_regions:
        nodes = _match_nodes_for_region(
            node_coords, fr.region, resolved_grid, domain_mm=domain_mm
        )
        nodes = nodes[active_node_mask[nodes]]
        if len(nodes) == 0:
            raise ValueError(
                f"FixedRegion {fr.name!r} matched 0 active solid nodes on "
                f"{resolved_grid.nx}x{resolved_grid.ny}x{resolved_grid.nz} grid"
            )
        for ax_i, is_fixed in enumerate(fr.axes):
            if is_fixed:
                fixed_mask_n3[nodes, ax_i] = True

    fixed_mask_active_n3 = fixed_mask_n3 & active_node_mask[:, None]
    fixed_dofs_flat = fixed_mask_n3.ravel()
    fixed_dof_count = int(np.sum(fixed_mask_active_n3))
    if fixed_dof_count < 6:
        raise ValueError(
            f"Fixed DOFs on active solid grid ({fixed_dof_count}) insufficient for 6 RBMs"
        )
    discrete_rank, unconstrained = _discrete_rbm_constraint_rank(
        node_coords, fixed_mask_active_n3, domain_mm
    )
    if discrete_rank < 6:
        raise ValueError(
            f"Under-constrained FEA fixed_regions: rigid-body rank is {discrete_rank}/6 "
            f"(unconstrained: {', '.join(unconstrained)}). Enlarge fixed_regions or refine "
            "voxel_size_mm so non-collinear active nodes constrain all 6 rigid-body modes."
        )

    # 2. Single orthotropic H8 stiffness assembly & single SA-AMG preconditioner build
    c_mat = orthotropic_constitutive_matrix(mat_el, build_direction=spec.build_direction)
    ke = hex8_element_stiffness(
        resolved_grid.dx_mm, resolved_grid.dy_mm, resolved_grid.dz_mm, c_mat
    )
    b_center = hex8_center_b_matrix(
        resolved_grid.dx_mm, resolved_grid.dy_mm, resolved_grid.dz_mm
    )
    assembler = PreindexedBSRAssembler(
        resolved_grid,
        ke,
        fixed_mask_n3,
        active_elem_mask=active_elem_mask,
    )
    b_rbm_full = build_rigid_body_modes(resolved_grid)
    b_rbm_active = assembler.project_rbm(b_rbm_full, zero_fixed=True)

    k_bsr = assembler.assemble(np.ones(assembler.n_active_elem, dtype=np.float64))
    k_csr = k_bsr.tocsr()
    ml_hierarchy, m_precond = _build_sa_amg_preconditioner(pyamg, k_bsr, b_rbm_active)

    # 3. Single linear solve per load case + orthotropic element stress recovery
    active_centers = voxel_centers[assembler.active_elem_indices]
    env_util = np.zeros(assembler.n_active_elem, dtype=np.float64)
    env_fos = np.full(assembler.n_active_elem, MAX_REPORTED_FOS, dtype=np.float64)
    env_sig_z = np.zeros(assembler.n_active_elem, dtype=np.float64)
    env_vm = np.zeros(assembler.n_active_elem, dtype=np.float64)

    lc_results: list[LoadCaseFeaMetrics] = []
    worst_min_fos = MAX_REPORTED_FOS
    worst_max_disp = 0.0
    worst_sig_z = 0.0
    worst_sig_xy = 0.0
    worst_tau_xz = 0.0
    worst_vm = 0.0
    governing_mode = FAILURE_MODE_NAMES[0]
    governing_lc = spec.load_cases[0].name
    hotspot_mm: Vec3 = (
        float(active_centers[0, 0]),
        float(active_centers[0, 1]),
        float(active_centers[0, 2]),
    )

    for lc in spec.load_cases:
        matched_nodes = _match_nodes_for_region(
            node_coords, lc.region, resolved_grid, domain_mm=domain_mm
        )
        matched_nodes = matched_nodes[active_node_mask[matched_nodes]]
        if len(matched_nodes) == 0:
            raise ValueError(
                f"LoadCase {lc.name!r} matched 0 active solid nodes on "
                f"{resolved_grid.nx}x{resolved_grid.ny}x{resolved_grid.nz} grid"
            )

        rhs_full = np.zeros(resolved_grid.dof_count, dtype=np.float64)
        for ax_i in range(3):
            f_comp = float(lc.force_n[ax_i])
            if abs(f_comp) <= 1e-15:
                continue
            dofs = 3 * matched_nodes + ax_i
            free_dofs = dofs[~fixed_dofs_flat[dofs]]
            if len(free_dofs) > 0:
                rhs_full[free_dofs] += f_comp / float(len(free_dofs))

        rhs_act = assembler.restrict_vector(rhs_full)
        rhs_act[assembler.fixed_dofs_flat] = 0.0
        if float(np.linalg.norm(rhs_act)) <= 1e-15:
            raise ValueError(
                f"LoadCase {lc.name!r} has zero net force on free active DOFs "
                "(all loaded nodes are constrained on the loaded axis)"
            )

        u_act, cg_iters, rel_res = _solve_single_rhs(
            pyamg, k_csr, ml_hierarchy, m_precond, rhs_act, rtol=1e-6
        )
        u_act[assembler.fixed_dofs_flat] = 0.0

        u_nodes = u_act.reshape(assembler.n_active_nodes, 3)
        disp_mag = np.linalg.norm(u_nodes, axis=1)
        lc_max_disp = float(np.max(disp_mag)) if len(disp_mag) > 0 else 0.0

        st = evaluate_orthotropic_element_stress(
            u_act,
            assembler,
            c_mat,
            build_direction=spec.build_direction,
            sigma_xy_allow_mpa=mat_mech.sigma_xy_allow_mpa,
            sigma_z_allow_mpa=mat_mech.sigma_z_allow_mpa,
            tau_xz_allow_mpa=mat_mech.tau_xz_allow_mpa,
            b_center=b_center,
        )

        hot_idx = int(np.argmax(st.utilization))
        lc_min_fos = float(st.fos[hot_idx])
        lc_sig_z = float(np.max(st.sigma_build_tension_mpa))
        lc_sig_xy = float(np.max(st.sigma_inplane_mpa))
        lc_tau_xz = float(np.max(st.tau_interlayer_mpa))
        lc_vm = float(np.max(st.von_mises_mpa))
        lc_mode = FAILURE_MODE_NAMES[int(st.failure_mode_idx[hot_idx])]
        lc_hot: Vec3 = (
            round(float(active_centers[hot_idx, 0]), 3),
            round(float(active_centers[hot_idx, 1]), 3),
            round(float(active_centers[hot_idx, 2]), 3),
        )

        lc_results.append(
            LoadCaseFeaMetrics(
                name=lc.name,
                force_n=lc.force_n,
                max_displacement_mm=round(lc_max_disp, 6),
                max_sigma_z_mpa=round(lc_sig_z, 4),
                max_sigma_xy_mpa=round(lc_sig_xy, 4),
                max_tau_xz_mpa=round(lc_tau_xz, 4),
                max_von_mises_mpa=round(lc_vm, 4),
                min_fos=round(lc_min_fos, 4),
                governing_failure_mode=lc_mode,
                hotspot_cad_mm=lc_hot,
                cg_iters=cg_iters,
                rel_residual=float(f"{rel_res:.3e}"),
            )
        )

        env_util = np.maximum(env_util, st.utilization)
        env_fos = np.minimum(env_fos, st.fos)
        env_sig_z = np.maximum(env_sig_z, st.sigma_build_tension_mpa)
        env_vm = np.maximum(env_vm, st.von_mises_mpa)

        worst_max_disp = max(worst_max_disp, lc_max_disp)
        worst_sig_z = max(worst_sig_z, lc_sig_z)
        worst_sig_xy = max(worst_sig_xy, lc_sig_xy)
        worst_tau_xz = max(worst_tau_xz, lc_tau_xz)
        worst_vm = max(worst_vm, lc_vm)
        if lc_min_fos < worst_min_fos:
            worst_min_fos = lc_min_fos
            governing_mode = lc_mode
            governing_lc = lc.name
            hotspot_mm = lc_hot

    elapsed_solve = time.perf_counter() - t_solve_start
    verdict = _resolve_fea_verdict(worst_min_fos, spec.target_fos)

    if governing_mode == "z_interlayer_tension" and worst_min_fos < spec.target_fos:
        warnings_list.append(
            f"Interlayer Z-tension delamination risk ({worst_sig_z:.2f} MPa vs "
            f"{mat_mech.sigma_z_allow_mpa:.1f} MPa allowable, FoS={worst_min_fos:.2f}): "
            "re-orient part so primary bending tension lies in the XY layer plane or add ribs."
        )

    allowables_map = {
        "sigma_xy_allow_mpa": float(mat_mech.sigma_xy_allow_mpa),
        "sigma_z_allow_mpa": float(mat_mech.sigma_z_allow_mpa),
        "tau_xz_allow_mpa": float(mat_mech.tau_xz_allow_mpa),
    }

    report = StructuralFeaReport(
        material_id=spec.material_id.value,
        build_direction=spec.build_direction,
        target_fos=spec.target_fos,
        verdict=verdict,
        min_fos=round(worst_min_fos, 4),
        max_displacement_mm=round(worst_max_disp, 6),
        max_sigma_z_mpa=round(worst_sig_z, 4),
        max_sigma_xy_mpa=round(worst_sig_xy, 4),
        max_tau_xz_mpa=round(worst_tau_xz, 4),
        max_von_mises_mpa=round(worst_vm, 4),
        governing_failure_mode=governing_mode,
        governing_load_case=governing_lc,
        hotspot_cad_mm=hotspot_mm,
        allowables_mpa=allowables_map,
        grid=resolved_grid,
        active_voxels=active_count,
        active_dofs=assembler.n_active_dofs,
        fixed_dofs=fixed_dof_count,
        load_case_results=lc_results,
        elapsed_solve_s=round(elapsed_solve, 4),
        elapsed_total_s=round(time.perf_counter() - t_total_start, 4),
        heatmap_path=None,
        warnings=warnings_list,
    )

    rendered_heatmap: Path | None = None
    if heatmap_path is not None:
        rendered_heatmap = render_fea_heatmap(
            active_mask_3d=active_3d,
            grid=resolved_grid,
            element_utilization=env_util,
            report=report,
            out_path=heatmap_path,
            source_mesh=source_mesh,
        )
        report = report.model_copy(
            update={
                "heatmap_path": str(rendered_heatmap),
                "elapsed_total_s": round(time.perf_counter() - t_total_start, 4),
            }
        )

    return StructuralFeaResult(
        report=report,
        grid=resolved_grid,
        active_mask_3d=active_3d,
        element_utilization=env_util,
        element_fos=env_fos,
        element_sigma_z_mpa=env_sig_z,
        element_von_mises_mpa=env_vm,
        active_voxel_centers_mm=active_centers,
        heatmap_path=rendered_heatmap,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy + Pillow Multi-View 3D Stress/FoS Hotspot Heatmap Renderer
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=12)
def _load_font(size: int) -> Any:
    from PIL import ImageFont

    for cand in _FONT_CANDIDATES:
        if os.path.isfile(cand):
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _utilization_to_rgb(util: np.ndarray) -> np.ndarray:
    """Map orthotropic utilization ``u = 1 / FoS`` to high-contrast engineering RGB ``uint8``.

    Color stops:
    - ``0.00`` (zero stress): deep studio blue ``(37, 99, 235)``
    - ``0.33`` (FoS = 3.0): cyan-teal ``(20, 184, 166)``
    - ``0.50`` (FoS = 2.0): emerald green ``(34, 197, 94)``
    - ``0.75`` (FoS = 1.33): amber yellow ``(245, 158, 11)``
    - ``1.00`` (FoS = 1.0): danger red ``(239, 68, 68)``
    - ``1.30+`` (FoS <= 0.77): bright magenta-red ``(236, 72, 153)``
    """
    u = np.clip(np.asarray(util, dtype=np.float64), 0.0, 1.30)
    stops = np.array([0.0, 0.33, 0.50, 0.75, 1.00, 1.30], dtype=np.float64)
    colors = np.array(
        [
            [37.0, 99.0, 235.0],
            [20.0, 184.0, 166.0],
            [34.0, 197.0, 94.0],
            [245.0, 158.0, 11.0],
            [239.0, 68.0, 68.0],
            [236.0, 72.0, 153.0],
        ],
        dtype=np.float64,
    )
    out = np.empty((len(u), 3), dtype=np.float64)
    for ch in range(3):
        out[:, ch] = np.interp(u, stops, colors[:, ch])
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _build_voxel_surface_triangles(
    active_mask_3d: np.ndarray,
    grid: VoxelGrid,
    element_utilization: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract outward-wound exposed voxel boundary triangles with exact per-voxel RGB colors."""
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    ox, oy, oz = grid.origin_mm
    dx, dy, dz = grid.dx_mm, grid.dy_mm, grid.dz_mm

    util_3d = np.zeros((nx, ny, nz), dtype=np.float64)
    util_3d.ravel()[active_mask_3d.ravel()] = np.asarray(element_utilization, dtype=np.float64)

    # 6 face definitions: (neighbor_shift_slice, local_quad_corners_ccw_outward)
    face_defs: tuple[tuple[np.ndarray, tuple[tuple[int, int, int], ...]], ...] = (
        # -X face (outward normal -X)
        (
            np.concatenate(
                [
                    active_mask_3d[0:1, :, :],
                    active_mask_3d[1:, :, :] & ~active_mask_3d[:-1, :, :],
                ],
                axis=0,
            ),
            ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
        ),
        # +X face (outward normal +X)
        (
            np.concatenate(
                [
                    active_mask_3d[:-1, :, :] & ~active_mask_3d[1:, :, :],
                    active_mask_3d[-1:, :, :],
                ],
                axis=0,
            ),
            ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
        ),
        # -Y face (outward normal -Y)
        (
            np.concatenate(
                [
                    active_mask_3d[:, 0:1, :],
                    active_mask_3d[:, 1:, :] & ~active_mask_3d[:, :-1, :],
                ],
                axis=1,
            ),
            ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
        ),
        # +Y face (outward normal +Y)
        (
            np.concatenate(
                [
                    active_mask_3d[:, :-1, :] & ~active_mask_3d[:, 1:, :],
                    active_mask_3d[:, -1:, :],
                ],
                axis=1,
            ),
            ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
        ),
        # -Z face (outward normal -Z)
        (
            np.concatenate(
                [
                    active_mask_3d[:, :, 0:1],
                    active_mask_3d[:, :, 1:] & ~active_mask_3d[:, :, :-1],
                ],
                axis=2,
            ),
            ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
        ),
        # +Z face (outward normal +Z)
        (
            np.concatenate(
                [
                    active_mask_3d[:, :, :-1] & ~active_mask_3d[:, :, 1:],
                    active_mask_3d[:, :, -1:],
                ],
                axis=2,
            ),
            ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
        ),
    )

    verts_chunks: list[np.ndarray] = []
    tris_chunks: list[np.ndarray] = []
    util_chunks: list[np.ndarray] = []
    v_offset = 0

    for exposed_mask, corners in face_defs:
        ix, iy, iz = np.nonzero(exposed_mask)
        n_q = len(ix)
        if n_q == 0:
            continue
        q_verts = np.empty((n_q, 4, 3), dtype=np.float64)
        for ci, (cx, cy, cz) in enumerate(corners):
            q_verts[:, ci, 0] = ox + (ix + cx) * dx
            q_verts[:, ci, 1] = oy + (iy + cy) * dy
            q_verts[:, ci, 2] = oz + (iz + cz) * dz
        verts_chunks.append(q_verts.reshape(-1, 3))

        base = v_offset + np.arange(n_q, dtype=np.int64) * 4
        t0 = np.column_stack([base, base + 1, base + 2])
        t1 = np.column_stack([base, base + 2, base + 3])
        tris_chunks.append(np.vstack([t0, t1]))

        q_util = util_3d[ix, iy, iz]
        util_chunks.append(np.concatenate([q_util, q_util]))
        v_offset += 4 * n_q

    if not verts_chunks:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.int64),
            np.zeros((0, 3), dtype=np.uint8),
        )

    verts = np.vstack(verts_chunks)
    tris = np.vstack(tris_chunks)
    face_utils = np.concatenate(util_chunks)
    face_rgb = _utilization_to_rgb(face_utils)
    return verts, tris, face_rgb


def _project_point_matching_rasterizer(
    pt_mm: Vec3,
    *,
    verts: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    width: int,
    height: int,
    margin_ratio: float = 0.14,
) -> tuple[float, float]:
    """Project a 3D CAD point to exact pixel coordinates matching ``rasterize_mesh_view``."""
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    center = 0.5 * (bmin + bmax)
    rel = verts - center
    u_all = rel @ right
    v_all = rel @ up
    u_min, u_max = float(u_all.min()), float(u_all.max())
    v_min, v_max = float(v_all.min()), float(v_all.max())
    span_u = max(u_max - u_min, 1e-3)
    span_v = max(v_max - v_min, 1e-3)
    avail_w = max(10.0, width * (1.0 - 2.0 * margin_ratio))
    avail_h = max(10.0, height * (1.0 - 2.0 * margin_ratio))
    scale = min(avail_w / span_u, avail_h / span_v)
    u_mid = 0.5 * (u_min + u_max)
    v_mid = 0.5 * (v_min + v_max)

    rel_pt = np.array([pt_mm[0], pt_mm[1], pt_mm[2]], dtype=np.float64) - center
    u_pt = float(rel_pt @ right)
    v_pt = float(rel_pt @ up)
    sx = (u_pt - u_mid) * scale + width * 0.5
    sy = -(v_pt - v_mid) * scale + height * 0.5
    return (sx, sy)


def _draw_hotspot_reticle(
    draw: Any,
    px: float,
    py: float,
    *,
    label: str,
    font: Any,
    bounds: tuple[int, int, int, int],
) -> None:
    bx0, by0, bx1, by1 = bounds
    cx = min(max(px, bx0 + 12.0), bx1 - 12.0)
    cy = min(max(py, by0 + 12.0), by1 - 12.0)
    r_outer = 11.0
    r_inner = 4.0
    draw.ellipse(
        (cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer),
        outline=(255, 255, 255),
        width=2,
    )
    draw.ellipse(
        (cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner),
        fill=(239, 68, 68),
        outline=(255, 255, 255),
        width=1,
    )
    draw.line([(cx - 16.0, cy), (cx - 6.0, cy)], fill=(255, 255, 255), width=2)
    draw.line([(cx + 6.0, cy), (cx + 16.0, cy)], fill=(255, 255, 255), width=2)
    draw.line([(cx, cy - 16.0), (cx, cy - 6.0)], fill=(255, 255, 255), width=2)
    draw.line([(cx, cy + 6.0), (cx, cy + 16.0)], fill=(255, 255, 255), width=2)

    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = float(tb[2] - tb[0]), float(tb[3] - tb[1])
    lx = cx + 16.0 if cx + 22.0 + tw < bx1 else max(bx0 + 6.0, cx - tw - 24.0)
    ly = max(by0 + 6.0, min(by1 - th - 10.0, cy - th * 0.5 - 3.0))
    draw.rounded_rectangle(
        (lx - 5.0, ly - 2.0, lx + tw + 5.0, ly + th + 4.0),
        radius=4,
        fill=(15, 17, 23),
        outline=(239, 68, 68),
        width=1,
    )
    draw.text((lx, ly), label, fill=(254, 226, 226), font=font)


def render_fea_heatmap(
    *,
    active_mask_3d: np.ndarray,
    grid: VoxelGrid,
    element_utilization: np.ndarray,
    report: StructuralFeaReport,
    out_path: Path | str,
    source_mesh: Any | None = None,
) -> Path:
    """Render a 4-panel 3D orthotropic FEA stress/FoS hotspot heatmap PNG (1600x1000)."""
    from PIL import Image, ImageDraw
    from scipy.spatial import cKDTree

    from harness.render.rasterizer import compute_camera_basis, rasterize_mesh_view

    target = Path(out_path)
    width, height = 1600, 1000
    canvas = Image.new("RGB", (width, height), _BG_CANVAS)
    draw = ImageDraw.Draw(canvas)

    font_h1 = _load_font(21)
    font_title = _load_font(15)
    font_badge = _load_font(13)
    font_small = _load_font(12)
    font_tiny = _load_font(11)

    # Choose voxel boundary surface (exact per-voxel gradient) unless source mesh is finely
    # tessellated (max edge <= 1.5 * voxel pitch), in which case map stress onto smooth CAD mesh.
    use_source_mesh = False
    if source_mesh is not None and len(getattr(source_mesh, "faces", ())) >= 200:
        src_v = np.asarray(source_mesh.vertices, dtype=np.float64)
        src_f = np.asarray(source_mesh.faces, dtype=np.int64)
        e0 = np.linalg.norm(src_v[src_f[:, 1]] - src_v[src_f[:, 0]], axis=1)
        e1 = np.linalg.norm(src_v[src_f[:, 2]] - src_v[src_f[:, 1]], axis=1)
        e2 = np.linalg.norm(src_v[src_f[:, 0]] - src_v[src_f[:, 2]], axis=1)
        max_edge = float(np.percentile(np.maximum(np.maximum(e0, e1), e2), 95))
        if max_edge <= 1.5 * max(grid.dx_mm, grid.dy_mm, grid.dz_mm):
            use_source_mesh = True

    if use_source_mesh and source_mesh is not None:
        verts = np.asarray(source_mesh.vertices, dtype=np.float64)
        tris = np.asarray(source_mesh.faces, dtype=np.int64)
        tri_centers = verts[tris].mean(axis=1)
        all_centers = _grid_voxel_centers(grid)
        act_centers = all_centers[active_mask_3d.ravel()]
        tree = cKDTree(act_centers)
        _, nearest_idx = tree.query(tri_centers)
        tri_util = np.asarray(element_utilization, dtype=np.float64)[nearest_idx]
        face_rgb = _utilization_to_rgb(tri_util)
    else:
        verts, tris, face_rgb = _build_voxel_surface_triangles(
            active_mask_3d, grid, element_utilization
        )

    # Header bar
    header_h = 68
    draw.rectangle((0, 0, width, header_h), fill=_BG_HEADER)
    draw.line([(0, header_h), (width, header_h)], fill=_BORDER, width=1)
    draw.text(
        (20, 20),
        "1-STEP STATIC ORTHOTROPIC FEA — STRESS & FoS HOTSPOT HEATMAP",
        fill=_TEXT_PRIMARY,
        font=font_h1,
    )

    verdict_col = {
        "PASS": _BADGE_PASS,
        "WARN": _BADGE_WARN,
        "FAIL": _BADGE_FAIL,
    }[report.verdict]
    badges: list[tuple[str, tuple[int, int, int]]] = [
        (f"MAT: {report.material_id.upper()}", _BADGE_SLATE),
        (f"BUILD {report.build_direction}", _BADGE_BLUE),
        (f"MIN FoS: {report.min_fos:.2f}", verdict_col),
        (f"VERDICT: {report.verdict}", verdict_col),
    ]
    badge_ws: list[int] = []
    for text_b, _ in badges:
        bb = draw.textbbox((0, 0), text_b, font=font_badge)
        badge_ws.append(round(bb[2] - bb[0]) + 22)
    bx = width - 20 - (sum(badge_ws) + 10 * (len(badges) - 1))
    for (text_b, col_b), bw in zip(badges, badge_ws, strict=True):
        draw.rounded_rectangle((bx, 18, bx + bw, 48), radius=6, fill=col_b)
        draw.text((bx + 11, 25), text_b, fill=_TEXT_PRIMARY, font=font_badge)
        bx += bw + 10

    # 2x2 Panel grid
    gap = 16
    top = header_h + gap
    pw = (width - 3 * gap) // 2
    ph = (height - top - 2 * gap) // 2

    ortho_views = [
        (
            (gap, top, gap + pw, top + ph),
            "Front View (X-Z Plane, Looking +Y)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, -1.0, 0.0]),
        ),
        (
            (2 * gap + pw, top, width - gap, top + ph),
            "Top View (X-Y Plane, Looking -Z)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ),
        (
            (gap, top + ph + gap, gap + pw, height - gap),
            "Right View (Y-Z Plane, Looking -X)",
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
        ),
    ]

    hot_lbl = f"HOTSPOT FoS={report.min_fos:.2f}"
    for pbox, title, r_vec, u_vec, c_vec in ortho_views:
        x0, y0, x1, y1 = pbox
        draw.rounded_rectangle(pbox, radius=10, fill=_BG_PANEL, outline=_BORDER, width=1)
        draw.text((x0 + 14, y0 + 10), title, fill=_TEXT_PRIMARY, font=font_title)
        vx0, vy0, vx1, vy1 = x0 + 8, y0 + 36, x1 - 8, y1 - 24
        vw, vh = max(40, vx1 - vx0), max(40, vy1 - vy0)
        if len(verts) > 0 and len(tris) > 0:
            res = rasterize_mesh_view(
                verts,
                tris,
                width=vw,
                height=vh,
                right=r_vec,
                up=u_vec,
                cam_dir=c_vec,
                color_mode="material",
                bg_rgb=_BG_PANEL,
                face_colors_rgb=face_rgb,
            )
            canvas.paste(res.image, (vx0, vy0))
            hx, hy = _project_point_matching_rasterizer(
                report.hotspot_cad_mm,
                verts=verts,
                right=r_vec,
                up=u_vec,
                width=vw,
                height=vh,
            )
            _draw_hotspot_reticle(
                draw,
                vx0 + hx,
                vy0 + hy,
                label=hot_lbl,
                font=font_tiny,
                bounds=(vx0, vy0, vx1, vy1),
            )
        footer = (
            f"Hotspot: ({report.hotspot_cad_mm[0]:.1f}, {report.hotspot_cad_mm[1]:.1f}, "
            f"{report.hotspot_cad_mm[2]:.1f}) mm  |  Max disp: {report.max_displacement_mm:.3f} mm"
        )
        draw.text((x0 + 14, y1 - 20), footer, fill=_TEXT_MUTED, font=font_small)

    # Panel 4 (Bottom-Right): 3D Isometric view + FoS colorbar + metrics summary
    p_br = (2 * gap + pw, top + ph + gap, width - gap, height - gap)
    x0, y0, x1, y1 = p_br
    draw.rounded_rectangle(p_br, radius=10, fill=_BG_PANEL, outline=_BORDER, width=1)
    draw.text(
        (x0 + 14, y0 + 10),
        "3D Isometric Heatmap & Orthotropic Safety Summary",
        fill=_TEXT_PRIMARY,
        font=font_title,
    )

    iso_x1 = x0 + int((x1 - x0) * 0.52)
    iso_vx0, iso_vy0, iso_vx1, iso_vy1 = x0 + 8, y0 + 36, iso_x1 - 6, y1 - 12
    iso_vw, iso_vh = max(40, iso_vx1 - iso_vx0), max(40, iso_vy1 - iso_vy0)
    iso_r, iso_u, iso_c = compute_camera_basis(38.0, 28.0)
    if len(verts) > 0 and len(tris) > 0:
        iso_res = rasterize_mesh_view(
            verts,
            tris,
            width=iso_vw,
            height=iso_vh,
            right=iso_r,
            up=iso_u,
            cam_dir=iso_c,
            color_mode="material",
            bg_rgb=_BG_PANEL,
            face_colors_rgb=face_rgb,
        )
        canvas.paste(iso_res.image, (iso_vx0, iso_vy0))
        hx, hy = _project_point_matching_rasterizer(
            report.hotspot_cad_mm,
            verts=verts,
            right=iso_r,
            up=iso_u,
            width=iso_vw,
            height=iso_vh,
        )
        _draw_hotspot_reticle(
            draw,
            iso_vx0 + hx,
            iso_vy0 + hy,
            label=hot_lbl,
            font=font_tiny,
            bounds=(iso_vx0, iso_vy0, iso_vx1, iso_vy1),
        )

    # Right column: horizontal colorbar + structured allowables & stress breakdown
    rx = iso_x1 + 12
    ry = y0 + 40
    col_w = max(80, x1 - 14 - rx)
    draw.line([(iso_x1 + 2, y0 + 38), (iso_x1 + 2, y1 - 12)], fill=_BORDER, width=1)

    draw.text((rx, ry), "UTILIZATION (1 / FoS) SCALE:", fill=_TEXT_PRIMARY, font=font_small)
    ry += 18
    bar_h = 16
    bar_w = max(60, col_w - 4)
    u_grad = np.linspace(0.0, 1.30, bar_w, dtype=np.float64)
    rgb_grad = _utilization_to_rgb(u_grad)
    for px_i in range(bar_w):
        c_px = (int(rgb_grad[px_i, 0]), int(rgb_grad[px_i, 1]), int(rgb_grad[px_i, 2]))
        draw.line([(rx + px_i, ry), (rx + px_i, ry + bar_h)], fill=c_px, width=1)
    draw.rectangle((rx, ry, rx + bar_w, ry + bar_h), outline=_BORDER, width=1)
    ry += bar_h + 4
    draw.text((rx, ry), "FoS>=3", fill=_TEXT_MUTED, font=font_tiny)
    draw.text((rx + int(bar_w * 0.36), ry), "2.0", fill=_BADGE_PASS, font=font_tiny)
    draw.text((rx + int(bar_w * 0.72), ry), "1.0", fill=_BADGE_FAIL, font=font_tiny)
    draw.text((rx + bar_w - 30, ry), "FAIL", fill=(236, 72, 153), font=font_tiny)
    ry += 22
    draw.line([(rx, ry), (x1 - 14, ry)], fill=_BORDER, width=1)
    ry += 10

    allow_z = report.allowables_mpa.get("sigma_z_allow_mpa", 14.0)
    allow_xy = report.allowables_mpa.get("sigma_xy_allow_mpa", 35.0)
    allow_tau = report.allowables_mpa.get("tau_xz_allow_mpa", 11.0)

    sig_z_col = (
        _BADGE_FAIL
        if report.max_sigma_z_mpa >= allow_z
        else (
            _BADGE_WARN
            if report.max_sigma_z_mpa >= allow_z / report.target_fos
            else _TEXT_PRIMARY
        )
    )
    rows: list[tuple[str, tuple[int, int, int]]] = [
        (f"Verdict:     {report.verdict} (target FoS >= {report.target_fos:.1f})", verdict_col),
        (f"Min FoS:     {report.min_fos:.2f} [{report.governing_failure_mode}]", verdict_col),
        (f"Load Case:   {report.governing_load_case}", _TEXT_PRIMARY),
        (f"Sigma-Z:     {report.max_sigma_z_mpa:.2f} / {allow_z:.1f} MPa (interlayer)", sig_z_col),
        (
            f"Sigma-XY:    {report.max_sigma_xy_mpa:.2f} / {allow_xy:.1f} MPa (in-plane)",
            _TEXT_PRIMARY,
        ),
        (f"Tau-XZ:      {report.max_tau_xz_mpa:.2f} / {allow_tau:.1f} MPa (shear)", _TEXT_PRIMARY),
        (f"Von Mises:   {report.max_von_mises_mpa:.2f} MPa", _TEXT_MUTED),
        (f"Max Disp:    {report.max_displacement_mm:.4f} mm", _TEXT_PRIMARY),
        (
            f"Hotspot mm:  ({report.hotspot_cad_mm[0]:.1f}, {report.hotspot_cad_mm[1]:.1f}, "
            f"{report.hotspot_cad_mm[2]:.1f})",
            _TEXT_MUTED,
        ),
        (
            f"Grid / DOFs: {grid.nx}x{grid.ny}x{grid.nz} "
            f"({report.active_voxels:,} vox, {report.active_dofs:,} DOFs)",
            _TEXT_MUTED,
        ),
        (f"Solve Time:  {report.elapsed_solve_s:.2f} s (1-step FP64 SA-AMG)", _TEXT_MUTED),
    ]
    for line, col in rows:
        if ry + 16 > y1 - 8:
            break
        draw.text((rx, ry), line[:54], fill=col, font=font_small)
        ry += 20

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=False)
    atomic_write_bytes(target, buf.getvalue())
    return target


# ---------------------------------------------------------------------------
# OS-Sandboxed Subprocess Execution & CLI Entrypoint
# ---------------------------------------------------------------------------
def run_fea_worker_subprocess(
    *,
    repo_root: Path,
    spec_file: Path,
    mesh_file: Path,
    out_dir: Path,
    timeout_s: int = 60,
    max_rss_mib: int | None = None,
    use_seatbelt: bool | None = None,
) -> FeaSubprocessResult:
    """Execute ``python -B -m harness.topopt.fea_check`` inside the OS sandbox."""
    from harness.cad_sandbox import (
        SEATBELT_EXECUTABLE,
        WORKER_MAX_RSS_MIB,
        build_sandbox_env,
        build_seatbelt_profile,
        collect_python_runtime_read_roots,
        get_harness_package_src_dir,
        is_seatbelt_available,
        parse_runner_meta,
        run_monitored_subprocess,
        stage_readonly_calibration_root,
    )

    clamped_timeout = max(10, min(int(timeout_s), 180))
    rss_cap = WORKER_MAX_RSS_MIB if max_rss_mib is None else int(max_rss_mib)
    src_dir = get_harness_package_src_dir()
    real_out_dir = Path(os.path.realpath(out_dir))
    real_out_dir.mkdir(parents=True, exist_ok=True)
    real_spec_file = Path(os.path.realpath(spec_file))
    real_mesh_file = Path(os.path.realpath(mesh_file))

    extra_read_files: list[Path] = [real_spec_file, real_mesh_file]
    try:
        raw_spec_doc = json.loads(real_spec_file.read_text(encoding="utf-8"))
        if isinstance(raw_spec_doc, dict):
            for key in ("fixed_regions", "load_cases"):
                entries = raw_spec_doc.get(key)
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    reg = entry.get("region") if isinstance(entry, dict) else None
                    if (
                        isinstance(reg, dict)
                        and reg.get("kind") == "mesh"
                        and isinstance(reg.get("mesh_path"), str)
                        and reg["mesh_path"].strip()
                    ):
                        mp = Path(os.path.realpath(reg["mesh_path"].strip()))
                        if mp not in extra_read_files:
                            extra_read_files.append(mp)
    except (OSError, ValueError):
        pass
    seatbelt_enabled = (
        is_seatbelt_available()
        if use_seatbelt is None
        else (bool(use_seatbelt) and is_seatbelt_available())
    )

    with (
        tempfile.TemporaryDirectory(prefix="harness-fea-tmp-") as work_tmp_raw,
        tempfile.TemporaryDirectory(prefix="harness-fea-sb-") as sb_dir_raw,
    ):
        work_tmp = Path(os.path.realpath(work_tmp_raw))
        sb_dir = Path(os.path.realpath(sb_dir_raw))
        staged_root = stage_readonly_calibration_root(repo_root, sb_dir)

        pythonpath_parts = [os.path.realpath(src_dir)]
        read_dirs: list[Path | str] = [
            src_dir,
            real_out_dir,
            out_dir,
            work_tmp,
            staged_root,
        ]
        all_read_roots = list(
            dict.fromkeys(
                [
                    *collect_python_runtime_read_roots(),
                    *(os.path.realpath(str(d)) for d in read_dirs),
                ]
            )
        )
        all_read_files = [os.path.realpath(str(f)) for f in extra_read_files]

        env = build_sandbox_env(
            work_tmp=work_tmp,
            pythonpath_parts=pythonpath_parts,
            staged_repo_root=staged_root,
            read_roots=all_read_roots,
            read_files=all_read_files,
            rlimit_cpu_s=clamped_timeout + 15,
        )

        worker_cmd = [
            sys.executable,
            "-B",
            "-m",
            "harness.topopt.fea_check",
            "--spec",
            str(real_spec_file),
            "--mesh",
            str(real_mesh_file),
            "--out-dir",
            str(real_out_dir),
            "--repo-root",
            str(staged_root),
        ]

        sandbox_backend = "audit_hook"
        if seatbelt_enabled:
            sb_profile = build_seatbelt_profile(
                write_dirs=(real_out_dir, out_dir, work_tmp),
                read_dirs=read_dirs,
                read_files=extra_read_files,
                deny_write_dirs=(staged_root,),
                executable=sys.executable,
            )
            sb_path = Path(sb_dir_raw) / "fea_worker.sb"
            sb_path.write_text(sb_profile, encoding="utf-8")
            cmd = [str(SEATBELT_EXECUTABLE), "-f", str(sb_path), *worker_cmd]
            sandbox_backend = "seatbelt+audit_hook"
        else:
            cmd = worker_cmd

        mon = run_monitored_subprocess(
            cmd,
            cwd=real_out_dir,
            env=env,
            timeout_s=clamped_timeout,
            max_rss_mib=rss_cap,
        )

    meta = (
        parse_runner_meta(mon.stdout)
        if mon.returncode == 0 and not mon.timed_out and not mon.rss_exceeded
        else {}
    )
    return FeaSubprocessResult(
        ok=mon.returncode == 0 and not mon.timed_out and not mon.rss_exceeded,
        returncode=mon.returncode,
        stdout=mon.stdout,
        stderr=mon.stderr,
        timed_out=mon.timed_out,
        rss_exceeded=mon.rss_exceeded,
        peak_rss_mib=mon.peak_rss_mib,
        sandbox_backend=sandbox_backend,
        exec_error=mon.exec_error,
        runner_meta=meta,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for isolated static FEA worker (``python -B -m harness.topopt.fea_check``)."""
    from harness.cad_sandbox import apply_worker_rlimits
    from harness.cad_subprocess_worker import make_cad_audit_hook

    parser = argparse.ArgumentParser(
        prog="harness.topopt.fea_check",
        description="Isolated 1-step static orthotropic linear FEA worker.",
    )
    parser.add_argument("--spec", type=Path, required=True, help="StructuralFeaSpec JSON file.")
    parser.add_argument("--mesh", type=Path, required=True, help="Input CAD mesh/STEP file.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output artifact directory.")
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args(argv)

    cpu_s = int(os.environ.get("HARNESS_RLIMIT_CPU_S", "90"))
    apply_worker_rlimits(cpu_seconds=cpu_s)

    out_dir_real = Path(os.path.realpath(args.out_dir))
    out_dir_real.mkdir(parents=True, exist_ok=True)
    work_tmp_real = Path(
        os.path.realpath(os.environ.get("HARNESS_CAD_TMPDIR") or tempfile.gettempdir())
    )
    tempfile.tempdir = str(work_tmp_real)

    read_roots: list[str] | None = None
    raw_read_roots = os.environ.get("HARNESS_SANDBOX_READ_ROOTS")
    if raw_read_roots:
        parsed_rr = json.loads(raw_read_roots)
        if isinstance(parsed_rr, list):
            read_roots = [os.path.realpath(str(r)) for r in parsed_rr if isinstance(r, str)]
    read_files: list[str] = [os.path.realpath(args.spec), os.path.realpath(args.mesh)]
    raw_read_files = os.environ.get("HARNESS_SANDBOX_READ_FILES")
    if raw_read_files:
        parsed_rf = json.loads(raw_read_files)
        if isinstance(parsed_rf, list):
            read_files.extend(os.path.realpath(str(f)) for f in parsed_rf if isinstance(f, str))

    sys.addaudithook(
        make_cad_audit_hook(
            allowed_roots=(out_dir_real, work_tmp_real),
            allowed_read_roots=read_roots,
            allowed_read_files=read_files,
        )
    )

    try:
        raw_spec = json.loads(args.spec.read_text(encoding="utf-8"))
        spec = StructuralFeaSpec.model_validate(raw_spec)
        cal = load_calibration_profile(
            repo_root=args.repo_root.resolve() if args.repo_root is not None else None
        )
        heatmap_out = out_dir_real / FEA_HEATMAP_PNG
        res = run_structural_fea(
            mesh_or_path=args.mesh.resolve(),
            fixed_regions=spec.fixed_regions,
            load_cases=spec.load_cases,
            material=spec.material_id,
            build_direction=spec.build_direction,
            voxel_size_mm=spec.voxel_size_mm,
            max_voxels=spec.max_voxels,
            target_fos=spec.target_fos,
            heatmap_path=heatmap_out,
            profile=cal,
        )
        renders_dir = out_dir_real / IterationFiles.RENDERS_DIR
        renders_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(renders_dir / FEA_HEATMAP_PNG, heatmap_out.read_bytes())

        report_out = out_dir_real / FEA_REPORT_JSON
        report_persisted = res.report.model_copy(update={"heatmap_path": FEA_HEATMAP_PNG})
        atomic_write_text(report_out, report_persisted.model_dump_json(indent=2) + "\n")
    except TopOptDependencyError as exc:
        print(f"TopOptDependencyError: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary = {
        "ok": True,
        "verdict": report_persisted.verdict,
        "min_fos": report_persisted.min_fos,
        "report_sha256": sha256_file(report_out),
        "heatmap_sha256": sha256_file(heatmap_out),
    }
    print(json.dumps(summary, separators=(",", ":")))
    return 0


__all__ = [
    "FEA_HEATMAP_PNG",
    "FEA_REPORT_JSON",
    "FeaSubprocessResult",
    "FeaVerdict",
    "LoadCaseFeaMetrics",
    "StructuralFeaReport",
    "StructuralFeaResult",
    "StructuralFeaSpec",
    "main",
    "render_fea_heatmap",
    "run_fea_worker_subprocess",
    "run_structural_fea",
    "voxelize_mesh_for_fea",
]

if __name__ == "__main__":
    raise SystemExit(main())
