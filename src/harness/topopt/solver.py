"""FP64 CPU vectorized 3D FDM-aware SIMP + Langelaar overhang + SA-AMG topology optimizer.

Physics & numerics contract:
- IEEE-754 ``float64`` strictly on CPU (zero FP32, zero GPU).
- Transversely isotropic orthotropic H8 element stiffness ``K_e(dx, dy, dz, C)`` via
  2x2x2 Gauss quadrature aligned to ``spec.build_direction``.
- Physical-mm ``cKDTree`` spherical cone filter enforcing ``min_member_size_mm >= 2.0 mm``.
- Smooth Heaviside projection with ``beta``-continuation.
- 3D Langelaar 5-element cross-stencil overhang filter (max-scaled ``smax`` ``P=40, Q=37.678``,
  diagonal-exact ``smin``, exact top-to-bottom adjoint, supporting all 6 build directions).
- Pre-indexed ``(3, 3)`` BSR stiffness assembly + ``pyamg.smoothed_aggregation_solver``
  with 6 centered rigid-body modes, AMG hierarchy reuse, warm-started PCG, and adaptive
  ``rtol`` schedule (``1e-4 -> 1e-6``).
- Multi-load-case compliance with exact linearity-reduced ``±15%`` secondary perturbations.

Strictly zero ``mcubes``, ``PIL``, ``trimesh``, ``manifold3d``, ``OCP``, or ``build123d`` imports.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg as scipy_cg
from scipy.spatial import cKDTree

from harness.cad_lib.mechanics import get_material_mechanics
from harness.contracts import CalibrationProfile, Vec3
from harness.topopt.spec import (
    _RBM_MODE_NAMES,
    PASSIVE_SOLID_WARN_THRESHOLD,
    BuildDirection,
    MaterialElasticity,
    RegionSpec,
    TopOptDependencyError,
    TopOptIterationHistory,
    TopOptMetrics,
    TopOptSpec,
    VoxelGrid,
    compute_voxel_grid,
    expand_load_cases_with_perturbations,
    get_material_elasticity,
)

# Verified Langelaar (2016) 5-cross overhang parameters
LANGELAAR_P: Final[float] = 40.0
LANGELAAR_NS: Final[int] = 5
LANGELAAR_XI0: Final[float] = 0.5
LANGELAAR_Q: Final[float] = LANGELAAR_P + math.log(LANGELAAR_NS) / math.log(LANGELAAR_XI0)
LANGELAAR_EPS: Final[float] = 1e-4
SIMP_E_MIN: Final[float] = 1e-6
PERTURBATION_RTOL_MULT: Final[float] = 5.0
PERTURBATION_RTOL_MAX: Final[float] = 5e-4

# Local H8 node natural coordinates (xi, eta, zeta) matching (dx_i, dy_i, dz_i) offsets
_H8_NAT_COORDS: Final[tuple[tuple[float, float, float], ...]] = (
    (-1.0, -1.0, -1.0),
    (1.0, -1.0, -1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
    (1.0, -1.0, 1.0),
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)
_H8_NODE_OFFSETS: Final[tuple[tuple[int, int, int], ...]] = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)
_GAUSS_PTS: Final[tuple[float, float]] = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))

# 5-element cross stencil offsets in padded (na+2, nb+2) slice
_CROSS_OFFSETS: Final[tuple[tuple[int, int], ...]] = (
    (0, 0),
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
)


def _import_pyamg() -> Any:
    """Import ``pyamg`` lazily with a clear ``TopOptDependencyError`` diagnostic if absent."""
    try:
        import pyamg
    except ImportError as exc:
        raise TopOptDependencyError("pyamg") from exc
    return pyamg


# ---------------------------------------------------------------------------
# Orthotropic Constitutive Matrix & H8 Element Stiffness
# ---------------------------------------------------------------------------
def orthotropic_constitutive_matrix(
    mat: MaterialElasticity,
    *,
    build_direction: BuildDirection = "+Z",
) -> np.ndarray:
    """Return 6x6 SPD orthotropic elasticity matrix ``C`` (MPa) in Voigt order [xx,yy,zz,yz,xz,xy].

    Aligns the weaker interlayer stiffness ``E_z`` strictly along the build axis
    (``Z`` for ``±Z``, ``X`` for ``±X``, ``Y`` for ``±Y``).
    """
    e_xy = float(mat.e_xy_mpa)
    e_z = float(mat.e_z_mpa)
    nu_xy = float(mat.nu_xy)
    nu_xz = float(mat.nu_xz)
    g_xz = float(mat.g_xz_mpa)
    g_xy = e_xy / (2.0 * (1.0 + nu_xy))

    build_axis = build_direction[1]  # "X", "Y", or "Z"
    s_mat = np.zeros((6, 6), dtype=np.float64)

    if build_axis == "Z":
        s_mat[0, 0] = 1.0 / e_xy
        s_mat[1, 1] = 1.0 / e_xy
        s_mat[2, 2] = 1.0 / e_z
        s_mat[0, 1] = s_mat[1, 0] = -nu_xy / e_xy
        s_mat[0, 2] = s_mat[2, 0] = -nu_xz / e_xy
        s_mat[1, 2] = s_mat[2, 1] = -nu_xz / e_xy
        s_mat[3, 3] = 1.0 / g_xz  # yz
        s_mat[4, 4] = 1.0 / g_xz  # xz
        s_mat[5, 5] = 1.0 / g_xy  # xy
    elif build_axis == "X":
        # Build axis = X, isotropic plane = YZ
        s_mat[0, 0] = 1.0 / e_z
        s_mat[1, 1] = 1.0 / e_xy
        s_mat[2, 2] = 1.0 / e_xy
        s_mat[1, 2] = s_mat[2, 1] = -nu_xy / e_xy
        s_mat[0, 1] = s_mat[1, 0] = -nu_xz / e_xy
        s_mat[0, 2] = s_mat[2, 0] = -nu_xz / e_xy
        s_mat[3, 3] = 1.0 / g_xy  # yz (in-plane)
        s_mat[4, 4] = 1.0 / g_xz  # xz (interlayer)
        s_mat[5, 5] = 1.0 / g_xz  # xy (interlayer)
    else:
        # Build axis = Y, isotropic plane = XZ
        s_mat[0, 0] = 1.0 / e_xy
        s_mat[1, 1] = 1.0 / e_z
        s_mat[2, 2] = 1.0 / e_xy
        s_mat[0, 2] = s_mat[2, 0] = -nu_xy / e_xy
        s_mat[0, 1] = s_mat[1, 0] = -nu_xz / e_xy
        s_mat[1, 2] = s_mat[2, 1] = -nu_xz / e_xy
        s_mat[3, 3] = 1.0 / g_xz  # yz (interlayer)
        s_mat[4, 4] = 1.0 / g_xy  # xz (in-plane)
        s_mat[5, 5] = 1.0 / g_xz  # xy (interlayer)

    c_mat = np.linalg.inv(s_mat)
    c_mat = 0.5 * (c_mat + c_mat.T)
    min_eig = float(np.linalg.eigvalsh(c_mat)[0])
    if min_eig <= 0.0:
        raise ValueError(
            f"Orthotropic constitutive matrix for {mat.material_id!r} is not SPD "
            f"(min eigenvalue = {min_eig:.3e})"
        )
    return c_mat


def hex8_element_stiffness(
    dx: float,
    dy: float,
    dz: float,
    c_mat: np.ndarray,
) -> np.ndarray:
    """Integrate 24x24 H8 hexahedral stiffness matrix ``K_e`` via 2x2x2 Gauss quadrature."""
    ke = np.zeros((24, 24), dtype=np.float64)
    det_j = (dx * dy * dz) / 8.0
    inv_jx = 2.0 / dx
    inv_jy = 2.0 / dy
    inv_jz = 2.0 / dz

    for xi in _GAUSS_PTS:
        for eta in _GAUSS_PTS:
            for zeta in _GAUSS_PTS:
                b_mat = np.zeros((6, 24), dtype=np.float64)
                for a, (xa, ya, za) in enumerate(_H8_NAT_COORDS):
                    dn_dxi = 0.125 * xa * (1.0 + ya * eta) * (1.0 + za * zeta)
                    dn_deta = 0.125 * ya * (1.0 + xa * xi) * (1.0 + za * zeta)
                    dn_dzeta = 0.125 * za * (1.0 + xa * xi) * (1.0 + ya * eta)

                    dn_dx = dn_dxi * inv_jx
                    dn_dy = dn_deta * inv_jy
                    dn_dz = dn_dzeta * inv_jz

                    col = 3 * a
                    b_mat[0, col] = dn_dx
                    b_mat[1, col + 1] = dn_dy
                    b_mat[2, col + 2] = dn_dz
                    b_mat[3, col + 1] = dn_dz
                    b_mat[3, col + 2] = dn_dy
                    b_mat[4, col] = dn_dz
                    b_mat[4, col + 2] = dn_dx
                    b_mat[5, col] = dn_dy
                    b_mat[5, col + 1] = dn_dx

                ke += (b_mat.T @ c_mat @ b_mat) * det_j

    ke = 0.5 * (ke + ke.T)
    return ke


def hex8_center_b_matrix(dx: float, dy: float, dz: float) -> np.ndarray:
    """Return exact ``(6, 24)`` H8 strain-displacement matrix ``B`` at element center ``(0,0,0)``.

    Voigt strain ordering matches :func:`orthotropic_constitutive_matrix`:
    ``[eps_xx, eps_yy, eps_zz, gamma_yz, gamma_xz, gamma_xy]``.
    """
    b_mat = np.zeros((6, 24), dtype=np.float64)
    inv_jx = 2.0 / float(dx)
    inv_jy = 2.0 / float(dy)
    inv_jz = 2.0 / float(dz)

    for a, (xa, ya, za) in enumerate(_H8_NAT_COORDS):
        dn_dx = 0.125 * xa * inv_jx
        dn_dy = 0.125 * ya * inv_jy
        dn_dz = 0.125 * za * inv_jz

        col = 3 * a
        b_mat[0, col] = dn_dx
        b_mat[1, col + 1] = dn_dy
        b_mat[2, col + 2] = dn_dz
        b_mat[3, col + 1] = dn_dz
        b_mat[3, col + 2] = dn_dy
        b_mat[4, col] = dn_dz
        b_mat[4, col + 2] = dn_dx
        b_mat[5, col] = dn_dy
        b_mat[5, col + 1] = dn_dx

    return b_mat


def hex8_gauss_b_matrices(dx: float, dy: float, dz: float) -> np.ndarray:
    """Return ``(8, 6, 24)`` H8 strain-displacement matrices ``B`` at all 2x2x2 Gauss points."""
    b_all = np.zeros((8, 6, 24), dtype=np.float64)
    inv_jx = 2.0 / float(dx)
    inv_jy = 2.0 / float(dy)
    inv_jz = 2.0 / float(dz)

    gp_idx = 0
    for xi in _GAUSS_PTS:
        for eta in _GAUSS_PTS:
            for zeta in _GAUSS_PTS:
                b_mat = b_all[gp_idx]
                for a, (xa, ya, za) in enumerate(_H8_NAT_COORDS):
                    dn_dx = 0.125 * xa * (1.0 + ya * eta) * (1.0 + za * zeta) * inv_jx
                    dn_dy = 0.125 * ya * (1.0 + xa * xi) * (1.0 + za * zeta) * inv_jy
                    dn_dz = 0.125 * za * (1.0 + xa * xi) * (1.0 + ya * eta) * inv_jz

                    col = 3 * a
                    b_mat[0, col] = dn_dx
                    b_mat[1, col + 1] = dn_dy
                    b_mat[2, col + 2] = dn_dz
                    b_mat[3, col + 1] = dn_dz
                    b_mat[3, col + 2] = dn_dy
                    b_mat[4, col] = dn_dz
                    b_mat[4, col + 2] = dn_dx
                    b_mat[5, col] = dn_dy
                    b_mat[5, col + 1] = dn_dx
                gp_idx += 1

    return b_all


FAILURE_MODE_NAMES: Final[tuple[str, ...]] = (
    "z_interlayer_tension",
    "xy_inplane",
    "interlayer_shear",
    "z_compression",
)
MAX_REPORTED_FOS: Final[float] = 999.9


@dataclass(frozen=True)
class ElementStressSummary:
    """Vectorized per-active-element Cauchy stress & orthotropic FoS evaluation."""

    sigma_voigt_mpa: np.ndarray  # (n_active_elem, 6) [xx, yy, zz, yz, xz, xy]
    sigma_build_tension_mpa: np.ndarray  # (n_active_elem,) >= 0
    sigma_inplane_mpa: np.ndarray  # (n_active_elem,) >= 0
    tau_interlayer_mpa: np.ndarray  # (n_active_elem,) >= 0
    von_mises_mpa: np.ndarray  # (n_active_elem,) >= 0
    utilization: np.ndarray  # (n_active_elem,) >= 0
    fos: np.ndarray  # (n_active_elem,) in (0, MAX_REPORTED_FOS]
    failure_mode_idx: np.ndarray  # (n_active_elem,) int8 indexing FAILURE_MODE_NAMES


def evaluate_orthotropic_element_stress(
    u_active: np.ndarray,
    assembler: PreindexedBSRAssembler,
    c_mat: np.ndarray,
    *,
    build_direction: BuildDirection = "+Z",
    sigma_xy_allow_mpa: float,
    sigma_z_allow_mpa: float,
    tau_xz_allow_mpa: float,
    stress_scale_active: np.ndarray | None = None,
    b_center: np.ndarray | None = None,
) -> ElementStressSummary:
    """Compute element-center Cauchy stresses and orthotropic FDM safety factors.

    Aligns interlayer tension (``sigma_z_allow_mpa``), in-plane equivalent stress
    (``sigma_xy_allow_mpa``), and interlayer shear (``tau_xz_allow_mpa``) strictly with
    ``build_direction``.
    """
    u_arr = np.asarray(u_active, dtype=np.float64).ravel()
    if assembler._has_inactive and len(u_arr) == assembler.n_dofs:
        u_act = u_arr[assembler.active_dof_ids]
    else:
        u_act = u_arr

    b_mat = (
        b_center
        if b_center is not None
        else hex8_center_b_matrix(assembler.grid.dx_mm, assembler.grid.dy_mm, assembler.grid.dz_mm)
    )
    db = np.asarray(c_mat, dtype=np.float64) @ b_mat  # (6, 24)
    ue = u_act[assembler.active_elem_dofs]  # (n_active_elem, 24)
    sigma = ue @ db.T  # (n_active_elem, 6) in MPa

    if stress_scale_active is not None:
        scale = np.asarray(stress_scale_active, dtype=np.float64).ravel()
        if len(scale) == assembler.n_elem and assembler._has_inactive:
            scale = scale[assembler.active_elem_indices]
        sigma = sigma * scale[:, None]

    build_axis = build_direction[1]
    if build_axis == "Z":
        s_build = sigma[:, 2]
        s_p1, s_p2, t_ip = sigma[:, 0], sigma[:, 1], sigma[:, 5]
        t_il1, t_il2 = sigma[:, 4], sigma[:, 3]
    elif build_axis == "X":
        s_build = sigma[:, 0]
        s_p1, s_p2, t_ip = sigma[:, 1], sigma[:, 2], sigma[:, 3]
        t_il1, t_il2 = sigma[:, 4], sigma[:, 5]
    else:
        s_build = sigma[:, 1]
        s_p1, s_p2, t_ip = sigma[:, 0], sigma[:, 2], sigma[:, 4]
        t_il1, t_il2 = sigma[:, 3], sigma[:, 5]

    s_build_tens = np.maximum(0.0, s_build)
    s_build_comp = np.maximum(0.0, -s_build)
    s_inplane = np.sqrt(
        np.maximum(0.0, s_p1 * s_p1 - s_p1 * s_p2 + s_p2 * s_p2 + 3.0 * t_ip * t_ip)
    )
    t_interlayer = np.sqrt(t_il1 * t_il1 + t_il2 * t_il2)

    s_vm = np.sqrt(
        np.maximum(
            0.0,
            0.5
            * (
                (sigma[:, 0] - sigma[:, 1]) ** 2
                + (sigma[:, 1] - sigma[:, 2]) ** 2
                + (sigma[:, 2] - sigma[:, 0]) ** 2
            )
            + 3.0 * (sigma[:, 3] ** 2 + sigma[:, 4] ** 2 + sigma[:, 5] ** 2),
        )
    )

    allow_z = max(float(sigma_z_allow_mpa), 1e-9)
    allow_xy = max(float(sigma_xy_allow_mpa), 1e-9)
    allow_tau = max(float(tau_xz_allow_mpa), 1e-9)

    u_stack = np.vstack(
        [
            s_build_tens / allow_z,
            s_inplane / allow_xy,
            t_interlayer / allow_tau,
            s_build_comp / allow_xy,
        ]
    )  # (4, n_active_elem)
    mode_idx = np.argmax(u_stack, axis=0).astype(np.int8)
    util = np.max(u_stack, axis=0)
    fos = np.where(
        util > 1.0 / MAX_REPORTED_FOS,
        1.0 / np.maximum(util, 1e-12),
        MAX_REPORTED_FOS,
    )

    return ElementStressSummary(
        sigma_voigt_mpa=sigma,
        sigma_build_tension_mpa=s_build_tens,
        sigma_inplane_mpa=s_inplane,
        tau_interlayer_mpa=t_interlayer,
        von_mises_mpa=s_vm,
        utilization=util,
        fos=fos,
        failure_mode_idx=mode_idx,
    )


# ---------------------------------------------------------------------------
# Physical-mm Cone Filter & Smooth Heaviside Projection
# ---------------------------------------------------------------------------
def build_cone_filter(
    grid: VoxelGrid,
    r_min_mm: float,
    *,
    sym_hi_x: bool = False,
    sym_hi_y: bool = False,
) -> sp.csr_matrix:
    """Build row-normalized physical-mm spherical cone filter ``W`` via ``cKDTree``.

    When ``sym_hi_x`` / ``sym_hi_y`` is True, reflects ghost neighbors across the upper
    X / Y symmetry mid-plane so half-/quarter-domain filtering matches the full domain exactly.
    """
    if r_min_mm <= 0.0:
        raise ValueError(f"r_min_mm must be positive, got {r_min_mm}")
    ox, oy, oz = grid.origin_mm
    xs = ox + (np.arange(grid.nx, dtype=np.float64) + 0.5) * grid.dx_mm
    ys = oy + (np.arange(grid.ny, dtype=np.float64) + 0.5) * grid.dy_mm
    zs = oz + (np.arange(grid.nz, dtype=np.float64) + 0.5) * grid.dz_mm
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    centers = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    n_elem = len(centers)

    if not sym_hi_x and not sym_hi_y:
        tree = cKDTree(centers)
        dist_coo = tree.sparse_distance_matrix(
            tree, max_distance=r_min_mm, output_type="coo_matrix"
        )
        # Exclude diagonal (explicitly added below so zero-distance self-weight is guaranteed)
        off_mask = dist_coo.row != dist_coo.col
        rows_off = dist_coo.row[off_mask]
        cols_off = dist_coo.col[off_mask]
        w_off = np.maximum(0.0, r_min_mm - dist_coo.data[off_mask])
        pos = w_off > 0.0

        diag_idx = np.arange(n_elem, dtype=np.int32)
        rows = np.concatenate([rows_off[pos], diag_idx])
        cols = np.concatenate([cols_off[pos], diag_idx])
        vals = np.concatenate([w_off[pos], np.full(n_elem, r_min_mm, dtype=np.float64)])
    else:
        all_centers_list = [centers]
        all_src_list = [np.arange(n_elem, dtype=np.int32)]

        if sym_hi_x:
            x_mid = ox + float(grid.nx) * grid.dx_mm
            near_x = (x_mid - centers[:, 0]) <= (r_min_mm + 1e-9)
            if np.any(near_x):
                ghost_x = centers[near_x].copy()
                ghost_x[:, 0] = 2.0 * x_mid - ghost_x[:, 0]
                all_centers_list.append(ghost_x)
                all_src_list.append(np.flatnonzero(near_x).astype(np.int32))

        if sym_hi_y:
            y_mid = oy + float(grid.ny) * grid.dy_mm
            cur_centers = np.vstack(all_centers_list)
            cur_src = np.concatenate(all_src_list)
            near_y = (y_mid - cur_centers[:, 1]) <= (r_min_mm + 1e-9)
            if np.any(near_y):
                ghost_y = cur_centers[near_y].copy()
                ghost_y[:, 1] = 2.0 * y_mid - ghost_y[:, 1]
                all_centers_list.append(ghost_y)
                all_src_list.append(cur_src[near_y])

        all_centers = np.vstack(all_centers_list)
        all_src = np.concatenate(all_src_list)
        tree_real = cKDTree(centers)
        tree_all = cKDTree(all_centers)
        dist_coo = tree_real.sparse_distance_matrix(
            tree_all, max_distance=r_min_mm, output_type="coo_matrix"
        )
        # Exclude self-pair (row == col for real centers); add exact self-weight below
        non_self = dist_coo.row != dist_coo.col
        rows_off = dist_coo.row[non_self]
        cols_off = all_src[dist_coo.col[non_self]]
        w_off = np.maximum(0.0, r_min_mm - dist_coo.data[non_self])
        pos = w_off > 0.0

        diag_idx = np.arange(n_elem, dtype=np.int32)
        rows = np.concatenate([rows_off[pos], diag_idx])
        cols = np.concatenate([cols_off[pos], diag_idx])
        vals = np.concatenate([w_off[pos], np.full(n_elem, r_min_mm, dtype=np.float64)])

    h_mat = sp.coo_matrix((vals, (rows, cols)), shape=(n_elem, n_elem), dtype=np.float64).tocsr()
    row_sums = np.asarray(h_mat.sum(axis=1)).ravel()
    inv_sums = sp.diags(1.0 / np.maximum(row_sums, 1e-30), format="csr")
    w_mat: sp.csr_matrix = (inv_sums @ h_mat).tocsr()
    return w_mat


def heaviside_project(
    rho_tilde: np.ndarray,
    beta: float,
    eta: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Volume-preserving smooth Heaviside projection ``(xi_hat, dxi_hat_drho_tilde)``."""
    t_eta = math.tanh(beta * eta)
    t_one_eta = math.tanh(beta * (1.0 - eta))
    denom = t_eta + t_one_eta
    arg = beta * (rho_tilde - eta)
    th = np.tanh(arg)
    xi_hat = (t_eta + th) / denom
    sech2 = 1.0 - th * th
    deriv = (beta * sech2) / denom
    return xi_hat, deriv


# ---------------------------------------------------------------------------
# 3D Langelaar Overhang Filter (5-Element Cross Stencil, Exact Adjoint)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LangelaarCache:
    """Intermediate forward arrays cached for exact top-to-bottom Langelaar adjoint."""

    build_direction: BuildDirection
    xi_hat_bf: np.ndarray  # (na, nb, nk) in build-up frame
    xi_bf: np.ndarray  # (na, nb, nk) in build-up frame
    cap_bf: np.ndarray  # (na, nb, nk) supporting capacity Xi
    smax_bf: np.ndarray  # (na, nb, nk) max neighbor density
    rsum_bf: np.ndarray  # (na, nb, nk) R = sum((s_m / smax)^P)
    void_mask_bf: np.ndarray | None
    p: float
    q: float
    eps: float
    sym_hi_a: bool = False
    sym_hi_b: bool = False


def _symmetry_to_build_frame_flags(
    build_direction: BuildDirection,
    sym_hi_x: bool,
    sym_hi_y: bool,
) -> tuple[bool, bool]:
    """Map X/Y upper symmetry-plane flags into build-up frame ``(axis_a, axis_b)`` flags."""
    if build_direction in {"+Z", "-Z"}:
        return (sym_hi_x, sym_hi_y)
    if build_direction in {"+X", "-X"}:
        return (sym_hi_y, False)
    return (sym_hi_x, False)


def _to_build_frame(arr: np.ndarray, build_direction: BuildDirection) -> np.ndarray:
    """Permute/flip 3D array ``(nx, ny, nz)`` so axis 2 runs strictly bottom->top in build dir."""
    if build_direction == "+Z":
        return np.ascontiguousarray(arr)
    if build_direction == "-Z":
        return np.ascontiguousarray(arr[:, :, ::-1])
    if build_direction == "+X":
        return np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))
    if build_direction == "-X":
        return np.ascontiguousarray(np.transpose(arr, (1, 2, 0))[:, :, ::-1])
    if build_direction == "+Y":
        return np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))
    if build_direction == "-Y":
        return np.ascontiguousarray(np.transpose(arr, (0, 2, 1))[:, :, ::-1])
    raise ValueError(f"Unsupported build_direction: {build_direction!r}")


def _from_build_frame(arr_bf: np.ndarray, build_direction: BuildDirection) -> np.ndarray:
    """Inverse transform from build-up frame back to canonical ``(nx, ny, nz)``."""
    if build_direction == "+Z":
        return np.ascontiguousarray(arr_bf)
    if build_direction == "-Z":
        return np.ascontiguousarray(arr_bf[:, :, ::-1])
    if build_direction == "+X":
        return np.ascontiguousarray(np.transpose(arr_bf, (2, 0, 1)))
    if build_direction == "-X":
        return np.ascontiguousarray(np.transpose(arr_bf[:, :, ::-1], (2, 0, 1)))
    if build_direction == "+Y":
        return np.ascontiguousarray(np.transpose(arr_bf, (0, 2, 1)))
    if build_direction == "-Y":
        return np.ascontiguousarray(np.transpose(arr_bf[:, :, ::-1], (0, 2, 1)))
    raise ValueError(f"Unsupported build_direction: {build_direction!r}")


def langelaar_overhang_forward(
    xi_hat: np.ndarray,
    *,
    build_direction: BuildDirection = "+Z",
    void_mask: np.ndarray | None = None,
    p: float = LANGELAAR_P,
    q: float = LANGELAAR_Q,
    eps: float = LANGELAAR_EPS,
    sym_hi_x: bool = False,
    sym_hi_y: bool = False,
) -> tuple[np.ndarray, LangelaarCache]:
    """Bottom-to-top 3D Langelaar overhang filter with max-scaled ``smax`` & exact ``smin``."""
    xi_hat_bf = _to_build_frame(np.asarray(xi_hat, dtype=np.float64), build_direction)
    void_bf = (
        _to_build_frame(np.asarray(void_mask, dtype=bool), build_direction)
        if void_mask is not None
        else None
    )
    sym_hi_a, sym_hi_b = _symmetry_to_build_frame_flags(build_direction, sym_hi_x, sym_hi_y)
    na, nb, nk = xi_hat_bf.shape
    xi_bf = np.empty_like(xi_hat_bf, dtype=np.float64)
    cap_bf = np.zeros_like(xi_hat_bf, dtype=np.float64)
    smax_bf = np.zeros_like(xi_hat_bf, dtype=np.float64)
    rsum_bf = np.ones_like(xi_hat_bf, dtype=np.float64)

    sqrt_eps = math.sqrt(eps)
    p_over_q = p / q
    inv_q = 1.0 / q

    # Base layer k = 0 sits directly on build plate
    xi_bf[:, :, 0] = xi_hat_bf[:, :, 0]
    if void_bf is not None:
        xi_bf[:, :, 0] = np.where(void_bf[:, :, 0], 0.0, xi_bf[:, :, 0])

    pad = np.zeros((na + 2, nb + 2), dtype=np.float64)

    for k in range(1, nk):
        pad[1 : na + 1, 1 : nb + 1] = np.maximum(xi_bf[:, :, k - 1], 0.0)
        if sym_hi_a:
            pad[na + 1, 1 : nb + 1] = pad[na, 1 : nb + 1]
        if sym_hi_b:
            pad[1 : na + 1, nb + 1] = pad[1 : na + 1, nb]
        # 5-element cross stencil (NEVER 9-element box!)
        s0 = pad[1 : na + 1, 1 : nb + 1]
        s1 = pad[0:na, 1 : nb + 1]
        s2 = pad[2 : na + 2, 1 : nb + 1]
        s3 = pad[1 : na + 1, 0:nb]
        s4 = pad[1 : na + 1, 2 : nb + 2]

        smax = np.maximum(np.maximum(np.maximum(s0, s1), np.maximum(s2, s3)), s4)
        pos = smax > 0.0
        inv_smax = np.where(pos, 1.0 / np.where(pos, smax, 1.0), 0.0)

        rsum = (
            (s0 * inv_smax) ** p
            + (s1 * inv_smax) ** p
            + (s2 * inv_smax) ** p
            + (s3 * inv_smax) ** p
            + (s4 * inv_smax) ** p
        )
        # Max-scaled smax: avoids float64 underflow on tiny densities & overflow for high P
        safe_smax = np.where(pos, smax, 1.0)
        safe_rsum = np.where(pos, rsum, 1.0)
        cap = np.where(pos, (safe_smax**p_over_q) * (safe_rsum**inv_q), 0.0)

        b_layer = xi_hat_bf[:, :, k]
        diff = b_layer - cap
        xi_k = 0.5 * (b_layer + cap - np.sqrt(diff * diff + eps) + sqrt_eps)
        if void_bf is not None:
            xi_k = np.where(void_bf[:, :, k], 0.0, xi_k)

        xi_bf[:, :, k] = xi_k
        cap_bf[:, :, k] = cap
        smax_bf[:, :, k] = smax
        rsum_bf[:, :, k] = rsum

    cache = LangelaarCache(
        build_direction=build_direction,
        xi_hat_bf=xi_hat_bf,
        xi_bf=xi_bf,
        cap_bf=cap_bf,
        smax_bf=smax_bf,
        rsum_bf=rsum_bf,
        void_mask_bf=void_bf,
        p=p,
        q=q,
        eps=eps,
        sym_hi_a=sym_hi_a,
        sym_hi_b=sym_hi_b,
    )
    return _from_build_frame(xi_bf, build_direction), cache


def langelaar_overhang_adjoint(
    df_dxi: np.ndarray,
    cache: LangelaarCache,
) -> np.ndarray:
    """Exact top-to-bottom reverse-mode adjoint of :func:`langelaar_overhang_forward`."""
    grad_bf = _to_build_frame(np.asarray(df_dxi, dtype=np.float64), cache.build_direction)
    na, nb, nk = grad_bf.shape
    out_bf = np.zeros_like(grad_bf, dtype=np.float64)

    p = cache.p
    q = cache.q
    eps = cache.eps
    p_over_q = p / q
    exp_smax = p_over_q - 1.0
    exp_rsum = (1.0 / q) - 1.0
    exp_ratio = p - 1.0

    lam = np.zeros((na, nb), dtype=np.float64)
    pad_prev = np.zeros((na + 2, nb + 2), dtype=np.float64)
    lam_pad = np.zeros((na + 2, nb + 2), dtype=np.float64)

    for k in range(nk - 1, 0, -1):
        g_k = grad_bf[:, :, k] + lam
        if cache.void_mask_bf is not None:
            g_k = np.where(cache.void_mask_bf[:, :, k], 0.0, g_k)

        b_layer = cache.xi_hat_bf[:, :, k]
        cap = cache.cap_bf[:, :, k]
        diff = b_layer - cap
        rad = np.sqrt(diff * diff + eps)
        dsmin_db = 0.5 * (1.0 - diff / rad)
        dsmin_dcap = 0.5 * (1.0 + diff / rad)

        out_bf[:, :, k] = g_k * dsmin_db

        smax = cache.smax_bf[:, :, k]
        rsum = cache.rsum_bf[:, :, k]
        pos = smax > 0.0
        safe_smax = np.where(pos, smax, 1.0)
        safe_rsum = np.where(pos, rsum, 1.0)

        f_k = np.where(
            pos,
            g_k * dsmin_dcap * p_over_q * (safe_smax**exp_smax) * (safe_rsum**exp_rsum),
            0.0,
        )
        inv_smax = np.where(pos, 1.0 / safe_smax, 0.0)

        prev_xi = cache.xi_bf[:, :, k - 1]
        pad_prev.fill(0.0)
        pad_prev[1 : na + 1, 1 : nb + 1] = np.maximum(prev_xi, 0.0)
        if cache.sym_hi_a:
            pad_prev[na + 1, 1 : nb + 1] = pad_prev[na, 1 : nb + 1]
        if cache.sym_hi_b:
            pad_prev[1 : na + 1, nb + 1] = pad_prev[1 : na + 1, nb]

        lam_pad.fill(0.0)
        for ox, oy in _CROSS_OFFSETS:
            s_m = pad_prev[1 + ox : na + 1 + ox, 1 + oy : nb + 1 + oy]
            contrib = f_k * ((s_m * inv_smax) ** exp_ratio)
            lam_pad[1 + ox : na + 1 + ox, 1 + oy : nb + 1 + oy] += contrib

        if cache.sym_hi_a:
            lam_pad[na, 1 : nb + 1] += lam_pad[na + 1, 1 : nb + 1]
        if cache.sym_hi_b:
            lam_pad[1 : na + 1, nb] += lam_pad[1 : na + 1, nb + 1]

        lam = lam_pad[1 : na + 1, 1 : nb + 1].copy()
        # Derivative of max(prev_xi, 0) is zero where prev_xi < 0
        lam = np.where(prev_xi >= 0.0, lam, 0.0)

    # Base layer k = 0
    g_0 = grad_bf[:, :, 0] + lam
    if cache.void_mask_bf is not None:
        g_0 = np.where(cache.void_mask_bf[:, :, 0], 0.0, g_0)
    out_bf[:, :, 0] = g_0

    return _from_build_frame(out_bf, cache.build_direction)


# ---------------------------------------------------------------------------
# Rigid-Body Modes & Pre-Indexed (3, 3) BSR Stiffness Assembler
# ---------------------------------------------------------------------------
def build_rigid_body_modes(grid: VoxelGrid) -> np.ndarray:
    """Build 6 centered, length-scaled rigid-body near-nullspace modes ``B`` for SA-AMG."""
    ox, oy, oz = grid.origin_mm
    nx1, ny1, nz1 = grid.nx + 1, grid.ny + 1, grid.nz + 1
    xs = ox + np.arange(nx1, dtype=np.float64) * grid.dx_mm
    ys = oy + np.arange(ny1, dtype=np.float64) * grid.dy_mm
    zs = oz + np.arange(nz1, dtype=np.float64) * grid.dz_mm
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    n_nodes = len(coords)

    center = coords.mean(axis=0)
    rel = coords - center
    char_len = max(grid.grid_extent_mm[0], grid.grid_extent_mm[1], grid.grid_extent_mm[2], 1.0)
    rx = rel[:, 0] / char_len
    ry = rel[:, 1] / char_len
    rz = rel[:, 2] / char_len

    b_rbm = np.zeros((3 * n_nodes, 6), dtype=np.float64)
    # 3 pure translations
    b_rbm[0::3, 0] = 1.0
    b_rbm[1::3, 1] = 1.0
    b_rbm[2::3, 2] = 1.0
    # 3 infinitesimal rotations around center
    b_rbm[1::3, 3] = -rz
    b_rbm[2::3, 3] = ry
    b_rbm[0::3, 4] = rz
    b_rbm[2::3, 4] = -rx
    b_rbm[0::3, 5] = -ry
    b_rbm[1::3, 5] = rx
    return b_rbm


class PreindexedBSRAssembler:
    """Pre-indexed ``(3, 3)`` BSR stiffness matrix assembler with exact Dirichlet elimination.

    Exploits the structured grid property that for each of the 64 local node-pair slots
    ``(a, b)``, the global ``(row_node, col_node)`` block index is strictly injective across
    all elements — eliminating scatter collisions and delivering 5x+ faster assembly.

    When ``active_elem_mask`` is provided, pure-``passive_void`` dead nodes (nodes not incident
    to any active element) are eliminated completely from the BSR matrix, shrinking DOFs and
    removing ``1e-6`` void diagonal ill-conditioning from SA-AMG aggregation.
    """

    def __init__(
        self,
        grid: VoxelGrid,
        ke: np.ndarray,
        fixed_dofs_mask: np.ndarray,
        *,
        active_elem_mask: np.ndarray | None = None,
    ) -> None:
        self.grid = grid
        self.n_nodes = grid.node_count
        self.n_dofs = grid.dof_count
        self.n_elem = grid.nx * grid.ny * grid.nz
        self.ke = np.asarray(ke, dtype=np.float64)

        nx, ny, nz = grid.nx, grid.ny, grid.nz
        ny1, nz1 = ny + 1, nz + 1

        ix, iy, iz = np.meshgrid(
            np.arange(nx, dtype=np.int32),
            np.arange(ny, dtype=np.int32),
            np.arange(nz, dtype=np.int32),
            indexing="ij",
        )
        ix_f = ix.ravel()
        iy_f = iy.ravel()
        iz_f = iz.ravel()

        elem_nodes = np.empty((self.n_elem, 8), dtype=np.int32)
        for a, (ox, oy, oz) in enumerate(_H8_NODE_OFFSETS):
            elem_nodes[:, a] = ((ix_f + ox) * ny1 + (iy_f + oy)) * nz1 + (iz_f + oz)
        self.elem_nodes = elem_nodes

        if active_elem_mask is None:
            active_mask_flat = np.ones(self.n_elem, dtype=bool)
        else:
            active_mask_flat = np.asarray(active_elem_mask, dtype=bool).ravel()
            if len(active_mask_flat) != self.n_elem:
                raise ValueError(
                    f"active_elem_mask length {len(active_mask_flat)} does not match "
                    f"n_elem={self.n_elem}"
                )

        self.active_elem_mask = active_mask_flat
        self.active_elem_indices = np.flatnonzero(active_mask_flat).astype(np.int32)
        self.n_active_elem = len(self.active_elem_indices)
        if self.n_active_elem == 0:
            raise ValueError("PreindexedBSRAssembler requires at least one active element")

        self._has_inactive = self.n_active_elem < self.n_elem
        if self._has_inactive:
            active_elem_nodes_full = elem_nodes[self.active_elem_indices]
            self.active_node_ids = np.unique(active_elem_nodes_full).astype(np.int32)
            self.n_active_nodes = len(self.active_node_ids)
            self.n_active_dofs = 3 * self.n_active_nodes
            self.full_to_active_node = np.full(self.n_nodes, -1, dtype=np.int32)
            self.full_to_active_node[self.active_node_ids] = np.arange(
                self.n_active_nodes, dtype=np.int32
            )
            active_elem_nodes = self.full_to_active_node[active_elem_nodes_full]
        else:
            self.active_node_ids = np.arange(self.n_nodes, dtype=np.int32)
            self.n_active_nodes = self.n_nodes
            self.n_active_dofs = self.n_dofs
            self.full_to_active_node = np.arange(self.n_nodes, dtype=np.int32)
            active_elem_nodes = elem_nodes

        self.active_elem_nodes = active_elem_nodes
        active_dof_ids = np.empty(self.n_active_dofs, dtype=np.int32)
        active_dof_ids[0::3] = 3 * self.active_node_ids
        active_dof_ids[1::3] = 3 * self.active_node_ids + 1
        active_dof_ids[2::3] = 3 * self.active_node_ids + 2
        self.active_dof_ids = active_dof_ids

        # Precompute (n_active_elem, 24) active DOF map for vectorized element strain energy
        active_elem_dofs = np.empty((self.n_active_elem, 24), dtype=np.int32)
        for a in range(8):
            active_elem_dofs[:, 3 * a] = 3 * active_elem_nodes[:, a]
            active_elem_dofs[:, 3 * a + 1] = 3 * active_elem_nodes[:, a] + 1
            active_elem_dofs[:, 3 * a + 2] = 3 * active_elem_nodes[:, a] + 2
        self.active_elem_dofs = active_elem_dofs

        if not self._has_inactive:
            self.elem_dofs = active_elem_dofs
        else:
            full_elem_dofs = np.empty((self.n_elem, 24), dtype=np.int32)
            for a in range(8):
                full_elem_dofs[:, 3 * a] = 3 * elem_nodes[:, a]
                full_elem_dofs[:, 3 * a + 1] = 3 * elem_nodes[:, a] + 1
                full_elem_dofs[:, 3 * a + 2] = 3 * elem_nodes[:, a] + 2
            self.elem_dofs = full_elem_dofs

        # Local (64, 3, 3) nodal stiffness blocks
        ke_blocks = np.empty((64, 3, 3), dtype=np.float64)
        for a in range(8):
            for b in range(8):
                ke_blocks[a * 8 + b] = self.ke[3 * a : 3 * a + 3, 3 * b : 3 * b + 3]
        self._ke_blocks = ke_blocks

        # Build sorted unique (row_node, col_node) BSR sparsity pattern over active nodes only
        row_nodes = np.repeat(active_elem_nodes, 8, axis=1).ravel()
        col_nodes = np.tile(active_elem_nodes, (1, 8)).ravel()
        keys = row_nodes.astype(np.int64) * np.int64(self.n_active_nodes) + col_nodes.astype(
            np.int64
        )
        unique_keys, inv_idx = np.unique(keys, return_inverse=True)

        u_rows = (unique_keys // np.int64(self.n_active_nodes)).astype(np.int32)
        u_cols = (unique_keys % np.int64(self.n_active_nodes)).astype(np.int32)
        self.n_blocks = len(unique_keys)
        self.indptr = np.searchsorted(
            u_rows, np.arange(self.n_active_nodes + 1, dtype=np.int32)
        ).astype(np.int32)
        self.indices = u_cols
        # Shape (64, n_active_elem): for each local pair ab, strictly unique block indices
        self._pair_to_block = inv_idx.reshape(self.n_active_elem, 64).T.copy()

        # Precompute symmetric Dirichlet elimination mask & diagonal penalty over active nodes
        fixed_mask_full_n3 = np.asarray(fixed_dofs_mask, dtype=bool).reshape(self.n_nodes, 3)
        fixed_mask_active_n3 = fixed_mask_full_n3[self.active_node_ids]
        self.fixed_dofs_full_flat = fixed_mask_full_n3.ravel()
        self.fixed_dofs_flat = fixed_mask_active_n3.ravel()

        row_free = (~fixed_mask_active_n3[u_rows]).astype(np.float64)  # (n_blocks, 3)
        col_free = (~fixed_mask_active_n3[u_cols]).astype(np.float64)  # (n_blocks, 3)
        self._bc_block_mask = row_free[:, :, None] * col_free[:, None, :]

        diag_block_mask = u_rows == u_cols
        diag_block_indices = np.flatnonzero(diag_block_mask)
        diag_node_ids = u_rows[diag_block_indices]
        node_to_diag_block = np.empty(self.n_active_nodes, dtype=np.int32)
        node_to_diag_block[diag_node_ids] = diag_block_indices.astype(np.int32)

        fixed_node_idx, fixed_axis_idx = np.nonzero(fixed_mask_active_n3)
        self._fixed_diag_blocks = node_to_diag_block[fixed_node_idx]
        self._fixed_diag_axes = fixed_axis_idx.astype(np.int32)
        self._diag_penalty = float(np.mean(np.diag(self.ke)))

    def restrict_vector(self, v_full: np.ndarray) -> np.ndarray:
        """Restrict a full-grid DOF vector to active DOFs."""
        vec = np.asarray(v_full, dtype=np.float64).ravel()
        if not self._has_inactive:
            return vec.copy()
        return np.ascontiguousarray(vec[self.active_dof_ids], dtype=np.float64)

    def scatter_vector(self, v_active: np.ndarray) -> np.ndarray:
        """Scatter an active-DOF vector back onto the full grid (zeros on pure-void nodes)."""
        vec = np.asarray(v_active, dtype=np.float64).ravel()
        if not self._has_inactive:
            return vec.copy()
        out = np.zeros(self.n_dofs, dtype=np.float64)
        out[self.active_dof_ids] = vec
        return out

    def project_rbm(self, b_rbm_full: np.ndarray, *, zero_fixed: bool = True) -> np.ndarray:
        """Project 6-column near-nullspace ``B`` onto active DOFs and zero Dirichlet DOFs."""
        b_arr = np.asarray(b_rbm_full, dtype=np.float64)
        b_act = (
            np.ascontiguousarray(b_arr[self.active_dof_ids, :], dtype=np.float64)
            if self._has_inactive
            else b_arr.copy()
        )
        if zero_fixed:
            b_act[self.fixed_dofs_flat, :] = 0.0
        return b_act

    def assemble(self, e_scale: np.ndarray) -> sp.bsr_matrix:
        """Assemble symmetric positive definite ``(3, 3)`` BSR stiffness matrix on active DOFs."""
        scale = np.asarray(e_scale, dtype=np.float64).ravel()
        if self._has_inactive and len(scale) == self.n_elem:
            scale = scale[self.active_elem_indices]
        data = np.zeros((self.n_blocks, 3, 3), dtype=np.float64)
        for ab in range(64):
            idx = self._pair_to_block[ab]
            data[idx] += scale[:, None, None] * self._ke_blocks[ab]
        data *= self._bc_block_mask
        data[self._fixed_diag_blocks, self._fixed_diag_axes, self._fixed_diag_axes] = (
            self._diag_penalty
        )
        return sp.bsr_matrix(
            (data, self.indices, self.indptr),
            shape=(self.n_active_dofs, self.n_active_dofs),
            blocksize=(3, 3),
            copy=False,
        )

    def element_strain_energy(self, u: np.ndarray) -> np.ndarray:
        """Compute ``u_e^T K_e u_e`` for every grid element (0 on passive-void elements)."""
        u_arr = np.asarray(u, dtype=np.float64).ravel()
        if self._has_inactive and len(u_arr) == self.n_dofs:
            u_act = u_arr[self.active_dof_ids]
        else:
            u_act = u_arr
        ue = u_act[self.active_elem_dofs]  # (n_active_elem, 24)
        kue = ue @ self.ke  # (n_active_elem, 24)
        ce_act = np.asarray(np.einsum("ij,ij->i", ue, kue), dtype=np.float64)
        if not self._has_inactive:
            return ce_act
        ce_full = np.zeros(self.n_elem, dtype=np.float64)
        ce_full[self.active_elem_indices] = ce_act
        return ce_full


# ---------------------------------------------------------------------------
# Region Rasterization Helpers (Nodes & Voxels)
# ---------------------------------------------------------------------------
def _grid_node_coords(grid: VoxelGrid) -> np.ndarray:
    ox, oy, oz = grid.origin_mm
    xs = ox + np.arange(grid.nx + 1, dtype=np.float64) * grid.dx_mm
    ys = oy + np.arange(grid.ny + 1, dtype=np.float64) * grid.dy_mm
    zs = oz + np.arange(grid.nz + 1, dtype=np.float64) * grid.dz_mm
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def _grid_voxel_centers(grid: VoxelGrid) -> np.ndarray:
    ox, oy, oz = grid.origin_mm
    xs = ox + (np.arange(grid.nx, dtype=np.float64) + 0.5) * grid.dx_mm
    ys = oy + (np.arange(grid.ny, dtype=np.float64) + 0.5) * grid.dy_mm
    zs = oz + (np.arange(grid.nz, dtype=np.float64) + 0.5) * grid.dz_mm
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])


def _mask_points_in_region(
    pts: np.ndarray,
    region: RegionSpec,
    *,
    tol_xyz: tuple[float, float, float] = (1e-6, 1e-6, 1e-6),
) -> np.ndarray:
    tx, ty, tz = tol_xyz
    if region.kind == "box":
        lo = region.min_mm
        hi = region.max_mm
        return (
            (pts[:, 0] >= lo[0] - tx)
            & (pts[:, 0] <= hi[0] + tx)
            & (pts[:, 1] >= lo[1] - ty)
            & (pts[:, 1] <= hi[1] + ty)
            & (pts[:, 2] >= lo[2] - tz)
            & (pts[:, 2] <= hi[2] + tz)
        )
    if region.kind == "mesh":
        from harness.topopt.postprocess import mask_points_in_mesh_region

        return mask_points_in_mesh_region(pts, region, tol_xyz=tol_xyz)
    # CylinderRegion
    dx = pts[:, 0] - region.center_mm[0]
    dy = pts[:, 1] - region.center_mm[1]
    dz = pts[:, 2] - region.center_mm[2]
    h2 = 0.5 * region.height_mm
    r = region.radius_mm
    if region.axis == "x":
        r_tol = max(ty, tz)
        return (np.abs(dx) <= h2 + tx) & (dy * dy + dz * dz <= (r + r_tol) ** 2)
    if region.axis == "y":
        r_tol = max(tx, tz)
        return (np.abs(dy) <= h2 + ty) & (dx * dx + dz * dz <= (r + r_tol) ** 2)
    r_tol = max(tx, ty)
    return (np.abs(dz) <= h2 + tz) & (dx * dx + dy * dy <= (r + r_tol) ** 2)


def _match_nodes_for_region(
    node_coords: np.ndarray,
    region: RegionSpec,
    grid: VoxelGrid,
    *,
    domain_mm: Vec3 | None = None,
) -> np.ndarray:
    """Match grid nodes inside ``region``, widening to half-voxel or boundary-gap snap if needed."""
    mask = _mask_points_in_region(node_coords, region, tol_xyz=(1e-6, 1e-6, 1e-6))
    if np.any(mask):
        return np.flatnonzero(mask)
    snap_tol = (0.55 * grid.dx_mm, 0.55 * grid.dy_mm, 0.55 * grid.dz_mm)
    mask = _mask_points_in_region(node_coords, region, tol_xyz=snap_tol)
    if np.any(mask) or domain_mm is None:
        return np.flatnonzero(mask)
    # Snap boundary regions lying in the discretization gap (grid_extent_mm, domain_mm]
    # cleanly onto the outermost grid plane (guaranteed gap < d_axis).
    gaps = tuple(
        max(0.0, float(domain_mm[a]) - float(grid.grid_extent_mm[a])) for a in range(3)
    )
    boundary_tol = (
        max(snap_tol[0], gaps[0] + 1e-6),
        max(snap_tol[1], gaps[1] + 1e-6),
        max(snap_tol[2], gaps[2] + 1e-6),
    )
    mask = _mask_points_in_region(node_coords, region, tol_xyz=boundary_tol)
    return np.flatnonzero(mask)


def _match_voxels_for_region(
    voxel_centers: np.ndarray,
    region: RegionSpec,
    grid: VoxelGrid,
    *,
    domain_mm: Vec3 | None = None,
) -> np.ndarray:
    mask = _mask_points_in_region(voxel_centers, region, tol_xyz=(1e-6, 1e-6, 1e-6))
    if np.any(mask):
        return mask
    # Fallback: include voxels whose cell box overlaps a thin region
    half_tol = (0.5 * grid.dx_mm + 1e-6, 0.5 * grid.dy_mm + 1e-6, 0.5 * grid.dz_mm + 1e-6)
    mask = _mask_points_in_region(voxel_centers, region, tol_xyz=half_tol)
    if np.any(mask) or domain_mm is None:
        return mask
    gaps = tuple(
        max(0.0, float(domain_mm[a]) - float(grid.grid_extent_mm[a])) for a in range(3)
    )
    boundary_tol = (
        half_tol[0] + gaps[0],
        half_tol[1] + gaps[1],
        half_tol[2] + gaps[2],
    )
    return _mask_points_in_region(voxel_centers, region, tol_xyz=boundary_tol)


def _discrete_rbm_constraint_rank(
    node_coords: np.ndarray,
    fixed_mask_n3: np.ndarray,
    domain_mm: Vec3,
    *,
    rel_tol: float = 1e-8,
) -> tuple[int, list[str]]:
    """Compute exact 6x6 Gram matrix rank over actual discrete constrained grid DOFs."""
    constrained_nodes = np.flatnonzero(np.any(fixed_mask_n3, axis=1))
    if len(constrained_nodes) == 0:
        return (0, list(_RBM_MODE_NAMES))

    pts = node_coords[constrained_nodes]
    centroid = np.mean(pts, axis=0)
    char_len = max(float(domain_mm[0]), float(domain_mm[1]), float(domain_mm[2]), 1.0)
    rel = (pts - centroid) / char_len
    rx, ry, rz = rel[:, 0], rel[:, 1], rel[:, 2]
    node_flags = fixed_mask_n3[constrained_nodes]

    row_blocks: list[np.ndarray] = []
    if np.any(node_flags[:, 0]):
        mx = node_flags[:, 0]
        n_x = int(np.sum(mx))
        ax_rows = np.zeros((n_x, 6), dtype=np.float64)
        ax_rows[:, 0] = 1.0
        ax_rows[:, 4] = rz[mx]
        ax_rows[:, 5] = -ry[mx]
        row_blocks.append(ax_rows)
    if np.any(node_flags[:, 1]):
        my = node_flags[:, 1]
        n_y = int(np.sum(my))
        ay_rows = np.zeros((n_y, 6), dtype=np.float64)
        ay_rows[:, 1] = 1.0
        ay_rows[:, 3] = -rz[my]
        ay_rows[:, 5] = rx[my]
        row_blocks.append(ay_rows)
    if np.any(node_flags[:, 2]):
        mz = node_flags[:, 2]
        n_z = int(np.sum(mz))
        az_rows = np.zeros((n_z, 6), dtype=np.float64)
        az_rows[:, 2] = 1.0
        az_rows[:, 3] = ry[mz]
        az_rows[:, 4] = -rx[mz]
        row_blocks.append(az_rows)

    if not row_blocks:
        return (0, list(_RBM_MODE_NAMES))

    a_mat = np.vstack(row_blocks)
    gram = a_mat.T @ a_mat
    eigvals, eigvecs = np.linalg.eigh(gram)
    max_eig = float(np.max(eigvals)) if eigvals.size else 0.0
    threshold = max(rel_tol * max_eig, 1e-10)

    rank = 0
    unconstrained: list[str] = []
    for col_idx in range(6):
        lam = float(eigvals[col_idx])
        if lam > threshold:
            rank += 1
        else:
            vec = eigvecs[:, col_idx]
            dominant = [
                _RBM_MODE_NAMES[i]
                for i in range(6)
                if abs(float(vec[i])) >= 0.25
            ]
            if not dominant:
                best_idx = int(np.argmax(np.abs(vec)))
                dominant = [_RBM_MODE_NAMES[best_idx]]
            label = "+".join(dominant) if len(dominant) > 1 else dominant[0]
            if label not in unconstrained:
                unconstrained.append(label)
    return (rank, unconstrained)


@dataclass(frozen=True)
class _RhsChannel:
    """Single linear RHS channel with exact weight contribution after perturbation reduction."""

    name: str
    rhs: np.ndarray
    weight: float
    is_perturbation: bool = False


def _active_node_mask_for_elements(grid: VoxelGrid, active_elem_mask: np.ndarray) -> np.ndarray:
    """Return boolean mask of grid nodes incident to at least one active (non-void) element."""
    mask_3d = np.asarray(active_elem_mask, dtype=bool).reshape(grid.nx, grid.ny, grid.nz)
    node_mask_3d = np.zeros((grid.nx + 1, grid.ny + 1, grid.nz + 1), dtype=bool)
    for ox, oy, oz in _H8_NODE_OFFSETS:
        node_mask_3d[ox : ox + grid.nx, oy : oy + grid.ny, oz : oz + grid.nz] |= mask_3d
    return node_mask_3d.ravel()


def _build_rhs_channels(
    spec: TopOptSpec,
    grid: VoxelGrid,
    node_coords: np.ndarray,
    fixed_dofs_flat: np.ndarray,
    *,
    active_node_mask: np.ndarray | None = None,
) -> tuple[list[_RhsChannel], int]:
    """Assemble linearity-reduced RHS channels for primary + optional ±15% perturbations."""
    n_dofs = grid.dof_count
    channels: list[_RhsChannel] = []
    expanded = expand_load_cases_with_perturbations(spec)
    use_pert = spec.inject_secondary_perturbations and spec.perturbation_ratio > 0.0

    for lc in spec.load_cases:
        matched_nodes = _match_nodes_for_region(
            node_coords, lc.region, grid, domain_mm=spec.domain_mm
        )
        if len(matched_nodes) == 0:
            raise ValueError(
                f"LoadCase {lc.name!r} matched 0 grid nodes on {grid.nx}x{grid.ny}x{grid.nz} grid"
            )
        if active_node_mask is not None:
            active_matched = matched_nodes[active_node_mask[matched_nodes]]
            if len(active_matched) == 0:
                raise ValueError(
                    f"LoadCase {lc.name!r} matched only pure passive_void nodes "
                    "(0 active structural nodes). Adjust load_cases or passive_void."
                )
            matched_nodes = active_matched

        def _assemble_force(
            force_vec: tuple[float, float, float],
            nodes: np.ndarray = matched_nodes,
            case_name: str = lc.name,
        ) -> np.ndarray:
            rhs = np.zeros(n_dofs, dtype=np.float64)
            for axis_i in range(3):
                f_comp = float(force_vec[axis_i])
                if abs(f_comp) <= 1e-15:
                    continue
                dofs = 3 * nodes + axis_i
                free_dofs = dofs[~fixed_dofs_flat[dofs]]
                if len(free_dofs) > 0:
                    rhs[free_dofs] += f_comp / float(len(free_dofs))
            if float(np.linalg.norm(rhs)) <= 1e-15:
                raise ValueError(
                    f"LoadCase {case_name!r} has zero net force on free DOFs "
                    "(all loaded nodes are constrained on the loaded axis)"
                )
            return rhs

        f0 = _assemble_force(lc.force_n)
        if not use_pert:
            channels.append(_RhsChannel(name=lc.name, rhs=f0, weight=float(lc.weight)))
            continue

        # Exact linearity identity:
        # w*c(f0) + 0.25*w*(c(f0+g1)+c(f0-g1)+c(f0+g2)+c(f0-g2))
        # == 2.0*w*c(f0) + 0.5*w*c(g1) + 0.5*w*c(g2)
        fx, fy, fz = lc.force_n
        mag = math.sqrt(fx * fx + fy * fy + fz * fz)
        dx, dy, dz = fx / mag, fy / mag, fz / mag
        ax, ay, az = (1.0, 0.0, 0.0) if abs(dx) < 0.9 else (0.0, 1.0, 0.0)
        e1x, e1y, e1z = dy * az - dz * ay, dz * ax - dx * az, dx * ay - dy * ax
        n1 = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
        e1 = (e1x / n1, e1y / n1, e1z / n1)
        e2 = (
            dy * e1[2] - dz * e1[1],
            dz * e1[0] - dx * e1[2],
            dx * e1[1] - dy * e1[0],
        )
        r_mag = float(spec.perturbation_ratio) * mag
        channels.append(_RhsChannel(name=lc.name, rhs=f0, weight=2.0 * float(lc.weight)))

        for idx, e_vec in ((1, e1), (2, e2)):
            g_vec = (r_mag * e_vec[0], r_mag * e_vec[1], r_mag * e_vec[2])
            # Perturbation may align with a fixed axis on roller supports; skip only if zero
            g_rhs = np.zeros(n_dofs, dtype=np.float64)
            for axis_i in range(3):
                f_comp = float(g_vec[axis_i])
                if abs(f_comp) <= 1e-15:
                    continue
                dofs = 3 * matched_nodes + axis_i
                free_dofs = dofs[~fixed_dofs_flat[dofs]]
                if len(free_dofs) > 0:
                    g_rhs[free_dofs] += f_comp / float(len(free_dofs))
            if float(np.linalg.norm(g_rhs)) > 1e-15:
                channels.append(
                    _RhsChannel(
                        name=f"{lc.name}__perturb_ortho{idx}",
                        rhs=g_rhs,
                        weight=0.5 * float(lc.weight),
                        is_perturbation=True,
                    )
                )

    return channels, len(expanded)


# ---------------------------------------------------------------------------
# Full SIMP + Langelaar + SA-AMG Solver Driver
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SolverOutput:
    """Result container returned by :func:`solve_topology_optimization`."""

    spec: TopOptSpec
    grid: VoxelGrid
    rho: np.ndarray  # (nx, ny, nz) design density field
    xi: np.ndarray  # (nx, ny, nz) physical printed density field
    passive_solid_mask: np.ndarray  # (nx, ny, nz) bool
    passive_void_mask: np.ndarray  # (nx, ny, nz) bool
    fixed_dof_count: int
    effective_load_case_count: int
    metrics: TopOptMetrics
    history: list[TopOptIterationHistory] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fem_dof_count: int = 0
    symmetry_axes_reduced: tuple[str, ...] = ()


@dataclass
class _ParityFemGroup:
    """Half-/quarter-domain FEM assembly and SA-AMG cache for one symmetry parity ``(px, py)``."""

    parity: tuple[int, int]
    assembler: PreindexedBSRAssembler
    fixed_dofs_flat: np.ndarray
    b_rbm_active: np.ndarray
    channels: list[_RhsChannel]
    u_prev: list[np.ndarray]
    ml: Any = None
    m_precond: Any = None


def _build_sa_amg_preconditioner(
    pyamg_mod: Any,
    k_bsr: sp.bsr_matrix,
    b_rbm_active: np.ndarray,
) -> tuple[Any, Any]:
    """Build exact symmetric SPD SA-AMG hierarchy using forward/backward scalar Gauss-Seidel."""
    ml = pyamg_mod.smoothed_aggregation_solver(
        k_bsr,
        B=b_rbm_active,
        strength=("symmetric", {"theta": 0.08}),
        presmoother=("gauss_seidel", {"sweep": "forward", "iterations": 1}),
        postsmoother=("gauss_seidel", {"sweep": "backward", "iterations": 1}),
        max_coarse=500,
    )
    return ml, ml.aspreconditioner(cycle="V")


def _enforce_symmetry(arr_3d: np.ndarray, *, sym_x: bool, sym_y: bool) -> np.ndarray:
    out = arr_3d
    if sym_x:
        out = 0.5 * (out + out[::-1, :, :])
    if sym_y:
        out = 0.5 * (out + out[:, ::-1, :])
    return out


def _reflect_x_nodal_force(f_grid: np.ndarray) -> np.ndarray:
    ref = f_grid[::-1, :, :, :].copy()
    ref[:, :, :, 0] *= -1.0
    return ref


def _reflect_y_nodal_force(f_grid: np.ndarray) -> np.ndarray:
    ref = f_grid[:, ::-1, :, :].copy()
    ref[:, :, :, 1] *= -1.0
    return ref


def _mirror_sub_density(arr_sub: np.ndarray, *, reduce_x: bool, reduce_y: bool) -> np.ndarray:
    out = arr_sub
    if reduce_x:
        out = np.concatenate([out, out[::-1, :, :]], axis=0)
    if reduce_y:
        out = np.concatenate([out, out[:, ::-1, :]], axis=1)
    return np.ascontiguousarray(out)


def _check_symmetry_reduction(
    spec: TopOptSpec,
    grid: VoxelGrid,
    fixed_grid: np.ndarray,
    solid_mask_3d: np.ndarray,
    void_mask_3d: np.ndarray,
    warnings_list: list[str],
) -> tuple[bool, bool]:
    """Verify exact physical & geometric compatibility for half-/quarter-domain FEM reduction."""
    reduce_x = False
    if spec.symmetry_x:
        if grid.nx < 4 or grid.nx % 2 != 0:
            warnings_list.append(
                f"symmetry_x half-domain fallback: nx={grid.nx} must be even and >= 4; "
                "using full-domain density symmetrization."
            )
        elif spec.overhang_filter and spec.build_direction[1] == "X":
            warnings_list.append(
                f"symmetry_x half-domain fallback: overhang_filter with build_direction="
                f"{spec.build_direction!r} breaks X reflection symmetry."
            )
        elif not np.array_equal(fixed_grid, fixed_grid[::-1, :, :, :]):
            warnings_list.append(
                "symmetry_x half-domain fallback: fixed_regions are not symmetric across the X "
                "mid-plane; using full-domain FEM."
            )
        elif not (
            np.array_equal(solid_mask_3d, solid_mask_3d[::-1, :, :])
            and np.array_equal(void_mask_3d, void_mask_3d[::-1, :, :])
        ):
            warnings_list.append(
                "symmetry_x half-domain fallback: passive_solid/passive_void regions are not "
                "symmetric across the X mid-plane; using full-domain FEM."
            )
        else:
            reduce_x = True

    reduce_y = False
    if spec.symmetry_y:
        if grid.ny < 4 or grid.ny % 2 != 0:
            warnings_list.append(
                f"symmetry_y half-domain fallback: ny={grid.ny} must be even and >= 4; "
                "using full-domain density symmetrization."
            )
        elif spec.overhang_filter and spec.build_direction[1] == "Y":
            warnings_list.append(
                f"symmetry_y half-domain fallback: overhang_filter with build_direction="
                f"{spec.build_direction!r} breaks Y reflection symmetry."
            )
        elif not np.array_equal(fixed_grid, fixed_grid[:, ::-1, :, :]):
            warnings_list.append(
                "symmetry_y half-domain fallback: fixed_regions are not symmetric across the Y "
                "mid-plane; using full-domain FEM."
            )
        elif not (
            np.array_equal(solid_mask_3d, solid_mask_3d[:, ::-1, :])
            and np.array_equal(void_mask_3d, void_mask_3d[:, ::-1, :])
        ):
            warnings_list.append(
                "symmetry_y half-domain fallback: passive_solid/passive_void regions are not "
                "symmetric across the Y mid-plane; using full-domain FEM."
            )
        else:
            reduce_y = True

    return (reduce_x, reduce_y)


def _build_parity_fem_groups(
    full_grid: VoxelGrid,
    sub_grid: VoxelGrid,
    ke: np.ndarray,
    fixed_grid_full: np.ndarray,
    rhs_channels_full: list[_RhsChannel],
    *,
    active_elem_mask_sub: np.ndarray,
    b_rbm_sub: np.ndarray,
    reduce_x: bool,
    reduce_y: bool,
    warnings_list: list[str],
) -> list[_ParityFemGroup]:
    """Project full-grid RHS channels onto exact symmetric/antisymmetric active-DOF FEM groups."""
    if not reduce_x and not reduce_y:
        fixed_n3 = fixed_grid_full.reshape(full_grid.node_count, 3)
        assembler = PreindexedBSRAssembler(
            full_grid, ke, fixed_n3, active_elem_mask=active_elem_mask_sub
        )
        active_channels: list[_RhsChannel] = []
        for ch in rhs_channels_full:
            rhs_act = assembler.restrict_vector(ch.rhs)
            rhs_act[assembler.fixed_dofs_flat] = 0.0
            if float(np.linalg.norm(rhs_act)) <= 1e-15:
                continue
            active_channels.append(
                _RhsChannel(
                    name=ch.name,
                    rhs=rhs_act,
                    weight=ch.weight,
                    is_perturbation=ch.is_perturbation,
                )
            )
        if not active_channels:
            raise ValueError(
                "All load cases vanished on active non-void DOFs; "
                "verify load_cases and passive_void"
            )
        return [
            _ParityFemGroup(
                parity=(0, 0),
                assembler=assembler,
                fixed_dofs_flat=assembler.fixed_dofs_flat,
                b_rbm_active=assembler.project_rbm(b_rbm_sub, zero_fixed=True),
                channels=active_channels,
                u_prev=[
                    np.zeros(assembler.n_active_dofs, dtype=np.float64) for _ in active_channels
                ],
            )
        ]

    nx, ny, nz = full_grid.nx, full_grid.ny, full_grid.nz
    sub_nx, sub_ny = sub_grid.nx, sub_grid.ny
    px_opts = (1, -1) if reduce_x else (0,)
    py_opts = (1, -1) if reduce_y else (0,)

    groups: list[_ParityFemGroup] = []
    saw_asymmetric_primary = False

    for px in px_opts:
        for py in py_opts:
            sub_fixed = fixed_grid_full[: sub_nx + 1, : sub_ny + 1, :, :].copy()
            # Exact roller BCs on symmetry mid-planes:
            # +1 (symmetric): normal displacement u_n = 0
            # -1 (antisymmetric): tangential displacements u_t1 = u_t2 = 0
            if reduce_x:
                if px == 1:
                    sub_fixed[sub_nx, :, :, 0] = True
                else:
                    sub_fixed[sub_nx, :, :, 1] = True
                    sub_fixed[sub_nx, :, :, 2] = True
            if reduce_y:
                if py == 1:
                    sub_fixed[:, sub_ny, :, 1] = True
                else:
                    sub_fixed[:, sub_ny, :, 0] = True
                    sub_fixed[:, sub_ny, :, 2] = True

            sub_fixed_n3 = sub_fixed.reshape(sub_grid.node_count, 3)
            sub_assembler: PreindexedBSRAssembler | None = None
            sub_channels: list[_RhsChannel] = []
            for ch in rhs_channels_full:
                f_grid = ch.rhs.reshape(nx + 1, ny + 1, nz + 1, 3)
                f_norm = float(np.linalg.norm(f_grid))
                f_proj = f_grid
                if reduce_x:
                    f_proj = 0.5 * (f_proj + float(px) * _reflect_x_nodal_force(f_proj))
                if reduce_y:
                    f_proj = 0.5 * (f_proj + float(py) * _reflect_y_nodal_force(f_proj))
                if float(np.linalg.norm(f_proj)) <= 1e-11 * max(f_norm, 1e-30):
                    continue
                if not ch.is_perturbation and (px == -1 or py == -1):
                    saw_asymmetric_primary = True

                # Restrict to half/quarter domain with exact 0.5 mid-plane load halving
                f_sub = f_proj[: sub_nx + 1, : sub_ny + 1, :, :].copy()
                if reduce_x:
                    f_sub[sub_nx, :, :, :] *= 0.5
                if reduce_y:
                    f_sub[:, sub_ny, :, :] *= 0.5
                f_sub[sub_fixed] = 0.0
                if float(np.linalg.norm(f_sub)) <= 1e-15:
                    continue
                if sub_assembler is None:
                    sub_assembler = PreindexedBSRAssembler(
                        sub_grid, ke, sub_fixed_n3, active_elem_mask=active_elem_mask_sub
                    )
                rhs_act = sub_assembler.restrict_vector(f_sub.ravel())
                rhs_act[sub_assembler.fixed_dofs_flat] = 0.0
                if float(np.linalg.norm(rhs_act)) <= 1e-15:
                    continue
                tag = f"p{px:+d}_{py:+d}"
                sub_channels.append(
                    _RhsChannel(
                        name=f"{ch.name}__{tag}",
                        rhs=rhs_act,
                        weight=ch.weight,
                        is_perturbation=ch.is_perturbation,
                    )
                )

            if sub_channels and sub_assembler is not None:
                groups.append(
                    _ParityFemGroup(
                        parity=(px, py),
                        assembler=sub_assembler,
                        fixed_dofs_flat=sub_assembler.fixed_dofs_flat,
                        b_rbm_active=sub_assembler.project_rbm(b_rbm_sub, zero_fixed=True),
                        channels=sub_channels,
                        u_prev=[
                            np.zeros(sub_assembler.n_active_dofs, dtype=np.float64)
                            for _ in sub_channels
                        ],
                    )
                )

    if saw_asymmetric_primary:
        warnings_list.append(
            "Primary load case has an antisymmetric component across the symmetry mid-plane; "
            "resolved via exact symmetric + antisymmetric half/quarter-domain parity decomposition."
        )
    if not groups:
        raise ValueError(
            "All load cases vanished after symmetry projection; verify load_cases and fixed_regions"
        )
    return groups


def _backfill_topopt_stress_and_displacement(
    *,
    spec: TopOptSpec,
    fem_groups: list[_ParityFemGroup],
    c_mat: np.ndarray,
    xi_solved_sub: np.ndarray,
    e_scale_solved_sub: np.ndarray,
    reduce_x: bool,
    reduce_y: bool,
    profile: CalibrationProfile | None,
) -> tuple[float | None, float | None, float | None]:
    """Compute ``(min_fos, max_displacement_mm, max_sigma_z_mpa)`` from converged ``u``."""
    if not fem_groups:
        return (None, None, None)

    assembler = fem_groups[0].assembler
    mech = get_material_mechanics(spec.material_id, profile=profile)
    b_center = hex8_center_b_matrix(
        assembler.grid.dx_mm, assembler.grid.dy_mm, assembler.grid.dz_mm
    )

    xi_act = (
        xi_solved_sub[assembler.active_elem_indices]
        if assembler._has_inactive
        else xi_solved_sub
    )
    e_scale_act = (
        e_scale_solved_sub[assembler.active_elem_indices]
        if assembler._has_inactive
        else e_scale_solved_sub
    )
    solid_eval = xi_act >= float(spec.iso_level)
    if not np.any(solid_eval):
        peak_xi = float(np.max(xi_act)) if len(xi_act) > 0 else 0.0
        solid_eval = xi_act >= max(0.1, 0.5 * peak_xi)
    if not np.any(solid_eval):
        return (None, None, None)

    solid_nodes = np.zeros(assembler.n_active_nodes, dtype=bool)
    solid_nodes[assembler.active_elem_nodes[solid_eval]] = True

    u_cases: list[np.ndarray] = []
    if not reduce_x and not reduce_y:
        grp = fem_groups[0]
        primary_indices = [i for i, ch in enumerate(grp.channels) if not ch.is_perturbation]
        if not primary_indices:
            primary_indices = list(range(len(grp.channels)))
        for idx in primary_indices:
            u_cases.append(grp.u_prev[idx])
    else:
        by_base: dict[str, list[tuple[tuple[int, int], np.ndarray]]] = {}
        for grp in fem_groups:
            for ch_idx, ch in enumerate(grp.channels):
                if ch.is_perturbation:
                    continue
                base_name = ch.name.rsplit("__p", 1)[0]
                by_base.setdefault(base_name, []).append((grp.parity, grp.u_prev[ch_idx]))
        if not by_base:
            for grp in fem_groups:
                for ch_idx, ch in enumerate(grp.channels):
                    base_name = ch.name.rsplit("__p", 1)[0]
                    by_base.setdefault(base_name, []).append((grp.parity, grp.u_prev[ch_idx]))

        for items in by_base.values():
            has_odd_x = any(p[0] == -1 for p, _ in items)
            has_odd_y = any(p[1] == -1 for p, _ in items)
            sx_opts = (1.0, -1.0) if (reduce_x and has_odd_x) else (1.0,)
            sy_opts = (1.0, -1.0) if (reduce_y and has_odd_y) else (1.0,)
            for sx in sx_opts:
                for sy in sy_opts:
                    u_comb = np.zeros(assembler.n_active_dofs, dtype=np.float64)
                    for (px, py), u_vec in items:
                        sign = (sx if px == -1 else 1.0) * (sy if py == -1 else 1.0)
                        u_comb += sign * u_vec
                    u_cases.append(u_comb)

    if not u_cases:
        return (None, None, None)

    best_min_fos = MAX_REPORTED_FOS
    best_max_disp = 0.0
    best_max_sigma_z = 0.0
    for u_vec in u_cases:
        u_nodes = u_vec.reshape(assembler.n_active_nodes, 3)
        if np.any(solid_nodes):
            disp_mag = np.linalg.norm(u_nodes[solid_nodes], axis=1)
            best_max_disp = max(best_max_disp, float(np.max(disp_mag)))
        st = evaluate_orthotropic_element_stress(
            u_vec,
            assembler,
            c_mat,
            build_direction=spec.build_direction,
            sigma_xy_allow_mpa=mech.sigma_xy_allow_mpa,
            sigma_z_allow_mpa=mech.sigma_z_allow_mpa,
            tau_xz_allow_mpa=mech.tau_xz_allow_mpa,
            stress_scale_active=e_scale_act,
            b_center=b_center,
        )
        best_min_fos = min(best_min_fos, float(np.min(st.fos[solid_eval])))
        best_max_sigma_z = max(
            best_max_sigma_z, float(np.max(st.sigma_build_tension_mpa[solid_eval]))
        )

    return (
        round(float(best_min_fos), 4),
        round(float(best_max_disp), 6),
        round(float(best_max_sigma_z), 4),
    )


def solve_topology_optimization(
    spec: TopOptSpec,
    *,
    profile: CalibrationProfile | None = None,
    max_wall_s: float | None = None,
) -> SolverOutput:
    """Execute full FP64 CPU 3D FDM-aware SIMP + Langelaar + SA-AMG topology optimization.

    When ``max_wall_s`` is provided, checks elapsed wall-clock time at the end of each SIMP
    iteration; if exceeded, stops gracefully, projects a crisp physical density field, emits
    a warning, and returns valid solver output instead of timing out.
    """
    t_start = time.perf_counter()
    pyamg = _import_pyamg()

    mat_el = get_material_elasticity(spec.material_id, profile=profile)
    grid = compute_voxel_grid(spec, profile=profile)
    full_shape = (grid.nx, grid.ny, grid.nz)
    n_elem_full = grid.nx * grid.ny * grid.nz
    warnings_list: list[str] = list(grid.warnings)

    # 1. Rasterize BCs and passive regions on canonical full grid
    node_coords = _grid_node_coords(grid)
    voxel_centers = _grid_voxel_centers(grid)

    solid_mask_flat_full = np.zeros(n_elem_full, dtype=bool)
    for ps in spec.passive_solid:
        solid_mask_flat_full |= _match_voxels_for_region(
            voxel_centers, ps.region, grid, domain_mm=spec.domain_mm
        )

    void_mask_flat_full = np.zeros(n_elem_full, dtype=bool)
    for pv in spec.passive_void:
        void_mask_flat_full |= _match_voxels_for_region(
            voxel_centers, pv.region, grid, domain_mm=spec.domain_mm
        )

    overlap = solid_mask_flat_full & void_mask_flat_full
    if np.any(overlap):
        raise ValueError(
            f"passive_solid and passive_void overlap on {int(np.sum(overlap))} voxel(s); "
            "keep-in and keep-out regions must be disjoint"
        )

    active_elem_mask_full = ~void_mask_flat_full
    if not np.any(active_elem_mask_full):
        raise ValueError("passive_void covers 100% of design domain; 0 active voxels remain")
    active_node_mask_full = _active_node_mask_for_elements(grid, active_elem_mask_full)

    fixed_mask_n3 = np.zeros((grid.node_count, 3), dtype=bool)
    for fr in spec.fixed_regions:
        nodes = _match_nodes_for_region(node_coords, fr.region, grid, domain_mm=spec.domain_mm)
        if len(nodes) == 0:
            raise ValueError(
                f"FixedRegion {fr.name!r} matched 0 grid nodes on "
                f"{grid.nx}x{grid.ny}x{grid.nz} grid"
            )
        for ax_i, is_fixed in enumerate(fr.axes):
            if is_fixed:
                fixed_mask_n3[nodes, ax_i] = True

    fixed_mask_active_n3 = fixed_mask_n3 & active_node_mask_full[:, None]
    fixed_dofs_flat = fixed_mask_n3.ravel()
    fixed_dof_count = int(np.sum(fixed_mask_active_n3))
    if fixed_dof_count < 6:
        raise ValueError(
            f"Fixed DOFs on active voxel grid ({fixed_dof_count}) insufficient to constrain "
            "6 rigid-body modes"
        )
    discrete_rank, unconstrained_modes = _discrete_rbm_constraint_rank(
        node_coords, fixed_mask_active_n3, spec.domain_mm
    )
    if discrete_rank < 6:
        raise ValueError(
            f"Discrete voxel-grid fixed DOFs are under-constrained: rigid-body rank is "
            f"{discrete_rank}/6 on {grid.nx}x{grid.ny}x{grid.nz} grid "
            f"(fixed_dof_count={fixed_dof_count}). Unconstrained rigid-body mode(s): "
            f"{', '.join(unconstrained_modes)}. Enlarge fixed_regions or refine voxel_size_mm "
            "so non-collinear discrete grid nodes constrain all 6 rigid-body modes."
        )

    solid_mask_3d_full = solid_mask_flat_full.reshape(full_shape)
    void_mask_3d_full = void_mask_flat_full.reshape(full_shape)
    fixed_grid_full = fixed_mask_n3.reshape(grid.nx + 1, grid.ny + 1, grid.nz + 1, 3)

    # 2. Check exact symmetry reduction (true half-/quarter-domain FEM with roller BCs)
    reduce_x, reduce_y = _check_symmetry_reduction(
        spec, grid, fixed_grid_full, solid_mask_3d_full, void_mask_3d_full, warnings_list
    )
    sym_axes_reduced: tuple[str, ...] = tuple(
        ax for ax, on in (("X", reduce_x), ("Y", reduce_y)) if on
    )
    sub_nx = grid.nx // 2 if reduce_x else grid.nx
    sub_ny = grid.ny // 2 if reduce_y else grid.ny
    sub_nz = grid.nz
    sub_shape = (sub_nx, sub_ny, sub_nz)
    n_elem = sub_nx * sub_ny * sub_nz

    if reduce_x or reduce_y:
        sub_nodes = (sub_nx + 1) * (sub_ny + 1) * (sub_nz + 1)
        sub_grid = VoxelGrid(
            nx=sub_nx,
            ny=sub_ny,
            nz=sub_nz,
            dx_mm=grid.dx_mm,
            dy_mm=grid.dy_mm,
            dz_mm=grid.dz_mm,
            origin_mm=grid.origin_mm,
            grid_extent_mm=(sub_nx * grid.dx_mm, sub_ny * grid.dy_mm, sub_nz * grid.dz_mm),
            active_voxels=n_elem,
            node_count=sub_nodes,
            dof_count=3 * sub_nodes,
            build_direction=grid.build_direction,
            overhang_filter=grid.overhang_filter,
            overhang_safe_deg=grid.overhang_safe_deg,
            aspect_ratio_build_over_trans=grid.aspect_ratio_build_over_trans,
        )
        solid_mask_3d = np.ascontiguousarray(solid_mask_3d_full[:sub_nx, :sub_ny, :])
        void_mask_3d = np.ascontiguousarray(void_mask_3d_full[:sub_nx, :sub_ny, :])
    else:
        sub_grid = grid
        solid_mask_3d = solid_mask_3d_full
        void_mask_3d = void_mask_3d_full

    solid_mask_flat = solid_mask_3d.ravel()
    void_mask_flat = void_mask_3d.ravel()
    free_mask_flat = (~solid_mask_flat) & (~void_mask_flat)
    active_count = n_elem - int(np.sum(void_mask_flat))
    if active_count > spec.max_voxels:
        raise ValueError(
            f"Effective solve grid {sub_nx}x{sub_ny}x{sub_nz} has {active_count:,} active "
            f"non-void voxels, exceeding max_voxels={spec.max_voxels:,} after symmetry "
            f"compatibility fallback (warnings: {'; '.join(warnings_list)}). "
            "Fix asymmetric BCs or increase voxel_size_mm."
        )
    if active_count <= 0 or not np.any(free_mask_flat):
        raise ValueError(
            "No designable free voxels remain after passive_solid/passive_void masking"
        )

    target_vf = float(spec.volume_fraction)
    solid_vf = float(np.sum(solid_mask_flat)) / float(active_count)
    free_vf = float(np.sum(free_mask_flat)) / float(active_count)
    if solid_vf > PASSIVE_SOLID_WARN_THRESHOLD and not any(
        "High passive_solid_fraction" in w for w in warnings_list
    ):
        warnings_list.append(
            f"High passive_solid_fraction ({solid_vf:.1%} > "
            f"{PASSIVE_SOLID_WARN_THRESHOLD:.0%}; free design space is {free_vf:.1%}). "
            "Trim non-essential passive_solid keep-in zones to <= 25-30% so the optimizer "
            "can carve open organic ribs instead of a solid box with bumps."
        )
    if solid_vf >= target_vf:
        warnings_list.append(
            f"passive_solid fills {solid_vf:.1%} of active domain (>= target {target_vf:.1%}); "
            "free region will shrink toward minimum volume."
        )

    # 3. Full-grid RHS channels -> exact half/quarter parity groups on active non-void DOFs
    rhs_channels_full, effective_load_count = _build_rhs_channels(
        spec,
        grid,
        node_coords,
        fixed_dofs_flat,
        active_node_mask=active_node_mask_full,
    )
    c_mat = orthotropic_constitutive_matrix(mat_el, build_direction=spec.build_direction)
    ke = hex8_element_stiffness(grid.dx_mm, grid.dy_mm, grid.dz_mm, c_mat)
    b_rbm_sub = build_rigid_body_modes(sub_grid)
    active_elem_mask_sub = ~void_mask_flat
    fem_groups = _build_parity_fem_groups(
        grid,
        sub_grid,
        ke,
        fixed_grid_full,
        rhs_channels_full,
        active_elem_mask_sub=active_elem_mask_sub,
        b_rbm_sub=b_rbm_sub,
        reduce_x=reduce_x,
        reduce_y=reduce_y,
        warnings_list=warnings_list,
    )
    sym_mult = (2.0 if reduce_x else 1.0) * (2.0 if reduce_y else 1.0)
    active_fem_dof_count = fem_groups[0].assembler.n_active_dofs

    r_min_mm = max(float(spec.min_member_size_mm), 1.5 * max(grid.dx_mm, grid.dy_mm, grid.dz_mm))
    w_filter = build_cone_filter(
        sub_grid,
        r_min_mm,
        sym_hi_x=reduce_x,
        sym_hi_y=reduce_y,
    )
    w_filter_t = w_filter.T.tocsr()

    # Remaining axes requiring full-domain averaging only if symmetry fallback occurred
    fallback_sym_x = spec.symmetry_x and not reduce_x
    fallback_sym_y = spec.symmetry_y and not reduce_y

    # 4. Initialize design field on active solve domain
    rho = np.full(n_elem, target_vf, dtype=np.float64)
    rho[solid_mask_flat] = 1.0
    rho[void_mask_flat] = 0.0
    if fallback_sym_x or fallback_sym_y:
        rho = _enforce_symmetry(
            rho.reshape(sub_shape), sym_x=fallback_sym_x, sym_y=fallback_sym_y
        ).ravel()
        rho[solid_mask_flat] = 1.0
        rho[void_mask_flat] = 0.0

    # Helper to evaluate physical density xi(rho) for a given beta
    def _eval_physical_density(
        rho_vec: np.ndarray,
        beta_val: float,
    ) -> tuple[np.ndarray, np.ndarray, LangelaarCache | None]:
        rho_tilde = np.asarray(w_filter @ rho_vec, dtype=np.float64)
        xi_hat, dxi_hat = heaviside_project(rho_tilde, beta_val, eta=0.5)
        xi_hat = np.where(solid_mask_flat, 1.0, xi_hat)
        xi_hat = np.where(void_mask_flat, 0.0, xi_hat)
        dxi_hat = np.where(solid_mask_flat | void_mask_flat, 0.0, dxi_hat)
        if spec.overhang_filter:
            xi_3d, l_cache = langelaar_overhang_forward(
                xi_hat.reshape(sub_shape),
                build_direction=spec.build_direction,
                void_mask=void_mask_3d if np.any(void_mask_3d) else None,
                sym_hi_x=reduce_x,
                sym_hi_y=reduce_y,
            )
            return xi_3d.ravel(), dxi_hat, l_cache
        return xi_hat, dxi_hat, None

    # 5. Main beta-continuation SIMP loop with SA-AMG & adaptive CG rtol
    beta_schedule = spec.beta_schedule
    n_beta = len(beta_schedule)
    step_per_beta = max(1, spec.max_iterations // n_beta)
    beta_idx = 0
    iters_at_beta = 0

    amg_rebuilds = 0
    total_cg_iters = 0
    fgmres_fallbacks = 0
    max_cg_rel_res = 0.0
    prev_iter_max_cg = 0
    prev_max_change = 1.0
    prev_compliance: float | None = None
    initial_compliance: float | None = None
    converged = False
    stopped_early_wall_budget = False
    history: list[TopOptIterationHistory] = []

    p_exp = float(spec.penalization)
    e_contrast = 1.0 - SIMP_E_MIN
    void_active_mask = ~void_mask_flat

    xi = np.zeros(n_elem, dtype=np.float64)
    last_xi_clamped = np.zeros(n_elem, dtype=np.float64)
    last_e_scale = np.ones(n_elem, dtype=np.float64)
    final_compliance = 0.0

    def _run_pcg(
        k_mat: sp.spmatrix,
        rhs_vec: np.ndarray,
        precond: Any,
        init_x: np.ndarray,
        tol: float,
    ) -> tuple[np.ndarray, int, int]:
        cg_count = 0

        def _cb(_xk: np.ndarray) -> None:
            nonlocal cg_count
            cg_count += 1

        u_sol, info = scipy_cg(
            k_mat,
            rhs_vec,
            x0=init_x,
            rtol=tol,
            atol=0.0,
            maxiter=400,
            M=precond,
            callback=_cb,
        )
        return np.asarray(u_sol, dtype=np.float64), int(info), cg_count

    def _run_fgmres_w_cycle(
        k_mat: sp.spmatrix,
        rhs_vec: np.ndarray,
        ml_hierarchy: Any,
        tol: float,
    ) -> tuple[np.ndarray, int, int]:
        w_precond = ml_hierarchy.aspreconditioner(cycle="W")
        res_hist: list[float] = []
        u_fg, fg_info = pyamg.krylov.fgmres(
            k_mat,
            rhs_vec,
            x0=np.zeros_like(rhs_vec),
            tol=tol,
            restart=40,
            maxiter=5,
            M=w_precond,
            residuals=res_hist,
        )
        return np.asarray(u_fg, dtype=np.float64), int(fg_info), max(1, len(res_hist) - 1)

    for it in range(spec.max_iterations):
        beta = float(beta_schedule[beta_idx])
        xi, dxi_hat, l_cache = _eval_physical_density(rho, beta)
        xi_clamped = np.clip(xi, 0.0, 1.0)
        e_scale = SIMP_E_MIN + e_contrast * (xi_clamped**p_exp)
        last_xi_clamped = xi_clamped
        last_e_scale = e_scale

        # Decide whether to build/rebuild SA-AMG hierarchy across active parity groups.
        # Under adaptive default reuse (interval <= 2), also rebuild immediately while the
        # density field is undergoing large early/mid SIMP moves (prev_max_change > 0.08)
        # to avoid expensive CG blowups on stale hierarchies, then reuse once settling.
        need_amg_rebuild = (
            any(grp.ml is None for grp in fem_groups)
            or (it % spec.amg_rebuild_interval == 0)
            or (iters_at_beta == 0 and it > 0)
            or (prev_iter_max_cg > spec.amg_max_cg_iters_before_rebuild)
            or (spec.amg_rebuild_interval <= 2 and prev_max_change > 0.08)
        )

        # Adaptive PCG tolerance (cg_rtol_start -> cg_rtol_end); looser for perturbation RHS
        frac = float(it) / float(max(1, spec.max_iterations - 1))
        if beta_idx == n_beta - 1:
            cg_rtol = float(spec.cg_rtol_end)
        else:
            cg_rtol = float(spec.cg_rtol_start) * (
                (float(spec.cg_rtol_end) / float(spec.cg_rtol_start)) ** frac
            )
        pert_rtol = min(PERTURBATION_RTOL_MAX, max(cg_rtol, cg_rtol * PERTURBATION_RTOL_MULT))

        iter_compliance = 0.0
        weighted_ce = np.zeros(n_elem, dtype=np.float64)
        iter_cg_total = 0
        iter_cg_max = 0
        iter_max_res = 0.0
        iter_amg_rebuilt = False

        for grp in fem_groups:
            k_bsr = grp.assembler.assemble(e_scale)
            k_csr = k_bsr.tocsr()
            grp_rebuilt = False
            if need_amg_rebuild or grp.ml is None:
                grp.ml, grp.m_precond = _build_sa_amg_preconditioner(
                    pyamg, k_bsr, grp.b_rbm_active
                )
                grp_rebuilt = True
                iter_amg_rebuilt = True

            for ch_idx, ch in enumerate(grp.channels):
                rhs = ch.rhs
                rhs_norm = float(np.linalg.norm(rhs))
                x0 = grp.u_prev[ch_idx]
                x0[grp.fixed_dofs_flat] = 0.0
                ch_rtol = pert_rtol if ch.is_perturbation else cg_rtol

                u_sol, info, cg_count = _run_pcg(k_csr, rhs, grp.m_precond, x0, ch_rtol)
                rel_res = float(np.linalg.norm(k_csr @ u_sol - rhs)) / max(rhs_norm, 1e-30)

                retry_tol = max(1e-3, 10.0 * ch_rtol)
                needs_retry = (
                    info != 0
                    or not np.all(np.isfinite(u_sol))
                    or not math.isfinite(rel_res)
                    or rel_res > retry_tol
                )
                # Tier-1 fail-safe: rebuild SA-AMG hierarchy and retry CG from zero initial guess
                if needs_retry and not grp_rebuilt:
                    grp.ml, grp.m_precond = _build_sa_amg_preconditioner(
                        pyamg, k_bsr, grp.b_rbm_active
                    )
                    grp_rebuilt = True
                    iter_amg_rebuilt = True
                    u_sol, info, retry_cg = _run_pcg(
                        k_csr, rhs, grp.m_precond, np.zeros_like(x0), ch_rtol
                    )
                    cg_count += retry_cg
                    rel_res = float(np.linalg.norm(k_csr @ u_sol - rhs)) / max(rhs_norm, 1e-30)
                    needs_retry = (
                        info != 0
                        or not np.all(np.isfinite(u_sol))
                        or not math.isfinite(rel_res)
                        or rel_res > retry_tol
                    )

                # Tier-2 fail-safe: flexible GMRES + W-cycle (runs even on iter 0 / rebuilt AMG)
                if needs_retry:
                    u_sol, info, fg_iters = _run_fgmres_w_cycle(k_csr, rhs, grp.ml, ch_rtol)
                    cg_count += fg_iters
                    fgmres_fallbacks += 1
                    rel_res = float(np.linalg.norm(k_csr @ u_sol - rhs)) / max(rhs_norm, 1e-30)

                if not np.all(np.isfinite(u_sol)) or not math.isfinite(rel_res) or rel_res > 1e-2:
                    raise RuntimeError(
                        f"SA-AMG PCG/FGMRES failed on iteration {it}, channel {ch.name!r} "
                        f"(info={info}, rel_res={rel_res:.3e}). Check BCs and supports."
                    )

                u_sol[grp.fixed_dofs_flat] = 0.0
                grp.u_prev[ch_idx] = u_sol
                iter_cg_total += cg_count
                iter_cg_max = max(iter_cg_max, cg_count)
                iter_max_res = max(iter_max_res, rel_res)

                iter_compliance += sym_mult * ch.weight * float(np.dot(rhs, u_sol))
                weighted_ce += sym_mult * ch.weight * grp.assembler.element_strain_energy(u_sol)

        if iter_amg_rebuilt:
            amg_rebuilds += 1

        total_cg_iters += iter_cg_total
        prev_iter_max_cg = iter_cg_max
        max_cg_rel_res = max(max_cg_rel_res, iter_max_res)
        final_compliance = max(0.0, iter_compliance)
        if initial_compliance is None:
            initial_compliance = final_compliance

        # 6. Exact reverse-mode sensitivity chain: xi -> xi_hat -> rho_tilde -> rho
        dc_dxi = -p_exp * e_contrast * (xi_clamped ** (p_exp - 1.0)) * weighted_ce
        dv_dxi = np.where(void_active_mask, 1.0 / float(active_count), 0.0)

        if l_cache is not None:
            dc_dxi_hat = langelaar_overhang_adjoint(dc_dxi.reshape(sub_shape), l_cache).ravel()
            dv_dxi_hat = langelaar_overhang_adjoint(dv_dxi.reshape(sub_shape), l_cache).ravel()
        else:
            dc_dxi_hat = dc_dxi
            dv_dxi_hat = dv_dxi

        dc_drho = np.asarray(w_filter_t @ (dc_dxi_hat * dxi_hat), dtype=np.float64)
        dv_drho = np.asarray(w_filter_t @ (dv_dxi_hat * dxi_hat), dtype=np.float64)

        # 7. Damped Optimality Criteria (OC) update with exact physical volume bisection
        damp = 0.5 if beta < 8.0 else 0.35
        move = float(spec.move_limit) if beta < 16.0 else min(float(spec.move_limit), 0.15)
        dc_free = np.minimum(dc_drho[free_mask_flat], -1e-30)
        dv_free = np.maximum(dv_drho[free_mask_flat], 1e-30)
        rho_free = rho[free_mask_flat]
        ratio_base = -dc_free / dv_free

        lo_bound = np.maximum(0.0, rho_free - move)
        hi_bound = np.minimum(1.0, rho_free + move)

        l1 = 0.0
        l2 = max(1.0, float(np.max(ratio_base)) * 1e4)

        def _oc_candidate(
            lam_val: float,
            rho_cur: np.ndarray = rho,
            ratio_cur: np.ndarray = ratio_base,
            rho_f: np.ndarray = rho_free,
            damp_val: float = damp,
            lo_b: np.ndarray = lo_bound,
            hi_b: np.ndarray = hi_bound,
        ) -> np.ndarray:
            cand = rho_cur.copy()
            b_e = ratio_cur / max(lam_val, 1e-30)
            upd = rho_f * (b_e**damp_val)
            cand[free_mask_flat] = np.clip(upd, lo_b, hi_b)
            cand[solid_mask_flat] = 1.0
            cand[void_mask_flat] = 0.0
            if fallback_sym_x or fallback_sym_y:
                cand = _enforce_symmetry(
                    cand.reshape(sub_shape), sym_x=fallback_sym_x, sym_y=fallback_sym_y
                ).ravel()
                cand[solid_mask_flat] = 1.0
                cand[void_mask_flat] = 0.0
            return cand

        # Expand l2 if needed so l2 produces volume <= target_vf
        for _ in range(12):
            cand_hi = _oc_candidate(l2)
            xi_hi, _, _ = _eval_physical_density(cand_hi, beta)
            if float(np.mean(xi_hi[void_active_mask])) <= target_vf:
                break
            l2 *= 10.0

        rho_new = rho.copy()
        for _ in range(36):
            lmid = 0.5 * (l1 + l2)
            rho_new = _oc_candidate(lmid)
            xi_cand, _, _ = _eval_physical_density(rho_new, beta)
            v_cand = float(np.mean(xi_cand[void_active_mask]))
            if v_cand > target_vf:
                l1 = lmid
            else:
                l2 = lmid
            if abs(v_cand - target_vf) < 1e-5 or (l2 - l1) / max(l1 + l2, 1e-30) < 1e-6:
                break

        max_change = float(np.max(np.abs(rho_new - rho)))
        prev_max_change = max_change
        rho = rho_new

        vol_cur = float(np.mean(xi_clamped[void_active_mask]))
        xi_act = xi_clamped[void_active_mask]
        mnd_cur = float(4.0 * np.mean(xi_act * (1.0 - xi_act)))

        history.append(
            TopOptIterationHistory(
                iteration=it,
                beta=beta,
                compliance=round(final_compliance, 6),
                volume_fraction=round(vol_cur, 6),
                grayness_mnd=round(mnd_cur, 6),
                max_change=round(max_change, 6),
                cg_iters_total=iter_cg_total,
                cg_max_rel_residual=float(f"{iter_max_res:.3e}"),
                amg_rebuilt=iter_amg_rebuilt,
            )
        )

        rel_comp_change = (
            abs(final_compliance - prev_compliance) / max(abs(prev_compliance), 1e-12)
            if prev_compliance is not None
            else 1.0
        )
        prev_compliance = final_compliance
        iters_at_beta += 1

        if beta_idx < n_beta - 1:
            if iters_at_beta >= step_per_beta or (
                iters_at_beta >= 4
                and max_change < 0.01
                and rel_comp_change < float(spec.convergence_tol)
            ):
                beta_idx += 1
                iters_at_beta = 0
        else:
            if iters_at_beta >= 3 and (
                max_change < 0.008 or rel_comp_change < float(spec.convergence_tol) * 0.5
            ):
                converged = True
                break

        if max_wall_s is not None and (time.perf_counter() - t_start) >= float(max_wall_s):
            stopped_early_wall_budget = True
            elapsed_now = time.perf_counter() - t_start
            warnings_list.append(
                f"Stopped early at wall-clock budget ({elapsed_now:.1f} s >= {max_wall_s:.1f} s) "
                f"after {it + 1}/{spec.max_iterations} iterations; projecting final crisp field "
                f"(beta={float(beta_schedule[-1]):g})."
            )
            break

    # Final physical density evaluation -> mirror cleanly back to full domain
    if stopped_early_wall_budget and beta_idx < n_beta - 1:
        crisp_beta = float(beta_schedule[-1])
        xi_crisp, _, _ = _eval_physical_density(rho, crisp_beta)
        xi_crisp_clamped = np.clip(xi_crisp, 0.0, 1.0)
        if float(np.max(xi_crisp_clamped)) >= float(spec.iso_level) + 0.05:
            xi_final_clamped = xi_crisp_clamped
        else:
            xi_fb, _, _ = _eval_physical_density(rho, float(beta_schedule[beta_idx]))
            xi_final_clamped = np.clip(xi_fb, 0.0, 1.0)
    else:
        final_beta = float(beta_schedule[beta_idx])
        xi_final, _, _ = _eval_physical_density(rho, final_beta)
        xi_final_clamped = np.clip(xi_final, 0.0, 1.0)

    if fgmres_fallbacks > 0:
        warnings_list.append(
            f"Tier-2 FGMRES (W-cycle) fallback invoked {fgmres_fallbacks} time(s) to recover "
            "high-contrast linear solves."
        )

    xi_final_act = xi_final_clamped[void_active_mask]
    achieved_vf = float(np.mean(xi_final_act))
    grayness_mnd = float(4.0 * np.mean(xi_final_act * (1.0 - xi_final_act)))

    if np.any(solid_mask_flat):
        keep_in_sat = float(np.mean(xi_final_clamped[solid_mask_flat] >= 0.5))
        if keep_in_sat < 0.95:
            warnings_list.append(
                f"Only {keep_in_sat:.1%} of passive_solid voxels reached xi >= 0.5 "
                "(elevated keep-in region may lack full overhang support)."
            )
    else:
        keep_in_sat = 1.0

    rho_full_3d = _mirror_sub_density(
        rho.reshape(sub_shape), reduce_x=reduce_x, reduce_y=reduce_y
    )
    xi_full_3d = _mirror_sub_density(
        xi_final_clamped.reshape(sub_shape), reduce_x=reduce_x, reduce_y=reduce_y
    )

    # Backfill min_fos, max_displacement_mm, max_sigma_z_mpa from final u (zero extra solves)
    min_fos_val, max_disp_val, max_sig_z_val = _backfill_topopt_stress_and_displacement(
        spec=spec,
        fem_groups=fem_groups,
        c_mat=c_mat,
        xi_solved_sub=last_xi_clamped,
        e_scale_solved_sub=last_e_scale,
        reduce_x=reduce_x,
        reduce_y=reduce_y,
        profile=profile,
    )

    elapsed_solve = time.perf_counter() - t_start
    init_c = initial_compliance if initial_compliance is not None else final_compliance
    comp_ratio = final_compliance / max(init_c, 1e-12)

    metrics = TopOptMetrics(
        initial_compliance=round(init_c, 6),
        final_compliance=round(final_compliance, 6),
        compliance_ratio=round(comp_ratio, 6),
        target_volume_fraction=round(target_vf, 6),
        achieved_volume_fraction=round(achieved_vf, 6),
        grayness_mnd=round(grayness_mnd, 6),
        iterations_completed=len(history),
        converged=converged,
        total_cg_iters=total_cg_iters,
        amg_rebuilds=amg_rebuilds,
        max_cg_rel_residual=float(f"{max_cg_rel_res:.3e}"),
        keep_in_satisfaction=round(keep_in_sat, 6),
        elapsed_solve_s=round(elapsed_solve, 3),
        elapsed_total_s=round(elapsed_solve, 3),
        active_fem_dofs=active_fem_dof_count,
        passive_solid_fraction=round(solid_vf, 6),
        free_design_fraction=round(free_vf, 6),
        stopped_early_wall_budget=stopped_early_wall_budget,
        fgmres_fallbacks=fgmres_fallbacks,
        min_fos=min_fos_val,
        max_displacement_mm=max_disp_val,
        max_sigma_z_mpa=max_sig_z_val,
    )

    return SolverOutput(
        spec=spec,
        grid=grid,
        rho=rho_full_3d,
        xi=xi_full_3d,
        passive_solid_mask=solid_mask_3d_full,
        passive_void_mask=void_mask_3d_full,
        fixed_dof_count=fixed_dof_count,
        effective_load_case_count=effective_load_count,
        metrics=metrics,
        history=history,
        warnings=warnings_list,
        fem_dof_count=active_fem_dof_count,
        symmetry_axes_reduced=sym_axes_reduced,
    )


__all__ = [
    "FAILURE_MODE_NAMES",
    "LANGELAAR_EPS",
    "LANGELAAR_NS",
    "LANGELAAR_P",
    "LANGELAAR_Q",
    "LANGELAAR_XI0",
    "MAX_REPORTED_FOS",
    "SIMP_E_MIN",
    "ElementStressSummary",
    "LangelaarCache",
    "PreindexedBSRAssembler",
    "SolverOutput",
    "build_cone_filter",
    "build_rigid_body_modes",
    "evaluate_orthotropic_element_stress",
    "heaviside_project",
    "hex8_center_b_matrix",
    "hex8_element_stiffness",
    "hex8_gauss_b_matrices",
    "langelaar_overhang_adjoint",
    "langelaar_overhang_forward",
    "orthotropic_constitutive_matrix",
    "solve_topology_optimization",
]
