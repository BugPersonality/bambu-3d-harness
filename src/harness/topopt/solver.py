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

from harness.contracts import CalibrationProfile, Vec3
from harness.topopt.spec import (
    _RBM_MODE_NAMES,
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
SIMP_E_MIN: Final[float] = 1e-9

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


# ---------------------------------------------------------------------------
# Physical-mm Cone Filter & Smooth Heaviside Projection
# ---------------------------------------------------------------------------
def build_cone_filter(grid: VoxelGrid, r_min_mm: float) -> sp.csr_matrix:
    """Build row-normalized physical-mm spherical cone filter ``W`` via ``cKDTree``."""
    if r_min_mm <= 0.0:
        raise ValueError(f"r_min_mm must be positive, got {r_min_mm}")
    ox, oy, oz = grid.origin_mm
    xs = ox + (np.arange(grid.nx, dtype=np.float64) + 0.5) * grid.dx_mm
    ys = oy + (np.arange(grid.ny, dtype=np.float64) + 0.5) * grid.dy_mm
    zs = oz + (np.arange(grid.nz, dtype=np.float64) + 0.5) * grid.dz_mm
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    centers = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    n_elem = len(centers)

    tree = cKDTree(centers)
    dist_coo = tree.sparse_distance_matrix(tree, max_distance=r_min_mm, output_type="coo_matrix")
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
) -> tuple[np.ndarray, LangelaarCache]:
    """Bottom-to-top 3D Langelaar overhang filter with max-scaled ``smax`` & exact ``smin``."""
    xi_hat_bf = _to_build_frame(np.asarray(xi_hat, dtype=np.float64), build_direction)
    void_bf = (
        _to_build_frame(np.asarray(void_mask, dtype=bool), build_direction)
        if void_mask is not None
        else None
    )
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

        lam_pad.fill(0.0)
        for ox, oy in _CROSS_OFFSETS:
            s_m = pad_prev[1 + ox : na + 1 + ox, 1 + oy : nb + 1 + oy]
            contrib = f_k * ((s_m * inv_smax) ** exp_ratio)
            lam_pad[1 + ox : na + 1 + ox, 1 + oy : nb + 1 + oy] += contrib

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
    """

    def __init__(
        self,
        grid: VoxelGrid,
        ke: np.ndarray,
        fixed_dofs_mask: np.ndarray,
    ) -> None:
        self.grid = grid
        self.n_nodes = grid.node_count
        self.n_dofs = grid.dof_count
        self.n_elem = grid.active_voxels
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

        # Precompute (n_elem, 24) DOF map for fast vectorized element strain energy
        elem_dofs = np.empty((self.n_elem, 24), dtype=np.int32)
        for a in range(8):
            elem_dofs[:, 3 * a] = 3 * elem_nodes[:, a]
            elem_dofs[:, 3 * a + 1] = 3 * elem_nodes[:, a] + 1
            elem_dofs[:, 3 * a + 2] = 3 * elem_nodes[:, a] + 2
        self.elem_dofs = elem_dofs

        # Local (64, 3, 3) nodal stiffness blocks
        ke_blocks = np.empty((64, 3, 3), dtype=np.float64)
        for a in range(8):
            for b in range(8):
                ke_blocks[a * 8 + b] = self.ke[3 * a : 3 * a + 3, 3 * b : 3 * b + 3]
        self._ke_blocks = ke_blocks

        # Build sorted unique (row_node, col_node) BSR sparsity pattern once
        row_nodes = np.repeat(elem_nodes, 8, axis=1).ravel()
        col_nodes = np.tile(elem_nodes, (1, 8)).ravel()
        keys = row_nodes.astype(np.int64) * np.int64(self.n_nodes) + col_nodes.astype(np.int64)
        unique_keys, inv_idx = np.unique(keys, return_inverse=True)

        u_rows = (unique_keys // np.int64(self.n_nodes)).astype(np.int32)
        u_cols = (unique_keys % np.int64(self.n_nodes)).astype(np.int32)
        self.n_blocks = len(unique_keys)
        self.indptr = np.searchsorted(u_rows, np.arange(self.n_nodes + 1, dtype=np.int32)).astype(
            np.int32
        )
        self.indices = u_cols
        # Shape (64, n_elem): for each local pair ab, strictly unique block indices
        self._pair_to_block = inv_idx.reshape(self.n_elem, 64).T.copy()

        # Precompute symmetric Dirichlet elimination mask & diagonal penalty indices
        fixed_mask_n3 = np.asarray(fixed_dofs_mask, dtype=bool).reshape(self.n_nodes, 3)
        self.fixed_dofs_flat = fixed_mask_n3.ravel()

        row_free = (~fixed_mask_n3[u_rows]).astype(np.float64)  # (n_blocks, 3)
        col_free = (~fixed_mask_n3[u_cols]).astype(np.float64)  # (n_blocks, 3)
        self._bc_block_mask = row_free[:, :, None] * col_free[:, None, :]

        diag_block_mask = u_rows == u_cols
        diag_block_indices = np.flatnonzero(diag_block_mask)
        diag_node_ids = u_rows[diag_block_indices]
        node_to_diag_block = np.empty(self.n_nodes, dtype=np.int32)
        node_to_diag_block[diag_node_ids] = diag_block_indices.astype(np.int32)

        fixed_node_idx, fixed_axis_idx = np.nonzero(fixed_mask_n3)
        self._fixed_diag_blocks = node_to_diag_block[fixed_node_idx]
        self._fixed_diag_axes = fixed_axis_idx.astype(np.int32)
        self._diag_penalty = float(np.mean(np.diag(self.ke)))

    def assemble(self, e_scale: np.ndarray) -> sp.bsr_matrix:
        """Assemble symmetric positive definite ``(3, 3)`` BSR stiffness matrix for ``e_scale``."""
        scale = np.asarray(e_scale, dtype=np.float64).ravel()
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
            shape=(self.n_dofs, self.n_dofs),
            blocksize=(3, 3),
            copy=False,
        )

    def element_strain_energy(self, u: np.ndarray) -> np.ndarray:
        """Compute ``u_e^T K_e u_e`` for every element in vectorized float64."""
        ue = u[self.elem_dofs]  # (n_elem, 24)
        kue = ue @ self.ke  # (n_elem, 24)
        return np.asarray(np.einsum("ij,ij->i", ue, kue), dtype=np.float64)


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


def _build_rhs_channels(
    spec: TopOptSpec,
    grid: VoxelGrid,
    node_coords: np.ndarray,
    fixed_dofs_flat: np.ndarray,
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


def _enforce_symmetry(arr_3d: np.ndarray, *, sym_x: bool, sym_y: bool) -> np.ndarray:
    out = arr_3d
    if sym_x:
        out = 0.5 * (out + out[::-1, :, :])
    if sym_y:
        out = 0.5 * (out + out[:, ::-1, :])
    return out


def solve_topology_optimization(
    spec: TopOptSpec,
    *,
    profile: CalibrationProfile | None = None,
) -> SolverOutput:
    """Execute full FP64 CPU 3D FDM-aware SIMP + Langelaar + SA-AMG topology optimization."""
    t_start = time.perf_counter()
    pyamg = _import_pyamg()

    mat_el = get_material_elasticity(spec.material_id, profile=profile)
    grid = compute_voxel_grid(spec, profile=profile)
    shape_3d = (grid.nx, grid.ny, grid.nz)
    n_elem = grid.active_voxels
    warnings_list: list[str] = []

    # 1. Rasterize BCs and passive regions
    node_coords = _grid_node_coords(grid)
    voxel_centers = _grid_voxel_centers(grid)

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

    fixed_dofs_flat = fixed_mask_n3.ravel()
    fixed_dof_count = int(np.sum(fixed_dofs_flat))
    if fixed_dof_count < 6:
        raise ValueError(
            f"Fixed DOFs on voxel grid ({fixed_dof_count}) insufficient to constrain "
            "6 rigid-body modes"
        )
    discrete_rank, unconstrained_modes = _discrete_rbm_constraint_rank(
        node_coords, fixed_mask_n3, spec.domain_mm
    )
    if discrete_rank < 6:
        raise ValueError(
            f"Discrete voxel-grid fixed DOFs are under-constrained: rigid-body rank is "
            f"{discrete_rank}/6 on {grid.nx}x{grid.ny}x{grid.nz} grid "
            f"(fixed_dof_count={fixed_dof_count}). Unconstrained rigid-body mode(s): "
            f"{', '.join(unconstrained_modes)}. Enlarge fixed_regions or refine voxel_size_mm "
            "so non-collinear discrete grid nodes constrain all 6 rigid-body modes."
        )

    solid_mask_flat = np.zeros(n_elem, dtype=bool)
    for ps in spec.passive_solid:
        solid_mask_flat |= _match_voxels_for_region(
            voxel_centers, ps.region, grid, domain_mm=spec.domain_mm
        )

    void_mask_flat = np.zeros(n_elem, dtype=bool)
    for pv in spec.passive_void:
        void_mask_flat |= _match_voxels_for_region(
            voxel_centers, pv.region, grid, domain_mm=spec.domain_mm
        )

    overlap = solid_mask_flat & void_mask_flat
    if np.any(overlap):
        raise ValueError(
            f"passive_solid and passive_void overlap on {int(np.sum(overlap))} voxel(s); "
            "keep-in and keep-out regions must be disjoint"
        )

    solid_mask_3d = solid_mask_flat.reshape(shape_3d)
    void_mask_3d = void_mask_flat.reshape(shape_3d)
    free_mask_flat = (~solid_mask_flat) & (~void_mask_flat)
    active_count = n_elem - int(np.sum(void_mask_flat))
    if active_count <= 0 or not np.any(free_mask_flat):
        raise ValueError(
            "No designable free voxels remain after passive_solid/passive_void masking"
        )

    target_vf = float(spec.volume_fraction)
    solid_vf = float(np.sum(solid_mask_flat)) / float(active_count)
    if solid_vf >= target_vf:
        warnings_list.append(
            f"passive_solid fills {solid_vf:.1%} of active domain (>= target {target_vf:.1%}); "
            "free region will shrink toward minimum volume."
        )

    # 2. RHS channels (primary + linearity-reduced ±15% perturbations)
    rhs_channels, effective_load_count = _build_rhs_channels(
        spec, grid, node_coords, fixed_dofs_flat
    )

    # 3. Element stiffness, pre-indexed BSR assembler, 6 RBMs, and physical-mm cone filter
    c_mat = orthotropic_constitutive_matrix(mat_el, build_direction=spec.build_direction)
    ke = hex8_element_stiffness(grid.dx_mm, grid.dy_mm, grid.dz_mm, c_mat)
    assembler = PreindexedBSRAssembler(grid, ke, fixed_mask_n3)
    b_rbm = build_rigid_body_modes(grid)

    r_min_mm = max(float(spec.min_member_size_mm), 1.5 * max(grid.dx_mm, grid.dy_mm, grid.dz_mm))
    w_filter = build_cone_filter(grid, r_min_mm)
    w_filter_t = w_filter.T.tocsr()

    # 4. Initialize design field
    rho = np.full(n_elem, target_vf, dtype=np.float64)
    rho[solid_mask_flat] = 1.0
    rho[void_mask_flat] = 0.0
    if spec.symmetry_x or spec.symmetry_y:
        rho = _enforce_symmetry(
            rho.reshape(shape_3d), sym_x=spec.symmetry_x, sym_y=spec.symmetry_y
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
                xi_hat.reshape(shape_3d),
                build_direction=spec.build_direction,
                void_mask=void_mask_3d if np.any(void_mask_3d) else None,
            )
            return xi_3d.ravel(), dxi_hat, l_cache
        return xi_hat, dxi_hat, None

    # 5. Main beta-continuation SIMP loop with AMG reuse & adaptive CG rtol
    beta_schedule = spec.beta_schedule
    n_beta = len(beta_schedule)
    step_per_beta = max(1, spec.max_iterations // n_beta)
    beta_idx = 0
    iters_at_beta = 0

    u_prev: list[np.ndarray] = [np.zeros(grid.dof_count, dtype=np.float64) for _ in rhs_channels]
    ml: Any = None
    m_precond: Any = None
    amg_rebuilds = 0
    total_cg_iters = 0
    max_cg_rel_res = 0.0
    prev_iter_max_cg = 0
    prev_compliance: float | None = None
    initial_compliance: float | None = None
    converged = False
    history: list[TopOptIterationHistory] = []

    p_exp = float(spec.penalization)
    e_contrast = 1.0 - SIMP_E_MIN
    void_active_mask = ~void_mask_flat

    xi = np.zeros(n_elem, dtype=np.float64)
    final_compliance = 0.0

    for it in range(spec.max_iterations):
        beta = float(beta_schedule[beta_idx])
        xi, dxi_hat, l_cache = _eval_physical_density(rho, beta)
        xi_clamped = np.clip(xi, 0.0, 1.0)
        e_scale = SIMP_E_MIN + e_contrast * (xi_clamped**p_exp)

        k_bsr = assembler.assemble(e_scale)

        # Decide whether to build/rebuild SA-AMG hierarchy
        need_amg_rebuild = (
            ml is None
            or (it % spec.amg_rebuild_interval == 0)
            or (iters_at_beta == 0 and it > 0)
            or (prev_iter_max_cg > spec.amg_max_cg_iters_before_rebuild)
        )
        amg_rebuilt = False
        if need_amg_rebuild:
            ml = pyamg.smoothed_aggregation_solver(
                k_bsr,
                B=b_rbm,
                presmoother=("block_gauss_seidel", {"sweep": "symmetric"}),
                postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}),
            )
            m_precond = ml.aspreconditioner(cycle="V")
            amg_rebuilds += 1
            amg_rebuilt = True

        # Adaptive PCG tolerance (cg_rtol_start -> cg_rtol_end)
        frac = float(it) / float(max(1, spec.max_iterations - 1))
        if beta_idx == n_beta - 1:
            cg_rtol = float(spec.cg_rtol_end)
        else:
            cg_rtol = float(spec.cg_rtol_start) * (
                (float(spec.cg_rtol_end) / float(spec.cg_rtol_start)) ** frac
            )

        iter_compliance = 0.0
        weighted_ce = np.zeros(n_elem, dtype=np.float64)
        iter_cg_total = 0
        iter_cg_max = 0
        iter_max_res = 0.0

        for ch_idx, ch in enumerate(rhs_channels):
            rhs = ch.rhs
            rhs_norm = float(np.linalg.norm(rhs))
            x0 = u_prev[ch_idx]
            x0[fixed_dofs_flat] = 0.0

            def _run_pcg(
                k_mat: sp.bsr_matrix,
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

            u_sol, info, cg_count = _run_pcg(k_bsr, rhs, m_precond, x0, cg_rtol)
            rel_res = float(np.linalg.norm(k_bsr @ u_sol - rhs)) / max(rhs_norm, 1e-30)

            # Fail-safe: rebuild AMG once and retry if reused hierarchy struggled
            needs_retry = (
                info != 0 or not math.isfinite(rel_res) or rel_res > max(1e-3, 10.0 * cg_rtol)
            )
            if needs_retry and not amg_rebuilt:
                ml = pyamg.smoothed_aggregation_solver(
                    k_bsr,
                    B=b_rbm,
                    presmoother=("block_gauss_seidel", {"sweep": "symmetric"}),
                    postsmoother=("block_gauss_seidel", {"sweep": "symmetric"}),
                )
                m_precond = ml.aspreconditioner(cycle="V")
                amg_rebuilds += 1
                amg_rebuilt = True
                u_sol, info, cg_count = _run_pcg(
                    k_bsr, rhs, m_precond, np.zeros_like(x0), cg_rtol
                )
                rel_res = float(np.linalg.norm(k_bsr @ u_sol - rhs)) / max(rhs_norm, 1e-30)

            if not np.all(np.isfinite(u_sol)) or not math.isfinite(rel_res) or rel_res > 1e-2:
                raise RuntimeError(
                    f"SA-AMG PCG failed on iteration {it}, channel {ch.name!r} "
                    f"(info={info}, rel_res={rel_res:.3e}). Check boundary conditions and supports."
                )

            u_sol[fixed_dofs_flat] = 0.0
            u_prev[ch_idx] = u_sol
            iter_cg_total += cg_count
            iter_cg_max = max(iter_cg_max, cg_count)
            iter_max_res = max(iter_max_res, rel_res)

            iter_compliance += ch.weight * float(np.dot(rhs, u_sol))
            weighted_ce += ch.weight * assembler.element_strain_energy(u_sol)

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
            dc_dxi_hat = langelaar_overhang_adjoint(dc_dxi.reshape(shape_3d), l_cache).ravel()
            dv_dxi_hat = langelaar_overhang_adjoint(dv_dxi.reshape(shape_3d), l_cache).ravel()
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
            if spec.symmetry_x or spec.symmetry_y:
                cand = _enforce_symmetry(
                    cand.reshape(shape_3d), sym_x=spec.symmetry_x, sym_y=spec.symmetry_y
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
                amg_rebuilt=amg_rebuilt,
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

    # Final physical density evaluation at final beta
    final_beta = float(beta_schedule[beta_idx])
    xi_final, _, _ = _eval_physical_density(rho, final_beta)
    xi_final_clamped = np.clip(xi_final, 0.0, 1.0)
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
    )

    return SolverOutput(
        spec=spec,
        grid=grid,
        rho=rho.reshape(shape_3d),
        xi=xi_final_clamped.reshape(shape_3d),
        passive_solid_mask=solid_mask_3d,
        passive_void_mask=void_mask_3d,
        fixed_dof_count=fixed_dof_count,
        effective_load_case_count=effective_load_count,
        metrics=metrics,
        history=history,
        warnings=warnings_list,
    )


__all__ = [
    "LANGELAAR_EPS",
    "LANGELAAR_NS",
    "LANGELAAR_P",
    "LANGELAAR_Q",
    "LANGELAAR_XI0",
    "SIMP_E_MIN",
    "LangelaarCache",
    "PreindexedBSRAssembler",
    "SolverOutput",
    "build_cone_filter",
    "build_rigid_body_modes",
    "heaviside_project",
    "hex8_element_stiffness",
    "langelaar_overhang_adjoint",
    "langelaar_overhang_forward",
    "orthotropic_constitutive_matrix",
    "solve_topology_optimization",
]
