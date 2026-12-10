"""FDM-aware 3D Topology Optimization (Track C optional sub-flow).

Uses PEP 562 lazy attribute loading so importing ``harness.topopt`` or
``harness.topopt.spec`` NEVER pulls in ``OCP``, ``build123d``, ``PIL``,
``scipy``, ``pyamg``, ``mcubes``, ``trimesh``, or ``manifold3d``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from harness.topopt.postprocess import (
        PostprocessResult,
        boolean_merge_with_interfaces,
        compute_mesh_overhang_metrics,
        extract_isosurface_mesh,
        postprocess_topopt_result,
        taubin_smooth_pinned,
    )
    from harness.topopt.preview import (
        render_bc_preview,
        render_topopt_result_preview,
        render_topopt_setup_preview,
    )
    from harness.topopt.solver import (
        PreindexedBSRAssembler,
        SolverOutput,
        build_cone_filter,
        build_rigid_body_modes,
        heaviside_project,
        hex8_element_stiffness,
        langelaar_overhang_adjoint,
        langelaar_overhang_forward,
        orthotropic_constitutive_matrix,
        solve_topology_optimization,
    )
    from harness.topopt.spec import (
        AUTO_FIT_OVERSHOOT_RATIO,
        BUILD_DIRECTIONS,
        MAX_ACTIVE_VOXELS,
        MAX_TOTAL_GRID_VOXELS,
        MIN_MEMBER_SIZE_FLOOR_MM,
        PASSIVE_SOLID_WARN_THRESHOLD,
        BoxRegion,
        BuildDirection,
        CylinderRegion,
        FixedRegion,
        LoadCase,
        MaterialElasticity,
        MeshRegion,
        NamedRegion,
        RegionSpec,
        TopOptDependencyError,
        TopOptIterationHistory,
        TopOptMetrics,
        TopOptReport,
        TopOptSpec,
        VoxelGrid,
        check_topopt_dependencies,
        compute_voxel_grid,
        estimate_solve_time_s,
        expand_load_cases_with_perturbations,
        get_material_elasticity,
        symmetry_voxel_divisor,
        validate_rigid_body_constraints,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # spec (zero heavy imports)
    "AUTO_FIT_OVERSHOOT_RATIO": ("harness.topopt.spec", "AUTO_FIT_OVERSHOOT_RATIO"),
    "BUILD_DIRECTIONS": ("harness.topopt.spec", "BUILD_DIRECTIONS"),
    "MAX_ACTIVE_VOXELS": ("harness.topopt.spec", "MAX_ACTIVE_VOXELS"),
    "MAX_TOTAL_GRID_VOXELS": ("harness.topopt.spec", "MAX_TOTAL_GRID_VOXELS"),
    "MIN_MEMBER_SIZE_FLOOR_MM": ("harness.topopt.spec", "MIN_MEMBER_SIZE_FLOOR_MM"),
    "PASSIVE_SOLID_WARN_THRESHOLD": ("harness.topopt.spec", "PASSIVE_SOLID_WARN_THRESHOLD"),
    "BoxRegion": ("harness.topopt.spec", "BoxRegion"),
    "BuildDirection": ("harness.topopt.spec", "BuildDirection"),
    "CylinderRegion": ("harness.topopt.spec", "CylinderRegion"),
    "FixedRegion": ("harness.topopt.spec", "FixedRegion"),
    "LoadCase": ("harness.topopt.spec", "LoadCase"),
    "MaterialElasticity": ("harness.topopt.spec", "MaterialElasticity"),
    "MeshRegion": ("harness.topopt.spec", "MeshRegion"),
    "NamedRegion": ("harness.topopt.spec", "NamedRegion"),
    "RegionSpec": ("harness.topopt.spec", "RegionSpec"),
    "TopOptDependencyError": ("harness.topopt.spec", "TopOptDependencyError"),
    "TopOptIterationHistory": ("harness.topopt.spec", "TopOptIterationHistory"),
    "TopOptMetrics": ("harness.topopt.spec", "TopOptMetrics"),
    "TopOptReport": ("harness.topopt.spec", "TopOptReport"),
    "TopOptSpec": ("harness.topopt.spec", "TopOptSpec"),
    "VoxelGrid": ("harness.topopt.spec", "VoxelGrid"),
    "check_topopt_dependencies": ("harness.topopt.spec", "check_topopt_dependencies"),
    "compute_voxel_grid": ("harness.topopt.spec", "compute_voxel_grid"),
    "estimate_solve_time_s": ("harness.topopt.spec", "estimate_solve_time_s"),
    "expand_load_cases_with_perturbations": (
        "harness.topopt.spec",
        "expand_load_cases_with_perturbations",
    ),
    "get_material_elasticity": ("harness.topopt.spec", "get_material_elasticity"),
    "symmetry_voxel_divisor": ("harness.topopt.spec", "symmetry_voxel_divisor"),
    "validate_rigid_body_constraints": ("harness.topopt.spec", "validate_rigid_body_constraints"),
    # preview (Pillow + NumPy)
    "render_bc_preview": ("harness.topopt.preview", "render_bc_preview"),
    "render_topopt_result_preview": ("harness.topopt.preview", "render_topopt_result_preview"),
    "render_topopt_setup_preview": ("harness.topopt.preview", "render_topopt_setup_preview"),
    # solver (NumPy + SciPy + PyAMG)
    "PreindexedBSRAssembler": ("harness.topopt.solver", "PreindexedBSRAssembler"),
    "SolverOutput": ("harness.topopt.solver", "SolverOutput"),
    "build_cone_filter": ("harness.topopt.solver", "build_cone_filter"),
    "build_rigid_body_modes": ("harness.topopt.solver", "build_rigid_body_modes"),
    "heaviside_project": ("harness.topopt.solver", "heaviside_project"),
    "hex8_element_stiffness": ("harness.topopt.solver", "hex8_element_stiffness"),
    "langelaar_overhang_adjoint": ("harness.topopt.solver", "langelaar_overhang_adjoint"),
    "langelaar_overhang_forward": ("harness.topopt.solver", "langelaar_overhang_forward"),
    "orthotropic_constitutive_matrix": ("harness.topopt.solver", "orthotropic_constitutive_matrix"),
    "solve_topology_optimization": ("harness.topopt.solver", "solve_topology_optimization"),
    # postprocess (NumPy + PyMCubes + trimesh + manifold3d)
    "PostprocessResult": ("harness.topopt.postprocess", "PostprocessResult"),
    "boolean_merge_with_interfaces": (
        "harness.topopt.postprocess",
        "boolean_merge_with_interfaces",
    ),
    "compute_mesh_overhang_metrics": (
        "harness.topopt.postprocess",
        "compute_mesh_overhang_metrics",
    ),
    "extract_isosurface_mesh": ("harness.topopt.postprocess", "extract_isosurface_mesh"),
    "postprocess_topopt_result": ("harness.topopt.postprocess", "postprocess_topopt_result"),
    "taubin_smooth_pinned": ("harness.topopt.postprocess", "taubin_smooth_pinned"),
}

__all__ = [
    "AUTO_FIT_OVERSHOOT_RATIO",
    "BUILD_DIRECTIONS",
    "MAX_ACTIVE_VOXELS",
    "MAX_TOTAL_GRID_VOXELS",
    "MIN_MEMBER_SIZE_FLOOR_MM",
    "PASSIVE_SOLID_WARN_THRESHOLD",
    "BoxRegion",
    "BuildDirection",
    "CylinderRegion",
    "FixedRegion",
    "LoadCase",
    "MaterialElasticity",
    "MeshRegion",
    "NamedRegion",
    "PostprocessResult",
    "PreindexedBSRAssembler",
    "RegionSpec",
    "SolverOutput",
    "TopOptDependencyError",
    "TopOptIterationHistory",
    "TopOptMetrics",
    "TopOptReport",
    "TopOptSpec",
    "VoxelGrid",
    "boolean_merge_with_interfaces",
    "build_cone_filter",
    "build_rigid_body_modes",
    "check_topopt_dependencies",
    "compute_mesh_overhang_metrics",
    "compute_voxel_grid",
    "estimate_solve_time_s",
    "expand_load_cases_with_perturbations",
    "extract_isosurface_mesh",
    "get_material_elasticity",
    "heaviside_project",
    "hex8_element_stiffness",
    "langelaar_overhang_adjoint",
    "langelaar_overhang_forward",
    "orthotropic_constitutive_matrix",
    "postprocess_topopt_result",
    "render_bc_preview",
    "render_topopt_result_preview",
    "render_topopt_setup_preview",
    "solve_topology_optimization",
    "symmetry_voxel_divisor",
    "taubin_smooth_pinned",
    "validate_rigid_body_constraints",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
