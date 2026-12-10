"""Comprehensive tests for Track C FDM-aware 3D Topology Optimization and mesh hybrid export."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import manifold3d
import numpy as np
import pytest
from pydantic import ValidationError

from harness.cad_sandbox import (
    is_allowed_cad_module,
    run_cad_subprocess,
    validate_cad_script_ast,
)
from harness.config import IterationFiles, ProjectFiles, resolve_repo_root
from harness.contracts import LedgerEntry, MaterialId
from harness.io_atomic import validate_png_bytes
from harness.mcp.tools_topopt import register_topopt_tools, tool_run_topology_optimization
from harness.mcp_server import create_mcp_server
from harness.mesh.export import manifold_to_trimesh
from harness.mesh.glb import read_glb_extras
from harness.mesh.io import load_mesh_file
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import create_project, load_project_state, lock_iteration
from harness.topopt.postprocess import (
    boolean_merge_with_interfaces,
    postprocess_topopt_result,
)
from harness.topopt.preview import render_bc_preview
from harness.topopt.solver import (
    PreindexedBSRAssembler,
    hex8_element_stiffness,
    langelaar_overhang_adjoint,
    langelaar_overhang_forward,
    orthotropic_constitutive_matrix,
    solve_topology_optimization,
)
from harness.topopt.spec import (
    TopOptDependencyError,
    TopOptSpec,
    check_topopt_dependencies,
    compute_voxel_grid,
    expand_load_cases_with_perturbations,
    get_material_elasticity,
)
from harness.validators.geometry_qa import run_geometry_qa
from harness.validators.instruction_qa import EXPECTED_SKILLS


def _cantilever_spec_dict(
    *,
    material_id: str = "pla_basic",
    domain_mm: tuple[float, float, float] = (32.0, 20.0, 16.0),
    voxel_size_mm: float = 2.0,
    volume_fraction: float = 0.40,
    max_iterations: int = 24,
    beta_schedule: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0),
    overhang_filter: bool = True,
    inject_secondary_perturbations: bool = True,
    include_passive: bool = True,
) -> dict[str, Any]:
    """Build a compact cantilever bracket spec (~16x10x8 grid) for fast real solves."""
    lx, ly, lz = domain_mm
    spec: dict[str, Any] = {
        "domain_mm": list(domain_mm),
        "origin_mm": [0.0, 0.0, 0.0],
        "voxel_size_mm": voxel_size_mm,
        "material_id": material_id,
        "min_member_size_mm": 2.4,
        "volume_fraction": volume_fraction,
        "overhang_filter": overhang_filter,
        "build_direction": "+Z",
        "fixed_regions": [
            {
                "name": "wall_mount",
                "region": {
                    "kind": "box",
                    "min_mm": [0.0, 0.0, 0.0],
                    "max_mm": [0.0, ly, lz],
                },
                "axes": [True, True, True],
            }
        ],
        "load_cases": [
            {
                "name": "tip_down",
                "region": {
                    "kind": "box",
                    "min_mm": [lx - voxel_size_mm, 0.25 * ly, 0.0],
                    "max_mm": [lx, 0.75 * ly, 2.0 * voxel_size_mm],
                },
                "force_n": [0.0, 0.0, -50.0],
                "weight": 1.0,
            }
        ],
        "inject_secondary_perturbations": inject_secondary_perturbations,
        "perturbation_ratio": 0.15,
        "max_iterations": max_iterations,
        "beta_schedule": list(beta_schedule),
        "amg_rebuild_interval": 4,
    }
    if include_passive:
        spec["passive_solid"] = [
            {
                "name": "mount_flange",
                "region": {
                    "kind": "box",
                    "min_mm": [0.0, 0.0, 0.0],
                    "max_mm": [voxel_size_mm * 1.2, ly, lz],
                },
            }
        ]
        spec["passive_void"] = [
            {
                "name": "top_clearance",
                "region": {
                    "kind": "box",
                    "min_mm": [0.65 * lx, 0.0, 0.75 * lz],
                    "max_mm": [lx, ly, lz],
                },
            }
        ]
    return spec


# ---------------------------------------------------------------------------
# 1. TopOptSpec validation, 6-DOF RBM rank, perturbations, calibration, deps
# ---------------------------------------------------------------------------
class TestTopOptSpecValidation:
    """Validate TopOptSpec constraints, 6-DOF RBM rank, calibration, and diagnostics."""

    def test_valid_cantilever_and_material_calibration_lookup(self) -> None:
        pla_spec = TopOptSpec.model_validate(_cantilever_spec_dict(material_id="pla_basic"))
        pla_el = get_material_elasticity(pla_spec.material_id)
        pla_grid = compute_voxel_grid(pla_spec)
        assert pla_el.overhang_safe_deg == pytest.approx(45.0)
        assert pla_el.ez_over_exy == pytest.approx(0.75)
        assert pla_el.min_wall_target_mm == pytest.approx(1.2)
        assert pla_grid.dz_mm / pla_grid.dx_mm == pytest.approx(1.0, abs=1e-6)

        cf_spec = TopOptSpec.model_validate(_cantilever_spec_dict(material_id="PETG-CF"))
        assert cf_spec.material_id is MaterialId.PETG_CF
        cf_el = get_material_elasticity(cf_spec.material_id)
        cf_grid = compute_voxel_grid(cf_spec)
        assert cf_el.overhang_safe_deg == pytest.approx(40.0)
        assert cf_el.ez_over_exy == pytest.approx(0.40)
        assert cf_el.min_wall_target_mm == pytest.approx(1.6)
        expected_aspect = 1.0 / math.tan(math.radians(40.0))
        assert cf_grid.dz_mm / cf_grid.dx_mm == pytest.approx(expected_aspect, rel=1e-6)
        assert cf_grid.aspect_ratio_build_over_trans == pytest.approx(1.1917536, abs=1e-5)

    def test_rigid_body_constraint_rank_rejects_underconstrained_modes(self) -> None:
        base = _cantilever_spec_dict()

        # Case 1: Single fixed point -> 3 free rotations (Rx, Ry, Rz)
        single_pt = dict(base)
        single_pt["fixed_regions"] = [
            {
                "name": "single_pt",
                "region": {"kind": "box", "min_mm": [0.0, 10.0, 8.0], "max_mm": [0.0, 10.0, 8.0]},
                "axes": [True, True, True],
            }
        ]
        with pytest.raises(ValidationError, match=r"rank is 3/6.*rotation_x"):
            TopOptSpec.model_validate(single_pt)

        # Case 2: Fixed line along X -> free rotation_x around the line
        line_x = dict(base)
        line_x["fixed_regions"] = [
            {
                "name": "hinge_line",
                "region": {"kind": "box", "min_mm": [0.0, 10.0, 8.0], "max_mm": [20.0, 10.0, 8.0]},
                "axes": [True, True, True],
            }
        ]
        with pytest.raises(ValidationError, match=r"rank is 5/6.*rotation_x"):
            TopOptSpec.model_validate(line_x)

        # Case 3: Bottom face with only Z fixed -> free translation_x/y and rotation_z
        z_only = dict(base)
        z_only["fixed_regions"] = [
            {
                "name": "bed_roller",
                "region": {"kind": "box", "min_mm": [0.0, 0.0, 0.0], "max_mm": [32.0, 20.0, 0.0]},
                "axes": [False, False, True],
            }
        ]
        with pytest.raises(ValidationError, match=r"rank is 3/6.*translation_x"):
            TopOptSpec.model_validate(z_only)

        # Case 4: Fixed region outside design domain
        outside = dict(base)
        outside["fixed_regions"] = [
            {
                "name": "off_domain",
                "region": {"kind": "box", "min_mm": [50.0, 0.0, 0.0], "max_mm": [60.0, 20.0, 16.0]},
                "axes": [True, True, True],
            }
        ]
        with pytest.raises(ValidationError, match="does not intersect design domain"):
            TopOptSpec.model_validate(outside)

        # Case 5: Statically determinate pin (line along Y) + roller (Z fixed at far end) -> rank 6
        pin_roller = dict(base)
        pin_roller["fixed_regions"] = [
            {
                "name": "left_pin",
                "region": {"kind": "box", "min_mm": [0.0, 0.0, 0.0], "max_mm": [0.0, 20.0, 0.0]},
                "axes": [True, True, True],
            },
            {
                "name": "right_roller",
                "region": {"kind": "box", "min_mm": [32.0, 0.0, 0.0], "max_mm": [32.0, 20.0, 0.0]},
                "axes": [False, False, True],
            },
        ]
        assert TopOptSpec.model_validate(pin_roller) is not None

        # Case 6: CylinderRegion fixed bolt boss -> rank 6 OK!
        cyl_fixed = dict(base)
        cyl_fixed["fixed_regions"] = [
            {
                "name": "bolt_boss",
                "region": {
                    "kind": "cylinder",
                    "center_mm": [4.0, 10.0, 8.0],
                    "axis": "z",
                    "radius_mm": 4.0,
                    "height_mm": 12.0,
                },
                "axes": [True, True, True],
            }
        ]
        assert TopOptSpec.model_validate(cyl_fixed) is not None

    def test_volume_fraction_member_size_and_voxel_caps(self) -> None:
        for bad_vf in (0.19, 0.05, 0.61, 0.85):
            with pytest.raises(ValidationError):
                TopOptSpec.model_validate(_cantilever_spec_dict(volume_fraction=bad_vf))

        spec_lo = TopOptSpec.model_validate(_cantilever_spec_dict(volume_fraction=0.20))
        spec_hi = TopOptSpec.model_validate(_cantilever_spec_dict(volume_fraction=0.60))
        assert spec_lo.volume_fraction == 0.20
        assert spec_hi.volume_fraction == 0.60

        bad_rib = _cantilever_spec_dict()
        bad_rib["min_member_size_mm"] = 1.5
        with pytest.raises(ValidationError):
            TopOptSpec.model_validate(bad_rib)

        bad_domain = _cantilever_spec_dict(domain_mm=(260.0, 20.0, 16.0))
        with pytest.raises(ValidationError, match="build volume"):
            TopOptSpec.model_validate(bad_domain)

        too_many_voxels = _cantilever_spec_dict(domain_mm=(100.0, 100.0, 100.0), voxel_size_mm=1.0)
        with pytest.raises(ValidationError, match="exceeds max_voxels"):
            TopOptSpec.model_validate(too_many_voxels)

    def test_perturbation_auto_injection_math(self) -> None:
        spec = TopOptSpec.model_validate(
            _cantilever_spec_dict(inject_secondary_perturbations=True)
        )
        expanded = expand_load_cases_with_perturbations(spec)
        assert len(expanded) == 5
        primary = expanded[0]
        assert primary.is_perturbation is False
        perts = expanded[1:]
        assert all(p.is_perturbation for p in perts)

        f0 = np.array(primary.force_n, dtype=np.float64)
        f0_norm = float(np.linalg.norm(f0))
        for p in perts:
            delta = np.array(p.force_n, dtype=np.float64) - f0
            assert float(np.dot(delta, f0)) == pytest.approx(0.0, abs=1e-9)
            assert float(np.linalg.norm(delta)) == pytest.approx(0.15 * f0_norm, rel=1e-6)

        # Symmetric pairs cancel back to primary force
        assert np.allclose(
            0.5 * (np.array(perts[0].force_n) + np.array(perts[1].force_n)), f0
        )
        assert np.allclose(
            0.5 * (np.array(perts[2].force_n) + np.array(perts[3].force_n)), f0
        )

        spec_no_pert = TopOptSpec.model_validate(
            _cantilever_spec_dict(inject_secondary_perturbations=False)
        )
        assert len(expand_load_cases_with_perturbations(spec_no_pert)) == 1

    def test_missing_dependency_diagnostic(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_find_spec = importlib.util.find_spec

        def _fake_find_spec(name: str, package: str | None = None) -> Any:
            if name in {"pyamg", "mcubes"}:
                return None
            return real_find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
        with pytest.raises(TopOptDependencyError) as exc_info:
            check_topopt_dependencies(("pyamg", "mcubes"))
        assert isinstance(exc_info.value, ImportError)
        assert "uv sync --extra topopt" in str(exc_info.value)
        assert exc_info.value.missing == ("pyamg", "mcubes")


# ---------------------------------------------------------------------------
# 2. Langelaar Adjoint Finite-Difference & FEM Matrix Verification
# ---------------------------------------------------------------------------
class TestSolverMathematics:
    """Verify exact Langelaar adjoint, orthotropic H8 Ke, and pre-indexed BSR assembly."""

    @pytest.mark.parametrize("build_direction", ["+Z", "-Z", "+X", "-Y"])
    def test_langelaar_adjoint_finite_difference(self, build_direction: Any) -> None:
        rng = np.random.default_rng(42)
        shape = (5, 4, 6)
        xi_hat = rng.uniform(0.05, 0.95, size=shape)
        # Inject critical edge values: exact 0.0, 1e-12, 1e-9, and 1.0
        xi_hat[0, 0, 0] = 0.0
        xi_hat[1, 1, 1] = 1e-12
        xi_hat[2, 1, 2] = 1e-9
        xi_hat[3, 2, 0] = 1.0
        xi_hat[3, 2, 1] = 1.0

        void_mask = np.zeros(shape, dtype=bool)
        void_mask[4, 3, 2] = True
        xi_hat[void_mask] = 0.0

        weights = rng.normal(size=shape)
        xi, cache = langelaar_overhang_forward(
            xi_hat, build_direction=build_direction, void_mask=void_mask
        )
        assert float(xi[4, 3, 2]) == 0.0
        grad_analytic = langelaar_overhang_adjoint(weights, cache)

        # Central finite-difference verification across 24 varied entries including edges
        eps_fd = 1e-6
        test_coords = [
            (0, 0, 1),
            (1, 1, 2),
            (2, 1, 3),
            (3, 2, 0),
            (3, 2, 1),
            (2, 2, 4),
            (1, 3, 5),
            (4, 2, 3),
            (0, 2, 2),
            (3, 1, 4),
        ]
        max_rel_err = 0.0
        for coord in test_coords:
            if void_mask[coord]:
                continue
            plus = xi_hat.copy()
            minus = xi_hat.copy()
            plus[coord] = xi_hat[coord] + eps_fd
            minus[coord] = max(0.0, xi_hat[coord] - eps_fd)
            step = plus[coord] - minus[coord]
            f_plus = float(
                np.sum(
                    weights
                    * langelaar_overhang_forward(
                        plus, build_direction=build_direction, void_mask=void_mask
                    )[0]
                )
            )
            f_minus = float(
                np.sum(
                    weights
                    * langelaar_overhang_forward(
                        minus, build_direction=build_direction, void_mask=void_mask
                    )[0]
                )
            )
            fd_val = (f_plus - f_minus) / step
            an_val = float(grad_analytic[coord])
            rel_err = abs(an_val - fd_val) / max(1.0, abs(an_val), abs(fd_val))
            max_rel_err = max(max_rel_err, rel_err)

        assert max_rel_err < 1e-6

    def test_langelaar_solid_column_stability_and_overhang_collapse(self) -> None:
        # 30-layer solid column saturates cleanly without overshoot divergence
        col = np.ones((3, 3, 30), dtype=np.float64)
        xi_col, _ = langelaar_overhang_forward(col)
        assert float(xi_col[1, 1, -1]) == pytest.approx(1.00449, abs=0.01)

        # Unsupported floating ceiling collapses cleanly to ~0
        floating = np.zeros((5, 5, 4), dtype=np.float64)
        floating[2, 2, 2] = 1.0
        floating[2, 2, 3] = 1.0
        xi_fl, _ = langelaar_overhang_forward(floating)
        assert float(xi_fl[2, 2, 2]) < 0.02
        assert float(xi_fl[2, 2, 3]) < 0.02

    def test_orthotropic_h8_stiffness_and_preindexed_bsr_accuracy(self) -> None:
        cf_el = get_material_elasticity(MaterialId.PETG_CF)
        c_z = orthotropic_constitutive_matrix(cf_el, build_direction="+Z")
        c_x = orthotropic_constitutive_matrix(cf_el, build_direction="+X")
        assert c_z[0, 0] > c_z[2, 2]  # Stronger XY than Z interlayer
        assert c_x[2, 2] > c_x[0, 0]  # Build along X swaps weak axis to X

        dz_cf = 2.0 / math.tan(math.radians(40.0))
        ke = hex8_element_stiffness(2.0, 2.0, dz_cf, c_z)
        eigs = np.linalg.eigvalsh(ke)
        assert np.all(np.abs(eigs[:6]) < 1e-9 * eigs[-1])
        assert float(eigs[6]) > 0.0

        # Compare PreindexedBSRAssembler against direct dense reference assembly
        spec = TopOptSpec.model_validate(
            _cantilever_spec_dict(domain_mm=(6.0, 4.0, 4.0), voxel_size_mm=2.0)
        )
        grid = compute_voxel_grid(spec)
        fixed_mask = np.zeros((grid.node_count, 3), dtype=bool)
        fixed_mask[: (grid.ny + 1) * (grid.nz + 1), :] = True
        asm = PreindexedBSRAssembler(grid, ke, fixed_mask)
        rng = np.random.default_rng(7)
        e_scale = rng.uniform(0.05, 1.0, size=grid.active_voxels)
        k_bsr = asm.assemble(e_scale).toarray()

        k_ref = np.zeros((grid.dof_count, grid.dof_count), dtype=np.float64)
        for e in range(grid.active_voxels):
            dofs = asm.elem_dofs[e]
            k_ref[np.ix_(dofs, dofs)] += e_scale[e] * ke
        fixed_flat = fixed_mask.ravel()
        k_ref[fixed_flat, :] = 0.0
        k_ref[:, fixed_flat] = 0.0
        diag_pen = float(np.mean(np.diag(ke)))
        k_ref[fixed_flat, fixed_flat] = diag_pen
        assert np.allclose(k_bsr, k_ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Fast BC Preview + Real SIMP/Langelaar/mcubes/Taubin/manifold3d + Tier 1 QA
# ---------------------------------------------------------------------------
class TestEndToEndTopOptAndGeometryQA:
    """Run real compact PLA (45 deg) & PETG-CF (40 deg) solves and verify via Tier 1 QA."""

    def test_bc_preview_renders_fast_valid_png(self, tmp_path: Path) -> None:
        spec = TopOptSpec.model_validate(_cantilever_spec_dict(material_id="petg_cf"))
        grid = compute_voxel_grid(spec)
        out_png = tmp_path / "bc_preview.png"
        t0 = time.perf_counter()
        render_bc_preview(spec, grid, out_png)
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0
        assert out_png.is_file()
        w, h = validate_png_bytes(out_png.read_bytes())
        assert (w, h) == (1600, 1000)

    @pytest.mark.parametrize(
        ("material_id", "expected_safe_deg"),
        [("pla_basic", 45.0), ("petg_cf", 40.0)],
    )
    def test_real_simp_langelaar_solve_postprocess_and_tier1_qa(
        self,
        tmp_path: Path,
        material_id: str,
        expected_safe_deg: float,
    ) -> None:
        pytest.importorskip("pyamg")
        pytest.importorskip("mcubes")
        spec_dict = _cantilever_spec_dict(
            material_id=material_id,
            domain_mm=(32.0, 20.0, 16.0),
            voxel_size_mm=2.0,
            volume_fraction=0.42,
            max_iterations=22,
            beta_schedule=(1.0, 2.0, 4.0, 8.0, 16.0),
            overhang_filter=True,
            inject_secondary_perturbations=True,
            include_passive=True,
        )
        spec = TopOptSpec.model_validate(spec_dict)
        solver_out = solve_topology_optimization(spec)

        assert solver_out.grid.overhang_safe_deg == pytest.approx(expected_safe_deg)
        assert solver_out.metrics.iterations_completed >= 5
        assert solver_out.metrics.amg_rebuilds < solver_out.metrics.iterations_completed
        assert solver_out.metrics.max_cg_rel_residual < 1e-3
        assert solver_out.metrics.achieved_volume_fraction == pytest.approx(0.42, abs=0.05)

        out_dir = tmp_path / f"solve_{material_id}"
        post = postprocess_topopt_result(
            solver_out.xi,
            spec,
            solver_out.grid,
            out_dir,
            seat_on_bed=True,
            export_iteration_artifacts=True,
            non_design_step_bytes=b"ISO-10303-21;\nEND-ISO-10303-21;\n",
        )
        assert post.organic_stl_path.is_file()
        assert post.is_watertight is True
        assert post.is_manifold is True
        assert post.z_min_mm == pytest.approx(0.0, abs=1e-3)
        assert post.triangle_count > 100

        assert post.mesh_export is not None
        me = post.mesh_export
        assert me.stl_path.is_file()
        assert me.threemf_path.is_file()
        assert me.glb_path.is_file()
        assert me.step_path is None
        assert me.step_sha256 is None
        assert me.non_design_step_path is not None and me.non_design_step_path.is_file()

        # Verify GLB contract (Y-up meters, brep_faces=[]) and Bambu 3MF metadata
        extras = read_glb_extras(me.glb_path)
        assert extras.harness_up_axis == "Y"
        assert extras.harness_units == "m"
        assert extras.brep_faces == []
        assert extras.source_format == "topopt_mesh"
        with zipfile.ZipFile(me.threemf_path, "r") as zf:
            names = set(zf.namelist())
            assert "Metadata/model_settings.config" in names
            assert "Metadata/project_settings.config" in names
        assert load_mesh_file(me.threemf_path).is_watertight

        # Verify real Tier 1 Geometry QA on exported 3MF (no STEP required)
        qa = run_geometry_qa(me.threemf_path, step_path=None, material=material_id)
        assert qa.brep_valid is None
        assert qa.is_watertight is True
        assert qa.is_manifold is True
        assert qa.z_min_mm == pytest.approx(0.0, abs=1e-3)
        assert qa.overhangs is not None
        assert qa.overhangs.safe_angle_deg == pytest.approx(expected_safe_deg)
        # Langelaar overhang filter prevents severe unsupported flat ceilings
        assert qa.overhangs.high_risk_triangle_ratio < 0.05

    def test_boolean_merge_with_interfaces_trims_subzero_and_cuts_hole(self) -> None:
        base_box = manifold3d.Manifold.cube((20.0, 20.0, 12.0), center=False)
        # Protruding mounting boss dipping -2 mm below Z = 0
        boss = manifold3d.Manifold.cube((8.0, 8.0, 10.0), center=False).translate((6.0, 6.0, -2.0))
        # Through-bolt hole cutter
        hole = manifold3d.Manifold.cylinder(height=20.0, radius_low=2.0, circular_segments=24)
        hole = hole.translate((10.0, 10.0, -4.0))

        merged = boolean_merge_with_interfaces(
            base_box,
            keep_in_meshes=[boss],
            keep_out_meshes=[hole],
            seat_on_bed=True,
            trim_sub_zero=True,
        )
        assert merged.status() == manifold3d.Error.NoError
        bb = merged.bounding_box()
        assert bb[2] == pytest.approx(0.0, abs=1e-4)  # Sub-zero trimmed cleanly at Z = 0
        assert bb[5] == pytest.approx(12.0, abs=1e-4)
        # Volume equals base_box (4800) minus cylinder (pi * 4 * 12 ≈ 150.8)
        assert float(merged.volume()) == pytest.approx(4800.0 - math.pi * 4.0 * 12.0, rel=0.03)
        tm = manifold_to_trimesh(merged)
        assert tm.is_watertight


# ---------------------------------------------------------------------------
# 4. Hybrid cad_subprocess_worker (Manifold & Trimesh without STEP + Track A)
# ---------------------------------------------------------------------------
class TestHybridCadSubprocessWorker:
    """Verify sandbox allowlist and hybrid mesh/manifold return paths without model.step."""

    def test_sandbox_allows_harness_mesh(self) -> None:
        assert is_allowed_cad_module("harness.mesh") is True
        assert is_allowed_cad_module("harness.mesh.export") is True
        code = (
            "import manifold3d\n"
            "from harness import mesh\n"
            "from harness.mesh.export import export_mesh_iteration_artifacts\n"
            "def build_part():\n"
            "    return manifold3d.Manifold.cube((20, 20, 10))\n"
        )
        assert validate_cad_script_ast(code) is None

    def test_worker_exports_manifold_and_trimesh_without_step(self, tmp_path: Path) -> None:
        proj_dir = tmp_path / "projects" / "2026-12-09-hybrid"
        v1_dir = proj_dir / "iterations" / "v001"
        v2_dir = proj_dir / "iterations" / "v002"
        v3_dir = proj_dir / "iterations" / "v003"
        for d in (v1_dir, v2_dir, v3_dir):
            d.mkdir(parents=True)

        # 1. Return manifold3d.Manifold directly from build_part()
        mf_script = v1_dir / IterationFiles.MODEL_PY
        mf_script.write_text(
            "import manifold3d\n"
            "def build_part(material='pla_basic'):\n"
            "    return manifold3d.Manifold.cube((24.0, 18.0, 10.0)).translate((0, 0, 5.0))\n",
            encoding="utf-8",
        )
        res_mf = run_cad_subprocess(
            repo_root=tmp_path,
            proj_dir=proj_dir,
            iter_dir=v1_dir,
            model_py=mf_script,
            material="pla_basic",
            timeout_s=60,
        )
        assert res_mf.ok is True, res_mf.stderr
        assert not (v1_dir / IterationFiles.MODEL_STEP).exists()
        assert (v1_dir / IterationFiles.MODEL_STL).is_file()
        assert (v1_dir / IterationFiles.MODEL_3MF).is_file()
        assert (v1_dir / IterationFiles.PREVIEW_GLB).is_file()
        assert res_mf.runner_meta["step_sha256"] is None
        assert res_mf.runner_meta["is_manifold"] is True
        assert read_glb_extras(v1_dir / IterationFiles.PREVIEW_GLB).source_min_cad_mm[
            2
        ] == pytest.approx(0.0, abs=1e-4)

        # 2. Return trimesh.Trimesh directly from build_part()
        tm_script = v2_dir / IterationFiles.MODEL_PY
        tm_script.write_text(
            "import trimesh\n"
            "def build_part():\n"
            "    return trimesh.creation.box(extents=(20.0, 16.0, 12.0))\n",
            encoding="utf-8",
        )
        res_tm = run_cad_subprocess(
            repo_root=tmp_path,
            proj_dir=proj_dir,
            iter_dir=v2_dir,
            model_py=tm_script,
            material="petg_cf",
            timeout_s=60,
        )
        assert res_tm.ok is True, res_tm.stderr
        assert not (v2_dir / IterationFiles.MODEL_STEP).exists()
        assert (v2_dir / IterationFiles.MODEL_3MF).is_file()
        assert (v2_dir / IterationFiles.PREVIEW_GLB).is_file()
        assert res_tm.runner_meta["step_sha256"] is None

        # 3. Pre-written mesh script (model.stl + model.3mf + preview.glb without model.step)
        pre_script = v3_dir / IterationFiles.MODEL_PY
        pre_script.write_text(
            "from pathlib import Path\n"
            "import trimesh\n"
            "from harness.mesh.export import export_mesh_iteration_artifacts\n"
            "export_mesh_iteration_artifacts(trimesh.creation.box((14, 14, 8)), Path('.'))\n",
            encoding="utf-8",
        )
        res_pre = run_cad_subprocess(
            repo_root=tmp_path,
            proj_dir=proj_dir,
            iter_dir=v3_dir,
            model_py=pre_script,
            material="pla_basic",
            timeout_s=60,
        )
        assert res_pre.ok is True, res_pre.stderr
        assert (v3_dir / IterationFiles.MODEL_STL).is_file()
        assert (v3_dir / IterationFiles.MODEL_3MF).is_file()
        assert (v3_dir / IterationFiles.PREVIEW_GLB).is_file()

    def test_worker_preserves_track_a_brep_step_export(self, tmp_path: Path) -> None:
        proj_dir = tmp_path / "projects" / "2026-12-09-track-a"
        v1_dir = proj_dir / "iterations" / "v001"
        v1_dir.mkdir(parents=True)

        brep_script = v1_dir / IterationFiles.MODEL_PY
        brep_script.write_text(
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Box(20.0, 20.0, 10.0)\n",
            encoding="utf-8",
        )
        res = run_cad_subprocess(
            repo_root=tmp_path,
            proj_dir=proj_dir,
            iter_dir=v1_dir,
            model_py=brep_script,
            material="pla_basic",
            timeout_s=90,
        )
        assert res.ok is True, res.stderr
        assert (v1_dir / IterationFiles.MODEL_STEP).is_file()
        assert (v1_dir / IterationFiles.MODEL_3MF).is_file()
        assert (v1_dir / IterationFiles.PREVIEW_GLB).is_file()
        assert isinstance(res.runner_meta.get("step_sha256"), str)
        assert len(res.runner_meta["step_sha256"]) == 64


# ---------------------------------------------------------------------------
# 5. MCP tool_run_topology_optimization (preview, solve, LOCKED, ledger)
# ---------------------------------------------------------------------------
class TestMcpTopologyOptimizationTool:
    """Exercise tool_run_topology_optimization directly with fail-closed lock & ledger checks."""

    def test_preview_solve_locked_rejection_and_ledger(self, tmp_path: Path) -> None:
        pytest.importorskip("pyamg")
        pytest.importorskip("mcubes")
        proj_dir = create_project(
            slug="bracket-topopt",
            goal="Cantilever shelf bracket",
            repo_root=tmp_path,
            date_str="2026-12-09",
        )
        html_file = tmp_path / "studio" / "dist" / "index.html"
        html_file.parent.mkdir(parents=True)
        html_file.write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")

        with create_mcp_server(
            repo_root=tmp_path,
            adapter=MockP2SAdapter(),
            studio_html_path=html_file,
        ) as server:
            register_topopt_tools(server)

            # 1. Bad spec fails strictly BEFORE allocating any iteration (zero orphans!)
            bad_spec = _cantilever_spec_dict(volume_fraction=0.05)
            bad_res = tool_run_topology_optimization(
                server, project_id=proj_dir.name, spec=bad_spec, mode="preview"
            )
            assert bad_res.isError is True
            assert bad_res.structuredContent is not None
            assert bad_res.structuredContent["error"] == "invalid_topopt_spec"
            assert load_project_state(proj_dir).iterations == []

            # 2. mode="preview" allocates v001, writes spec + bc_preview.png + mirror + report
            good_spec = _cantilever_spec_dict(
                material_id="pla_basic",
                domain_mm=(24.0, 14.0, 12.0),
                voxel_size_mm=2.0,
                volume_fraction=0.40,
                max_iterations=14,
                beta_schedule=(1.0, 2.0, 4.0, 8.0),
            )
            prev_res = tool_run_topology_optimization(
                server, project_id=proj_dir.name, spec=good_spec, mode="preview"
            )
            assert prev_res.isError is False, prev_res.structuredContent
            psc = prev_res.structuredContent
            assert psc is not None
            assert psc["ok"] is True
            assert psc["iteration"] == "v001"
            assert psc["mode"] == "preview"
            v1_dir = proj_dir / "iterations" / "v001"
            assert (v1_dir / "topopt_spec.json").is_file()
            assert (v1_dir / "bc_preview.png").is_file()
            assert (v1_dir / "renders" / "bc_preview.png").is_file()
            assert (v1_dir / "topopt_report.json").is_file()

            # 2b. mode="solve" without preview_approved=True fails closed mechanically
            unapproved_res = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=good_spec,
                mode="solve",
                iteration="v001",
            )
            assert unapproved_res.isError is True
            assert unapproved_res.structuredContent is not None
            assert unapproved_res.structuredContent["error"] == "preview_approval_required"
            assert not (v1_dir / "density_field.npz").exists()

            # 3. mode="solve" in unlocked v001 with preview_approved=True & full artifacts
            solve_res = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=good_spec,
                mode="solve",
                preview_approved=True,
                iteration="v001",
                export_iteration_artifacts=True,
                timeout_s=120,
            )
            assert solve_res.isError is False, solve_res.structuredContent
            ssc = solve_res.structuredContent
            assert ssc is not None
            assert ssc["ok"] is True
            assert ssc["mode"] == "solve"
            assert ssc["metrics"]["is_watertight"] is True
            assert ssc["metrics"]["is_manifold"] is True
            assert ssc["metrics"]["z_min_mm"] == pytest.approx(0.0, abs=1e-3)
            assert (v1_dir / "density_field.npz").is_file()
            assert (v1_dir / "topopt_organic.stl").is_file()
            assert (v1_dir / IterationFiles.MODEL_STL).is_file()
            assert (v1_dir / IterationFiles.MODEL_3MF).is_file()
            assert (v1_dir / IterationFiles.PREVIEW_GLB).is_file()

            # Check density_field.npz payload
            with np.load(v1_dir / "density_field.npz") as npz:
                assert "rho" in npz.files and "xi" in npz.files
                assert tuple(npz["xi"].shape) == (12, 7, 6)

            # Check ledger.jsonl has both topopt_previewed and topopt_solved
            ledger_lines = [
                LedgerEntry.model_validate_json(line)
                for line in (proj_dir / ProjectFiles.LEDGER)
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            event_types = [entry.event_type for entry in ledger_lines]
            assert "topopt_previewed" in event_types
            assert "topopt_solved" in event_types

            # Check payload stays compact (< 100 KB, well under 950 KB MCP cap)
            assert len(json.dumps(ssc).encode("utf-8")) < 100_000

            # 4. LOCKED iteration is strictly rejected fail-closed!
            lock_iteration(proj_dir, "v001", reason="approved baseline")
            orig_report_bytes = (v1_dir / "topopt_report.json").read_bytes()
            locked_res = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=good_spec,
                mode="preview",
                iteration="v001",
            )
            assert locked_res.isError is True
            assert locked_res.structuredContent is not None
            assert locked_res.structuredContent["error"] == "iteration_locked"
            assert (v1_dir / "topopt_report.json").read_bytes() == orig_report_bytes

            # 5. Missing optional dependencies fail cleanly BEFORE allocating new iteration
            real_find_spec = importlib.util.find_spec

            def _missing_topopt(name: str, package: str | None = None) -> Any:
                if name in {"pyamg", "mcubes"}:
                    return None
                return real_find_spec(name, package)

            mp = pytest.MonkeyPatch()
            try:
                mp.setattr(importlib.util, "find_spec", _missing_topopt)
                dep_res = tool_run_topology_optimization(
                    server,
                    project_id=proj_dir.name,
                    spec=good_spec,
                    mode="solve",
                    preview_approved=True,
                )
            finally:
                mp.undo()
            assert dep_res.isError is True
            assert dep_res.structuredContent is not None
            assert dep_res.structuredContent["error"] == "topopt_dependency_missing"
            assert "uv sync --extra topopt" in dep_res.structuredContent["message"]
            # Still only v001 exists (no orphaned v002 created!)
            assert [ref.version for ref in load_project_state(proj_dir).iterations] == ["v001"]


# ---------------------------------------------------------------------------
# 6. Cold-Import Hygiene & Skill / Instruction QA Registration
# ---------------------------------------------------------------------------
class TestColdImportsAndSkillContract:
    """Verify zero cold-import leakage and valid topology-optimization skill registration."""

    @pytest.mark.parametrize(
        ("module_name", "forbidden"),
        [
            (
                "harness.topopt.spec",
                (
                    "OCP",
                    "build123d",
                    "PIL",
                    "pyamg",
                    "mcubes",
                    "scipy",
                    "numpy",
                    "trimesh",
                    "manifold3d",
                ),
            ),
            (
                "harness.topopt",
                (
                    "OCP",
                    "build123d",
                    "PIL",
                    "pyamg",
                    "mcubes",
                    "scipy",
                    "numpy",
                    "trimesh",
                    "manifold3d",
                ),
            ),
            (
                "harness.mesh",
                ("OCP", "build123d", "PIL", "pyamg", "mcubes", "scipy"),
            ),
            (
                "harness.mcp.tools_topopt",
                ("OCP", "build123d", "pyamg", "mcubes"),
            ),
        ],
    )
    def test_zero_cold_import_leakage(
        self,
        module_name: str,
        forbidden: tuple[str, ...],
    ) -> None:
        script = (
            "import json, sys\n"
            f"import {module_name}\n"
            f"forbidden = {forbidden!r}\n"
            "leaked = sorted({\n"
            "    f for f in forbidden\n"
            "    if any(m == f or m.startswith(f + '.') for m in sys.modules)\n"
            "})\n"
            "print(json.dumps(leaked))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        leaked = json.loads(proc.stdout.strip())
        assert leaked == [], f"{module_name} leaked heavy modules on cold import: {leaked}"

    def test_skill_file_and_expected_skills_registration(self) -> None:
        assert "topology-optimization" in EXPECTED_SKILLS
        repo_root = resolve_repo_root()
        skill_dir = repo_root / ".agents" / "skills" / "topology-optimization"
        skill_md = skill_dir / "SKILL.md"
        assert skill_md.is_file()
        text = skill_md.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) < 300
        assert "name: topology-optimization" in text
        assert not (skill_dir / "references").exists()
        assert "When TopOpt Fits" in text
        assert "preview_approved" in text
        assert "Done when" in text


# ---------------------------------------------------------------------------
# 6. Audit Hardening Regressions (Negative-Z Origin, Build Pinning, Discrete RBM, 256mm Snap)
# ---------------------------------------------------------------------------
class TestTopOptAuditRegressions:
    """Regression coverage for TopOpt negative-Z truncation, build pinning, RBM, & boundary snap."""

    def test_negative_z_origin_preserves_full_height_and_build_direction_pinning(
        self, tmp_path: Path
    ) -> None:
        """HIGH #4: origin_mm[2] < 0 must NOT chop Z < 0; taubin pins spec.build_direction face."""
        pytest.importorskip("mcubes")
        from harness.topopt.postprocess import extract_isosurface_mesh, taubin_smooth_pinned

        spec_dict = _cantilever_spec_dict(
            domain_mm=(16.0, 12.0, 16.0),
            voxel_size_mm=2.0,
            include_passive=False,
        )
        spec_dict["origin_mm"] = [0.0, 0.0, -8.0]
        spec_dict["fixed_regions"] = [
            {
                "name": "wall_mount",
                "region": {
                    "kind": "box",
                    "min_mm": [0.0, 0.0, -8.0],
                    "max_mm": [0.0, 12.0, 8.0],
                },
                "axes": [True, True, True],
            }
        ]
        spec_dict["load_cases"] = [
            {
                "name": "tip_down",
                "region": {
                    "kind": "box",
                    "min_mm": [14.0, 3.0, -8.0],
                    "max_mm": [16.0, 9.0, -4.0],
                },
                "force_n": [0.0, 0.0, -50.0],
            }
        ]
        spec = TopOptSpec.model_validate(spec_dict)
        grid = compute_voxel_grid(spec)
        xi_full = np.ones((grid.nx, grid.ny, grid.nz), dtype=np.float64)

        post = postprocess_topopt_result(
            xi_full, spec, grid, tmp_path / "neg_z", seat_on_bed=True
        )
        assert post.is_watertight is True
        assert post.is_manifold is True
        assert post.z_min_mm == pytest.approx(0.0, abs=1e-3)
        # Full 16 mm domain height MUST be preserved (previously sliced in half to ~7.94 mm!)
        assert post.bbox_mm[2] == pytest.approx(16.0, abs=0.25)

        # Verify taubin_smooth_pinned pins the exact build-base face for -Z (+Z face) & +X (-X face)
        for bdir, axis_idx, expect_max_pinned in (("-Z", 2, True), ("+X", 0, False)):
            d_dict = dict(spec_dict)
            d_dict["origin_mm"] = [0.0, 0.0, 0.0]
            d_dict["build_direction"] = bdir
            d_dict["fixed_regions"] = [
                {
                    "name": "base_pin",
                    "region": {
                        "kind": "box",
                        "min_mm": [0.0, 0.0, 0.0],
                        "max_mm": [0.0, 12.0, 16.0],
                    },
                    "axes": [True, True, True],
                }
            ]
            d_dict["load_cases"] = [
                {
                    "name": "tip",
                    "region": {
                        "kind": "box",
                        "min_mm": [14.0, 3.0, 0.0],
                        "max_mm": [16.0, 9.0, 4.0],
                    },
                    "force_n": [0.0, 0.0, -50.0],
                }
            ]
            s_dir = TopOptSpec.model_validate(d_dict)
            g_dir = compute_voxel_grid(s_dir)
            raw_iso = extract_isosurface_mesh(
                np.ones((g_dir.nx, g_dir.ny, g_dir.nz), dtype=np.float64), g_dir
            )
            smoothed = taubin_smooth_pinned(raw_iso, spec=s_dir, grid=g_dir, iterations=6)
            orig_v = np.asarray(raw_iso.vertices, dtype=np.float64)
            new_v = np.asarray(smoothed.vertices, dtype=np.float64)
            if expect_max_pinned:
                base_val = float(orig_v[:, axis_idx].max())
                mask = orig_v[:, axis_idx] >= base_val - 0.15 * (
                    (g_dir.dx_mm, g_dir.dy_mm, g_dir.dz_mm)[axis_idx]
                )
            else:
                base_val = float(orig_v[:, axis_idx].min())
                mask = orig_v[:, axis_idx] <= base_val + 0.15 * (
                    (g_dir.dx_mm, g_dir.dy_mm, g_dir.dz_mm)[axis_idx]
                )
            assert np.any(mask)
            assert np.allclose(new_v[mask], orig_v[mask], atol=1e-9)

    def test_discrete_grid_collinear_rbm_collapse_rejected_before_amg(self) -> None:
        """MEDIUM #7a: Collinear discrete grid supports (rank 5/6) raise ValueError before AMG."""
        pytest.importorskip("pyamg")
        spec_dict = _cantilever_spec_dict(
            domain_mm=(16.0, 16.0, 12.0),
            voxel_size_mm=2.0,
            max_iterations=3,
            include_passive=False,
        )
        # Two tiny 0.5 mm fixed boxes at (0,0,0) and (0,10,0): continuous sampling has rank 6,
        # but on dx=dy=dz=2.0 only 2 discrete grid nodes (0,0,0) and (0,10,0) match -> rank 5!
        spec_dict["fixed_regions"] = [
            {
                "name": "tiny_a",
                "region": {"kind": "box", "min_mm": [0.0, 0.0, 0.0], "max_mm": [0.5, 0.5, 0.5]},
                "axes": [True, True, True],
            },
            {
                "name": "tiny_b",
                "region": {
                    "kind": "box",
                    "min_mm": [0.0, 10.0, 0.0],
                    "max_mm": [0.5, 10.5, 0.5],
                },
                "axes": [True, True, True],
            },
        ]
        spec = TopOptSpec.model_validate(spec_dict)
        with pytest.raises(ValueError, match=r"rigid-body rank is 5/6.*rotation_y"):
            solve_topology_optimization(spec)

    def test_boundary_256mm_clamp_gap_snaps_to_outermost_grid_plane(self) -> None:
        """MEDIUM #7b: LoadCase at x=256 mm snaps cleanly when grid_extent_mm[0]=254.43 mm."""
        from harness.topopt.solver import (
            _build_rhs_channels,
            _grid_node_coords,
            _match_nodes_for_region,
        )

        spec_dict = _cantilever_spec_dict(
            domain_mm=(256.0, 20.0, 20.0),
            voxel_size_mm=2.57,
            max_iterations=2,
            include_passive=False,
        )
        spec_dict["fixed_regions"] = [
            {
                "name": "left_wall",
                "region": {
                    "kind": "box",
                    "min_mm": [0.0, 0.0, 0.0],
                    "max_mm": [0.0, 20.0, 20.0],
                },
                "axes": [True, True, True],
            }
        ]
        spec_dict["load_cases"] = [
            {
                "name": "far_x_boundary",
                "region": {
                    "kind": "box",
                    "min_mm": [256.0, 5.0, 5.0],
                    "max_mm": [256.0, 15.0, 15.0],
                },
                "force_n": [0.0, 0.0, -50.0],
            }
        ]
        spec = TopOptSpec.model_validate(spec_dict)
        grid = compute_voxel_grid(spec)
        assert grid.nx == 99
        assert grid.grid_extent_mm[0] == pytest.approx(254.43, abs=1e-4)

        coords = _grid_node_coords(grid)
        matched = _match_nodes_for_region(
            coords, spec.load_cases[0].region, grid, domain_mm=spec.domain_mm
        )
        assert len(matched) > 0
        # All matched nodes must lie on the outermost X plane (x == 254.43 mm)
        assert np.allclose(coords[matched, 0], grid.grid_extent_mm[0], atol=1e-6)

        fixed_dofs = np.zeros(grid.dof_count, dtype=bool)
        channels, _ = _build_rhs_channels(spec, grid, coords, fixed_dofs)
        assert len(channels) >= 1
        assert float(np.linalg.norm(channels[0].rhs)) > 0.0
