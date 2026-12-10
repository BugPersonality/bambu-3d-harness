"""Session f8847261 regression tests for TopOpt solver, timeout budget, validation & postprocess."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from pydantic import ValidationError

from harness.config import IterationFiles, ProjectFiles
from harness.contracts import LedgerEntry
from harness.io_atomic import validate_png_bytes
from harness.mcp.tools_topopt import (
    TOPOPT_DEFAULT_TIMEOUT_S,
    TOPOPT_SYNC_MAX_TIMEOUT_S,
    tool_run_topology_optimization,
)
from harness.mcp_server import create_mcp_server
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import create_project, load_project_state
from harness.topopt.postprocess import (
    compute_mesh_overhang_metrics,
    extract_isosurface_mesh,
    postprocess_topopt_result,
    taubin_smooth_pinned,
)
from harness.topopt.preview import render_bc_preview, render_topopt_result_preview
from harness.topopt.solver import (
    PreindexedBSRAssembler,
    _build_sa_amg_preconditioner,
    _import_pyamg,
    build_rigid_body_modes,
    hex8_element_stiffness,
    orthotropic_constitutive_matrix,
    solve_topology_optimization,
)
from harness.topopt.spec import (
    MAX_ACTIVE_VOXELS,
    MAX_TOTAL_GRID_VOXELS,
    FixedRegion,
    TopOptSpec,
    compute_voxel_grid,
    get_material_elasticity,
)


def _make_studio_html(repo_root: Path) -> Path:
    html_file = repo_root / "studio" / "dist" / "index.html"
    html_file.parent.mkdir(parents=True, exist_ok=True)
    html_file.write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")
    return html_file


def _f884_organizer_spec(
    *,
    domain_mm: tuple[float, float, float] = (216.0, 152.0, 80.0),
    voxel_size_mm: float = 4.2,
    symmetry_x: bool = False,
    inject_secondary_perturbations: bool = False,
    max_iterations: int = 3,
    beta_schedule: tuple[float, ...] = (1.0, 2.0),
    max_voxels: int = 45_000,
) -> dict[str, Any]:
    """Sanitized Shanti-organizer TopOptSpec reproducing L233/L568/L583 (~62% passive_void)."""
    lx, ly, lz = domain_mm
    return {
        "domain_mm": [lx, ly, lz],
        "origin_mm": [0.0, 0.0, 0.0],
        "voxel_size_mm": voxel_size_mm,
        "max_voxels": max_voxels,
        "material_id": "pla_basic",
        "min_member_size_mm": 6.3,
        "volume_fraction": 0.29,
        "overhang_filter": True,
        "build_direction": "+Z",
        "fixed_regions": [
            {
                "name": "wall_screw_left",
                "region": {
                    "kind": "box",
                    "min_mm": [8.0, 112.0, 0.0],
                    "max_mm": [32.0, 132.0, 12.0],
                },
                "fix_x": True,
                "fix_y": True,
                "fix_z": True,
            },
            {
                "name": "wall_screw_right",
                "region": {
                    "kind": "box",
                    "min_mm": [184.0, 112.0, 0.0],
                    "max_mm": [208.0, 132.0, 12.0],
                },
                "fix_x": True,
                "fix_y": True,
                "fix_z": True,
            },
        ],
        "load_cases": [
            {
                "name": "shelf_left_load",
                "region": {
                    "kind": "box",
                    "min_mm": [20.0, 138.6, 46.0],
                    "max_mm": [60.0, 142.8, 70.0],
                },
                "force_n": [4.0, -26.0, 4.0],
                "weight": 1.0,
            },
            {
                "name": "shelf_center_load",
                "region": {
                    "kind": "box",
                    "min_mm": [84.0, 138.6, 46.0],
                    "max_mm": [132.0, 142.8, 70.0],
                },
                "force_n": [0.0, -42.0, 6.0],
                "weight": 1.45,
            },
            {
                "name": "shelf_right_load",
                "region": {
                    "kind": "box",
                    "min_mm": [156.0, 138.6, 46.0],
                    "max_mm": [196.0, 142.8, 70.0],
                },
                "force_n": [-4.0, -26.0, 4.0],
                "weight": 1.0,
            },
            {
                "name": "hook1_leash_load",
                "region": {
                    "kind": "box",
                    "min_mm": [26.0, 18.0, 0.0],
                    "max_mm": [42.0, 38.0, 12.0],
                },
                "force_n": [-5.0, -45.0, 12.0],
                "weight": 1.35,
            },
            {
                "name": "hook2_leash_load",
                "region": {
                    "kind": "box",
                    "min_mm": [86.0, 18.0, 0.0],
                    "max_mm": [102.0, 38.0, 12.0],
                },
                "force_n": [5.0, -45.0, 12.0],
                "weight": 1.35,
            },
            {
                "name": "dispenser_bayonet_load",
                "region": {
                    "kind": "box",
                    "min_mm": [190.0, 18.0, 0.0],
                    "max_mm": [206.0, 40.0, 12.0],
                },
                "force_n": [10.0, -38.0, 14.0],
                "weight": 1.3,
            },
        ],
        "passive_solid": [
            {
                "name": "wall_pad_left",
                "region": {
                    "kind": "box",
                    "min_mm": [8.0, 112.0, 0.0],
                    "max_mm": [32.0, 138.0, 14.0],
                },
            },
            {
                "name": "wall_pad_right",
                "region": {
                    "kind": "box",
                    "min_mm": [184.0, 112.0, 0.0],
                    "max_mm": [208.0, 138.0, 14.0],
                },
            },
            {
                "name": "top_shelf_floor",
                "region": {
                    "kind": "box",
                    "min_mm": [4.0, 138.6, 0.0],
                    "max_mm": [212.0, 144.0, 74.0],
                },
            },
            {
                "name": "hook1_pad",
                "region": {
                    "kind": "box",
                    "min_mm": [24.0, 14.0, 0.0],
                    "max_mm": [44.0, 42.0, 14.0],
                },
            },
            {
                "name": "hook2_pad",
                "region": {
                    "kind": "box",
                    "min_mm": [172.0, 14.0, 0.0],
                    "max_mm": [192.0, 42.0, 14.0],
                },
            },
        ],
        "passive_void": [
            {
                "name": "shelf_tray_cavity",
                "region": {
                    "kind": "box",
                    "min_mm": [8.0, 144.5, 12.0],
                    "max_mm": [208.0, 152.0, lz],
                },
            },
            {
                "name": "front_lower_clearance",
                "region": {"kind": "box", "min_mm": [0.0, 0.0, 16.0], "max_mm": [lx, 108.0, lz]},
            },
        ],
        "inject_secondary_perturbations": inject_secondary_perturbations,
        "perturbation_ratio": 0.15,
        "max_iterations": max_iterations,
        "beta_schedule": list(beta_schedule),
        "symmetry_x": symmetry_x,
        "symmetry_y": False,
    }


def _compact_cantilever(
    *,
    domain_mm: tuple[float, float, float] = (28.0, 16.0, 12.0),
    voxel_size_mm: float = 2.0,
    max_iterations: int = 12,
    beta_schedule: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
) -> dict[str, Any]:
    lx, ly, lz = domain_mm
    return {
        "domain_mm": [lx, ly, lz],
        "origin_mm": [0.0, 0.0, 0.0],
        "voxel_size_mm": voxel_size_mm,
        "material_id": "pla_basic",
        "min_member_size_mm": 2.4,
        "volume_fraction": 0.38,
        "overhang_filter": True,
        "build_direction": "+Z",
        "fixed_regions": [
            {
                "name": "left_wall",
                "region": {"kind": "box", "min_mm": [0.0, 0.0, 0.0], "max_mm": [0.0, ly, lz]},
                "fix_x": True,
                "fix_y": True,
                "fix_z": True,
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
            }
        ],
        "inject_secondary_perturbations": False,
        "max_iterations": max_iterations,
        "beta_schedule": list(beta_schedule),
    }


class TestSolverStabilityAndActiveDofSpeedup:
    """Verify active-DOF elimination, symmetric GS SA-AMG, FGMRES Tier-2, and wall-clock budget."""

    def test_f884_l583_and_l233_specs_converge_with_massive_dof_reduction(self) -> None:
        pytest.importorskip("pyamg")
        # L583: asymmetric 6-load spec with ~62% passive_void (previously crashed iter 0)
        spec_l583 = TopOptSpec.model_validate(
            _f884_organizer_spec(
                voxel_size_mm=4.2,
                symmetry_x=False,
                inject_secondary_perturbations=False,
                max_iterations=2,
            )
        )
        t0 = time.perf_counter()
        out_l583 = solve_topology_optimization(spec_l583)
        dt_l583 = time.perf_counter() - t0
        assert out_l583.metrics.max_cg_rel_residual < 1e-3
        assert out_l583.metrics.fgmres_fallbacks == 0
        is_ci = bool(os.environ.get("CI"))
        max_l583_s = 60.0 if is_ci else 20.0
        max_l233_s = 75.0 if is_ci else 25.0

        # Active-DOF stripping eliminates > 45% of DOFs
        assert out_l583.metrics.active_fem_dofs < int(out_l583.grid.dof_count * 0.55)
        assert dt_l583 < max_l583_s

        # L233: symmetric X + orthogonal perturbations + ~62% void (previously crashed iter 0)
        spec_l233 = TopOptSpec.model_validate(
            _f884_organizer_spec(
                domain_mm=(216.0, 152.0, 84.0),
                voxel_size_mm=4.0,
                symmetry_x=True,
                inject_secondary_perturbations=True,
                max_iterations=2,
            )
        )
        t1 = time.perf_counter()
        out_l233 = solve_topology_optimization(spec_l233)
        dt_l233 = time.perf_counter() - t1
        assert out_l233.symmetry_axes_reduced == ("X",)
        assert out_l233.metrics.max_cg_rel_residual < 1e-3
        assert out_l233.metrics.fgmres_fallbacks == 0
        # Combined half-domain symmetry + active-DOF elimination cuts > 70% of full-grid DOFs
        assert out_l233.metrics.active_fem_dofs < int(out_l233.grid.dof_count * 0.30)
        assert dt_l233 < max_l233_s

    def test_sa_amg_scalar_gs_preconditioner_is_machine_symmetric_and_rbm_zeroed(self) -> None:
        pytest.importorskip("pyamg")
        spec = TopOptSpec.model_validate(
            _compact_cantilever(domain_mm=(20.0, 12.0, 10.0), voxel_size_mm=2.0, max_iterations=2)
        )
        grid = compute_voxel_grid(spec)
        mat_el = get_material_elasticity(spec.material_id)
        ke = hex8_element_stiffness(
            grid.dx_mm, grid.dy_mm, grid.dz_mm, orthotropic_constitutive_matrix(mat_el)
        )

        # Mark 50% of elements as passive_void to verify active-node elimination
        active_elem = np.ones((grid.nx, grid.ny, grid.nz), dtype=bool)
        active_elem[grid.nx // 2 :, :, grid.nz // 2 :] = False
        fixed_n3 = np.zeros((grid.node_count, 3), dtype=bool)
        fixed_n3[: (grid.ny + 1) * (grid.nz + 1), :] = True

        asm = PreindexedBSRAssembler(grid, ke, fixed_n3, active_elem_mask=active_elem.ravel())
        assert asm.n_active_dofs < grid.dof_count
        b_full = build_rigid_body_modes(grid)
        b_act = asm.project_rbm(b_full, zero_fixed=True)
        assert b_act.shape == (asm.n_active_dofs, 6)
        assert np.all(b_act[asm.fixed_dofs_flat, :] == 0.0)

        rng = np.random.default_rng(7)
        e_scale = rng.uniform(1e-4, 1.0, size=grid.active_voxels)
        k_bsr = asm.assemble(e_scale)
        pyamg = _import_pyamg()
        _ml, m_precond = _build_sa_amg_preconditioner(pyamg, k_bsr, b_act)

        x = rng.normal(size=asm.n_active_dofs)
        y = rng.normal(size=asm.n_active_dofs)
        x_my = float(np.dot(x, m_precond @ y))
        y_mx = float(np.dot(y, m_precond @ x))
        rel_asym = abs(x_my - y_mx) / max(abs(x_my), 1e-30)
        assert rel_asym < 1e-12

    def test_tier2_fgmres_fallback_recovers_iter0_cg_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("pyamg")
        import harness.topopt.solver as solver_mod

        real_cg = solver_mod.scipy_cg
        calls = {"n": 0}

        def _failing_first_cg(a_mat: Any, b_vec: Any, *args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                # Simulate CG stalling on iter 0 when grp_rebuilt is ALREADY True
                return (np.zeros_like(b_vec), 400)
            return real_cg(a_mat, b_vec, *args, **kwargs)

        monkeypatch.setattr(solver_mod, "scipy_cg", _failing_first_cg)
        spec = TopOptSpec.model_validate(
            _compact_cantilever(
                domain_mm=(20.0, 12.0, 10.0),
                voxel_size_mm=2.0,
                max_iterations=3,
                beta_schedule=(1.0, 2.0),
            )
        )
        out = solve_topology_optimization(spec)
        assert out.metrics.fgmres_fallbacks >= 1
        assert out.metrics.max_cg_rel_residual < 1e-3
        assert any("FGMRES" in w for w in out.warnings)

    def test_wall_clock_budget_stops_gracefully_and_projects_crisp_valid_mesh(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("pyamg")
        pytest.importorskip("mcubes")
        spec = TopOptSpec.model_validate(
            _compact_cantilever(
                domain_mm=(24.0, 14.0, 12.0),
                voxel_size_mm=2.0,
                max_iterations=30,
                beta_schedule=(1.0, 2.0, 4.0, 8.0, 16.0),
            )
        )
        out = solve_topology_optimization(spec, max_wall_s=0.001)
        assert out.metrics.stopped_early_wall_budget is True
        assert out.metrics.iterations_completed == 1
        assert any("wall-clock budget" in w for w in out.warnings)

        post = postprocess_topopt_result(
            out.xi,
            spec,
            out.grid,
            tmp_path / "early_stop",
            void_mask=out.passive_void_mask,
            solid_mask=out.passive_solid_mask,
        )
        assert post.is_watertight is True
        assert post.is_manifold is True
        assert post.triangle_count > 50


class TestSpecValidationAndFreeDesignSpace:
    """Verify FixedRegion fix_x/y/z aliases, active non-void max_voxels, auto-fit, and warnings."""

    def test_fixed_region_boolean_axis_aliases(self) -> None:
        fr_all = FixedRegion.model_validate(
            {
                "name": "back_wall",
                "region": {"kind": "box", "min_mm": [0, 0, 0], "max_mm": [0, 10, 10]},
                "fix_x": True,
                "fix_y": True,
                "fix_z": True,
            }
        )
        assert fr_all.axes == (True, True, True)

        fr_roller = FixedRegion.model_validate(
            {
                "name": "z_roller",
                "region": {"kind": "box", "min_mm": [0, 0, 0], "max_mm": [10, 10, 0]},
                "fix_z": True,
            }
        )
        assert fr_roller.axes == (False, False, True)

        with pytest.raises(ValidationError, match="at least one translational axis"):
            FixedRegion.model_validate(
                {
                    "name": "none_fixed",
                    "region": {"kind": "box", "min_mm": [0, 0, 0], "max_mm": [10, 10, 0]},
                    "fix_x": False,
                }
            )

        with pytest.raises(ValidationError, match="conflicting"):
            FixedRegion.model_validate(
                {
                    "name": "conflict",
                    "region": {"kind": "box", "min_mm": [0, 0, 0], "max_mm": [10, 10, 0]},
                    "axes": [True, True, True],
                    "fix_z": False,
                }
            )

    def test_non_void_max_voxels_auto_fit_and_total_grid_guard(self) -> None:
        assert MAX_ACTIVE_VOXELS == 65_000
        assert MAX_TOTAL_GRID_VOXELS == 150_000

        # L568/L570 regression: 55x39x21 = 45,045 total voxels with ~62% passive_void
        # must PASS against max_voxels=45,000 because active non-void is ~17k!
        l568 = TopOptSpec.model_validate(_f884_organizer_spec(voxel_size_mm=3.9, max_voxels=45_000))
        g_l568 = compute_voxel_grid(l568)
        assert g_l568.total_grid_voxels == 55 * 39 * 21
        assert g_l568.active_non_void_voxels < 25_000
        assert g_l568.auto_fitted_voxel_size_mm is None

        # Small overshoot (<= 15%) auto-fits cleanly with a warning when auto_fit_voxel_size=True
        small_over = _compact_cantilever(domain_mm=(42.0, 42.0, 22.0), voxel_size_mm=2.0)
        small_over["max_voxels"] = 4_500  # 21*21*11 = 4,851 (+7.8% overshoot <= 15%)
        small_over["auto_fit_voxel_size"] = True
        spec_fit = TopOptSpec.model_validate(small_over)
        g_fit = compute_voxel_grid(spec_fit)
        assert g_fit.auto_fitted_voxel_size_mm is not None
        assert g_fit.auto_fitted_voxel_size_mm > 2.0
        assert g_fit.active_non_void_voxels <= 4_500
        assert any("Auto-fitted voxel_size_mm" in w for w in g_fit.warnings)

        # Same small overshoot fails when auto_fit_voxel_size=False
        small_over_strict = dict(small_over, auto_fit_voxel_size=False)
        with pytest.raises(ValidationError, match="exceeds max_voxels"):
            TopOptSpec.model_validate(small_over_strict)

        # Large overshoot (> 15%) fails even with auto_fit_voxel_size=True
        big_over = dict(small_over, max_voxels=3_000)  # +61.7% overshoot
        with pytest.raises(ValidationError, match="exceeds max_voxels"):
            TopOptSpec.model_validate(big_over)

        # Memory guard: max_total_grid_voxels rejects huge total grids even if mostly void
        huge_void = _f884_organizer_spec(voxel_size_mm=4.2, max_voxels=65_000)
        huge_void["max_total_grid_voxels"] = 20_000  # total=34,884 (+74% > 15%)
        with pytest.raises(ValidationError, match="exceeds max_total_grid_voxels"):
            TopOptSpec.model_validate(huge_void)

    def test_high_passive_solid_fraction_warns_and_renders_on_bc_preview(
        self, tmp_path: Path
    ) -> None:
        sp_dict = _compact_cantilever(domain_mm=(28.0, 16.0, 12.0), voxel_size_mm=2.0)
        # Fill ~50% of domain with passive_solid (> 30% threshold)
        sp_dict["passive_solid"] = [
            {
                "name": "giant_pad",
                "region": {"kind": "box", "min_mm": [0.0, 0.0, 0.0], "max_mm": [14.0, 16.0, 12.0]},
            }
        ]
        spec = TopOptSpec.model_validate(sp_dict)
        grid = compute_voxel_grid(spec)
        assert grid.passive_solid_fraction == pytest.approx(0.5, abs=0.05)
        assert grid.free_design_fraction == pytest.approx(0.5, abs=0.05)
        assert any("High passive_solid_fraction" in w for w in grid.warnings)

        out_png = tmp_path / "bc_preview_high_solid.png"
        render_bc_preview(spec, grid, out_png)
        assert validate_png_bytes(out_png.read_bytes()) == (1600, 1000)


class TestStageFirstMcpStateAndTextSummary:
    """Verify stage-first iteration commit (zero orphaned ledger rows) & rich TextContent."""

    def test_failed_worker_leaves_zero_state_and_zero_ledger_entries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("pyamg")
        pytest.importorskip("mcubes")
        proj_dir = create_project(
            slug="stage-first-topopt",
            goal="Verify zero orphaned ledger entries on worker failure",
            repo_root=tmp_path,
            date_str="2026-12-10",
        )
        html_file = _make_studio_html(tmp_path)

        def _fail_worker(*_args: Any, **_kwargs: Any) -> Any:
            return (False, 1, "", "RuntimeError: simulated failure", False, None, {})

        monkeypatch.setattr("harness.mcp.tools_topopt._run_topopt_worker_subprocess", _fail_worker)
        spec_dict = _compact_cantilever(max_iterations=4, beta_schedule=(1.0, 2.0))

        with create_mcp_server(
            repo_root=tmp_path,
            adapter=MockP2SAdapter(),
            studio_html_path=html_file,
        ) as server:
            res = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=spec_dict,
                mode="solve",
                preview_approved=True,
                iteration=None,
            )
            assert res.isError is True
            assert res.structuredContent is not None
            assert res.structuredContent["error"] == "topopt_worker_failed"
            assert "staged new iteration" in res.structuredContent["message"]
            assert "v001" not in res.structuredContent["message"]
            assert load_project_state(proj_dir).iterations == []
            assert not (proj_dir / "iterations" / "v001").exists()

            ledger_entries = [
                LedgerEntry.model_validate_json(line)
                for line in (proj_dir / ProjectFiles.LEDGER)
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            assert not any(e.event_type == "iteration_created" for e in ledger_entries)

    def test_mcp_text_content_topopt_preview_and_optional_xy_centering(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("pyamg")
        pytest.importorskip("mcubes")
        proj_dir = create_project(
            slug="topopt-preview-and-center",
            goal="Verify rich TextContent, topopt_preview.png, and XY centering",
            repo_root=tmp_path,
            date_str="2026-12-10",
        )
        html_file = _make_studio_html(tmp_path)
        sp_dict = _compact_cantilever(
            domain_mm=(24.0, 14.0, 12.0),
            voxel_size_mm=2.0,
            max_iterations=8,
            beta_schedule=(1.0, 2.0, 4.0),
        )
        sp_dict["volume_fraction"] = 0.55
        sp_dict["passive_solid"] = [
            {
                "name": "large_mount_block",
                "region": {"kind": "box", "min_mm": [0.0, 0.0, 0.0], "max_mm": [10.0, 14.0, 12.0]},
            }
        ]

        assert TOPOPT_DEFAULT_TIMEOUT_S == 145
        assert TOPOPT_SYNC_MAX_TIMEOUT_S == 155

        with create_mcp_server(
            repo_root=tmp_path,
            adapter=MockP2SAdapter(),
            studio_html_path=html_file,
        ) as server:
            prev_res = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=sp_dict,
                mode="preview",
            )
            assert prev_res.isError is False, prev_res.structuredContent
            prev_text = prev_res.content[0].text  # type: ignore[union-attr]
            assert "Free space:" in prev_text
            assert "passive_solid:" in prev_text
            assert "Warnings:" in prev_text
            assert "bc_preview.png" in prev_text

            solve_res = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=sp_dict,
                mode="solve",
                preview_approved=True,
                iteration="v001",
                export_iteration_artifacts=True,
                center_xy=True,
                timeout_s=300,  # cleanly clamped to 155 s
            )
            assert solve_res.isError is False, solve_res.structuredContent
            solve_text = solve_res.content[0].text  # type: ignore[union-attr]
            assert "Free space:" in solve_text
            assert "overhangs=" in solve_text
            assert "components=" in solve_text
            assert "topopt_preview.png" in solve_text
            assert "topopt_organic.stl" in solve_text

            v1_dir = proj_dir / "iterations" / "v001"
            assert (v1_dir / "topopt_preview.png").is_file()
            assert (v1_dir / "renders" / "topopt_preview.png").is_file()
            assert validate_png_bytes((v1_dir / "topopt_preview.png").read_bytes()) == (1600, 1000)

            # topopt_organic.stl remains in spec.origin_mm [0..24]x[0..14] frame for 1:1 CAD merge
            org_tm = trimesh.load(str(v1_dir / "topopt_organic.stl"), force="mesh")
            assert isinstance(org_tm, trimesh.Trimesh)
            assert float(org_tm.bounds[0, 0]) == pytest.approx(0.0, abs=0.5)
            assert float(org_tm.bounds[1, 0]) > 20.0
            org_cx = 0.5 * (float(org_tm.bounds[0, 0]) + float(org_tm.bounds[1, 0]))
            assert org_cx > 10.0  # uncentered in positive domain coords

            # Standalone model.stl is centered at XY (0, 0) when center_xy=True
            mod_tm = trimesh.load(str(v1_dir / IterationFiles.MODEL_STL), force="mesh")
            assert isinstance(mod_tm, trimesh.Trimesh)
            cx = 0.5 * (float(mod_tm.bounds[0, 0]) + float(mod_tm.bounds[1, 0]))
            cy = 0.5 * (float(mod_tm.bounds[0, 1]) + float(mod_tm.bounds[1, 1]))
            assert abs(cx) < 1e-3
            assert abs(cy) < 1e-3
            assert float(mod_tm.bounds[0, 2]) == pytest.approx(0.0, abs=1e-3)


class TestMaskAwarePostprocessAndComponentRetention:
    """Verify void clamping, thin solid wall survival, BC component retention, trim & preview."""

    def test_void_mask_prevents_bleed_and_solid_mask_protects_thin_wall(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("mcubes")
        sp_dict = _compact_cantilever(domain_mm=(24.0, 16.0, 12.0), voxel_size_mm=2.0)
        spec = TopOptSpec.model_validate(sp_dict)
        grid = compute_voxel_grid(spec)

        xi = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.float64)
        # Solid block at X in [0..5] (x_mm in [0..12])
        xi[:6, :, :] = 1.0
        # Thin 1-voxel-thick passive_solid wall at X = 9 (x_mm in [18..20]), connected at base
        xi[6:10, :, 0] = 1.0
        solid_mask = np.zeros_like(xi, dtype=bool)
        solid_mask[9, 2:6, :] = True
        xi[solid_mask] = 1.0

        # Keep-out void cavity immediately adjacent to solid block: X in [6..8], Z in [2..6]
        void_mask = np.zeros_like(xi, dtype=bool)
        void_mask[6:9, :, 2:] = True
        xi[void_mask] = 0.0

        tm = extract_isosurface_mesh(
            xi,
            grid,
            iso_level=0.5,
            void_mask=void_mask,
            solid_mask=solid_mask,
        )
        verts = np.asarray(tm.vertices, dtype=np.float64)
        dx_up = grid.dx_mm / 2.0
        dz_up = grid.dz_mm / 2.0
        # Zero vertices may encroach into void box [12..18] x [0..16] x [4..12] beyond 0.25*pitch_up
        in_void = (
            (verts[:, 0] > 12.0 + 0.25 * dx_up)
            & (verts[:, 0] < 18.0 - 0.25 * dx_up)
            & (verts[:, 2] > 4.0 + 0.25 * dz_up)
        )
        assert int(np.sum(in_void)) == 0

        # Thin 1-voxel passive_solid wall at x in [18..20], y in [4..12] survives to top!
        in_thin_wall_top = (
            (verts[:, 0] >= 17.5)
            & (verts[:, 0] <= 20.5)
            & (verts[:, 1] >= 4.0)
            & (verts[:, 1] <= 12.0)
            & (verts[:, 2] >= 10.0)
        )
        assert int(np.sum(in_thin_wall_top)) > 10

        # Also test post-solve shaded preview & overhang metrics directly
        oh_pct, max_deg = compute_mesh_overhang_metrics(
            tm, build_direction=spec.build_direction, safe_angle_deg=grid.overhang_safe_deg
        )
        assert 0.0 <= oh_pct <= 100.0
        assert 0.0 <= max_deg <= 90.0
        out_png = tmp_path / "topopt_preview.png"
        render_topopt_result_preview(tm, spec, grid, out_png)
        assert validate_png_bytes(out_png.read_bytes()) == (1600, 1000)

    def test_bc_anchored_component_retention_and_disconnected_load_warning(self) -> None:
        pytest.importorskip("mcubes")
        sp_dict = _compact_cantilever(domain_mm=(32.0, 16.0, 12.0), voxel_size_mm=2.0)

        # Case A: Connected beam touching both fixed (X=0) & load (X=30..32) + large floating island
        sp_no_oh = dict(sp_dict, overhang_filter=False)
        spec_no_oh = TopOptSpec.model_validate(sp_no_oh)
        grid_no_oh = compute_voxel_grid(spec_no_oh)

        xi_island = np.zeros((grid_no_oh.nx, grid_no_oh.ny, grid_no_oh.nz), dtype=np.float64)
        xi_island[:, 1:4, 0:2] = 1.0  # main connected beam at Y=2..8, Z=0..4 (touches fixed & load)
        xi_island[4:12, 6:8, 3:6] = 1.0  # big floating island at Y=12..16, Z=6..12 (no BCs!)

        diag_a: dict[str, Any] = {}
        tm_a = extract_isosurface_mesh(
            xi_island,
            grid_no_oh,
            iso_level=0.5,
            reproject_overhang=False,
            gaussian_sigma=0.6,
            fixed_regions=spec_no_oh.fixed_regions,
            load_cases=spec_no_oh.load_cases,
            diagnostics=diag_a,
        )
        assert diag_a["dropped_island_count"] == 1
        assert diag_a["component_count"] == 1
        assert diag_a["bc_connected"] is True
        # Island at Z >= 6..12 must be gone!
        assert float(tm_a.bounds[1, 2]) < 5.5

        # Case B: Fixed block at X=0..4 and SEPARATE load block at X=28..32 (disconnected!)
        xi_disc = np.zeros((grid_no_oh.nx, grid_no_oh.ny, grid_no_oh.nz), dtype=np.float64)
        xi_disc[0:3, 1:7, 0:4] = 1.0
        xi_disc[13:16, 2:6, 0:3] = 1.0
        diag_b: dict[str, Any] = {}
        _tm_b = extract_isosurface_mesh(
            xi_disc,
            grid_no_oh,
            iso_level=0.5,
            reproject_overhang=False,
            gaussian_sigma=0.6,
            fixed_regions=spec_no_oh.fixed_regions,
            load_cases=spec_no_oh.load_cases,
            diagnostics=diag_b,
        )
        assert diag_b["bc_connected"] is False
        assert diag_b["component_count"] == 2
        assert any("disconnected from all fixed supports" in w for w in diag_b["warnings"])

    def test_base_trim_mm_and_taubin_void_pinning(self) -> None:
        pytest.importorskip("mcubes")
        sp_dict = _compact_cantilever(domain_mm=(20.0, 16.0, 12.0), voxel_size_mm=2.0)
        sp_dict["passive_void"] = [
            {
                "name": "mid_cavity",
                "region": {"kind": "box", "min_mm": [8.0, 4.0, 4.0], "max_mm": [14.0, 12.0, 12.0]},
            }
        ]
        spec = TopOptSpec.model_validate(sp_dict)
        grid = compute_voxel_grid(spec)
        xi = np.ones((grid.nx, grid.ny, grid.nz), dtype=np.float64)
        void_mask = np.zeros_like(xi, dtype=bool)
        void_mask[4:7, 2:6, 2:] = True
        xi[void_mask] = 0.0

        tm_full = extract_isosurface_mesh(xi, grid, void_mask=void_mask, base_trim_mm=0.0)
        tm_trim = extract_isosurface_mesh(xi, grid, void_mask=void_mask, base_trim_mm=0.8)
        assert float(tm_trim.bounds[0, 2]) == pytest.approx(0.0, abs=1e-3)
        assert float(tm_trim.bounds[1, 2]) == pytest.approx(
            float(tm_full.bounds[1, 2]) - 0.8, abs=0.15
        )

        # Taubin smoothing keeps vertices adjacent to passive_void pinned in place
        smoothed = taubin_smooth_pinned(tm_full, spec=spec, grid=grid, iterations=8)
        orig_v = np.asarray(tm_full.vertices, dtype=np.float64)
        new_v = np.asarray(smoothed.vertices, dtype=np.float64)
        near_void = (
            (orig_v[:, 0] >= 7.5)
            & (orig_v[:, 0] <= 14.5)
            & (orig_v[:, 1] >= 3.5)
            & (orig_v[:, 1] <= 12.5)
            & (orig_v[:, 2] >= 3.5)
        )
        assert np.any(near_void)
        assert np.allclose(new_v[near_void], orig_v[near_void], atol=1e-9)
