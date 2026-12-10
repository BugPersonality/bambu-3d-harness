"""Session 25f0981b regression tests for Track C Topology Optimization engine & MCP tool."""

from __future__ import annotations

import asyncio
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import build123d as bd
import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from harness.config import IterationFiles
from harness.io_atomic import sha256_file, validate_png_bytes
from harness.mcp.tools_topopt import (
    TOPOPT_DEFAULT_TIMEOUT_S,
    TOPOPT_MAX_TIMEOUT_S,
    _run_topopt_worker_subprocess,
    tool_run_topology_optimization,
)
from harness.mcp_server import create_mcp_server
from harness.mesh.export import export_mesh_iteration_artifacts
from harness.mesh.slicing import build_manifold_with_repair, cross_section_to_shapely
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import create_project, load_project_state
from harness.topopt.postprocess import (
    boolean_merge_with_interfaces,
    extract_isosurface_mesh,
    postprocess_topopt_result,
    taubin_smooth_pinned,
)
from harness.topopt.preview import (
    _boxes_overlap,
    _fit_text_word_boundary,
    _load_font,
    _place_callout_pill,
    render_bc_preview,
)
from harness.topopt.solver import (
    SIMP_E_MIN,
    build_cone_filter,
    langelaar_overhang_adjoint,
    langelaar_overhang_forward,
    solve_topology_optimization,
)
from harness.topopt.spec import (
    MeshRegion,
    TopOptSpec,
    compute_voxel_grid,
    estimate_solve_time_s,
)
from harness.validators.geometry_qa import run_geometry_qa


def _symmetric_bridge_spec(
    *,
    domain_mm: tuple[float, float, float] = (32.0, 16.0, 12.0),
    voxel_size_mm: float = 2.0,
    symmetry_x: bool = False,
    symmetry_y: bool = False,
    inject_secondary_perturbations: bool = True,
    max_iterations: int = 12,
    beta_schedule: tuple[float, ...] = (1.0, 2.0, 4.0),
    overhang_filter: bool = True,
    build_direction: str = "+Z",
    material_id: str = "pla_basic",
    max_voxels: int = 45_000,
) -> dict[str, Any]:
    lx, ly, lz = domain_mm
    return {
        "domain_mm": [lx, ly, lz],
        "origin_mm": [0.0, 0.0, 0.0],
        "voxel_size_mm": voxel_size_mm,
        "max_voxels": max_voxels,
        "material_id": material_id,
        "min_member_size_mm": 2.4,
        "volume_fraction": 0.36,
        "overhang_filter": overhang_filter,
        "build_direction": build_direction,
        "fixed_regions": [
            {
                "name": "left_foot",
                "region": {
                    "kind": "box",
                    "min_mm": [0.0, 0.0, 0.0],
                    "max_mm": [4.0, ly, 0.0],
                },
                "axes": [True, True, True],
            },
            {
                "name": "right_foot",
                "region": {
                    "kind": "box",
                    "min_mm": [lx - 4.0, 0.0, 0.0],
                    "max_mm": [lx, ly, 0.0],
                },
                "axes": [True, True, True],
            },
        ],
        "load_cases": [
            {
                "name": "center_down",
                "region": {
                    "kind": "box",
                    "min_mm": [0.5 * lx - 2.0, 0.5 * ly - 2.0, lz],
                    "max_mm": [0.5 * lx + 2.0, 0.5 * ly + 2.0, lz],
                },
                "force_n": [0.0, 0.0, -80.0],
                "weight": 1.0,
            }
        ],
        "inject_secondary_perturbations": inject_secondary_perturbations,
        "perturbation_ratio": 0.15,
        "max_iterations": max_iterations,
        "beta_schedule": list(beta_schedule),
        "symmetry_x": symmetry_x,
        "symmetry_y": symmetry_y,
    }


def _make_studio_html(repo_root: Path) -> Path:
    html_file = repo_root / "studio" / "dist" / "index.html"
    html_file.parent.mkdir(parents=True, exist_ok=True)
    html_file.write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")
    return html_file


# ---------------------------------------------------------------------------
# Task 1: Overhauled postprocess.py (bed-band Z-lift, staircase overhangs, thin crests)
# ---------------------------------------------------------------------------
class TestPostprocessConditioningRegressions:
    """Verify pre-conditioned 2x isosurface eliminates bed-lift, 89.9 deg steps, and thin crests."""

    def test_langelaar_field_with_gray_base_and_top_crest_passes_tier1_qa(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("mcubes")
        spec_dict = _symmetric_bridge_spec(
            domain_mm=(48.0, 24.0, 20.0),
            voxel_size_mm=2.4,
            material_id="petg_cf",
            max_iterations=6,
        )
        spec_dict["min_member_size_mm"] = 3.2
        spec = TopOptSpec.model_validate(spec_dict)
        grid = compute_voxel_grid(spec)

        # Build a challenging binary-like field with:
        # 1. Gray k=0 base voxels (0.60) that previously lifted >0.15 mm under zero-padding
        # 2. Stepped overhanging arch legs filtered through Langelaar
        # 3. Thin crest reaching the top k=nz-1 plane that previously collapsed under Taubin
        raw = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.float64)
        raw[1:5, 2 : grid.ny - 2, 0] = 0.60
        raw[grid.nx - 5 : grid.nx - 1, 2 : grid.ny - 2, 0] = 0.60
        for k in range(1, grid.nz):
            raw[1 : grid.nx - 1, 2 : grid.ny - 2, k] = 1.0
        xi, _ = langelaar_overhang_forward(raw, build_direction=grid.build_direction)

        # Compare conditioned pipeline against unconditioned raw binary marching cubes
        raw_uncond = extract_isosurface_mesh(
            xi,
            grid,
            iso_level=0.5,
            upsample_factor=1,
            gaussian_sigma=0.0,
            reproject_overhang=False,
        )
        post = postprocess_topopt_result(
            xi,
            spec,
            grid,
            tmp_path / "conditioned",
            seat_on_bed=True,
            export_iteration_artifacts=True,
        )
        assert post.is_watertight is True
        assert post.is_manifold is True
        assert post.z_min_mm == pytest.approx(0.0, abs=1e-4)
        assert post.mesh_export is not None

        qa_new = run_geometry_qa(
            post.mesh_export.threemf_path, step_path=None, material="petg_cf"
        )
        assert qa_new.is_watertight is True
        assert qa_new.is_manifold is True
        assert qa_new.z_min_mm == pytest.approx(0.0, abs=1e-3)
        assert qa_new.floating_islands == []
        assert qa_new.walls is not None
        assert qa_new.walls.hard_fail_count == 0
        assert qa_new.walls.warn_count == 0
        assert qa_new.overhangs is not None

        # Compare overhang high-risk area against unconditioned raw extraction
        raw_out = tmp_path / "unconditioned"
        raw_me = export_mesh_iteration_artifacts(raw_uncond, raw_out, material="petg_cf")
        qa_raw = run_geometry_qa(raw_me.threemf_path, step_path=None, material="petg_cf")
        assert qa_raw.overhangs is not None
        assert qa_new.overhangs.high_risk_area_mm2 < qa_raw.overhangs.high_risk_area_mm2 * 0.5
        assert qa_new.overhangs.high_risk_area_mm2 < 5.0

        # Explicit top-and-bottom-pinned Taubin smoothing also preserves 0 thin-wall hard fails
        iso_cond = extract_isosurface_mesh(xi, grid, iso_level=0.5)
        smoothed = taubin_smooth_pinned(iso_cond, spec=spec, grid=grid, iterations=6)
        orig_v = np.asarray(iso_cond.vertices, dtype=np.float64)
        new_v = np.asarray(smoothed.vertices, dtype=np.float64)
        z_max = float(orig_v[:, 2].max())
        top_mask = orig_v[:, 2] >= (z_max - 0.15 * grid.dz_mm)
        assert np.any(top_mask)
        assert np.allclose(new_v[top_mask], orig_v[top_mask], atol=1e-9)

        sm_me = export_mesh_iteration_artifacts(
            smoothed, tmp_path / "smoothed_taubin6", material="petg_cf"
        )
        qa_sm = run_geometry_qa(sm_me.threemf_path, step_path=None, material="petg_cf")
        assert qa_sm.walls is not None
        assert qa_sm.walls.hard_fail_count == 0

    def test_boolean_merge_with_interfaces_preserves_exact_signature(self) -> None:
        sig = inspect.signature(boolean_merge_with_interfaces)
        assert list(sig.parameters.keys()) == [
            "organic_manifold",
            "keep_in_meshes",
            "keep_out_meshes",
            "seat_on_bed",
            "trim_sub_zero",
            "trim_z_plane_mm",
        ]


# ---------------------------------------------------------------------------
# Task 2: AMG/CG speedup defaults, looser perturbation rtol, ETA, 600s cap
# ---------------------------------------------------------------------------
class TestSolverSpeedupAndEtaRegressions:
    """Verify updated defaults, looser perturbation rtol, calibrated ETA, and 600s timeout cap."""

    def test_updated_defaults_and_explicit_overrides(self) -> None:
        assert abs(SIMP_E_MIN - 1e-6) < 1e-12
        spec_def = TopOptSpec.model_validate(_symmetric_bridge_spec())
        assert spec_def.amg_rebuild_interval == 2
        assert spec_def.amg_max_cg_iters_before_rebuild == 45
        assert spec_def.cg_rtol_end == pytest.approx(1e-5)
        assert spec_def.taubin_iterations == 0
        assert spec_def.auto_fit_voxel_size is True

        overridden = _symmetric_bridge_spec()
        overridden["amg_rebuild_interval"] = 4
        overridden["cg_rtol_end"] = 1e-6
        overridden["taubin_iterations"] = 4
        spec_ovr = TopOptSpec.model_validate(overridden)
        assert spec_ovr.amg_rebuild_interval == 4
        assert spec_ovr.cg_rtol_end == pytest.approx(1e-6)
        assert spec_ovr.taubin_iterations == 4

    def test_perturbation_rhs_channels_use_looser_cg_rtol(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("pyamg")
        import harness.topopt.solver as solver_mod

        real_cg = solver_mod.scipy_cg
        recorded_rtols: list[float] = []

        def _spy_cg(*args: Any, **kwargs: Any) -> Any:
            recorded_rtols.append(float(kwargs["rtol"]))
            return real_cg(*args, **kwargs)

        monkeypatch.setattr(solver_mod, "scipy_cg", _spy_cg)

        spec = TopOptSpec.model_validate(
            _symmetric_bridge_spec(
                domain_mm=(20.0, 12.0, 8.0),
                voxel_size_mm=2.0,
                inject_secondary_perturbations=True,
                max_iterations=3,
                beta_schedule=(1.0, 2.0),
            )
        )
        out = solve_topology_optimization(spec)
        assert out.metrics.max_cg_rel_residual < 1e-3
        # Each iteration has 1 primary channel + 2 orthogonal perturbation channels -> 3 calls
        assert len(recorded_rtols) >= 3
        primary_rtol = recorded_rtols[0]
        pert_rtol = recorded_rtols[1]
        assert pert_rtol > primary_rtol * 2.0
        assert pert_rtol <= 5e-4

    def test_recalibrated_eta_matches_benchmark_scale_and_symmetry(self) -> None:
        # 19.6k-voxel PETG-CF 2-load-case problem matching real v002 scale
        base = _symmetric_bridge_spec(
            domain_mm=(104.0, 136.0, 24.0),
            voxel_size_mm=2.4,
            material_id="petg_cf",
            max_iterations=55,
            symmetry_x=False,
        )
        base["min_member_size_mm"] = 3.6
        base["load_cases"].append(
            {
                "name": "second_load",
                "region": {
                    "kind": "box",
                    "min_mm": [20.0, 20.0, 24.0],
                    "max_mm": [30.0, 30.0, 24.0],
                },
                "force_n": [0.0, -25.0, 0.0],
            }
        )
        spec_new = TopOptSpec.model_validate(base)
        grid_new = compute_voxel_grid(spec_new)
        est_new = estimate_solve_time_s(spec_new, grid_new)
        # Old formula predicted 72.8 s vs 310.3 s actual; recalibrated ~150-230 s for fast defaults
        assert 130.0 <= est_new <= 260.0

        legacy = dict(base)
        legacy["amg_rebuild_interval"] = 5
        legacy["cg_rtol_end"] = 1e-6
        spec_legacy = TopOptSpec.model_validate(legacy)
        est_legacy = estimate_solve_time_s(spec_legacy, compute_voxel_grid(spec_legacy))
        assert est_legacy > est_new * 1.4
        assert 260.0 <= est_legacy <= 420.0

        # Symmetry halves effective solve voxels -> lower ETA
        sym_base = dict(base)
        sym_base["domain_mm"] = [105.6, 134.4, 24.0]  # even nx=44, ny=56
        sym_base["symmetry_x"] = False
        spec_full = TopOptSpec.model_validate(sym_base)
        sym_base["symmetry_x"] = True
        spec_half = TopOptSpec.model_validate(sym_base)
        assert estimate_solve_time_s(spec_half, compute_voxel_grid(spec_half)) < (
            0.65 * estimate_solve_time_s(spec_full, compute_voxel_grid(spec_full))
        )

    def test_timeout_cap_clamped_below_mcp_wall_and_passes_max_wall_s(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert TOPOPT_MAX_TIMEOUT_S == 155
        assert TOPOPT_DEFAULT_TIMEOUT_S == 145

        seen_timeouts: list[int] = []
        seen_cmds: list[list[str]] = []

        def _fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(list(args[0]))
            seen_timeouts.append(int(kwargs["timeout"]))
            return subprocess.CompletedProcess(args[0], 0, stdout='{"ok": true}\n', stderr="")

        monkeypatch.setattr("harness.mcp.tools_topopt.subprocess.run", _fake_run)
        spec_file = tmp_path / "spec.json"
        spec_file.write_text("{}", encoding="utf-8")

        _run_topopt_worker_subprocess(
            repo_root=tmp_path,
            spec_file=spec_file,
            out_dir=tmp_path,
            mode="solve",
            export_iteration_artifacts=False,
            timeout_s=120,
        )
        _run_topopt_worker_subprocess(
            repo_root=tmp_path,
            spec_file=spec_file,
            out_dir=tmp_path,
            mode="solve",
            export_iteration_artifacts=False,
            timeout_s=999,
        )
        assert seen_timeouts == [120, 155]
        assert "--max-wall-s" in seen_cmds[0]
        assert seen_cmds[0][seen_cmds[0].index("--max-wall-s") + 1] == "105.0"
        assert "--max-wall-s" in seen_cmds[1]
        assert seen_cmds[1][seen_cmds[1].index("--max-wall-s") + 1] == "140.0"


# ---------------------------------------------------------------------------
# Task 3: True Half-Domain & Quarter-Domain Symmetry FEM
# ---------------------------------------------------------------------------
class TestTrueSymmetryDomainFEM:
    """Verify exact half/quarter FEM physics, DOF reduction, voxel relief, and safe fallbacks."""

    def test_mirrored_cone_filter_and_langelaar_adjoint_exactness(self) -> None:
        spec_full = TopOptSpec.model_validate(_symmetric_bridge_spec(domain_mm=(16.0, 12.0, 8.0)))
        grid_full = compute_voxel_grid(spec_full)
        spec_half = TopOptSpec.model_validate(_symmetric_bridge_spec(domain_mm=(8.0, 6.0, 8.0)))
        grid_quarter = compute_voxel_grid(spec_half)

        rng = np.random.default_rng(123)
        rho_q = rng.uniform(0.1, 0.9, size=(grid_quarter.nx, grid_quarter.ny, grid_quarter.nz))
        rho_x = np.concatenate([rho_q, rho_q[::-1, :, :]], axis=0)
        rho_full = np.concatenate([rho_x, rho_x[:, ::-1, :]], axis=1)

        w_full = build_cone_filter(grid_full, 3.0)
        w_q = build_cone_filter(grid_quarter, 3.0, sym_hi_x=True, sym_hi_y=True)
        filt_full = (w_full @ rho_full.ravel()).reshape(grid_full.nx, grid_full.ny, grid_full.nz)
        filt_q = (w_q @ rho_q.ravel()).reshape(grid_quarter.nx, grid_quarter.ny, grid_quarter.nz)
        assert np.allclose(filt_q, filt_full[: grid_quarter.nx, : grid_quarter.ny, :], atol=1e-13)

        # Finite-difference verification of mirrored-boundary Langelaar adjoint
        weights = rng.normal(size=rho_q.shape)
        xi_q, cache = langelaar_overhang_forward(rho_q, sym_hi_x=True, sym_hi_y=True)
        xi_full_ref, _ = langelaar_overhang_forward(rho_full)
        assert np.allclose(xi_q, xi_full_ref[: grid_quarter.nx, : grid_quarter.ny, :], atol=1e-13)

        grad_an = langelaar_overhang_adjoint(weights, cache)
        eps = 1e-6
        for coord in (
            (grid_quarter.nx - 1, grid_quarter.ny - 1, 0),
            (grid_quarter.nx - 1, grid_quarter.ny - 1, 2),
            (grid_quarter.nx - 1, 1, 1),
            (1, grid_quarter.ny - 1, 2),
        ):
            plus = rho_q.copy()
            minus = rho_q.copy()
            plus[coord] += eps
            minus[coord] -= eps
            fp = float(
                np.sum(
                    weights * langelaar_overhang_forward(plus, sym_hi_x=True, sym_hi_y=True)[0]
                )
            )
            fm = float(
                np.sum(
                    weights * langelaar_overhang_forward(minus, sym_hi_x=True, sym_hi_y=True)[0]
                )
            )
            fd = (fp - fm) / (2.0 * eps)
            assert abs(grad_an[coord] - fd) / max(1.0, abs(fd)) < 1e-6

    @pytest.mark.parametrize("pert", [False, True])
    def test_half_and_quarter_domain_fem_match_full_reference_with_reduced_dofs(
        self, pert: bool
    ) -> None:
        pytest.importorskip("pyamg")
        out_full = solve_topology_optimization(
            TopOptSpec.model_validate(
                _symmetric_bridge_spec(
                    symmetry_x=False,
                    symmetry_y=False,
                    inject_secondary_perturbations=pert,
                )
            )
        )
        out_hx = solve_topology_optimization(
            TopOptSpec.model_validate(
                _symmetric_bridge_spec(
                    symmetry_x=True,
                    symmetry_y=False,
                    inject_secondary_perturbations=pert,
                )
            )
        )
        out_hy = solve_topology_optimization(
            TopOptSpec.model_validate(
                _symmetric_bridge_spec(
                    symmetry_x=False,
                    symmetry_y=True,
                    inject_secondary_perturbations=pert,
                )
            )
        )
        out_q = solve_topology_optimization(
            TopOptSpec.model_validate(
                _symmetric_bridge_spec(
                    symmetry_x=True,
                    symmetry_y=True,
                    inject_secondary_perturbations=pert,
                )
            )
        )

        assert out_full.symmetry_axes_reduced == ()
        assert out_hx.symmetry_axes_reduced == ("X",)
        assert out_hy.symmetry_axes_reduced == ("Y",)
        assert out_q.symmetry_axes_reduced == ("X", "Y")

        # Strict DOF reduction (~2x for half-domain, ~3.4-4x for quarter-domain)
        assert out_hx.fem_dof_count < int(out_full.fem_dof_count * 0.60)
        assert out_hy.fem_dof_count < int(out_full.fem_dof_count * 0.60)
        assert out_q.fem_dof_count < int(out_full.fem_dof_count * 0.35)

        # Exact symmetry of mirrored full-domain density fields
        assert np.allclose(out_hx.xi, out_hx.xi[::-1, :, :], atol=1e-12)
        assert np.allclose(out_hy.xi, out_hy.xi[:, ::-1, :], atol=1e-12)
        assert np.allclose(out_q.xi, out_q.xi[::-1, :, :], atol=1e-12)
        assert np.allclose(out_q.xi, out_q.xi[:, ::-1, :], atol=1e-12)

        # Exact physics match against full-domain reference
        for reduced in (out_hx, out_hy, out_q):
            assert reduced.metrics.final_compliance == pytest.approx(
                out_full.metrics.final_compliance, rel=1e-3
            )
            assert float(np.mean(np.abs(reduced.xi - out_full.xi))) < 1e-3

    def test_symmetry_voxel_relief_and_incompatible_bc_safe_fallback(self) -> None:
        pytest.importorskip("pyamg")
        # 1. Voxel-cap relief: 16x16x10 = 2,560 > 2,000, but half-X = 1,280 <= 2,000
        with pytest.raises(Exception, match="exceeds max_voxels"):
            TopOptSpec.model_validate(
                _symmetric_bridge_spec(
                    domain_mm=(32.0, 32.0, 20.0),
                    voxel_size_mm=2.0,
                    max_voxels=2000,
                    symmetry_x=False,
                )
            )
        spec_relief = TopOptSpec.model_validate(
            _symmetric_bridge_spec(
                domain_mm=(32.0, 32.0, 20.0),
                voxel_size_mm=2.0,
                max_voxels=2000,
                symmetry_x=True,
            )
        )
        assert compute_voxel_grid(spec_relief).active_voxels == 2560

        # 2. Asymmetric fixed_regions + symmetry_x -> clean fallback to full-domain with warning
        asym = _symmetric_bridge_spec(
            domain_mm=(20.0, 12.0, 8.0),
            symmetry_x=True,
            max_iterations=3,
            beta_schedule=(1.0,),
            inject_secondary_perturbations=False,
        )
        asym["fixed_regions"] = [
            {
                "name": "left_only_wall",
                "region": {
                    "kind": "box",
                    "min_mm": [0.0, 0.0, 0.0],
                    "max_mm": [0.0, 12.0, 8.0],
                },
                "axes": [True, True, True],
            }
        ]
        out_asym = solve_topology_optimization(TopOptSpec.model_validate(asym))
        assert out_asym.symmetry_axes_reduced == ()
        assert out_asym.fem_dof_count == out_asym.grid.dof_count
        assert any("not symmetric across the X mid-plane" in w for w in out_asym.warnings)

        # 3. Odd nx + symmetry_x -> clean fallback with warning
        odd = _symmetric_bridge_spec(
            domain_mm=(18.0, 12.0, 8.0),  # nx=9 (odd)
            symmetry_x=True,
            max_iterations=3,
            beta_schedule=(1.0,),
            inject_secondary_perturbations=False,
        )
        out_odd = solve_topology_optimization(TopOptSpec.model_validate(odd))
        assert out_odd.symmetry_axes_reduced == ()
        assert any("must be even" in w for w in out_odd.warnings)

        # 4. Overhang along +X conflicts with symmetry_x -> clean fallback with warning
        x_build = _symmetric_bridge_spec(
            domain_mm=(16.0, 12.0, 8.0),
            symmetry_x=True,
            overhang_filter=True,
            build_direction="+X",
            max_iterations=3,
            beta_schedule=(1.0,),
            inject_secondary_perturbations=False,
        )
        out_xb = solve_topology_optimization(TopOptSpec.model_validate(x_build))
        assert out_xb.symmetry_axes_reduced == ()
        assert any("breaks X reflection symmetry" in w for w in out_xb.warnings)


# ---------------------------------------------------------------------------
# Task 4: CAD-aware MeshRegion & wired keep_in/keep_out/non_design_step_path
# ---------------------------------------------------------------------------
class TestMeshRegionAndHybridPipeline:
    """Verify MeshRegion STL/3MF/STEP masking and end-to-end keep-in/keep-out/STEP wiring."""

    def test_mesh_region_supports_stl_3mf_step_and_preserves_cold_import_hygiene(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("pyamg")
        # 1. Generate real build123d STEP, binary STL, and 3MF region fixtures
        # Fixed mount block at X in [0, 4], Y in [0, 12], Z in [0, 10] -> 3MF
        fixed_box = trimesh.creation.box(extents=(4.0, 12.0, 10.0))
        fixed_box.apply_translation((2.0, 6.0, 5.0))
        fixed_3mf = export_mesh_iteration_artifacts(
            fixed_box, tmp_path / "fixed_export", seat_on_bed=False, center_xy=False
        ).threemf_path

        # Keep-in solid pad at X in [0, 6], Y in [0, 12], Z in [0, 10] -> STL
        solid_box = trimesh.creation.box(extents=(6.0, 12.0, 10.0))
        solid_box.apply_translation((3.0, 6.0, 5.0))
        solid_stl = tmp_path / "keep_in_pad.stl"
        solid_box.export(str(solid_stl))

        # Keep-out cylinder at center (16, 6, 5), R=3.5, H=12 -> build123d STEP
        void_step = tmp_path / "void_hole.step"
        cyl_solid = bd.Pos(16.0, 6.0, 5.0) * bd.Cylinder(radius=3.5, height=12.0)
        bd.export_step(cyl_solid, str(void_step))

        # Pure-Python MeshRegion bounds probing works on all 3 formats
        r_3mf = MeshRegion(mesh_path=str(fixed_3mf))
        r_stl = MeshRegion(mesh_path=str(solid_stl))
        r_step = MeshRegion(mesh_path=str(void_step))
        assert r_3mf.bounds_mm()[1][0] == pytest.approx(4.0, abs=1e-2)
        assert r_stl.bounds_mm()[1][0] == pytest.approx(6.0, abs=1e-2)
        assert r_step.bounds_mm()[0][0] == pytest.approx(12.5, abs=0.2)

        # Solve real cantilever using MeshRegion for fixed_regions, passive_solid, and passive_void
        spec = TopOptSpec.model_validate(
            {
                "domain_mm": [24.0, 12.0, 10.0],
                "voxel_size_mm": 2.0,
                "material_id": "pla_basic",
                "min_member_size_mm": 2.4,
                "volume_fraction": 0.45,
                "overhang_filter": True,
                "build_direction": "+Z",
                "fixed_regions": [
                    {
                        "name": "cad_mount",
                        "region": {"kind": "mesh", "mesh_path": str(fixed_3mf)},
                        "axes": [True, True, True],
                    }
                ],
                "load_cases": [
                    {
                        "name": "tip_down",
                        "region": {
                            "kind": "box",
                            "min_mm": [22.0, 3.0, 0.0],
                            "max_mm": [24.0, 9.0, 4.0],
                        },
                        "force_n": [0.0, 0.0, -40.0],
                    }
                ],
                "passive_solid": [
                    {
                        "name": "cad_flange",
                        "region": {"kind": "mesh", "mesh_path": str(solid_stl)},
                    }
                ],
                "passive_void": [
                    {
                        "name": "cad_bore",
                        "region": {"kind": "mesh", "mesh_path": str(void_step)},
                    }
                ],
                "max_iterations": 8,
                "beta_schedule": [1.0, 2.0, 4.0],
            }
        )
        out = solve_topology_optimization(spec)
        assert int(np.sum(out.passive_solid_mask)) > 0
        assert int(np.sum(out.passive_void_mask)) > 0
        assert out.metrics.keep_in_satisfaction >= 0.99
        assert float(np.max(out.xi[out.passive_void_mask])) == pytest.approx(0.0, abs=1e-9)

        # Cold-import hygiene: harness.topopt.spec MUST still leak zero heavy modules
        script = (
            "import json, sys\n"
            "import harness.topopt.spec\n"
            "bad = ('OCP', 'build123d', 'PIL', 'pyamg', 'mcubes', 'scipy', 'numpy', "
            "'trimesh', 'manifold3d')\n"
            "leaked = sorted({\n"
            "    b for b in bad if any(m == b or m.startswith(b + '.') for m in sys.modules)\n"
            "})\n"
            "print(json.dumps(leaked))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script], capture_output=True, text=True, check=True
        )
        assert json.loads(proc.stdout.strip()) == []

    def test_mcp_tool_wires_keep_in_keep_out_non_design_step_and_blocks_escape(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("pyamg")
        pytest.importorskip("mcubes")
        proj_dir = create_project(
            slug="hybrid-wiring",
            goal="Hybrid CAD + TopOpt bracket",
            repo_root=tmp_path,
            date_str="2026-12-09",
        )
        html_file = _make_studio_html(tmp_path)

        # Create real CAD interface meshes & archival STEP inside project dir
        cad_dir = proj_dir / "cad_inputs"
        cad_dir.mkdir(parents=True)

        # Keep-in boss extending to X=26 mm (beyond 24 mm TopOpt domain)
        boss_tm = trimesh.creation.box(extents=(6.0, 12.0, 10.0))
        boss_tm.apply_translation((23.0, 6.0, 5.0))
        boss_stl = cad_dir / "keep_in_boss.stl"
        boss_tm.export(str(boss_stl))

        # Keep-out vertical bolt hole cylinder through the keep-in boss at (23, 6)
        hole_tm = trimesh.creation.cylinder(radius=2.2, height=16.0, sections=32)
        hole_tm.apply_translation((23.0, 6.0, 5.0))
        hole_stl = cad_dir / "bolt_hole.stl"
        hole_tm.export(str(hole_stl))

        nd_step = cad_dir / "mounting_interfaces.step"
        nd_bytes = b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"
        nd_step.write_bytes(nd_bytes)

        spec_dict = _symmetric_bridge_spec(
            domain_mm=(24.0, 12.0, 10.0),
            voxel_size_mm=2.0,
            max_iterations=8,
            beta_schedule=(1.0, 2.0, 4.0),
            inject_secondary_perturbations=False,
        )

        with create_mcp_server(
            repo_root=tmp_path,
            adapter=MockP2SAdapter(),
            studio_html_path=html_file,
        ) as server:
            # Path traversal attempt must fail closed BEFORE allocating any iteration
            esc_res = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=spec_dict,
                mode="solve",
                preview_approved=True,
                keep_in_meshes=["../../../etc/passwd"],
            )
            assert esc_res.isError is True
            assert esc_res.structuredContent is not None
            assert esc_res.structuredContent["error"] == "invalid_topopt_input_path"
            assert load_project_state(proj_dir).iterations == []

            # Stage 1 preview
            prev_res = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=spec_dict,
                mode="preview",
            )
            assert prev_res.isError is False, prev_res.structuredContent

            # Stage 2 solve with project-relative keep_in, keep_out, and non_design_step_path
            solve_res = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=spec_dict,
                mode="solve",
                preview_approved=True,
                iteration="v001",
                export_iteration_artifacts=True,
                keep_in_meshes=["cad_inputs/keep_in_boss.stl"],
                keep_out_meshes=["cad_inputs/bolt_hole.stl"],
                non_design_step_path="cad_inputs/mounting_interfaces.step",
                timeout_s=120,
            )
            assert solve_res.isError is False, solve_res.structuredContent
            v1_dir = proj_dir / "iterations" / "v001"
            assert (v1_dir / "non_design.step").is_file()
            assert sha256_file(v1_dir / "non_design.step") == sha256_file(nd_step)

            # Verify keep-in boss extended X to ~26 mm AND bolt hole subtracted at (23, 6)
            merged_tm = trimesh.load(str(v1_dir / IterationFiles.MODEL_STL), force="mesh")
            assert isinstance(merged_tm, trimesh.Trimesh)
            assert float(merged_tm.bounds[1][0]) == pytest.approx(26.0, abs=0.15)
            _, mf, _, is_mf, _ = build_manifold_with_repair(merged_tm)
            assert mf is not None and is_mf
            mid_slice = cross_section_to_shapely(mf.slice(5.0))
            from shapely.geometry import Point

            assert not mid_slice.contains(Point(23.0, 6.0))
            # Solid boss material remains outside the R=2.2 hole at (25.5, 6.0)
            assert mid_slice.contains(Point(25.5, 6.0))


# ---------------------------------------------------------------------------
# Task 5: Readable bc_preview.png layout & mechanical Stage 1 preview gate
# ---------------------------------------------------------------------------
class TestPreviewReadabilityAndStage1Gate:
    """Verify bc_preview.png layout fixes and mechanical preview_approved MCP gate."""

    def test_word_boundary_fit_and_collision_free_callout_placement(self) -> None:
        img = Image.new("RGBA", (800, 500), (15, 17, 23, 255))
        draw = ImageDraw.Draw(img, "RGBA")
        font = _load_font(12)

        # Word-boundary truncation never chops mid-word on snake_case identifiers
        fitted = _fit_text_word_boundary(draw, "dispenser_tube_pass_through", font, 120.0)
        assert fitted.endswith("…")
        assert fitted in {"dispenser_tube…", "dispenser…"}

        # 10 overlapping anchors on a narrow Right View strip must place with ZERO pairwise overlap
        bounds = (16.0, 44.0, 770.0, 460.0)
        dom_box = (80.0, 210.0, 700.0, 280.0)
        placed: list[tuple[float, float, float, float]] = []
        tags = [
            ("L1 36N", (120.0, 245.0), True),
            ("L2 22N", (640.0, 245.0), True),
            ("S1 [XYZ]", (550.0, 245.0), True),
            ("S2 [XYZ]", (210.0, 245.0), True),
            ("V1", (390.0, 245.0), False),
            ("V2", (150.0, 245.0), False),
            ("K1", (560.0, 245.0), False),
            ("K2", (220.0, 245.0), False),
            ("K3", (630.0, 245.0), False),
            ("K4", (165.0, 245.0), False),
        ]
        for label, anchor, def_top in tags:
            _place_callout_pill(
                draw,
                anchor,
                label,
                (239, 68, 68, 255),
                font,
                bounds,
                dom_box,
                placed,
                default_top=def_top,
            )

        assert len(placed) == 10
        for i, b in enumerate(placed):
            assert b[0] >= bounds[0] - 1e-6 and b[2] <= bounds[2] + 1e-6
            assert b[1] >= bounds[1] - 1e-6 and b[3] <= bounds[3] + 1e-6
            for j in range(i + 1, len(placed)):
                assert not _boxes_overlap(b, placed[j], pad=0.0)

    def test_dense_bc_preview_renders_clean_png_with_mesh_region(self, tmp_path: Path) -> None:
        mesh_stl = tmp_path / "boss.stl"
        b = trimesh.creation.box(extents=(10.0, 20.0, 20.0))
        b.apply_translation((5.0, 60.0, 10.0))
        b.export(str(mesh_stl))

        spec = TopOptSpec.model_validate(
            {
                "domain_mm": [104.0, 136.0, 24.0],
                "voxel_size_mm": 2.4,
                "material_id": "petg_cf",
                "min_member_size_mm": 3.6,
                "volume_fraction": 0.36,
                "fixed_regions": [
                    {
                        "name": "wall_bolt_upper",
                        "region": {"kind": "box", "min_mm": [0, 104, 0], "max_mm": [5, 128, 24]},
                    },
                    {
                        "name": "wall_bolt_lower",
                        "region": {"kind": "box", "min_mm": [0, 14, 0], "max_mm": [5, 38, 24]},
                    },
                ],
                "load_cases": [
                    {
                        "name": "flexi_leash_hang",
                        "region": {"kind": "box", "min_mm": [44, 6, 2], "max_mm": [62, 20, 22]},
                        "force_n": [10.0, -35.0, 0.0],
                    },
                    {
                        "name": "top_shelf_load",
                        "region": {"kind": "box", "min_mm": [64, 124, 2], "max_mm": [96, 136, 22]},
                        "force_n": [0.0, -22.0, 0.0],
                    },
                ],
                "passive_solid": [
                    {
                        "name": "cad_mount_boss",
                        "region": {"kind": "mesh", "mesh_path": str(mesh_stl)},
                    }
                ],
                "passive_void": [
                    {
                        "name": "dispenser_tube_pass_through",
                        "region": {
                            "kind": "cylinder",
                            "center_mm": [50.0, 68.0, 12.0],
                            "axis": "z",
                            "radius_mm": 24.0,
                            "height_mm": 26.0,
                        },
                    }
                ],
            }
        )
        grid = compute_voxel_grid(spec)
        out_png = tmp_path / "dense_bc_preview.png"
        render_bc_preview(spec, grid, out_png)
        assert validate_png_bytes(out_png.read_bytes()) == (1600, 1000)

    def test_stage1_preview_gate_and_compact_mcp_input_schema(self, tmp_path: Path) -> None:
        proj_dir = create_project(
            slug="stage1-gate",
            goal="Stage 1 preview gate check",
            repo_root=tmp_path,
            date_str="2026-12-09",
        )
        html_file = _make_studio_html(tmp_path)
        spec_dict = _symmetric_bridge_spec(
            domain_mm=(20.0, 12.0, 8.0),
            max_iterations=4,
            beta_schedule=(1.0, 2.0),
        )

        with create_mcp_server(
            repo_root=tmp_path,
            adapter=MockP2SAdapter(),
            studio_html_path=html_file,
        ) as server:
            # Unapproved solve fails closed BEFORE allocating any iteration
            blocked = tool_run_topology_optimization(
                server,
                project_id=proj_dir.name,
                spec=spec_dict,
                mode="solve",
            )
            assert blocked.isError is True
            assert blocked.structuredContent is not None
            assert blocked.structuredContent["error"] == "preview_approval_required"
            assert "bc_preview.png" in blocked.structuredContent["message"]
            assert load_project_state(proj_dir).iterations == []

            # Inspect MCP tool inputSchema: typed mode/preview_approved, compact spec
            tools = asyncio.run(server.list_tools())
            topopt_tool = next(t for t in tools if t.name == "run_topology_optimization")
            schema = topopt_tool.inputSchema
            assert len(json.dumps(schema)) < 5_000
            props = schema["properties"]
            assert props["spec"]["type"] == "object"
            assert "$defs" not in schema
            assert props["mode"]["enum"] == ["preview", "solve"]
            assert props["preview_approved"]["type"] == "boolean"
            assert props["preview_approved"]["default"] is False
            assert props["timeout_s"]["default"] == TOPOPT_DEFAULT_TIMEOUT_S
            assert "keep_in_meshes" in props
            assert "keep_out_meshes" in props
            assert "non_design_step_path" in props
