"""Tests for 1-step static orthotropic FEA, TopOptMetrics backfill, SDF collar, and MCP tool."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from PIL import Image
from pydantic import ValidationError

from harness.config import IterationFiles
from harness.io_atomic import validate_png_bytes
from harness.mcp.tools_topopt import (
    handle_run_structural_fea,
    register_structural_fea_tool,
)
from harness.mcp_server import create_mcp_server
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import create_project, lock_iteration, next_iteration
from harness.topopt.spec import (
    PostprocessOptions,
    TopOptDependencyError,
    TopOptMetrics,
    TopOptSpec,
    compute_voxel_grid,
)


def _make_studio_html(repo_root: Path) -> Path:
    html_file = repo_root / "studio" / "dist" / "index.html"
    html_file.parent.mkdir(parents=True, exist_ok=True)
    html_file.write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")
    return html_file


def _cantilever_mesh(
    length_x: float = 60.0,
    width_y: float = 12.0,
    height_z: float = 12.0,
) -> trimesh.Trimesh:
    """Create a watertight cantilever beam spanning [0, L] x [0, b] x [0, h]."""
    tm = trimesh.creation.box(extents=(length_x, width_y, height_z))
    tm.apply_translation((0.5 * length_x, 0.5 * width_y, 0.5 * height_z))
    assert isinstance(tm, trimesh.Trimesh)
    return tm


def _cantilever_bcs(
    *,
    length_x: float = 60.0,
    width_y: float = 12.0,
    height_z: float = 12.0,
    tip_force_z: float = -20.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fixed = [
        {
            "name": "root_clamp",
            "region": {
                "kind": "box",
                "min_mm": [0.0, 0.0, 0.0],
                "max_mm": [0.0, width_y, height_z],
            },
            "axes": [True, True, True],
        }
    ]
    loads = [
        {
            "name": "tip_down",
            "region": {
                "kind": "box",
                "min_mm": [length_x - 0.5, 0.0, 0.0],
                "max_mm": [length_x, width_y, height_z],
            },
            "force_n": [0.0, 0.0, tip_force_z],
            "weight": 1.0,
        }
    ]
    return fixed, loads


# ---------------------------------------------------------------------------
# 1. Clean-start hygiene & schema validation (runs WITHOUT --extra topopt!)
# ---------------------------------------------------------------------------
class TestFeaCleanStartAndSchemas:
    """Verify zero cold-import leakage, pyamg dependency guard, and schema bounds."""

    def test_zero_cold_import_leakage_for_fea_and_topopt(self) -> None:
        script = (
            "import json, sys\n"
            "import harness.topopt\n"
            "import harness.topopt.spec\n"
            "import harness.topopt.fea_check\n"
            "import harness.mcp.tools_topopt\n"
            "forbidden = ('pyamg', 'mcubes', 'OCP', 'build123d')\n"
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
        assert json.loads(proc.stdout.strip()) == []

    def test_missing_pyamg_raises_topopt_dependency_error_cleanly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import harness.topopt.fea_check as fea_mod

        def _fail_pyamg() -> Any:
            raise TopOptDependencyError("pyamg")

        monkeypatch.setattr(fea_mod, "_import_pyamg", _fail_pyamg)
        beam = _cantilever_mesh()
        fixed, loads = _cantilever_bcs()
        with pytest.raises(TopOptDependencyError, match="uv sync --extra topopt") as exc_info:
            fea_mod.run_structural_fea(
                mesh_or_path=beam,
                fixed_regions=fixed,
                load_cases=loads,
                material="pla_basic",
            )
        assert "pyamg" in exc_info.value.missing

    def test_postprocess_options_and_smooth_collar_bounds(self) -> None:
        opts = PostprocessOptions(smooth_interface_transition_mm=3.5)
        assert opts.smooth_interface_transition_mm == pytest.approx(3.5)
        with pytest.raises(ValidationError):
            PostprocessOptions(smooth_interface_transition_mm=-0.1)
        with pytest.raises(ValidationError):
            PostprocessOptions(smooth_interface_transition_mm=10.5)

        fixed, loads = _cantilever_bcs(length_x=24.0, width_y=12.0, height_z=12.0)
        spec = TopOptSpec.model_validate(
            {
                "domain_mm": [24.0, 12.0, 12.0],
                "voxel_size_mm": 2.0,
                "fixed_regions": fixed,
                "load_cases": loads,
                "smooth_interface_transition_mm": 4.0,
            }
        )
        assert spec.smooth_interface_transition_mm == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 2. Analytical Cantilever Beam Validation & Orthotropic Z-Tension vs XY Check
# ---------------------------------------------------------------------------
class TestStaticOrthotropicFeaPhysics:
    """Validate 1-step static orthotropic H8 FEA against Euler-Bernoulli beam theory."""

    def test_cantilever_analytical_displacement_stress_and_z_tension_vs_xy(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("pyamg")
        from harness.topopt.fea_check import run_structural_fea

        length_mm, width_mm, height_mm = 60.0, 12.0, 12.0
        force_n = 20.0
        beam = _cantilever_mesh(length_mm, width_mm, height_mm)
        fixed, loads = _cantilever_bcs(
            length_x=length_mm,
            width_y=width_mm,
            height_z=height_mm,
            tip_force_z=-force_n,
        )

        # Euler-Bernoulli analytical reference for PLA Basic (E_xy = 3200 MPa)
        e_xy = 3200.0
        inertia = width_mm * (height_mm**3) / 12.0
        delta_eb_mm = (force_n * (length_mm**3)) / (3.0 * e_xy * inertia)  # ~0.2604 mm
        sigma_surface_eb = (6.0 * force_n * length_mm) / (width_mm * (height_mm**2))  # ~4.167 MPa

        heatmap_file = tmp_path / "fea_heatmap.png"
        xy_res = run_structural_fea(
            mesh_or_path=beam,
            fixed_regions=fixed,
            load_cases=loads,
            material="pla_basic",
            build_direction="+Z",  # Bending stress sigma_xx is in-plane XY (allow = 35 MPa)
            voxel_size_mm=2.0,
            heatmap_path=heatmap_file,
        )
        rep = xy_res.report

        assert rep.verdict == "PASS"
        assert rep.elapsed_solve_s < 10.0
        # H8 voxel cantilever matches Euler-Bernoulli deflection & bending stress cleanly
        assert 0.65 * delta_eb_mm <= rep.max_displacement_mm <= 1.35 * delta_eb_mm
        assert 0.55 * sigma_surface_eb <= rep.max_sigma_xy_mpa <= 1.45 * sigma_surface_eb
        assert rep.max_von_mises_mpa >= 0.5 * sigma_surface_eb
        # Hotspot sits near the clamped root (X ~ 0)
        assert rep.hotspot_cad_mm[0] < 12.0
        assert rep.min_fos > 2.0

        # Verify rendered multi-view heatmap PNG
        assert heatmap_file.is_file()
        raw_png = heatmap_file.read_bytes()
        validate_png_bytes(raw_png)
        assert len(raw_png) > 15_000
        with Image.open(heatmap_file) as im:
            assert im.size == (1600, 1000)
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
            assert float(arr.std()) > 15.0

        # Now orient layers ALONG X (+X build direction) so cantilever bending tension pulls
        # across print layers (interlayer tension allow = 14 MPa instead of 35 MPa!).
        # Under 60 N tip load: surface bending ~ 12.5 MPa -> XY PASSES, Z-tension WARNS/FAILS!
        fixed_hi, loads_hi = _cantilever_bcs(
            length_x=length_mm,
            width_y=width_mm,
            height_z=height_mm,
            tip_force_z=-60.0,
        )
        res_xy_hi = run_structural_fea(
            mesh_or_path=beam,
            fixed_regions=fixed_hi,
            load_cases=loads_hi,
            material="pla_basic",
            build_direction="+Z",
            voxel_size_mm=2.0,
        )
        res_z_hi = run_structural_fea(
            mesh_or_path=beam,
            fixed_regions=fixed_hi,
            load_cases=loads_hi,
            material="pla_basic",
            build_direction="+X",
            voxel_size_mm=2.0,
        )
        assert res_z_hi.report.min_fos < res_xy_hi.report.min_fos
        assert res_z_hi.report.governing_failure_mode == "z_interlayer_tension"
        assert res_z_hi.report.max_sigma_z_mpa > 5.0
        assert res_z_hi.report.verdict in {"WARN", "FAIL"}

        # PETG-CF has weaker interlayer Z-tension allowable (11 MPa vs 14 MPa PLA) -> lower FoS
        res_cf_z = run_structural_fea(
            mesh_or_path=beam,
            fixed_regions=fixed_hi,
            load_cases=loads_hi,
            material="petg_cf",
            build_direction="+X",
            voxel_size_mm=2.0,
        )
        assert res_cf_z.report.allowables_mpa["sigma_z_allow_mpa"] == pytest.approx(11.0)
        assert res_cf_z.report.allowables_mpa["sigma_xy_allow_mpa"] == pytest.approx(40.0)
        assert res_cf_z.report.min_fos < res_z_hi.report.min_fos

        # Overload triggers deterministic FAIL (min_fos < 1.0)
        fixed_over, loads_over = _cantilever_bcs(
            length_x=length_mm,
            width_y=width_mm,
            height_z=height_mm,
            tip_force_z=-200.0,
        )
        res_fail = run_structural_fea(
            mesh_or_path=beam,
            fixed_regions=fixed_over,
            load_cases=loads_over,
            material="pla_basic",
            build_direction="+X",
            voxel_size_mm=2.0,
        )
        assert res_fail.report.min_fos < 1.0
        assert res_fail.report.verdict == "FAIL"

    def test_fea_accepts_direct_voxel_grid_input(self, tmp_path: Path) -> None:
        pytest.importorskip("pyamg")
        from harness.topopt.fea_check import run_structural_fea

        fixed, loads = _cantilever_bcs(
            length_x=24.0, width_y=8.0, height_z=8.0, tip_force_z=-15.0
        )
        spec = TopOptSpec.model_validate(
            {
                "domain_mm": [24.0, 8.0, 8.0],
                "voxel_size_mm": 2.0,
                "overhang_filter": False,
                "fixed_regions": fixed,
                "load_cases": loads,
            }
        )
        grid = compute_voxel_grid(spec)
        mask = np.ones((grid.nx, grid.ny, grid.nz), dtype=bool)
        heatmap = tmp_path / "voxel_fea_heatmap.png"

        res = run_structural_fea(
            voxel_mask=mask,
            grid=grid,
            fixed_regions=fixed,
            load_cases=loads,
            material="pla_basic",
            build_direction="+Z",
            heatmap_path=heatmap,
        )
        assert res.report.active_voxels == grid.nx * grid.ny * grid.nz
        assert res.report.max_displacement_mm > 0.0
        assert res.report.min_fos > 0.0
        assert heatmap.is_file()
        validate_png_bytes(heatmap.read_bytes())


# ---------------------------------------------------------------------------
# 3. TopOptMetrics min_fos / max_displacement_mm / max_sigma_z_mpa Backfill
# ---------------------------------------------------------------------------
class TestTopOptMetricsBackfill:
    """Verify solve_topology_optimization populates stress & displacement metrics."""

    @pytest.mark.parametrize("symmetry_y", [False, True])
    def test_solve_topology_optimization_populates_fos_and_displacement(
        self, symmetry_y: bool
    ) -> None:
        pytest.importorskip("pyamg")
        from harness.topopt.solver import solve_topology_optimization

        spec = TopOptSpec.model_validate(
            {
                "domain_mm": [24.0, 12.0, 12.0],
                "origin_mm": [0.0, 0.0, 0.0],
                "voxel_size_mm": 2.0,
                "material_id": "pla_basic",
                "min_member_size_mm": 2.4,
                "volume_fraction": 0.45,
                "overhang_filter": True,
                "build_direction": "+Z",
                "symmetry_y": symmetry_y,
                "fixed_regions": [
                    {
                        "name": "wall",
                        "region": {
                            "kind": "box",
                            "min_mm": [0.0, 0.0, 0.0],
                            "max_mm": [0.0, 12.0, 12.0],
                        },
                        "axes": [True, True, True],
                    }
                ],
                "load_cases": [
                    {
                        "name": "tip",
                        "region": {
                            "kind": "box",
                            "min_mm": [22.0, 4.0, 0.0],
                            "max_mm": [24.0, 8.0, 4.0],
                        },
                        "force_n": [0.0, 0.0, -40.0],
                        "weight": 1.0,
                    }
                ],
                "inject_secondary_perturbations": False,
                "max_iterations": 6,
                "beta_schedule": [1.0, 2.0, 4.0],
            }
        )
        out = solve_topology_optimization(spec)
        m = out.metrics
        assert m.min_fos is not None and m.min_fos > 0.0
        assert m.max_displacement_mm is not None and m.max_displacement_mm > 0.0
        assert m.max_sigma_z_mpa is not None and m.max_sigma_z_mpa >= 0.0

        # Round-trip JSON serialization through strict TopOptMetrics schema
        reloaded = TopOptMetrics.model_validate_json(m.model_dump_json())
        assert reloaded.min_fos == pytest.approx(m.min_fos)
        assert reloaded.max_displacement_mm == pytest.approx(m.max_displacement_mm)
        assert reloaded.max_sigma_z_mpa == pytest.approx(m.max_sigma_z_mpa)


# ---------------------------------------------------------------------------
# 4. SDF Interface Transition Collar (smooth_interface_transition_mm > 0)
# ---------------------------------------------------------------------------
class TestSdfInterfaceTransitionCollar:
    """Verify smooth-minimum SDF collar creates watertight manifold root fillets."""

    def test_smooth_interface_collar_adds_fillet_and_stays_watertight_manifold(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("mcubes")
        from harness.topopt.postprocess import postprocess_topopt_result

        # Domain: [0, 28] x [0, 16] x [0, 16] mm, pitch 2.0 mm -> 14 x 8 x 8
        spec = TopOptSpec.model_validate(
            {
                "domain_mm": [28.0, 16.0, 16.0],
                "origin_mm": [0.0, 0.0, 0.0],
                "voxel_size_mm": 2.0,
                "overhang_filter": False,
                "build_direction": "+Z",
                "fixed_regions": [
                    {
                        "name": "mount",
                        "region": {
                            "kind": "box",
                            "min_mm": [0.0, 0.0, 0.0],
                            "max_mm": [6.0, 16.0, 16.0],
                        },
                        "axes": [True, True, True],
                    }
                ],
                "load_cases": [
                    {
                        "name": "tip",
                        "region": {
                            "kind": "box",
                            "min_mm": [24.0, 5.0, 5.0],
                            "max_mm": [28.0, 11.0, 11.0],
                        },
                        "force_n": [0.0, 0.0, -30.0],
                    }
                ],
            }
        )
        grid = compute_voxel_grid(spec)

        # Synthetic organic strut along X centered in Y/Z meeting a wider CAD flange at X in [0, 6]
        xi = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.float64)
        xi[2:, 2:6, 2:6] = 1.0  # 8x8 mm central organic rib extending from X=4..28 mm

        keep_in_flange = trimesh.creation.box(extents=(6.0, 16.0, 16.0))
        keep_in_flange.apply_translation((3.0, 8.0, 8.0))

        # Keep-out bore through the CAD flange center at (3, 13, 8)
        keep_out_bore = trimesh.creation.cylinder(radius=1.8, height=20.0, sections=24)
        keep_out_bore.apply_translation((3.0, 13.0, 8.0))

        base_res = postprocess_topopt_result(
            xi,
            spec,
            grid,
            tmp_path / "base",
            keep_in_meshes=[keep_in_flange],
            keep_out_meshes=[keep_out_bore],
            smooth_interface_transition_mm=0.0,
        )
        collar_res = postprocess_topopt_result(
            xi,
            spec,
            grid,
            tmp_path / "collar",
            keep_in_meshes=[keep_in_flange],
            keep_out_meshes=[keep_out_bore],
            options=PostprocessOptions(smooth_interface_transition_mm=4.5),
        )

        assert base_res.is_watertight and base_res.is_manifold
        assert collar_res.is_watertight and collar_res.is_manifold
        assert collar_res.z_min_mm == pytest.approx(0.0, abs=1e-3)
        assert collar_res.component_count == 1

        # Smooth root fillet collar adds root transition volume without bloating whole domain
        base_vol = float(base_res.manifold.volume())
        collar_vol = float(collar_res.manifold.volume())
        assert collar_vol > base_vol + 25.0
        assert collar_vol < base_vol * 1.65

        # Keep-out bolt bore remains cleanly open in the CAD flange
        sl = collar_res.manifold.slice(8.0)
        from harness.mesh.slicing import cross_section_to_shapely

        poly = cross_section_to_shapely(sl)
        from shapely.geometry import Point

        assert not poly.contains(Point(3.0, 13.0))

    def test_smooth_interface_collar_does_not_bloat_overlapping_passive_solid_cad_mount(
        self, tmp_path: Path
    ) -> None:
        """Regression for #84: xi=1.0 inside CAD mount must NOT bloat exposed CAD faces or bores."""
        pytest.importorskip("mcubes")
        from shapely.geometry import Point

        from harness.mesh.slicing import cross_section_to_shapely
        from harness.topopt.postprocess import postprocess_topopt_result

        # Interior CAD mount [4..14] x [4..20] x [4..20] inside domain [0..44] x [0..24] x [0..24]
        spec = TopOptSpec.model_validate(
            {
                "domain_mm": [44.0, 24.0, 24.0],
                "origin_mm": [0.0, 0.0, 0.0],
                "voxel_size_mm": 2.0,
                "overhang_filter": False,
                "build_direction": "+Z",
                "fixed_regions": [
                    {
                        "name": "mount_back",
                        "region": {
                            "kind": "box",
                            "min_mm": [4.0, 4.0, 4.0],
                            "max_mm": [14.0, 20.0, 20.0],
                        },
                        "axes": [True, True, True],
                    }
                ],
                "load_cases": [
                    {
                        "name": "strut_tip",
                        "region": {
                            "kind": "box",
                            "min_mm": [40.0, 10.0, 10.0],
                            "max_mm": [44.0, 14.0, 14.0],
                        },
                        "force_n": [0.0, 0.0, -30.0],
                    }
                ],
                "passive_solid": [
                    {
                        "name": "cad_mount_zone",
                        "region": {
                            "kind": "box",
                            "min_mm": [4.0, 4.0, 4.0],
                            "max_mm": [14.0, 20.0, 20.0],
                        },
                    }
                ],
            }
        )
        grid = compute_voxel_grid(spec)

        # Realistic solver density field: xi = 1.0 BOTH inside CAD mount AND along organic strut
        xi = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.float64)
        xi[2:7, 2:10, 2:10] = 1.0  # [4..14] x [4..20] x [4..20] mm (passive_solid mount!)
        xi[7:21, 5:7, 5:7] = 1.0  # [14..42] x [10..14] x [10..14] mm (central organic strut!)

        # CAD keep-in mount with an un-voided through-bore at (8, 8) far from the strut root
        import manifold3d

        mount_mf = manifold3d.Manifold.cube((10.0, 16.0, 16.0), center=False).translate(
            (4.0, 4.0, 4.0)
        )
        bore_mf = manifold3d.Manifold.cylinder(20.0, 2.5, 2.5, circular_segments=32).translate(
            (8.0, 8.0, 2.0)
        )
        keep_in_mount = mount_mf - bore_mf

        base_res = postprocess_topopt_result(
            xi,
            spec,
            grid,
            tmp_path / "base_overlap",
            keep_in_meshes=[keep_in_mount],
            seat_on_bed=False,
            smooth_interface_transition_mm=0.0,
        )
        collar_res = postprocess_topopt_result(
            xi,
            spec,
            grid,
            tmp_path / "collar_overlap",
            keep_in_meshes=[keep_in_mount],
            seat_on_bed=False,
            smooth_interface_transition_mm=4.0,
        )

        assert collar_res.is_watertight and collar_res.is_manifold
        base_vol = float(base_res.manifold.volume())
        collar_vol = float(collar_res.manifold.volume())

        # Concave junction collar adds localized fillet material, NOT +40% global mount bloat
        assert collar_vol > base_vol + 20.0
        assert collar_vol < base_vol * 1.15

        # Outer backplate faces far from strut (X < 10 mm) must NOT bloat outward in X, Y, or Z
        base_verts = np.asarray(base_res.mesh.vertices, dtype=np.float64)
        col_verts = np.asarray(collar_res.mesh.vertices, dtype=np.float64)
        base_back = base_verts[base_verts[:, 0] < 9.5]
        col_back = col_verts[col_verts[:, 0] < 9.5]
        assert len(col_back) > 0
        assert float(col_back[:, 0].min()) == pytest.approx(float(base_back[:, 0].min()), abs=0.05)
        assert float(col_back[:, 1].min()) == pytest.approx(float(base_back[:, 1].min()), abs=0.05)
        assert float(col_back[:, 1].max()) == pytest.approx(float(base_back[:, 1].max()), abs=0.05)
        assert float(col_back[:, 2].min()) == pytest.approx(float(base_back[:, 2].min()), abs=0.05)
        assert float(col_back[:, 2].max()) == pytest.approx(float(base_back[:, 2].max()), abs=0.05)

        # Even at k=8 mm, backplate X/Y/Z bounds remain identical (zero global CAD bloat)
        collar8_res = postprocess_topopt_result(
            xi,
            spec,
            grid,
            tmp_path / "collar8_overlap",
            keep_in_meshes=[keep_in_mount],
            seat_on_bed=False,
            smooth_interface_transition_mm=8.0,
        )
        col8_verts = np.asarray(collar8_res.mesh.vertices, dtype=np.float64)
        b6 = base_verts[base_verts[:, 0] < 6.0]
        c8 = col8_verts[col8_verts[:, 0] < 6.0]
        assert len(c8) > 0
        assert float(c8[:, 0].min()) == pytest.approx(float(b6[:, 0].min()), abs=0.05)
        assert float(c8[:, 1].min()) == pytest.approx(float(b6[:, 1].min()), abs=0.05)
        assert float(c8[:, 1].max()) == pytest.approx(float(b6[:, 1].max()), abs=0.05)
        assert float(c8[:, 2].min()) == pytest.approx(float(b6[:, 2].min()), abs=0.05)
        assert float(c8[:, 2].max()) == pytest.approx(float(b6[:, 2].max()), abs=0.05)

        # Also verify the CAD mount's hollow bore stays un-shrunk at mid-Z (only voided in keep_in)
        # Note: passive_solid had xi=1 across bore, so test collar on a holed flange without solid
        # inside bore (realistic MeshRegion passive_solid) to verify bore preservation:
        xi_holed = xi.copy()
        from harness.topopt.solver import _grid_voxel_centers

        ctrs = _grid_voxel_centers(grid).reshape(grid.nx, grid.ny, grid.nz, 3)
        in_bore = ((ctrs[:, :, :, 0] - 8.0) ** 2 + (ctrs[:, :, :, 1] - 8.0) ** 2) <= 2.5**2
        xi_holed[in_bore] = 0.0
        holed_res = postprocess_topopt_result(
            xi_holed,
            spec,
            grid,
            tmp_path / "collar_holed",
            keep_in_meshes=[keep_in_mount],
            seat_on_bed=False,
            void_mask=in_bore,
            solid_mask=(xi_holed > 0.5) & (ctrs[:, :, :, 0] < 14.0),
            smooth_interface_transition_mm=4.0,
        )
        poly_holed = cross_section_to_shapely(holed_res.manifold.slice(12.0))
        assert not poly_holed.contains(Point(8.0, 8.0))
        assert not poly_holed.contains(Point(8.0 + 1.8, 8.0))

        # Hollow cylindrical flange (R_outer=10, R_bore=3) with overlapping xi=1.0 & NO void_mask:
        # k=6 mm must NOT bloat OD or shrink bore away from strut while adding root fillet volume.
        from shapely.geometry import LineString

        flange_mf = (
            manifold3d.Manifold.cylinder(8.0, 10.0, 10.0, circular_segments=48)
            - manifold3d.Manifold.cylinder(12.0, 3.0, 3.0, circular_segments=48).translate(
                (0.0, 0.0, -2.0)
            )
        ).translate((12.0, 12.0, 4.0))
        rad = np.hypot(ctrs[:, :, :, 0] - 12.0, ctrs[:, :, :, 1] - 12.0)
        xi_fl = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.float64)
        xi_fl[
            (rad <= 10.0)
            & (rad >= 3.0)
            & (ctrs[:, :, :, 2] >= 4.0)
            & (ctrs[:, :, :, 2] <= 12.0)
        ] = 1.0
        xi_fl[
            (ctrs[:, :, :, 0] >= 20.0)
            & (ctrs[:, :, :, 0] <= 42.0)
            & (ctrs[:, :, :, 1] >= 10.0)
            & (ctrs[:, :, :, 1] <= 14.0)
            & (ctrs[:, :, :, 2] >= 6.0)
            & (ctrs[:, :, :, 2] <= 10.0)
        ] = 1.0
        fl_base = postprocess_topopt_result(
            xi_fl,
            spec,
            grid,
            tmp_path / "flange_k0",
            keep_in_meshes=[flange_mf],
            seat_on_bed=False,
            smooth_interface_transition_mm=0.0,
        )
        fl_col = postprocess_topopt_result(
            xi_fl,
            spec,
            grid,
            tmp_path / "flange_k6",
            keep_in_meshes=[flange_mf],
            seat_on_bed=False,
            smooth_interface_transition_mm=6.0,
        )
        assert fl_col.is_watertight and fl_col.is_manifold
        assert float(fl_col.manifold.volume()) > float(fl_base.manifold.volume()) + 50.0
        ray = LineString([(12.0, 12.0), (0.0, 12.0)])
        seg_base = ray.intersection(cross_section_to_shapely(fl_base.manifold.slice(8.0)))
        seg_col = ray.intersection(cross_section_to_shapely(fl_col.manifold.slice(8.0)))
        xb = [float(c[0]) for c in seg_base.coords]
        xc = [float(c[0]) for c in seg_col.coords]
        assert (12.0 - min(xc)) == pytest.approx(10.0, abs=0.05)
        assert (12.0 - max(xc)) == pytest.approx(12.0 - max(xb), abs=0.05)


# ---------------------------------------------------------------------------
# 5. MCP Handler handle_run_structural_fea (in-process, sandbox, lock guard)
# ---------------------------------------------------------------------------
class TestMcpRunStructuralFea:
    """End-to-end tests for handle_run_structural_fea and register_structural_fea_tool."""

    def test_mcp_handle_run_structural_fea_inprocess_sandbox_and_lock_guard(
        self, tmp_path: Path
    ) -> None:
        pytest.importorskip("pyamg")
        proj_dir = create_project(
            slug="fea-bracket",
            goal="Validate cantilever bracket with 1-step static orthotropic FEA",
            repo_root=tmp_path,
            date_str="2026-12-10",
        )
        iter_dir = next_iteration(
            proj_dir,
            summary="Cantilever beam v001",
            material="pla_basic",
            repo_root=tmp_path,
        )
        beam = _cantilever_mesh(40.0, 10.0, 10.0)
        beam.export(str(iter_dir / IterationFiles.MODEL_STL))

        html_file = _make_studio_html(tmp_path)
        server = create_mcp_server(
            repo_root=tmp_path,
            studio_html_path=html_file,
            adapter=MockP2SAdapter(),
        )
        register_structural_fea_tool(server)

        fixed, loads = _cantilever_bcs(
            length_x=40.0, width_y=10.0, height_z=10.0, tip_force_z=-18.0
        )

        # 1. In-process execution
        res_inproc = handle_run_structural_fea(
            server,
            project_id=proj_dir.name,
            iteration="v001",
            fixed_regions=fixed,
            load_cases=loads,
            material="pla_basic",
            build_direction="+Z",
            voxel_size_mm=2.0,
            use_sandbox=False,
        )
        assert not res_inproc.isError
        payload = res_inproc.structuredContent
        assert isinstance(payload, dict)
        assert payload["ok"] is True
        assert payload["verdict"] == "PASS"
        assert payload["min_fos"] > 2.0
        assert payload["max_displacement_mm"] > 0.0
        assert payload["sandboxed"] is False
        assert payload["heatmap_path"] == "iterations/v001/fea_heatmap.png"
        assert (iter_dir / "fea_heatmap.png").is_file()
        assert (iter_dir / IterationFiles.RENDERS_DIR / "fea_heatmap.png").is_file()
        assert (iter_dir / "fea_report.json").is_file()
        validate_png_bytes((iter_dir / "fea_heatmap.png").read_bytes())

        # 2. Isolated OS-sandboxed subprocess execution
        res_sb = handle_run_structural_fea(
            server,
            project_id=proj_dir.name,
            iteration="v001",
            fixed_regions=fixed,
            load_cases=loads,
            material="petg_cf",
            build_direction="+X",
            voxel_size_mm=2.0,
            use_sandbox=True,
        )
        assert not res_sb.isError
        sb_payload = res_sb.structuredContent
        assert isinstance(sb_payload, dict)
        assert sb_payload["ok"] is True
        assert sb_payload["sandboxed"] is True
        assert sb_payload["material_id"] == "petg_cf"
        assert sb_payload["build_direction"] == "+X"
        assert sb_payload["allowables_mpa"]["sigma_z_allow_mpa"] == pytest.approx(11.0)
        validate_png_bytes((iter_dir / "fea_heatmap.png").read_bytes())

        # 3. Fail-closed lock guard on LOCKED iterations
        lock_iteration(proj_dir, "v001", reason="Approved for print")
        res_locked = handle_run_structural_fea(
            server,
            project_id=proj_dir.name,
            iteration="v001",
            fixed_regions=fixed,
            load_cases=loads,
            use_sandbox=False,
        )
        assert res_locked.isError
        assert isinstance(res_locked.structuredContent, dict)
        assert res_locked.structuredContent["error"] == "iteration_locked"
