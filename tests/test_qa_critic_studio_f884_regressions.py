"""Regression tests for f884 QA, Render Pack, MCP TextContent, Critic, and CircuitBreaker."""

from __future__ import annotations

import inspect
import json
import re
from pathlib import Path
from typing import Any

import build123d as bd
import numpy as np
import pytest
import trimesh
from PIL import Image
from shapely.geometry import box as shapely_box

from harness.breaker_cli import authorize_breaker_resume
from harness.cad_sandbox import run_cad_subprocess as real_run_cad_subprocess
from harness.contracts import (
    CeremonyTier,
    DecisionCard,
    Severity,
    SlicerQAReport,
    SlicerWarning,
    TrackType,
)
from harness.guards.circuit_breaker import (
    PROJECT_CUMULATIVE_MILESTONE,
    format_scoped_milestone,
)
from harness.io_atomic import sha256_file
from harness.mcp.tools_cad_qa import (
    CIRCUIT_BREAKER_FILENAME,
    handle_build_cad_iteration,
    handle_generate_render_pack,
    handle_get_iteration_evidence,
    handle_log_critic_review,
    handle_run_geometry_qa,
    handle_run_slicer_qa,
)
from harness.mcp.tools_project import (
    handle_create_project,
    handle_log_decision,
    handle_open_studio,
)
from harness.mcp_server import create_mcp_server
from harness.mesh.slicing import filter_persistent_thin_regions
from harness.printer.local_auth import CallbackLocalAuthVerifier
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import append_decision, create_project, get_iteration_dir, next_iteration
from harness.render.rasterizer import (
    compute_camera_basis,
    extract_mesh_face_colors_rgb,
    rasterize_mesh_view,
)
from harness.render.render_pack import RENDER_SHEET_NAMES, generate_render_pack
from harness.validators.geometry_checks import build_slice_heights
from harness.validators.geometry_qa import run_geometry_qa
from tests.factories import mcp_session, setup_isolated_workspace, write_dummy_studio_html

REPO_ROOT = Path(__file__).resolve().parents[1]


def _export_stl(shape: bd.Shape, path: Path) -> Path:
    bd.export_stl(shape, str(path))
    return path


def _make_server(tmp_path: Path) -> tuple[Path, Any]:
    """Create an isolated HarnessFastMCP instance backed by tmp_path."""
    repo = setup_isolated_workspace(tmp_path)
    html = write_dummy_studio_html(repo / "studio" / "dist" / "index.html")
    srv = create_mcp_server(
        repo_root=repo,
        adapter=MockP2SAdapter(),
        studio_html_path=html,
    )
    return repo, srv


def _first_text(res: Any) -> str:
    assert res.content, "Expected non-empty TextContent"
    first = res.content[0]
    return str(getattr(first, "text", ""))


def _structured(res: Any) -> dict[str, Any]:
    sc = res.structuredContent
    assert isinstance(sc, dict), f"Expected dict structuredContent, got {type(sc).__name__}"
    return sc


# ---------------------------------------------------------------------------
# 1. Centered Plate Bounds (OFF_CENTER_EXCEEDS_PLATE) & Canonical Cutter Zone
# ---------------------------------------------------------------------------
def test_off_center_exceeds_plate_and_small_first_quadrant_ok(tmp_path: Path) -> None:
    """First-quadrant 216x154x40 fails OFF_CENTER_EXCEEDS_PLATE; centered & small [0..20] pass."""
    off_center = bd.Box(
        216.0, 154.0, 40.0, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.MIN)
    )
    qa_off = run_geometry_qa(
        _export_stl(off_center, tmp_path / "off_center.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_off.ok is False
    assert qa_off.status == "fail"
    assert qa_off.exceeds_build_volume is False
    off_findings = [f for f in qa_off.findings if f.code == "OFF_CENTER_EXCEEDS_PLATE"]
    assert len(off_findings) == 1
    assert off_findings[0].severity is Severity.FAIL
    assert "+88.0 mm +X" in off_findings[0].message
    assert "+26.0 mm +Y" in off_findings[0].message
    assert "-108.0" in off_findings[0].suggestion
    assert "-77.0" in off_findings[0].suggestion

    # Same size centered at (0, 0) passes cleanly
    centered = bd.Box(
        216.0, 154.0, 40.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    qa_centered = run_geometry_qa(
        _export_stl(centered, tmp_path / "centered.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_centered.ok is True
    assert not any(f.code == "OFF_CENTER_EXCEEDS_PLATE" for f in qa_centered.findings)

    # Small [0..20, 0..20, 0..10] fits comfortably inside [-128, +128] -> passes cleanly
    small_q1 = bd.Box(20.0, 20.0, 10.0, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.MIN))
    qa_small = run_geometry_qa(
        _export_stl(small_q1, tmp_path / "small_q1.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_small.ok is True
    assert not any(f.code == "OFF_CENTER_EXCEEDS_PLATE" for f in qa_small.findings)


def test_canonical_cutter_zone_front_left_coordinates(tmp_path: Path) -> None:
    """Cutter exclusion checks canonical front-left [-128,-110]x[-128,-100], not [0,18]x[0,28]."""
    # Old buggy [0..18]x[0..28] location is near center of canonical centered plate -> clean!
    near_center = bd.Pos(10.0, 12.0, 0.0) * bd.Box(
        12.0, 16.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    qa_center = run_geometry_qa(
        _export_stl(near_center, tmp_path / "near_center.stl"),
        material="pla_basic",
        plate_coordinates=True,
        render_footprint=False,
    )
    assert qa_center.intersects_cutter_zone is False
    assert qa_center.ok is True

    # Canonical front-left cutter hit: x=-124..-112, y=-124..-108 inside [-128,-110]x[-128,-100]
    front_left = bd.Pos(-118.0, -116.0, 0.0) * bd.Box(
        12.0, 16.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    stl_fl = _export_stl(front_left, tmp_path / "front_left.stl")

    # plate_coordinates=True -> FAIL with canonical negative CAD location
    qa_fl_strict = run_geometry_qa(
        stl_fl, material="pla_basic", plate_coordinates=True, render_footprint=False
    )
    assert qa_fl_strict.ok is False
    assert qa_fl_strict.intersects_cutter_zone is True
    cut_f = [f for f in qa_fl_strict.findings if f.code == "CUTTER_EXCLUSION_ZONE"]
    assert len(cut_f) == 1
    assert cut_f[0].severity is Severity.FAIL
    assert cut_f[0].location_cad_mm is not None
    assert cut_f[0].location_cad_mm[0] < -110.0
    assert cut_f[0].location_cad_mm[1] < -100.0

    # plate_coordinates=False -> still detects front-left placement (WARN, shiftable)
    qa_fl_soft = run_geometry_qa(
        stl_fl, material="pla_basic", plate_coordinates=False, render_footprint=False
    )
    assert qa_fl_soft.ok is True
    assert qa_fl_soft.intersects_cutter_zone is True
    assert any(
        f.code == "CUTTER_EXCLUSION_ZONE" and f.severity is Severity.WARN
        for f in qa_fl_soft.findings
    )


# ---------------------------------------------------------------------------
# 2. Thin-Wall Persistence Filter, Target Locations, max_slices=250, Floating Solids
# ---------------------------------------------------------------------------
def test_thin_wall_vertical_persistence_filter_and_target_location(tmp_path: Path) -> None:
    """Isolated <1.5 mm^2 grazing slivers are filtered; real thin walls populate location_cad_mm."""
    # Direct unit test of persistence filter:
    # 1) Single-slice grazing chamfer sliver (0.8 mm^2) is rejected
    sliver = shapely_box(10.0, 10.0, 11.0, 10.8)  # 0.8 mm^2
    assert filter_persistent_thin_regions([(5.08, sliver)]) == []

    # 2) Persistent thin rib across >= 2 slices spanning >= 0.35 mm is retained even if < 1.5 mm^2
    rib_a = shapely_box(10.0, 10.0, 10.9, 11.0)  # 0.9 mm^2
    rib_b = shapely_box(10.0, 10.0, 10.9, 11.0)
    kept = filter_persistent_thin_regions([(4.0, rib_a), (4.5, rib_b)])
    assert len(kept) == 2

    # 3) Large single-slice thin sheet (>= 1.5 mm^2) is retained
    wide_thin = shapely_box(0.0, 0.0, 10.0, 0.5)  # 5.0 mm^2
    assert len(filter_persistent_thin_regions([(5.0, wide_thin)])) == 1

    # 4) Geometry QA on a solid 30x30x12 mm block with a tiny 0.45x0.6x0.12 mm grazing chamfer crest
    #    must NOT false-fail thin walls!
    with bd.BuildPart() as bp_grazing:
        bd.Box(30.0, 30.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 12.0)):
            bd.Box(0.45, 0.6, 0.12, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    qa_grazing = run_geometry_qa(
        _export_stl(bp_grazing.part, tmp_path / "grazing_sliver.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_grazing.ok is True
    assert not any(
        f.code in {"THIN_WALL_HARD_FAIL", "THIN_WALL_BELOW_TARGET"} for f in qa_grazing.findings
    )

    # 5) Real 1.0 mm vertical wall (8 mm tall) emits THIN_WALL_BELOW_TARGET with non-None location!
    with bd.BuildPart() as bp_thin_target:
        bd.Box(30.0, 30.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 12.0, 4.0)):
            bd.Box(24.0, 1.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    qa_thin = run_geometry_qa(
        _export_stl(bp_thin_target.part, tmp_path / "thin_target.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_thin.walls is not None
    assert len(qa_thin.walls.thin_regions_cad_mm) >= 1
    target_findings = [f for f in qa_thin.findings if f.code == "THIN_WALL_BELOW_TARGET"]
    assert len(target_findings) == 1
    assert target_findings[0].location_cad_mm is not None

    # 6) max_slices default cap raised from 120 to 250
    tall_mesh = trimesh.creation.box(extents=[20.0, 20.0, 200.0])
    tall_mesh.apply_translation([0.0, 0.0, 100.0])
    tall_heights = build_slice_heights(tall_mesh, 0.0, 200.0, slice_step_mm=0.8)
    assert 120 < len(tall_heights) <= 250


def test_floating_solid_per_body_and_print_by_object_clearance_advisory(tmp_path: Path) -> None:
    """Disconnected floating solid fails with FLOATING_SOLID; multi-solid emits 72 mm advisory."""
    # Case A: Grounded solid + disconnected floating solid at Z=15..25
    grounded = trimesh.creation.box(extents=[25.0, 25.0, 10.0])
    grounded.apply_translation([-30.0, 0.0, 5.0])
    floating = trimesh.creation.box(extents=[16.0, 16.0, 10.0])
    floating.apply_translation([30.0, 10.0, 20.0])  # z_min = 15.0 mm
    combined_float = trimesh.util.concatenate([grounded, floating])
    float_stl = tmp_path / "floating_pair.stl"
    combined_float.export(str(float_stl))

    qa_float = run_geometry_qa(float_stl, material="pla_basic", render_footprint=False)
    assert qa_float.ok is False
    float_findings = [f for f in qa_float.findings if f.code == "FLOATING_SOLID"]
    assert len(float_findings) == 1
    assert float_findings[0].severity is Severity.FAIL
    assert float_findings[0].location_cad_mm is not None
    assert float_findings[0].location_cad_mm[2] == pytest.approx(15.0, abs=0.2)

    # Case B: Two grounded solids spaced 12 mm apart (< 72 mm P2S toolhead radius) -> WARN
    b1 = trimesh.creation.box(extents=[24.0, 24.0, 12.0])
    b1.apply_translation([-18.0, 0.0, 6.0])
    b2 = trimesh.creation.box(extents=[24.0, 24.0, 12.0])
    b2.apply_translation([18.0, 0.0, 6.0])  # 12 mm gap
    close_stl = tmp_path / "close_pair.stl"
    trimesh.util.concatenate([b1, b2]).export(str(close_stl))

    qa_close = run_geometry_qa(close_stl, material="pla_basic", render_footprint=False)
    assert qa_close.ok is True
    pbo_warn = [f for f in qa_close.findings if f.code == "PRINT_BY_OBJECT_CLEARANCE"]
    assert len(pbo_warn) == 1
    assert pbo_warn[0].severity is Severity.WARN
    assert "72" in pbo_warn[0].message

    # Case C: Two grounded solids spaced 90 mm apart (>= 72 mm) -> INFO
    w1 = trimesh.creation.box(extents=[24.0, 24.0, 12.0])
    w1.apply_translation([-57.0, 0.0, 6.0])
    w2 = trimesh.creation.box(extents=[24.0, 24.0, 12.0])
    w2.apply_translation([57.0, 0.0, 6.0])  # 90 mm gap
    wide_stl = tmp_path / "wide_pair.stl"
    trimesh.util.concatenate([w1, w2]).export(str(wide_stl))

    qa_wide = run_geometry_qa(wide_stl, material="pla_basic", render_footprint=False)
    assert qa_wide.ok is True
    pbo_info = [f for f in qa_wide.findings if f.code == "PRINT_BY_OBJECT_CLEARANCE"]
    assert len(pbo_info) == 1
    assert pbo_info[0].severity is Severity.INFO


# ---------------------------------------------------------------------------
# 3. Render Pack: No Auto-Centering, Multicolor Rasterizer, view_asset
# ---------------------------------------------------------------------------
def _count_bright_red_pixels(img_path: Path) -> int:
    arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.int16)
    mask = (arr[:, :, 0] > 180) & (arr[:, :, 1] < 90) & (arr[:, :, 2] < 90)
    return int(mask.sum())


def test_render_pack_no_silent_recentering_multicolor_rasterizer_and_view_asset(
    tmp_path: Path,
) -> None:
    """Sheet 4 flags off-plate overflow, rasterizer preserves RGB colors, view_asset isolates."""
    # 3A: Off-center [0..216, 0..154] footprint & Sheet 4 show strong red OFF-PLATE warning
    off_box = bd.Box(216.0, 154.0, 40.0, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.MIN))
    ok_box = bd.Box(216.0, 154.0, 40.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    stl_off = _export_stl(off_box, tmp_path / "off_plate.stl")
    stl_ok = _export_stl(ok_box, tmp_path / "ok_plate.stl")
    fp_off = tmp_path / "fp_off.png"
    fp_ok = tmp_path / "fp_ok.png"
    run_geometry_qa(stl_off, material="pla_basic", footprint_out_path=fp_off, render_footprint=True)
    run_geometry_qa(stl_ok, material="pla_basic", footprint_out_path=fp_ok, render_footprint=True)
    assert _count_bright_red_pixels(fp_off) > _count_bright_red_pixels(fp_ok) + 5_000

    # Full Sheet 4 comparison via generate_render_pack
    proj_dir = create_project(
        slug="off-plate-render",
        goal="Verify off-plate render pack detection and view_asset isolation",
        track=TrackType.PARAMETRIC_CAD,
        tier=CeremonyTier.T1_EXPRESS,
        projects_dir=tmp_path / "projects",
        repo_root=REPO_ROOT,
    )
    iter_off = next_iteration(proj_dir, summary="off-center", repo_root=REPO_ROOT)
    _export_stl(off_box, iter_off / "model.stl")
    # Secondary assets for view_asset tests
    _export_stl(
        bd.Box(30.0, 30.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)),
        iter_off / "assembly.stl",
    )
    plate_a_dir = iter_off / "plates" / "plate_a"
    plate_a_dir.mkdir(parents=True, exist_ok=True)
    _export_stl(
        bd.Box(40.0, 25.0, 15.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)),
        plate_a_dir / "model.stl",
    )

    manifest_primary = generate_render_pack(
        proj_dir, iter_off.name, backend="python", repo_root=REPO_ROOT
    )
    s4_off = iter_off / "renders" / "sheet4_printability.png"
    assert s4_off.is_file()
    primary_s1_sha = next(s.sha256 for s in manifest_primary.sheets if s.name == "sheet1_iso.png")

    iter_ok = next_iteration(proj_dir, summary="centered", repo_root=REPO_ROOT)
    _export_stl(ok_box, iter_ok / "model.stl")
    generate_render_pack(proj_dir, iter_ok.name, backend="python", repo_root=REPO_ROOT)
    s4_ok = iter_ok / "renders" / "sheet4_printability.png"
    assert _count_bright_red_pixels(s4_off) > _count_bright_red_pixels(s4_ok) + 4_000

    # 3B: view_asset renders into isolated subdirs without clobbering primary sheets
    manifest_asm = generate_render_pack(
        proj_dir, iter_off.name, backend="python", repo_root=REPO_ROOT, view_asset="assembly"
    )
    assert all("renders/assembly/" in s.rel_path for s in manifest_asm.sheets)
    assert (iter_off / "renders" / "assembly" / "sheet1_iso.png").is_file()

    manifest_pa = generate_render_pack(
        proj_dir, iter_off.name, backend="python", repo_root=REPO_ROOT, view_asset="plates/plate_a"
    )
    assert all("renders/plates/plate_a/" in s.rel_path for s in manifest_pa.sheets)
    assert (iter_off / "renders" / "plates" / "plate_a" / "sheet1_iso.png").is_file()
    assert sha256_file(iter_off / "renders" / "sheet1_iso.png") == primary_s1_sha

    # 3C: Per-face RGB preservation in Python software rasterizer
    box_red = trimesh.creation.box(extents=[20.0, 20.0, 20.0])
    box_red.apply_translation([-15.0, 0.0, 10.0])
    box_red.visual = trimesh.visual.ColorVisuals(
        mesh=box_red, face_colors=np.tile([230, 40, 40, 255], (len(box_red.faces), 1))
    )
    box_cyan = trimesh.creation.box(extents=[20.0, 20.0, 20.0])
    box_cyan.apply_translation([15.0, 0.0, 10.0])
    box_cyan.visual = trimesh.visual.ColorVisuals(
        mesh=box_cyan, face_colors=np.tile([30, 190, 230, 255], (len(box_cyan.faces), 1))
    )
    combined_raw = trimesh.util.concatenate([box_red, box_cyan])
    assert isinstance(combined_raw, trimesh.Trimesh)
    fc = extract_mesh_face_colors_rgb(combined_raw)
    assert fc is not None and fc.shape == (len(combined_raw.faces), 3)

    right, up, cam_dir = compute_camera_basis(azimuth_deg=35.0, elevation_deg=28.0)
    rv = rasterize_mesh_view(
        np.asarray(combined_raw.vertices, dtype=np.float64),
        np.asarray(combined_raw.faces, dtype=np.int64),
        width=360,
        height=240,
        right=right,
        up=up,
        cam_dir=cam_dir,
        color_mode="material",
        face_colors_rgb=fc,
    )
    rgb = np.asarray(rv.image.convert("RGB"), dtype=np.int16)
    red_px = int(((rgb[:, :, 0] - rgb[:, :, 2] > 60) & (rgb[:, :, 0] > 120)).sum())
    cyan_px = int(((rgb[:, :, 2] - rgb[:, :, 0] > 60) & (rgb[:, :, 1] > 100)).sum())
    assert red_px > 400, f"Expected red faces preserved in rasterizer, got {red_px} px"
    assert cyan_px > 400, f"Expected cyan faces preserved in rasterizer, got {cyan_px} px"

    # Single-color uniform mesh returns None (preserves default studio shading)
    uniform = trimesh.creation.box(extents=[20.0, 20.0, 20.0])
    uniform.visual = trimesh.visual.ColorVisuals(
        mesh=uniform, face_colors=np.tile([200, 200, 200, 255], (len(uniform.faces), 1))
    )
    assert extract_mesh_face_colors_rgb(uniform) is None


# ---------------------------------------------------------------------------
# 4. MCP TextContent, Slicer Forwarding, Evidence JSON, open_studio Recovery URL
# ---------------------------------------------------------------------------
def test_mcp_text_content_evidence_bounds_slicer_and_open_studio_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All core MCP handlers embed actionable diagnostics + EVIDENCE_JSON + Studio URL in text."""
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    _repo, srv = _make_server(tmp_path)

    with srv:
        cr = handle_create_project(
            srv,
            slug="mcp-text-check",
            goal="Verify MCP TextContent diagnostics",
            title="MCP Text Check",
            track="parametric_cad",
            tier="T1_express",
        )
        assert not cr.isError
        pid = str(_structured(cr)["project_id"])

        # 4A: Off-center CAD build with run_qa=True embeds bounds + OFF_CENTER_EXCEEDS_PLATE
        off_script = (
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Box(\n"
            "        216.0, 154.0, 30.0, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.MIN)\n"
            "    )\n"
        )
        b_off = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=off_script,
            center_xy=False,
            run_qa=True,
        )
        assert not b_off.isError
        b_off_text = _first_text(b_off)
        assert "bbox_min_mm=" in b_off_text
        assert "bbox_max_mm=" in b_off_text
        assert "plate_centering_ok=False" in b_off_text
        assert "OFF_CENTER_EXCEEDS_PLATE" in b_off_text
        assert "Slicer:" in b_off_text or "Slicer metrics:" in b_off_text

        # 4B: Centered build + geometry QA + render pack + evidence
        ok_script = (
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Box(\n"
            "        40.0, 30.0, 16.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)\n"
            "    )\n"
        )
        b_ok = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            run_qa=True,
            render_on_pass="python",
        )
        assert not b_ok.isError
        ver_ok = str(_structured(b_ok)["iteration"])
        assert "plate_centering_ok=True" in _first_text(b_ok)

        # Standalone handle_run_geometry_qa embeds bounds & plate_centering_ok
        g_res = handle_run_geometry_qa(srv, project_id=pid, iteration=ver_ok)
        assert not g_res.isError
        g_text = _first_text(g_res)
        assert "bbox_min_mm=" in g_text
        assert "bbox_max_mm=" in g_text
        assert "plate_centering_ok=True" in g_text

        # 4C: handle_run_slicer_qa forwards print_sequence & arrange, embeds metrics in text
        captured_kwargs: dict[str, Any] = {}

        def _fake_slicer_qa(
            model_path: Path,
            *,
            out_plate_path: Path | None = None,
            template_path: Path | None = None,
            timeout_s: int = 180,
            profile: Any = None,
            print_sequence: str = "by layer",
            arrange: bool = False,
        ) -> SlicerQAReport:
            captured_kwargs["print_sequence"] = print_sequence
            captured_kwargs["arrange"] = arrange
            return SlicerQAReport(
                ok=True,
                status="warn",
                message="Sliced cleanly with flush warning.",
                estimated_time_s=3720,
                layer_count=110,
                total_weight_g=48.5,
                total_flush_g=14.2,
                flush_ratio=0.2928,
                toolchange_count=18,
                warnings=[
                    SlicerWarning(
                        code="AMS_FLUSH_HIGH",
                        severity=Severity.WARN,
                        message="Flush ratio 29.3% exceeds 25% threshold.",
                    )
                ],
            )

        monkeypatch.setattr("harness.mcp.tools_cad_qa.run_tier2_slicer_qa", _fake_slicer_qa)
        s_bad = handle_run_slicer_qa(
            srv, project_id=pid, iteration=ver_ok, print_sequence="invalid"
        )
        assert s_bad.isError
        assert _structured(s_bad)["error"] == "invalid_print_sequence"

        s_res = handle_run_slicer_qa(
            srv,
            project_id=pid,
            iteration=ver_ok,
            print_sequence="by object",
            arrange=True,
        )
        assert not s_res.isError
        assert captured_kwargs == {"print_sequence": "by object", "arrange": True}
        s_text = _first_text(s_res)
        assert "time=3720s" in s_text
        assert "weight=48.50g" in s_text
        assert "flush=14.20g" in s_text
        assert "toolchanges=18" in s_text
        assert "AMS_FLUSH_HIGH" in s_text

        # 4D: handle_get_iteration_evidence embeds compact EVIDENCE_JSON directly in TextContent
        ev_res = handle_get_iteration_evidence(srv, project_id=pid, iteration=ver_ok)
        assert not ev_res.isError
        ev_text = _first_text(ev_res)
        match = re.search(r"EVIDENCE_JSON:\s*(\{.*\})", ev_text)
        assert match is not None, f"Missing EVIDENCE_JSON block in TextContent: {ev_text}"
        parsed_ev = json.loads(match.group(1))
        for k in (
            "model_sha256",
            "qa_geometry_sha256",
            "qa_slice_sha256",
            "plate_sha256",
            "render_sha256",
        ):
            assert k in parsed_ev
        ev_sc = _structured(ev_res)
        assert parsed_ev["model_sha256"] == ev_sc["model_sha256"]
        assert parsed_ev["qa_geometry_sha256"] == ev_sc["qa_geometry_sha256"]
        for sheet_name in RENDER_SHEET_NAMES:
            assert sheet_name in parsed_ev["render_sha256"]

        # 4E: handle_generate_render_pack supports view_asset via MCP handler
        iter_ok_dir = get_iteration_dir(srv.repo_root / "projects" / pid, ver_ok)
        _export_stl(
            bd.Box(28.0, 22.0, 14.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)),
            iter_ok_dir / "assembly.stl",
        )
        rp_asm = handle_generate_render_pack(
            srv,
            project_id=pid,
            iteration=ver_ok,
            backend="python",
            view_asset="assembly",
        )
        assert not rp_asm.isError
        assert _structured(rp_asm)["view_asset"] == "assembly"
        assert "view_asset=assembly" in _first_text(rp_asm)
        assert "renders/assembly/sheet1_iso.png" in _first_text(rp_asm)

        # 4F: handle_open_studio embeds direct clickable loopback recovery URL in TextContent
        studio_res = handle_open_studio(srv, project_id=pid, iteration=ver_ok)
        assert not studio_res.isError
        studio_text = _first_text(studio_res)
        expected_url = f"{srv.asset_server.base_url}/studio?project={pid}&iteration={ver_ok}"
        assert expected_url in studio_text
        assert _structured(studio_res)["studio_url"] == expected_url


# ---------------------------------------------------------------------------
# 5. log_critic_review Hardening (JSON Strings, Quoted Keys, Fail-Closed PASS)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_log_critic_review_json_strings_quoted_keys_and_fail_closed_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """JSON-string evidence/vqa_checks, quoted keys, optional FAIL evidence, strict PASS."""
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    _repo, srv = _make_server(tmp_path)

    with srv:
        cr = handle_create_project(
            srv,
            slug="critic-hardening",
            goal="Verify log_critic_review parsing and fail-closed PASS",
            title="Critic Hardening",
            track="parametric_cad",
            tier="T1_express",
        )
        pid = str(_structured(cr)["project_id"])
        script = (
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Box(\n"
            "        36.0, 28.0, 14.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)\n"
            "    )\n"
        )
        b_res = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=script,
            run_qa=True,
            render_on_pass="python",
        )
        assert not b_res.isError
        ver = str(_structured(b_res)["iteration"])

        # Read evidence strictly from TextContent (simulating stripped structuredContent!)
        ev_res = handle_get_iteration_evidence(srv, project_id=pid, iteration=ver)
        ev_text = _first_text(ev_res)
        ev_match = re.search(r"EVIDENCE_JSON:\s*(\{.*\})", ev_text)
        assert ev_match is not None
        ev_json = json.loads(ev_match.group(1))

        # 5A: FAIL and CONCERNS allow evidence=None + JSON-string vqa_checks
        vqa_json_str = json.dumps(
            [
                {
                    "question": "Are outer dimensions 36x28x14 mm?",
                    "expected": "36.0 x 28.0 x 14.0 mm",
                    "observed": "36.0 x 28.0 x 14.0 mm",
                    "status": "PASS",
                    "evidence_sheet": "sheet2_ortho_dims.png",
                }
            ]
        )
        fail_res = handle_log_critic_review(
            srv,
            project_id=pid,
            iteration=ver,
            verdict="FAIL",
            summary="Intentional draft fail without evidence object.",
            evidence=None,
            vqa_checks=vqa_json_str,
            defect_classes='["under_detailed"]',
        )
        assert not fail_res.isError

        concerns_res = handle_log_critic_review(
            srv,
            project_id=pid,
            iteration=ver,
            verdict="CONCERNS",
            summary="Minor concern without evidence object.",
            evidence=None,
        )
        assert not concerns_res.isError

        # 5B: PASS with evidence=None is 100% FAIL-CLOSED!
        pass_no_ev = handle_log_critic_review(
            srv,
            project_id=pid,
            iteration=ver,
            verdict="PASS",
            summary="Attempted PASS without evidence.",
            evidence=None,
            blind_read_description=(
                "A rectangular 36x28x14 mm calibration block sitting flat on the P2S build plate "
                "with crisp vertical walls and zero unsupported overhangs."
            ),
            vqa_checks=vqa_json_str,
            slicer_unavailable_acknowledged=True,
        )
        assert pass_no_ev.isError
        assert _structured(pass_no_ev)["error"] in {"review_invalid", "review_blocked"}

        # 5C: PASS with tampered SHA-256 is 100% FAIL-CLOSED!
        tampered = dict(ev_json)
        tampered["model_sha256"] = "0" * 64
        pass_tampered = handle_log_critic_review(
            srv,
            project_id=pid,
            iteration=ver,
            verdict="PASS",
            summary="Attempted PASS with tampered hash.",
            evidence=json.dumps(tampered),
            blind_read_description=(
                "A rectangular 36x28x14 mm calibration block sitting flat on the P2S build plate "
                "with crisp vertical walls and zero unsupported overhangs."
            ),
            vqa_checks=vqa_json_str,
            slicer_unavailable_acknowledged=True,
        )
        assert pass_tampered.isError
        assert _structured(pass_tampered)["error"] == "review_blocked"

        # 5D: PASS via live MCP wire protocol with JSON-string evidence, accidental double-quoted
        #     render_sha256 keys/values, and JSON-string vqa_checks SUCCEEDS cleanly!
        quoted_renders = {f'"{k}"': f'"{v}"' for k, v in ev_json["render_sha256"].items()}
        quoted_evidence = {
            "model_sha256": f'"{ev_json["model_sha256"]}"',
            "qa_geometry_sha256": f'"{ev_json["qa_geometry_sha256"]}"',
            "qa_slice_sha256": f'"{ev_json["qa_slice_sha256"]}"',
            "plate_sha256": ev_json["plate_sha256"],
            "render_sha256": quoted_renders,
        }
        wire_args = {
            "project_id": pid,
            "iteration": ver,
            "verdict": "PASS",
            "summary": "Clean block matches dimensions and bed contact.",
            "blind_read_description": (
                "Solid rectangular 36x28x14 mm calibration block resting flat on the P2S "
                "build plate with crisp vertical walls and even bed contact."
            ),
            "vqa_checks": vqa_json_str,
            "slicer_unavailable_acknowledged": True,
        }
        async with mcp_session(srv) as session:
            await session.initialize()
            missing_revision = await session.call_tool(
                "log_critic_review", {**wire_args, "evidence": json.dumps(quoted_evidence)}
            )
            assert missing_revision.isError
            assert _structured(missing_revision)["error"] == "review_blocked"
            assert "PASS requires view_revision" in _first_text(missing_revision)
            quoted_evidence["view_revision"] = ev_json["view_revision"]
            wire_res = await session.call_tool(
                "log_critic_review", {**wire_args, "evidence": json.dumps(quoted_evidence)}
            )
            assert not wire_res.isError, f"Wire PASS failed unexpectedly: {_first_text(wire_res)}"


# ---------------------------------------------------------------------------
# 6. Cross-Project copy_script_from + center_xy/part_colors_hex Forwarding
# ---------------------------------------------------------------------------
def test_copy_script_from_and_cad_kwargs_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """copy_script_from safely copies model.py across projects and rejects path traversal."""
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    _repo, srv = _make_server(tmp_path)

    with srv:
        src_p = str(
            _structured(
                handle_create_project(
                    srv,
                    slug="source-proj",
                    goal="Source project for copy_script_from",
                    title="Source Proj",
                    track="parametric_cad",
                    tier="T1_express",
                )
            )["project_id"]
        )
        dst_p = str(
            _structured(
                handle_create_project(
                    srv,
                    slug="dest-proj",
                    goal="Destination project for copy_script_from",
                    title="Dest Proj",
                    track="parametric_cad",
                    tier="T1_express",
                )
            )["project_id"]
        )

        src_script = (
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Box(\n"
            "        24.0, 18.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)\n"
            "    )\n"
        )
        b_src = handle_build_cad_iteration(srv, project_id=src_p, script_code=src_script)
        assert not b_src.isError
        src_ver = str(_structured(b_src)["iteration"])

        # Valid cross-project copy
        b_copy = handle_build_cad_iteration(
            srv,
            project_id=dst_p,
            copy_script_from={"project_id": src_p, "iteration": src_ver},
        )
        assert not b_copy.isError
        copy_sc = _structured(b_copy)
        assert copy_sc["copied_from"] == {"project_id": src_p, "iteration": src_ver}
        dst_ver = str(copy_sc["iteration"])
        dst_model_py = get_iteration_dir(srv.repo_root / "projects" / dst_p, dst_ver) / "model.py"
        assert dst_model_py.read_text(encoding="utf-8") == src_script

        # Path traversal & invalid iteration rejected
        bad_trav = handle_build_cad_iteration(
            srv,
            project_id=dst_p,
            copy_script_from={"project_id": "../workshop", "iteration": "v001"},
        )
        assert bad_trav.isError
        assert _structured(bad_trav)["error"] == "invalid_copy_script_from"

        bad_iter = handle_build_cad_iteration(
            srv,
            project_id=dst_p,
            copy_script_from={"project_id": src_p, "iteration": "../v001"},
        )
        assert bad_iter.isError
        assert _structured(bad_iter)["error"] == "invalid_copy_script_from"

        # Verify center_xy and part_colors_hex are forwarded when supported by run_cad_subprocess
        seen_opt: dict[str, Any] = {}

        def _spy_run_cad(
            *,
            center_xy: bool = True,
            part_colors_hex: list[str] | None = None,
            **kwargs: Any,
        ) -> Any:
            seen_opt["center_xy"] = center_xy
            seen_opt["part_colors_hex"] = part_colors_hex
            sig = inspect.signature(real_run_cad_subprocess)
            call_kw = dict(kwargs)
            if "center_xy" in sig.parameters:
                call_kw["center_xy"] = center_xy
            if "part_colors_hex" in sig.parameters:
                call_kw["part_colors_hex"] = part_colors_hex
            return real_run_cad_subprocess(**call_kw)

        monkeypatch.setattr("harness.mcp.tools_cad_qa.run_cad_subprocess", _spy_run_cad)
        b_fwd = handle_build_cad_iteration(
            srv,
            project_id=dst_p,
            script_code=src_script,
            center_xy=False,
            part_colors_hex=["#1E1E22", "#E8833A"],
        )
        assert not b_fwd.isError
        assert seen_opt == {
            "center_xy": False,
            "part_colors_hex": ["#1E1E22", "#E8833A"],
        }


# ---------------------------------------------------------------------------
# 7. CircuitBreaker part_tag Scoping, cad_build Recording & Mechanical Gate
# ---------------------------------------------------------------------------
def test_circuit_breaker_part_tag_scoping_and_mechanical_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """part_tag isolates Plate A vs B, tripped breaker gates builds, human decision unlocks."""
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    _repo, srv = _make_server(tmp_path)

    with srv:
        pid = str(
            _structured(
                handle_create_project(
                    srv,
                    slug="breaker-gate",
                    goal="Verify part_tag scoping and mechanical breaker gate",
                    title="Breaker Gate",
                    track="parametric_cad",
                    tier="T1_express",
                )
            )["project_id"]
        )
        proj_dir = srv.repo_root / "projects" / pid

        # Failing script: exceeds P2S build volume (270 mm)
        fail_script = (
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Box(\n"
            "        270.0, 30.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)\n"
            "    )\n"
        )
        ok_script = (
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Box(\n"
            "        30.0, 30.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)\n"
            "    )\n"
        )

        # Build & trip geometry_qa:plate_a with 3 failing runs
        b_a = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=fail_script,
            part_tag="plate_a",
            parameters={"attempt": 1},
        )
        assert not b_a.isError
        ver_a = str(_structured(b_a)["iteration"])
        for i in range(1, 4):
            g_res = handle_run_geometry_qa(
                srv, project_id=pid, iteration=ver_a, part_tag="plate_a"
            )
            assert not g_res.isError
            if i == 3:
                assert _structured(g_res)["circuit_breaker"]["tripped"] is True
                assert "CIRCUIT BREAKER TRIPPED" in _first_text(g_res)

        # Plate B PASS does NOT wipe Plate A's tripped state!
        b_b = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_b",
            run_qa=True,
        )
        assert not b_b.isError
        ver_b = str(_structured(b_b)["iteration"])

        # Re-running geometry QA on an existing passing iteration with part_tag='plate_a'
        # MUST NOT clear or self-reset Plate A's tripped CircuitBreaker!
        spoof_qa_pass = handle_run_geometry_qa(
            srv, project_id=pid, iteration=ver_b, part_tag="plate_a"
        )
        assert not spoof_qa_pass.isError
        assert _structured(spoof_qa_pass)["ok"] is True
        assert _structured(spoof_qa_pass)["circuit_breaker"]["tripped"] is True
        cb_after_spoof = json.loads(
            (proj_dir / CIRCUIT_BREAKER_FILENAME).read_text(encoding="utf-8")
        )
        assert cb_after_spoof["milestones"]["geometry_qa:plate_a"]["tripped"] is True

        # Mechanical gate BLOCKS another Plate A build until human decision unlocks!
        blocked = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_a",
        )
        assert blocked.isError
        blocked_sc = _structured(blocked)
        assert blocked_sc["error"] == "circuit_breaker_tripped"
        assert blocked_sc["milestone"] == format_scoped_milestone("geometry_qa", "plate_a")
        assert blocked_sc["escalation"] is not None
        assert len(blocked_sc["escalation"]["options"]) >= 2
        assert "CIRCUIT BREAKER TRIPPED" in _first_text(blocked)

        # Bogus override_breaker_decision_id stays blocked
        still_blocked = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_a",
            override_breaker_decision_id="DEC-DOES-NOT-EXIST",
        )
        assert still_blocked.isError
        assert _structured(still_blocked)["error"] == "circuit_breaker_tripped"

        # Agent-authored log_decision (default MCP call) MUST NOT self-reset the tripped breaker!
        agent_dec = handle_log_decision(
            srv,
            project_id=pid,
            category="dfam",
            title="Agent self-override attempt",
            rationale="Attempting to clear breaker without human sign-off.",
        )
        assert not agent_dec.isError
        assert _structured(agent_dec)["decision"]["author"] == "agent"
        agent_dec_id = str(_structured(agent_dec)["decision"]["id"])

        agent_blocked_auto = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_a",
        )
        assert agent_blocked_auto.isError
        assert _structured(agent_blocked_auto)["error"] == "circuit_breaker_tripped"

        agent_blocked_override = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_a",
            override_breaker_decision_id=agent_dec_id,
        )
        assert agent_blocked_override.isError
        assert _structured(agent_blocked_override)["error"] == "circuit_breaker_tripped"
        assert "agent-authored" in _first_text(agent_blocked_override)

        # A newer human decision about color is unrelated to the stop.
        unrelated = handle_log_decision(
            srv,
            project_id=pid,
            category="material",
            title="Use black PLA",
            rationale="Human chose the enclosure color.",
            author="human",
        )
        assert not unrelated.isError
        for override in (None, str(_structured(unrelated)["decision"]["id"])):
            blocked_color = handle_build_cad_iteration(
                srv,
                project_id=pid,
                script_code=ok_script,
                part_tag="plate_a",
                override_breaker_decision_id=override,
            )
            assert _structured(blocked_color)["error"] == "circuit_breaker_tripped"

        dec = authorize_breaker_resume(
            proj_dir,
            trip_id=blocked_sc["trip_id"],
            option="A",
            rationale="Resize the Plate A enclosure to 30 mm.",
            auth_verifier=CallbackLocalAuthVerifier(lambda _: True),
        )

        unlocked_build = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_a",
            run_qa=True,
        )
        assert not unlocked_build.isError

        # Also verify cad_build crash tracking trips after 3 distinct crashes and gates 4th build
        for attempt_idx in range(1, 4):
            crash_script = (
                "def build_part(material='pla_basic'):\n"
                f"    raise RuntimeError('intentional CAD crash #{attempt_idx}')\n"
            )
            c_res = handle_build_cad_iteration(
                srv,
                project_id=pid,
                script_code=crash_script,
                part_tag="plate_c",
                parameters={"try": attempt_idx},
            )
            assert c_res.isError
            c_sc = _structured(c_res)
            assert c_sc["error"] == "cad_build_failed"
            if attempt_idx == 3:
                assert c_sc["circuit_breaker"]["tripped"] is True
                assert "CIRCUIT BREAKER TRIPPED" in _first_text(c_res)

        cb_raw = json.loads((proj_dir / CIRCUIT_BREAKER_FILENAME).read_text(encoding="utf-8"))
        assert "cad_build:plate_c" in cb_raw["milestones"]

        # 4th build on plate_c is mechanically gated
        gated_c = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_c",
        )
        assert gated_c.isError
        assert _structured(gated_c)["error"] == "circuit_breaker_tripped"

        # Stale pre-trip human decision ID (from Plate A before Plate C tripped) MUST stay blocked!
        stale_override_c = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_c",
            override_breaker_decision_id=dec.id,
        )
        assert stale_override_c.isError
        assert _structured(stale_override_c)["error"] == "circuit_breaker_tripped"
        assert "predates" in _first_text(stale_override_c)

        # Fresh post-trip human decision unlocks Plate C cleanly via override_breaker_decision_id
        dec_c = authorize_breaker_resume(
            proj_dir,
            trip_id=_structured(gated_c)["trip_id"],
            option="B",
            rationale="Rewrite the script after the repeated build failures.",
            auth_verifier=CallbackLocalAuthVerifier(lambda _: True),
        )
        override_c = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_c",
            override_breaker_decision_id=dec_c.id,
        )
        assert not override_c.isError


@pytest.mark.asyncio
async def test_circuit_breaker_cross_plate_cap_six_and_mcp_self_reset_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cycling across plates trips at 6 cumulative failures; MCP log_decision cannot self-reset."""
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    _repo, srv = _make_server(tmp_path)

    with srv:
        pid = str(
            _structured(
                handle_create_project(
                    srv,
                    slug="cross-plate-cap",
                    goal="Verify cross-plate cumulative failure cap of 6",
                    title="Cross Plate Cap",
                    track="parametric_cad",
                    tier="T1_express",
                )
            )["project_id"]
        )
        proj_dir = srv.repo_root / "projects" / pid

        # Log an early human decision BEFORE any failures (must never unlock a later trip!)
        early_human = append_decision(
            proj_dir,
            DecisionCard(
                id="D-INTAKE-HUMAN",
                author="human",
                category="concept",
                title="Approve initial 3-plate concept",
                rationale="Recorded at P0 intake before any build failures.",
            ),
            actor="user",
        )

        ok_script = (
            "import build123d as bd\n"
            "def build_part(material='pla_basic'):\n"
            "    return bd.Box(\n"
            "        30.0, 30.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)\n"
            "    )\n"
        )

        # Accumulate 6 failures across 3 distinct plates (2 per plate -> never hitting 3 on 1),
        # even interleaving a PASS on plate_1 so a single-plate PASS cannot clear the project cap!
        failure_seq = [
            ("plate_1", 1),
            ("plate_1", 2),
            ("plate_2", 3),
            ("plate_2", 4),
            ("plate_3", 5),
            ("plate_3", 6),
        ]
        for tag, idx in failure_seq:
            if idx == 3:
                # Interleaved PASS on plate_1 must NOT wipe cumulative cross-plate failure count
                pass_res = handle_build_cad_iteration(
                    srv,
                    project_id=pid,
                    script_code=ok_script,
                    part_tag="plate_1",
                    run_qa=True,
                )
                assert not pass_res.isError

            crash_script = (
                "def build_part(material='pla_basic'):\n"
                f"    raise RuntimeError('plate failure #{idx}')\n"
            )
            res = handle_build_cad_iteration(
                srv,
                project_id=pid,
                script_code=crash_script,
                part_tag=tag,
                parameters={"try": idx},
            )
            assert res.isError
            sc = _structured(res)
            assert sc["error"] == "cad_build_failed"
            if idx < 6:
                assert sc["circuit_breaker"]["tripped"] is False
            else:
                assert sc["circuit_breaker"]["tripped"] is True
                assert sc["circuit_breaker"]["reason"] == "project_failure_cap_exceeded"
                assert sc["circuit_breaker"]["attempt_number"] == 6
                assert "CIRCUIT BREAKER TRIPPED" in _first_text(res)

        # Switching to a brand-new 4th plate is BLOCKED by the cross-plate cumulative cap!
        blocked_p4 = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_4",
        )
        assert blocked_p4.isError
        sc_p4 = _structured(blocked_p4)
        assert sc_p4["error"] == "circuit_breaker_tripped"
        assert sc_p4["milestone"] == PROJECT_CUMULATIVE_MILESTONE
        assert sc_p4["reason"] == "project_failure_cap_exceeded"
        assert sc_p4["cumulative_failures"] == 6
        assert sc_p4["max_failures"] == 6

        # Passing the stale intake human decision ID cannot bypass the cross-plate cap
        blocked_stale = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_4",
            override_breaker_decision_id=early_human.id,
        )
        assert blocked_stale.isError
        assert _structured(blocked_stale)["error"] == "circuit_breaker_tripped"
        assert "predates" in _first_text(blocked_stale)

        # Calling the real model-visible MCP `log_decision` tool records author='agent' and
        # CANNOT self-reset the tripped cross-plate breaker!
        async with mcp_session(srv) as session:
            await session.initialize()
            mcp_dec = await session.call_tool(
                "log_decision",
                {
                    "project_id": pid,
                    "category": "dfam",
                    "title": "Agent tries to self-approve plate_4",
                    "rationale": "Called via MCP tool without human intervention.",
                },
            )
            assert not mcp_dec.isError
            mcp_dec_sc = _structured(mcp_dec)
            assert mcp_dec_sc["decision"]["author"] == "agent"
            mcp_dec_id = str(mcp_dec_sc["decision"]["id"])

        blocked_mcp_agent = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_4",
            override_breaker_decision_id=mcp_dec_id,
        )
        assert blocked_mcp_agent.isError
        assert _structured(blocked_mcp_agent)["error"] == "circuit_breaker_tripped"
        assert "agent-authored" in _first_text(blocked_mcp_agent)

        # Post-trip human decision unlocks plate_4 and resets cumulative_failures to 0
        post_human = authorize_breaker_resume(
            proj_dir,
            trip_id=sc_p4["trip_id"],
            option="B",
            rationale="Simplify plate_4 after reviewing all failing plates.",
            auth_verifier=CallbackLocalAuthVerifier(lambda _: True),
        )
        unlocked_p4 = handle_build_cad_iteration(
            srv,
            project_id=pid,
            script_code=ok_script,
            part_tag="plate_4",
            override_breaker_decision_id=post_human.id,
        )
        assert not unlocked_p4.isError

        cb_after = json.loads((proj_dir / CIRCUIT_BREAKER_FILENAME).read_text(encoding="utf-8"))
        assert cb_after["project_failure_cap"]["tripped"] is False
        assert cb_after["project_failure_cap"]["cumulative_failures"] == 0


@pytest.mark.parametrize("raw", ["{", '{"milestones": {"geometry_qa": null}}'])
def test_circuit_breaker_invalid_state_blocks_cad(
    raw: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, srv = _make_server(tmp_path)
    project_dir = create_project(slug="invalid-breaker", goal="Test CAD gate", repo_root=repo)
    state_path = project_dir / CIRCUIT_BREAKER_FILENAME
    state_path.write_text(raw, encoding="utf-8")

    def unexpected_worker(*args: object, **kwargs: object) -> None:
        pytest.fail("CAD worker called even though the breaker state was corrupt")

    monkeypatch.setattr("harness.mcp.tools_cad_qa.run_cad_subprocess", unexpected_worker)
    with srv:
        result = handle_build_cad_iteration(
            srv,
            project_id=project_dir.name,
            script_code="def build_part():\n    return None\n",
        )
    assert result.isError
    assert _structured(result)["reason"] == "invalid_breaker_state"
    assert state_path.read_text(encoding="utf-8") == raw
