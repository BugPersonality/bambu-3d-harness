"""Reusable staged workspace builders for the Stage M5 full-lifecycle E2E test suite."""

from __future__ import annotations

import base64
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import trimesh

from harness.config import IterationFiles, ProjectFiles
from harness.contracts import GeometryQAReport, MaterialId, SlicerQAReport
from harness.guards.lock_guard import LockViolationError, assert_path_unlocked
from harness.mcp_server import (
    APP_ONLY_TOOL_NAMES,
    MODEL_VISIBLE_TOOL_NAMES,
    create_mcp_server,
)
from harness.memory import (
    compile_design_log,
    search_memory,
    verify_design_active_sync,
)
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import (
    load_project_state,
    lock_iteration,
    next_iteration,
    read_decisions,
    sha256_file,
)
from harness.render.render_pack import RENDER_SHEET_NAMES
from harness.selection import view_revision
from harness.validators.slicer_qa import parse_sliced_3mf
from tests.factories import (
    STUDIO_DIST_HTML,
    build_desk_clip_gcode_3mf,
    invoke_pre_tool_hook,
    mcp_session,
    mock_cli_report,
    read_glb_json_chunk,
    render_desk_clip_script,
    valid_png_bytes,
    verify_png_non_blank,
)

E2E_PID = "2026-12-09-desk-cable-clip"


def resolve_screenshot_dir(tmp_path: Path) -> Path:
    """Resolve optional external visual-audit screenshot dir or fall back to ``tmp_path``."""
    env_shot_dir = os.environ.get("HARNESS_E2E_SCREENSHOT_DIR", "").strip()
    out_dir = Path(env_shot_dir).resolve() if env_shot_dir else (tmp_path / "screenshots")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def clone_repo(src_repo: Path, dst_tmp: Path) -> Path:
    """Copy a cached E2E repository snapshot into an isolated test ``tmp_path``."""
    dst_repo = dst_tmp / "repo"
    shutil.copytree(src_repo, dst_repo)
    return dst_repo


async def run_stage1_v1_setup(repo_root: Path, *, verify_full: bool) -> str:
    """Execute Steps 1-7 (scaffolding, design-log, v001 CAD, QA, renders, slice, review)."""
    assert STUDIO_DIST_HTML.is_file(), (
        f"Missing built 3D Studio bundle at {STUDIO_DIST_HTML}; run `pnpm --dir studio build`."
    )
    assert STUDIO_DIST_HTML.stat().st_size < 8 * 1024 * 1024

    adapter = MockP2SAdapter()
    with create_mcp_server(
        repo_root=repo_root,
        adapter=adapter,
        studio_html_path=STUDIO_DIST_HTML,
    ) as server:
        async with mcp_session(server) as session:
            if verify_full:
                tools_dumped = (await session.list_tools()).model_dump(
                    mode="json", by_alias=True, exclude_none=True
                )
                tools_by_name = {t["name"]: t for t in tools_dumped["tools"]}
                assert set(tools_by_name) == (
                    set(MODEL_VISIBLE_TOOL_NAMES) | set(APP_ONLY_TOOL_NAMES)
                )
                for app_tool in APP_ONLY_TOOL_NAMES:
                    assert tools_by_name[app_tool]["_meta"]["ui"]["visibility"] == ["app"]

            cr_res = await session.call_tool(
                "create_project",
                {
                    "slug": "desk-cable-clip",
                    "goal": (
                        "25 mm desk-edge C-clamp cable organizer clip in white PLA Basic "
                        "with dual snap-in cable cradles and 4 mm zip-tie anchor hole."
                    ),
                    "track": "parametric_cad",
                    "tier": "T2_studio",
                    "title": "25 mm Desk-Edge Cable Organizer Clip",
                    "date_str": "2026-12-09",
                },
            )
            assert not cr_res.isError
            assert cr_res.structuredContent is not None
            pid = str(cr_res.structuredContent["project_id"])
            assert pid == E2E_PID
            proj_dir = repo_root / "projects" / pid

            if verify_full:
                for req_file in (
                    ProjectFiles.BRIEF,
                    ProjectFiles.STATE,
                    ProjectFiles.DESIGN_LOG,
                    ProjectFiles.DESIGN_ACTIVE,
                    ProjectFiles.DECISIONS,
                    ProjectFiles.LEDGER,
                ):
                    assert (proj_dir / req_file).is_file(), f"Missing scaffolded file: {req_file}"

            # Step 2: Design Log (DL-01 -> DL-02 Supersedes) + 0-token Compiler + FTS5
            design_log_path = proj_dir / ProjectFiles.DESIGN_LOG
            design_log_path.write_text(
                design_log_path.read_text(encoding="utf-8").rstrip()
                + "\n\n"
                + "## [DL-01] Initial 25 mm desk clip baseline\n"
                + "- Category: Constraint\n"
                + "- Date: 2026-12-09\n"
                + "Single narrow 4.5 mm slot on 25 mm desk edge, sharp unchamfered bottom.\n\n"
                + "## [DL-02] Ergonomic dual-slot white PLA Basic desk cable organizer\n"
                + "- Category: Approved / LOCKED\n"
                + "- Date: 2026-12-09\n"
                + "- Supersedes: DL-01\n"
                + "Print side-lying in PLA Basic White (AMS slot 2) for 25 mm desk edge, "
                + "45-degree bottom chamfer, dual rounded cable cradles, and 4.0 mm zip-tie "
                + "strain-relief anchor hole in spine.\n",
                encoding="utf-8",
            )
            compile_res = compile_design_log(proj_dir)
            if verify_full:
                assert compile_res.total_entries == 2
                assert compile_res.superseded_ids == ["DL-01"]
                assert [e.entry_id for e in compile_res.active_entries] == ["DL-02"]
                active_md = (proj_dir / ProjectFiles.DESIGN_ACTIVE).read_text(encoding="utf-8")
                assert "### [DL-02]" in active_md
                assert "### [DL-01]" not in active_md
                assert "zip-tie strain-relief anchor" in active_md
                assert f"source_hash: sha256:{compile_res.source_hash}" in active_md
                in_sync, sync_msg = verify_design_active_sync(proj_dir)
                assert in_sync is True, sync_msg
                assert (
                    load_project_state(proj_dir).design_active_source_hash
                    == compile_res.source_hash
                )
                fts_hits = search_memory(
                    "zip-tie anchor PLA Basic",
                    repo_root=repo_root,
                    project_id=pid,
                )
                assert any(
                    h.source_type == "design_active" and h.project_id == pid for h in fts_hits
                )

            # Step 3: Track A Parametric CAD (v001)
            v1_script = render_desk_clip_script(
                desk_thickness_mm=25.0,
                clip_width_mm=22.0,
                cable_slot_dia_mm=5.5,
                comb_height_mm=11.5,
            )
            build_v1 = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "script_code": v1_script,
                    "material": "pla_basic",
                    "part_slots": [2],
                    "summary": "v001: 25 mm desk-edge C-clamp cable clip (5.5 mm dual slots)",
                    "parameters": {
                        "desk_thickness_mm": 25.0,
                        "clip_width_mm": 22.0,
                        "cable_slot_dia_mm": 5.5,
                        "anchor_hole_dia_mm": 4.0,
                        "ams_slot": 2,
                    },
                },
            )
            assert not build_v1.isError, build_v1.content
            assert build_v1.structuredContent is not None
            assert build_v1.structuredContent["iteration"] == "v001"
            v1_dir = proj_dir / ProjectFiles.ITERATIONS_DIR / "v001"

            if verify_full:
                for art_name in (
                    IterationFiles.MODEL_PY,
                    IterationFiles.MODEL_STEP,
                    IterationFiles.MODEL_3MF,
                    IterationFiles.MODEL_STL,
                    IterationFiles.PREVIEW_GLB,
                ):
                    assert (v1_dir / art_name).is_file(), f"Missing v001 artifact: {art_name}"

                glb_v1 = read_glb_json_chunk(v1_dir / IterationFiles.PREVIEW_GLB)
                extras_v1 = glb_v1["asset"]["extras"]
                assert extras_v1["harness_up_axis"] == "Y"
                assert extras_v1["harness_units"] == "m"
                assert len(extras_v1["brep_faces"]) >= 30
                for actual_dim, exp_dim in zip(
                    extras_v1["source_bbox_mm"], (38.40, 46.86, 22.00), strict=True
                ):
                    assert actual_dim == pytest.approx(exp_dim, abs=0.1)

                stl_v1 = trimesh.load(str(v1_dir / IterationFiles.MODEL_STL), force="mesh")
                assert isinstance(stl_v1, trimesh.Trimesh)
                assert float(stl_v1.bounds[0][2]) == pytest.approx(0.0, abs=1e-3)

            # Step 4: Tier 1 run_geometry_qa on v001
            qa_v1_res = await session.call_tool(
                "run_geometry_qa", {"project_id": pid, "iteration": "v001"}
            )
            assert not qa_v1_res.isError, qa_v1_res.content
            assert qa_v1_res.structuredContent is not None
            assert qa_v1_res.structuredContent["ok"] is True
            assert qa_v1_res.structuredContent["status"] == "pass"

            qa_v1_path = v1_dir / IterationFiles.QA_GEOMETRY
            if verify_full:
                assert qa_v1_path.is_file()
                qa_v1 = GeometryQAReport.model_validate_json(
                    qa_v1_path.read_text(encoding="utf-8")
                )
                assert qa_v1.ok is True
                assert qa_v1.is_watertight is True
                assert qa_v1.brep_valid is True
                assert qa_v1.z_min_mm == pytest.approx(0.0, abs=1e-3)
                assert qa_v1.walls is not None
                assert qa_v1.walls.hard_fail_count == 0
                assert qa_v1.walls.warn_count == 0
                assert qa_v1.floating_islands == []
                assert qa_v1.stability is not None
                assert qa_v1.stability.com_inside_support_hull is True
                assert qa_v1.findings == []
                footprint_v1 = v1_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET4_FOOTPRINT
                verify_png_non_blank(footprint_v1, min_bytes=4_000, min_std=4.0)

            # Step 5: 4-Sheet Diagnostic Render Pack on v001
            rp_v1_res = await session.call_tool(
                "generate_render_pack",
                {"project_id": pid, "iteration": "v001", "backend": "auto"},
            )
            assert not rp_v1_res.isError, rp_v1_res.content
            assert rp_v1_res.structuredContent is not None
            rp_v1_hashes = rp_v1_res.structuredContent["render_sha256"]
            assert set(rp_v1_hashes.keys()) == set(RENDER_SHEET_NAMES)
            if verify_full:
                v1_renders_dir = v1_dir / IterationFiles.RENDERS_DIR
                for sheet_name in RENDER_SHEET_NAMES:
                    sheet_file = v1_renders_dir / sheet_name
                    verify_png_non_blank(sheet_file, expected_size=(1600, 1000))
                    assert sha256_file(sheet_file) == rp_v1_hashes[sheet_name]

            # Step 6: Tier 2 run_slicer_qa (honest unavailable) + realistic .gcode.3mf M620
            slicer_unavail = await session.call_tool(
                "run_slicer_qa", {"project_id": pid, "iteration": "v001"}
            )
            assert not slicer_unavail.isError
            assert slicer_unavail.structuredContent is not None
            assert slicer_unavail.structuredContent["ok"] is False
            assert slicer_unavail.structuredContent["status"] == "slicer_unavailable"

            v1_plate = build_desk_clip_gcode_3mf(v1_dir / IterationFiles.PLATE_GCODE_3MF)
            v1_model_sha = sha256_file(v1_dir / IterationFiles.MODEL_3MF)
            v1_slice = parse_sliced_3mf(v1_plate, model_sha256=v1_model_sha)
            assert v1_slice.ok is True
            assert v1_slice.status == "pass"
            assert v1_slice.layer_count == 44
            assert v1_slice.toolchanges == ["M620 S0A"]
            assert v1_slice.toolchange_count == 1
            assert v1_slice.flush_warning is False
            v1_slice = mock_cli_report(v1_slice, v1_plate, proj_dir)
            v1_slice_path = v1_dir / IterationFiles.QA_SLICE
            v1_slice_path.write_text(v1_slice.model_dump_json(indent=2) + "\n", encoding="utf-8")

            # Step 7: Decision Cards & Fail-Closed log_critic_review on v001
            dec1_res = await session.call_tool(
                "log_decision",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "category": "orientation",
                    "title": "Print 25 mm desk clip side-lying in XY for 0-deg overhangs",
                    "rationale": (
                        "Orienting the C-clamp profile flat in XY eliminates all horizontal "
                        "overhangs and aligns continuous filament paths with clamping stress."
                    ),
                    "alternatives": [
                        "Upright C-clamp: requires supports under top jaw and fails along Z layers."
                    ],
                    "focus": {
                        "position_cad_mm": [58.0, -52.0, 44.0],
                        "target_cad_mm": [0.0, 2.0, 11.0],
                        "overlay": "overhang",
                    },
                },
            )
            assert not dec1_res.isError
            assert len(read_decisions(proj_dir)) == 1

            v1_evidence: dict[str, Any] = {
                "view_revision": view_revision(v1_dir, "default"),
                "model_sha256": v1_model_sha,
                "qa_geometry_sha256": sha256_file(qa_v1_path),
                "qa_slice_sha256": sha256_file(v1_slice_path),
                "plate_sha256": sha256_file(v1_plate),
                "render_sha256": rp_v1_hashes,
            }

            if verify_full:
                bad_hash_rev = await session.call_tool(
                    "log_critic_review",
                    {
                        "project_id": pid,
                        "iteration": "v001",
                        "verdict": "PASS",
                        "summary": "Should fail closed on tampered model hash",
                        "evidence": {**v1_evidence, "model_sha256": "0" * 64},
                    },
                )
                assert bad_hash_rev.isError

                missing_render_rev = await session.call_tool(
                    "log_critic_review",
                    {
                        "project_id": pid,
                        "iteration": "v001",
                        "verdict": "PASS",
                        "summary": "Should fail closed when renders are omitted",
                        "evidence": {**v1_evidence, "render_sha256": {}},
                    },
                )
                assert missing_render_rev.isError

            good_rev_v1 = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": (
                        "v001 desk-edge cable clip verified watertight, 0-deg overhangs, "
                        "clean 45-deg bottom chamfer, and valid dual-slot PLA Basic White slicing."
                    ),
                    "blind_read_description": (
                        "Side-lying 38.4x46.9x22 mm C-clamp bracket with 25.36 mm desk opening, "
                        "two rounded snap-in cable pockets on top jaw, and 4 mm spine hole."
                    ),
                    "vqa_checks": [
                        {
                            "question": (
                                "Does the C-clamp jaw gap fit a 25 mm desk with PLA clearance?"
                            ),
                            "expected": "25.36 mm clear gap with rounded inner corners",
                            "observed": (
                                "Verified on Sheet 2 ortho dimensions and Sheet 3 Z-slices."
                            ),
                            "status": "PASS",
                        },
                        {
                            "question": (
                                "Are all overhangs within PLA Basic 45-degree safe threshold?"
                            ),
                            "expected": "0 high-risk faces above bed Z<=0.15 mm band",
                            "observed": (
                                "Sheet 4 overhang heatmap shows emerald bed and safe walls."
                            ),
                            "status": "PASS",
                        },
                        {
                            "question": (
                                "Is the part centered on the P2S bed outside the cutter zone?"
                            ),
                            "expected": "Footprint centered at (0,0) with full bed contact",
                            "observed": (
                                "Sheet 4 bed footprint confirms clean centering and Z_min=0."
                            ),
                            "status": "PASS",
                        },
                    ],
                    "evidence": v1_evidence,
                },
            )
            assert not good_rev_v1.isError, good_rev_v1.content
            assert (v1_dir / IterationFiles.REVIEW_JSON).is_file()
            return pid


async def run_stage2_lock_and_v2_revision(
    repo_root: Path,
    pid: str,
    screenshot_dir: Path,
    *,
    verify_locks: bool,
) -> Path:
    """Execute Step 8: feedback pin, 3-layer LOCKED v001 check, and verified v002 build."""
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    proj_dir = repo_root / "projects" / pid
    v1_dir = proj_dir / ProjectFiles.ITERATIONS_DIR / "v001"
    v1_script = render_desk_clip_script(
        desk_thickness_mm=25.0,
        clip_width_mm=22.0,
        cable_slot_dia_mm=5.5,
        comb_height_mm=11.5,
    )

    with create_mcp_server(
        repo_root=repo_root,
        adapter=MockP2SAdapter(),
        studio_html_path=STUDIO_DIST_HTML,
    ) as server:
        async with mcp_session(server) as session:
            pin_png_b64 = base64.b64encode(valid_png_bytes()).decode("ascii")
            pin_res = await session.call_tool(
                "app_save_feedback_pin",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "pin": {
                        "view_id": "default",
                        "view_revision": view_revision(v1_dir, "default"),
                        "pin_number": 1,
                        "cad_mm": [6.3, 18.0, 22.0],
                        "normal_cad": [0.0, 0.0, 1.0],
                        "brep_face_index": 0,
                        "comment": (
                            "Widen cable retention slots from 5.5 mm to 7.2 mm for braided "
                            "USB-C power cables."
                        ),
                        "severity": "change",
                    },
                    "screenshot_png_b64": f"data:image/png;base64,{pin_png_b64}",
                    "summary": "Braided power cord slot widening",
                },
            )
            assert not pin_res.isError, pin_res.content
            assert pin_res.structuredContent is not None
            fb_id = str(pin_res.structuredContent["feedback_id"])
            interv_dir = proj_dir / ProjectFiles.INTERVENTIONS_DIR
            assert (interv_dir / f"feedback_{fb_id}.json").is_file()
            assert (interv_dir / f"feedback_{fb_id}.png").is_file()

            lock_iteration(proj_dir, "v001", reason="Baseline v001 frozen after feedback pin #1")
            v1_sha_before = sha256_file(v1_dir / IterationFiles.MODEL_3MF)

            if verify_locks:
                with pytest.raises(LockViolationError):
                    assert_path_unlocked(v1_dir / IterationFiles.MODEL_PY, project_dir=proj_dir)

                blocked_build = await session.call_tool(
                    "build_cad_iteration",
                    {"project_id": pid, "iteration": "v001", "script_code": v1_script},
                )
                assert blocked_build.isError
                assert blocked_build.structuredContent is not None
                assert blocked_build.structuredContent["error"] == "cad_prepare_failed"

                hook_resp = invoke_pre_tool_hook(
                    {
                        "hookEventName": "PreToolUse",
                        "cwd": str(proj_dir),
                        "workspacePaths": [str(repo_root)],
                        "toolCall": {
                            "id": "e2e-lock-check-1",
                            "name": "write_file",
                            "args": {"Path": "iterations/v001/model.py"},
                        },
                    }
                )
                assert hook_resp["decision"] == "deny"
                assert "LOCKED" in str(hook_resp.get("reason", "")).upper()

            v2_dir = next_iteration(
                proj_dir,
                summary="v002: Widen cable slots to 7.2 mm per feedback pin #1",
                material=MaterialId.PLA_BASIC,
                parameters={
                    "desk_thickness_mm": 25.0,
                    "clip_width_mm": 22.0,
                    "cable_slot_dia_mm": 7.2,
                    "comb_height_mm": 13.0,
                    "anchor_hole_dia_mm": 4.0,
                    "ams_slot": 2,
                },
                repo_root=repo_root,
                actor="e2e-demo",
            )
            assert v2_dir.name == "v002"

            v2_script = render_desk_clip_script(
                desk_thickness_mm=25.0,
                clip_width_mm=22.0,
                cable_slot_dia_mm=7.2,
                comb_height_mm=13.0,
            )
            build_v2 = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "iteration": "v002",
                    "script_code": v2_script,
                    "material": "pla_basic",
                    "part_slots": [2],
                    "summary": "v002: Widened 7.2 mm cable retention cradles",
                },
            )
            assert not build_v2.isError, build_v2.content
            assert sha256_file(v1_dir / IterationFiles.MODEL_3MF) == v1_sha_before

            glb_v2 = read_glb_json_chunk(v2_dir / IterationFiles.PREVIEW_GLB)
            for actual_dim, exp_dim in zip(
                glb_v2["asset"]["extras"]["source_bbox_mm"], (38.40, 48.36, 22.00), strict=True
            ):
                assert actual_dim == pytest.approx(exp_dim, abs=0.1)

            qa_v2_res = await session.call_tool(
                "run_geometry_qa", {"project_id": pid, "iteration": "v002"}
            )
            assert not qa_v2_res.isError
            assert qa_v2_res.structuredContent is not None
            assert qa_v2_res.structuredContent["ok"] is True

            rp_v2_res = await session.call_tool(
                "generate_render_pack",
                {"project_id": pid, "iteration": "v002", "backend": "auto"},
            )
            assert not rp_v2_res.isError, rp_v2_res.content
            assert rp_v2_res.structuredContent is not None
            rp_v2_hashes = rp_v2_res.structuredContent["render_sha256"]
            v2_renders_dir = v2_dir / IterationFiles.RENDERS_DIR
            for sheet_name in RENDER_SHEET_NAMES:
                sheet_file = v2_renders_dir / sheet_name
                verify_png_non_blank(sheet_file, expected_size=(1600, 1000))
                assert sha256_file(sheet_file) == rp_v2_hashes[sheet_name]
                shutil.copy2(sheet_file, screenshot_dir / f"e2e_{sheet_name}")

            v2_plate = build_desk_clip_gcode_3mf(v2_dir / IterationFiles.PLATE_GCODE_3MF)
            v2_model_sha = sha256_file(v2_dir / IterationFiles.MODEL_3MF)
            v2_slice = parse_sliced_3mf(v2_plate, model_sha256=v2_model_sha)
            assert isinstance(v2_slice, SlicerQAReport)
            assert v2_slice.ok is True and v2_slice.status == "pass"
            v2_slice = mock_cli_report(v2_slice, v2_plate, proj_dir)
            v2_slice_path = v2_dir / IterationFiles.QA_SLICE
            v2_slice_path.write_text(v2_slice.model_dump_json(indent=2) + "\n", encoding="utf-8")

            dec2_res = await session.call_tool(
                "log_decision",
                {
                    "project_id": pid,
                    "iteration": "v002",
                    "category": "tolerance",
                    "title": "Widen dual cable slots to 7.2 mm + 0.28 mm PLA sliding clearance",
                    "rationale": (
                        "Accommodates braided 60W/100W USB-C power cords per feedback pin #1 "
                        "while maintaining >=6.6 mm structural webs between cradles."
                    ),
                    "focus": {
                        "position_cad_mm": [48.0, 48.0, 38.0],
                        "target_cad_mm": [0.0, 14.0, 11.0],
                        "overlay": "none",
                    },
                },
            )
            assert not dec2_res.isError

            v2_rev = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v002",
                    "verdict": "PASS",
                    "summary": (
                        "v002 widened 7.2 mm cable cradles verified clean across all 4 sheets."
                    ),
                    "blind_read_description": (
                        "38.4x48.4x22 mm white PLA C-clamp desk clip with two wider braided-cable "
                        "cradles, 45-deg bottom chamfer, and 4.0 mm spine anchor hole."
                    ),
                    "vqa_checks": [
                        {
                            "question": (
                                "Are the dual cable cradles widened to 7.2 mm with intact webs?"
                            ),
                            "expected": "7.2 mm slots with >=6.6 mm structural webs and Z_min=0",
                            "observed": "Confirmed on Sheet 2 ortho dims and Sheet 3 sections.",
                            "status": "PASS",
                        },
                        {
                            "question": (
                                "Are all overhangs and bottom chamfers printable without supports?"
                            ),
                            "expected": "45-deg bottom chamfer and 0 unsupported overhangs",
                            "observed": "Sheet 4 overhang map shows zero steep overhangs.",
                            "status": "PASS",
                        },
                        {
                            "question": (
                                "Does the 4.0 mm spine anchor hole clear the jaw walls cleanly?"
                            ),
                            "expected": "Centered 4.0 mm bore with >=2.0 mm surrounding wall",
                            "observed": "Confirmed on Sheet 1 beauty view and Sheet 3 Z-slices.",
                            "status": "PASS",
                        },
                    ],
                    "evidence": {
                        "view_revision": view_revision(v2_dir, "default"),
                        "model_sha256": v2_model_sha,
                        "qa_geometry_sha256": sha256_file(v2_dir / IterationFiles.QA_GEOMETRY),
                        "qa_slice_sha256": sha256_file(v2_slice_path),
                        "plate_sha256": sha256_file(v2_plate),
                        "render_sha256": rp_v2_hashes,
                    },
                },
            )
            assert not v2_rev.isError, v2_rev.content
            return v2_plate
