"""Stage M5 full-lifecycle E2E tests: 25 mm desk-edge cable clip + 10-min P2S coupon.

Decomposed into 4 independently runnable ``@pytest.mark.e2e`` lifecycle stages running
inside isolated ``tmp_path`` workspaces (zero repo pollution):
1. Stage 1: MCP wire visibility, project scaffolding, design-log compiler + FTS5,
   Track A parametric CAD (``tests/fixtures/desk_clip_cad.py``) + 10-min coupon,
   Tier 1 Geometry QA, 4-sheet Render Pack, Tier 2 Slicer QA, Decision Card & Critic Review.
2. Stage 2: Feedback pin, 3-layer immutable ``LOCKED`` ``v001`` enforcement (guard/MCP/hook),
   ``v002`` parametric revision, ``stage_print_job``, 1-byte SHA-256 tamper & AMS >48 C gates.
3. Stage 3: Live Playwright Chromium Metal WebGL E2E against built ``studio/dist/index.html``
   via ``studio/scripts/e2e_verify.mjs`` (zero embedded JS).
4. Stage 4: P6 ``harvest_retro`` caliper postmortem with zero ``workshop/`` auto-mutation.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from harness.cad_lib.coupons import build_p2s_calibration_coupon
from harness.cad_lib.export import export_iteration_artifacts
from harness.config import PrintFiles, ProjectFiles
from harness.contracts import FitClass, MaterialId, PrinterRunState, StagedPrintTicket
from harness.mcp_server import create_mcp_server
from harness.memory import PostmortemMeasurement, PrintPostmortemRecord, harvest_retro
from harness.printer.p2s_adapter import MockP2SAdapter, default_p2s_ams_trays
from harness.printer.submission import print_selection
from harness.project import create_project, read_ledger, sha256_file
from harness.validators.geometry_qa import run_geometry_qa
from tests.e2e_helpers import (
    E2E_PID,
    clone_repo,
    resolve_screenshot_dir,
    run_stage1_v1_setup,
    run_stage2_lock_and_v2_revision,
)
from tests.factories import (
    STUDIO_DIR,
    STUDIO_DIST_HTML,
    STUDIO_E2E_SCRIPT,
    full_checklist_ack_dict,
    mcp_session,
    setup_isolated_workspace,
    verify_png_non_blank,
)


@pytest.fixture(scope="module")
def _e2e_stage_cache(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Module-scoped cache so independent staged tests avoid redundant CAD builds."""
    return {"base": tmp_path_factory.mktemp("e2e_cache"), "v1": None, "v2": None}


@pytest.mark.e2e
@pytest.mark.slow
async def test_e2e_cad_qa_render_pack_and_memory_lifecycle(
    isolated_workspace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _e2e_stage_cache: dict[str, Any],
) -> None:
    """Stages 1-7: MCP tools, design-log compiler, v001 CAD + coupon, Tier 1/2 QA, renders."""
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_APP", str(tmp_path / "NoBambuStudio.app"))

    await run_stage1_v1_setup(isolated_workspace, verify_full=True)

    # Cache clean v001 workspace snapshot for downstream staged tests
    if _e2e_stage_cache["v1"] is None:
        v1_cache = _e2e_stage_cache["base"] / "v1_repo"
        shutil.copytree(isolated_workspace, v1_cache)
        _e2e_stage_cache["v1"] = v1_cache

    # Build & verify the 10-min Day-1 P2S calibration coupon alongside the project
    coupon_dir = tmp_path / "p2s_coupon_check"
    coupon_part = build_p2s_calibration_coupon(
        MaterialId.PLA_BASIC, include_pin=True, engrave_labels=True
    )
    coupon_export = export_iteration_artifacts(
        coupon_part, coupon_dir, material=MaterialId.PLA_BASIC
    )
    assert len(coupon_export.glb_extras.brep_faces) > 50
    coupon_qa = run_geometry_qa(
        coupon_export.threemf_path,
        step_path=coupon_export.step_path,
        material=MaterialId.PLA_BASIC,
    )
    assert coupon_qa.ok is True
    assert coupon_qa.z_min_mm == pytest.approx(0.0, abs=1e-3)
    assert coupon_qa.walls is not None and coupon_qa.walls.hard_fail_count == 0
    assert coupon_qa.floating_islands == []


@pytest.mark.e2e
@pytest.mark.slow
async def test_e2e_lock_immutability_v002_and_print_ams_safety_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _e2e_stage_cache: dict[str, Any],
) -> None:
    """Stages 8-9: Feedback pin, LOCKED v001 3-layer gate, v002 revision, print & AMS gates."""
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_APP", str(tmp_path / "NoBambuStudio.app"))

    if _e2e_stage_cache["v1"] is None:
        v1_cache = setup_isolated_workspace(_e2e_stage_cache["base"] / "v1_build")
        await run_stage1_v1_setup(v1_cache, verify_full=False)
        _e2e_stage_cache["v1"] = v1_cache

    repo_root = clone_repo(_e2e_stage_cache["v1"], tmp_path)
    proj_dir = repo_root / "projects" / E2E_PID
    shot_dir = resolve_screenshot_dir(tmp_path)

    v2_plate = await run_stage2_lock_and_v2_revision(
        repo_root, E2E_PID, shot_dir, verify_locks=True
    )

    # Cache clean v002 workspace snapshot right before Stage 9 physical gate mutations
    if _e2e_stage_cache["v2"] is None:
        v2_cache = _e2e_stage_cache["base"] / "v2_repo"
        shutil.copytree(repo_root, v2_cache)
        _e2e_stage_cache["v2"] = v2_cache

    adapter = MockP2SAdapter()
    with create_mcp_server(
        repo_root=repo_root,
        adapter=adapter,
        studio_html_path=STUDIO_DIST_HTML,
    ) as server:
        async with mcp_session(server) as session:
            stage_res = await session.call_tool(
                "stage_print_job", {"project_id": E2E_PID, "iteration": "v002"}
            )
            assert not stage_res.isError, stage_res.content
            assert stage_res.structuredContent is not None
            print_id = str(stage_res.structuredContent["ticket"]["ticket_id"])
            assert print_id == "p001"
            staged_json_path = (
                proj_dir / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.STAGED_JSON
            )
            assert staged_json_path.is_file()
            staged_ticket = StagedPrintTicket.model_validate_json(
                staged_json_path.read_text(encoding="utf-8")
            )
            assert staged_ticket.plate_sha256 == sha256_file(v2_plate)
            assert "15 m²" in staged_ticket.air_quality_advisory
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            full_ack = full_checklist_ack_dict()
            start_args = {
                **print_selection(staged_ticket),
                "project_id": E2E_PID, "print_id": print_id, "checklist_ack": full_ack,
            }

            # Tamper 1 byte in plate.gcode.3mf (even past OS read-only auto-lock) -> MUST REJECT
            original_plate_bytes = v2_plate.read_bytes()
            tampered_bytes = bytearray(original_plate_bytes)
            tampered_bytes[-1] ^= 0x01
            v2_plate.chmod(0o644)
            v2_plate.write_bytes(bytes(tampered_bytes))

            tamper_res = await session.call_tool(
                "app_start_print",
                start_args,
            )
            assert tamper_res.isError
            assert tamper_res.structuredContent is not None
            assert tamper_res.structuredContent["allowed"] is False
            assert any("SHA-256" in r for r in tamper_res.structuredContent["reasons"])
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            # Restore untampered plate -> app_start_print SUCCEEDS
            v2_plate.write_bytes(original_plate_bytes)
            v2_plate.chmod(0o444)
            start_res = await session.call_tool(
                "app_start_print",
                start_args,
            )
            assert not start_res.isError, start_res.content
            assert start_res.structuredContent is not None
            assert start_res.structuredContent["allowed"] is True
            assert start_res.structuredContent["started"] is False
            assert start_res.structuredContent["submission_status"] == "simulated"
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # Reset mock printer to IDLE -> test AMS 2 Pro >48 C PLA-melt hardware interlocks
            adapter.set_state(PrinterRunState.IDLE)

            async def stage_dry(temp: int) -> dict[str, Any]:
                cycle = {"temp_c": temp, "duration_h": 8 if temp == 65 else 4,
                         "project_id": E2E_PID}
                staged = await session.call_tool("stage_ams_dry", {
                    **cycle, "target_material": "petg_cf" if temp == 65 else "pla_basic",
                })
                assert not staged.isError and staged.structuredContent
                return {**cycle, "ticket_id": staged.structuredContent["ticket"]["ticket_id"]}

            dry_block_pla = await session.call_tool(
                "app_start_ams_drying",
                {**await stage_dry(65), "human_pla_removed_confirmed": True},
            )
            assert dry_block_pla.isError
            assert dry_block_pla.structuredContent is not None
            assert dry_block_pla.structuredContent["allowed"] is False
            assert any("PLA" in r for r in dry_block_pla.structuredContent["reasons"])

            dry_ok_45 = await session.call_tool(
                "app_start_ams_drying",
                await stage_dry(45),
            )
            assert not dry_ok_45.isError, dry_ok_45.content
            assert dry_ok_45.structuredContent is not None
            assert dry_ok_45.structuredContent["allowed"] is True
            assert dry_ok_45.structuredContent["submission_status"] == "simulated"
            assert adapter.get_telemetry().ams_temp_c == pytest.approx(45.0)

            adapter.stop_ams_drying()
            adapter.remove_pla_spools()
            hot_cycle = await stage_dry(65)
            dry_block_unconfirmed = await session.call_tool(
                "app_start_ams_drying",
                {**hot_cycle, "human_pla_removed_confirmed": False},
            )
            assert dry_block_unconfirmed.isError
            assert dry_block_unconfirmed.structuredContent is not None
            assert dry_block_unconfirmed.structuredContent["allowed"] is False
            assert any(
                "human_pla_removed_confirmed" in r
                for r in dry_block_unconfirmed.structuredContent["reasons"]
            )

            dry_ok_65 = await session.call_tool(
                "app_start_ams_drying",
                {**hot_cycle, "human_pla_removed_confirmed": True},
            )
            assert not dry_ok_65.isError, dry_ok_65.content
            assert dry_ok_65.structuredContent is not None
            assert dry_ok_65.structuredContent["allowed"] is True
            assert dry_ok_65.structuredContent["submission_status"] == "simulated"
            assert adapter.get_telemetry().ams_temp_c == pytest.approx(65.0)

    # Final ledger integrity check across full lifecycle
    ledger_events = {e.event_type for e in read_ledger(proj_dir)}
    for expected_evt in (
        "project_created",
        "cad_built",
        "geometry_qa",
        "render_pack",
        "slicer_qa",
        "decision_logged",
        "critic_review",
        "feedback_pin",
        "iteration_locked",
        "print_staged",
        "print_blocked",
        "print_submission",
        "ams_dry_blocked",
        "ams_dry_submission",
    ):
        assert expected_evt in ledger_events, f"Missing lifecycle event: {expected_evt}"


@pytest.mark.e2e
@pytest.mark.slow
async def test_e2e_playwright_3d_studio_live_webgl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _e2e_stage_cache: dict[str, Any],
) -> None:
    """Stage 10: Real Playwright Chromium Metal WebGL E2E via ``studio/scripts/e2e_verify.mjs``."""
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_APP", str(tmp_path / "NoBambuStudio.app"))

    if _e2e_stage_cache["v2"] is None:
        if _e2e_stage_cache["v1"] is None:
            v1_cache = setup_isolated_workspace(_e2e_stage_cache["base"] / "v1_for_pw")
            await run_stage1_v1_setup(v1_cache, verify_full=False)
            _e2e_stage_cache["v1"] = v1_cache
        v2_cache = clone_repo(_e2e_stage_cache["v1"], _e2e_stage_cache["base"] / "v2_for_pw")
        await run_stage2_lock_and_v2_revision(
            v2_cache, E2E_PID, _e2e_stage_cache["base"] / "v2_shots", verify_locks=False
        )
        _e2e_stage_cache["v2"] = v2_cache

    repo_root = clone_repo(_e2e_stage_cache["v2"], tmp_path)
    shot_dir = resolve_screenshot_dir(tmp_path)

    adapter = MockP2SAdapter()
    adapter.set_state(PrinterRunState.IDLE)
    adapter.set_temperatures(nozzle_temp_c=32.0, bed_temp_c=26.0)
    adapter.set_ams_trays(default_p2s_ams_trays())

    with create_mcp_server(
        repo_root=repo_root,
        adapter=adapter,
        studio_html_path=STUDIO_DIST_HTML,
    ) as server:
        async with mcp_session(server) as session:
            stage_res = await session.call_tool(
                "stage_print_job", {"project_id": E2E_PID, "iteration": "v002"}
            )
            assert not stage_res.isError
            assert stage_res.structuredContent is not None
            print_id = str(stage_res.structuredContent["ticket"]["ticket_id"])
            snap_res = await session.call_tool(
                "app_capture_bed_snapshot", {"project_id": E2E_PID, "print_id": print_id}
            )
            assert not snap_res.isError

        node_bin = shutil.which("node")
        assert node_bin is not None, "Node.js is required for Playwright 3D Studio verification"
        assert STUDIO_E2E_SCRIPT.is_file(), f"Missing {STUDIO_E2E_SCRIPT}"
        assert (STUDIO_DIR / "node_modules" / "playwright").exists(), (
            "Playwright must be installed in studio/node_modules"
        )

        studio_url = f"{server.asset_server.base_url}/studio?project={E2E_PID}&iteration=v002"
        pw_env = dict(os.environ)
        pw_env["E2E_STUDIO_URL"] = studio_url
        pw_env["E2E_OUT_DIR"] = str(shot_dir)
        pw_env["E2E_DECISION_ID"] = "D-001"

        pw_proc = await asyncio.to_thread(
            subprocess.run,
            [node_bin, str(STUDIO_E2E_SCRIPT)],
            cwd=str(STUDIO_DIR),
            env=pw_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=90,
            check=False,
        )
        assert pw_proc.returncode == 0, (
            f"Playwright 3D Studio E2E failed (rc={pw_proc.returncode}):\n"
            f"STDOUT:\n{pw_proc.stdout}\nSTDERR:\n{pw_proc.stderr}"
        )
        pw_lines = [ln.strip() for ln in pw_proc.stdout.splitlines() if ln.strip()]
        pw_summary = json.loads(pw_lines[-1])
        assert pw_summary["ok"] is True, pw_summary
        assert pw_summary["consoleErrors"] == []
        assert pw_summary["pageErrors"] == []
        assert pw_summary["webglErrors"] == []
        assert pw_summary["externalRequests"] == []
        assert pw_summary["plateActive"] is True
        assert pw_summary["harnessCleanedOnDiff"] is True
        assert pw_summary["startPrintDisabledInitially"] is True
        assert pw_summary["dryDisabledNoConfirm"] is True
        assert pw_summary["dryDisabledWithPlaLoaded"] is True
        assert "M620 swaps: 2" in pw_summary["gcodeHudText"]
        assert "PLA" in pw_summary["blockReasonText"]

        for shot_name in (
            "e2e_studio_overview.png",
            "e2e_studio_overhang.png",
            "e2e_studio_diff.png",
            "e2e_studio_gcode.png",
            "e2e_studio_preflight.png",
        ):
            verify_png_non_blank(
                shot_dir / shot_name,
                expected_size=(1280, 800),
                min_bytes=15_000,
            )


@pytest.mark.e2e
def test_e2e_p6_retro_harvest_caliper_postmortem(isolated_workspace: Path) -> None:
    """Stage 11: P6 retro_harvest caliper postmortem proposals with zero workshop auto-mutation."""
    proj_dir = create_project(
        slug="desk-cable-clip",
        goal="25 mm desk-edge C-clamp cable organizer clip in white PLA Basic",
        repo_root=isolated_workspace,
        date_str="2026-12-09",
    )
    assert proj_dir.name == E2E_PID

    ws_dir = isolated_workspace / "workshop"
    ws_hashes_before = {p.name: sha256_file(p) for p in sorted(ws_dir.iterdir()) if p.is_file()}

    pm_dir = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.POSTMORTEM_DIR
    pm_dir.mkdir(parents=True, exist_ok=True)
    postmortem = PrintPostmortemRecord(
        print_id="p001",
        iteration="v002",
        material_id=MaterialId.PLA_BASIC,
        outcome="success",
        defects=[],
        measurements=[
            PostmortemMeasurement(
                feature="spine_anchor_hole_4mm",
                expected_mm=4.0,
                measured_mm=3.85,
                fit_class=FitClass.SNUG,
                fit_result="too_tight",
            ),
            PostmortemMeasurement(
                feature="desk_25mm_jaw_gap",
                expected_mm=25.36,
                measured_mm=25.34,
                fit_class=FitClass.SNUG,
                fit_result="perfect",
            ),
        ],
        notes=(
            "Clip snaps onto 25 mm desk cleanly and braided USB-C cords seat smoothly, "
            "but nominal 4.0 mm spine anchor hole measured 3.85 mm (0.15 mm undersize)."
        ),
    )
    (pm_dir / "postmortem_01.json").write_text(
        postmortem.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    retro = harvest_retro(proj_dir, repo_root=isolated_workspace, verified_date="2026-12-09")
    assert retro.project_id == E2E_PID
    assert retro.postmortems_analyzed == 1
    assert retro.recurring_defects.get("fit_too_tight", 0) >= 1

    snug_patches = [
        p
        for p in retro.calibration_proposals
        if p.material_id == MaterialId.PLA_BASIC and p.fit_class is FitClass.SNUG
    ]
    assert len(snug_patches) == 1
    patch = snug_patches[0]
    assert patch.field_path == "materials.pla_basic.clearances.snug_mm"
    assert patch.current_value_mm == pytest.approx(0.18)
    assert patch.proposed_value_mm > patch.current_value_mm
    assert patch.delta_mm > 0.0
    assert "xy_hole_compensation_mm=0.0" in patch.rationale

    assert any(prop.rule_id == "CAL-04" for prop in retro.ace_proposals)
    assert "materials.pla_basic.clearances.snug_mm" in retro.summary_markdown

    ws_hashes_after = {p.name: sha256_file(p) for p in sorted(ws_dir.iterdir()) if p.is_file()}
    assert ws_hashes_after == ws_hashes_before
