"""Direct unit tests for MCP tool handlers (printer, CAD/QA, Studio app) and runtime."""

from __future__ import annotations

import base64
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from harness import config as config_mod
from harness.cad_sandbox import CadSubprocessResult
from harness.config import (
    ENV_BAMBU_STUDIO_APP,
    STAGED_AMS_DRY_FILENAME,
    STUDIO_HTML_HARD_CAP_BYTES,
    IterationFiles,
    PrintFiles,
    ProjectFiles,
)
from harness.contracts import (
    PrinterRunState,
    ProjectPhase,
    StagedAmsDryTicket,
    StagedPrintTicket,
)
from harness.mcp import runtime as runtime_mod
from harness.mcp import tools_cad_qa, tools_printer, tools_studio_app
from harness.mcp.runtime import (
    FALLBACK_STUDIO_HTML,
    MAX_ARTIFACT_B64_RAW_BYTES,
    MAX_MODEL_TOOL_RESULT_BYTES,
    build_default_adapter,
    read_studio_html_bundle,
    tool_result,
)
from harness.mcp_server import create_mcp_server
from harness.printer.keychain import MacOSKeychainStore, PrinterCredentials
from harness.printer.lan_adapter import BambuP2SLanAdapter
from harness.printer.mock_adapter import MockP2SAdapter
from harness.project import (
    create_project,
    load_project_state,
    lock_iteration,
    next_iteration,
    read_ledger,
    set_project_phase,
    sha256_file,
)
from harness.render.render_pack import RENDER_SHEET_NAMES
from harness.selection import view_revision
from tests.factories import (
    full_checklist_ack_dict,
    log_valid_pass_review,
    setup_isolated_workspace,
    setup_staged_print_project,
    valid_png_bytes,
    write_dummy_studio_html,
)


def _create_server(tmp_path: Path, adapter: Any | None = None) -> tuple[Path, Any]:
    repo = setup_isolated_workspace(tmp_path)
    html = write_dummy_studio_html(repo / "studio" / "dist" / "index.html")
    srv = create_mcp_server(
        repo_root=repo,
        adapter=adapter or MockP2SAdapter(),
        studio_html_path=html,
    )
    return repo, srv


# ---------------------------------------------------------------------------
# 1. mcp/runtime.py unit tests
# ---------------------------------------------------------------------------
def test_runtime_tool_result_partial_trim_and_hard_summary_fallback() -> None:
    # Partial trim keeps keys while capping list length and large text fields
    large_list = [{"idx": i, "blob": "x" * 2000} for i in range(600)]
    res_trimmed = tool_result(
        "Large state summary",
        {
            "ok": True,
            "recent_ledger": large_list,
            "brief_text": "B" * 20_000,
            "design_active_text": "D" * 20_000,
        },
        enforce_model_cap=True,
    )
    sc = res_trimmed.structuredContent
    assert sc is not None
    assert sc["_truncated_for_mcp_cap"] is True
    assert len(sc["recent_ledger"]) == 25
    assert sc["brief_text"].endswith("[truncated]")
    assert len(json.dumps(sc).encode("utf-8")) <= MAX_MODEL_TOOL_RESULT_BYTES

    # Hard summary fallback when payload remains > 950 KiB even after trimming
    huge_other = {"ok": True, "blob": "Z" * (MAX_MODEL_TOOL_RESULT_BYTES + 100_000)}
    res_hard = tool_result("Hard cap fallback text", huge_other, enforce_model_cap=True)
    sc_hard = res_hard.structuredContent
    assert sc_hard is not None
    assert sc_hard["_truncated_for_mcp_cap"] is True
    assert sc_hard["summary"] == "Hard cap fallback text"
    assert "blob" in sc_hard["keys"]


def test_runtime_build_default_adapter_and_studio_html_bundle_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Removed dead compat aliases
    assert not hasattr(runtime_mod, "_build_default_adapter")
    assert not hasattr(config_mod, "STUDIO_BUNDLE_MAX_BYTES")

    # Default mode -> MockP2SAdapter
    monkeypatch.delenv("HARNESS_PRINTER_MODE", raising=False)
    assert isinstance(build_default_adapter(), MockP2SAdapter)

    # LAN mode without Keychain creds -> falls back to MockP2SAdapter
    monkeypatch.setenv("HARNESS_PRINTER_MODE", "lan")
    monkeypatch.setattr(MacOSKeychainStore, "has_credentials", lambda _self, _p="default": False)
    assert isinstance(build_default_adapter(), MockP2SAdapter)

    # LAN mode with Keychain creds -> returns BambuP2SLanAdapter (even if connect raises)
    monkeypatch.setattr(MacOSKeychainStore, "has_credentials", lambda _self, _p="default": True)
    monkeypatch.setattr(
        MacOSKeychainStore,
        "get_credentials",
        lambda _self, _p="default": PrinterCredentials(
            ip="192.168.1.50", serial="01P00A000000001", access_code="12345678"
        ),
    )
    monkeypatch.setattr(
        BambuP2SLanAdapter, "connect", lambda _self: (_ for _ in ()).throw(OSError("offline"))
    )
    lan_adapter = build_default_adapter()
    assert isinstance(lan_adapter, BambuP2SLanAdapter)

    # read_studio_html_bundle edge cases: empty, >10 MiB, missing strict vs fallback
    empty_html = tmp_path / "empty.html"
    empty_html.write_bytes(b"")
    with (
        create_mcp_server(
            repo_root=tmp_path, adapter=MockP2SAdapter(), studio_html_path=empty_html
        ) as srv,
        pytest.raises(ValueError, match="empty"),
    ):
        read_studio_html_bundle(srv)

    huge_html = tmp_path / "huge.html"
    huge_html.write_bytes(b"A" * (STUDIO_HTML_HARD_CAP_BYTES + 1))
    with (
        create_mcp_server(
            repo_root=tmp_path, adapter=MockP2SAdapter(), studio_html_path=huge_html
        ) as srv,
        pytest.raises(ValueError, match="10 MiB"),
    ):
        read_studio_html_bundle(srv)

    missing_html = tmp_path / "absent.html"
    with (
        create_mcp_server(
            repo_root=tmp_path,
            adapter=MockP2SAdapter(),
            studio_html_path=missing_html,
            allow_missing_studio_html=False,
        ) as srv,
        pytest.raises(FileNotFoundError),
    ):
        read_studio_html_bundle(srv)

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=MockP2SAdapter(),
        studio_html_path=missing_html,
        allow_missing_studio_html=True,
    ) as srv:
        assert read_studio_html_bundle(srv) == FALLBACK_STUDIO_HTML


# ---------------------------------------------------------------------------
# 2. mcp/tools_printer.py direct unit tests
# ---------------------------------------------------------------------------
def test_tools_printer_checklist_ack_and_stage_edges(tmp_path: Path) -> None:
    # normalize_checklist_ack: aliases, non-dict, non-bool, confirmed_by_human=False
    ack_alias, errs = tools_printer.normalize_checklist_ack(
        {
            "bed_clear_confirmed": True,
            "plate_verified": True,
            "ventilation_noted": True,
            "nozzle_verified": True,
            "confirmed_by_human": True,
        }
    )
    assert errs == [] and ack_alias is not None and ack_alias.all_confirmed is True

    ack_bad_type, errs_type = tools_printer.normalize_checklist_ack("not-a-dict")  # type: ignore[arg-type]
    assert ack_bad_type is None and errs_type

    ack_int, errs_int = tools_printer.normalize_checklist_ack({"bed_clear_confirmed": 1})
    assert ack_int is None and any("boolean" in e for e in errs_int)

    ack_unconf, errs_unconf = tools_printer.normalize_checklist_ack(
        {**full_checklist_ack_dict(), "confirmed_by_human": False}
    )
    assert ack_unconf is None and any("confirmed_by_human" in e for e in errs_unconf)

    # Non-finite stage_ams_dry inputs return structured error (no OverflowError!)
    repo, srv = _create_server(tmp_path)
    with srv:
        for bad_temp, bad_dur in (
            (float("inf"), 8.0),
            (float("-inf"), 8.0),
            (float("nan"), 8.0),
            (45.0, float("inf")),
            (45.0, float("nan")),
        ):
            res = tools_printer.handle_stage_ams_dry(
                srv, target_material="petg_cf", temp_c=bad_temp, duration_h=bad_dur
            )
            assert res.isError
            assert res.structuredContent is not None
            assert res.structuredContent["error"] == "invalid_ams_dry_ticket"

        # Phase non-regression from PRINT / DONE on stage_print_job
        pid, proj_dir, iter_dir = setup_staged_print_project(repo)
        log_valid_pass_review(proj_dir, iter_dir)
        for terminal_phase in (ProjectPhase.PRINT, ProjectPhase.DONE):
            set_project_phase(proj_dir, terminal_phase)
            st_res = tools_printer.handle_stage_print_job(srv, pid, "v001")
            assert not st_res.isError
            assert load_project_state(proj_dir).phase is terminal_phase

        # A coupon ticket must not advance a newer model without evidence.
        for index in range(2, 12):
            next_iteration(proj_dir, summary=f"Draft {index}", repo_root=repo)
        set_project_phase(proj_dir, ProjectPhase.REVIEW)
        assert not tools_printer.handle_stage_print_job(srv, pid, "v001").isError
        state = load_project_state(proj_dir)
        assert state.active_version == "v011" and state.phase is ProjectPhase.REVIEW


def test_tools_printer_app_start_print_error_paths_and_single_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, srv = _create_server(tmp_path)
    with srv:
        pid, proj_dir, iter_dir = setup_staged_print_project(repo)
        log_valid_pass_review(proj_dir, iter_dir)
        st_res = tools_printer.handle_stage_print_job(srv, pid, "v001")
        assert not st_res.isError
        assert st_res.structuredContent is not None
        print_id = st_res.structuredContent["ticket"]["ticket_id"]
        staged_path = proj_dir / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.STAGED_JSON
        orig_json = staged_path.read_text(encoding="utf-8")
        ticket = st_res.structuredContent["ticket"]

        def start() -> Any:
            return tools_printer.handle_app_start_print(
                srv, pid, print_id, full_checklist_ack_dict(),
                iteration=ticket["iteration"],
                view_id=ticket["view_id"],
                view_revision=ticket["view_revision"],
                plate_sha256=ticket["plate_sha256"],
            )

        # 1. Corrupt ticket JSON
        staged_path.write_text("{corrupt", encoding="utf-8")
        r_corrupt = start()
        assert r_corrupt.isError and r_corrupt.structuredContent is not None
        assert r_corrupt.structuredContent["error"] == "corrupt_ticket"

        # 2. ticket.project_id mismatch
        parsed_ticket = StagedPrintTicket.model_validate_json(orig_json)
        staged_path.write_text(
            parsed_ticket.model_copy(update={"project_id": "2026-12-09-other"}).model_dump_json(),
            encoding="utf-8",
        )
        r_mismatch = start()
        assert r_mismatch.isError and r_mismatch.structuredContent is not None
        assert r_mismatch.structuredContent["error"] == "ticket_project_mismatch"

        staged_path.write_text(
            parsed_ticket.model_copy(update={"ticket_id": "p999"}).model_dump_json(),
            encoding="utf-8",
        )
        assert start().structuredContent["error"] == "ticket_mismatch"
        staged_path.write_text(orig_json, encoding="utf-8")
        with monkeypatch.context() as patch:
            patch.setattr(srv.adapter, "start_print", lambda *_a, **_kw: pytest.fail("adapter"))
            qa = iter_dir / IterationFiles.QA_SLICE
            original_qa = qa.read_bytes()
            qa.chmod(0o644)
            qa.write_bytes(b"{}")
            assert start().structuredContent["error"] == "safety_gate_blocked"
            qa.write_bytes(original_qa)
            qa.chmod(0o444)

        # 3. plate_rel_path traversal escape
        staged_path.write_text(
            parsed_ticket.model_copy(
                update={"plate_rel_path": "../../outside.3mf"}
            ).model_dump_json(),
            encoding="utf-8",
        )
        r_escape = start()
        assert r_escape.isError and r_escape.structuredContent is not None
        assert r_escape.structuredContent["error"] == "plate_path_escape"

        # 4. Adapter RuntimeError caught cleanly + logged to ledger
        staged_path.write_text(orig_json, encoding="utf-8")
        orig_exec = srv.adapter._execute_start_print
        monkeypatch.setattr(
            srv.adapter,
            "_execute_start_print",
            lambda **_kw: (_ for _ in ()).throw(RuntimeError("FTPS reset by peer")),
        )
        r_err = start()
        assert r_err.isError and r_err.structuredContent is not None
        assert r_err.structuredContent["error"] == "printer_adapter_error"
        assert r_err.structuredContent["submission_status"] == "unknown"
        assert StagedPrintTicket.model_validate_json(staged_path.read_bytes()).status == "unknown"
        assert any(
            e.event_type == "print_submission" and e.details["submission_status"] == "unknown"
            for e in read_ledger(proj_dir)
        )

        # 5. Single verification (no duplicate verify_print_execution!) + double-start blocked
        monkeypatch.setattr(srv.adapter, "_execute_start_print", orig_exec)
        tel_calls = 0
        orig_get_tel = srv.adapter.get_telemetry

        def _counting_tel() -> Any:
            nonlocal tel_calls
            tel_calls += 1
            return orig_get_tel()

        monkeypatch.setattr(srv.adapter, "get_telemetry", _counting_tel)
        assert start().isError
        assert tel_calls == 0
        # A distinct attempt requires a new ticket and fresh human review.
        staged = tools_printer.handle_stage_print_job(srv, pid, "v001")
        assert staged.structuredContent
        ticket = staged.structuredContent["ticket"]
        print_id = ticket["ticket_id"]
        r_ok = start()
        assert not r_ok.isError
        # 1 inside start_print + 1 for return payload (previously 3!)
        assert tel_calls == 2

        # Second start on already-started ticket is blocked without touching adapter
        r_dup = start()
        assert r_dup.isError and r_dup.structuredContent is not None
        assert r_dup.structuredContent["started"] is False
        assert iter_dir.is_dir()

        # app_pause_print catches adapter RuntimeError cleanly
        monkeypatch.setattr(
            srv.adapter, "pause_print", lambda: (_ for _ in ()).throw(RuntimeError("MQTT down"))
        )
        r_pause_err = tools_printer.handle_app_pause_print(srv, project_id=pid)
        assert r_pause_err.isError and r_pause_err.structuredContent is not None
        assert r_pause_err.structuredContent["error"] == "printer_adapter_error"


def test_tools_printer_ams_drying_isolation_24v_gate_and_adhoc_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = MockP2SAdapter()
    repo, srv = _create_server(tmp_path, adapter=adapter)
    with srv:
        proj_a = create_project(slug="dry-a", goal="Dry A", repo_root=repo, date_str="2026-12-09")
        proj_b = create_project(slug="dry-b", goal="Dry B", repo_root=repo, date_str="2026-12-09")

        # bool ams_id and non-bool rotate_tray rejected
        r_bool = tools_printer.handle_app_start_ams_drying(
            srv, 45.0, 4.0, ticket_id="bad", ams_id=True
        )
        assert r_bool.isError and r_bool.structuredContent is not None
        assert r_bool.structuredContent["error"] == "invalid_ams_id"

        r_rot = tools_printer.handle_app_start_ams_drying(
            srv, 45.0, 4.0, ticket_id="bad", rotate_tray="yes"  # type: ignore[arg-type]
        )
        assert r_rot.isError and r_rot.structuredContent is not None
        assert r_rot.structuredContent["error"] == "invalid_rotate_tray"

        # Stage 65 C / 8 h for Project A
        s_a = tools_printer.handle_stage_ams_dry(
            srv, target_material="petg_cf", temp_c=65.0, duration_h=8.0, project_id=proj_a.name
        )
        assert not s_a.isError
        assert s_a.structuredContent
        dry_id = s_a.structuredContent["ticket"]["ticket_id"]

        # Blocked dry for Project B MUST NOT corrupt Project A's staged ticket!
        blk_b = tools_printer.handle_app_start_ams_drying(
            srv,
            ticket_id=dry_id,
            temp_c=65.0,
            duration_h=8.0,
            human_pla_removed_confirmed=True,
            project_id=proj_b.name,
        )
        assert blk_b.isError
        ticket_a_mem = srv.get_staged_ams_dry(proj_a.name)
        assert ticket_a_mem is not None and ticket_a_mem.status == "staged"
        disk_a = StagedAmsDryTicket.model_validate_json(
            (proj_a / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME).read_text(encoding="utf-8")
        )
        assert disk_a.status == "staged"

        # Ad-hoc 45 C / 4 h dry on Project A MUST NOT mark the staged 65 C / 8 h ticket "started"!
        adhoc = tools_printer.handle_app_start_ams_drying(
            srv, ticket_id=dry_id, temp_c=45.0, duration_h=4.0, project_id=proj_a.name
        )
        assert adhoc.isError and adhoc.structuredContent
        assert adhoc.structuredContent["error"] == "ticket_mismatch"
        disk_a_after = StagedAmsDryTicket.model_validate_json(
            (proj_a / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME).read_text(encoding="utf-8")
        )
        assert disk_a_after.status == "staged"
        ticket_a_mem_after = srv.get_staged_ams_dry(proj_a.name)
        assert ticket_a_mem_after is not None and ticket_a_mem_after.status == "staged"

        # effective_24v AND gate: hardware=True + caller=False while RUNNING -> BLOCKED!
        def stage_low() -> str:
            stage = tools_printer.handle_stage_ams_dry(
                srv, "pla_basic", 45.0, 4.0, project_id=proj_a.name
            )
            assert stage.structuredContent
            return str(stage.structuredContent["ticket"]["ticket_id"])

        low_id = stage_low()
        adapter.set_external_24v_adapter(True)
        adapter.set_state(PrinterRunState.RUNNING)
        blk_24v = tools_printer.handle_app_start_ams_drying(
            srv,
            ticket_id=low_id,
            temp_c=45.0,
            duration_h=4.0,
            has_external_24v_adapter=False,
            project_id=proj_a.name,
        )
        assert blk_24v.isError and blk_24v.structuredContent is not None
        assert blk_24v.structuredContent["allowed"] is False

        # hardware=True + caller=True while RUNNING -> ALLOWED!
        ok_24v = tools_printer.handle_app_start_ams_drying(
            srv,
            ticket_id=low_id,
            temp_c=45.0,
            duration_h=4.0,
            has_external_24v_adapter=True,
            project_id=proj_a.name,
        )
        assert not ok_24v.isError

        # Adapter RuntimeError caught cleanly
        adapter.set_state(PrinterRunState.IDLE)
        monkeypatch.setattr(
            adapter,
            "_execute_start_ams_drying",
            lambda **_kw: (_ for _ in ()).throw(RuntimeError("MQTT publish error")),
        )
        next_id = stage_low()
        assert next_id != low_id
        stale = tools_printer.handle_app_start_ams_drying(
            srv, ticket_id=low_id, temp_c=45.0, duration_h=4.0, project_id=proj_a.name
        )
        assert stale.isError and stale.structuredContent
        assert stale.structuredContent["error"] == "ticket_mismatch"
        err_dry = tools_printer.handle_app_start_ams_drying(
            srv, ticket_id=next_id, temp_c=45.0, duration_h=4.0, project_id=proj_a.name
        )
        assert err_dry.isError and err_dry.structuredContent is not None
        assert err_dry.structuredContent["error"] == "printer_adapter_error"
        assert err_dry.structuredContent["submission_status"] == "unknown"
        repeat = tools_printer.handle_app_start_ams_drying(
            srv, ticket_id=next_id, temp_c=45.0, duration_h=4.0, project_id=proj_a.name
        )
        assert repeat.isError and repeat.structuredContent
        assert repeat.structuredContent["error"] == "ticket_not_staged"

        # capture_bed_snapshot invalid print_id and adapter failure
        bad_snap = tools_printer.handle_app_capture_bed_snapshot(
            srv, project_id=proj_a.name, print_id="bad_id"
        )
        assert bad_snap.isError and bad_snap.structuredContent is not None
        assert bad_snap.structuredContent["error"] == "invalid_print_id"

        monkeypatch.setattr(
            adapter,
            "capture_bed_snapshot",
            lambda _p: (_ for _ in ()).throw(RuntimeError("cam err")),
        )
        fail_snap = tools_printer.handle_app_capture_bed_snapshot(srv, project_id=proj_a.name)
        assert fail_snap.isError and fail_snap.structuredContent is not None
        assert fail_snap.structuredContent["error"] == "bed_snapshot_failed"


# ---------------------------------------------------------------------------
# 3. mcp/tools_cad_qa.py direct unit tests
# ---------------------------------------------------------------------------
def test_tools_cad_qa_orphan_rollback_qa_phase_and_strict_review_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, srv = _create_server(tmp_path)
    with srv:
        proj_dir = create_project(
            slug="cad-unit", goal="CAD QA unit", repo_root=repo, date_str="2026-12-09"
        )
        pid = proj_dir.name

        # 1. Runtime CAD error when iteration=None rolls back freshly allocated v001 (0 orphans!)
        r_fail = tools_cad_qa.handle_build_cad_iteration(srv, pid, script_code="x = 1 / 0\n")
        assert r_fail.isError and r_fail.structuredContent is not None
        assert r_fail.structuredContent["error"] == "cad_build_failed"
        assert not (proj_dir / ProjectFiles.ITERATIONS_DIR / "v001").exists()
        st = load_project_state(proj_dir)
        assert st.iterations == [] and st.active_version is None

        # 2. Timeout rollback when iteration=None (mock run_cad_subprocess)
        monkeypatch.setattr(
            tools_cad_qa,
            "run_cad_subprocess",
            lambda **_kw: CadSubprocessResult(ok=False, timed_out=True, returncode=-1),
        )
        r_to = tools_cad_qa.handle_build_cad_iteration(
            srv, pid, script_code="import build123d as bd\npart = bd.Box(10, 10, 10)\n"
        )
        assert r_to.isError and r_to.structuredContent is not None
        assert r_to.structuredContent["error"] == "cad_timeout"
        assert not (proj_dir / ProjectFiles.ITERATIONS_DIR / "v001").exists()
        assert load_project_state(proj_dir).iterations == []

        # 3. script_path traversal rejected
        r_trav = tools_cad_qa.handle_build_cad_iteration(srv, pid, script_path="../../etc/passwd")
        assert r_trav.isError

        # 4. Corrupt mesh in run_slicer_qa & generate_render_pack caught cleanly;
        #    slicer_unavailable does NOT advance QA -> SLICE; params.json material fallback works
        v1 = next_iteration(proj_dir, summary="corrupt test", material="petg_cf", repo_root=repo)
        (v1 / IterationFiles.MODEL_3MF).write_bytes(b"NOT A VALID ZIP OR 3MF")
        set_project_phase(proj_dir, ProjectPhase.QA)

        # Invalid backend rejected
        r_bad_be = tools_cad_qa.handle_generate_render_pack(srv, pid, "v001", backend="blender")
        assert r_bad_be.isError and r_bad_be.structuredContent is not None
        assert r_bad_be.structuredContent["error"] == "invalid_backend"

        # Corrupt 3MF in render pack caught cleanly (no uncaught ELib3MFException/OSError)
        r_rp_corrupt = tools_cad_qa.handle_generate_render_pack(srv, pid, "v001", backend="python")
        assert r_rp_corrupt.isError and r_rp_corrupt.structuredContent is not None
        assert r_rp_corrupt.structuredContent["error"] == "render_pack_failed"

        # Slicer unavailable leaves phase at QA (does NOT regress/advance to SLICE!)
        monkeypatch.setenv("HARNESS_BAMBU_STUDIO_CLI", str(tmp_path / "NoBambuStudio"))
        r_unavail = tools_cad_qa.handle_run_slicer_qa(srv, pid, "v001")
        assert not r_unavail.isError and r_unavail.structuredContent is not None
        assert r_unavail.structuredContent["status"] == "slicer_unavailable"
        assert load_project_state(proj_dir).phase is ProjectPhase.QA

        # Slicer QA catches unexpected corrupt ZIP exception cleanly
        monkeypatch.setattr(
            tools_cad_qa,
            "run_tier2_slicer_qa",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("corrupt zip")),
        )
        r_slice_err = tools_cad_qa.handle_run_slicer_qa(srv, pid, "v001")
        assert r_slice_err.isError and r_slice_err.structuredContent is not None
        assert r_slice_err.structuredContent["error"] == "slicer_qa_error"

        # 5. log_critic_review enforces all 4 RENDER_SHEET_NAMES on PASS
        pid2, proj_dir2, iter_dir2 = setup_staged_print_project(repo)
        renders_dir2 = iter_dir2 / IterationFiles.RENDERS_DIR
        all_renders = {name: sha256_file(renders_dir2 / name) for name in RENDER_SHEET_NAMES}
        base_evidence = {
            "view_revision": view_revision(iter_dir2, "default"),
            "model_sha256": sha256_file(iter_dir2 / IterationFiles.MODEL_3MF),
            "qa_geometry_sha256": sha256_file(iter_dir2 / IterationFiles.QA_GEOMETRY),
            "qa_slice_sha256": sha256_file(iter_dir2 / IterationFiles.QA_SLICE),
            "plate_sha256": sha256_file(iter_dir2 / IterationFiles.PLATE_GCODE_3MF),
        }
        vqa_ok = [
            {
                "question": "Is footprint flat on bed?",
                "expected": "Z_min=0",
                "observed": "Flat on sheet 4",
                "status": "PASS",
            }
        ]
        # Only 1 of 4 sheets -> BLOCKED!
        r_one_sheet = tools_cad_qa.handle_log_critic_review(
            srv,
            pid2,
            "v001",
            verdict="PASS",
            summary="Only 1 sheet",
            blind_read_description="Flat calibration coupon.",
            vqa_checks=vqa_ok,
            evidence={
                **base_evidence,
                "render_sha256": {
                    IterationFiles.SHEET1_ISO: all_renders[IterationFiles.SHEET1_ISO]
                },
            },
        )
        assert r_one_sheet.isError and r_one_sheet.structuredContent is not None
        assert r_one_sheet.structuredContent["error"] == "review_blocked"

        # Empty VQA or blind_read -> BLOCKED!
        r_no_vqa = tools_cad_qa.handle_log_critic_review(
            srv,
            pid2,
            "v001",
            verdict="PASS",
            summary="No VQA",
            blind_read_description="",
            vqa_checks=[],
            evidence={**base_evidence, "render_sha256": all_renders},
        )
        assert r_no_vqa.isError and r_no_vqa.structuredContent is not None
        assert r_no_vqa.structuredContent["error"] == "review_blocked"

        # Missing project & invalid verdict
        r_no_proj = tools_cad_qa.handle_log_critic_review(
            srv, "2026-12-09-nope", "v001", verdict="FAIL", summary="x", evidence={}
        )
        assert r_no_proj.isError and r_no_proj.structuredContent is not None
        assert r_no_proj.structuredContent["error"] == "project_not_found"

        # Locked iteration rejected on geometry QA & slicer QA
        lock_iteration(proj_dir2, "v001", reason="Freeze")
        r_lk_geom = tools_cad_qa.handle_run_geometry_qa(srv, pid2, "v001")
        assert r_lk_geom.isError and r_lk_geom.structuredContent is not None
        assert r_lk_geom.structuredContent["error"] == "geometry_qa_blocked"


# ---------------------------------------------------------------------------
# 4. mcp/tools_studio_app.py direct unit tests
# ---------------------------------------------------------------------------
def test_tools_studio_app_png_b64_artifact_bambu_and_concept_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # decode_validated_png_b64: valid data URI, >6 MiB, truncated IDAT, bad b64
    raw_png = valid_png_bytes(32, 32)
    b64_png = base64.b64encode(raw_png).decode("ascii")
    assert tools_studio_app.decode_validated_png_b64(f"data:image/png;base64,{b64_png}") == raw_png

    with pytest.raises(ValueError, match="Invalid base64"):
        tools_studio_app.decode_validated_png_b64("!!!not-base64!!!")

    with pytest.raises(ValueError, match="Empty"):
        tools_studio_app.decode_validated_png_b64("")

    oversized_b64 = base64.b64encode(b"\x89PNG" + b"0" * MAX_ARTIFACT_B64_RAW_BYTES).decode("ascii")
    with pytest.raises(ValueError, match="byte limit"):
        tools_studio_app.decode_validated_png_b64(oversized_b64)

    # Truncated PNG IDAT stream rejected
    truncated_b64 = base64.b64encode(raw_png[:-12]).decode("ascii")
    with pytest.raises(ValueError, match="Corrupt"):
        tools_studio_app.decode_validated_png_b64(truncated_b64)

    repo, srv = _create_server(tmp_path)
    with srv:
        proj_dir = create_project(
            slug="app-unit", goal="Studio app unit", repo_root=repo, date_str="2026-12-09"
        )
        v1 = next_iteration(proj_dir, summary="v1", repo_root=repo)
        (v1 / IterationFiles.MODEL_3MF).write_bytes(b"PK\x03\x04small-3mf")

        # app_get_artifact_b64: >6 MiB rejected
        big_stl = v1 / IterationFiles.MODEL_STL
        big_stl.write_bytes(b"0" * (MAX_ARTIFACT_B64_RAW_BYTES + 16))
        r_big = tools_studio_app.handle_app_get_artifact_b64(
            srv, proj_dir.name, f"iterations/v001/{IterationFiles.MODEL_STL}"
        )
        assert r_big.isError and r_big.structuredContent is not None
        assert r_big.structuredContent["error"] == "artifact_too_large"

        # app_get_artifact_b64: non-regular FIFO file rejected
        fifo_path = v1 / "renders" / "pipe.png"
        os.mkfifo(fifo_path)
        r_fifo = tools_studio_app.handle_app_get_artifact_b64(
            srv, proj_dir.name, "iterations/v001/renders/pipe.png"
        )
        assert r_fifo.isError and r_fifo.structuredContent is not None
        assert r_fifo.structuredContent["error"] in {"forbidden_artifact", "artifact_not_found"}

        # A caller supplies the visible selection, never an arbitrary path.
        from harness.selection import view_revision

        revision = view_revision(v1, "default")
        r_bad_fn = tools_studio_app.handle_app_open_in_bambu_studio(
            srv, proj_dir.name, "v001", "plate:../evil.3mf", revision
        )
        assert r_bad_fn.isError and r_bad_fn.structuredContent is not None
        assert r_bad_fn.structuredContent["error"] == "invalid_selection"

        fake_app = tmp_path / "BambuStudio.app"
        monkeypatch.setenv(ENV_BAMBU_STUDIO_APP, str(fake_app))
        r_unavail = tools_studio_app.handle_app_open_in_bambu_studio(
            srv, proj_dir.name, "v001", "default", revision
        )
        assert not r_unavail.isError and r_unavail.structuredContent is not None
        assert r_unavail.structuredContent["status"] == "bambu_studio_unavailable"

        fake_app.mkdir()
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("open failed")),
        )
        r_launch_err = tools_studio_app.handle_app_open_in_bambu_studio(
            srv, proj_dir.name, "v001", "default", revision
        )
        assert r_launch_err.isError and r_launch_err.structuredContent is not None
        assert r_launch_err.structuredContent["error"] == "bambu_launch_failed"

        # app_select_concept phase transitions: INTAKE -> MODEL, QA stays QA
        r_sel = tools_studio_app.handle_app_select_concept(
            srv, proj_dir.name, "concept_A", notes="Best grip"
        )
        assert not r_sel.isError
        assert load_project_state(proj_dir).phase is ProjectPhase.MODEL
        assert load_project_state(proj_dir).selected_concept_id == "concept_A"

        set_project_phase(proj_dir, ProjectPhase.QA)
        r_sel2 = tools_studio_app.handle_app_select_concept(srv, proj_dir.name, "concept_B")
        assert not r_sel2.isError
        assert load_project_state(proj_dir).phase is ProjectPhase.QA
        assert load_project_state(proj_dir).selected_concept_id == "concept_B"
