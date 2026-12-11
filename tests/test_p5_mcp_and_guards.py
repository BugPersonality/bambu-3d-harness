"""Wire-level Phase P5 MCP tool visibility, fail-closed pause_print, and human controls."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw

from harness.config import IterationFiles, PrintFiles, ProjectFiles
from harness.contracts import (
    PlateObjectInfo,
    PrinterConnectionMode,
    PrinterRunState,
    StagedPrintTicket,
    WatchdogHealth,
)
from harness.mcp_server import (
    APP_ONLY_TOOL_NAMES,
    MODEL_VISIBLE_TOOL_NAMES,
    create_mcp_server,
)
from harness.printer.base import submitted_job_name
from harness.printer.mock_adapter import MockP2SAdapter
from harness.printer.submission import print_selection
from harness.printer.telemetry import decode_hms_code
from harness.project import read_ledger, sha256_file
from harness.validators.slicer_qa import parse_sliced_3mf
from tests.factories import (
    full_checklist_ack_dict,
    log_valid_pass_review,
    mcp_session,
    mock_cli_report,
    setup_staged_print_project,
)


def _write_distinct_png(path: Path, color: tuple[int, int, int], label: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (96, 64), color=color)
    draw = ImageDraw.Draw(img)
    draw.text((8, 24), label, fill=(255, 255, 255))
    img.save(path, format="PNG")
    return path


def _inject_multi_object_plate(iter_dir: Path, proj_dir: Path, *, pre_skip: bool = False) -> None:
    """Replace v001 plate.gcode.3mf & qa-slice.json with a 3-object skip-capable plate."""
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
    slice_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config><plate>"
        '<metadata key="index" value="1"/>'
        '<metadata key="prediction" value="1800"/>'
        '<metadata key="weight" value="30.0"/>'
        '<metadata key="label_object_enabled" value="true"/>'
        '<filament id="1" type="PLA" color="#F4D03F" used_m="10.0" used_g="29.0" flush_g="1.0"/>'
        f'<object identify_id="1610" name="Clock Housing" skipped="{str(pre_skip).lower()}"/>'
        '<object identify_id="1611" name="Bracket Lid" skipped="false"/>'
        '<object identify_id="1612" name="Cable Clip" skipped="false"/>'
        "</plate></config>"
    )
    plate_json = {
        "bbox_objects": [
            {"id": 1610, "name": "Clock Housing", "bbox": [20.0, 20.0, 90.0, 90.0], "area": 4900.0},
            {"id": 1611, "name": "Bracket Lid", "bbox": [110.0, 20.0, 170.0, 80.0], "area": 3600.0},
            {"id": 1612, "name": "Cable Clip", "bbox": [20.0, 120.0, 80.0, 180.0], "area": 3600.0},
        ],
        "version": 2,
    }
    with zipfile.ZipFile(plate_path, "w") as zf:
        zf.writestr("Metadata/slice_info.config", slice_xml)
        zf.writestr("Metadata/plate_1.json", json.dumps(plate_json))
        zf.writestr("Metadata/plate_1.gcode", "; total layer number: 90\nG28\n")

    model_sha = sha256_file(iter_dir / IterationFiles.MODEL_3MF)
    rep = parse_sliced_3mf(plate_path, model_sha256=model_sha)
    rep = mock_cli_report(rep, plate_path, proj_dir)
    (iter_dir / IterationFiles.QA_SLICE).write_text(
        rep.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


async def test_p5_mcp_tool_visibility_and_fail_closed_pause_print(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
    pid, proj_dir, _iter_dir = setup_staged_print_project(tmp_path)
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server) as session:
            # 1. Verify exact wire visibility for P5 tools
            tools_res = await session.list_tools()
            dumped = tools_res.model_dump(mode="json", by_alias=True, exclude_none=True)
            by_name: dict[str, dict[str, Any]] = {t["name"]: t for t in dumped["tools"]}

            assert "get_print_monitor_status" in MODEL_VISIBLE_TOOL_NAMES
            assert by_name["get_print_monitor_status"].get("_meta", {}).get("ui", {}).get(
                "visibility"
            ) != ["app"]

            for app_tool in (
                "app_pause_print",
                "app_resume_print",
                "app_stop_print",
                "app_skip_objects",
                "app_set_chamber_light",
                "app_acknowledge_watchdog_alert",
            ):
                assert app_tool in APP_ONLY_TOOL_NAMES
                assert by_name[app_tool]["_meta"]["ui"]["visibility"] == ["app"], (
                    f"{app_tool} MUST be strictly human-only (invisible to LLM)"
                )

            # 2. Both pause_print and app_pause_print blocked when printer is IDLE
            r_idle = await session.call_tool(
                "pause_print", {"project_id": pid, "reason": "idle test"}
            )
            assert r_idle.isError and r_idle.structuredContent is not None
            assert r_idle.structuredContent["paused"] is False
            assert r_idle.structuredContent["error"] == "printer_not_running"

            r_app_idle = await session.call_tool(
                "app_pause_print", {"project_id": pid, "reason": "idle human pause"}
            )
            assert r_app_idle.isError and r_app_idle.structuredContent is not None
            assert r_app_idle.structuredContent["paused"] is False
            assert r_app_idle.structuredContent["error"] == "printer_not_running"

            # Put printer in healthy RUNNING state
            adapter.set_state(PrinterRunState.RUNNING)
            adapter.set_temperatures(
                nozzle_temp_c=220.0, nozzle_target_c=220.0, bed_temp_c=55.0, bed_target_c=55.0
            )

            # 3. 0 evidence frames on healthy RUNNING print -> FAIL-CLOSED!
            r_zero = await session.call_tool(
                "pause_print", {"project_id": pid, "reason": "looks weird"}
            )
            assert r_zero.isError and r_zero.structuredContent is not None
            assert r_zero.structuredContent["paused"] is False
            assert r_zero.structuredContent["error"] == "insufficient_visual_evidence"
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # 4. Only 1 valid image frame -> FAIL-CLOSED!
            ev_dir = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.SNAPSHOTS_DIR
            f1 = _write_distinct_png(ev_dir / "ev1.png", (40, 20, 20), "frame-1")
            f1_dup = ev_dir / "ev1_copy.png"
            f1_dup.write_bytes(f1.read_bytes())  # Identical SHA-256!
            f2 = _write_distinct_png(ev_dir / "ev2.png", (20, 40, 80), "frame-2")
            fake_txt = ev_dir / "fake.png"
            fake_txt.write_text("not an image", encoding="utf-8")

            r_one = await session.call_tool(
                "pause_print",
                {
                    "project_id": pid,
                    "reason": "suspected spaghetti",
                    "evidence_kind": "visual",
                    "evidence_frames": [str(f1.relative_to(proj_dir))],
                },
            )
            assert r_one.isError and r_one.structuredContent is not None
            assert r_one.structuredContent["paused"] is False
            assert r_one.structuredContent["error"] == "insufficient_visual_evidence"

            # 5. Duplicate image (same SHA-256) + fake text -> only 1 digest -> BLOCKED!
            r_dup = await session.call_tool(
                "pause_print",
                {
                    "project_id": pid,
                    "evidence_kind": "visual",
                    "evidence_frames": [
                        str(f1.relative_to(proj_dir)),
                        str(f1_dup.relative_to(proj_dir)),
                        str(fake_txt.relative_to(proj_dir)),
                    ],
                },
            )
            assert r_dup.isError and r_dup.structuredContent is not None
            assert r_dup.structuredContent["error"] == "insufficient_visual_evidence"

            # 6. Spoofed hms_critical / thermal claims on healthy printer -> FAIL-CLOSED!
            r_spoof_hms = await session.call_tool(
                "pause_print",
                {"project_id": pid, "evidence_kind": "hms_critical", "reason": "fake hms"},
            )
            assert r_spoof_hms.isError and r_spoof_hms.structuredContent is not None
            assert r_spoof_hms.structuredContent["error"] == "unverified_hms_claim"

            r_spoof_th = await session.call_tool(
                "pause_print",
                {"project_id": pid, "evidence_kind": "thermal", "reason": "fake thermal"},
            )
            assert r_spoof_th.isError and r_spoof_th.structuredContent is not None
            assert r_spoof_th.structuredContent["error"] == "unverified_thermal_claim"

            # 7. >= 2 distinct existing valid image frames -> ALLOWED!
            r_two = await session.call_tool(
                "pause_print",
                {
                    "project_id": pid,
                    "reason": "confirmed spaghetti across 2 frames",
                    "evidence_kind": "visual",
                    "evidence_frames": [
                        str(f1.relative_to(proj_dir)),
                        str(f2.relative_to(proj_dir)),
                    ],
                },
            )
            assert not r_two.isError and r_two.structuredContent is not None
            assert r_two.structuredContent["paused"] is True
            assert r_two.structuredContent["verified_evidence_count"] == 2
            assert adapter.get_telemetry().state is PrinterRunState.PAUSE

            # 8. Real live hms_critical -> ALLOWED!
            adapter.set_state(PrinterRunState.RUNNING)
            adapter.add_hms_alert(decode_hms_code(raw_code="0300_0200_0001_0001"))
            r_real_hms = await session.call_tool(
                "pause_print",
                {"project_id": pid, "evidence_kind": "hms_critical", "reason": "nozzle fault"},
            )
            assert not r_real_hms.isError and r_real_hms.structuredContent is not None
            assert r_real_hms.structuredContent["paused"] is True
            assert adapter.get_telemetry().state is PrinterRunState.PAUSE


async def test_job_controls_require_live_identity_and_wait_for_lan_confirmation(
    tmp_path: Path, dummy_studio_html: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid, project, iteration = setup_staged_print_project(tmp_path)
    _inject_multi_object_plate(iteration, project)
    log_valid_pass_review(project, iteration)
    adapter = MockP2SAdapter()
    sent: list[str] = []
    with create_mcp_server(
        repo_root=tmp_path, adapter=adapter, studio_html_path=dummy_studio_html
    ) as server:
        async with mcp_session(server) as session:
            stage = await session.call_tool(
                "stage_print_job", {"project_id": pid, "iteration": "v001"}
            )
            assert stage.structuredContent
            ticket = StagedPrintTicket.model_validate(stage.structuredContent["ticket"])
            path = project / "prints" / ticket.ticket_id / "staged.json"
            args = {"project_id": pid, "print_id": ticket.ticket_id}
            other = ticket.model_copy(update={"project_id": "2026-12-09-other-project"})
            name = submitted_job_name(ticket)
            foreign = submitted_job_name(other)
            assert name != foreign and name.startswith("p001-") and foreign.startswith("p001-")
            controls: list[tuple[str, dict[str, Any], str]] = [
                ("resume_print", {"human_issue_resolved_confirmed": True}, "resumed"),
                ("stop_print", {"confirm_cancel": True}, "stopped"),
                ("skip_objects", {"human_skip_confirmed": True, "object_ids": [1610]}, "skipped"),
            ]
            for action, extra, flag in controls:

                def send(*_args: Any, expected_job_name: str, cmd: str = action) -> bool:
                    assert expected_job_name == name
                    sent.append(cmd)
                    return True

                monkeypatch.setattr(adapter, action, send)
                for live_name, status in (
                    (foreign, "started"),
                    (None, "started"),
                    (name, "submitted"),
                    (name, "staged"),
                    (name, "simulated"),
                    (name, "started"),
                ):
                    current = ticket.model_copy(update={"status": status})
                    path.write_text(current.model_dump_json(), encoding="utf-8")
                    adapter._telemetry = adapter.get_telemetry().model_copy(
                        update={
                            "mode": PrinterConnectionMode.PHASE1_LAN_DEV,
                            "state": PrinterRunState.PAUSE,
                            "active_job_name": live_name,
                        }
                    )
                    before = len(sent)
                    response = await session.call_tool(f"app_{action}", {**args, **extra})
                    data = response.structuredContent
                    assert data and data[flag] is False and "skipped_object_ids" not in data
                    if live_name != name or status != "started":
                        assert response.isError and data["error"] == "job_mismatch"
                        assert len(sent) == before
                    else:
                        assert not response.isError and data["submission_status"] == "submitted"
                        assert sent[before:] == [action]
                        assert StagedPrintTicket.model_validate_json(path.read_bytes()) == current
            assert sent == ["resume_print", "stop_print", "skip_objects"]
            assert not {"print_stopped", "objects_skipped", "print_resumed"}.intersection(
                e.event_type for e in read_ledger(project)
            )

            adapter._telemetry = adapter.get_telemetry().model_copy(
                update={"state": PrinterRunState.RUNNING, "active_job_name": None}
            )
            monkeypatch.setattr(adapter, "pause_print", lambda: True)
            pause = await session.call_tool("app_pause_print", {"project_id": pid, "reason": "hot"})
            assert not pause.isError and pause.structuredContent
            assert pause.structuredContent["submission_status"] == "submitted"
            assert pause.structuredContent["paused"] is False


async def test_p5_watchdog_autostart_studio_state_and_human_only_controls(
    tmp_path: Path,
    dummy_studio_html: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_WATCHDOG_ADVISORY_ONLY", "0")
    pid, proj_dir, iter_dir = setup_staged_print_project(tmp_path)
    _inject_multi_object_plate(iter_dir, proj_dir)
    log_valid_pass_review(proj_dir, iter_dir)
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server) as session:
            # Stage multi-object print -> StagedPrintTicket carries plate_objects!
            stage_res = await session.call_tool(
                "stage_print_job",
                {"project_id": pid, "iteration": "v001"},
            )
            assert not stage_res.isError and stage_res.structuredContent is not None
            ticket_dict = stage_res.structuredContent["ticket"]
            print_id = str(ticket_dict["ticket_id"])
            assert ticket_dict["label_object_enabled"] is True
            assert len(ticket_dict["plate_objects"]) == 3

            # A simulated submission still exercises the watchdog.
            start_res = await session.call_tool(
                "app_start_print",
                {
                    **print_selection(StagedPrintTicket.model_validate(ticket_dict)),
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": full_checklist_ack_dict(),
                },
            )
            assert not start_res.isError
            wd = server.get_watchdog(project_id=pid, print_id=print_id)
            assert wd is not None and wd.active is True

            # Trigger L001 & L003 milestones and verify StudioStatePayload.print_monitor + HTTP 200
            adapter.advance_print(layer_num=1, progress_pct=3, stage_code=0)
            adapter.advance_print(layer_num=3, progress_pct=10, stage_code=0)
            assert wd.wait_idle()

            mon_res = await session.call_tool(
                "get_print_monitor_status", {"project_id": pid, "print_id": print_id}
            )
            assert not mon_res.isError and mon_res.structuredContent is not None
            pm = mon_res.structuredContent["print_monitor"]
            assert pm["active"] is True
            assert pm["health"] == WatchdogHealth.GREEN.value
            assert [m["milestone"] for m in pm["milestones"]] == ["L001", "L003"]
            expected_prefix = f"/projects/{pid}/prints/{print_id}/snapshots/"
            assert pm["latest_snapshot_url"].startswith(expected_prefix)

            studio_res = await session.call_tool("app_get_studio_state", {"project_id": pid})
            assert not studio_res.isError and studio_res.structuredContent is not None
            assert studio_res.structuredContent["print_monitor"] is not None
            snap_url = studio_res.structuredContent["print_monitor"]["latest_snapshot_url"]
            with httpx.Client(base_url=server.asset_server.base_url, timeout=5.0) as client:
                resp = client.get(snap_url)
                assert resp.status_code == 200

            # Toggle chamber light (human-only)
            led_off = await session.call_tool(
                "app_set_chamber_light", {"on": False, "project_id": pid}
            )
            assert not led_off.isError and adapter.get_telemetry().chamber_light_on is False
            led_on = await session.call_tool(
                "app_set_chamber_light", {"on": True, "project_id": pid}
            )
            assert not led_on.isError and adapter.get_telemetry().chamber_light_on is True

            # app_skip_objects gates:
            # 1. Unconfirmed blocked
            sk_unconf = await session.call_tool(
                "app_skip_objects",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1610],
                    "human_skip_confirmed": False,
                },
            )
            assert sk_unconf.isError

            # 2. Unknown identify_id blocked
            sk_bad_id = await session.call_tool(
                "app_skip_objects",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [9999],
                    "human_skip_confirmed": True,
                },
            )
            assert sk_bad_id.isError

            # 3. Skipping ALL objects blocked (advises app_stop_print)
            sk_all = await session.call_tool(
                "app_skip_objects",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1610, 1611, 1612],
                    "human_skip_confirmed": True,
                },
            )
            assert sk_all.isError and sk_all.structuredContent is not None
            assert any("app_stop_print" in r for r in sk_all.structuredContent["reasons"])

            # 4. Cumulative skip [1610] -> [1610, 1611], then last remaining [1612] BLOCKED!
            sk1 = await session.call_tool(
                "app_skip_objects",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1610],
                    "human_skip_confirmed": True,
                },
            )
            assert not sk1.isError and sk1.structuredContent is not None
            assert sk1.structuredContent["skipped_object_ids"] == [1610]

            sk2 = await session.call_tool(
                "app_skip_objects",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1611],
                    "human_skip_confirmed": True,
                },
            )
            assert not sk2.isError and sk2.structuredContent is not None
            assert sk2.structuredContent["skipped_object_ids"] == [1610, 1611]

            sk_last = await session.call_tool(
                "app_skip_objects",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1612],
                    "human_skip_confirmed": True,
                },
            )
            assert sk_last.isError

            # Inject clumping HMS -> watchdog auto-pauses; test app_resume_print gates!
            adapter.add_hms_alert(decode_hms_code(raw_code="0C00_0300_0002_001C"))
            assert wd.wait_idle()
            assert adapter.get_telemetry().state is PrinterRunState.PAUSE

            # Acknowledge alert via app_acknowledge_watchdog_alert
            cur_mon = wd.get_status()
            assert len(cur_mon.active_alerts) >= 1
            ack_res = await session.call_tool(
                "app_acknowledge_watchdog_alert",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "event_id": cur_mon.active_alerts[0].event_id,
                },
            )
            assert not ack_res.isError

            # app_resume_print blocked while unconfirmed OR while clumping HMS still active
            res_unconf = await session.call_tool(
                "app_resume_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "human_issue_resolved_confirmed": False,
                },
            )
            assert res_unconf.isError

            res_hms_blk = await session.call_tool(
                "app_resume_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "human_issue_resolved_confirmed": True,
                },
            )
            assert res_hms_blk.isError

            # Clear HMS -> confirmed resume succeeds!
            adapter.clear_hms_alerts()
            res_ok = await session.call_tool(
                "app_resume_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "human_issue_resolved_confirmed": True,
                },
            )
            assert not res_ok.isError and res_ok.structuredContent is not None
            assert res_ok.structuredContent["resumed"] is True
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # app_stop_print strictly requires confirm_cancel=True
            stop_unconf = await session.call_tool(
                "app_stop_print",
                {"project_id": pid, "print_id": print_id, "confirm_cancel": False},
            )
            assert stop_unconf.isError
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            stop_ok = await session.call_tool(
                "app_stop_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "confirm_cancel": True,
                    "reason": "User cancelled test print",
                },
            )
            assert not stop_ok.isError and stop_ok.structuredContent is not None
            assert stop_ok.structuredContent["stopped"] is True
            assert adapter.get_telemetry().state is PrinterRunState.FAILED

            # Stopping a simulation must never suggest that a physical print was cancelled.
            staged_after = StagedPrintTicket.model_validate_json(
                (proj_dir / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.STAGED_JSON).read_text(
                    encoding="utf-8"
                )
            )
            assert staged_after.status == "simulated"
            assert (
                proj_dir / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.TELEMETRY_JSON
            ).is_file()
            ledger_types = {e.event_type for e in read_ledger(proj_dir)}
            assert {
                "print_submission",
                "objects_skipped",
                "print_resumed",
                "print_stopped",
                "chamber_light_toggled",
                "watchdog_auto_paused",
            }.issubset(ledger_types)
            assert PlateObjectInfo(identify_id=1610, name="Clock Housing").identify_id == 1610


async def test_pause_print_fail_closed_project_id_path_escape_and_thermal_stage_gating(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
    """HIGH #2 & MEDIUM #5: invalid project_id, mixed path-escape frames, and thermal stage gate."""
    from harness.contracts import PrintMonitorStatus, Severity, WatchdogEvent
    from harness.guards.print_guard import verify_pause_print, verify_resume_print

    pid, proj_dir, _iter_dir = setup_staged_print_project(tmp_path)
    adapter = MockP2SAdapter()

    # Prepare 2 valid frames + outside file + symlink escaping project_dir
    ev_dir = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.SNAPSHOTS_DIR
    f1 = _write_distinct_png(ev_dir / "valid_1.png", (30, 60, 90), "ok-1")
    f2 = _write_distinct_png(ev_dir / "valid_2.png", (90, 60, 30), "ok-2")
    outside_img = _write_distinct_png(tmp_path / "outside.png", (10, 10, 10), "secret")
    symlink_escape = ev_dir / "symlink_escape.png"
    symlink_escape.symlink_to(outside_img)

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server) as session:
            adapter.set_state(PrinterRunState.RUNNING)
            adapter.advance_print(layer_num=2, progress_pct=5, stage_code=0)
            adapter.set_temperatures(
                nozzle_temp_c=220.0, nozzle_target_c=220.0, bed_temp_c=55.0, bed_target_c=55.0
            )

            # 1. Invalid / traversal / empty project_id MUST fail closed with project_not_found
            for bad_pid in ("../escape", "nonexistent-project", "   "):
                r_bad = await session.call_tool(
                    "pause_print",
                    {"project_id": bad_pid, "reason": "bad project"},
                )
                assert r_bad.isError and r_bad.structuredContent is not None
                assert r_bad.structuredContent["error"] == "project_not_found"
                assert r_bad.structuredContent["paused"] is False
                assert adapter.get_telemetry().state is PrinterRunState.RUNNING

                r_app_bad = await session.call_tool(
                    "app_pause_print",
                    {"project_id": bad_pid, "reason": "bad project"},
                )
                assert r_app_bad.isError and r_app_bad.structuredContent is not None
                assert r_app_bad.structuredContent["error"] == "project_not_found"
                assert r_app_bad.structuredContent["paused"] is False
                assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # 2. Mixing ANY path-escape frame (absolute, .., or symlink) with 2 valid frames
            #    MUST fail closed IMMEDIATELY!
            for escape_entry in (
                str(outside_img),
                "/etc/passwd",
                "../../../outside.png",
                str(symlink_escape.relative_to(proj_dir)),
            ):
                r_esc = await session.call_tool(
                    "pause_print",
                    {
                        "project_id": pid,
                        "evidence_kind": "visual",
                        "evidence_frames": [
                            str(f1.relative_to(proj_dir)),
                            str(f2.relative_to(proj_dir)),
                            escape_entry,
                        ],
                    },
                )
                assert r_esc.isError and r_esc.structuredContent is not None
                assert r_esc.structuredContent["error"] == "evidence_path_escape"
                assert r_esc.structuredContent["paused"] is False
                assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # 3. MEDIUM #5: Thermal pause rejected during heating (stg_cur=2) & AMS swap (stg_cur=4)
            #    even when nozzle/bed is >15 C / >10 C below target!
            adapter.set_temperatures(
                nozzle_temp_c=175.0, nozzle_target_c=220.0, bed_temp_c=40.0, bed_target_c=55.0
            )
            for non_extrude_stage in (2, 4):
                adapter.set_stage(non_extrude_stage)
                r_th_blk = await session.call_tool(
                    "pause_print",
                    {"project_id": pid, "evidence_kind": "thermal", "reason": "heating delta"},
                )
                assert r_th_blk.isError and r_th_blk.structuredContent is not None
                assert r_th_blk.structuredContent["error"] == "unverified_thermal_claim"
                assert r_th_blk.structuredContent["paused"] is False
                assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # Even at stage 0, instantaneous unconfirmed delta without sustained watchdog event
            # or sensor-rail fault is REJECTED!
            adapter.set_stage(0)
            r_inst = await session.call_tool(
                "pause_print",
                {"project_id": pid, "evidence_kind": "thermal", "reason": "transient dip"},
            )
            assert r_inst.isError and r_inst.structuredContent is not None
            assert r_inst.structuredContent["error"] == "unverified_thermal_claim"

            # Watchdog sustained thermal_anomaly alert at stage 0, layer >= 1 IS accepted:
            sustained_wd = PrintMonitorStatus(
                active=True,
                project_id=pid,
                print_id="p001",
                active_alerts=[
                    WatchdogEvent(
                        event_id="wd-p001-0001",
                        severity=Severity.CRITICAL,
                        category="thermal_anomaly",
                        title="Sustained nozzle deviation",
                        message="Nozzle deviated >15 C for 35 s",
                        acknowledged=False,
                    )
                ],
            )
            gate_sustained, err_s, _ = verify_pause_print(
                adapter.get_telemetry(),
                evidence_kind="thermal",
                watchdog_status=sustained_wd,
            )
            assert gate_sustained.allowed is True and err_s is None

            # Sensor-rail fault (< 5 C) IS accepted even during non-extrusion stage:
            adapter.set_stage(2)
            adapter.set_temperatures(
                nozzle_temp_c=2.0, nozzle_target_c=220.0, bed_temp_c=55.0, bed_target_c=55.0
            )
            r_rail = await session.call_tool(
                "pause_print",
                {"project_id": pid, "evidence_kind": "thermal", "reason": "open thermistor"},
            )
            assert not r_rail.isError and r_rail.structuredContent is not None
            assert r_rail.structuredContent["paused"] is True
            assert adapter.get_telemetry().state is PrinterRunState.PAUSE

            # 4. LOW #11: verify_resume_print blocks non-zero mc_print_error_code & fault stages
            adapter.set_stage(16)
            adapter.set_print_error(None, mc_print_error_code="0300_4015")
            g_mc = verify_resume_print(adapter.get_telemetry(), human_issue_resolved_confirmed=True)
            assert g_mc.allowed is False
            assert any("motion-controller" in r for r in g_mc.reasons)

            adapter.set_print_error(None, mc_print_error_code=None)
            for fault_stage in (17, 20, 21, 23, 26, 27, 28, 32, 33, 34, 35):
                adapter.set_stage(fault_stage)
                g_fs = verify_resume_print(
                    adapter.get_telemetry(), human_issue_resolved_confirmed=True
                )
                assert g_fs.allowed is False, f"Expected fault stage {fault_stage} to block resume"
                assert any("hardware fault stage" in r for r in g_fs.reasons)

            # Stage 6 (resolved runout) & stage 16 (user pause) remain resumable
            for ok_stage in (6, 16):
                adapter.set_stage(ok_stage)
                g_ok = verify_resume_print(
                    adapter.get_telemetry(), human_issue_resolved_confirmed=True
                )
                assert g_ok.allowed is True


async def test_app_skip_objects_pre_skipped_union_back_to_back_and_project_mismatch(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
    """MEDIUM #6 & LOW #11: pre-skipped objects, stale telemetry union, & ticket mismatch."""
    pid, proj_dir, iter_dir = setup_staged_print_project(tmp_path)
    _inject_multi_object_plate(iter_dir, proj_dir, pre_skip=True)
    log_valid_pass_review(proj_dir, iter_dir)

    # Custom adapter simulating LAN where skip_objects does NOT immediately echo s_obj in telemetry
    class _StaleSkipEchoAdapter(MockP2SAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.sent_skip_payloads: list[list[int]] = []

        def skip_objects(self, obj_ids: Any, *, expected_job_name: str | None = None) -> bool:
            assert expected_job_name == self.get_telemetry().active_job_name
            self.sent_skip_payloads.append(sorted(set(obj_ids)))
            return True  # Deliberately leave self._telemetry.skipped_object_ids stale ([])!

    adapter = _StaleSkipEchoAdapter()
    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server) as session:
            stage_res = await session.call_tool(
                "stage_print_job",
                {"project_id": pid, "iteration": "v001"},
            )
            assert not stage_res.isError and stage_res.structuredContent is not None
            print_id = str(stage_res.structuredContent["ticket"]["ticket_id"])

            staged_path = proj_dir / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.STAGED_JSON
            ticket = stage_res.structuredContent["ticket"]
            t_updated = StagedPrintTicket.model_validate(ticket)
            assert [o.identify_id for o in t_updated.plate_objects if o.skipped] == [1610]
            start_res = await session.call_tool(
                "app_start_print",
                {
                    **print_selection(t_updated),
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": full_checklist_ack_dict(),
                },
            )
            assert not start_res.isError

            # Skip 1611 -> MUST union pre-skipped 1610 => sends [1610, 1611]!
            r1 = await session.call_tool(
                "app_skip_objects",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1611],
                    "human_skip_confirmed": True,
                },
            )
            assert not r1.isError and r1.structuredContent is not None
            assert r1.structuredContent["skipped_object_ids"] == [1610, 1611]
            assert adapter.sent_skip_payloads[-1] == [1610, 1611]

            # Telemetry is still stale (skipped_object_ids == []), yet watchdog knows [1610, 1611]!
            # Attempting to skip the last remaining object [1612] MUST be HARD BLOCKED!
            assert adapter.get_telemetry().skipped_object_ids == []
            r_last = await session.call_tool(
                "app_skip_objects",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1612],
                    "human_skip_confirmed": True,
                },
            )
            assert r_last.isError and r_last.structuredContent is not None
            assert any(
                "Cannot skip all remaining objects" in r
                for r in r_last.structuredContent["reasons"]
            )

            # Tamper ticket.project_id -> rejected with ticket_project_mismatch
            t_mismatch = t_updated.model_copy(update={"project_id": "2026-12-09-other-project"})
            staged_path.write_text(t_mismatch.model_dump_json(indent=2) + "\n", encoding="utf-8")
            r_mis = await session.call_tool(
                "app_skip_objects",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1611],
                    "human_skip_confirmed": True,
                },
            )
            assert r_mis.isError and r_mis.structuredContent is not None
            assert r_mis.structuredContent["error"] == "ticket_project_mismatch"
