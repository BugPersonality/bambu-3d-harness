"""End-to-end integration tests for Stage P0 merged seams (`p0-printer` + `p0-security`).

Verifies:
1. ``stage_print_job`` -> ``StagedPrintTicket.filament_slots`` -> ``BambuP2SLanAdapter``
   positional ``ams_mapping`` + ``stage_ams_dry`` / ``app_start_ams_drying`` defaulting
   ``ams_id`` from ``telemetry.primary_ams_id``.
2. Zero ``human_requested`` dead bypass in ``verify_pause_print`` and ``app_pause_print``
   delegating state/online gating to ``verify_app_pause_print`` across both MCP UI-token
   and standalone HTTP + Touch ID transports.
"""

from __future__ import annotations

import hashlib
import inspect
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from harness.config import STAGED_AMS_DRY_FILENAME, IterationFiles, PrintFiles, ProjectFiles
from harness.contracts import (
    GeometryQAReport,
    MaterialId,
    StagedAmsDryTicket,
    StagedPrintTicket,
)
from harness.guards.print_guard import verify_pause_print
from harness.mcp.runtime import UI_TOKEN_ARG_KEY
from harness.mcp_server import create_mcp_server
from harness.printer import (
    BambuP2SLanAdapter,
    InMemoryCredentialStore,
    PrinterCredentials,
)
from harness.printer.local_auth import (
    CallbackLocalAuthVerifier,
    LocalAuthContext,
    LocalAuthResult,
)
from harness.project import create_project, next_iteration, read_ledger, sha256_file
from harness.validators.slicer_qa import parse_sliced_3mf
from tests.factories import (
    full_checklist_ack_dict,
    log_valid_pass_review,
    mcp_session,
    mock_cli_report,
    setup_isolated_workspace,
    write_dummy_studio_html,
)


def _write_multispool_plate_3mf(plate_path: Path) -> str:
    """Create a realistic ``.gcode.3mf`` using non-contiguous 1-based slots 2 and 4."""
    slice_info_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>\n"
        "  <plate>\n"
        '    <metadata key="index" value="1"/>\n'
        '    <metadata key="prediction" value="1800"/>\n'
        '    <metadata key="weight" value="22.50"/>\n'
        '    <filament id="1" type="PLA" color="#F4D03F" used_m="0.00" used_g="0.00"/>\n'
        '    <filament id="2" type="PLA" color="#F8F9FA" used_m="3.20" used_g="9.50"/>\n'
        '    <filament id="4" type="PLA" color="#1F2937" used_m="4.40" used_g="13.00"/>\n'
        "  </plate>\n"
        "</config>\n"
    )
    gcode = (
        "; total layer number: 90\n"
        "M620 S1A\n"
        "G1 X10 Y10 E1.0 F1800\n"
        "M620 S3A\n"
        "G1 X20 Y20 E1.2 F1800\n"
        "M620 S255\n"
    )
    expected_md5 = hashlib.md5(gcode.encode("utf-8")).hexdigest().upper()
    plate_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(plate_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("Metadata/slice_info.config", slice_info_xml)
        zf.writestr("Metadata/plate_1.gcode", gcode)
        zf.writestr("Metadata/plate_1.gcode.md5", f"{expected_md5}\n")
    return expected_md5


def _setup_lan_project_for_slots_2_and_4(
    repo: Path,
) -> tuple[str, Path, Path, str]:
    """Create a fully verified project whose ``qa-slice.json`` carries ``filament_slots=[2, 4]``."""
    proj_dir = create_project(
        slug="p0-seam-multispool",
        goal="P0 seam test for filament_slots -> positional ams_mapping",
        repo_root=repo,
        date_str="2026-12-10",
    )
    iter_dir = next_iteration(proj_dir)

    model_path = iter_dir / IterationFiles.MODEL_3MF
    model_path.write_bytes(b"PK\x03\x04p0-seam-model")
    model_sha = sha256_file(model_path)

    geom = GeometryQAReport(
        ok=True,
        status="pass",
        material=str(MaterialId.PLA_BASIC),
        part_materials=[str(MaterialId.PLA_BASIC)],
        model_path=f"iterations/{iter_dir.name}/{IterationFiles.MODEL_3MF}",
        model_sha256=model_sha,
        bbox_mm=(40.0, 30.0, 20.0),
        volume_cm3=12.0,
        triangle_count=512,
    )
    geom_path = iter_dir / IterationFiles.QA_GEOMETRY
    geom_path.write_text(geom.model_dump_json(indent=2), encoding="utf-8")
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
    expected_md5 = _write_multispool_plate_3mf(plate_path)
    report = parse_sliced_3mf(plate_path, model_sha256=model_sha)
    assert report.filament_slots == [2, 4]
    slice_report = mock_cli_report(report, plate_path, proj_dir)
    (iter_dir / IterationFiles.QA_SLICE).write_text(slice_report.model_dump_json(indent=2))
    log_valid_pass_review(proj_dir, iter_dir)
    return proj_dir.name, proj_dir, iter_dir, expected_md5


def _build_lan_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[BambuP2SLanAdapter, list[dict[str, Any]], list[str]]:
    """Build an offline ``BambuP2SLanAdapter`` capturing FTPS uploads and MQTT publishes."""
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.99",
                serial="01P00A000000999",
                access_code="12345678",
            )
        }
    )
    adapter = BambuP2SLanAdapter(store, timeout_s=5.0)
    published: list[dict[str, Any]] = []
    uploaded_names: list[str] = []

    def _fake_upload(_data: bytes, name: str) -> str:
        uploaded_names.append(name)
        return f"ftp:///cache/{name}"

    monkeypatch.setattr(adapter, "_upload_plate_bytes", _fake_upload)
    monkeypatch.setattr(adapter, "_publish", lambda payload: published.append(dict(payload)))
    return adapter, published, uploaded_names


@pytest.mark.anyio
async def test_p0_seam_stage_print_job_filament_slots_to_lan_positional_ams_mapping_and_dry_primary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``stage_print_job`` -> ``StagedPrintTicket.filament_slots`` -> ``LanP2SAdapter``
    positional ``ams_mapping`` AND ``stage_ams_dry``/``app_start_ams_drying`` primary AMS default.
    """
    repo = setup_isolated_workspace(tmp_path)
    studio_html = write_dummy_studio_html(tmp_path / "studio.html")
    pid, proj_dir, _iter_dir, expected_md5 = _setup_lan_project_for_slots_2_and_4(repo)

    adapter, published, uploaded_names = _build_lan_adapter(monkeypatch)
    # Ingest live pushall with AMS unit id=1 (primary_ams_id=1) and empty plate_type in IDLE
    adapter.ingest_mqtt_message(
        {
            "print": {
                "gcode_state": "IDLE",
                "nozzle_diameter": 0.4,
                "plate_type": "",
                "ams": {
                    "ams": [
                        {
                            "id": "1",
                            "humidity_raw": "24",
                            "tray": [
                                {"id": "0", "tray_type": "PLA"},
                                {"id": "1", "tray_type": "PLA"},
                                {"id": "2", "tray_type": "PLA"},
                                {"id": "3", "tray_type": "PLA"},
                            ],
                        }
                    ]
                },
            }
        }
    )
    assert adapter.get_telemetry().primary_ams_id == 1

    server = create_mcp_server(
        repo_root=repo,
        adapter=adapter,
        studio_html_path=studio_html,
    )
    with server:
        async with mcp_session(server, ui_capable=True) as session:
            # 1. stage_print_job propagates slicer_report.filament_slots=[2, 4] into ticket
            r_stage = await session.call_tool(
                "stage_print_job",
                {"project_id": pid, "iteration": "v001"},
            )
            assert not r_stage.isError and r_stage.structuredContent is not None
            ticket_json = r_stage.structuredContent["ticket"]
            print_id = ticket_json["ticket_id"]
            assert ticket_json["filament_slots"] == [2, 4]
            assert ticket_json["required_ams_slots"] == [2, 4]

            persisted_ticket = StagedPrintTicket.model_validate_json(
                (proj_dir / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.STAGED_JSON).read_text(
                    encoding="utf-8"
                )
            )
            assert persisted_ticket.filament_slots == [2, 4]

            # 2. stage_ams_dry omitting ams_id defaults cleanly to telemetry.primary_ams_id (1)
            r_dry_auto = await session.call_tool(
                "stage_ams_dry",
                {
                    "target_material": "pla_basic",
                    "temp_c": 45.0,
                    "duration_h": 4.0,
                    "project_id": pid,
                },
            )
            assert not r_dry_auto.isError and r_dry_auto.structuredContent is not None
            assert r_dry_auto.structuredContent["ticket"]["ams_id"] == 1
            persisted_dry = StagedAmsDryTicket.model_validate_json(
                (proj_dir / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME).read_text(
                    encoding="utf-8"
                )
            )
            assert persisted_dry.ams_id == 1

            # Explicit ams_id=0 still overrides primary_ams_id
            r_dry_explicit = await session.call_tool(
                "stage_ams_dry",
                {
                    "target_material": "pla_basic",
                    "temp_c": 45.0,
                    "duration_h": 4.0,
                    "ams_id": 0,
                },
            )
            assert not r_dry_explicit.isError and r_dry_explicit.structuredContent is not None
            assert r_dry_explicit.structuredContent["ticket"]["ams_id"] == 0

            # 3. app_start_print (UI token verified) runs LanP2SAdapter positional ams_mapping
            r_start = await session.call_tool(
                "app_start_print",
                {
                    **{
                        k: ticket_json[k]
                        for k in ("iteration", "view_id", "view_revision", "plate_sha256")
                    },
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": full_checklist_ack_dict(),
                },
            )
            assert not r_start.isError and r_start.structuredContent is not None
            assert r_start.structuredContent["started"] is False
            assert r_start.structuredContent["submission_status"] == "submitted"
            # IDLE empty plate_type triggers non-blocking warning while checklist confirms plate
            assert any("plate_type" in w for w in r_start.structuredContent["warnings"])
            assert len(uploaded_names) == 1
            assert uploaded_names[0].endswith(".gcode.3mf")
            assert len(published) == 1
            sent_print = published[0]["print"]
            assert sent_print["command"] == "project_file"
            # AMS unit 1: slot 2 -> index 1 = (1*4)+1 = 5; slot 4 -> index 3 = (1*4)+3 = 7
            assert sent_print["ams_mapping"] == [-1, 5, -1, 7]
            assert sent_print["md5"] == expected_md5
            assert sent_print["bed_type"] == "textured_plate"
            assert sent_print["layer_inspect"] is True
            assert sent_print["file"] == uploaded_names[0]

            # 4. app_start_ams_drying omitting ams_id also routes to primary_ams_id=1
            adapter.ingest_mqtt_message(
                {"print": {"gcode_state": "RUNNING", "subtask_name": sent_print["subtask_name"]}}
            )
            adapter.ingest_mqtt_message({"print": {"gcode_state": "IDLE"}})
            r_start_dry = await session.call_tool(
                "app_start_ams_drying",
                {
                    "temp_c": 45.0,
                    "duration_h": 4.0,
                    "project_id": pid,
                    "ticket_id": persisted_dry.ticket_id,
                },
            )
            assert not r_start_dry.isError and r_start_dry.structuredContent is not None
            assert r_start_dry.structuredContent["started"] is False
            assert r_start_dry.structuredContent["submission_status"] == "submitted"
            dry_cmd = published[-1]["print"]
            assert dry_cmd["command"] == "ams_filament_drying"
            assert dry_cmd["ams_id"] == 1


@pytest.mark.anyio
async def test_p0_seam_app_pause_print_via_verify_app_pause_print_ui_token_and_touch_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dead ``human_requested`` bypass is deleted and ``app_pause_print`` delegates to
    ``verify_app_pause_print`` under both UI-token MCP and Touch ID standalone HTTP transports.
    """
    # Zero dead human_requested bypass parameter in verify_pause_print
    assert "human_requested" not in inspect.signature(verify_pause_print).parameters

    repo = setup_isolated_workspace(tmp_path)
    studio_html = write_dummy_studio_html(tmp_path / "studio.html")
    proj_dir = create_project(
        slug="p0-seam-pause",
        goal="Verify app_pause_print guard delegation + UI token + Touch ID",
        repo_root=repo,
        date_str="2026-12-10",
    )
    pid = proj_dir.name

    adapter, published, _uploaded = _build_lan_adapter(monkeypatch)
    adapter.ingest_mqtt_message({"print": {"gcode_state": "IDLE", "nozzle_diameter": 0.4}})

    auth_state: dict[str, LocalAuthResult] = {
        "result": LocalAuthResult(True, "approved", "Touch ID approved")
    }
    verifier = CallbackLocalAuthVerifier(lambda _ctx: auth_state["result"])

    server = create_mcp_server(
        repo_root=repo,
        adapter=adapter,
        studio_html_path=studio_html,
        local_auth_verifier=verifier,
    )
    with server:
        # Part A: UI-capable MCP session (ui_session_token)
        async with mcp_session(server, ui_capable=True, auto_ui_token=False) as session:
            token = await session.fetch_ui_session_token()
            assert token is not None

            # 1. IDLE rejected via verify_app_pause_print (mentions RUNNING or PREPARE)
            r_idle = await session.call_tool(
                "app_pause_print",
                {"project_id": pid, "reason": "idle test", UI_TOKEN_ARG_KEY: token},
            )
            assert r_idle.isError and r_idle.structuredContent is not None
            assert r_idle.structuredContent["error"] == "printer_not_running"
            assert any("PREPARE" in r for r in r_idle.structuredContent["reasons"])
            assert published == []

            # 2. PREPARE without UI token or with forged token is rejected fail-closed
            adapter.ingest_mqtt_message({"print": {"gcode_state": "PREPARE"}})
            r_no_tok = await session.call_tool(
                "app_pause_print",
                {"project_id": pid, "reason": "missing token"},
            )
            assert r_no_tok.isError and r_no_tok.structuredContent is not None
            assert r_no_tok.structuredContent["error"] == "ui_token_required"
            r_bad_tok = await session.call_tool(
                "app_pause_print",
                {"project_id": pid, "reason": "forged token", UI_TOKEN_ARG_KEY: "forged-token"},
            )
            assert r_bad_tok.isError and r_bad_tok.structuredContent is not None
            assert r_bad_tok.structuredContent["error"] == "invalid_ui_token"
            assert published == []

            # 3. PREPARE WITH valid UI token succeeds via verify_app_pause_print!
            r_prep_ok = await session.call_tool(
                "app_pause_print",
                {"project_id": pid, "reason": "UI pause in PREPARE", UI_TOKEN_ARG_KEY: token},
            )
            assert not r_prep_ok.isError and r_prep_ok.structuredContent is not None
            assert r_prep_ok.structuredContent["paused"] is False
            assert r_prep_ok.structuredContent["submission_status"] == "submitted"
            assert len(published) == 1
            assert published[-1]["print"]["command"] == "pause"

            # 4. Offline rejected with printer_offline via verify_app_pause_print
            adapter.disconnect()
            r_off = await session.call_tool(
                "app_pause_print",
                {"project_id": pid, "reason": "offline pause", UI_TOKEN_ARG_KEY: token},
            )
            assert r_off.isError and r_off.structuredContent is not None
            assert r_off.structuredContent["error"] == "printer_offline"
            assert len(published) == 1

        # Part B: Standalone HTTP transport (/api/ui-actions/app_pause_print + Touch ID)
        base_url = server.asset_server.base_url
        ok_headers = {
            "Origin": base_url,
            "Sec-Fetch-Site": "same-origin",
            "X-Harness-UI-Intent": "1",
        }
        adapter.ingest_mqtt_message({"print": {"gcode_state": "PREPARE", "nozzle_diameter": 0.4}})

        with httpx.Client(base_url=base_url, timeout=5.0) as client:
            r_unlock = client.post("/api/ui-auth/unlock", json={}, headers=ok_headers)
            assert r_unlock.status_code == 200

            # Touch ID denied -> 401 and zero MQTT pause published
            auth_state["result"] = LocalAuthResult(False, "denied", "Touch ID cancelled")
            r_deny = client.post(
                "/api/ui-actions/app_pause_print",
                json={"project_id": pid, "reason": "Touch ID denied"},
                headers=ok_headers,
            )
            assert r_deny.status_code == 401
            assert len(published) == 1

            # Touch ID approved in PREPARE -> 200, pauses via verify_app_pause_print + MQTT pause
            auth_state["result"] = LocalAuthResult(True, "approved", "Touch ID approved")
            calls_before = len(verifier.calls)
            r_allow = client.post(
                "/api/ui-actions/app_pause_print",
                json={"project_id": pid, "reason": "Touch ID PREPARE pause"},
                headers=ok_headers,
            )
            assert r_allow.status_code == 200
            body_allow = r_allow.json()
            assert body_allow["ok"] is True
            assert body_allow["structuredContent"]["paused"] is False
            assert body_allow["structuredContent"]["submission_status"] == "submitted"
            assert len(verifier.calls) == calls_before + 1
            ctx: LocalAuthContext = verifier.calls[-1]
            assert ctx.action == "app_pause_print"
            assert len(published) == 2
            assert published[-1]["print"]["command"] == "pause"

            # Touch ID approved in IDLE -> verify_app_pause_print blocks with printer_not_running
            adapter.ingest_mqtt_message({"print": {"gcode_state": "IDLE"}})
            r_idle_http = client.post(
                "/api/ui-actions/app_pause_print",
                json={"project_id": pid, "reason": "Touch ID IDLE pause"},
                headers=ok_headers,
            )
            assert r_idle_http.status_code == 200
            body_idle = r_idle_http.json()
            assert body_idle["ok"] is False
            assert body_idle["isError"] is True
            assert body_idle["structuredContent"]["error"] == "printer_not_running"
            assert len(published) == 2

    # Ledger recorded user actor events
    ledger = read_ledger(proj_dir)
    assert any(
        e.event_type == "print_submission" and e.actor == "user" and e.status == "warn"
        for e in ledger
    )
    assert not any(e.event_type == "print_paused" and e.status == "ok" for e in ledger)
    assert any(
        e.event_type == "print_paused" and e.actor == "user" and e.status == "blocked"
        for e in ledger
    )
