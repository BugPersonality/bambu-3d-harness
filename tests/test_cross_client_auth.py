"""Cross-client zero-self-approval tests (Antigravity MCP App + Codex Standalone Touch ID)."""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any

import httpx
from mcp import types

from harness.asset_server import (
    STANDALONE_ALLOWED_UI_ACTIONS,
    STANDALONE_PHYSICAL_ACTUATION_ACTIONS,
    STANDALONE_SESSION_COOKIE_NAME,
    STANDALONE_UI_INTENT_HEADER,
)
from harness.config import MCP_APP_MIME_TYPE, MCP_STUDIO_RESOURCE_URI, IterationFiles
from harness.contracts import PrinterRunState
from harness.mcp.runtime import (
    APP_ONLY_TOOL_NAMES,
    MCP_UI_EXTENSION_ID,
    MODEL_VISIBLE_TOOL_NAMES,
    PHYSICAL_ACTUATION_TOOL_NAMES,
    UI_TOKEN_META_NAME,
    is_ui_capable_client_params,
)
from harness.mcp_server import create_mcp_server
from harness.printer.local_auth import CallbackLocalAuthVerifier, LocalAuthContext, LocalAuthResult
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.printer.submission import print_selection, read_print_ticket
from harness.project import read_ledger, sha256_file
from tests.factories import (
    extract_ui_session_token_from_html,
    full_checklist_ack_dict,
    log_valid_pass_review,
    mcp_session,
    setup_staged_print_project,
)


def _same_origin_headers(port: int, *, origin: str | None = None) -> dict[str, str]:
    return {
        "Origin": origin if origin is not None else f"http://127.0.0.1:{port}",
        "Sec-Fetch-Site": "same-origin",
        STANDALONE_UI_INTENT_HEADER: "1",
    }


def _stage_ready_print(tmp_path: Path, adapter: MockP2SAdapter) -> tuple[str, Path, Path, str]:
    pid, proj_dir, iter_dir = setup_staged_print_project(tmp_path)
    from harness.guards.print_guard import stage_print_job

    log_valid_pass_review(proj_dir, iter_dir)
    ticket = stage_print_job(proj_dir, "v001", repo_root=tmp_path)
    assert adapter.get_telemetry().state is PrinterRunState.IDLE
    return pid, proj_dir, iter_dir, ticket.ticket_id


def test_allowlist_and_capability_parser_invariants() -> None:
    assert frozenset(APP_ONLY_TOOL_NAMES) == STANDALONE_ALLOWED_UI_ACTIONS
    assert STANDALONE_PHYSICAL_ACTUATION_ACTIONS == PHYSICAL_ACTUATION_TOOL_NAMES
    assert "app_pause_print" in APP_ONLY_TOOL_NAMES
    assert "app_pause_print" in PHYSICAL_ACTUATION_TOOL_NAMES

    # Non-UI client params -> False
    assert is_ui_capable_client_params(None) is False
    base_params = types.InitializeRequestParams(
        protocolVersion=types.LATEST_PROTOCOL_VERSION,
        capabilities=types.ClientCapabilities(),
        clientInfo=types.Implementation(name="codex-cli", version="1.0.0"),
    )
    assert is_ui_capable_client_params(base_params) is False

    # Incompatible mimeTypes -> False
    wrong_mime = types.InitializeRequestParams(
        protocolVersion=types.LATEST_PROTOCOL_VERSION,
        capabilities=types.ClientCapabilities.model_validate(
            {"extensions": {MCP_UI_EXTENSION_ID: {"mimeTypes": ["text/plain"]}}}
        ),
        clientInfo=types.Implementation(name="weird-client", version="1.0.0"),
    )
    assert is_ui_capable_client_params(wrong_mime) is False

    # Valid extensions and experimental forms -> True
    valid_ext = types.InitializeRequestParams(
        protocolVersion=types.LATEST_PROTOCOL_VERSION,
        capabilities=types.ClientCapabilities.model_validate(
            {"extensions": {MCP_UI_EXTENSION_ID: {"mimeTypes": [MCP_APP_MIME_TYPE]}}}
        ),
        clientInfo=types.Implementation(name="antigravity", version="2.0.0"),
    )
    assert is_ui_capable_client_params(valid_ext) is True

    valid_exp = types.InitializeRequestParams(
        protocolVersion=types.LATEST_PROTOCOL_VERSION,
        capabilities=types.ClientCapabilities(
            experimental={MCP_UI_EXTENSION_ID: {"mimeTypes": [MCP_APP_MIME_TYPE]}}
        ),
        clientInfo=types.Implementation(name="antigravity-legacy", version="1.0.0"),
    )
    assert is_ui_capable_client_params(valid_exp) is True


async def test_non_ui_client_omits_and_rejects_all_app_tools_and_never_receives_token(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
    adapter = MockP2SAdapter()
    pid, _proj_dir, _iter_dir, print_id = _stage_ready_print(tmp_path, adapter)

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with mcp_session(server, ui_capable=False) as session:
            # 1. list_tools() MUST omit EVERY app_* tool for Codex CLI / Codex App / Claude Code
            tools_res = await session.list_tools()
            listed_names = {t.name for t in tools_res.tools}
            assert listed_names == set(MODEL_VISIBLE_TOOL_NAMES)
            assert listed_names.isdisjoint(APP_ONLY_TOOL_NAMES)

            # 2. pause_print inputSchema MUST NOT expose human_requested bypass
            pause_tool = next(t for t in tools_res.tools if t.name == "pause_print")
            assert "human_requested" not in pause_tool.inputSchema.get("properties", {})

            # 3. Attempting tools/call on EVERY app_* tool MUST fail closed with ui_session_required
            sample_args: dict[str, dict[str, Any]] = {
                "app_get_studio_state": {},
                "app_get_artifact_b64": {"project_id": pid, "rel_path": "state.json"},
                "app_save_feedback_pin": {
                    "project_id": pid,
                    "iteration": "v001",
                    "pin": {"cad_mm": [0, 0, 0], "comment": "x"},
                },
                "app_open_in_bambu_studio": {"project_id": pid, "iteration": "v001"},
                "app_start_print": {
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": full_checklist_ack_dict(),
                },
                "app_start_ams_drying": {"temp_c": 45.0, "duration_h": 4.0},
                "app_capture_bed_snapshot": {"project_id": pid},
                "app_select_concept": {"project_id": pid, "concept_id": "c1"},
                "app_pause_print": {"project_id": pid},
                "app_resume_print": {
                    "project_id": pid,
                    "print_id": print_id,
                    "human_issue_resolved_confirmed": True,
                },
                "app_stop_print": {
                    "project_id": pid,
                    "print_id": print_id,
                    "confirm_cancel": True,
                },
                "app_skip_objects": {
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1],
                    "human_skip_confirmed": True,
                },
                "app_set_chamber_light": {"on": False},
                "app_acknowledge_watchdog_alert": {
                    "project_id": pid,
                    "print_id": print_id,
                    "event_id": "e1",
                },
                "app_waive_tier3_review": {
                    "project_id": pid,
                    "iteration": "v001",
                    "reason": "non-ui bypass test",
                },
            }
            for app_name in APP_ONLY_TOOL_NAMES:
                res = await session.call_tool(app_name, sample_args[app_name])
                assert res.isError is True, f"Expected ui_session_required for {app_name}"
                assert res.structuredContent is not None
                assert res.structuredContent["error"] == "ui_session_required"
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            # 4. Reading ui://3d-harness/studio.html on non-UI client NEVER injects token
            read_res = await session.read_resource(types.AnyUrl(MCP_STUDIO_RESOURCE_URI))
            html_text = str(read_res.model_dump(mode="json")["contents"][0]["text"])
            assert UI_TOKEN_META_NAME not in html_text
            assert extract_ui_session_token_from_html(html_text) is None

            # 5. open_studio works cleanly for Codex and prints loopback /studio URL without token
            open_res = await session.call_tool("open_studio", {"project_id": pid})
            assert not open_res.isError
            assert open_res.structuredContent is not None
            studio_url = str(open_res.structuredContent["studio_url"])
            assert studio_url.startswith(f"{server.asset_server.base_url}/studio")
            assert UI_TOKEN_META_NAME not in json.dumps(open_res.structuredContent)

            # 6. Model-visible pause_print cannot bypass via human_requested=True
            adapter.set_state(PrinterRunState.RUNNING)
            bypass_res = await session.call_tool(
                "pause_print",
                {"project_id": pid, "reason": "self-pause", "human_requested": True},
            )
            assert bypass_res.isError is True
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING


async def test_ui_capable_session_token_injection_scoping_and_validation(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
    adapter = MockP2SAdapter()
    pid, _proj_dir, _iter_dir, _print_id = _stage_ready_print(tmp_path, adapter)

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
    ) as server:
        async with (
            mcp_session(server, ui_capable=True, auto_ui_token=False) as session_a,
            mcp_session(
                server,
                ui_capable=True,
                auto_ui_token=False,
                ui_extension_in_experimental=True,
            ) as session_b,
        ):
            # 1. Calling app_* BEFORE reading ui://3d-harness/studio.html fails closed
            pre_read = await session_a.call_tool("app_get_studio_state", {})
            assert pre_read.isError is True
            assert pre_read.structuredContent is not None
            assert pre_read.structuredContent["error"] == "ui_token_required"

            # 2. Reading ui://3d-harness/studio.html mints distinct 256-bit tokens per session
            token_a = await session_a.fetch_ui_session_token()
            token_b = await session_b.fetch_ui_session_token()
            assert token_a is not None and len(token_a) >= 40
            assert token_b is not None and len(token_b) >= 40
            assert token_a != token_b

            # 3. Token NEVER leaks in open_studio, GET /studio, GET /api/studio-state, or errors
            open_res = await session_a.call_tool("open_studio", {"project_id": pid})
            assert not open_res.isError
            open_dump = json.dumps(open_res.model_dump(mode="json"))
            assert token_a not in open_dump and token_b not in open_dump

            with httpx.Client(base_url=server.asset_server.base_url, timeout=5.0) as client:
                studio_html = client.get("/studio").text
                assert UI_TOKEN_META_NAME not in studio_html
                assert token_a not in studio_html and token_b not in studio_html

                state_text = client.get(f"/api/studio-state?project={pid}").text
                assert token_a not in state_text and token_b not in state_text

            # 4. Missing, forged, and cross-session tokens MUST fail closed (without leaking token)
            for bad_args, expected_err in (
                ({}, "ui_token_required"),
                ({"_ui_token": "wrong-token"}, "invalid_ui_token"),
                ({"_ui_token": token_b}, "invalid_ui_token"),
            ):
                bad_res = await session_a.call_tool("app_get_studio_state", bad_args)
                assert bad_res.isError is True
                assert bad_res.structuredContent is not None
                assert bad_res.structuredContent["error"] == expected_err
                bad_dump = json.dumps(bad_res.model_dump(mode="json"))
                assert token_a not in bad_dump and token_b not in bad_dump

            # 5. Valid token succeeds via _ui_token argument AND via MCP _meta
            ok_arg = await session_a.call_tool(
                "app_get_studio_state", {"project_id": pid, "_ui_token": token_a}
            )
            assert not ok_arg.isError
            assert token_a not in json.dumps(ok_arg.model_dump(mode="json"))

            ok_meta = await session_b.call_tool(
                "app_get_studio_state",
                {"project_id": pid},
                meta={"harness_ui_token": token_b},
            )
            assert not ok_meta.isError
            assert token_b not in json.dumps(ok_meta.model_dump(mode="json"))

            # 6. app_pause_print works with valid token and logs actor='user'
            adapter.set_state(PrinterRunState.RUNNING)
            pause_ok = await session_a.call_tool(
                "app_pause_print",
                {"project_id": pid, "reason": "UI pause check", "_ui_token": token_a},
            )
            assert not pause_ok.isError
            assert adapter.get_telemetry().state is PrinterRunState.PAUSE


def test_standalone_http_csrf_cookie_ttl_and_per_action_touch_id(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
    adapter = MockP2SAdapter()
    pid, proj_dir, iter_dir, print_id = _stage_ready_print(tmp_path, adapter)
    expected_plate_sha = sha256_file(iter_dir / IterationFiles.PLATE_GCODE_3MF)

    auth_mode: dict[str, Any] = {"result": LocalAuthResult(True, "approved", "Touch ID ok")}
    verifier = CallbackLocalAuthVerifier(lambda _ctx: auth_mode["result"])

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=dummy_studio_html,
        local_auth_verifier=verifier,
        ui_session_ttl_s=60,
    ) as server:
        port = server.asset_server.port
        base = server.asset_server.base_url
        ok_hdrs = _same_origin_headers(port)

        with httpx.Client(base_url=base, timeout=5.0) as client:
            # 1. Status initially locked and available
            r_status0 = client.get("/api/ui-auth/status")
            assert r_status0.status_code == 200
            assert r_status0.json()["standalone_auth_available"] is True
            assert r_status0.json()["unlocked"] is False
            assert "access-control-allow-origin" not in r_status0.headers

            # 2. Strict CSRF / Origin / Fetch Metadata / UI-Intent enforcement on POST /api/ui-*
            # Missing headers (plain curl)
            assert client.post("/api/ui-auth/unlock", json={}).status_code == 403
            # Origin: null
            assert (
                client.post(
                    "/api/ui-auth/unlock",
                    json={},
                    headers={**ok_hdrs, "Origin": "null"},
                ).status_code
                == 403
            )
            # Cross-origin
            assert (
                client.post(
                    "/api/ui-auth/unlock",
                    json={},
                    headers={**ok_hdrs, "Origin": "https://evil.example.com"},
                ).status_code
                == 403
            )
            # Wrong port
            assert (
                client.post(
                    "/api/ui-auth/unlock",
                    json={},
                    headers={**ok_hdrs, "Origin": f"http://127.0.0.1:{port + 1}"},
                ).status_code
                == 403
            )
            # Bad Sec-Fetch-Site
            assert (
                client.post(
                    "/api/ui-auth/unlock",
                    json={},
                    headers={**ok_hdrs, "Sec-Fetch-Site": "cross-site"},
                ).status_code
                == 403
            )
            # Missing X-Harness-UI-Intent
            no_intent = dict(ok_hdrs)
            no_intent.pop(STANDALONE_UI_INTENT_HEADER)
            assert client.post("/api/ui-auth/unlock", json={}, headers=no_intent).status_code == 403
            # OPTIONS on /api/ui-* rejected
            assert (
                client.options(
                    "/api/ui-auth/unlock",
                    headers={"Origin": f"http://127.0.0.1:{port}"},
                ).status_code
                == 403
            )
            assert len(verifier.calls) == 0

            # DNS rebinding Host mismatch rejected on raw TCP socket
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
                raw_post = (
                    f"POST /api/ui-auth/unlock HTTP/1.1\r\n"
                    f"Host: evil.example.com:{port}\r\n"
                    f"Origin: http://127.0.0.1:{port}\r\n"
                    f"Sec-Fetch-Site: same-origin\r\n"
                    f"{STANDALONE_UI_INTENT_HEADER}: 1\r\n"
                    f"Content-Length: 2\r\n"
                    f"Connection: close\r\n\r\n{{}}"
                ).encode("ascii")
                sock.sendall(raw_post)
                raw_resp = sock.recv(4096)
            assert raw_resp.startswith(b"HTTP/1.1 403 ")

            # 3. Denied / unavailable Touch ID on unlock issues NO cookie
            auth_mode["result"] = LocalAuthResult(False, "denied", "User cancelled Touch ID")
            r_deny = client.post("/api/ui-auth/unlock", json={}, headers=ok_hdrs)
            assert r_deny.status_code == 401
            assert "set-cookie" not in r_deny.headers

            auth_mode["result"] = LocalAuthResult(False, "unavailable", "No biometry")
            r_unavail = client.post("/api/ui-auth/unlock", json={}, headers=ok_hdrs)
            assert r_unavail.status_code == 503
            assert "set-cookie" not in r_unavail.headers

            # Action call before unlock rejected 401
            r_locked = client.post(
                "/api/ui-actions/app_get_studio_state", json={}, headers=ok_hdrs
            )
            assert r_locked.status_code == 401
            assert r_locked.json()["error"] == "ui_session_locked"

            # 4. Approved Touch ID unlocks with HttpOnly; SameSite=Strict cookie (not in body)
            auth_mode["result"] = LocalAuthResult(True, "approved", "Touch ID approved")
            r_unlock = client.post("/api/ui-auth/unlock", json={}, headers=ok_hdrs)
            assert r_unlock.status_code == 200
            set_cookie = r_unlock.headers["set-cookie"]
            assert f"{STANDALONE_SESSION_COOKIE_NAME}=" in set_cookie
            assert "HttpOnly" in set_cookie
            assert "SameSite=Strict" in set_cookie
            assert "Path=/api/" in set_cookie
            assert "access-control-allow-origin" not in r_unlock.headers
            assert "access-control-allow-credentials" not in r_unlock.headers
            cookie_val = client.cookies.get(STANDALONE_SESSION_COOKIE_NAME)
            assert cookie_val is not None and len(cookie_val) >= 40
            assert cookie_val not in r_unlock.text
            assert cookie_val not in client.get("/studio").text
            assert cookie_val not in client.get(f"/api/studio-state?project={pid}").text

            # 5. Non-allowlisted tool rejected 403 even while unlocked
            for bad_tool in ("create_project", "pause_print", "stage_print_job", "unknown_tool"):
                r_bad = client.post(
                    f"/api/ui-actions/{bad_tool}",
                    json={},
                    headers=ok_hdrs,
                )
                assert r_bad.status_code == 403
                assert r_bad.json()["error"] == "forbidden_ui_action"

            # 6. Non-actuation app tool succeeds without triggering a 2nd Touch ID prompt
            calls_before = len(verifier.calls)
            r_state = client.post(
                "/api/ui-actions/app_get_studio_state",
                json={"project_id": pid},
                headers=ok_hdrs,
            )
            assert r_state.status_code == 200
            assert r_state.json()["ok"] is True
            assert len(verifier.calls) == calls_before

            # 7. Physical actuation (app_start_print) triggers FRESH Touch ID with ticket context!
            selection = print_selection(read_print_ticket(proj_dir, print_id))
            stale = client.post(
                "/api/ui-actions/app_start_print",
                json={**selection, "iteration": "v011", "project_id": pid,
                      "print_id": print_id, "checklist_ack": full_checklist_ack_dict()},
                headers=ok_hdrs,
            )
            assert stale.status_code == 409
            assert len(verifier.calls) == calls_before
            # First test denied per-action Touch ID -> printer stays IDLE!
            auth_mode["result"] = LocalAuthResult(False, "denied", "Touch ID cancelled on print")
            r_start_deny = client.post(
                "/api/ui-actions/app_start_print",
                json={
                    **selection,
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": full_checklist_ack_dict(),
                },
                headers=ok_hdrs,
            )
            assert r_start_deny.status_code == 401
            assert adapter.get_telemetry().state is PrinterRunState.IDLE
            last_ctx: LocalAuthContext = verifier.calls[-1]
            assert last_ctx.action == "app_start_print"
            assert last_ctx.ticket_id == print_id
            assert last_ctx.iteration == "v001" and last_ctx.view_id == "default"
            assert last_ctx.view_revision == selection["view_revision"]
            assert last_ctx.plate_sha256 == expected_plate_sha
            reason_str = last_ctx.format_localized_reason()
            assert print_id in reason_str
            assert expected_plate_sha[:12] in reason_str

            # Now approve per-action Touch ID -> physical print starts!
            auth_mode["result"] = LocalAuthResult(True, "approved", "Touch ID approved")
            r_start_ok = client.post(
                "/api/ui-actions/app_start_print",
                json={
                    **selection,
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": full_checklist_ack_dict(),
                },
                headers=ok_hdrs,
            )
            assert r_start_ok.status_code == 200
            assert r_start_ok.json()["ok"] is True
            assert r_start_ok.json()["structuredContent"]["started"] is False
            assert r_start_ok.json()["structuredContent"]["submission_status"] == "simulated"
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # 8. Every other physical actuation also triggers fresh per-action Touch ID!
            calls_before_pause = len(verifier.calls)
            r_pause = client.post(
                "/api/ui-actions/app_pause_print",
                json={"project_id": pid, "reason": "Standalone Touch ID pause"},
                headers=ok_hdrs,
            )
            assert r_pause.status_code == 200
            assert len(verifier.calls) == calls_before_pause + 1
            assert verifier.calls[-1].action == "app_pause_print"
            assert adapter.get_telemetry().state is PrinterRunState.PAUSE

            calls_before_resume = len(verifier.calls)
            r_resume = client.post(
                "/api/ui-actions/app_resume_print",
                json={
                    "project_id": pid,
                    "print_id": print_id,
                    "human_issue_resolved_confirmed": True,
                },
                headers=ok_hdrs,
            )
            assert r_resume.status_code == 200
            assert len(verifier.calls) == calls_before_resume + 1
            assert verifier.calls[-1].action == "app_resume_print"
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            calls_before_skip = len(verifier.calls)
            r_skip = client.post(
                "/api/ui-actions/app_skip_objects",
                json={
                    "project_id": pid,
                    "print_id": print_id,
                    "object_ids": [1],
                    "human_skip_confirmed": True,
                },
                headers=ok_hdrs,
            )
            assert r_skip.status_code == 200
            assert len(verifier.calls) == calls_before_skip + 1
            assert verifier.calls[-1].action == "app_skip_objects"

            calls_before_stop = len(verifier.calls)
            r_stop = client.post(
                "/api/ui-actions/app_stop_print",
                json={
                    "project_id": pid,
                    "print_id": print_id,
                    "confirm_cancel": True,
                    "reason": "Standalone cancel",
                },
                headers=ok_hdrs,
            )
            assert r_stop.status_code == 200
            assert len(verifier.calls) == calls_before_stop + 1
            assert verifier.calls[-1].action == "app_stop_print"
            assert adapter.get_telemetry().state is PrinterRunState.FAILED

            adapter.set_state(PrinterRunState.IDLE)
            calls_before_dry = len(verifier.calls)
            from harness.mcp.tools_printer import handle_stage_ams_dry

            dry = handle_stage_ams_dry(server, "pla_basic", 45.0, 4.0, project_id=pid)
            assert dry.structuredContent
            r_dry = client.post(
                "/api/ui-actions/app_start_ams_drying",
                json={"temp_c": 45.0, "duration_h": 4.0, "project_id": pid,
                      "ticket_id": dry.structuredContent["ticket"]["ticket_id"],
                      "ams_id": dry.structuredContent["ticket"]["ams_id"]},
                headers=ok_hdrs,
            )
            assert r_dry.status_code == 200
            assert len(verifier.calls) == calls_before_dry + 1
            assert verifier.calls[-1].action == "app_start_ams_drying"

            # Verify ledger recorded user actions
            events = {e.event_type for e in read_ledger(proj_dir)}
            assert {"print_submission", "print_paused", "print_resumed", "print_stopped"} <= events
            assert "print_started" not in events

            # 9. Cookie TTL expiration fails closed with 401
            # Expire the issued session deterministically, independent of CPU load.
            with server.asset_server._ui_auth_lock:
                server.asset_server._ui_sessions[cookie_val] = time.monotonic() - 1
            r_expired = client.post(
                "/api/ui-actions/app_get_studio_state",
                json={"project_id": pid},
                headers=ok_hdrs,
            )
            assert r_expired.status_code == 401
            assert r_expired.json()["error"] == "ui_session_locked"

            # 10. Explicit lock revokes an active session immediately
            r_reunlock = client.post("/api/ui-auth/unlock", json={}, headers=ok_hdrs)
            assert r_reunlock.status_code == 200
            r_lock = client.post("/api/ui-auth/lock", json={}, headers=ok_hdrs)
            assert r_lock.status_code == 200
            assert client.get("/api/ui-auth/status").json()["unlocked"] is False
            r_after_lock = client.post(
                "/api/ui-actions/app_get_studio_state",
                json={"project_id": pid},
                headers=ok_hdrs,
            )
            assert r_after_lock.status_code == 401
