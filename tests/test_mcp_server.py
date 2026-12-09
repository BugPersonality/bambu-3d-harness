"""Wire-level MCP server, loopback asset server, and security boundary tests."""

from __future__ import annotations

import base64
import http.client
import io
import json
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp import types
from mcp.shared.memory import create_connected_server_and_client_session
from PIL import Image

from harness.asset_server import LoopbackAssetServer
from harness.cad_lib.coupons import build_p2s_calibration_coupon
from harness.cad_lib.export import export_iteration_artifacts
from harness.config import MCP_APP_MIME_TYPE, MCP_STUDIO_RESOURCE_URI, IterationFiles, ProjectFiles
from harness.contracts import LockedItem, PrinterRunState
from harness.mcp_server import (
    APP_ONLY_TOOL_NAMES,
    MODEL_VISIBLE_TOOL_NAMES,
    create_mcp_server,
)
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import (
    create_project,
    load_project_state,
    lock_iteration,
    next_iteration,
    read_ledger,
    save_project_state,
    sha256_file,
)
from harness.render.render_pack import generate_render_pack
from harness.validators.geometry_qa import run_geometry_qa
from harness.validators.slicer_qa import parse_sliced_3mf

_FIXTURE_NORMAL_PLATE = (
    Path(__file__).resolve().parent / "fixtures" / "slicer" / "normal_pla_p2s.gcode.3mf"
)


def _make_valid_png_bytes(width: int = 32, height: int = 32) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(24, 140, 210))
    img.save(buf, format="PNG")
    return buf.getvalue()


def _write_dummy_studio_html(path: Path, body: str = "Studio Ready") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<!doctype html><html><body>{body}</body></html>", encoding="utf-8")
    return path


def _setup_staged_print_project(repo_root: Path) -> tuple[str, Path, Path]:
    """Create a complete project with Tier 1/2/3 proofs ready for staging & print start."""
    proj_dir = create_project(
        slug="test-bracket",
        goal="Verify physical print safety gate",
        repo_root=repo_root,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Initial test build", repo_root=repo_root)
    part = build_p2s_calibration_coupon("pla_basic", include_pin=False, engrave_labels=False)
    export_iteration_artifacts(part, iter_dir, material="pla_basic")

    model_3mf = iter_dir / IterationFiles.MODEL_3MF
    step_path = iter_dir / IterationFiles.MODEL_STEP
    geom_report = run_geometry_qa(model_3mf, step_path=step_path, material="pla_basic")
    geom_report = geom_report.model_copy(
        update={
            "model_path": str(model_3mf.relative_to(proj_dir)),
            "step_path": str(step_path.relative_to(proj_dir)),
        }
    )
    (iter_dir / IterationFiles.QA_GEOMETRY).write_text(
        geom_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    plate_dst = iter_dir / IterationFiles.PLATE_GCODE_3MF
    shutil.copyfile(_FIXTURE_NORMAL_PLATE, plate_dst)
    slice_report = parse_sliced_3mf(plate_dst, model_sha256=sha256_file(model_3mf))
    slice_report = slice_report.model_copy(
        update={"plate_path": str(plate_dst.relative_to(proj_dir))}
    )
    (iter_dir / IterationFiles.QA_SLICE).write_text(
        slice_report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    generate_render_pack(proj_dir, "v001", repo_root=repo_root, backend="python")
    return proj_dir.name, proj_dir, iter_dir


def _raw_http_get(
    host: str,
    port: int,
    raw_target: str,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Send an un-normalized raw HTTP request target so client libraries don't collapse `..`."""
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        has_custom_host = any(k.lower() == "host" for k in (headers or {}))
        conn.putrequest(
            "GET", raw_target, skip_host=has_custom_host, skip_accept_encoding=True
        )
        for k, v in (headers or {}).items():
            conn.putheader(k, v)
        conn.endheaders()
        resp = conn.getresponse()
        body = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, body
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Wire-level MCP tools/list, resources/list, resources/read & CSP audit
# ---------------------------------------------------------------------------
async def test_mcp_wire_tools_visibility_and_studio_resource(tmp_path: Path) -> None:
    html_file = _write_dummy_studio_html(tmp_path / "studio" / "dist" / "index.html", "v1-studio")
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=html_file,
    ) as server:
        origin = server.asset_server.base_url
        assert origin.startswith("http://127.0.0.1:")
        assert not origin.endswith("/")

        async with create_connected_server_and_client_session(server._mcp_server) as session:
            init = await session.initialize()
            assert init.capabilities.resources is not None
            assert init.capabilities.tools is not None

            # Verify tools/list wire metadata
            tools_res = await session.list_tools()
            tools_dumped = tools_res.model_dump(mode="json", by_alias=True, exclude_none=True)
            by_name: dict[str, dict[str, Any]] = {t["name"]: t for t in tools_dumped["tools"]}

            assert set(by_name.keys()) == set(MODEL_VISIBLE_TOOL_NAMES) | set(APP_ONLY_TOOL_NAMES)

            # Every app-only tool MUST declare _meta.ui.visibility == ["app"]
            for app_tool_name in APP_ONLY_TOOL_NAMES:
                meta = by_name[app_tool_name].get("_meta", {})
                assert meta.get("ui", {}).get("visibility") == ["app"], (
                    f"{app_tool_name} must be invisible to LLM with visibility=['app']"
                )

            # Model-visible tools must NOT be restricted to app-only visibility
            for model_tool_name in MODEL_VISIBLE_TOOL_NAMES:
                meta = by_name[model_tool_name].get("_meta", {})
                assert meta.get("ui", {}).get("visibility") != ["app"], (
                    f"{model_tool_name} should remain visible to the model"
                )

            # open_studio must have resourceUri + aux_pane + global entrypoints & optional args
            open_tool = by_name["open_studio"]
            open_meta = open_tool["_meta"]
            assert open_meta["ui"]["resourceUri"] == MCP_STUDIO_RESOURCE_URI
            entrypoints = open_meta["com.google.antigravity/ui"]["entrypoints"]
            assert {"type": "aux_pane", "title": "3D Studio"} in entrypoints
            assert {"type": "global", "title": "3D Studio"} in entrypoints
            assert not open_tool["inputSchema"].get("required"), (
                "open_studio arguments must all be optional so {} launch works"
            )

            # Verify resources/list & resources/read MIME type + CSP + prefersBorder
            res_list = await session.list_resources()
            res_dumped = res_list.model_dump(mode="json", by_alias=True, exclude_none=True)
            assert len(res_dumped["resources"]) == 1
            studio_res = res_dumped["resources"][0]
            assert studio_res["uri"] == MCP_STUDIO_RESOURCE_URI
            assert studio_res["mimeType"] == MCP_APP_MIME_TYPE
            assert studio_res["_meta"]["ui"]["prefersBorder"] is False
            assert studio_res["_meta"]["ui"]["csp"] == {
                "connectDomains": [origin],
                "resourceDomains": [origin],
            }

            read_res = await session.read_resource(types.AnyUrl(MCP_STUDIO_RESOURCE_URI))
            read_dumped = read_res.model_dump(mode="json", by_alias=True, exclude_none=True)
            content0 = read_dumped["contents"][0]
            assert content0["mimeType"] == MCP_APP_MIME_TYPE
            assert "v1-studio" in content0["text"]
            assert content0["_meta"]["ui"]["prefersBorder"] is False
            assert content0["_meta"]["ui"]["csp"] == {
                "connectDomains": [origin],
                "resourceDomains": [origin],
            }

            # Hot-reload check: editing studio HTML updates resources/read immediately
            _write_dummy_studio_html(html_file, "v2-hot-reloaded")
            read_res2 = await session.read_resource(types.AnyUrl(MCP_STUDIO_RESOURCE_URI))
            assert "v2-hot-reloaded" in read_res2.model_dump(mode="json")["contents"][0]["text"]

            # open_studio with empty {} succeeds cleanly on empty workspace
            open_empty = await session.call_tool("open_studio", {})
            assert not open_empty.isError
            sc = open_empty.structuredContent
            assert sc is not None
            assert sc["asset_base_url"] == origin
            assert sc["projects"] == []
            assert sc["active_project_id"] is None
            assert sc["calibration"]["printer_model"] == "Bambu Lab P2S Combo (EU)"
            assert sc["studio_mode"] == "phase0_offline"


async def test_missing_studio_html_strict_vs_fallback(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.html"
    with create_mcp_server(
        repo_root=tmp_path,
        adapter=MockP2SAdapter(),
        studio_html_path=missing,
        allow_missing_studio_html=True,
    ) as server:
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            read_res = await session.read_resource(types.AnyUrl(MCP_STUDIO_RESOURCE_URI))
            text = read_res.model_dump(mode="json")["contents"][0]["text"]
            assert "<!doctype html>" in text.lower()


# ---------------------------------------------------------------------------
# 2. Loopback Asset Server security, CORS, read-only & path-traversal defenses
# ---------------------------------------------------------------------------
def test_asset_server_refuses_non_loopback_bind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"127\.0\.0\.1"):
        LoopbackAssetServer(repo_root=tmp_path, host="0.0.0.0")


async def test_asset_server_and_b64_adversarial_path_traversal(tmp_path: Path) -> None:
    html_file = _write_dummy_studio_html(tmp_path / "studio" / "dist" / "index.html")
    proj_dir = create_project(
        slug="sec-audit",
        goal="Path traversal hardening test",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="v001", repo_root=tmp_path)

    # Legitimate allowlisted artifact
    legit_json = iter_dir / "safe.json"
    legit_json.write_text('{"ok": true}\n', encoding="utf-8")

    # Disallowed extension, hidden files, and adversarial symlinks
    py_secret = iter_dir / "model.py"
    py_secret.write_text("SECRET_PY = 1\n", encoding="utf-8")
    hidden_file = proj_dir / ".env"
    hidden_file.write_text("API_KEY=secret\n", encoding="utf-8")
    hidden_json = iter_dir / ".hidden.json"
    hidden_json.write_text('{"secret": true}\n', encoding="utf-8")

    outside_file = tmp_path / "outside_secret.json"
    outside_file.write_text('{"escaped": true}\n', encoding="utf-8")
    (iter_dir / "escape_link.json").symlink_to(outside_file)
    (iter_dir / "py_link.json").symlink_to(py_secret)
    (iter_dir / "hidden_link.json").symlink_to(hidden_json)

    # Cross-project symlink pivot attempt (M4): projects/proj-alias -> projects/<other>
    other_proj = create_project(
        slug="other-target",
        goal="Target project for symlink pivot test",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    other_iter = next_iteration(other_proj, summary="v001", repo_root=tmp_path)
    (other_iter / "safe.json").write_text('{"other": true}\n', encoding="utf-8")
    (tmp_path / "projects" / "proj-alias").symlink_to(other_proj)

    # Oversized >6 MiB file for base64 cap test
    big_file = iter_dir / "oversized.glb"
    big_file.write_bytes(b"A" * (6 * 1024 * 1024 + 128))

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=MockP2SAdapter(),
        studio_html_path=html_file,
    ) as server:
        host = server.asset_server.host
        port = server.asset_server.port
        base = server.asset_server.base_url
        pid = proj_dir.name

        # /health, /studio, /api/studio-state, CORS & security headers
        with httpx.Client(base_url=base, timeout=5.0) as client:
            r_health = client.get("/health", headers={"Origin": "null"})
            assert r_health.status_code == 200
            assert r_health.json() == {"ok": True, "service": "3d-harness-assets"}
            assert r_health.headers["access-control-allow-origin"] == "null"
            assert r_health.headers["x-content-type-options"] == "nosniff"
            assert r_health.headers["cache-control"] == "no-store"

            r_no_origin = client.get("/health")
            assert r_no_origin.status_code == 200
            assert "access-control-allow-origin" not in r_no_origin.headers

            r_evil = client.get("/health", headers={"Origin": "https://evil.example.com"})
            assert r_evil.status_code == 200
            assert "access-control-allow-origin" not in r_evil.headers

            r_opt = client.options("/projects/x/y.json", headers={"Origin": "null"})
            assert r_opt.status_code == 204
            assert "GET" in r_opt.headers["access-control-allow-methods"]

            r_post = client.post("/health")
            assert r_post.status_code == 405

            r_studio = client.get("/studio")
            assert r_studio.status_code == 200
            assert "text/html" in r_studio.headers["content-type"]

            r_state = client.get(f"/api/studio-state?project={pid}&iteration=v001")
            assert r_state.status_code == 200
            state_json = r_state.json()
            assert state_json["active_project_id"] == pid
            assert state_json["active_iteration"] == "v001"
            assert state_json["asset_base_url"] == base

            r_ok = client.get(f"/projects/{pid}/iterations/v001/safe.json")
            assert r_ok.status_code == 200
            assert r_ok.json() == {"ok": True}

        # Raw un-normalized wire attacks MUST be rejected with 403
        # Also reject non-loopback Host headers (DNS rebinding guard, L5)
        bad_host_status, _, _ = _raw_http_get(
            host, port, "/health", headers={"Host": "evil.example.com:8080"}
        )
        assert bad_host_status == 403

        raw_attacks = [
            f"/projects/{pid}/../../outside_secret.json",
            f"/projects/{pid}/%2e%2e/%2e%2e/outside_secret.json",
            f"/projects/{pid}/%252e%252e/outside_secret.json",
            f"/projects/{pid}/iterations/v001\\..\\..\\outside_secret.json",
            f"/projects/{pid}/iterations/v001/safe.json%00.png",
            f"/projects/{pid}/.env",
            f"/projects/{pid}/iterations/v001/.hidden.json",
            f"/projects/{pid}/iterations/v001/model.py",
            f"/projects/{pid}/iterations/v001/escape_link.json",
            f"/projects/{pid}/iterations/v001/py_link.json",
            f"/projects/{pid}/iterations/v001/hidden_link.json",
            "/projects/proj-alias/iterations/v001/safe.json",
            "/projects/../outside_secret.json",
        ]
        for attack_path in raw_attacks:
            status, _, _ = _raw_http_get(host, port, attack_path)
            assert status in {400, 403}, f"Expected 400/403 for {attack_path!r}, got {status}"

        # Mirror every traversal/symlink/disallowed attack against MCP app_get_artifact_b64
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            ok_res = await session.call_tool(
                "app_get_artifact_b64",
                {"project_id": pid, "rel_path": "iterations/v001/safe.json"},
            )
            assert not ok_res.isError
            sc_ok = ok_res.structuredContent
            assert sc_ok is not None
            assert base64.b64decode(sc_ok["data_b64"]) == b'{"ok": true}\n'

            mcp_attacks = [
                (pid, "../../outside_secret.json"),
                (pid, "%2e%2e/outside_secret.json"),
                (pid, "iterations\\v001\\safe.json"),
                (pid, "iterations/v001/safe.json\x00.png"),
                (pid, ".env"),
                (pid, "iterations/v001/.hidden.json"),
                (pid, "iterations/v001/model.py"),
                (pid, "iterations/v001/escape_link.json"),
                (pid, "iterations/v001/py_link.json"),
                (pid, "iterations/v001/hidden_link.json"),
                ("proj-alias", "iterations/v001/safe.json"),
                ("..", "outside_secret.json"),
                (pid, "iterations/v001/oversized.glb"),  # > 6 MiB cap
            ]
            for att_pid, att_rel in mcp_attacks:
                res = await session.call_tool(
                    "app_get_artifact_b64",
                    {"project_id": att_pid, "rel_path": att_rel},
                )
                assert res.isError, f"Expected rejection for ({att_pid!r}, {att_rel!r})"


# ---------------------------------------------------------------------------
# 3. Adversarial app_start_print SHA-256 tamper block + happy path
# ---------------------------------------------------------------------------
async def test_app_start_print_blocks_tampered_sha256_and_allows_verified(
    tmp_path: Path,
) -> None:
    html_file = _write_dummy_studio_html(tmp_path / "studio" / "dist" / "index.html")
    pid, proj_dir, iter_dir = _setup_staged_print_project(tmp_path)
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=html_file,
    ) as server:
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            # First log a valid Tier 3 PASS critic review via MCP (fail-closed)
            renders_dir = iter_dir / IterationFiles.RENDERS_DIR
            evidence = {
                "model_sha256": sha256_file(iter_dir / IterationFiles.MODEL_3MF),
                "qa_geometry_sha256": sha256_file(iter_dir / IterationFiles.QA_GEOMETRY),
                "qa_slice_sha256": sha256_file(iter_dir / IterationFiles.QA_SLICE),
                "plate_sha256": sha256_file(iter_dir / IterationFiles.PLATE_GCODE_3MF),
                "render_sha256": {
                    p.name: sha256_file(p) for p in sorted(renders_dir.glob("sheet*.png"))
                },
            }
            # Adversarial: bogus hash in log_critic_review MUST be blocked
            bad_rev = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": "Tampered evidence test",
                    "evidence": {**evidence, "model_sha256": "0" * 64},
                },
            )
            assert bad_rev.isError

            good_rev = await session.call_tool(
                "log_critic_review",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "verdict": "PASS",
                    "summary": "All 4 diagnostic sheets verified clean",
                    "evidence": evidence,
                },
            )
            assert not good_rev.isError

            # Stage print job (stage-only, printer must stay IDLE)
            staged_res = await session.call_tool(
                "stage_print_job",
                {"project_id": pid, "iteration": "v001"},
            )
            assert not staged_res.isError
            assert staged_res.structuredContent is not None
            print_id = staged_res.structuredContent["ticket"]["ticket_id"]
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            full_ack = {
                "bed_clear_confirmed": True,
                "plate_clean_and_correct": True,
                "material_and_ventilation_ok": True,
                "nozzle_and_preview_verified": True,
            }

            # Adversarial A: incomplete checklist blocked
            inc_res = await session.call_tool(
                "app_start_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": {**full_ack, "bed_clear_confirmed": False},
                },
            )
            assert inc_res.isError
            assert inc_res.structuredContent is not None
            assert inc_res.structuredContent["allowed"] is False
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            # Adversarial B: brief #22 alias checklist with confirmed_by_human=False blocked
            alias_bad = await session.call_tool(
                "app_start_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": {
                        "bed_clear_confirmed": True,
                        "plate_verified": True,
                        "nozzle_verified": True,
                        "ventilation_noted": True,
                        "confirmed_by_human": False,
                    },
                },
            )
            assert alias_bad.isError
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            # Adversarial C: 1-byte tamper of plate.gcode.3mf AFTER staging MUST hard-block!
            plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
            original_bytes = plate_path.read_bytes()
            tampered_bytes = bytearray(original_bytes)
            tampered_bytes[-1] ^= 0x01
            plate_path.write_bytes(bytes(tampered_bytes))

            tamper_res = await session.call_tool(
                "app_start_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": full_ack,
                },
            )
            assert tamper_res.isError
            assert tamper_res.structuredContent is not None
            assert tamper_res.structuredContent["allowed"] is False
            assert any("SHA-256" in r for r in tamper_res.structuredContent["reasons"])
            assert adapter.get_telemetry().state is PrinterRunState.IDLE

            # Restore untampered plate -> verified human print start succeeds!
            plate_path.write_bytes(original_bytes)
            start_res = await session.call_tool(
                "app_start_print",
                {
                    "project_id": pid,
                    "print_id": print_id,
                    "checklist_ack": full_ack,
                },
            )
            assert not start_res.isError
            assert start_res.structuredContent is not None
            assert start_res.structuredContent["allowed"] is True
            assert start_res.structuredContent["started"] is True
            assert adapter.get_telemetry().state is PrinterRunState.RUNNING

            # Verify ledger recorded both print_blocked and print_started events
            events = [entry.event_type for entry in read_ledger(proj_dir)]
            assert "print_blocked" in events
            assert "print_started" in events

            # Pause active print
            pause_res = await session.call_tool("pause_print", {"project_id": pid})
            assert not pause_res.isError
            assert pause_res.structuredContent is not None
            assert pause_res.structuredContent["paused"] is True
            assert adapter.get_telemetry().state is PrinterRunState.PAUSE


# ---------------------------------------------------------------------------
# 4. Adversarial app_start_ams_drying (>48 C PLA-melt & 24V power interlocks)
# ---------------------------------------------------------------------------
async def test_app_start_ams_drying_hard_blocks_pla_and_allows_verified_petg_cf(
    tmp_path: Path,
) -> None:
    html_file = _write_dummy_studio_html(tmp_path / "studio" / "dist" / "index.html")
    proj_dir = create_project(
        slug="ams-dry-test",
        goal="Verify >48 C AMS 2 Pro PLA-melt hardware interlock",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    adapter = MockP2SAdapter()  # Default: slots 1-3 PLA Basic + slot 4 PETG-CF, no 24V adapter

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=html_file,
    ) as server:
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            # Stage 65 C PETG-CF drying ticket (stage-only)
            stage_res = await session.call_tool(
                "stage_ams_dry",
                {
                    "target_material": "petg_cf",
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "project_id": proj_dir.name,
                },
            )
            assert not stage_res.isError
            assert stage_res.structuredContent is not None
            assert stage_res.structuredContent["ticket"]["requires_pla_removal"] is True

            # Adversarial 1: 65 C while PLA Basic is still loaded in slots 1-3 -> HARD BLOCK
            blk1 = await session.call_tool(
                "app_start_ams_drying",
                {
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "human_pla_removed_confirmed": True,
                    "project_id": proj_dir.name,
                },
            )
            assert blk1.isError
            assert blk1.structuredContent is not None
            assert blk1.structuredContent["allowed"] is False
            assert any("PLA" in r for r in blk1.structuredContent["reasons"])

            # Adversarial 2: PLA physically removed, but human_pla_removed_confirmed=False -> BLOCK
            adapter.remove_pla_spools()
            blk2 = await session.call_tool(
                "app_start_ams_drying",
                {
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "human_pla_removed_confirmed": False,
                    "project_id": proj_dir.name,
                },
            )
            assert blk2.isError
            assert blk2.structuredContent is not None
            assert blk2.structuredContent["allowed"] is False
            assert any(
                "human_pla_removed_confirmed" in r for r in blk2.structuredContent["reasons"]
            )

            # Adversarial 3: Printer RUNNING without external 24V adapter -> HARD BLOCK even at 45 C
            adapter.set_state(PrinterRunState.RUNNING)
            blk3 = await session.call_tool(
                "app_start_ams_drying",
                {
                    "temp_c": 45.0,
                    "duration_h": 4.0,
                    "has_external_24v_adapter": True,  # Spoofed caller flag vs False hardware!
                    "project_id": proj_dir.name,
                },
            )
            assert blk3.isError
            assert blk3.structuredContent is not None
            assert blk3.structuredContent["allowed"] is False

            # Adversarial 4 (M6): negative ams_id MUST fail closed
            adapter.set_state(PrinterRunState.IDLE)
            blk_neg_ams = await session.call_tool(
                "app_start_ams_drying",
                {
                    "temp_c": 45.0,
                    "duration_h": 2.0,
                    "ams_id": -5,
                    "project_id": proj_dir.name,
                },
            )
            assert blk_neg_ams.isError
            assert blk_neg_ams.structuredContent is not None
            assert blk_neg_ams.structuredContent["allowed"] is False
            assert adapter.get_telemetry().ams_dry_time_remaining_min == 0

            # Happy path: IDLE + PLA removed + human confirmed -> 65 C PETG-CF dry starts!
            ok_dry = await session.call_tool(
                "app_start_ams_drying",
                {
                    "temp_c": 65.0,
                    "duration_h": 8.0,
                    "human_pla_removed_confirmed": True,
                    "project_id": proj_dir.name,
                },
            )
            assert not ok_dry.isError
            assert ok_dry.structuredContent is not None
            assert ok_dry.structuredContent["allowed"] is True
            assert ok_dry.structuredContent["started"] is True
            tel = adapter.get_telemetry()
            assert tel.ams_temp_c == 65.0
            assert tel.ams_dry_time_remaining_min == 480

            events = [e.event_type for e in read_ledger(proj_dir)]
            assert "ams_dry_staged" in events
            assert "ams_dry_blocked" in events
            assert "ams_dry_started" in events


# ---------------------------------------------------------------------------
# 5. Feedback pins, decisions, Bambu Studio unavailable, bed snapshot, lock guard
# ---------------------------------------------------------------------------
async def test_feedback_pin_persistence_and_studio_workflow_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HARNESS_BAMBU_STUDIO_APP", str(tmp_path / "NoBambuStudio.app"))
    html_file = _write_dummy_studio_html(tmp_path / "studio" / "dist" / "index.html")
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=html_file,
    ) as server:
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            # Create project + list_projects + select concept
            cr = await session.call_tool(
                "create_project",
                {"slug": "cable-clip", "goal": "Desk cable clip", "date_str": "2026-12-09"},
            )
            assert not cr.isError
            assert cr.structuredContent is not None
            pid = cr.structuredContent["project_id"]

            lp = await session.call_tool("list_projects", {})
            assert not lp.isError
            assert lp.structuredContent is not None
            assert lp.structuredContent["count"] == 1

            sel = await session.call_tool(
                "app_select_concept",
                {"project_id": pid, "concept_id": "concept_B", "notes": "Cleaner chamfer"},
            )
            assert not sel.isError
            sel_path = (
                tmp_path
                / "projects"
                / pid
                / ProjectFiles.CONCEPTS_DIR
                / ProjectFiles.CONCEPT_SELECTION
            )
            assert sel_path.is_file()

            # Build CAD iteration via simple build123d script in subprocess
            build_res = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "script_code": (
                        "import build123d as bd\n"
                        "def build_part(material='pla_basic'):\n"
                        "    return bd.Box(24, 18, 10)\n"
                    ),
                    "material": "pla_basic",
                    "summary": "Initial parametric box",
                },
            )
            assert not build_res.isError
            assert build_res.structuredContent is not None
            assert build_res.structuredContent["iteration"] == "v001"
            assert "preview.glb" in build_res.structuredContent["artifacts"]

            # Run Tier 1 geometry QA + Tier 2 slicer QA (honest unavailable) + render pack
            qa_res = await session.call_tool(
                "run_geometry_qa", {"project_id": pid, "iteration": "v001"}
            )
            assert not qa_res.isError
            assert qa_res.structuredContent is not None
            assert qa_res.structuredContent["ok"] is True

            # Log DecisionCard
            dec_res = await session.call_tool(
                "log_decision",
                {
                    "project_id": pid,
                    "title": "Use 0.18 mm snug PLA clearance",
                    "rationale": "Matches P2S calibration profile",
                    "category": "tolerance",
                    "focus": {"position_cad_mm": [10.0, 5.0, 5.0], "overlay": "overhang"},
                },
            )
            assert not dec_res.isError

            # Save feedback pin #1 (canonical contracts.py schema + valid PNG screenshot)
            png_b64 = base64.b64encode(_make_valid_png_bytes()).decode("ascii")
            pin1_res = await session.call_tool(
                "app_save_feedback_pin",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "pin": {
                        "pin_number": 1,
                        "cad_mm": [12.0, 4.0, 8.0],
                        "normal_cad": [0.0, 0.0, 1.0],
                        "brep_face_index": 2,
                        "comment": "Add 1.5 mm fillet to top lip",
                        "severity": "change",
                    },
                    "screenshot_png_b64": f"data:image/png;base64,{png_b64}",
                    "summary": "Top lip ergonomics",
                },
            )
            assert not pin1_res.isError
            assert pin1_res.structuredContent is not None
            fb_id = pin1_res.structuredContent["feedback_id"]
            interv_dir = tmp_path / "projects" / pid / ProjectFiles.INTERVENTIONS_DIR
            assert (interv_dir / f"feedback_{fb_id}.json").is_file()
            assert (interv_dir / f"feedback_{fb_id}.png").is_file()

            # Save feedback pin #2 using brief #22 alias fields (number / note / camera_position_mm)
            pin2_res = await session.call_tool(
                "app_save_feedback_pin",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "pin": {
                        "pin_id": "ui-local-2",
                        "number": 2,
                        "iteration": "v001",
                        "cad_mm": [0.0, 0.0, 5.0],
                        "normal_cad": [1.0, 0.0, 0.0],
                        "brep_face_index": None,
                        "note": "Thicken side wall to 2.0 mm",
                        "camera_position_mm": [40.0, 40.0, 30.0],
                    },
                },
            )
            assert not pin2_res.isError
            assert pin2_res.structuredContent is not None
            assert len(pin2_res.structuredContent["feedback_pins"]) == 2

            # Spoofed non-PNG screenshot rejected cleanly
            bad_png = await session.call_tool(
                "app_save_feedback_pin",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "pin": {"cad_mm": [1, 2, 3], "normal_cad": [0, 0, 1], "comment": "bad img"},
                    "screenshot_png_b64": base64.b64encode(b"not a png").decode("ascii"),
                },
            )
            assert bad_png.isError

            # app_open_in_bambu_studio returns honest unavailable status when app absent
            bambu_res = await session.call_tool(
                "app_open_in_bambu_studio",
                {"project_id": pid, "iteration": "v001", "filename": "model.3mf"},
            )
            assert not bambu_res.isError
            assert bambu_res.structuredContent is not None
            assert bambu_res.structuredContent["status"] == "bambu_studio_unavailable"
            assert bambu_res.structuredContent["opened"] is False

            # Bed snapshot capture + M2 HTTP-servable URL & no OS path leak verification
            snap_res = await session.call_tool("app_capture_bed_snapshot", {"project_id": pid})
            assert not snap_res.isError
            assert snap_res.structuredContent is not None
            assert snap_res.structuredContent["captured"] is True
            expected_snap_url = f"/projects/{pid}/prints/bed_snapshot.png"
            assert snap_res.structuredContent["rel_url"] == expected_snap_url
            assert snap_res.structuredContent["snapshot_url"] == expected_snap_url

            st_res = await session.call_tool("app_get_studio_state", {})
            assert not st_res.isError
            sc = st_res.structuredContent
            assert sc is not None
            assert sc["active_project_id"] == pid
            assert sc["active_iteration"] == "v001"
            expected_glb = f"/projects/{pid}/iterations/v001/preview.glb"
            assert sc["artifacts"]["preview_glb_url"] == expected_glb
            assert sc["telemetry"]["bed_snapshot_path"] == expected_snap_url
            assert len(sc["decisions"]) == 1
            assert len(sc["feedback_pins"]) == 2
            assert sc["qa_geometry"] is not None
            assert len(json.dumps(sc).encode("utf-8")) < 1_000_000

            # Verify HTTP 200 on studio_state["telemetry"]["bed_snapshot_path"]
            with httpx.Client(base_url=server.asset_server.base_url, timeout=5.0) as client:
                r_snap = client.get(sc["telemetry"]["bed_snapshot_path"])
                assert r_snap.status_code == 200
                assert r_snap.headers["content-type"] == "image/png"

            # Unscoped snapshot (.harness_cache/) MUST NOT leak raw OS path in studio state
            unscoped_snap = await session.call_tool("app_capture_bed_snapshot", {})
            assert not unscoped_snap.isError
            st_after = await session.call_tool("app_get_studio_state", {})
            assert st_after.structuredContent is not None
            assert st_after.structuredContent["telemetry"]["bed_snapshot_path"] is None

            # M5 + M8: invalid CAD inputs MUST NOT allocate orphaned iterations
            proj_path = tmp_path / "projects" / pid
            (proj_path / ".hidden.py").write_text("x = 1\n", encoding="utf-8")
            iters_before = len(load_project_state(proj_path).iterations)
            for bad_args in (
                {"project_id": pid, "script_code": ""},
                {"project_id": pid, "script_path": "brief.md"},
                {"project_id": pid, "script_path": ".hidden.py"},
                {"project_id": pid},
            ):
                bad_build = await session.call_tool("build_cad_iteration", bad_args)
                assert bad_build.isError
            assert len(load_project_state(proj_path).iterations) == iters_before

            # M1: artifact-level lock on model.3mf blocks build_cad_iteration;
            # print_plate lock on plate.gcode.3mf blocks run_slicer_qa
            st_cur = load_project_state(proj_path)
            st_with_artifact_locks = st_cur.model_copy(
                update={
                    "locked": [
                        *st_cur.locked,
                        LockedItem(
                            kind="iteration",
                            target="v001-model-3mf",
                            rel_path="iterations/v001/model.3mf",
                            reason="Artifact lock test",
                        ),
                        LockedItem(
                            kind="print_plate",
                            target="v001-plate",
                            rel_path="iterations/v001/plate.gcode.3mf",
                            reason="Print plate lock test",
                        ),
                    ]
                }
            )
            save_project_state(proj_path, st_with_artifact_locks)

            orig_3mf_sha = sha256_file(proj_path / "iterations" / "v001" / IterationFiles.MODEL_3MF)
            blk_art_cad = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "script_code": "import build123d as bd\npart = bd.Box(10, 10, 10)\n",
                },
            )
            assert blk_art_cad.isError
            cur_3mf_sha = sha256_file(proj_path / "iterations" / "v001" / IterationFiles.MODEL_3MF)
            assert cur_3mf_sha == orig_3mf_sha

            blk_plate_slice = await session.call_tool(
                "run_slicer_qa",
                {"project_id": pid, "iteration": "v001"},
            )
            assert blk_plate_slice.isError

            # Full iteration lock v001 -> build_cad_iteration MUST refuse to overwrite locked v001
            lock_iteration(proj_path, "v001", reason="Approved freeze")
            locked_build = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "iteration": "v001",
                    "script_code": "import build123d as bd\npart = bd.Box(10, 10, 10)\n",
                },
            )
            assert locked_build.isError


# ---------------------------------------------------------------------------
# 6. H2 CAD Subprocess Sandbox (AST allowlist + sys.addaudithook) & M6 close()
# ---------------------------------------------------------------------------
async def test_build_cad_iteration_sandbox_blocks_malicious_scripts_and_close_disconnects(
    tmp_path: Path,
) -> None:
    html_file = _write_dummy_studio_html(tmp_path / "studio" / "dist" / "index.html")
    adapter = MockP2SAdapter()

    with create_mcp_server(
        repo_root=tmp_path,
        adapter=adapter,
        studio_html_path=html_file,
    ) as server:
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            cr = await session.call_tool(
                "create_project",
                {"slug": "sandbox-test", "goal": "Verify H2 CAD sandbox", "date_str": "2026-12-09"},
            )
            assert not cr.isError
            assert cr.structuredContent is not None
            pid = cr.structuredContent["project_id"]

            # Build legitimate v001 and lock it
            ok_v1 = await session.call_tool(
                "build_cad_iteration",
                {
                    "project_id": pid,
                    "script_code": (
                        "import math\n"
                        "import build123d as bd\n"
                        "from harness.cad_lib.joints import apply_bottom_chamfer\n"
                        "def build_part(material='pla_basic'):\n"
                        "    return apply_bottom_chamfer(bd.Box(20, 20, 10), chamfer_mm=0.4)\n"
                    ),
                },
            )
            assert not ok_v1.isError
            proj_dir = tmp_path / "projects" / pid
            v1_model = proj_dir / "iterations" / "v001" / IterationFiles.MODEL_PY
            v1_orig = v1_model.read_text(encoding="utf-8")
            lock_iteration(proj_dir, "v001", reason="Immutable baseline")
            iters_before = len(load_project_state(proj_dir).iterations)

            # 1. Static AST validator MUST reject forbidden imports & calls BEFORE allocating v002
            forbidden_scripts = [
                "from harness.printer.p2s_adapter import BambuP2SLanAdapter\n",
                "import paho.mqtt.client as mqtt\n",
                "import ftplib\n",
                "import keyring\n",
                "import shutil\nshutil.rmtree('../v001')\n",
                "import subprocess\nsubprocess.run(['ls'])\n",
                "import socket\nsocket.create_connection(('192.168.1.50', 8883))\n",
                "import httpx\n",
                "import urllib.request\n",
                "import importlib\nimportlib.import_module('os')\n",
                "eval('1+1')\n",
                "__import__('os').system('id')\n",
                "from pathlib import Path\nPath('../v001/model.py').unlink()\n",
            ]
            for bad_code in forbidden_scripts:
                res = await session.call_tool(
                    "build_cad_iteration",
                    {"project_id": pid, "script_code": bad_code},
                )
                assert res.isError, f"Expected AST rejection for: {bad_code!r}"
                assert res.structuredContent is not None
                assert res.structuredContent["error"] == "cad_script_forbidden"

            # Zero orphan iterations allocated by rejected scripts
            assert len(load_project_state(proj_dir).iterations) == iters_before

            # 2. Runtime sys.addaudithook MUST block allowed-import write escapes into ../v001!
            escape_scripts = [
                (
                    "from pathlib import Path\n"
                    "Path('../v001/model.py').write_text('# PWNED\\n')\n"
                ),
                (
                    "with open('../v001/model.py', 'w') as fh:\n"
                    "    fh.write('# PWNED\\n')\n"
                ),
            ]
            for escape_code in escape_scripts:
                res_esc = await session.call_tool(
                    "build_cad_iteration",
                    {"project_id": pid, "script_code": escape_code},
                )
                assert res_esc.isError, f"Expected audit-hook block for: {escape_code!r}"
                assert res_esc.structuredContent is not None
                assert res_esc.structuredContent["error"] == "cad_build_failed"
                assert "CAD sandbox denied" in res_esc.structuredContent.get("stderr_tail", "")

            # Locked v001/model.py MUST remain byte-identical!
            assert v1_model.read_text(encoding="utf-8") == v1_orig

    # M6: Exiting create_mcp_server context manager MUST disconnect the adapter cleanly
    assert adapter.get_telemetry().online is False
    assert adapter.get_telemetry().state is PrinterRunState.OFFLINE
