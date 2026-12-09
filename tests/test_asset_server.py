"""Loopback asset server security, CORS, read-only, and path-traversal defense tests."""

from __future__ import annotations

import base64
from pathlib import Path

import httpx
import pytest

from harness.asset_server import LoopbackAssetServer
from harness.mcp_server import create_mcp_server
from harness.printer.p2s_adapter import MockP2SAdapter
from harness.project import create_project, next_iteration
from tests.factories import mcp_session, raw_http_get


def test_asset_server_refuses_non_loopback_bind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"127\.0\.0\.1"):
        LoopbackAssetServer(repo_root=tmp_path, host="0.0.0.0")


async def test_asset_server_and_b64_adversarial_path_traversal(
    tmp_path: Path,
    dummy_studio_html: Path,
) -> None:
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
        studio_html_path=dummy_studio_html,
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

        # Raw un-normalized wire attacks MUST be rejected with 400/403
        # Also reject non-loopback Host headers (DNS rebinding guard, L5)
        bad_host_status, _, _ = raw_http_get(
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
            status, _, _ = raw_http_get(host, port, attack_path)
            assert status in {400, 403}, f"Expected 400/403 for {attack_path!r}, got {status}"

        # Mirror every traversal/symlink/disallowed attack against MCP app_get_artifact_b64
        async with mcp_session(server) as session:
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
