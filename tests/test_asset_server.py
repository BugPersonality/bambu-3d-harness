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


def test_asset_server_head_options_methods_errors_streaming_and_lifecycle(tmp_path: Path) -> None:
    """Cover HEAD, OPTIONS/CORS origins, 405s, bad Host, /studio & state errors, and streaming."""
    import socket

    from harness.asset_server import _AssetRequestHandler, resolve_cors_origin

    assert _AssetRequestHandler.timeout == pytest.approx(30.0)

    # CORS helper edge cases (loopback, IPv6, webview, disallowed, CRLF)
    for ok_origin in (
        "null",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://studio.localhost:8080",
        "http://[::1]:8123",
        "vscode-webview://abc123",
        "antigravity-webview://studio-panel_1",
    ):
        assert resolve_cors_origin(ok_origin) == ok_origin
    for bad_origin in (
        None,
        "",
        "https://evil.example.com",
        "http://127.0.0.1:8080\r\nX-Injected: 1",
        "http://localhost\nEvil: 1",
    ):
        assert resolve_cors_origin(bad_origin) is None

    proj_dir = create_project(
        slug="stream-test",
        goal="Verify asset streaming, HEAD, OPTIONS, and error responses",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="v001", repo_root=tmp_path)
    pid = proj_dir.name

    # Multi-chunk >64 KiB binary artifact + diverse allowlisted MIME types + directory trap
    big_glb_bytes = b"glTF" + (b"\x5a\xa5" * 100_000)  # ~200 KiB (> 3 chunks of 64 KiB)
    (iter_dir / "big.glb").write_bytes(big_glb_bytes)
    (iter_dir / "part.stl").write_bytes(b"solid test\nendsolid test\n")
    (iter_dir / "part.3mf").write_bytes(b"PK\x03\x04fake")
    (iter_dir / "part.step").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    (iter_dir / "part.gcode").write_text("G28\n", encoding="utf-8")
    (iter_dir / "dir_trap.json").mkdir()

    studio_html = tmp_path / "studio.html"
    studio_html.write_text("<!doctype html><html><body>OK</body></html>", encoding="utf-8")

    state_mode = {"mode": "ok"}

    def _state_provider(
        req_pid: str | None, req_iter: str | None, origin: str
    ) -> dict[str, object]:
        if state_mode["mode"] == "value_error":
            raise ValueError("bad query param")
        if state_mode["mode"] == "not_found":
            raise FileNotFoundError("no such project")
        if state_mode["mode"] == "boom":
            raise RuntimeError("unexpected state failure")
        return {"project": req_pid, "iteration": req_iter, "origin": origin}

    server = LoopbackAssetServer(
        repo_root=tmp_path,
        studio_html_path=studio_html,
        studio_state_provider=_state_provider,
    )
    base1 = server.start()
    try:
        # start() is idempotent and returns identical origin
        assert server.is_running is True
        assert server.start() == base1

        with httpx.Client(base_url=base1, timeout=5.0) as client:
            # HEAD across routes matches GET Content-Length and returns empty body
            for route in (
                "/health",
                "/studio",
                f"/api/studio-state?project={pid}&iteration=v001",
                f"/projects/{pid}/iterations/v001/big.glb",
            ):
                r_get = client.get(route)
                r_head = client.head(route)
                assert r_get.status_code == 200
                assert r_head.status_code == 200
                assert r_head.content == b""
                assert int(r_head.headers["content-length"]) == len(r_get.content)

            # Multi-chunk exact byte fidelity and MIME types
            r_glb = client.get(f"/projects/{pid}/iterations/v001/big.glb")
            assert r_glb.content == big_glb_bytes
            assert r_glb.headers["content-type"] == "model/gltf-binary"
            for fname, expected_mime in (
                ("part.stl", "model/stl"),
                ("part.3mf", "model/3mf"),
                ("part.step", "application/step"),
                ("part.gcode", "text/plain; charset=utf-8"),
            ):
                r_mime = client.get(f"/projects/{pid}/iterations/v001/{fname}")
                assert r_mime.headers["content-type"] == expected_mime

            # Directory with allowlisted extension is rejected with 403
            assert client.get(f"/projects/{pid}/iterations/v001/dir_trap.json").status_code == 403
            # Unknown route -> 404 JSON
            assert client.get("/unknown/route").status_code == 404
            # Incomplete /projects/ path -> 400 JSON
            assert client.get(f"/projects/{pid}").status_code == 400

            # OPTIONS: allowed loopback/webview -> 204, disallowed/missing -> 403
            r_opt_ok = client.options("/health", headers={"Origin": "antigravity-webview://p1"})
            assert r_opt_ok.status_code == 204
            assert r_opt_ok.headers["access-control-allow-origin"] == "antigravity-webview://p1"
            r_opt_evil = client.options("/health", headers={"Origin": "https://evil.example"})
            assert r_opt_evil.status_code == 403
            assert client.options("/health").status_code == 403

            # Non-read methods return 405 + Allow header
            for method in ("POST", "PUT", "DELETE", "PATCH"):
                r_m = client.request(method, "/health")
                assert r_m.status_code == 405
                assert "GET" in r_m.headers.get("allow", "")

            # /api/studio-state error mapping: 400, 404, 500 JSON fallback
            state_mode["mode"] = "value_error"
            r_400 = client.get("/api/studio-state")
            assert r_400.status_code == 400 and r_400.json()["error"] == "invalid_request"

            state_mode["mode"] = "not_found"
            r_404 = client.get("/api/studio-state")
            assert r_404.status_code == 404 and r_404.json()["error"] == "not_found"

            state_mode["mode"] = "boom"
            r_500 = client.get("/api/studio-state")
            assert r_500.status_code == 500 and r_500.json()["error"] == "studio_state_error"

            # /studio error cases: empty file -> 500, missing -> 404, directory -> 403
            studio_html.write_bytes(b"")
            assert client.get("/studio").status_code == 500
            studio_html.unlink()
            assert client.get("/studio").status_code == 404
            studio_html.mkdir()
            assert client.get("/studio").status_code == 403

        # Duplicate Host header on raw TCP wire MUST be rejected with 403
        with socket.create_connection((server.host, server.port), timeout=5.0) as sock:
            raw_req = (
                f"GET /health HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{server.port}\r\n"
                f"Host: 127.0.0.1:{server.port}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            sock.sendall(raw_req)
            raw_resp = sock.recv(4096)
        assert raw_resp.startswith(b"HTTP/1.1 403 ")
    finally:
        server.stop()

    assert server.is_running is False
    with pytest.raises(RuntimeError, match="not started"):
        _ = server.port
