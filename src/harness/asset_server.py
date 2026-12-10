"""Loopback (127.0.0.1) HTTP asset & Touch-ID-gated standalone UI server for 3D Studio.

Streams binary CAD/mesh/G-code/PNG artifacts inside ``projects/`` to the isolated
Antigravity MCP App iframe and headless Playwright renderer without embedding
megabytes of binary data into MCP tool payloads or the conversation trajectory,
and provides a hardened same-origin ``StandaloneHttpTransport`` for standalone
Codex App / Codex CLI browser sessions gated by macOS ``LocalAuthentication``.

Security invariants:
- Binds STRICTLY to ``127.0.0.1`` (refuses any other interface).
- Non-UI routes are strictly read-only (``GET``/``HEAD``/``OPTIONS``; ``405`` otherwise).
- Airtight path-traversal, percent-encoding, hidden-file, extension-allowlist,
  and symlink-containment validation shared with MCP ``app_get_artifact_b64``.
- Origin-validated CORS for opaque (``null``) MCP App iframes and local loopback
  origins on read routes only; never emits ``Access-Control-Allow-Credentials`` or PNA headers.
- All ``POST /api/ui-*`` standalone routes enforce strict loopback ``Host:<port>``,
  exact ``Origin == http://(127.0.0.1|localhost):<port>``, ``Sec-Fetch-Site: same-origin``,
  ``X-Harness-UI-Intent: 1``, ``HttpOnly; SameSite=Strict`` 15-minute session cookies,
  and fresh per-action macOS ``LocalAuthentication`` Touch ID / password verification
  on every physical printer actuation.
- ``GET /studio`` and ``GET /api/studio-state`` NEVER expose UI tokens or cookie secrets.
"""

from __future__ import annotations

import hmac
import http.cookies
import importlib
import json
import os
import re
import secrets
import stat
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from harness.config import (
    PRINT_ID_RE,
    STUDIO_HTML_HARD_CAP_BYTES,
    STUDIO_LOOPBACK_HOST,
    PrintFiles,
    ProjectFiles,
    get_projects_dir,
    get_studio_html_path,
    resolve_repo_root,
)
from harness.printer.local_auth import (
    LocalAuthContext,
    LocalAuthResult,
    LocalAuthVerifier,
    default_local_auth_verifier,
)

if TYPE_CHECKING:
    from harness.studio_state import build_studio_state_payload

ALLOWED_ASSET_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {
        ".glb",
        ".stl",
        ".3mf",
        ".step",
        ".gcode",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".json",
        ".jsonl",
        ".md",
    }
)

ASSET_MIME_TYPES: Final[dict[str, str]] = {
    ".glb": "model/gltf-binary",
    ".stl": "model/stl",
    ".3mf": "model/3mf",
    ".step": "application/step",
    ".gcode": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json; charset=utf-8",
    ".jsonl": "application/x-ndjson; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}

_PROJECT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_ALLOWED_ORIGIN_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^https?://127\.0\.0\.1(?::\d{1,5})?$"),
    re.compile(r"^https?://localhost(?::\d{1,5})?$"),
    re.compile(r"^https?://[A-Za-z0-9-]+\.localhost(?::\d{1,5})?$"),
    re.compile(r"^https?://\[::1\](?::\d{1,5})?$"),
    re.compile(r"^(?:vscode|antigravity)-webview://[A-Za-z0-9._-]+$"),
)
_LOOPBACK_HOST_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?$",
    re.IGNORECASE,
)
_RAW_FORBIDDEN_TOKENS: Final[tuple[str, ...]] = (
    "\x00",
    "\\",
    "..",
    "%00",
    "%2e",
    "%2f",
    "%5c",
    "%252e",
    "%252f",
    "%255c",
)
_STREAM_CHUNK_BYTES: Final[int] = 65536
_MAX_STUDIO_HTML_BYTES: Final[int] = STUDIO_HTML_HARD_CAP_BYTES
_MAX_UI_ACTION_BODY_BYTES: Final[int] = 9 * 1024 * 1024  # 9 MiB (allows 6 MiB base64 PNG pin)
_MAX_ACTIVE_UI_SESSIONS: Final[int] = 32

STANDALONE_SESSION_COOKIE_NAME: Final[str] = "harness_ui_session"
STANDALONE_SESSION_COOKIE_PATH: Final[str] = "/api/"
STANDALONE_SESSION_TTL_S: Final[float] = 900.0  # 15 minutes
STANDALONE_UI_INTENT_HEADER: Final[str] = "X-Harness-UI-Intent"
STANDALONE_ALLOWED_UI_ACTIONS: Final[frozenset[str]] = frozenset(
    {
        "app_get_studio_state",
        "app_get_artifact_b64",
        "app_save_feedback_pin",
        "app_open_in_bambu_studio",
        "app_start_print",
        "app_start_ams_drying",
        "app_capture_bed_snapshot",
        "app_select_concept",
        "app_pause_print",
        "app_resume_print",
        "app_stop_print",
        "app_skip_objects",
        "app_set_chamber_light",
        "app_acknowledge_watchdog_alert",
        "app_waive_tier3_review",
    }
)
STANDALONE_PHYSICAL_ACTUATION_ACTIONS: Final[frozenset[str]] = frozenset(
    {
        "app_start_print",
        "app_start_ams_drying",
        "app_pause_print",
        "app_resume_print",
        "app_stop_print",
        "app_skip_objects",
        "app_waive_tier3_review",
    }
)


class AssetSecurityError(PermissionError):
    """Raised when an asset request violates containment, traversal, or allowlist policy."""


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def validate_project_id(project_id: str) -> str:
    """Validate that ``project_id`` is a safe single directory component."""
    if not isinstance(project_id, str) or not _PROJECT_ID_RE.fullmatch(project_id):
        raise AssetSecurityError(f"Invalid project_id: {project_id!r}")
    return project_id


def resolve_cors_origin(origin_header: str | None) -> str | None:
    """Return allowed ``Access-Control-Allow-Origin`` value, or ``None`` to omit/deny."""
    if origin_header is None:
        return None
    cleaned = origin_header.strip()
    if not cleaned or "\r" in cleaned or "\n" in cleaned:
        return None
    if cleaned == "null":
        return "null"
    for pattern in _ALLOWED_ORIGIN_PATTERNS:
        if pattern.fullmatch(cleaned):
            return cleaned
    return None


def _reject_raw_wire_path(raw_path: str) -> None:
    """Fail closed on raw URL path traversal, encoded dots/slashes, backslashes, or NULs."""
    if not raw_path.startswith("/") or _has_control_chars(raw_path):
        raise AssetSecurityError("Malformed request path")
    lower = raw_path.lower()
    for token in _RAW_FORBIDDEN_TOKENS:
        if token in lower:
            raise AssetSecurityError(f"Forbidden path sequence detected: {token!r}")
    if "//" in raw_path:
        raise AssetSecurityError("Empty path segment '//' is forbidden")
    for seg in raw_path.split("/"):
        if seg in {".", ".."}:
            raise AssetSecurityError("Dot path segment is forbidden")


def resolve_safe_project_artifact(
    projects_root: Path,
    project_id: str,
    rel_path: str,
) -> tuple[Path, str]:
    """Resolve and validate a read-only artifact strictly inside ``projects/<project_id>/``.

    Enforces safe ``project_id``, raw/decoded traversal rejection, dotfile rejection,
    extension allowlist on both syntactic and symlink-resolved names, intermediate
    symlink containment, and regular-file verification.
    """
    clean_pid = validate_project_id(project_id)

    if not isinstance(rel_path, str) or not rel_path:
        raise AssetSecurityError("Empty artifact relative path")
    if _has_control_chars(rel_path):
        raise AssetSecurityError("Control character in artifact path")
    rel_lower = rel_path.lower()
    for token in _RAW_FORBIDDEN_TOKENS:
        if token in rel_lower:
            raise AssetSecurityError(f"Forbidden sequence in artifact path: {token!r}")
    if rel_path.startswith("/") or rel_path.endswith("/") or "//" in rel_path:
        raise AssetSecurityError("Artifact relative path must be normalized and relative")

    parts = rel_path.split("/")
    for part in parts:
        if not part or part in {".", ".."}:
            raise AssetSecurityError(f"Invalid path segment: {part!r}")
        if part.startswith("."):
            raise AssetSecurityError(f"Hidden files and directories are forbidden: {part!r}")

    syntactic_ext = Path(parts[-1]).suffix.lower()
    if syntactic_ext not in ALLOWED_ASSET_EXTENSIONS:
        raise AssetSecurityError(
            f"Extension {syntactic_ext or '<none>'!r} is not in the read-only allowlist"
        )

    projects_root_real = Path(os.path.realpath(projects_root))
    project_dir_raw = projects_root_real / clean_pid
    if project_dir_raw.is_symlink():
        raise AssetSecurityError(
            "Project directory symlinks are forbidden (no cross-project pivot)"
        )
    if not project_dir_raw.exists():
        raise FileNotFoundError(f"Project directory not found: {clean_pid}")

    project_dir_real = Path(os.path.realpath(project_dir_raw))
    if (
        not project_dir_real.is_relative_to(projects_root_real)
        or project_dir_real == projects_root_real
        or project_dir_real.parent != projects_root_real
        or project_dir_real.name != clean_pid
    ):
        raise AssetSecurityError("Project directory symlink escapes or pivots outside project")

    cursor = project_dir_real
    for part in parts:
        cursor = cursor / part
        step_real = Path(os.path.realpath(cursor))
        if not step_real.is_relative_to(project_dir_real):
            raise AssetSecurityError("Symlink escapes project containment boundary")

    resolved = Path(os.path.realpath(cursor))
    if not resolved.is_relative_to(project_dir_real) or not resolved.is_relative_to(
        projects_root_real
    ):
        raise AssetSecurityError("Resolved target escapes project containment boundary")

    for resolved_part in resolved.relative_to(project_dir_real).parts:
        if resolved_part.startswith("."):
            raise AssetSecurityError("Resolved symlink target points to a hidden file/directory")

    resolved_ext = resolved.suffix.lower()
    if resolved_ext not in ALLOWED_ASSET_EXTENSIONS:
        raise AssetSecurityError(
            f"Resolved target extension {resolved_ext or '<none>'!r} is not allowlisted"
        )

    if not resolved.exists():
        raise FileNotFoundError(f"Artifact not found: {clean_pid}/{rel_path}")

    st = resolved.stat()
    if not stat.S_ISREG(st.st_mode):
        raise AssetSecurityError("Target path is not a regular file")

    return resolved, ASSET_MIME_TYPES[resolved_ext]


StudioStateProvider = Callable[[str | None, str | None, str], dict[str, Any]]
StandaloneActionDispatcher = Callable[[str, dict[str, Any]], Any]


def _serialize_tool_dispatch_result(raw: Any) -> dict[str, Any]:
    """Normalize an MCP ``CallToolResult`` or dict into JSON for ``StandaloneHttpTransport``."""
    if isinstance(raw, Mapping):
        is_err = bool(raw.get("isError", not raw.get("ok", True)))
        return {
            "ok": not is_err,
            "isError": is_err,
            "content": raw.get("content", []),
            "structuredContent": raw.get("structuredContent"),
        }

    is_err = bool(getattr(raw, "isError", False))
    content_blocks: list[dict[str, Any]] = []
    for block in getattr(raw, "content", []) or []:
        if hasattr(block, "model_dump"):
            content_blocks.append(block.model_dump(mode="json", exclude_none=True))
        elif isinstance(block, Mapping):
            content_blocks.append(dict(block))
    structured = getattr(raw, "structuredContent", None)
    return {
        "ok": not is_err,
        "isError": is_err,
        "content": content_blocks,
        "structuredContent": structured,
    }


class _AssetHTTPServer(ThreadingHTTPServer):
    """Loopback ``ThreadingHTTPServer`` carrying read-only asset server configuration."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        owner: LoopbackAssetServer,
    ) -> None:
        self.owner = owner
        super().__init__(server_address, handler_class)


class _AssetRequestHandler(BaseHTTPRequestHandler):
    """Hardened read-only HTTP/1.1 handler for 3D Studio assets & standalone state."""

    protocol_version = "HTTP/1.1"
    timeout = 30.0
    server: _AssetHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Never write HTTP access logs to stdout (protects stdio MCP transport)
        return

    def _send_common_headers(
        self,
        *,
        content_type: str | None = None,
        content_length: int | None = None,
        is_options: bool = False,
        allow_cors: bool = True,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Vary", "Origin")
        self.send_header("Connection", "close")

        if allow_cors:
            cors_origin = resolve_cors_origin(self.headers.get("Origin"))
            if cors_origin is not None:
                self.send_header("Access-Control-Allow-Origin", cors_origin)
            if is_options:
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept")
                self.send_header("Access-Control-Max-Age", "600")
        if content_type is not None:
            self.send_header("Content-Type", content_type)
        if content_length is not None:
            self.send_header("Content-Length", str(content_length))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        head_only: bool = False,
        allow_cors: bool = True,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_common_headers(
            content_type="application/json; charset=utf-8",
            content_length=len(body),
            allow_cors=allow_cors,
            extra_headers=extra_headers,
        )
        self.end_headers()
        if not head_only:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

    def _send_error_json(
        self,
        status: int,
        error: str,
        *,
        detail: str | None = None,
        head_only: bool = False,
        allow_cors: bool = True,
    ) -> None:
        payload: dict[str, Any] = {"ok": False, "error": error}
        if detail is not None:
            payload["detail"] = detail
            payload["message"] = detail
        self._send_json(status, payload, head_only=head_only, allow_cors=allow_cors)

    def _send_method_not_allowed(self) -> None:
        self._send_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {"error": "method_not_allowed", "allowed": ["GET", "HEAD", "OPTIONS"]},
            extra_headers={"Allow": "GET, HEAD, OPTIONS"},
        )

    def _is_valid_loopback_host(self) -> bool:
        """Validate ``Host`` header strictly against loopback hosts (DNS rebinding guard)."""
        hosts = self.headers.get_all("Host")
        if hosts is None:
            return True
        if len(hosts) != 1:
            return False
        return bool(_LOOPBACK_HOST_RE.fullmatch(hosts[0].strip()))

    def _is_exact_bound_loopback_host(self) -> bool:
        """Require single-valued ``Host`` matching ``127.0.0.1:<port>`` or ``localhost:<port>``."""
        hosts = self.headers.get_all("Host")
        if hosts is None or len(hosts) != 1:
            return False
        port = self.server.owner.port
        return hosts[0].strip().lower() in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _validate_standalone_post_headers(self) -> tuple[bool, str, str]:
        """Fail-closed CSRF, Fetch Metadata, Origin, Host, and UI-intent checks."""
        if not self._is_exact_bound_loopback_host():
            return False, "forbidden_host", "Non-loopback or mismatched Host header rejected"

        port = self.server.owner.port
        allowed_origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        origins = self.headers.get_all("Origin")
        if origins is None or len(origins) != 1:
            return False, "forbidden_origin", "Exact same-origin loopback Origin header is required"
        origin_clean = origins[0].strip()
        if (
            "\r" in origin_clean
            or "\n" in origin_clean
            or origin_clean.lower() not in allowed_origins
        ):
            return (
                False,
                "forbidden_origin",
                "Origin header does not match loopback 3D Studio origin",
            )

        fetch_sites = self.headers.get_all("Sec-Fetch-Site")
        if (
            fetch_sites is None
            or len(fetch_sites) != 1
            or fetch_sites[0].strip().lower() != "same-origin"
        ):
            return (
                False,
                "forbidden_fetch_site",
                "Sec-Fetch-Site: same-origin header is required",
            )

        intents = self.headers.get_all(STANDALONE_UI_INTENT_HEADER)
        if intents is None or len(intents) != 1 or intents[0].strip() != "1":
            return (
                False,
                "missing_ui_intent",
                f"{STANDALONE_UI_INTENT_HEADER}: 1 header is required",
            )

        return True, "", ""

    def _extract_session_cookie(self) -> str | None:
        """Extract ``harness_ui_session`` cookie value safely from ``Cookie`` header(s)."""
        cookie_headers = self.headers.get_all("Cookie")
        if not cookie_headers:
            return None
        for raw_hdr in cookie_headers:
            jar: http.cookies.SimpleCookie = http.cookies.SimpleCookie()
            try:
                jar.load(raw_hdr)
            except http.cookies.CookieError:
                continue
            morsel = jar.get(STANDALONE_SESSION_COOKIE_NAME)
            if morsel is not None and morsel.value:
                return morsel.value
        return None

    def _read_json_object_body(self) -> tuple[dict[str, Any] | None, tuple[int, str, str] | None]:
        """Read and validate a bounded JSON object body for ``POST /api/ui-*``."""
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}, None
        try:
            content_length = int(raw_len.strip())
        except ValueError:
            return None, (
                HTTPStatus.BAD_REQUEST,
                "invalid_content_length",
                "Invalid Content-Length",
            )
        if content_length < 0:
            return None, (
                HTTPStatus.BAD_REQUEST,
                "invalid_content_length",
                "Negative Content-Length",
            )
        if content_length > _MAX_UI_ACTION_BODY_BYTES:
            return None, (
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "payload_too_large",
                f"Request body exceeds {_MAX_UI_ACTION_BODY_BYTES} bytes",
            )
        if content_length == 0:
            return {}, None
        raw_bytes = self.rfile.read(content_length)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, (HTTPStatus.BAD_REQUEST, "invalid_json", f"Invalid JSON body: {exc}")
        if not isinstance(parsed, dict):
            return None, (
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "Request body must be a JSON object",
            )
        return parsed, None

    def do_OPTIONS(self) -> None:
        if not self._is_valid_loopback_host():
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "forbidden_host",
                detail="Non-loopback Host header rejected",
            )
            return
        raw_path, _, _ = self.path.partition("?")
        if raw_path.startswith("/api/ui-"):
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "forbidden_cors_preflight",
                detail="Cross-origin preflight is forbidden on standalone UI endpoints",
                allow_cors=False,
            )
            return
        cors_origin = resolve_cors_origin(self.headers.get("Origin"))
        status = HTTPStatus.NO_CONTENT if cors_origin is not None else HTTPStatus.FORBIDDEN
        self.send_response(status)
        self._send_common_headers(content_length=0, is_options=True)
        self.end_headers()

    def do_HEAD(self) -> None:
        self._handle_read(head_only=True)

    def do_GET(self) -> None:
        self._handle_read(head_only=False)

    def do_POST(self) -> None:
        raw_path, _, _ = self.path.partition("?")
        try:
            _reject_raw_wire_path(raw_path)
        except AssetSecurityError as exc:
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "forbidden_path",
                detail=str(exc),
                allow_cors=False,
            )
            return
        decoded_path = urllib.parse.unquote(raw_path)
        if (
            _has_control_chars(decoded_path)
            or "\\" in decoded_path
            or ".." in decoded_path
            or "\x00" in decoded_path
        ):
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "forbidden_path",
                detail="Invalid decoded path",
                allow_cors=False,
            )
            return

        if decoded_path == "/api/ui-auth/unlock":
            self._handle_ui_auth_unlock()
            return
        if decoded_path == "/api/ui-auth/lock":
            self._handle_ui_auth_lock()
            return
        if decoded_path.startswith("/api/ui-actions/"):
            tool_name = decoded_path[len("/api/ui-actions/") :]
            self._handle_ui_action(tool_name)
            return

        self._send_method_not_allowed()

    def _handle_ui_auth_status(self, *, head_only: bool) -> None:
        if not self._is_valid_loopback_host():
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "forbidden_host",
                detail="Non-loopback Host header rejected",
                head_only=head_only,
                allow_cors=False,
            )
            return
        cookie_tok = self._extract_session_cookie()
        unlocked, remaining_s = self.server.owner.validate_ui_session(cookie_tok)
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "standalone_auth_available": self.server.owner.standalone_auth_available,
                "unlocked": unlocked,
                "expires_in_s": remaining_s if unlocked else 0,
            },
            head_only=head_only,
            allow_cors=False,
        )

    def _handle_ui_auth_unlock(self) -> None:
        hdr_ok, err_code, detail = self._validate_standalone_post_headers()
        if not hdr_ok:
            self._send_error_json(
                HTTPStatus.FORBIDDEN, err_code, detail=detail, allow_cors=False
            )
            return
        body, body_err = self._read_json_object_body()
        if body_err is not None or body is None:
            status, code, msg = body_err or (
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "Invalid JSON body",
            )
            self._send_error_json(status, code, detail=msg, allow_cors=False)
            return
        if not self.server.owner.standalone_auth_available:
            self._send_error_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "standalone_actions_unavailable",
                detail="Standalone UI action dispatcher is not attached on this server",
                allow_cors=False,
            )
            return

        ttl_min = max(1, round(self.server.owner.ui_session_ttl_s / 60.0))
        auth_ctx = LocalAuthContext(
            action="unlock_studio",
            summary=f"Unlock standalone 3D Studio controls ({ttl_min}m session)",
        )
        auth_res = self.server.owner.verify_local_auth(auth_ctx)
        if not auth_res.approved:
            status = (
                HTTPStatus.UNAUTHORIZED
                if auth_res.status == "denied"
                else HTTPStatus.SERVICE_UNAVAILABLE
            )
            self._send_json(
                status,
                {
                    "ok": False,
                    "unlocked": False,
                    "error": f"local_auth_{auth_res.status}",
                    "message": auth_res.reason,
                },
                allow_cors=False,
            )
            return

        token, max_age = self.server.owner.issue_ui_session()
        cookie_val = (
            f"{STANDALONE_SESSION_COOKIE_NAME}={token}; "
            f"HttpOnly; SameSite=Strict; Path={STANDALONE_SESSION_COOKIE_PATH}; Max-Age={max_age}"
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "unlocked": True,
                "expires_in_s": max_age,
                "message": "Standalone 3D Studio unlocked via Touch ID / system authentication.",
            },
            allow_cors=False,
            extra_headers={"Set-Cookie": cookie_val},
        )

    def _handle_ui_auth_lock(self) -> None:
        hdr_ok, err_code, detail = self._validate_standalone_post_headers()
        if not hdr_ok:
            self._send_error_json(
                HTTPStatus.FORBIDDEN, err_code, detail=detail, allow_cors=False
            )
            return
        body, body_err = self._read_json_object_body()
        if body_err is not None or body is None:
            status, code, msg = body_err or (
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "Invalid JSON body",
            )
            self._send_error_json(status, code, detail=msg, allow_cors=False)
            return
        cookie_tok = self._extract_session_cookie()
        self.server.owner.revoke_ui_session(cookie_tok)
        clear_cookie = (
            f"{STANDALONE_SESSION_COOKIE_NAME}=; "
            f"HttpOnly; SameSite=Strict; Path={STANDALONE_SESSION_COOKIE_PATH}; Max-Age=0"
        )
        self._send_json(
            HTTPStatus.OK,
            {"ok": True, "unlocked": False, "message": "Standalone 3D Studio locked."},
            allow_cors=False,
            extra_headers={"Set-Cookie": clear_cookie},
        )

    def _handle_ui_action(self, tool_name: str) -> None:
        hdr_ok, err_code, detail = self._validate_standalone_post_headers()
        if not hdr_ok:
            self._send_error_json(
                HTTPStatus.FORBIDDEN, err_code, detail=detail, allow_cors=False
            )
            return

        if not tool_name or "/" in tool_name or tool_name not in STANDALONE_ALLOWED_UI_ACTIONS:
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "forbidden_ui_action",
                detail=f"Action {tool_name!r} is not in the allowlisted 3D Studio UI actions",
                allow_cors=False,
            )
            return

        cookie_tok = self._extract_session_cookie()
        unlocked, _remaining_s = self.server.owner.validate_ui_session(cookie_tok)
        if not unlocked:
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {
                    "ok": False,
                    "isError": True,
                    "error": "ui_session_locked",
                    "message": (
                        "Standalone 3D Studio session is locked or expired. "
                        "Click Unlock (Touch ID) first."
                    ),
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Standalone 3D Studio session is locked or expired. "
                                "Click Unlock (Touch ID) first."
                            ),
                        }
                    ],
                    "structuredContent": {
                        "ok": False,
                        "allowed": False,
                        "error": "ui_session_locked",
                    },
                },
                allow_cors=False,
            )
            return

        if not self.server.owner.standalone_auth_available:
            self._send_error_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "standalone_actions_unavailable",
                detail="Standalone UI action dispatcher is not attached on this server",
                allow_cors=False,
            )
            return

        body, body_err = self._read_json_object_body()
        if body_err is not None or body is None:
            status, code, msg = body_err or (
                HTTPStatus.BAD_REQUEST,
                "invalid_json",
                "Invalid JSON body",
            )
            self._send_error_json(status, code, detail=msg, allow_cors=False)
            return

        if tool_name in STANDALONE_PHYSICAL_ACTUATION_ACTIONS:
            auth_ctx = self.server.owner.build_local_auth_context(tool_name, body)
            auth_res = self.server.owner.verify_local_auth(auth_ctx)
            if not auth_res.approved:
                status = (
                    HTTPStatus.UNAUTHORIZED
                    if auth_res.status == "denied"
                    else HTTPStatus.SERVICE_UNAVAILABLE
                )
                self._send_json(
                    status,
                    {
                        "ok": False,
                        "isError": True,
                        "error": f"local_auth_{auth_res.status}",
                        "message": auth_res.reason,
                        "content": [
                            {
                                "type": "text",
                                "text": f"Touch ID confirmation failed: {auth_res.reason}",
                            }
                        ],
                        "structuredContent": {
                            "ok": False,
                            "allowed": False,
                            "error": f"local_auth_{auth_res.status}",
                            "message": auth_res.reason,
                        },
                    },
                    allow_cors=False,
                )
                return

        try:
            raw_res = self.server.owner.dispatch_ui_action(tool_name, body)
        except Exception as exc:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "ui_action_error",
                detail=f"UI action {tool_name!r} failed: {exc}",
                allow_cors=False,
            )
            return

        payload = _serialize_tool_dispatch_result(raw_res)
        self._send_json(HTTPStatus.OK, payload, allow_cors=False)

    def do_PUT(self) -> None:
        self._send_method_not_allowed()

    def do_DELETE(self) -> None:
        self._send_method_not_allowed()

    def do_PATCH(self) -> None:
        self._send_method_not_allowed()

    def _handle_read(self, *, head_only: bool) -> None:
        if not self._is_valid_loopback_host():
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "forbidden_host",
                detail="Non-loopback Host header rejected",
                head_only=head_only,
            )
            return
        raw_path, _, raw_query = self.path.partition("?")
        try:
            _reject_raw_wire_path(raw_path)
        except AssetSecurityError as exc:
            self._send_error_json(
                HTTPStatus.FORBIDDEN, "forbidden_path", detail=str(exc), head_only=head_only
            )
            return

        decoded_path = urllib.parse.unquote(raw_path)
        if (
            _has_control_chars(decoded_path)
            or "\\" in decoded_path
            or ".." in decoded_path
            or "\x00" in decoded_path
        ):
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "forbidden_path",
                detail="Invalid decoded path",
                head_only=head_only,
            )
            return

        if decoded_path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "service": "3d-harness-assets"},
                head_only=head_only,
            )
            return
        if decoded_path in {"/studio", "/studio/"}:
            self._serve_studio_html(head_only=head_only)
            return
        if decoded_path == "/api/studio-state":
            self._serve_studio_state(raw_query, head_only=head_only)
            return
        if decoded_path == "/api/ui-auth/status":
            self._handle_ui_auth_status(head_only=head_only)
            return
        if decoded_path.startswith("/projects/"):
            self._serve_project_artifact(decoded_path[len("/projects/") :], head_only=head_only)
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error": "not_found", "path": decoded_path},
            head_only=head_only,
        )

    def _serve_studio_html(self, *, head_only: bool) -> None:
        html_path = self.server.owner.resolve_studio_html_path()
        if not html_path.exists():
            self._send_error_json(
                HTTPStatus.NOT_FOUND, "studio_bundle_not_found", head_only=head_only
            )
            return
        try:
            with html_path.open("rb") as fh:
                st = os.fstat(fh.fileno())
                if not stat.S_ISREG(st.st_mode):
                    self._send_error_json(
                        HTTPStatus.FORBIDDEN,
                        "studio_bundle_not_regular_file",
                        head_only=head_only,
                    )
                    return
                if st.st_size == 0 or st.st_size > _MAX_STUDIO_HTML_BYTES:
                    self._send_error_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        "studio_bundle_invalid_size",
                        head_only=head_only,
                    )
                    return
                body = b"" if head_only else fh.read(st.st_size)
                body_len = st.st_size if head_only else len(body)
        except IsADirectoryError:
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "studio_bundle_not_regular_file",
                head_only=head_only,
            )
            return
        except OSError:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR, "studio_bundle_unreadable", head_only=head_only
            )
            return

        self.send_response(HTTPStatus.OK)
        self._send_common_headers(
            content_type="text/html; charset=utf-8",
            content_length=body_len,
        )
        self.end_headers()
        if not head_only:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

    def _serve_studio_state(self, raw_query: str, *, head_only: bool) -> None:
        params = urllib.parse.parse_qs(raw_query, keep_blank_values=False)
        project_id = params.get("project", [None])[0] or params.get("project_id", [None])[0]
        iteration = params.get("iteration", [None])[0]
        try:
            payload = self.server.owner.get_studio_state(project_id, iteration)
        except (AssetSecurityError, ValueError) as exc:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST, "invalid_request", detail=str(exc), head_only=head_only
            )
            return
        except FileNotFoundError as exc:
            self._send_error_json(
                HTTPStatus.NOT_FOUND, "not_found", detail=str(exc), head_only=head_only
            )
            return
        except Exception as exc:
            self._send_error_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "studio_state_error",
                detail=str(exc),
                head_only=head_only,
            )
            return

        self._send_json(HTTPStatus.OK, payload, head_only=head_only)

    def _serve_project_artifact(self, remainder: str, *, head_only: bool) -> None:
        project_id, sep, rel_path = remainder.partition("/")
        if not sep or not project_id or not rel_path:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST, "invalid_artifact_path", head_only=head_only
            )
            return

        projects_root = get_projects_dir(self.server.owner.repo_root)
        try:
            resolved_file, mime_type = resolve_safe_project_artifact(
                projects_root, project_id, rel_path
            )
        except AssetSecurityError as exc:
            self._send_error_json(
                HTTPStatus.FORBIDDEN, "forbidden_artifact", detail=str(exc), head_only=head_only
            )
            return
        except FileNotFoundError:
            self._send_error_json(
                HTTPStatus.NOT_FOUND, "artifact_not_found", head_only=head_only
            )
            return

        headers_sent = False
        try:
            with resolved_file.open("rb") as fh:
                st = os.fstat(fh.fileno())
                if not stat.S_ISREG(st.st_mode):
                    self._send_error_json(
                        HTTPStatus.FORBIDDEN,
                        "forbidden_artifact",
                        detail="Not a regular file",
                        head_only=head_only,
                    )
                    return
                self.send_response(HTTPStatus.OK)
                self._send_common_headers(content_type=mime_type, content_length=st.st_size)
                self.end_headers()
                headers_sent = True
                if not head_only:
                    remaining = st.st_size
                    while remaining > 0:
                        chunk = fh.read(min(_STREAM_CHUNK_BYTES, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
        except BrokenPipeError:
            return
        except FileNotFoundError:
            if not headers_sent:
                self._send_error_json(
                    HTTPStatus.NOT_FOUND, "artifact_not_found", head_only=head_only
                )
            return
        except OSError:
            if not headers_sent:
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, "artifact_unreadable", head_only=head_only
                )
            return


class LoopbackAssetServer:
    """Thread-backed loopback HTTP server strictly bound to ``127.0.0.1``."""

    def __init__(
        self,
        repo_root: Path | None = None,
        *,
        host: str = STUDIO_LOOPBACK_HOST,
        port: int = 0,
        studio_html_path: Path | None = None,
        studio_state_provider: StudioStateProvider | None = None,
        ui_action_dispatcher: StandaloneActionDispatcher | None = None,
        local_auth_verifier: LocalAuthVerifier | None = None,
        ui_session_ttl_s: float = STANDALONE_SESSION_TTL_S,
    ) -> None:
        if host != STUDIO_LOOPBACK_HOST:
            raise ValueError(
                f"LoopbackAssetServer must bind strictly to {STUDIO_LOOPBACK_HOST!r}, "
                f"refusing {host!r}"
            )
        if not (0 <= port <= 65535):
            raise ValueError(f"Port must be in 0..65535, got {port}")
        if ui_session_ttl_s <= 0:
            raise ValueError(f"ui_session_ttl_s must be > 0, got {ui_session_ttl_s}")

        self.repo_root: Path = (
            Path(repo_root).expanduser().resolve()
            if repo_root is not None
            else resolve_repo_root()
        )
        self.host: str = host
        self._requested_port: int = port
        self._studio_html_path: Path | None = (
            studio_html_path.expanduser().resolve() if studio_html_path is not None else None
        )
        self._studio_state_provider: StudioStateProvider | None = studio_state_provider
        self._ui_action_dispatcher: StandaloneActionDispatcher | None = ui_action_dispatcher
        self._local_auth_verifier: LocalAuthVerifier | None = local_auth_verifier
        self.ui_session_ttl_s: float = float(ui_session_ttl_s)

        self._lock = threading.Lock()
        self._ui_auth_lock = threading.Lock()
        self._ui_sessions: dict[str, float] = {}
        self._httpd: _AssetHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._bound_port: int | None = None

    @property
    def standalone_auth_available(self) -> bool:
        """Return True when standalone Touch-ID-gated UI action dispatch is attached."""
        return self._ui_action_dispatcher is not None

    def set_ui_action_dispatcher(self, dispatcher: StandaloneActionDispatcher | None) -> None:
        """Attach or replace the allowlisted ``app_*`` action dispatcher."""
        self._ui_action_dispatcher = dispatcher

    def set_local_auth_verifier(self, verifier: LocalAuthVerifier | None) -> None:
        """Attach or replace the macOS ``LocalAuthentication`` verifier (e.g. test mock)."""
        self._local_auth_verifier = verifier

    def verify_local_auth(self, context: LocalAuthContext) -> LocalAuthResult:
        """Verify physical human approval via Touch ID / system password (fail-closed)."""
        verifier = (
            self._local_auth_verifier
            if self._local_auth_verifier is not None
            else default_local_auth_verifier()
        )
        return verifier.verify(context)

    def _prune_expired_ui_sessions_locked(self, now: float) -> None:
        expired = [tok for tok, exp in self._ui_sessions.items() if exp <= now]
        for tok in expired:
            del self._ui_sessions[tok]

    def issue_ui_session(self) -> tuple[str, int]:
        """Issue a fresh 256-bit standalone HttpOnly session token with configured TTL."""
        now = time.monotonic()
        token = secrets.token_urlsafe(32)
        expiry = now + self.ui_session_ttl_s
        with self._ui_auth_lock:
            self._prune_expired_ui_sessions_locked(now)
            while len(self._ui_sessions) >= _MAX_ACTIVE_UI_SESSIONS:
                oldest_tok = min(self._ui_sessions, key=lambda k: self._ui_sessions[k])
                del self._ui_sessions[oldest_tok]
            self._ui_sessions[token] = expiry
        return token, max(1, int(self.ui_session_ttl_s))

    def validate_ui_session(self, cookie_token: str | None) -> tuple[bool, int]:
        """Validate ``cookie_token`` in constant time; return ``(valid, remaining_seconds)``."""
        if not isinstance(cookie_token, str) or not cookie_token:
            return False, 0
        now = time.monotonic()
        provided_bytes = cookie_token.encode("utf-8")
        matched_expiry: float | None = None
        with self._ui_auth_lock:
            self._prune_expired_ui_sessions_locked(now)
            for stored_tok, expiry in self._ui_sessions.items():
                if hmac.compare_digest(provided_bytes, stored_tok.encode("utf-8")):
                    matched_expiry = expiry
        if matched_expiry is None or matched_expiry <= now:
            return False, 0
        return True, max(1, int(matched_expiry - now))

    def revoke_ui_session(self, cookie_token: str | None) -> bool:
        """Revoke an active standalone session token if present."""
        if not isinstance(cookie_token, str) or not cookie_token:
            return False
        provided_bytes = cookie_token.encode("utf-8")
        with self._ui_auth_lock:
            to_delete: str | None = None
            for stored_tok in self._ui_sessions:
                if hmac.compare_digest(provided_bytes, stored_tok.encode("utf-8")):
                    to_delete = stored_tok
            if to_delete is not None:
                del self._ui_sessions[to_delete]
                return True
        return False

    def build_local_auth_context(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> LocalAuthContext:
        """Build a rich human-readable Touch ID confirmation summary for a physical action."""
        raw_pid = arguments.get("project_id")
        project_id = raw_pid.strip() if isinstance(raw_pid, str) and raw_pid.strip() else None
        raw_print_id = arguments.get("print_id")
        print_id = (
            raw_print_id.strip()
            if isinstance(raw_print_id, str) and raw_print_id.strip()
            else None
        )

        if tool_name == "app_start_print":
            material: str | None = None
            est_time_s: int | float | None = None
            total_weight_g: float | None = None
            plate_sha256: str | None = None
            if project_id and print_id and PRINT_ID_RE.fullmatch(print_id):
                try:
                    clean_pid = validate_project_id(project_id)
                    projects_root = Path(os.path.realpath(get_projects_dir(self.repo_root)))
                    proj_dir = Path(os.path.realpath(projects_root / clean_pid))
                    if proj_dir.parent == projects_root and proj_dir.name == clean_pid:
                        staged_path = (
                            proj_dir / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.STAGED_JSON
                        )
                        if staged_path.is_file():
                            ticket_data = json.loads(staged_path.read_text(encoding="utf-8"))
                            if isinstance(ticket_data, dict):
                                mats = ticket_data.get("material_ids")
                                if isinstance(mats, list) and mats:
                                    material = ", ".join(str(m) for m in mats)
                                raw_t = ticket_data.get("estimated_time_s")
                                if isinstance(raw_t, (int, float)) and not isinstance(raw_t, bool):
                                    est_time_s = raw_t
                                raw_w = ticket_data.get("total_weight_g")
                                if isinstance(raw_w, (int, float)) and not isinstance(raw_w, bool):
                                    total_weight_g = float(raw_w)
                                raw_sha = ticket_data.get("plate_sha256")
                                if isinstance(raw_sha, str) and raw_sha.strip():
                                    plate_sha256 = raw_sha.strip()
                except (AssetSecurityError, OSError, ValueError):
                    pass
            return LocalAuthContext(
                action=tool_name,
                project_id=project_id,
                ticket_id=print_id,
                material=material,
                estimated_time_s=est_time_s,
                total_weight_g=total_weight_g,
                plate_sha256=plate_sha256,
            )

        if tool_name == "app_start_ams_drying":
            temp_c = arguments.get("temp_c")
            duration_h = arguments.get("duration_h")
            raw_ams = arguments.get("ams_id")
            ams_label = str(raw_ams) if raw_ams is not None else "primary"
            return LocalAuthContext(
                action=tool_name,
                project_id=project_id,
                summary=f"AMS {ams_label} dry {temp_c}C for {duration_h}h",
            )

        if tool_name == "app_pause_print":
            reason = arguments.get("reason")
            clean_reason = reason.strip() if isinstance(reason, str) else ""
            return LocalAuthContext(
                action=tool_name,
                project_id=project_id,
                summary=clean_reason or "Pause active print",
            )

        if tool_name == "app_resume_print":
            return LocalAuthContext(
                action=tool_name,
                project_id=project_id,
                ticket_id=print_id,
                summary="Resume paused print after human verification",
            )

        if tool_name == "app_stop_print":
            reason = arguments.get("reason")
            clean_reason = reason.strip() if isinstance(reason, str) else ""
            return LocalAuthContext(
                action=tool_name,
                project_id=project_id,
                ticket_id=print_id,
                summary=f"Cancel print: {clean_reason}" if clean_reason else "Cancel active print",
            )

        if tool_name == "app_skip_objects":
            obj_ids = arguments.get("object_ids")
            return LocalAuthContext(
                action=tool_name,
                project_id=project_id,
                ticket_id=print_id,
                summary=f"Skip objects {obj_ids}",
            )

        if tool_name == "app_waive_tier3_review":
            iteration = arguments.get("iteration")
            clean_iter = iteration.strip() if isinstance(iteration, str) else ""
            reason = arguments.get("reason")
            clean_reason = reason.strip() if isinstance(reason, str) else ""
            summary = f"Waive Tier 3 critic review ({clean_iter or 'iteration'})"
            if clean_reason:
                summary += f": {clean_reason}"
            return LocalAuthContext(
                action=tool_name,
                project_id=project_id,
                ticket_id=print_id,
                summary=summary,
            )

        return LocalAuthContext(action=tool_name, project_id=project_id, ticket_id=print_id)

    def dispatch_ui_action(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Dispatch an authenticated standalone UI action through the registered dispatcher."""
        if self._ui_action_dispatcher is None:
            raise RuntimeError("Standalone UI action dispatcher is not attached")
        return self._ui_action_dispatcher(tool_name, arguments)

    @property
    def is_running(self) -> bool:
        """Return True while the background loopback server is active."""
        with self._lock:
            return self._httpd is not None and self._thread is not None and self._thread.is_alive()

    @property
    def port(self) -> int:
        """Return the bound TCP port (raises if server is not started)."""
        with self._lock:
            if self._bound_port is None:
                raise RuntimeError("LoopbackAssetServer is not started")
            return self._bound_port

    @property
    def base_url(self) -> str:
        """Return bare loopback origin ``http://127.0.0.1:<port>`` with NO trailing slash."""
        return f"http://{self.host}:{self.port}"

    def set_studio_state_provider(self, provider: StudioStateProvider | None) -> None:
        """Attach or replace the dynamic ``StudioStatePayload`` provider callback."""
        self._studio_state_provider = provider

    def resolve_studio_html_path(self) -> Path:
        """Resolve the single-file 3D Studio HTML bundle path dynamically."""
        if self._studio_html_path is not None:
            return self._studio_html_path
        return get_studio_html_path(self.repo_root)

    def get_studio_state(
        self,
        project_id: str | None = None,
        iteration: str | None = None,
    ) -> dict[str, Any]:
        """Compute ``StudioStatePayload`` using the provider callback or lazy disk fallback."""
        origin = self.base_url
        if self._studio_state_provider is not None:
            return self._studio_state_provider(project_id, iteration, origin)
        from harness.studio_state import build_studio_state_payload as _build_state

        return _build_state(
            self.repo_root,
            origin,
            project_id=project_id,
            iteration=iteration,
        )

    def start(self) -> str:
        """Start the loopback HTTP server in a daemon thread and return ``base_url``."""
        with self._lock:
            if self._httpd is not None and self._thread is not None and self._thread.is_alive():
                assert self._bound_port is not None
                return f"http://{self.host}:{self._bound_port}"

            httpd = _AssetHTTPServer(
                (self.host, self._requested_port),
                _AssetRequestHandler,
                owner=self,
            )
            bound_port = int(httpd.server_address[1])
            thread = threading.Thread(
                target=httpd.serve_forever,
                kwargs={"poll_interval": 0.05},
                name=f"harness-assets-{bound_port}",
                daemon=True,
            )
            thread.start()
            self._httpd = httpd
            self._thread = thread
            self._bound_port = bound_port
            return f"http://{self.host}:{bound_port}"

    def stop(self) -> None:
        """Shut down the loopback server and release its socket cleanly."""
        with self._lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None
            self._bound_port = None

        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def __enter__(self) -> LoopbackAssetServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


_LAZY_COMPAT_EXPORTS: Final[dict[str, tuple[str, str]]] = {
    "build_studio_state_payload": ("harness.studio_state", "build_studio_state_payload"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_COMPAT_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ALLOWED_ASSET_EXTENSIONS",
    "ASSET_MIME_TYPES",
    "STANDALONE_ALLOWED_UI_ACTIONS",
    "STANDALONE_PHYSICAL_ACTUATION_ACTIONS",
    "STANDALONE_SESSION_COOKIE_NAME",
    "STANDALONE_SESSION_COOKIE_PATH",
    "STANDALONE_SESSION_TTL_S",
    "STANDALONE_UI_INTENT_HEADER",
    "AssetSecurityError",
    "LoopbackAssetServer",
    "StandaloneActionDispatcher",
    "StudioStateProvider",
    "build_studio_state_payload",
    "resolve_cors_origin",
    "resolve_safe_project_artifact",
    "validate_project_id",
]
