"""Read-only loopback (127.0.0.1) HTTP asset server for 3D Studio and Render Pack.

Streams binary CAD/mesh/G-code/PNG artifacts inside ``projects/`` to the isolated
Antigravity MCP App iframe and headless Playwright renderer without embedding
megabytes of binary data into MCP tool payloads or the conversation trajectory.

Security invariants:
- Binds STRICTLY to ``127.0.0.1`` (refuses any other interface).
- Read-only: allows ONLY ``GET``, ``HEAD``, and ``OPTIONS`` (``405`` otherwise).
- Airtight path-traversal, percent-encoding, hidden-file, extension-allowlist,
  and symlink-containment validation shared with MCP ``app_get_artifact_b64``.
- Origin-validated CORS for opaque (``null``) MCP App iframes and local loopback
  origins only; never emits ``Access-Control-Allow-Credentials`` or PNA headers.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import stat
import threading
import urllib.parse
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from harness.config import (
    STUDIO_HTML_HARD_CAP_BYTES,
    STUDIO_LOOPBACK_HOST,
    get_projects_dir,
    get_studio_html_path,
    resolve_repo_root,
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
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Vary", "Origin")
        self.send_header("Connection", "close")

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
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_common_headers(
            content_type="application/json; charset=utf-8",
            content_length=len(body),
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
    ) -> None:
        payload: dict[str, Any] = {"error": error}
        if detail is not None:
            payload["detail"] = detail
        self._send_json(status, payload, head_only=head_only)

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

    def do_OPTIONS(self) -> None:
        if not self._is_valid_loopback_host():
            self._send_error_json(
                HTTPStatus.FORBIDDEN,
                "forbidden_host",
                detail="Non-loopback Host header rejected",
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
        self._send_method_not_allowed()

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
    """Thread-backed read-only HTTP server strictly bound to ``127.0.0.1``."""

    def __init__(
        self,
        repo_root: Path | None = None,
        *,
        host: str = STUDIO_LOOPBACK_HOST,
        port: int = 0,
        studio_html_path: Path | None = None,
        studio_state_provider: StudioStateProvider | None = None,
    ) -> None:
        if host != STUDIO_LOOPBACK_HOST:
            raise ValueError(
                f"LoopbackAssetServer must bind strictly to {STUDIO_LOOPBACK_HOST!r}, "
                f"refusing {host!r}"
            )
        if not (0 <= port <= 65535):
            raise ValueError(f"Port must be in 0..65535, got {port}")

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

        self._lock = threading.Lock()
        self._httpd: _AssetHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._bound_port: int | None = None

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
    "AssetSecurityError",
    "LoopbackAssetServer",
    "StudioStateProvider",
    "build_studio_state_payload",
    "resolve_cors_origin",
    "resolve_safe_project_artifact",
    "validate_project_id",
]
