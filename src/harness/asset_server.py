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
from typing import Any, Final

from pydantic import ValidationError

from harness.cad_lib.profiles import load_calibration_profile
from harness.config import (
    ENV_BAMBU_STUDIO_APP,
    STAGED_AMS_DRY_FILENAME,
    STUDIO_HTML_HARD_CAP_BYTES,
    STUDIO_LOOPBACK_HOST,
    VERSION_RE,
    IterationFiles,
    PrintFiles,
    ProjectFiles,
    get_projects_dir,
    get_studio_html_path,
    resolve_repo_root,
)
from harness.contracts import (
    CriticReviewRecord,
    FeedbackSubmission,
    GeometryQAReport,
    PrinterConnectionMode,
    PrinterTelemetrySnapshot,
    SlicerQAReport,
    StagedAmsDryTicket,
    StagedPrintTicket,
    StudioStatePayload,
)
from harness.project import (
    list_projects,
    load_project_state,
    read_decisions,
)
from harness.validators.slicer_qa import detect_bambu_studio_cli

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
_VERSION_RE: Final[re.Pattern[str]] = VERSION_RE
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
_STAGED_AMS_DRY_FILENAME: Final[str] = STAGED_AMS_DRY_FILENAME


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
    segments = raw_path.split("/")
    for seg in segments:
        if seg in {".", ".."}:
            raise AssetSecurityError("Dot path segment is forbidden")


def resolve_safe_project_artifact(
    projects_root: Path,
    project_id: str,
    rel_path: str,
) -> tuple[Path, str]:
    """Resolve and validate a read-only artifact strictly inside ``projects/<project_id>/``.

    Enforces:
    - Safe ``project_id`` syntax (no separators, dots, or traversal)
    - Raw and decoded path-traversal rejection (``..``, ``\\``, NUL, control chars, percent escapes)
    - Hidden/dotfile segment rejection (blocks ``.env``, ``.git``, ``.DS_Store``, etc.)
    - Extension allowlist on BOTH syntactic and symlink-resolved filenames
    - Symlink containment inside both ``projects_root`` and ``projects_root / project_id``
    - Regular-file verification (rejects directories, FIFOs, devices)

    Raises:
        AssetSecurityError: on any policy/containment/extension violation.
        FileNotFoundError: when the validated target file does not exist.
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

    # Walk each component so intermediate symlinks cannot escape project_dir_real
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

    rel_resolved = resolved.relative_to(project_dir_real)
    for resolved_part in rel_resolved.parts:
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


def is_bambu_studio_available() -> bool:
    """Return True if Bambu Studio app or CLI binary is present on this host."""
    override_app = os.environ.get(ENV_BAMBU_STUDIO_APP)
    if override_app:
        return Path(override_app).expanduser().exists()
    if Path("/Applications/BambuStudio.app").exists():
        return True
    return detect_bambu_studio_cli() is not None


def _read_feedback_pins(project_dir: Path, iteration: str | None) -> list[dict[str, Any]]:
    """Load flattened canonical ``FeedbackPin`` dicts for ``iteration`` from interventions/."""
    interventions_dir = project_dir / ProjectFiles.INTERVENTIONS_DIR
    if not interventions_dir.is_dir():
        return []

    submissions: list[FeedbackSubmission] = []
    for path in sorted(interventions_dir.glob("feedback_*.json")):
        try:
            sub = FeedbackSubmission.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            continue
        if iteration is None or sub.iteration == iteration:
            submissions.append(sub)

    submissions.sort(key=lambda s: (s.created_at, s.feedback_id))
    pins: list[dict[str, Any]] = []
    for sub in submissions:
        for pin in sub.pins:
            pins.append(pin.model_dump(mode="json"))
    return pins


def _read_latest_staged_print(
    project_dir: Path,
    active_iteration: str | None,
) -> dict[str, Any] | None:
    """Return the latest ``StagedPrintTicket`` dict, preferring ``active_iteration``."""
    prints_dir = project_dir / ProjectFiles.PRINTS_DIR
    if not prints_dir.is_dir():
        return None

    tickets: list[StagedPrintTicket] = []
    for pdir in sorted(prints_dir.iterdir()):
        staged_path = pdir / PrintFiles.STAGED_JSON
        if not (pdir.is_dir() and staged_path.is_file()):
            continue
        try:
            tickets.append(
                StagedPrintTicket.model_validate_json(staged_path.read_text(encoding="utf-8"))
            )
        except (OSError, ValidationError, ValueError):
            continue

    if not tickets:
        return None

    if active_iteration is not None:
        matching = [t for t in tickets if t.iteration == active_iteration]
        if matching:
            matching.sort(key=lambda t: (t.created_at, t.ticket_id), reverse=True)
            return matching[0].model_dump(mode="json")

    tickets.sort(key=lambda t: (t.created_at, t.ticket_id), reverse=True)
    return tickets[0].model_dump(mode="json")


def _read_staged_ams_dry(
    project_dir: Path | None,
    fallback_ticket: StagedAmsDryTicket | None = None,
) -> dict[str, Any] | None:
    """Read staged AMS 2 Pro drying ticket from project prints dir or server cache."""
    if project_dir is not None:
        candidate = project_dir / ProjectFiles.PRINTS_DIR / _STAGED_AMS_DRY_FILENAME
        if candidate.is_file():
            try:
                ticket = StagedAmsDryTicket.model_validate_json(
                    candidate.read_text(encoding="utf-8")
                )
                return ticket.model_dump(mode="json")
            except (OSError, ValidationError, ValueError):
                pass
    if fallback_ticket is not None and (
        fallback_ticket.project_id is None
        or project_dir is None
        or fallback_ticket.project_id == project_dir.name
    ):
        return fallback_ticket.model_dump(mode="json")
    return None


def build_studio_state_payload(
    repo_root: Path,
    asset_base_url: str,
    *,
    project_id: str | None = None,
    iteration: str | None = None,
    telemetry: PrinterTelemetrySnapshot | None = None,
    staged_ams_dry: StagedAmsDryTicket | None = None,
    bambu_studio_available: bool | None = None,
) -> dict[str, Any]:
    """Assemble the canonical ``StudioStatePayload`` dict shared by MCP and HTTP endpoints."""
    resolved_root = Path(repo_root).expanduser().resolve()
    projects_dir = get_projects_dir(resolved_root)
    summaries = list_projects(projects_dir=projects_dir, repo_root=resolved_root)

    project_entries = [
        {
            "project_id": item.project_id,
            "slug": item.slug,
            "title": item.title,
            "phase": item.phase.value,
            "active_iteration": item.active_version,
            "updated_at": item.updated_at.isoformat(),
        }
        for item in summaries
    ]

    selected_project_id: str | None = None
    project_dir: Path | None = None
    if project_id is not None and project_id.strip():
        clean_pid = validate_project_id(project_id.strip())
        projects_root_real = Path(os.path.realpath(projects_dir))
        candidate_raw = projects_root_real / clean_pid
        if candidate_raw.is_symlink():
            raise AssetSecurityError("Project directory symlinks are forbidden")
        candidate_dir = Path(os.path.realpath(candidate_raw))
        if (
            not candidate_dir.is_relative_to(projects_root_real)
            or candidate_dir.parent != projects_root_real
            or candidate_dir.name != clean_pid
            or not candidate_dir.is_dir()
            or not (candidate_dir / ProjectFiles.STATE).is_file()
        ):
            raise FileNotFoundError(f"Project not found: {clean_pid}")
        selected_project_id = clean_pid
        project_dir = candidate_dir
    elif summaries:
        selected_project_id = summaries[0].project_id
        project_dir = Path(summaries[0].project_dir).resolve()

    active_iteration: str | None = None
    prev_iteration: str | None = None
    state_dict: dict[str, Any] | None = None
    qa_geometry: dict[str, Any] | None = None
    qa_slice: dict[str, Any] | None = None
    review: dict[str, Any] | None = None
    decisions: list[dict[str, Any]] = []
    feedback_pins: list[dict[str, Any]] = []
    staged_print: dict[str, Any] | None = None
    artifacts: dict[str, Any] = {
        "preview_glb_url": None,
        "prev_preview_glb_url": None,
        "model_stl_url": None,
        "model_3mf_url": None,
        "plate_gcode_3mf_url": None,
        "renders": [],
    }

    if project_dir is not None and selected_project_id is not None:
        state = load_project_state(project_dir)
        state_dict = state.model_dump(mode="json")
        decisions = [d.model_dump(mode="json") for d in read_decisions(project_dir)]

        if iteration is not None and iteration.strip():
            clean_iter = iteration.strip()
            if not _VERSION_RE.fullmatch(clean_iter):
                raise ValueError(f"Invalid iteration tag {clean_iter!r}; expected vNNN")
            iter_dir_check = project_dir / ProjectFiles.ITERATIONS_DIR / clean_iter
            if not iter_dir_check.is_dir():
                raise FileNotFoundError(
                    f"Iteration {clean_iter!r} not found in project {selected_project_id!r}"
                )
            active_iteration = clean_iter
        elif state.active_version is not None:
            active_iteration = state.active_version
        elif state.iterations:
            active_iteration = state.iterations[-1].version

        if active_iteration is not None:
            iter_versions = [ref.version for ref in state.iterations]
            active_ref = next(
                (ref for ref in state.iterations if ref.version == active_iteration),
                None,
            )
            if active_ref is not None and active_ref.parent_version:
                cand_prev = project_dir / ProjectFiles.ITERATIONS_DIR / active_ref.parent_version
                if cand_prev.is_dir():
                    prev_iteration = active_ref.parent_version
            if prev_iteration is None and active_iteration in iter_versions:
                idx = iter_versions.index(active_iteration)
                if idx > 0:
                    prev_iteration = iter_versions[idx - 1]

            iter_dir = project_dir / ProjectFiles.ITERATIONS_DIR / active_iteration
            url_prefix = f"/projects/{selected_project_id}/iterations/{active_iteration}"
            if (iter_dir / IterationFiles.PREVIEW_GLB).is_file():
                artifacts["preview_glb_url"] = f"{url_prefix}/{IterationFiles.PREVIEW_GLB}"
            if (iter_dir / IterationFiles.MODEL_STL).is_file():
                artifacts["model_stl_url"] = f"{url_prefix}/{IterationFiles.MODEL_STL}"
            if (iter_dir / IterationFiles.MODEL_3MF).is_file():
                artifacts["model_3mf_url"] = f"{url_prefix}/{IterationFiles.MODEL_3MF}"
            if (iter_dir / IterationFiles.PLATE_GCODE_3MF).is_file():
                artifacts["plate_gcode_3mf_url"] = f"{url_prefix}/{IterationFiles.PLATE_GCODE_3MF}"

            if prev_iteration is not None:
                prev_glb = (
                    project_dir
                    / ProjectFiles.ITERATIONS_DIR
                    / prev_iteration
                    / IterationFiles.PREVIEW_GLB
                )
                if prev_glb.is_file():
                    artifacts["prev_preview_glb_url"] = (
                        f"/projects/{selected_project_id}/iterations/"
                        f"{prev_iteration}/{IterationFiles.PREVIEW_GLB}"
                    )

            renders_dir = iter_dir / IterationFiles.RENDERS_DIR
            if renders_dir.is_dir():
                artifacts["renders"] = [
                    {
                        "name": png.name,
                        "url": f"{url_prefix}/{IterationFiles.RENDERS_DIR}/{png.name}",
                    }
                    for png in sorted(renders_dir.glob("*.png"))
                    if png.is_file() and not png.name.startswith(".")
                ]

            geom_path = iter_dir / IterationFiles.QA_GEOMETRY
            if geom_path.is_file():
                try:
                    qa_geometry = GeometryQAReport.model_validate_json(
                        geom_path.read_text(encoding="utf-8")
                    ).model_dump(mode="json")
                except (OSError, ValidationError, ValueError):
                    qa_geometry = None

            slice_path = iter_dir / IterationFiles.QA_SLICE
            if slice_path.is_file():
                try:
                    qa_slice = SlicerQAReport.model_validate_json(
                        slice_path.read_text(encoding="utf-8")
                    ).model_dump(mode="json")
                except (OSError, ValidationError, ValueError):
                    qa_slice = None

            review_path = iter_dir / IterationFiles.REVIEW_JSON
            if review_path.is_file():
                try:
                    review = CriticReviewRecord.model_validate_json(
                        review_path.read_text(encoding="utf-8")
                    ).model_dump(mode="json")
                except (OSError, ValidationError, ValueError):
                    review = None

        feedback_pins = _read_feedback_pins(project_dir, active_iteration)
        staged_print = _read_latest_staged_print(project_dir, active_iteration)

    staged_ams_dict = _read_staged_ams_dry(project_dir, fallback_ticket=staged_ams_dry)
    calibration_dict = load_calibration_profile(repo_root=resolved_root).model_dump(mode="json")
    telemetry_dict = telemetry.model_dump(mode="json") if telemetry is not None else None
    if telemetry_dict is not None:
        raw_snap = telemetry_dict.get("bed_snapshot_path")
        sanitized_snap: str | None = None
        if isinstance(raw_snap, str) and raw_snap.strip():
            projects_root_real = Path(os.path.realpath(projects_dir))
            if raw_snap.startswith("/projects/"):
                rem = raw_snap[len("/projects/") :]
                sp_pid, sp_sep, sp_rel = rem.partition("/")
                if sp_sep and sp_pid and sp_rel:
                    try:
                        resolve_safe_project_artifact(projects_dir, sp_pid, sp_rel)
                        sanitized_snap = f"/projects/{sp_pid}/{sp_rel}"
                    except (AssetSecurityError, FileNotFoundError):
                        sanitized_snap = None
            else:
                try:
                    snap_real = Path(os.path.realpath(raw_snap))
                    if snap_real.is_relative_to(projects_root_real):
                        rel_parts = snap_real.relative_to(projects_root_real).parts
                        if len(rel_parts) >= 2:
                            sp_pid = rel_parts[0]
                            sp_rel = "/".join(rel_parts[1:])
                            resolve_safe_project_artifact(projects_dir, sp_pid, sp_rel)
                            sanitized_snap = f"/projects/{sp_pid}/{sp_rel}"
                except (OSError, ValueError, AssetSecurityError, FileNotFoundError):
                    sanitized_snap = None
        telemetry_dict["bed_snapshot_path"] = sanitized_snap

    bambu_avail = (
        bool(bambu_studio_available)
        if bambu_studio_available is not None
        else is_bambu_studio_available()
    )
    studio_mode = (
        "phase1_lan"
        if telemetry is not None and telemetry.mode is PrinterConnectionMode.PHASE1_LAN_DEV
        else "phase0_offline"
    )

    payload = StudioStatePayload.model_validate(
        {
            "asset_base_url": asset_base_url.rstrip("/"),
            "projects": project_entries,
            "active_project_id": selected_project_id,
            "active_iteration": active_iteration,
            "prev_iteration": prev_iteration,
            "state": state_dict,
            "artifacts": artifacts,
            "qa_geometry": qa_geometry,
            "qa_slice": qa_slice,
            "review": review,
            "decisions": decisions,
            "feedback_pins": feedback_pins,
            "staged_print": staged_print,
            "staged_ams_dry": staged_ams_dict,
            "telemetry": telemetry_dict,
            "calibration": calibration_dict,
            "bambu_studio_available": bambu_avail,
            "studio_mode": studio_mode,
        }
    )
    return payload.model_dump(mode="json")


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
            self.wfile.write(body)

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
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_host", "detail": "Non-loopback Host header rejected"},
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
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_host", "detail": "Non-loopback Host header rejected"},
                head_only=head_only,
            )
            return
        raw_path, _, raw_query = self.path.partition("?")
        try:
            _reject_raw_wire_path(raw_path)
        except AssetSecurityError as exc:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_path", "detail": str(exc)},
                head_only=head_only,
            )
            return

        decoded_path = urllib.parse.unquote(raw_path)
        if (
            _has_control_chars(decoded_path)
            or "\\" in decoded_path
            or ".." in decoded_path
            or "\x00" in decoded_path
        ):
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_path", "detail": "Invalid decoded path"},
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
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "studio_bundle_not_found"},
                head_only=head_only,
            )
            return
        try:
            with html_path.open("rb") as fh:
                st = os.fstat(fh.fileno())
                if not stat.S_ISREG(st.st_mode):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "studio_bundle_not_regular_file"},
                        head_only=head_only,
                    )
                    return
                if st.st_size == 0 or st.st_size > _MAX_STUDIO_HTML_BYTES:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": "studio_bundle_invalid_size"},
                        head_only=head_only,
                    )
                    return
                body = b"" if head_only else fh.read(st.st_size)
                body_len = st.st_size if head_only else len(body)
        except OSError:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "studio_bundle_unreadable"},
                head_only=head_only,
            )
            return

        self.send_response(HTTPStatus.OK)
        self._send_common_headers(
            content_type="text/html; charset=utf-8",
            content_length=body_len,
        )
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _serve_studio_state(self, raw_query: str, *, head_only: bool) -> None:
        params = urllib.parse.parse_qs(raw_query, keep_blank_values=False)
        project_id = (
            params.get("project", [None])[0] or params.get("project_id", [None])[0]
        )
        iteration = params.get("iteration", [None])[0]
        try:
            payload = self.server.owner.get_studio_state(project_id, iteration)
        except AssetSecurityError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_request", "detail": str(exc)},
                head_only=head_only,
            )
            return
        except FileNotFoundError as exc:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found", "detail": str(exc)},
                head_only=head_only,
            )
            return
        except ValueError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_request", "detail": str(exc)},
                head_only=head_only,
            )
            return

        self._send_json(HTTPStatus.OK, payload, head_only=head_only)

    def _serve_project_artifact(self, remainder: str, *, head_only: bool) -> None:
        project_id, sep, rel_path = remainder.partition("/")
        if not sep or not project_id or not rel_path:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_artifact_path"},
                head_only=head_only,
            )
            return

        projects_root = get_projects_dir(self.server.owner.repo_root)
        try:
            resolved_file, mime_type = resolve_safe_project_artifact(
                projects_root, project_id, rel_path
            )
        except AssetSecurityError as exc:
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_artifact", "detail": str(exc)},
                head_only=head_only,
            )
            return
        except FileNotFoundError:
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error": "artifact_not_found"},
                head_only=head_only,
            )
            return

        headers_sent = False
        try:
            with resolved_file.open("rb") as fh:
                st = os.fstat(fh.fileno())
                if not stat.S_ISREG(st.st_mode):
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "forbidden_artifact", "detail": "Not a regular file"},
                        head_only=head_only,
                    )
                    return
                self.send_response(HTTPStatus.OK)
                self._send_common_headers(
                    content_type=mime_type,
                    content_length=st.st_size,
                )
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
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "artifact_not_found"},
                    head_only=head_only,
                )
            return
        except OSError:
            if not headers_sent:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "artifact_unreadable"},
                    head_only=head_only,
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
        """Compute ``StudioStatePayload`` using the provider callback or disk fallback."""
        origin = self.base_url
        if self._studio_state_provider is not None:
            return self._studio_state_provider(project_id, iteration, origin)
        return build_studio_state_payload(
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


__all__ = [
    "ALLOWED_ASSET_EXTENSIONS",
    "ASSET_MIME_TYPES",
    "AssetSecurityError",
    "LoopbackAssetServer",
    "StudioStateProvider",
    "build_studio_state_payload",
    "is_bambu_studio_available",
    "resolve_cors_origin",
    "resolve_safe_project_artifact",
    "validate_project_id",
]
