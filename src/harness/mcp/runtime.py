"""MCP server runtime wrapper, payload capping, adapter wiring, and UI resource host."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Final, Literal

from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.server.lowlevel.server import Server as LowLevelMCPServer

from harness.asset_server import LoopbackAssetServer
from harness.config import (
    MCP_APP_MIME_TYPE,
    MCP_STUDIO_RESOURCE_URI,
    STUDIO_HTML_HARD_CAP_BYTES,
    VERSION_RE,
    get_studio_html_path,
)
from harness.contracts import (
    PrinterTelemetrySnapshot,
    ProjectPhase,
    ProjectState,
    StagedAmsDryTicket,
    StagedPrintTicket,
)
from harness.printer.edge_cv import EdgeDefectDetector, create_edge_defect_detector
from harness.printer.keychain import MacOSKeychainStore
from harness.printer.p2s_adapter import BambuP2SLanAdapter, MockP2SAdapter, PrinterAdapter
from harness.printer.watchdog import PrintWatchdog
from harness.project import (
    ProjectError,
    get_iteration_dir,
    load_project_state,
    update_project_state,
)
from harness.studio_state import build_studio_state_payload

logger = logging.getLogger(__name__)

APP_ONLY_META: Final[dict[str, Any]] = {"ui": {"visibility": ["app"]}}
STUDIO_PANE_META: Final[dict[str, Any]] = {
    "ui": {"resourceUri": MCP_STUDIO_RESOURCE_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "3D Studio"},
            {"type": "global", "title": "3D Studio"},
        ]
    },
}

MODEL_VISIBLE_TOOL_NAMES: Final[tuple[str, ...]] = (
    "list_projects",
    "create_project",
    "get_project_state",
    "build_cad_iteration",
    "run_topology_optimization",
    "run_geometry_qa",
    "run_slicer_qa",
    "generate_render_pack",
    "get_iteration_evidence",
    "log_decision",
    "log_critic_review",
    "stage_print_job",
    "stage_ams_dry",
    "get_printer_telemetry",
    "get_print_monitor_status",
    "pause_print",
    "open_studio",
)

APP_ONLY_TOOL_NAMES: Final[tuple[str, ...]] = (
    "app_get_studio_state",
    "app_get_artifact_b64",
    "app_save_feedback_pin",
    "app_open_in_bambu_studio",
    "app_start_print",
    "app_start_ams_drying",
    "app_capture_bed_snapshot",
    "app_select_concept",
    "app_resume_print",
    "app_stop_print",
    "app_skip_objects",
    "app_set_chamber_light",
    "app_acknowledge_watchdog_alert",
)

MAX_MODEL_TOOL_RESULT_BYTES: Final[int] = 950_000  # Strictly below Antigravity's 1 MiB cap
MAX_ARTIFACT_B64_RAW_BYTES: Final[int] = 6 * 1024 * 1024  # 6 MiB raw binary cap

FALLBACK_STUDIO_HTML: Final[str] = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>3D Studio (Fallback)</title></head>
<body style="background:#0F1117;color:#F1F5F9;font-family:system-ui,sans-serif;padding:24px;">
<h1>3D Studio — Bundle Not Built</h1>
<p>Build <code>studio/dist/index.html</code> via <code>pnpm --dir studio build</code>
or set <code>HARNESS_STUDIO_HTML</code>.</p>
</body>
</html>
"""


def format_compact_json_block(tag: str, data: dict[str, Any], *, max_bytes: int = 8192) -> str:
    """Format a compact JSON suffix for ``TextContent`` so models see critical fields even when
    clients strip ``CallToolResult.structuredContent``."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)
    encoded = raw.encode("utf-8")
    if len(encoded) > max_bytes:
        truncated = encoded[: max(64, max_bytes - 32)].decode("utf-8", errors="ignore")
        return f"{tag}: {truncated}...[truncated]"
    return f"{tag}: {raw}"


def tool_result(
    text: str,
    structured: dict[str, Any],
    *,
    is_error: bool = False,
    enforce_model_cap: bool = True,
) -> types.CallToolResult:
    """Build a ``CallToolResult`` with both text ``content`` and ``structuredContent``."""
    payload = structured
    if enforce_model_cap:
        encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        if len(encoded) > MAX_MODEL_TOOL_RESULT_BYTES:
            trimmed = dict(payload)
            for list_key in ("recent_ledger", "decisions", "feedback_pins"):
                val = trimmed.get(list_key)
                if isinstance(val, list) and len(val) > 25:
                    trimmed[list_key] = val[-25:]
            for text_key in ("brief_text", "design_active_text"):
                tval = trimmed.get(text_key)
                if isinstance(tval, str) and len(tval) > 16_000:
                    trimmed[text_key] = tval[:16_000] + "\n... [truncated]"
            trimmed["_truncated_for_mcp_cap"] = True
            re_encoded = json.dumps(trimmed, ensure_ascii=False, default=str).encode("utf-8")
            if len(re_encoded) > MAX_MODEL_TOOL_RESULT_BYTES:
                payload = {
                    "ok": bool(trimmed.get("ok", True)),
                    "_truncated_for_mcp_cap": True,
                    "summary": text[:4096],
                    "keys": sorted(trimmed.keys()),
                }
            else:
                payload = trimmed

    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structuredContent=payload,
        isError=is_error,
    )


def error_result(
    message: str,
    *,
    error_code: str = "error",
    details: dict[str, Any] | None = None,
) -> types.CallToolResult:
    """Build a standardized structured error ``CallToolResult``."""
    payload: dict[str, Any] = {"ok": False, "error": error_code, "message": message}
    if details:
        payload.update(details)
    return tool_result(message, payload, is_error=True, enforce_model_cap=False)


def resolve_active_or_explicit_iteration(project_dir: Path, iteration: str | None) -> str:
    """Resolve an explicit ``vNNN`` iteration tag or fall back to ``state.active_version``."""
    state = load_project_state(project_dir)
    if iteration is not None and iteration.strip():
        clean = iteration.strip()
        if not VERSION_RE.fullmatch(clean):
            raise ProjectError(f"Invalid iteration tag {clean!r}; expected vNNN (e.g. v001)")
        iter_dir = get_iteration_dir(project_dir, clean)
        if not iter_dir.is_dir():
            raise FileNotFoundError(f"Iteration {clean!r} does not exist in {state.project_id}")
        return clean
    if state.active_version is None:
        raise ProjectError(f"Project {state.project_id!r} has no active iteration yet")
    return state.active_version


def update_iteration_ref(
    project_dir: Path,
    iteration: str,
    updates: dict[str, Any],
    *,
    advance_phase_to: ProjectPhase | None = None,
    allowed_prior_phases: set[ProjectPhase] | None = None,
) -> None:
    """Atomically update fields on one ``IterationRef`` inside ``state.json``."""

    def _mutate(state: ProjectState) -> ProjectState:
        new_iters = [
            ref.model_copy(update=updates) if ref.version == iteration else ref
            for ref in state.iterations
        ]
        state_updates: dict[str, Any] = {"iterations": new_iters}
        if advance_phase_to is not None and (
            allowed_prior_phases is None or state.phase in allowed_prior_phases
        ):
            state_updates["phase"] = advance_phase_to
        return state.model_copy(update=state_updates)

    update_project_state(project_dir, _mutate)


def build_default_adapter() -> PrinterAdapter:
    """Select Phase 1 LAN adapter if enabled & Keychain configured, else MockP2SAdapter."""
    mode = os.environ.get("HARNESS_PRINTER_MODE", "mock").strip().lower()
    if mode in {"lan", "phase1", "phase1_lan", "phase1_lan_dev"}:
        store = MacOSKeychainStore()
        if store.has_credentials():
            adapter = BambuP2SLanAdapter(store)
            try:
                adapter.connect()
            except Exception as exc:
                logger.warning("BambuP2SLanAdapter initial connect deferred: %s", exc)
            return adapter
        logger.warning(
            "HARNESS_PRINTER_MODE=%r requested but no macOS Keychain credentials found; "
            "falling back to MockP2SAdapter",
            mode,
        )
    return MockP2SAdapter()


def staged_ams_dry_matches(
    ticket: StagedAmsDryTicket,
    *,
    ams_id: int | None = None,
    temp_c: float | None = None,
    duration_h: float | None = None,
) -> bool:
    """Return True if ``ticket`` matches all supplied ``(ams_id, temp_c, duration_h)`` params."""
    if ams_id is not None and ticket.ams_id != ams_id:
        return False
    if temp_c is not None and (
        isinstance(temp_c, bool)
        or not isinstance(temp_c, (int, float))
        or not math.isfinite(temp_c)
        or abs(ticket.temp_c - temp_c) > 1e-6
    ):
        return False
    return not (
        duration_h is not None
        and (
            isinstance(duration_h, bool)
            or not isinstance(duration_h, (int, float))
            or not math.isfinite(duration_h)
            or abs(ticket.duration_h - duration_h) > 1e-6
        )
    )


def _read_git_head_sha(repo_root: Path) -> str | None:
    """Read current git HEAD SHA directly from ``.git`` without spawning subprocesses."""
    dot_git = repo_root / ".git"
    git_dir: Path | None = None
    try:
        if dot_git.is_dir():
            git_dir = dot_git
        elif dot_git.is_file():
            raw = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
            if raw.lower().startswith("gitdir:"):
                rel = raw.split(":", 1)[1].strip()
                cand = Path(rel)
                git_dir = cand if cand.is_absolute() else (repo_root / cand).resolve()
        if git_dir is None:
            return None
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return None
        head_text = head_file.read_text(encoding="utf-8", errors="ignore").strip()
        if not head_text:
            return None
        if head_text.startswith("ref:"):
            ref_name = head_text.split(":", 1)[1].strip()
            ref_file = git_dir / ref_name
            if ref_file.is_file():
                return ref_file.read_text(encoding="utf-8", errors="ignore").strip() or None
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("#") or " " not in line:
                        continue
                    sha, ref = line.split(" ", 1)
                    if ref.strip() == ref_name:
                        return sha.strip() or None
            return ref_name
        return head_text
    except OSError:
        return None


def _max_python_src_mtime(src_root: Path) -> float:
    """Return max mtime (epoch seconds) of ``*.py`` files under ``src_root``, or ``0.0``."""
    if not src_root.is_dir():
        return 0.0
    max_mtime = 0.0
    stack: list[Path] = [src_root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    name = entry.name
                    if name == "__pycache__" or name.startswith("."):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif name.endswith(".py") and entry.is_file(follow_symlinks=False):
                            mt = entry.stat(follow_symlinks=False).st_mtime
                            if mt > max_mtime:
                                max_mtime = mt
                    except OSError:
                        continue
        except OSError:
            continue
    return max_mtime


def capture_source_fingerprint(repo_root: Path) -> tuple[str | None, float]:
    """Capture lightweight ``(git_head_sha, max_src_mtime)`` fingerprint for staleness checks."""
    return (
        _read_git_head_sha(repo_root),
        _max_python_src_mtime(repo_root / "src" / "harness"),
    )


class HarnessFastMCP(FastMCP):
    """``FastMCP`` server owning the companion loopback asset server and printer adapter."""

    def __init__(
        self,
        name: str,
        *,
        repo_root: Path,
        asset_server: LoopbackAssetServer,
        adapter: PrinterAdapter,
        studio_html_path: Path | None,
        allow_missing_studio_html: bool,
    ) -> None:
        super().__init__(name)
        self.repo_root: Path = repo_root
        self.asset_server: LoopbackAssetServer = asset_server
        self.adapter: PrinterAdapter = adapter
        self.studio_html_path: Path | None = studio_html_path
        self.allow_missing_studio_html: bool = allow_missing_studio_html
        self._startup_git_head, self._startup_src_mtime = capture_source_fingerprint(repo_root)
        self._staged_ams_dry_lock = threading.Lock()
        self._staged_ams_dry_by_project: dict[str | None, StagedAmsDryTicket] = {}
        self._last_staged_ams_dry_key: str | None = None
        self._watchdog_lock = threading.RLock()
        self._watchdog: PrintWatchdog | None = None

    def check_server_staleness(self) -> dict[str, Any]:
        """Detect whether git HEAD or ``src/harness/**/*.py`` changed since server startup."""
        cur_head, cur_mtime = capture_source_fingerprint(self.repo_root)
        head_changed = cur_head != self._startup_git_head
        src_changed = cur_mtime > (self._startup_src_mtime + 1e-6)
        stale = head_changed or src_changed
        result: dict[str, Any] = {"server_stale": stale}
        if stale:
            reasons: list[str] = []
            if head_changed:
                reasons.append("git HEAD changed")
            if src_changed:
                reasons.append("src/harness/*.py modified")
            result["server_stale_hint"] = (
                f"MCP server code is stale ({', '.join(reasons)}); "
                "restart harness-mcp (run `make restart-mcp` for instructions) "
                "to load latest changes."
            )
        return result

    @property
    def mcp_server(self) -> LowLevelMCPServer[Any, Any]:
        """Public accessor for the underlying low-level MCP server instance."""
        return self._mcp_server

    def get_staged_ams_dry(self, project_id: str | None = None) -> StagedAmsDryTicket | None:
        """Return the thread-safe staged AMS drying ticket scoped to ``project_id``."""
        with self._staged_ams_dry_lock:
            if project_id is not None:
                ticket = self._staged_ams_dry_by_project.get(project_id)
                if ticket is not None:
                    return ticket
                return self._staged_ams_dry_by_project.get(None)
            ticket = self._staged_ams_dry_by_project.get(None)
            if ticket is not None:
                return ticket
            return self._staged_ams_dry_by_project.get(self._last_staged_ams_dry_key)

    def set_staged_ams_dry(self, ticket: StagedAmsDryTicket) -> None:
        """Store a staged AMS drying ticket under its project scope (thread-safe)."""
        with self._staged_ams_dry_lock:
            self._staged_ams_dry_by_project[ticket.project_id] = ticket
            self._last_staged_ams_dry_key = ticket.project_id

    @property
    def staged_ams_dry(self) -> StagedAmsDryTicket | None:
        """Thread-safe snapshot of the most recently staged AMS drying ticket."""
        with self._staged_ams_dry_lock:
            return self._staged_ams_dry_by_project.get(self._last_staged_ams_dry_key)

    @staged_ams_dry.setter
    def staged_ams_dry(self, ticket: StagedAmsDryTicket | None) -> None:
        with self._staged_ams_dry_lock:
            if ticket is None:
                self._staged_ams_dry_by_project.clear()
                self._last_staged_ams_dry_key = None
            else:
                self._staged_ams_dry_by_project[ticket.project_id] = ticket
                self._last_staged_ams_dry_key = ticket.project_id

    def update_staged_ams_dry_status(
        self,
        new_status: Literal["started", "blocked"],
        *,
        human_pla_removed_confirmed: bool,
        project_id: str | None = None,
        ams_id: int | None = None,
        temp_c: float | None = None,
        duration_h: float | None = None,
    ) -> bool:
        """Atomically update a matching project-scoped in-memory staged AMS dry ticket."""
        with self._staged_ams_dry_lock:
            existing = self._staged_ams_dry_by_project.get(project_id)
            if existing is None:
                return False
            if not staged_ams_dry_matches(
                existing,
                ams_id=ams_id,
                temp_c=temp_c,
                duration_h=duration_h,
            ):
                return False
            self._staged_ams_dry_by_project[project_id] = existing.model_copy(
                update={
                    "status": new_status,
                    "human_pla_removed_confirmed": human_pla_removed_confirmed,
                }
            )
            return True

    def resolve_studio_html_path(self) -> Path:
        """Resolve 3D Studio HTML path (explicit -> ``HARNESS_STUDIO_HTML`` -> ``studio/dist``)."""
        if self.studio_html_path is not None:
            return self.studio_html_path
        return get_studio_html_path(self.repo_root)

    def start_watchdog(
        self,
        project_dir: Path,
        ticket: StagedPrintTicket,
        *,
        initial_telemetry: PrinterTelemetrySnapshot | None = None,
        detector: EdgeDefectDetector | None = None,
    ) -> PrintWatchdog:
        """Start (or replace) the event-driven P5 ``PrintWatchdog`` for an active print job."""
        with self._watchdog_lock:
            if self._watchdog is not None:
                with contextlib.suppress(Exception):
                    self._watchdog.stop()
            watchdog = PrintWatchdog(
                self.adapter,
                project_dir,
                ticket,
                detector=detector or create_edge_defect_detector(),
            )
            watchdog.start(initial_telemetry=initial_telemetry, evaluate_initial=False)
            self._watchdog = watchdog
            return watchdog

    def get_watchdog(
        self,
        *,
        project_id: str | None = None,
        print_id: str | None = None,
    ) -> PrintWatchdog | None:
        """Return current ``PrintWatchdog`` if it matches optional ``project_id``/``print_id``."""
        with self._watchdog_lock:
            wd = self._watchdog
            if wd is None:
                return None
            if project_id is not None and wd.project_id != project_id:
                return None
            if print_id is not None and wd.print_id != print_id:
                return None
            return wd

    def stop_watchdog(self) -> None:
        """Stop and finalize any running ``PrintWatchdog`` cleanly."""
        with self._watchdog_lock:
            wd = self._watchdog
            if wd is not None:
                with contextlib.suppress(Exception):
                    wd.stop()

    def build_studio_state(
        self,
        project_id: str | None = None,
        iteration: str | None = None,
        asset_base_url: str | None = None,
    ) -> dict[str, Any]:
        """Build the canonical ``StudioStatePayload`` using live adapter telemetry & watchdog."""
        origin = asset_base_url if asset_base_url is not None else self.asset_server.base_url
        clean_pid = project_id.strip() if project_id is not None and project_id.strip() else None
        live_tel = self.adapter.get_telemetry()
        wd = (
            self.get_watchdog(project_id=clean_pid)
            if clean_pid is not None
            else self.get_watchdog()
        )
        monitor_status = wd.get_status(live_telemetry=live_tel) if wd is not None else None
        return build_studio_state_payload(
            self.repo_root,
            origin,
            project_id=project_id,
            iteration=iteration,
            telemetry=live_tel,
            staged_ams_dry=self.get_staged_ams_dry(clean_pid),
            print_monitor=monitor_status,
        )

    def close(self) -> None:
        """Stop watchdog, disconnect printer adapter, and stop loopback asset server cleanly."""
        with contextlib.suppress(Exception):
            self.stop_watchdog()
        with contextlib.suppress(Exception):
            self.adapter.disconnect()
        self.asset_server.stop()

    def __enter__(self) -> HarnessFastMCP:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def read_studio_html_bundle(server: HarnessFastMCP) -> str:
    """Read and size-validate the 3D Studio single-file HTML bundle on demand."""
    html_path = server.resolve_studio_html_path()
    if not html_path.is_file():
        if server.allow_missing_studio_html:
            return FALLBACK_STUDIO_HTML
        raise FileNotFoundError(
            f"3D Studio HTML bundle not found at {html_path}. "
            "Build it with `pnpm --dir studio build` or set HARNESS_STUDIO_HTML."
        )
    raw = html_path.read_bytes()
    if len(raw) == 0:
        raise ValueError(f"3D Studio HTML bundle is empty: {html_path}")
    if len(raw) > STUDIO_HTML_HARD_CAP_BYTES:
        raise ValueError(
            f"3D Studio HTML bundle ({len(raw)} bytes) exceeds Antigravity 10 MiB limit"
        )
    return raw.decode("utf-8")


def register_studio_resource(server: HarnessFastMCP, asset_origin: str) -> None:
    """Register ``ui://3d-harness/studio.html`` with CSP bound to ``asset_origin``."""
    studio_resource_meta: dict[str, Any] = {
        "ui": {
            "prefersBorder": False,
            "csp": {
                "connectDomains": [asset_origin],
                "resourceDomains": [asset_origin],
            },
        }
    }

    @server.resource(
        MCP_STUDIO_RESOURCE_URI,
        name="3D Studio",
        description=(
            "Interactive Antigravity 3D CAD inspector, Pre-Flight Safety Gate, "
            "and AMS 2 Pro controller."
        ),
        mime_type=MCP_APP_MIME_TYPE,
        meta=studio_resource_meta,
    )
    def read_studio_html() -> str:
        return read_studio_html_bundle(server)


def check_server_staleness(server: HarnessFastMCP) -> dict[str, Any]:
    """Return ``{"server_stale": bool}`` (plus ``server_stale_hint`` when stale)."""
    return server.check_server_staleness()


__all__ = [
    "APP_ONLY_META",
    "APP_ONLY_TOOL_NAMES",
    "FALLBACK_STUDIO_HTML",
    "MAX_ARTIFACT_B64_RAW_BYTES",
    "MAX_MODEL_TOOL_RESULT_BYTES",
    "MODEL_VISIBLE_TOOL_NAMES",
    "STUDIO_PANE_META",
    "HarnessFastMCP",
    "build_default_adapter",
    "capture_source_fingerprint",
    "check_server_staleness",
    "error_result",
    "format_compact_json_block",
    "read_studio_html_bundle",
    "register_studio_resource",
    "resolve_active_or_explicit_iteration",
    "staged_ams_dry_matches",
    "tool_result",
    "update_iteration_ref",
]
