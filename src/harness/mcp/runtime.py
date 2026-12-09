"""MCP server runtime wrapper, payload capping, adapter wiring, and UI resource host."""

from __future__ import annotations

import contextlib
import json
import logging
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
from harness.contracts import ProjectPhase, ProjectState, StagedAmsDryTicket
from harness.printer.keychain import MacOSKeychainStore
from harness.printer.p2s_adapter import BambuP2SLanAdapter, MockP2SAdapter, PrinterAdapter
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
    "run_geometry_qa",
    "run_slicer_qa",
    "generate_render_pack",
    "log_decision",
    "log_critic_review",
    "stage_print_job",
    "stage_ams_dry",
    "get_printer_telemetry",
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
        self._staged_ams_dry_lock = threading.Lock()
        self._staged_ams_dry: StagedAmsDryTicket | None = None

    @property
    def mcp_server(self) -> LowLevelMCPServer[Any, Any]:
        """Public accessor for the underlying low-level MCP server instance."""
        return self._mcp_server

    @property
    def staged_ams_dry(self) -> StagedAmsDryTicket | None:
        """Thread-safe snapshot of the most recently staged AMS drying ticket."""
        with self._staged_ams_dry_lock:
            return self._staged_ams_dry

    @staged_ams_dry.setter
    def staged_ams_dry(self, ticket: StagedAmsDryTicket | None) -> None:
        with self._staged_ams_dry_lock:
            self._staged_ams_dry = ticket

    def update_staged_ams_dry_status(
        self,
        new_status: Literal["started", "blocked"],
        *,
        human_pla_removed_confirmed: bool,
    ) -> None:
        """Atomically update the in-memory staged AMS drying ticket under lock."""
        with self._staged_ams_dry_lock:
            if self._staged_ams_dry is not None:
                self._staged_ams_dry = self._staged_ams_dry.model_copy(
                    update={
                        "status": new_status,
                        "human_pla_removed_confirmed": human_pla_removed_confirmed,
                    }
                )

    def resolve_studio_html_path(self) -> Path:
        """Resolve 3D Studio HTML path (explicit -> ``HARNESS_STUDIO_HTML`` -> ``studio/dist``)."""
        if self.studio_html_path is not None:
            return self.studio_html_path
        return get_studio_html_path(self.repo_root)

    def build_studio_state(
        self,
        project_id: str | None = None,
        iteration: str | None = None,
        asset_base_url: str | None = None,
    ) -> dict[str, Any]:
        """Build the canonical ``StudioStatePayload`` using live adapter telemetry."""
        origin = asset_base_url if asset_base_url is not None else self.asset_server.base_url
        return build_studio_state_payload(
            self.repo_root,
            origin,
            project_id=project_id,
            iteration=iteration,
            telemetry=self.adapter.get_telemetry(),
            staged_ams_dry=self.staged_ams_dry,
        )

    def close(self) -> None:
        """Disconnect printer adapter and stop the companion loopback asset server cleanly."""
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


_build_default_adapter = build_default_adapter

__all__ = [
    "APP_ONLY_META",
    "APP_ONLY_TOOL_NAMES",
    "FALLBACK_STUDIO_HTML",
    "MAX_ARTIFACT_B64_RAW_BYTES",
    "MAX_MODEL_TOOL_RESULT_BYTES",
    "MODEL_VISIBLE_TOOL_NAMES",
    "STUDIO_PANE_META",
    "HarnessFastMCP",
    "_build_default_adapter",
    "build_default_adapter",
    "error_result",
    "read_studio_html_bundle",
    "register_studio_resource",
    "resolve_active_or_explicit_iteration",
    "tool_result",
    "update_iteration_ref",
]
