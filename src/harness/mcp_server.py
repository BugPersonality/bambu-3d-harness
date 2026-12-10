"""Unified Antigravity MCP Server + MCP App host facade for 3d-harness.

Exposes:
- Single UI resource ``ui://3d-harness/studio.html`` (``text/html;profile=mcp-app``)
  with strict loopback ``_meta.ui.csp`` origins pointing at the companion
  :class:`harness.asset_server.LoopbackAssetServer` and ``prefersBorder: False``.
- Model-visible tools returning ``CallToolResult`` safely under Antigravity's
  1 MiB cap, including ``open_studio`` with ``aux_pane`` + ``global`` entrypoints
  and read-only ``get_print_monitor_status``.
- App-only tools declared strictly with ``meta={"ui": {"visibility": ["app"]}}``
  so the LLM can NEVER invoke physical hardware actuation (``app_start_print``,
  ``app_start_ams_drying``, ``app_resume_print``, ``app_stop_print``,
  ``app_skip_objects``, ``app_set_chamber_light``) or UI-only helpers directly.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from harness.asset_server import STANDALONE_SESSION_TTL_S, LoopbackAssetServer
from harness.config import STUDIO_LOOPBACK_HOST, resolve_repo_root
from harness.mcp import (
    APP_ONLY_META,
    APP_ONLY_TOOL_NAMES,
    MODEL_VISIBLE_TOOL_NAMES,
    STUDIO_PANE_META,
    VALID_SERVER_ROLES,
    HarnessFastMCP,
    ServerRole,
    build_default_adapter,
    register_cad_qa_tools,
    register_library_tools,
    register_printer_tools,
    register_project_tools,
    register_structural_fea_tool,
    register_studio_app_tools,
    register_studio_resource,
    register_topopt_tools,
)
from harness.printer.local_auth import LocalAuthVerifier
from harness.printer.p2s_adapter import PrinterAdapter


def create_mcp_server(
    repo_root: Path | None = None,
    *,
    adapter: PrinterAdapter | None = None,
    studio_html_path: Path | str | None = None,
    asset_host: str = STUDIO_LOOPBACK_HOST,
    asset_port: int = 0,
    allow_missing_studio_html: bool = False,
    local_auth_verifier: LocalAuthVerifier | None = None,
    ui_session_ttl_s: float | None = None,
    server_role: ServerRole = "all",
) -> HarnessFastMCP:
    """Create and configure the unified ``3d-harness`` FastMCP server.

    Starts the loopback ``127.0.0.1`` asset & Touch-ID-gated standalone UI server
    BEFORE registering ``ui://3d-harness/studio.html`` so ``_meta.ui.csp`` contains
    the exact bound origin ``http://127.0.0.1:<port>``.
    """
    if server_role not in VALID_SERVER_ROLES:
        raise ValueError(
            f"Invalid server_role {server_role!r}; expected one of {VALID_SERVER_ROLES}"
        )

    resolved_root = (
        Path(repo_root).expanduser().resolve() if repo_root is not None else resolve_repo_root()
    )
    explicit_html = (
        Path(studio_html_path).expanduser().resolve() if studio_html_path is not None else None
    )
    resolved_adapter = adapter if adapter is not None else build_default_adapter()

    asset_server = LoopbackAssetServer(
        repo_root=resolved_root,
        host=asset_host,
        port=asset_port,
        studio_html_path=explicit_html,
        local_auth_verifier=local_auth_verifier,
        ui_session_ttl_s=(
            ui_session_ttl_s if ui_session_ttl_s is not None else STANDALONE_SESSION_TTL_S
        ),
    )
    asset_origin = asset_server.start()

    server = HarnessFastMCP(
        "3d-harness",
        repo_root=resolved_root,
        asset_server=asset_server,
        adapter=resolved_adapter,
        studio_html_path=explicit_html,
        allow_missing_studio_html=allow_missing_studio_html,
        server_role=server_role,
    )
    asset_server.set_studio_state_provider(
        lambda pid, it, origin: server.build_studio_state(
            project_id=pid,
            iteration=it,
            asset_base_url=origin,
        )
    )
    asset_server.set_ui_action_dispatcher(server.dispatch_app_tool)

    register_studio_resource(server, asset_origin)
    register_project_tools(server)
    register_cad_qa_tools(server)
    register_topopt_tools(server)
    register_structural_fea_tool(server)
    register_printer_tools(server)
    register_library_tools(server)
    register_studio_app_tools(server)
    return server


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``harness-mcp`` (stdio by default; logs strictly to stderr)."""
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        prog="harness-mcp",
        description="Unified 3d-harness MCP Server and Antigravity 3D Studio App host.",
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root override.")
    parser.add_argument(
        "--studio-html",
        type=Path,
        default=None,
        help="Path to single-file 3D Studio HTML bundle.",
    )
    parser.add_argument(
        "--asset-port",
        type=int,
        default=0,
        help="Loopback 127.0.0.1 asset server port (default: 0 for ephemeral free port).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport (default: stdio).",
    )
    parser.add_argument(
        "--role",
        choices=VALID_SERVER_ROLES,
        default="all",
        help=(
            "MCP tool surface role: 'all' (default), 'builder' (omits critic review write), "
            "or 'critic' (exposes evidence read + critic review write only)."
        ),
    )
    args = parser.parse_args(argv)

    server = create_mcp_server(
        repo_root=args.repo_root,
        studio_html_path=args.studio_html,
        asset_port=args.asset_port,
        server_role=args.role,
    )
    try:
        server.run(transport=args.transport)
    finally:
        server.close()
    return 0


__all__ = [
    "APP_ONLY_META",
    "APP_ONLY_TOOL_NAMES",
    "MODEL_VISIBLE_TOOL_NAMES",
    "STUDIO_PANE_META",
    "VALID_SERVER_ROLES",
    "HarnessFastMCP",
    "ServerRole",
    "create_mcp_server",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
