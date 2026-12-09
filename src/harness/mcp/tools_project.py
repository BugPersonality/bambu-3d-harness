"""Project ledger, Mini-ADR decision, and 3D Studio launch MCP tool handlers."""

from __future__ import annotations

from typing import Any

from mcp import types
from pydantic import ValidationError

from harness.asset_server import AssetSecurityError
from harness.contracts import CameraFocusTarget, DecisionCard
from harness.io_atomic import flock_directory
from harness.mcp.runtime import (
    STUDIO_PANE_META,
    HarnessFastMCP,
    error_result,
    tool_result,
)
from harness.project import (
    ProjectError,
    append_decision,
    get_project_snapshot,
    load_project_state,
    read_decisions,
)
from harness.project import create_project as ledger_create_project
from harness.project import list_projects as ledger_list_projects
from harness.studio_state import resolve_strict_project_dir


def handle_list_projects(server: HarnessFastMCP) -> types.CallToolResult:
    """List all durable projects under ``projects/`` sorted by most recently updated."""
    summaries = ledger_list_projects(repo_root=server.repo_root)
    items = [s.model_dump(mode="json") for s in summaries]
    text = (
        f"Found {len(items)} project(s): " + ", ".join(s.project_id for s in summaries[:10])
        if items
        else "No projects found in projects/."
    )
    return tool_result(text, {"count": len(items), "projects": items})


def handle_create_project(
    server: HarnessFastMCP,
    slug: str,
    goal: str,
    track: str = "parametric_cad",
    tier: str = "T1_express",
    title: str | None = None,
    date_str: str | None = None,
) -> types.CallToolResult:
    """Scaffold a new durable project directory under ``projects/<YYYY-MM-DD>-<slug>/``."""
    try:
        proj_dir = ledger_create_project(
            slug=slug,
            goal=goal,
            track=track,
            tier=tier,
            title=title,
            date_str=date_str,
            repo_root=server.repo_root,
            actor="mcp",
        )
    except (ProjectError, FileExistsError, ValueError) as exc:
        return error_result(str(exc), error_code="create_project_failed")

    state = load_project_state(proj_dir)
    return tool_result(
        f"Created project {state.project_id} ({state.track.value}, {state.tier.value}).",
        {
            "ok": True,
            "project_id": state.project_id,
            "project_dir": str(proj_dir),
            "state": state.model_dump(mode="json"),
        },
    )


def handle_get_project_state(
    server: HarnessFastMCP,
    project_id: str,
    ledger_limit: int = 25,
) -> types.CallToolResult:
    """Return structured project state, compiled design constraints, decisions, and QA."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    clamped_limit = max(0, min(int(ledger_limit), 100))
    snapshot = get_project_snapshot(proj_dir, ledger_limit=clamped_limit)
    st = snapshot.state
    summary = (
        f"Project {st.project_id}: phase={st.phase.value}, "
        f"active={st.active_version or 'none'}, iterations={len(st.iterations)}, "
        f"locked={len(st.locked)}, decisions={len(snapshot.decisions)}."
    )
    return tool_result(summary, snapshot.model_dump(mode="json"))


def handle_log_decision(
    server: HarnessFastMCP,
    project_id: str,
    title: str,
    rationale: str,
    category: str = "dfam",
    decision_id: str | None = None,
    iteration: str | None = None,
    alternatives: list[str] | None = None,
    supersedes: str | None = None,
    focus: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> types.CallToolResult:
    """Append a structured Mini-ADR ``DecisionCard`` to ``decisions.jsonl``."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    try:
        focus_obj = CameraFocusTarget.model_validate(focus) if focus is not None else None
        with flock_directory(proj_dir):
            existing = read_decisions(proj_dir)
            resolved_id = (
                decision_id.strip()
                if decision_id and decision_id.strip()
                else f"D-{len(existing) + 1:03d}"
            )
            state = load_project_state(proj_dir)
            resolved_iter = iteration if iteration is not None else state.active_version
            card = DecisionCard.model_validate(
                {
                    "id": resolved_id,
                    "iteration": resolved_iter,
                    "category": category,
                    "title": title,
                    "rationale": rationale,
                    "alternatives": list(alternatives) if alternatives else [],
                    "supersedes": supersedes,
                    "focus": focus_obj,
                    "metrics": dict(metrics) if metrics else {},
                }
            )
            saved = append_decision(proj_dir, card, actor="mcp")
    except (ValidationError, ValueError, OSError) as exc:
        return error_result(str(exc), error_code="invalid_decision")

    return tool_result(
        f"Logged decision [{saved.id}] {saved.title} in {proj_dir.name}.",
        {
            "ok": True,
            "project_id": proj_dir.name,
            "decision": saved.model_dump(mode="json"),
        },
    )


def handle_open_studio(
    server: HarnessFastMCP,
    project_id: str | None = None,
    iteration: str | None = None,
) -> types.CallToolResult:
    """Open the interactive 3D Studio MCP App (side pane or full page)."""
    try:
        payload = server.build_studio_state(project_id=project_id, iteration=iteration)
    except (AssetSecurityError, FileNotFoundError, ValueError) as exc:
        return error_result(str(exc), error_code="open_studio_failed")

    active_pid = payload["active_project_id"] or "welcome"
    active_it = payload["active_iteration"] or "none"
    text = (
        f"Opened 3D Studio for project={active_pid}, iteration={active_it} "
        f"(mode={payload['studio_mode']}, assets={payload['asset_base_url']})."
    )
    return tool_result(text, payload)


def register_project_tools(server: HarnessFastMCP) -> None:
    """Register project ledger, decision, and ``open_studio`` model-visible tools."""

    @server.tool(
        name="list_projects",
        title="List 3D Projects",
        description=(
            "List all durable 3d-harness projects under projects/ sorted by most recently updated."
        ),
    )
    def tool_list_projects() -> types.CallToolResult:
        return handle_list_projects(server)

    @server.tool(
        name="create_project",
        title="Create 3D Project",
        description="Scaffold a new durable project directory under projects/<YYYY-MM-DD>-<slug>/.",
    )
    def tool_create_project(
        slug: str,
        goal: str,
        track: str = "parametric_cad",
        tier: str = "T1_express",
        title: str | None = None,
        date_str: str | None = None,
    ) -> types.CallToolResult:
        return handle_create_project(
            server,
            slug=slug,
            goal=goal,
            track=track,
            tier=tier,
            title=title,
            date_str=date_str,
        )

    @server.tool(
        name="get_project_state",
        title="Get Project State",
        description=(
            "Return structured project state, compiled design constraints, decisions, QA, "
            "and artifacts."
        ),
    )
    def tool_get_project_state(
        project_id: str,
        ledger_limit: int = 25,
    ) -> types.CallToolResult:
        return handle_get_project_state(server, project_id=project_id, ledger_limit=ledger_limit)

    @server.tool(
        name="log_decision",
        title="Log Decision Card",
        description=(
            "Append a structured Mini-ADR DecisionCard to decisions.jsonl "
            "for 3D Studio visibility."
        ),
    )
    def tool_log_decision(
        project_id: str,
        title: str,
        rationale: str,
        category: str = "dfam",
        decision_id: str | None = None,
        iteration: str | None = None,
        alternatives: list[str] | None = None,
        supersedes: str | None = None,
        focus: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> types.CallToolResult:
        return handle_log_decision(
            server,
            project_id=project_id,
            title=title,
            rationale=rationale,
            category=category,
            decision_id=decision_id,
            iteration=iteration,
            alternatives=alternatives,
            supersedes=supersedes,
            focus=focus,
            metrics=metrics,
        )

    @server.tool(
        name="open_studio",
        title="3D Studio",
        description=(
            "Open the interactive 3D Studio MCP App (side pane or full page). "
            "All arguments are optional; empty {} opens the most recent project."
        ),
        meta=STUDIO_PANE_META,
    )
    def tool_open_studio(
        project_id: str | None = None,
        iteration: str | None = None,
    ) -> types.CallToolResult:
        return handle_open_studio(server, project_id=project_id, iteration=iteration)


__all__ = [
    "handle_create_project",
    "handle_get_project_state",
    "handle_list_projects",
    "handle_log_decision",
    "handle_open_studio",
    "register_project_tools",
]
