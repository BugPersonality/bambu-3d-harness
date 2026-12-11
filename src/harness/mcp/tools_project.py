"""Project ledger, Mini-ADR decision, and 3D Studio launch MCP tool handlers."""

from __future__ import annotations

import urllib.parse
from typing import Annotated, Any, Literal

from mcp import types
from pydantic import Field, ValidationError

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
from harness.validators.slicer_qa import detect_bambu_studio_cli

TrackLiteral = Literal["parametric_cad", "organic_sculpt", "hybrid_assembly"]
TierLiteral = Literal["T1_express", "T2_studio"]
DecisionCategoryLiteral = Literal[
    "geometry",
    "material",
    "tolerance",
    "dfam",
    "orientation",
    "ams",
    "safety",
    "cost",
    "concept",
    "workflow",
    "slicer",
    "fit_test",
    "postmortem",
    "other",
]


def handle_list_projects(server: HarnessFastMCP) -> types.CallToolResult:
    """List all durable projects under ``projects/`` sorted by most recently updated."""
    unavailable: list[str] = []
    summaries = ledger_list_projects(repo_root=server.repo_root, unavailable=unavailable)
    items = [s.model_dump(mode="json") for s in summaries]
    stale_info = server.check_server_staleness()
    text = (
        f"Found {len(items)} project(s): " + ", ".join(s.project_id for s in summaries[:10])
        if items
        else "No projects found in projects/."
    )
    if stale_info.get("server_stale"):
        text += f" [WARN: {stale_info['server_stale_hint']}]"
    if unavailable:
        text += f" Unavailable project records: {len(unavailable)}."
    return tool_result(
        text,
        {"count": len(items), "projects": items, "unavailable_projects": unavailable, **stale_info},
    )


def handle_create_project(
    server: HarnessFastMCP,
    slug: str,
    goal: str,
    track: str = "parametric_cad",
    tier: str = "T1_express",
    title: str | None = None,
    date_str: str | None = None,
    original_request: str | None = None,
) -> types.CallToolResult:
    """Scaffold a new durable project directory under ``projects/<YYYY-MM-DD>-<slug>/``."""
    try:
        proj_dir = ledger_create_project(
            slug=slug,
            goal=goal,
            track=track,
            tier=tier,
            title=title,
            original_request=original_request,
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
    try:
        snapshot = get_project_snapshot(proj_dir, ledger_limit=clamped_limit)
    except (ValueError, OSError):
        return error_result(
            "Project records are unavailable. Check the saved state before editing.",
            error_code="project_unavailable",
        )
    st = snapshot.state
    slicer_available = detect_bambu_studio_cli() is not None
    stale_info = server.check_server_staleness()
    summary = (
        f"Project {st.project_id}: phase={st.phase.value}, "
        f"active={st.active_version or 'none'}, iterations={len(st.iterations)}, "
        f"locked={len(st.locked)}, decisions={len(snapshot.decisions)}, "
        f"slicer_available={slicer_available}."
    )
    if stale_info.get("server_stale"):
        summary += f" [WARN: {stale_info['server_stale_hint']}]"
    payload = {
        **snapshot.model_dump(mode="json"),
        "slicer_available": slicer_available,
        **stale_info,
    }
    return tool_result(summary, payload)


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
    focus: CameraFocusTarget | dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    *,
    author: Literal["human", "agent"] = "agent",
    actor: str | None = None,
) -> types.CallToolResult:
    """Append a structured Mini-ADR ``DecisionCard`` to ``decisions.jsonl``."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    try:
        focus_obj = (
            focus
            if isinstance(focus, CameraFocusTarget)
            else (CameraFocusTarget.model_validate(focus) if focus is not None else None)
        )
        resolved_actor = (
            actor if actor is not None else ("user" if author == "human" else "mcp")
        )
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
                    "author": author,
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
            saved = append_decision(proj_dir, card, actor=resolved_actor)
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

    stale_info = server.check_server_staleness()
    result_payload = {**payload, **stale_info}
    active_pid = result_payload["active_project_id"] or "welcome"
    active_it = result_payload["active_iteration"] or "none"
    base_url = str(result_payload.get("asset_base_url") or "").rstrip("/")
    query_params: dict[str, str] = {}
    if result_payload.get("active_project_id"):
        query_params["project"] = str(result_payload["active_project_id"])
    if result_payload.get("active_iteration"):
        query_params["iteration"] = str(result_payload["active_iteration"])
    query_str = urllib.parse.urlencode(query_params)
    studio_url = f"{base_url}/studio?{query_str}" if query_str else f"{base_url}/studio"
    result_payload["studio_url"] = studio_url
    text = (
        f"Opened 3D Studio for project={active_pid}, iteration={active_it} "
        f"(mode={result_payload['studio_mode']}, assets={result_payload['asset_base_url']}). "
        f"Direct browser fallback URL (if side pane was closed): {studio_url}"
    )
    if stale_info.get("server_stale"):
        text += f" [WARN: {stale_info['server_stale_hint']}]"
    return tool_result(text, result_payload)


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
        description=(
            "Scaffold a new durable project under projects/<YYYY-MM-DD>-<slug>/ with "
            "immutable '## Original User Request' and provenance-tagged brief.md."
        ),
    )
    def tool_create_project(
        slug: Annotated[str, Field(description="Short lowercase-hyphen project slug.")],
        goal: Annotated[str, Field(description="Concise engineering goal for the part.")],
        track: Annotated[
            TrackLiteral,
            Field(
                description=(
                    "Generation track: parametric_cad, organic_sculpt, or hybrid_assembly."
                )
            ),
        ] = "parametric_cad",
        tier: Annotated[
            TierLiteral,
            Field(description="Workflow ceremony tier: T1_express or T2_studio."),
        ] = "T1_express",
        title: Annotated[str | None, Field(description="Optional human-readable title.")] = None,
        date_str: Annotated[
            str | None, Field(description="Optional YYYY-MM-DD date prefix override.")
        ] = None,
        original_request: Annotated[
            str | None,
            Field(
                description=(
                    "Verbatim original user prompt preserved in brief.md under "
                    "'## Original User Request' (defaults to goal)."
                )
            ),
        ] = None,
    ) -> types.CallToolResult:
        return handle_create_project(
            server,
            slug=slug,
            goal=goal,
            track=track,
            tier=tier,
            title=title,
            date_str=date_str,
            original_request=original_request,
        )

    @server.tool(
        name="get_project_state",
        title="Get Project State",
        description=(
            "Return structured project state, compiled design constraints, decisions, QA, "
            "artifacts, slicer_available flag, and server staleness status."
        ),
    )
    def tool_get_project_state(
        project_id: Annotated[str, Field(description="Project directory ID (YYYY-MM-DD-slug).")],
        ledger_limit: Annotated[
            int, Field(description="Max recent ledger entries to include (0-100).")
        ] = 25,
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
        project_id: Annotated[str, Field(description="Project directory ID (YYYY-MM-DD-slug).")],
        title: Annotated[str, Field(description="Short decision headline.")],
        rationale: Annotated[str, Field(description="Why this option was chosen.")],
        category: Annotated[
            DecisionCategoryLiteral,
            Field(
                description=(
                    "Decision category (e.g. geometry, tolerance, dfam, material, safety)."
                )
            ),
        ] = "dfam",
        decision_id: Annotated[
            str | None, Field(description="Optional explicit ID (defaults to D-NNN).")
        ] = None,
        iteration: Annotated[
            str | None, Field(description="Optional vNNN tag (defaults to active_version).")
        ] = None,
        alternatives: Annotated[
            list[str] | None, Field(description="Rejected alternatives considered.")
        ] = None,
        supersedes: Annotated[
            str | None, Field(description="Optional prior decision ID superseded by this card.")
        ] = None,
        focus: Annotated[
            CameraFocusTarget | None,
            Field(description="Optional 3D Studio camera target & overlay preset for [Focus]."),
        ] = None,
        metrics: Annotated[
            dict[str, Any] | None, Field(description="Optional numeric key/value metrics.")
        ] = None,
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
            author="agent",
            actor="mcp",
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
        project_id: Annotated[
            str | None, Field(description="Optional project ID; defaults to most recent project.")
        ] = None,
        iteration: Annotated[
            str | None, Field(description="Optional vNNN tag; defaults to project active_version.")
        ] = None,
    ) -> types.CallToolResult:
        return handle_open_studio(server, project_id=project_id, iteration=iteration)


__all__ = [
    "DecisionCategoryLiteral",
    "TierLiteral",
    "TrackLiteral",
    "handle_create_project",
    "handle_get_project_state",
    "handle_list_projects",
    "handle_log_decision",
    "handle_open_studio",
    "register_project_tools",
]
