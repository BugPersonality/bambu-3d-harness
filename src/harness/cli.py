"""Unified command-line interface for 3d-harness (``uv run harness ...``).

Provides stage-only / read-only project, memory, and lock-guard commands:
- ``harness project create|list|status|next-iteration|lock`` (strictly NO ``--force-unlock``!)
- ``harness memory compile|search|retro``
- ``harness check-lock <path>`` (exit code ``0`` if writable, ``2`` if LOCKED or corrupt)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from harness.contracts import CeremonyTier, MaterialId, TrackType
from harness.guards.lock_guard import check_path_lock
from harness.memory.design_compile import (
    DesignCompileError,
    compile_design_log,
    verify_design_active_sync,
)
from harness.memory.fts_search import search_memory
from harness.memory.retro_harvest import harvest_retro
from harness.project import (
    ProjectError,
    create_project,
    get_project_snapshot,
    list_projects,
    lock_iteration,
    next_iteration,
    resolve_project_dir,
)


def _emit(payload: Any, *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        print(text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness",
        description="3d-harness CLI — project ledger, 5-layer memory, and lock guard.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional override for repository root directory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------
    # harness project ...
    # ------------------------------------------------------------------
    p_proj = sub.add_parser("project", help="Manage durable project ledgers under projects/.")
    p_proj_sub = p_proj.add_subparsers(dest="project_cmd", required=True)

    p_create = p_proj_sub.add_parser("create", help="Create a new project directory.")
    p_create.add_argument("slug", help="URL-safe project slug (e.g. desk-cable-clip).")
    p_create.add_argument("--goal", required=True, help="Plain-language project goal.")
    p_create.add_argument(
        "--track",
        default=TrackType.PARAMETRIC_CAD.value,
        choices=[t.value for t in TrackType],
        help="3D modeling track.",
    )
    p_create.add_argument(
        "--tier",
        default=CeremonyTier.T1_EXPRESS.value,
        choices=[t.value for t in CeremonyTier],
        help="Workflow ceremony tier.",
    )
    p_create.add_argument("--title", default=None, help="Optional human-readable title.")
    p_create.add_argument(
        "--date", dest="date_str", default=None, help="Override YYYY-MM-DD prefix."
    )
    p_create.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_list = p_proj_sub.add_parser("list", help="List all projects in projects/.")
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_status = p_proj_sub.add_parser("status", help="Show project status snapshot.")
    p_status.add_argument("project", help="Project ID or path to project directory.")
    p_status.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_next = p_proj_sub.add_parser(
        "next-iteration", help="Allocate the next immutable iterations/vNNN/ folder."
    )
    p_next.add_argument("project", help="Project ID or path to project directory.")
    p_next.add_argument("--summary", default="", help="Short note describing this iteration.")
    p_next.add_argument(
        "--material",
        default=MaterialId.PLA_BASIC.value,
        help="Material identifier (default: pla_basic).",
    )
    p_next.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # NOTE: Strictly NO --force-unlock flag anywhere!
    p_lock = p_proj_sub.add_parser(
        "lock", help="Permanently mark an iteration LOCKED in state.json (no unlock flag)."
    )
    p_lock.add_argument("project", help="Project ID or path to project directory.")
    p_lock.add_argument("version", help="Iteration version tag (e.g. v001).")
    p_lock.add_argument("--reason", default="", help="Reason for locking this iteration.")
    p_lock.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # ------------------------------------------------------------------
    # harness memory ...
    # ------------------------------------------------------------------
    p_mem = sub.add_parser("memory", help="Compile, search, and harvest 5-layer memory.")
    p_mem_sub = p_mem.add_subparsers(dest="memory_cmd", required=True)

    p_compile = p_mem_sub.add_parser(
        "compile", help="Deterministically compile design-log.md -> design-active.md (0 tokens)."
    )
    p_compile.add_argument("project", help="Project ID or path to project directory.")
    p_compile.add_argument(
        "--verify",
        action="store_true",
        help="Verify design-active.md source_hash sync without rewriting.",
    )
    p_compile.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_search = p_mem_sub.add_parser(
        "search", help="BM25 SQLite FTS5 search across workshop and project memory."
    )
    p_search.add_argument("query", help="Search query text.")
    p_search.add_argument("--limit", type=int, default=10, help="Maximum hits to return.")
    p_search.add_argument(
        "--source",
        action="append",
        choices=["workshop", "brief", "design_active", "decision"],
        default=None,
        help="Filter by memory source type (repeatable).",
    )
    p_search.add_argument("--project", default=None, help="Filter hits to one project ID.")
    p_search.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_retro = p_mem_sub.add_parser(
        "retro", help="Harvest P6 Physical Retro proposals from ledger, reviews, and postmortems."
    )
    p_retro.add_argument("project", help="Project ID or path to project directory.")
    p_retro.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # ------------------------------------------------------------------
    # harness check-lock <path>
    # ------------------------------------------------------------------
    p_check = sub.add_parser(
        "check-lock",
        help="Check whether <path> is inside a LOCKED iteration (exit 0=allowed, 2=denied).",
    )
    p_check.add_argument("path", help="Target path to inspect.")
    p_check.add_argument(
        "--project",
        type=Path,
        default=None,
        help="Optional explicit project directory.",
    )
    p_check.add_argument(
        "--for-delete",
        action="store_true",
        help="Also deny deleting parent directories that contain a LOCKED item.",
    )
    p_check.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an integer process exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    repo_root: Path | None = args.repo_root.resolve() if args.repo_root is not None else None

    try:
        if args.command == "project":
            return _handle_project(args, repo_root)
        if args.command == "memory":
            return _handle_memory(args, repo_root)
        if args.command == "check-lock":
            return _handle_check_lock(args)
    except (
        FileNotFoundError,
        FileExistsError,
        ProjectError,
        DesignCompileError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


def _handle_project(args: argparse.Namespace, repo_root: Path | None) -> int:
    if args.project_cmd == "create":
        proj_dir = create_project(
            slug=args.slug,
            goal=args.goal,
            track=args.track,
            tier=args.tier,
            title=args.title,
            date_str=args.date_str,
            repo_root=repo_root,
        )
        snapshot = get_project_snapshot(proj_dir)
        payload = {"project_dir": str(proj_dir), "state": snapshot.state.model_dump(mode="json")}
        _emit(
            payload,
            as_json=args.as_json,
            text=f"Created project {snapshot.state.project_id} at {proj_dir}",
        )
        return 0

    if args.project_cmd == "list":
        summaries = list_projects(repo_root=repo_root)
        list_payload = [item.model_dump(mode="json") for item in summaries]
        if not summaries:
            text = "No projects found."
        else:
            lines = [
                f"{item.project_id}  phase={item.phase.value}  "
                f"active={item.active_version or '-'}  iters={item.iteration_count}  "
                f"locked={item.locked_count}"
                for item in summaries
            ]
            text = "\n".join(lines)
        _emit(list_payload, as_json=args.as_json, text=text)
        return 0

    if args.project_cmd == "status":
        proj_dir = resolve_project_dir(args.project, repo_root=repo_root)
        snapshot = get_project_snapshot(proj_dir)
        st = snapshot.state
        text = (
            f"Project: {st.project_id} ({st.title})\n"
            f"Track/Tier: {st.track.value} / {st.tier.value}\n"
            f"Phase: {st.phase.value} | Active: {st.active_version or '-'}\n"
            f"Iterations: {len(st.iterations)} | Locked: {len(st.locked)} | "
            f"Decisions: {len(snapshot.decisions)} | Design sync: {snapshot.design_active_in_sync}"
        )
        _emit(snapshot.model_dump(mode="json"), as_json=args.as_json, text=text)
        return 0

    if args.project_cmd == "next-iteration":
        proj_dir = resolve_project_dir(args.project, repo_root=repo_root)
        iter_dir = next_iteration(
            proj_dir,
            summary=args.summary,
            material=args.material,
            repo_root=repo_root,
        )
        iter_payload = {"version": iter_dir.name, "iteration_dir": str(iter_dir)}
        _emit(
            iter_payload,
            as_json=args.as_json,
            text=f"Created iteration {iter_dir.name} at {iter_dir}",
        )
        return 0

    if args.project_cmd == "lock":
        proj_dir = resolve_project_dir(args.project, repo_root=repo_root)
        lock_item = lock_iteration(proj_dir, args.version, reason=args.reason)
        _emit(
            lock_item.model_dump(mode="json"),
            as_json=args.as_json,
            text=f"Locked {lock_item.rel_path} in {proj_dir.name}",
        )
        return 0

    return 1


def _handle_memory(args: argparse.Namespace, repo_root: Path | None) -> int:
    if args.memory_cmd == "compile":
        proj_dir = resolve_project_dir(args.project, repo_root=repo_root)
        if args.verify:
            synced, reason = verify_design_active_sync(proj_dir)
            payload = {"in_sync": synced, "reason": reason, "project_dir": str(proj_dir)}
            _emit(
                payload,
                as_json=args.as_json,
                text=f"{'OK' if synced else 'STALE'}: {reason}",
            )
            return 0 if synced else 2

        result = compile_design_log(proj_dir, write=True, update_state=True)
        _emit(
            result.model_dump(mode="json"),
            as_json=args.as_json,
            text=(
                f"Compiled design-active.md ({len(result.active_entries)} active, "
                f"{len(result.superseded_ids)} superseded, sha256:{result.source_hash[:12]}...)"
            ),
        )
        return 0

    if args.memory_cmd == "search":
        hits = search_memory(
            args.query,
            repo_root=repo_root,
            limit=args.limit,
            source_types=args.source,
            project_id=args.project,
        )
        search_payload = [h.model_dump(mode="json") for h in hits]
        if not hits:
            text = f"No memory hits for query {args.query!r}."
        else:
            lines = [
                f"[{h.source_type}] {h.title} ({h.project_id or 'workshop'}) "
                f"score={h.bm25_score:.3f}\n  {h.snippet}"
                for h in hits
            ]
            text = "\n".join(lines)
        _emit(search_payload, as_json=args.as_json, text=text)
        return 0

    if args.memory_cmd == "retro":
        proj_dir = resolve_project_dir(args.project, repo_root=repo_root)
        packet = harvest_retro(proj_dir, repo_root=repo_root)
        _emit(
            packet.model_dump(mode="json"),
            as_json=args.as_json,
            text=packet.summary_markdown,
        )
        return 0

    return 1


def _handle_check_lock(args: argparse.Namespace) -> int:
    result = check_path_lock(
        args.path,
        project_dir=args.project,
        for_delete=args.for_delete,
    )
    _emit(
        result.model_dump(mode="json"),
        as_json=args.as_json,
        text=f"{'ALLOWED' if result.allowed else 'DENIED'}: {result.reason}",
    )
    return 0 if result.allowed else 2


if __name__ == "__main__":
    raise SystemExit(main())
