"""Unified command-line interface for 3d-harness (``uv run harness ...``).

Provides stage-only / read-only project, memory, lock-guard, printer onboarding,
standalone Touch-ID 3D Studio, and live watchdog monitor commands:
- ``harness project create|list|status|next-iteration|lock`` (strictly NO ``--force-unlock``!)
- ``harness memory compile|search|retro``
- ``harness check-lock <path>`` (exit code ``0`` if writable, ``2`` if LOCKED or corrupt)
- ``harness print watch`` (strictly monitor/watchdog-only; ZERO start/resume/stop/skip flags!)
- ``harness printer setup|status|forget|smoke-test|execute`` (Keychain, probes & Touch-ID execute)
- ``harness studio serve`` (loopback 127.0.0.1 Touch-ID standalone 3D Studio server)
- ``harness library search|show|list`` (bilingual EN+RU FTS5 CAD component catalog)
- ``harness calibrate pa|flow1|flow2|record`` (stage-only P2S PA & Flow calibration CLI)
- ``harness adapters sync [--check]`` (canonical ``.agents/`` mirror sync & parity check)
- ``harness production`` (local material costs, stock and per-attempt reconciliation)
- ``harness breaker status|approve`` (operator decisions for interrupted repairs)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from harness.adapter_sync import sync_adapters
from harness.breaker_cli import handle_breaker_cli, register_breaker_cli
from harness.cli_calibrate import handle_calibrate_command, register_calibrate_subparsers
from harness.cli_library import handle_library_command, register_library_subparsers
from harness.cli_printer import (
    handle_printer_command,
    handle_studio_command,
    register_printer_and_studio_subparsers,
)
from harness.cli_production import handle_production, register_production
from harness.config import PRINT_ID_RE, PrintFiles, ProjectFiles
from harness.contracts import CeremonyTier, MaterialId, StagedPrintTicket, TrackType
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

    # ------------------------------------------------------------------
    # harness print watch (strictly monitor/watchdog-only; NO start/resume/stop/skip!)
    # ------------------------------------------------------------------
    p_print = sub.add_parser(
        "print",
        help="Phase P5 live print watchdog monitor (strictly read/monitor/reversible-pause only).",
    )
    p_print_sub = p_print.add_subparsers(dest="print_cmd", required=True)

    p_watch = p_print_sub.add_parser(
        "watch",
        help="Run the deterministic P5 Live Print Watchdog (0 LLM tokens) and finalize telemetry.",
    )
    p_watch.add_argument(
        "--project",
        required=True,
        help="Project ID or path to project directory.",
    )
    p_watch.add_argument(
        "--print-id",
        default=None,
        help="Optional print ticket ID (e.g. p001); defaults to latest staged/started ticket.",
    )
    p_watch.add_argument(
        "--mock",
        action="store_true",
        help="Use offline MockP2SAdapter instead of live LAN printer adapter.",
    )
    p_watch.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Seconds to watch before finalizing (0 = evaluate current telemetry snapshot & exit).",
    )
    p_watch.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    # ------------------------------------------------------------------
    # harness printer ... & harness studio serve
    # ------------------------------------------------------------------
    register_printer_and_studio_subparsers(sub)

    # ------------------------------------------------------------------
    # harness library search|show|list
    # ------------------------------------------------------------------
    register_library_subparsers(sub)

    # ------------------------------------------------------------------
    # harness calibrate pa|flow1|flow2|record (strictly stage-only)
    # ------------------------------------------------------------------
    register_calibrate_subparsers(sub)
    register_production(sub)
    register_breaker_cli(sub.add_parser("breaker", help="Review and approve a stopped repair."))

    # ------------------------------------------------------------------
    # harness adapters sync [--check]
    # ------------------------------------------------------------------
    p_adapters = sub.add_parser(
        "adapters",
        help="Synchronize canonical .agents/ and .mcp.json across Antigravity, Claude, and Codex.",
    )
    p_adapters_sub = p_adapters.add_subparsers(dest="adapters_cmd", required=True)
    p_adapters_sync = p_adapters_sub.add_parser(
        "sync",
        help="Generate or verify byte-exact parity for plugin/, .claude/, .codex/, and CLAUDE.md.",
    )
    p_adapters_sync.add_argument(
        "--check",
        action="store_true",
        help="Verify byte-exact parity without writing files (exits non-zero on drift).",
    )
    p_adapters_sync.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )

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
        if args.command == "print":
            return _handle_print(args, repo_root)
        if args.command == "printer":
            return handle_printer_command(args, repo_root)
        if args.command == "studio":
            return handle_studio_command(args, repo_root)
        if args.command == "library":
            return handle_library_command(args, repo_root)
        if args.command == "calibrate":
            return handle_calibrate_command(args, repo_root)
        if args.command == "production":
            return handle_production(args, repo_root)
        if args.command == "breaker":
            return handle_breaker_cli(args, repo_root)
        if args.command == "adapters":
            return _handle_adapters(args, repo_root)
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
        unavailable: list[str] = []
        summaries = list_projects(repo_root=repo_root, unavailable=unavailable)
        if unavailable:
            print(f"Unavailable project records: {', '.join(unavailable)}", file=sys.stderr)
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


def _resolve_print_ticket(proj_dir: Path, print_id: str | None) -> StagedPrintTicket:
    prints_dir = proj_dir / ProjectFiles.PRINTS_DIR
    if print_id is not None and print_id.strip():
        clean_pid = print_id.strip()
        if not PRINT_ID_RE.fullmatch(clean_pid):
            raise ValueError(f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001)")
        staged_path = prints_dir / clean_pid / PrintFiles.STAGED_JSON
        if not staged_path.is_file():
            raise FileNotFoundError(f"Staged print ticket not found: {staged_path}")
        return StagedPrintTicket.model_validate_json(staged_path.read_text(encoding="utf-8"))

    if not prints_dir.is_dir():
        raise FileNotFoundError(f"No prints directory found in project {proj_dir.name}")
    tickets: list[StagedPrintTicket] = []
    for pdir in sorted(prints_dir.iterdir()):
        staged_path = pdir / PrintFiles.STAGED_JSON
        if pdir.is_dir() and staged_path.is_file():
            with contextlib.suppress(OSError, ValueError):
                tickets.append(
                    StagedPrintTicket.model_validate_json(staged_path.read_text(encoding="utf-8"))
                )
    if not tickets:
        raise FileNotFoundError(f"No staged print tickets found in project {proj_dir.name}")
    started = [t for t in tickets if t.status == "started"]
    pool = started if started else tickets
    pool.sort(key=lambda t: (t.created_at, t.ticket_id), reverse=True)
    return pool[0]


def _handle_print(args: argparse.Namespace, repo_root: Path | None) -> int:
    if args.print_cmd != "watch":
        return 1

    duration_s = float(args.duration)
    if duration_s < 0.0:
        raise ValueError(f"--duration must be >= 0, got {duration_s}")

    proj_dir = resolve_project_dir(args.project, repo_root=repo_root)
    ticket = _resolve_print_ticket(proj_dir, args.print_id)

    # Lazy imports preserve fast CLI startup for project/memory/check-lock
    from harness.printer.edge_cv import create_edge_defect_detector
    from harness.printer.mock_adapter import MockP2SAdapter
    from harness.printer.watchdog import PrintWatchdog

    if args.mock:
        adapter: Any = MockP2SAdapter()
    else:
        from harness.mcp.runtime import build_default_adapter

        adapter = build_default_adapter()

    watchdog = PrintWatchdog(
        adapter,
        proj_dir,
        ticket,
        detector=create_edge_defect_detector(),
    )
    telemetry_log: Any | None = None
    try:
        watchdog.start(evaluate_initial=True)
        if duration_s > 0.0 and watchdog.active:
            deadline = time.monotonic() + duration_s
            try:
                while watchdog.active and time.monotonic() < deadline:
                    time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
            except KeyboardInterrupt:
                pass
        telemetry_log = watchdog.stop()
        status = watchdog.get_status(live_telemetry=adapter.get_telemetry())
    finally:
        if telemetry_log is None:
            with contextlib.suppress(Exception):
                watchdog.stop()
        with contextlib.suppress(Exception):
            adapter.disconnect()

    payload = {
        "project_id": proj_dir.name,
        "print_id": ticket.ticket_id,
        "print_monitor": status.model_dump(mode="json"),
        "telemetry_log": telemetry_log.model_dump(mode="json"),
    }
    text = (
        f"Watchdog finished [{proj_dir.name}/{ticket.ticket_id}]: "
        f"health={status.health.value} state={telemetry_log.final_printer_state.value} "
        f"max_layer={telemetry_log.max_layer_reached} auto_pauses={telemetry_log.auto_pause_count} "
        f"snapshots={len(telemetry_log.snapshot_rel_paths)}"
    )
    _emit(payload, as_json=args.as_json, text=text)
    return 0


def _handle_adapters(args: argparse.Namespace, repo_root: Path | None) -> int:
    if args.adapters_cmd != "sync":
        return 1

    report = sync_adapters(repo_root=repo_root, check=bool(args.check))
    payload = {
        "ok": report.ok,
        "check": bool(args.check),
        "written": list(report.written),
        "removed": list(report.removed),
        "drifted": list(report.drifted),
        "errors": list(report.errors),
    }

    if report.errors:
        if args.as_json:
            _emit(payload, as_json=True, text="")
        else:
            for err in report.errors:
                print(f"error: {err}", file=sys.stderr)
        return 1

    if args.check:
        if report.ok:
            _emit(
                payload,
                as_json=args.as_json,
                text="harness adapters sync --check: OK (all adapters in byte-exact parity)",
            )
            return 0
        if args.as_json:
            _emit(payload, as_json=True, text="")
        else:
            print(
                f"harness adapters sync --check: DRIFT ({len(report.drifted)} path(s))",
                file=sys.stderr,
            )
            for rel in report.drifted:
                print(f"  - {rel}", file=sys.stderr)
        return 1

    if not report.written and not report.removed:
        text = "harness adapters sync: already up to date"
    else:
        lines = [f"  [write]  {rel}" for rel in report.written]
        lines.extend(f"  [remove] {rel}" for rel in report.removed)
        lines.append(
            f"harness adapters sync: synced ({len(report.written)} written, "
            f"{len(report.removed)} removed)"
        )
        text = "\n".join(lines)
    _emit(payload, as_json=args.as_json, text=text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
