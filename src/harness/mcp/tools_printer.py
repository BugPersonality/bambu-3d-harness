"""Printer staging, telemetry, pause, and human-only physical actuation MCP handlers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

from mcp import types
from pydantic import ValidationError

from harness.asset_server import AssetSecurityError
from harness.cad_lib.profiles import load_calibration_profile
from harness.config import (
    PRINT_ID_RE,
    STAGED_AMS_DRY_FILENAME,
    PrintFiles,
    ProjectFiles,
    get_cache_dir,
)
from harness.contracts import (
    LedgerEntry,
    PrintChecklistAck,
    ProjectPhase,
    ProjectState,
    StagedAmsDryTicket,
    StagedPrintTicket,
    utc_now,
)
from harness.guards.print_guard import (
    PrintGuardError,
)
from harness.guards.print_guard import stage_ams_dry as guard_stage_ams_dry
from harness.guards.print_guard import stage_print_job as guard_stage_print_job
from harness.io_atomic import atomic_write_text, flock_directory, sha256_file
from harness.mcp.runtime import (
    APP_ONLY_META,
    HarnessFastMCP,
    error_result,
    staged_ams_dry_matches,
    tool_result,
)
from harness.project import ProjectError, append_ledger, load_project_state, update_project_state
from harness.studio_state import resolve_strict_project_dir


def _fmt_num(val: Any) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return f"{val:g}"
    return str(val)


def normalize_checklist_ack(raw: dict[str, Any]) -> tuple[PrintChecklistAck | None, list[str]]:
    """Normalize both canonical ``PrintChecklistAck`` and brief #22 aliases strictly fail-closed."""
    if not isinstance(raw, dict):
        return None, ["checklist_ack must be an object of boolean confirmations"]

    errors: list[str] = []
    if "confirmed_by_human" in raw and raw["confirmed_by_human"] is not True:
        errors.append("checklist_ack.confirmed_by_human must be True when provided")

    def _pick_bool(canonical_key: str, alias_key: str | None = None) -> bool:
        if canonical_key in raw:
            val = raw[canonical_key]
            if not isinstance(val, bool):
                errors.append(f"checklist_ack.{canonical_key} must be a boolean")
                return False
            return val is True
        if alias_key is not None and alias_key in raw:
            val = raw[alias_key]
            if not isinstance(val, bool):
                errors.append(f"checklist_ack.{alias_key} must be a boolean")
                return False
            return val is True
        return False

    ack = PrintChecklistAck(
        bed_clear_confirmed=_pick_bool("bed_clear_confirmed"),
        plate_clean_and_correct=_pick_bool("plate_clean_and_correct", "plate_verified"),
        material_and_ventilation_ok=_pick_bool(
            "material_and_ventilation_ok", "ventilation_noted"
        ),
        nozzle_and_preview_verified=_pick_bool(
            "nozzle_and_preview_verified", "nozzle_verified"
        ),
    )
    if errors:
        return None, errors
    return ack, []


def _record_blocked_print(
    proj_dir: Path,
    ticket: StagedPrintTicket,
    *,
    summary: str,
    message_prefix: str,
    reasons: list[str],
    warnings: list[str] | None = None,
) -> types.CallToolResult:
    """Append a ``print_blocked`` ledger record and return a fail-closed blocked result."""
    warn_list = list(warnings) if warnings else []
    details: dict[str, Any] = {"reasons": reasons}
    if warnings is not None:
        details["warnings"] = warn_list
    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="print_blocked",
            project_id=proj_dir.name,
            actor="user",
            iteration=ticket.iteration,
            ticket_id=ticket.ticket_id,
            status="blocked",
            artifact_sha256=ticket.plate_sha256,
            summary=summary,
            details=details,
        ),
    )
    return tool_result(
        f"{message_prefix}: " + "; ".join(reasons),
        {
            "ok": False,
            "allowed": False,
            "started": False,
            "ticket_id": ticket.ticket_id,
            "reasons": reasons,
            "warnings": warn_list,
        },
        is_error=True,
        enforce_model_cap=False,
    )


def _persist_staged_dry_status(
    server: HarnessFastMCP,
    proj_dir: Path | None,
    new_status: Literal["started", "blocked"],
    *,
    pla_confirmed: bool,
    ams_id: int,
    temp_c: float,
    duration_h: float,
) -> None:
    """Update matching staged AMS dry ticket in memory and on disk atomically per project."""
    target_project_id = proj_dir.name if proj_dir is not None else None
    if proj_dir is None:
        server.update_staged_ams_dry_status(
            new_status,
            human_pla_removed_confirmed=pla_confirmed,
            project_id=None,
            ams_id=ams_id,
            temp_c=temp_c,
            duration_h=duration_h,
        )
        return

    staged_dry_path = proj_dir / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME
    with flock_directory(proj_dir):
        if staged_dry_path.is_file():
            try:
                existing = StagedAmsDryTicket.model_validate_json(
                    staged_dry_path.read_text(encoding="utf-8")
                )
                if (
                    existing.project_id in {None, target_project_id}
                    and staged_ams_dry_matches(
                        existing,
                        ams_id=ams_id,
                        temp_c=temp_c,
                        duration_h=duration_h,
                    )
                ):
                    updated = existing.model_copy(
                        update={
                            "status": new_status,
                            "human_pla_removed_confirmed": pla_confirmed,
                        }
                    )
                    atomic_write_text(staged_dry_path, updated.model_dump_json(indent=2) + "\n")
            except (OSError, ValidationError, ValueError):
                pass
        server.update_staged_ams_dry_status(
            new_status,
            human_pla_removed_confirmed=pla_confirmed,
            project_id=target_project_id,
            ams_id=ams_id,
            temp_c=temp_c,
            duration_h=duration_h,
        )


def _record_blocked_ams_dry(
    server: HarnessFastMCP,
    proj_dir: Path | None,
    *,
    pla_confirmed: bool,
    ams_id: int,
    temp_c: float,
    duration_h: float,
    summary: str,
    message_prefix: str,
    reasons: list[str],
    warnings: list[str],
) -> types.CallToolResult:
    """Update matching staged dry status to blocked, log ledger event, and return blocked result."""
    _persist_staged_dry_status(
        server,
        proj_dir,
        "blocked",
        pla_confirmed=pla_confirmed,
        ams_id=ams_id,
        temp_c=temp_c,
        duration_h=duration_h,
    )
    if proj_dir is not None:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="ams_dry_blocked",
                project_id=proj_dir.name,
                actor="user",
                status="blocked",
                summary=summary,
                details={"reasons": reasons, "warnings": warnings},
            ),
        )
    return tool_result(
        f"{message_prefix}: " + "; ".join(reasons),
        {
            "ok": False,
            "allowed": False,
            "started": False,
            "reasons": reasons,
            "warnings": warnings,
        },
        is_error=True,
        enforce_model_cap=False,
    )


def handle_stage_print_job(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str,
    material_info: dict[str, Any] | None = None,
    require_tier3_pass: bool = True,
) -> types.CallToolResult:
    """Verify Tier 1/2/3 proofs and stage ``prints/pNNN/staged.json`` (no actuation)."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    try:
        ticket = guard_stage_print_job(
            proj_dir,
            iteration,
            material_info=material_info,
            require_tier3_pass=require_tier3_pass,
            actor="mcp",
            repo_root=server.repo_root,
        )
    except PrintGuardError as exc:
        return error_result(
            str(exc),
            error_code="print_staging_blocked",
            details={"staged": False, "reasons": exc.reasons},
        )
    except (ProjectError, ValueError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="print_staging_error")

    phase_changed_from: ProjectPhase | None = None

    def _advance_to_preflight(st: ProjectState) -> ProjectState:
        nonlocal phase_changed_from
        if st.phase in {
            ProjectPhase.PREFLIGHT,
            ProjectPhase.PRINT,
            ProjectPhase.RETRO,
            ProjectPhase.DONE,
        }:
            phase_changed_from = None
            return st
        phase_changed_from = st.phase
        return st.model_copy(update={"phase": ProjectPhase.PREFLIGHT})

    updated_state = update_project_state(proj_dir, _advance_to_preflight)
    if phase_changed_from is not None:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="phase_changed",
                project_id=updated_state.project_id,
                actor="mcp",
                iteration=updated_state.active_version,
                status="ok",
                summary=f"Staged print ticket {ticket.ticket_id} for {iteration}",
                details={
                    "from": phase_changed_from.value,
                    "to": ProjectPhase.PREFLIGHT.value,
                },
            ),
        )

    return tool_result(
        f"Staged print ticket {ticket.ticket_id} for {proj_dir.name}/{iteration} "
        f"(plate SHA-256: {ticket.plate_sha256[:12]}...). "
        "Open 3D Studio Pre-Flight to confirm & start.",
        {"ok": True, "staged": True, "ticket": ticket.model_dump(mode="json")},
    )


def handle_stage_ams_dry(
    server: HarnessFastMCP,
    target_material: str,
    temp_c: float,
    duration_h: float,
    ams_id: int = 0,
    project_id: str | None = None,
    rotate_tray: bool = False,
    has_external_24v_adapter: bool = False,
) -> types.CallToolResult:
    """Create a validated ``StagedAmsDryTicket`` for human confirmation in 3D Studio."""
    proj_dir: Path | None = None
    resolved_pid: str | None = None
    if project_id is not None and project_id.strip():
        try:
            proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
            resolved_pid = proj_dir.name
        except (AssetSecurityError, FileNotFoundError) as exc:
            return error_result(str(exc), error_code="project_not_found")

    try:
        ticket = guard_stage_ams_dry(
            target_material=target_material,
            temp_c=temp_c,
            duration_h=duration_h,
            ams_id=ams_id,
            project_id=resolved_pid,
            rotate_tray=rotate_tray,
            has_external_24v_adapter=has_external_24v_adapter,
            repo_root=server.repo_root,
        )
    except (ValidationError, ValueError, OverflowError) as exc:
        return error_result(str(exc), error_code="invalid_ams_dry_ticket")

    if proj_dir is not None:
        prints_dir = proj_dir / ProjectFiles.PRINTS_DIR
        prints_dir.mkdir(parents=True, exist_ok=True)
        with flock_directory(proj_dir):
            atomic_write_text(
                prints_dir / STAGED_AMS_DRY_FILENAME,
                ticket.model_dump_json(indent=2) + "\n",
            )
            server.set_staged_ams_dry(ticket)
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="ams_dry_staged",
                project_id=proj_dir.name,
                actor="mcp",
                ticket_id=ticket.ticket_id,
                status="ok",
                summary=(
                    f"Staged AMS 2 Pro dry {_fmt_num(temp_c)} C / "
                    f"{_fmt_num(duration_h)} h ({target_material})"
                ),
                details={
                    "ams_id": ams_id,
                    "temp_c": temp_c,
                    "duration_h": duration_h,
                    "requires_pla_removal": ticket.requires_pla_removal,
                },
            ),
        )
    else:
        server.set_staged_ams_dry(ticket)

    return tool_result(
        f"Staged AMS 2 Pro drying ticket {ticket.ticket_id} "
        f"({_fmt_num(temp_c)} C / {_fmt_num(duration_h)} h). "
        "Human confirmation in 3D Studio is required to start drying.",
        {"ok": True, "staged": True, "ticket": ticket.model_dump(mode="json")},
    )


def handle_get_printer_telemetry(
    server: HarnessFastMCP,
    project_id: str | None = None,
) -> types.CallToolResult:
    """Read current normalized Bambu Lab P2S + AMS 2 Pro telemetry snapshot."""
    snap = server.adapter.get_telemetry()
    text = (
        f"P2S [{snap.mode.value}] online={snap.online} state={snap.state.value} "
        f"nozzle={snap.nozzle_temp_c:.1f}C bed={snap.bed_temp_c:.1f}C "
        f"AMS_RH={snap.ams_humidity_pct}% trays={len(snap.ams_trays)}."
    )
    return tool_result(
        text,
        {
            "ok": True,
            "project_id": project_id,
            "telemetry": snap.model_dump(mode="json"),
        },
    )


def handle_pause_print(
    server: HarnessFastMCP,
    project_id: str | None = None,
) -> types.CallToolResult:
    """Pause the currently running Bambu P2S print job."""
    proj_dir: Path | None = None
    if project_id is not None and project_id.strip():
        try:
            proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError):
            proj_dir = None

    try:
        paused = server.adapter.pause_print()
        snap = server.adapter.get_telemetry()
    except (RuntimeError, OSError, OverflowError, ValueError) as exc:
        if proj_dir is not None:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="print_paused",
                    project_id=proj_dir.name,
                    actor="mcp",
                    status="fail",
                    summary="Printer adapter failed pausing print",
                    details={"error": str(exc)},
                ),
            )
        return error_result(
            f"Failed to pause print: {exc}",
            error_code="printer_adapter_error",
            details={"paused": False},
        )

    if proj_dir is not None:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_paused",
                project_id=proj_dir.name,
                actor="mcp",
                status="ok" if paused else "warn",
                summary=(
                    "Paused active print" if paused else "Pause requested (printer not running)"
                ),
                details={"printer_state": snap.state.value},
            ),
        )
    return tool_result(
        f"pause_print -> paused={paused}, printer state={snap.state.value}.",
        {
            "ok": True,
            "paused": paused,
            "state": snap.state.value,
            "telemetry": snap.model_dump(mode="json"),
        },
    )


def handle_app_start_print(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    checklist_ack: dict[str, Any],
) -> types.CallToolResult:
    """Human-only physical print execution gate (app-only)."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    clean_print_id = print_id.strip()
    if not PRINT_ID_RE.fullmatch(clean_print_id):
        return error_result(
            f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001).",
            error_code="invalid_print_id",
        )

    staged_path = proj_dir / ProjectFiles.PRINTS_DIR / clean_print_id / PrintFiles.STAGED_JSON
    blocked_args: dict[str, Any] | None = None
    adapter_error: tuple[StagedPrintTicket, str] | None = None
    old_phase: ProjectPhase | None = None

    with flock_directory(proj_dir):
        if not staged_path.is_file():
            return error_result(
                f"Staged print ticket not found: {clean_print_id}",
                error_code="ticket_not_found",
            )

        try:
            ticket = StagedPrintTicket.model_validate_json(
                staged_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, ValueError) as exc:
            return error_result(f"Corrupt staged print ticket: {exc}", error_code="corrupt_ticket")

        if ticket.project_id != proj_dir.name:
            return error_result(
                f"Ticket project_id mismatch ({ticket.project_id!r} != {proj_dir.name!r})",
                error_code="ticket_project_mismatch",
            )

        plate_path = (proj_dir / ticket.plate_rel_path).resolve()
        if not plate_path.is_relative_to(proj_dir.resolve()):
            return error_result(
                f"Staged plate path escapes project root: {ticket.plate_rel_path!r}",
                error_code="plate_path_escape",
            )

        ack, ack_errors = normalize_checklist_ack(checklist_ack)
        if ack is None or ack_errors:
            blocked_args = {
                "ticket": ticket,
                "summary": f"Blocked print {ticket.ticket_id}: invalid checklist_ack",
                "message_prefix": "Print blocked",
                "reasons": ack_errors,
                "warnings": None,
            }
        elif ticket.status != "staged":
            blocked_args = {
                "ticket": ticket,
                "summary": f"Blocked print {ticket.ticket_id}: status is {ticket.status!r}",
                "message_prefix": "Print blocked by safety gate",
                "reasons": [
                    f"Ticket {ticket.ticket_id} is in status {ticket.status!r}; "
                    "only 'staged' tickets may be executed"
                ],
                "warnings": None,
            }
        else:
            # Single verification + zero-TOCTOU upload & execution via PrinterAdapter.start_print
            try:
                gate = server.adapter.start_print(ticket, plate_path, ack, raise_on_block=False)
            except (RuntimeError, OSError, OverflowError, ValueError) as exc:
                adapter_error = (ticket, str(exc))
            else:
                if not gate.allowed:
                    blocked_args = {
                        "ticket": ticket,
                        "summary": f"Blocked physical print {ticket.ticket_id}",
                        "message_prefix": "Print blocked by safety gate",
                        "reasons": gate.reasons,
                        "warnings": gate.warnings,
                    }
                else:
                    started_ticket = ticket.model_copy(update={"status": "started"})
                    atomic_write_text(
                        staged_path, started_ticket.model_dump_json(indent=2) + "\n"
                    )
                    cur_state = load_project_state(proj_dir)
                    old_phase = cur_state.phase
                    if old_phase is not ProjectPhase.PRINT:
                        updated_state = cur_state.model_copy(
                            update={"phase": ProjectPhase.PRINT, "updated_at": utc_now()}
                        )
                        atomic_write_text(
                            proj_dir / ProjectFiles.STATE,
                            updated_state.model_dump_json(indent=2) + "\n",
                        )

    if blocked_args is not None:
        return _record_blocked_print(
            proj_dir,
            blocked_args["ticket"],
            summary=blocked_args["summary"],
            message_prefix=blocked_args["message_prefix"],
            reasons=blocked_args["reasons"],
            warnings=blocked_args["warnings"],
        )

    if adapter_error is not None:
        err_ticket, err_msg = adapter_error
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_failed",
                project_id=proj_dir.name,
                actor="user",
                iteration=err_ticket.iteration,
                ticket_id=err_ticket.ticket_id,
                status="fail",
                artifact_sha256=err_ticket.plate_sha256,
                summary=f"Printer adapter failed starting print {err_ticket.ticket_id}",
                details={"error": err_msg},
            ),
        )
        return error_result(
            f"Printer adapter failed starting print {err_ticket.ticket_id}: {err_msg}",
            error_code="printer_adapter_error",
            details={"allowed": False, "started": False, "ticket_id": err_ticket.ticket_id},
        )

    if old_phase is not None and old_phase is not ProjectPhase.PRINT:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="phase_changed",
                project_id=proj_dir.name,
                actor="user",
                iteration=started_ticket.iteration,
                status="ok",
                summary=f"Started physical print {started_ticket.ticket_id}",
                details={"from": old_phase.value, "to": ProjectPhase.PRINT.value},
            ),
        )
    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="print_started",
            project_id=proj_dir.name,
            actor="user",
            iteration=started_ticket.iteration,
            ticket_id=started_ticket.ticket_id,
            status="ok",
            artifact_sha256=started_ticket.plate_sha256,
            summary=f"Started print {started_ticket.ticket_id} ({started_ticket.iteration})",
            details={"warnings": gate.warnings},
        ),
    )
    return tool_result(
        f"Print {started_ticket.ticket_id} started on Bambu P2S (SHA-256 verified).",
        {
            "ok": True,
            "allowed": True,
            "started": True,
            "ticket_id": started_ticket.ticket_id,
            "reasons": [],
            "warnings": gate.warnings,
            "ticket": started_ticket.model_dump(mode="json"),
            "telemetry": server.adapter.get_telemetry().model_dump(mode="json"),
        },
        enforce_model_cap=False,
    )


def handle_app_start_ams_drying(
    server: HarnessFastMCP,
    temp_c: float,
    duration_h: float,
    human_pla_removed_confirmed: bool = False,
    has_external_24v_adapter: bool = False,
    rotate_tray: bool = False,
    ams_id: int = 0,
    project_id: str | None = None,
) -> types.CallToolResult:
    """Human-only AMS 2 Pro active drying command with >48 C PLA-melt & 24V interlocks."""
    if isinstance(ams_id, bool) or not isinstance(ams_id, int) or ams_id < 0:
        return error_result(
            f"Invalid ams_id {ams_id!r}; expected non-negative integer >= 0.",
            error_code="invalid_ams_id",
            details={"allowed": False, "started": False, "reasons": ["ams_id must be >= 0"]},
        )
    if not isinstance(rotate_tray, bool):
        return error_result(
            f"Invalid rotate_tray {rotate_tray!r}; expected boolean.",
            error_code="invalid_rotate_tray",
            details={
                "allowed": False,
                "started": False,
                "reasons": ["rotate_tray must be a boolean"],
            },
        )
    rotate_flag = rotate_tray is True

    proj_dir: Path | None = None
    if project_id is not None and project_id.strip():
        try:
            proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return error_result(str(exc), error_code="project_not_found")

    pla_confirmed = human_pla_removed_confirmed is True
    caller_24v = has_external_24v_adapter is True
    cal_profile = load_calibration_profile(repo_root=server.repo_root)

    try:
        gate = server.adapter.start_ams_drying(
            temp_c,
            duration_h,
            human_pla_removed_confirmed=pla_confirmed,
            has_external_24v_adapter=caller_24v,
            rotate_tray=rotate_flag,
            ams_id=ams_id,
            profile=cal_profile,
            raise_on_block=False,
        )
    except (RuntimeError, OSError, OverflowError, ValueError) as exc:
        if proj_dir is not None:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="ams_dry_blocked",
                    project_id=proj_dir.name,
                    actor="user",
                    status="fail",
                    summary=(
                        f"Printer adapter failed starting AMS dry "
                        f"{_fmt_num(temp_c)} C / {_fmt_num(duration_h)} h"
                    ),
                    details={"ams_id": ams_id, "error": str(exc)},
                ),
            )
        return error_result(
            f"Printer adapter failed starting AMS 2 Pro drying: {exc}",
            error_code="printer_adapter_error",
            details={"allowed": False, "started": False},
        )

    if not gate.allowed:
        return _record_blocked_ams_dry(
            server,
            proj_dir,
            pla_confirmed=pla_confirmed,
            ams_id=ams_id,
            temp_c=temp_c,
            duration_h=duration_h,
            summary=f"Blocked AMS 2 Pro dry {_fmt_num(temp_c)} C / {_fmt_num(duration_h)} h",
            message_prefix="AMS 2 Pro drying blocked",
            reasons=gate.reasons,
            warnings=gate.warnings,
        )

    _persist_staged_dry_status(
        server,
        proj_dir,
        "started",
        pla_confirmed=pla_confirmed,
        ams_id=ams_id,
        temp_c=temp_c,
        duration_h=duration_h,
    )
    if proj_dir is not None:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="ams_dry_started",
                project_id=proj_dir.name,
                actor="user",
                status="ok",
                summary=f"Started AMS 2 Pro dry {_fmt_num(temp_c)} C / {_fmt_num(duration_h)} h",
                details={
                    "ams_id": ams_id,
                    "temp_c": temp_c,
                    "duration_h": duration_h,
                    "rotate_tray": rotate_flag,
                    "warnings": gate.warnings,
                },
            ),
        )
    return tool_result(
        f"Started AMS 2 Pro drying cycle: {_fmt_num(temp_c)} C for {_fmt_num(duration_h)} h.",
        {
            "ok": True,
            "allowed": True,
            "started": True,
            "reasons": [],
            "warnings": gate.warnings,
            "telemetry": server.adapter.get_telemetry().model_dump(mode="json"),
        },
        enforce_model_cap=False,
    )


def handle_app_capture_bed_snapshot(
    server: HarnessFastMCP,
    project_id: str | None = None,
    print_id: str | None = None,
) -> types.CallToolResult:
    """Capture a single Bambu P2S bed camera snapshot for Pre-Flight verification."""
    proj_dir: Path | None = None
    rel_url: str | None = None
    if project_id is not None and project_id.strip():
        try:
            proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return error_result(str(exc), error_code="project_not_found")
        if print_id is not None and print_id.strip():
            clean_pid = print_id.strip()
            if not PRINT_ID_RE.fullmatch(clean_pid):
                return error_result(
                    f"Invalid print_id {print_id!r}", error_code="invalid_print_id"
                )
            out_path = proj_dir / ProjectFiles.PRINTS_DIR / clean_pid / "bed_snapshot.png"
            rel_url = (
                f"/projects/{proj_dir.name}/{ProjectFiles.PRINTS_DIR}/"
                f"{clean_pid}/bed_snapshot.png"
            )
        else:
            out_path = proj_dir / ProjectFiles.PRINTS_DIR / "bed_snapshot.png"
            rel_url = f"/projects/{proj_dir.name}/{ProjectFiles.PRINTS_DIR}/bed_snapshot.png"
    else:
        out_path = get_cache_dir(server.repo_root) / "bed_snapshot.png"

    try:
        saved_path = server.adapter.capture_bed_snapshot(out_path)
        digest = sha256_file(saved_path)
    except Exception as exc:
        return error_result(
            f"Failed to capture bed snapshot: {exc}",
            error_code="bed_snapshot_failed",
        )

    if proj_dir is not None:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="bed_snapshot_captured",
                project_id=proj_dir.name,
                actor="user",
                ticket_id=print_id,
                status="ok",
                artifact_sha256=digest,
                summary="Captured P2S bed camera snapshot",
                details={"rel_url": rel_url},
            ),
        )
    return tool_result(
        f"Captured bed snapshot ({saved_path.name}).",
        {
            "ok": True,
            "captured": True,
            "path": str(saved_path),
            "rel_url": rel_url,
            "snapshot_url": rel_url,
            "sha256": digest,
            "captured_at": utc_now().isoformat(),
        },
        enforce_model_cap=False,
    )


def register_printer_tools(server: HarnessFastMCP) -> None:
    """Register printer staging/read tools (model) and physical actuation tools (app-only)."""

    @server.tool(
        name="stage_print_job",
        title="Stage Print Job (No Physical Actuation)",
        description=(
            "Verify Tier 1/2/3 proofs and SHA-256 of plate.gcode.3mf, and stage "
            "prints/pNNN/staged.json for human confirmation in 3D Studio. Never starts printing."
        ),
    )
    def tool_stage_print_job(
        project_id: str,
        iteration: str,
        material_info: dict[str, Any] | None = None,
        require_tier3_pass: bool = True,
    ) -> types.CallToolResult:
        return handle_stage_print_job(
            server,
            project_id=project_id,
            iteration=iteration,
            material_info=material_info,
            require_tier3_pass=require_tier3_pass,
        )

    @server.tool(
        name="stage_ams_dry",
        title="Stage AMS 2 Pro Drying Cycle (No Physical Actuation)",
        description=(
            "Create a validated StagedAmsDryTicket for human confirmation in 3D Studio. "
            "Temperatures > 48 C enforce mandatory PLA/TPU removal flag. Never starts drying."
        ),
    )
    def tool_stage_ams_dry(
        target_material: str,
        temp_c: float,
        duration_h: float,
        ams_id: int = 0,
        project_id: str | None = None,
        rotate_tray: bool = False,
        has_external_24v_adapter: bool = False,
    ) -> types.CallToolResult:
        return handle_stage_ams_dry(
            server,
            target_material=target_material,
            temp_c=temp_c,
            duration_h=duration_h,
            ams_id=ams_id,
            project_id=project_id,
            rotate_tray=rotate_tray,
            has_external_24v_adapter=has_external_24v_adapter,
        )

    @server.tool(
        name="get_printer_telemetry",
        title="Get Bambu P2S Telemetry",
        description=(
            "Read current normalized Bambu Lab P2S + AMS 2 Pro telemetry snapshot (read-only)."
        ),
    )
    def tool_get_printer_telemetry(project_id: str | None = None) -> types.CallToolResult:
        return handle_get_printer_telemetry(server, project_id=project_id)

    @server.tool(
        name="pause_print",
        title="Pause Active Print",
        description=(
            "Pause the currently running Bambu P2S print job (safe reversible intervention)."
        ),
    )
    def tool_pause_print(project_id: str | None = None) -> types.CallToolResult:
        return handle_pause_print(server, project_id=project_id)

    @server.tool(
        name="app_start_print",
        title="Confirm & Start Physical Print (App-Only)",
        description=(
            "Human-only physical print execution gate. Re-verifies plate.gcode.3mf SHA-256, "
            "4-item checklist, printer IDLE state, nozzle, plate, and HMS before starting."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_start_print(
        project_id: str,
        print_id: str,
        checklist_ack: dict[str, Any],
    ) -> types.CallToolResult:
        return handle_app_start_print(
            server,
            project_id=project_id,
            print_id=print_id,
            checklist_ack=checklist_ack,
        )

    @server.tool(
        name="app_start_ams_drying",
        title="Start AMS 2 Pro Drying (App-Only)",
        description=(
            "Human-only AMS 2 Pro active drying command with hard >48 C PLA/TPU-melt "
            "and 24V power-budget hardware interlocks."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_start_ams_drying(
        temp_c: float,
        duration_h: float,
        human_pla_removed_confirmed: bool = False,
        has_external_24v_adapter: bool = False,
        rotate_tray: bool = False,
        ams_id: int = 0,
        project_id: str | None = None,
    ) -> types.CallToolResult:
        return handle_app_start_ams_drying(
            server,
            temp_c=temp_c,
            duration_h=duration_h,
            human_pla_removed_confirmed=human_pla_removed_confirmed,
            has_external_24v_adapter=has_external_24v_adapter,
            rotate_tray=rotate_tray,
            ams_id=ams_id,
            project_id=project_id,
        )

    @server.tool(
        name="app_capture_bed_snapshot",
        title="Capture Bed Camera Snapshot (App-Only)",
        description="Capture a single Bambu P2S bed camera snapshot for Pre-Flight verification.",
        meta=APP_ONLY_META,
    )
    def tool_app_capture_bed_snapshot(
        project_id: str | None = None,
        print_id: str | None = None,
    ) -> types.CallToolResult:
        return handle_app_capture_bed_snapshot(
            server,
            project_id=project_id,
            print_id=print_id,
        )


__all__ = [
    "handle_app_capture_bed_snapshot",
    "handle_app_start_ams_drying",
    "handle_app_start_print",
    "handle_get_printer_telemetry",
    "handle_pause_print",
    "handle_stage_ams_dry",
    "handle_stage_print_job",
    "normalize_checklist_ack",
    "register_printer_tools",
]
