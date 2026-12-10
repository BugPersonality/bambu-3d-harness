"""Printer staging, telemetry, pause, and human-only physical actuation MCP handlers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp import types
from pydantic import Field, ValidationError

from harness.asset_server import AssetSecurityError
from harness.cad_lib.profiles import load_calibration_profile
from harness.config import (
    PRINT_ID_RE,
    STAGED_AMS_DRY_FILENAME,
    VERSION_RE,
    IterationFiles,
    PrintFiles,
    ProjectFiles,
    get_cache_dir,
    get_projects_dir,
)
from harness.contracts import (
    CeremonyTier,
    CriticReviewRecord,
    LedgerEntry,
    PrintChecklistAck,
    PrinterRunState,
    PrintMonitorStatus,
    ProjectPhase,
    ProjectState,
    ReviewVerdict,
    StagedAmsDryTicket,
    StagedPrintTicket,
    WatchdogHealth,
    utc_now,
)
from harness.guards.print_guard import (
    PrintGuardError,
    Tier3ReviewWaiver,
    verify_app_pause_print,
    verify_pause_print,
    verify_resume_print,
    verify_skip_objects,
    verify_stop_print,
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
from harness.printer.watchdog import load_persisted_print_monitor_status
from harness.project import (
    ProjectError,
    append_ledger,
    get_iteration_dir,
    load_project_state,
    lock_iteration,
    update_project_state,
)
from harness.studio_state import (
    resolve_strict_project_dir,
    sanitize_bed_snapshot_url,
    sanitize_print_monitor_status,
)
from harness.validators.slicer_qa import extract_plate_objects_from_3mf

PauseEvidenceKind = Literal["visual", "hms_critical", "thermal"]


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
) -> types.CallToolResult:
    """Verify strict Tier 1/2/3 PASS proofs, auto-lock iteration, and stage ``staged.json``."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    try:
        ticket = guard_stage_print_job(
            proj_dir,
            iteration,
            material_info=material_info,
            require_tier3_pass=True,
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

    lock_item = lock_iteration(
        proj_dir,
        ticket.iteration,
        locked_by="mcp",
        reason=f"Auto-locked upon staging print ticket {ticket.ticket_id}",
        actor="mcp",
    )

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
        f"(plate SHA-256: {ticket.plate_sha256[:12]}..., iteration auto-locked). "
        "Open 3D Studio Pre-Flight to confirm & start.",
        {
            "ok": True,
            "staged": True,
            "iteration_locked": True,
            "lock": lock_item.model_dump(mode="json"),
            "ticket": ticket.model_dump(mode="json"),
        },
    )


def handle_app_waive_tier3_review(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str,
    reason: str,
    material_info: dict[str, Any] | None = None,
    print_id: str | None = None,
) -> types.CallToolResult:
    """Human-only ``T1_express`` Tier 3 critic review waiver (app-only; UI token / Touch ID)."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    clean_reason = reason.strip() if isinstance(reason, str) else ""
    if not clean_reason:
        return error_result(
            "Tier 3 waiver requires a non-empty human reason.",
            error_code="invalid_waiver_reason",
            details={"waived": False},
        )

    clean_iter = iteration.strip() if isinstance(iteration, str) else ""
    if not VERSION_RE.fullmatch(clean_iter):
        return error_result(
            f"Invalid iteration tag {iteration!r}; expected vNNN (e.g. v001).",
            error_code="invalid_iteration",
            details={"waived": False},
        )

    try:
        state = load_project_state(proj_dir)
    except (FileNotFoundError, ValidationError, ValueError, ProjectError) as exc:
        return error_result(str(exc), error_code="project_state_error", details={"waived": False})

    if state.tier is not CeremonyTier.T1_EXPRESS:
        msg = (
            f"Tier 3 waiver is strictly restricted to T1_express projects "
            f"(project {state.project_id!r} has tier={state.tier.value!r})."
        )
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_blocked",
                project_id=state.project_id,
                actor="user",
                iteration=clean_iter,
                status="blocked",
                summary=f"Blocked app_waive_tier3_review on {state.tier.value}",
                details={"reason": clean_reason, "tier": state.tier.value},
            ),
        )
        return error_result(
            msg,
            error_code="tier3_waiver_tier_forbidden",
            details={"waived": False},
        )

    iter_dir = get_iteration_dir(proj_dir, clean_iter)
    if not iter_dir.is_dir():
        return error_result(
            f"Iteration {clean_iter!r} does not exist in {state.project_id}.",
            error_code="iteration_not_found",
            details={"waived": False},
        )

    review_path = iter_dir / IterationFiles.REVIEW_JSON
    if review_path.is_file():
        try:
            review = CriticReviewRecord.model_validate_json(
                review_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, ValueError) as exc:
            return error_result(
                f"Corrupt {IterationFiles.REVIEW_JSON}: {exc}",
                error_code="corrupt_review",
                details={"waived": False},
            )
        if review.verdict is ReviewVerdict.FAIL:
            return error_result(
                "Tier 3 critic review verdict FAIL cannot be waived; "
                "resolve defects in a new iteration.",
                error_code="tier3_fail_unwaivable",
                details={"waived": False, "verdict": review.verdict.value},
            )

    staged_fresh = False
    if print_id is not None and print_id.strip():
        clean_pid = print_id.strip()
        if not PRINT_ID_RE.fullmatch(clean_pid):
            return error_result(
                f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001).",
                error_code="invalid_print_id",
                details={"waived": False},
            )
        staged_path = proj_dir / ProjectFiles.PRINTS_DIR / clean_pid / PrintFiles.STAGED_JSON
        if not staged_path.is_file():
            return error_result(
                f"Staged print ticket not found: {clean_pid}",
                error_code="ticket_not_found",
                details={"waived": False},
            )
        try:
            ticket = StagedPrintTicket.model_validate_json(
                staged_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, ValueError) as exc:
            return error_result(
                f"Corrupt staged print ticket: {exc}",
                error_code="corrupt_ticket",
                details={"waived": False},
            )
        if ticket.project_id != proj_dir.name or ticket.iteration != clean_iter:
            return error_result(
                f"Staged ticket {clean_pid} does not match {proj_dir.name}/{clean_iter}.",
                error_code="ticket_mismatch",
                details={"waived": False},
            )
        if ticket.status != "staged":
            return error_result(
                f"Ticket {clean_pid} is in status {ticket.status!r}; "
                "only 'staged' tickets can be waived.",
                error_code="ticket_not_staged",
                details={"waived": False},
            )
        if ticket.tier3_review_verdict is ReviewVerdict.FAIL:
            return error_result(
                "Ticket has Tier 3 critic review verdict FAIL; FAIL verdicts cannot be waived.",
                error_code="tier3_fail_unwaivable",
                details={"waived": False},
            )
    else:
        try:
            ticket = guard_stage_print_job(
                proj_dir,
                clean_iter,
                material_info=material_info,
                require_tier3_pass=False,
                actor="user",
                repo_root=server.repo_root,
            )
        except PrintGuardError as exc:
            return error_result(
                str(exc),
                error_code="print_staging_blocked",
                details={"waived": False, "staged": False, "reasons": exc.reasons},
            )
        except (ProjectError, ValueError, FileNotFoundError) as exc:
            return error_result(
                str(exc),
                error_code="print_staging_error",
                details={"waived": False, "staged": False},
            )
        staged_fresh = True

    lock_item = lock_iteration(
        proj_dir,
        ticket.iteration,
        locked_by="user",
        reason=f"Auto-locked upon T1_express Tier 3 waiver ({ticket.ticket_id})",
        actor="user",
    )

    if staged_fresh:
        def _advance_to_preflight(st: ProjectState) -> ProjectState:
            if st.phase in {
                ProjectPhase.PREFLIGHT,
                ProjectPhase.PRINT,
                ProjectPhase.RETRO,
                ProjectPhase.DONE,
            }:
                return st
            return st.model_copy(update={"phase": ProjectPhase.PREFLIGHT})

        update_project_state(proj_dir, _advance_to_preflight)

    waiver = Tier3ReviewWaiver(
        project_id=proj_dir.name,
        iteration=ticket.iteration,
        ticket_id=ticket.ticket_id,
        plate_sha256=ticket.plate_sha256,
        tier=state.tier,
        reason=clean_reason,
        ui_authenticated=True,
        waived_by="user",
        issued_by_tool="app_waive_tier3_review",
    )
    server.register_tier3_waiver(waiver)

    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="tier3_waived",
            project_id=proj_dir.name,
            actor="user",
            iteration=ticket.iteration,
            ticket_id=ticket.ticket_id,
            status="warn",
            artifact_sha256=ticket.plate_sha256,
            summary=(
                f"Human waived Tier 3 critic review for T1_express ticket {ticket.ticket_id}: "
                f"{clean_reason}"
            ),
            details={
                "tier": state.tier.value,
                "reason": clean_reason,
                "prior_verdict": (
                    ticket.tier3_review_verdict.value
                    if ticket.tier3_review_verdict is not None
                    else None
                ),
                "issued_by_tool": "app_waive_tier3_review",
            },
        ),
    )

    return tool_result(
        f"Waived Tier 3 critic review for T1_express ticket {ticket.ticket_id} "
        f"({proj_dir.name}/{ticket.iteration}; plate SHA-256: {ticket.plate_sha256[:12]}...).",
        {
            "ok": True,
            "waived": True,
            "staged": True,
            "iteration_locked": True,
            "ticket_id": ticket.ticket_id,
            "lock": lock_item.model_dump(mode="json"),
            "ticket": ticket.model_dump(mode="json"),
            "waiver": {
                "project_id": waiver.project_id,
                "iteration": waiver.iteration,
                "ticket_id": waiver.ticket_id,
                "plate_sha256": waiver.plate_sha256,
                "tier": state.tier.value,
                "reason": waiver.reason,
                "issued_by_tool": waiver.issued_by_tool,
            },
        },
        enforce_model_cap=False,
    )


def handle_stage_ams_dry(
    server: HarnessFastMCP,
    target_material: str,
    temp_c: float,
    duration_h: float,
    ams_id: int | None = None,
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

    telemetry = None
    try:
        telemetry = server.adapter.get_telemetry()
    except Exception:
        telemetry = None

    try:
        ticket = guard_stage_ams_dry(
            target_material=target_material,
            temp_c=temp_c,
            duration_h=duration_h,
            ams_id=ams_id,
            telemetry=telemetry,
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
                    "ams_id": ticket.ams_id,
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


def handle_get_print_monitor_status(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str | None = None,
) -> types.CallToolResult:
    """Read live or persisted Phase P5 Print Watchdog monitor status (read-only)."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    clean_pid: str | None = None
    if print_id is not None and print_id.strip():
        clean_pid = print_id.strip()
        if not PRINT_ID_RE.fullmatch(clean_pid):
            return error_result(
                f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001).",
                error_code="invalid_print_id",
            )

    projects_dir = get_projects_dir(server.repo_root)
    live_tel = server.adapter.get_telemetry()
    wd = server.get_watchdog(project_id=proj_dir.name, print_id=clean_pid)
    if wd is not None:
        status_model = wd.get_status(live_telemetry=live_tel)
    else:
        persisted = load_persisted_print_monitor_status(
            proj_dir,
            print_id=clean_pid,
            live_telemetry=live_tel,
        )
        if persisted is not None:
            status_model = persisted
        else:
            status_model = PrintMonitorStatus(
                active=False,
                project_id=proj_dir.name,
                print_id=clean_pid,
                health=WatchdogHealth.IDLE,
                can_pause=live_tel.online and live_tel.state is PrinterRunState.RUNNING,
                can_resume=live_tel.online and live_tel.state is PrinterRunState.PAUSE,
                can_stop=live_tel.online
                and live_tel.state
                in {PrinterRunState.PREPARE, PrinterRunState.RUNNING, PrinterRunState.PAUSE},
            )

    sanitized_monitor = sanitize_print_monitor_status(projects_dir, status_model)
    tel_dict = live_tel.model_dump(mode="json")
    tel_dict["bed_snapshot_path"] = sanitize_bed_snapshot_url(
        projects_dir, tel_dict.get("bed_snapshot_path")
    )

    text = (
        f"Print monitor [{proj_dir.name}/{status_model.print_id or '-'}]: "
        f"health={status_model.health.value} active={status_model.active} "
        f"printer={live_tel.state.value} layer={live_tel.layer_num}/{live_tel.total_layer_num} "
        f"alerts={len(status_model.active_alerts)}."
    )
    return tool_result(
        text,
        {
            "ok": True,
            "project_id": proj_dir.name,
            "print_id": status_model.print_id,
            "print_monitor": sanitized_monitor,
            "telemetry": tel_dict,
        },
    )


def handle_pause_print(
    server: HarnessFastMCP,
    project_id: str | None = None,
    reason: str = "",
    evidence_frames: list[str] | None = None,
    evidence_kind: str | None = None,
) -> types.CallToolResult:
    """Pause the currently running Bambu P2S print job with fail-closed evidence verification.

    Model-visible autonomous pause strictly requires verified fault/anomaly preconditions
    (>= 2 distinct image frames or live critical HMS/thermal telemetry). Manual human pause
    is exposed exclusively via ``app_pause_print`` under UI session token / Touch ID auth.
    """
    proj_dir: Path | None = None
    if project_id is not None:
        if not project_id.strip():
            return error_result(
                f"Invalid empty project_id {project_id!r}; omit it or pass a valid project.",
                error_code="project_not_found",
                details={"paused": False},
            )
        try:
            proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return error_result(
                str(exc),
                error_code="project_not_found",
                details={"paused": False},
            )

    snap = server.adapter.get_telemetry()
    wd = (
        server.get_watchdog(project_id=proj_dir.name)
        if proj_dir is not None
        else server.get_watchdog()
    )
    wd_status = wd.get_status(live_telemetry=snap) if wd is not None else None
    allowed_root = proj_dir if proj_dir is not None else get_projects_dir(server.repo_root)

    gate, err_code, verified_digests = verify_pause_print(
        snap,
        reason=reason,
        evidence_frames=evidence_frames,
        evidence_kind=evidence_kind,
        allowed_root=allowed_root,
        watchdog_status=wd_status,
    )
    if not gate.allowed:
        if proj_dir is not None:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="print_paused",
                    project_id=proj_dir.name,
                    actor="mcp",
                    status="blocked",
                    summary=f"Blocked pause_print ({err_code or 'pause_blocked'})",
                    details={
                        "error": err_code,
                        "reason": reason,
                        "evidence_kind": evidence_kind,
                        "reasons": gate.reasons,
                        "printer_state": snap.state.value,
                    },
                ),
            )
        return error_result(
            "; ".join(gate.reasons) or "pause_print blocked by fail-closed safety gate",
            error_code=err_code or "pause_blocked",
            details={
                "paused": False,
                "state": snap.state.value,
                "reasons": gate.reasons,
            },
        )

    try:
        paused = server.adapter.pause_print()
        after_snap = server.adapter.get_telemetry()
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
                artifact_sha256=verified_digests[0] if verified_digests else None,
                summary=(
                    f"Paused active print ({reason.strip() or evidence_kind or 'verified'})"
                    if paused
                    else "Pause requested (printer did not transition to PAUSE)"
                ),
                details={
                    "printer_state": after_snap.state.value,
                    "reason": reason,
                    "evidence_kind": evidence_kind,
                    "evidence_digests": verified_digests,
                },
            ),
        )
    return tool_result(
        f"pause_print -> paused={paused}, printer state={after_snap.state.value}.",
        {
            "ok": True,
            "paused": paused,
            "state": after_snap.state.value,
            "verified_evidence_count": len(verified_digests),
            "telemetry": after_snap.model_dump(mode="json"),
        },
    )


def handle_app_pause_print(
    server: HarnessFastMCP,
    project_id: str | None = None,
    reason: str = "Paused by user in 3D Studio",
) -> types.CallToolResult:
    """Human-only manual print pause gate (app-only; requires UI session token or Touch ID)."""
    proj_dir: Path | None = None
    if project_id is not None:
        if not project_id.strip():
            return error_result(
                f"Invalid empty project_id {project_id!r}; omit it or pass a valid project.",
                error_code="project_not_found",
                details={"paused": False},
            )
        try:
            proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return error_result(
                str(exc),
                error_code="project_not_found",
                details={"paused": False},
            )

    snap = server.adapter.get_telemetry()
    gate = verify_app_pause_print(snap, reason=reason)
    if not gate.allowed:
        err_code = "printer_offline" if not snap.online else "printer_not_running"
        if proj_dir is not None:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="print_paused",
                    project_id=proj_dir.name,
                    actor="user",
                    status="blocked",
                    summary=f"Blocked app_pause_print ({err_code})",
                    details={"error": err_code, "reason": reason, "reasons": gate.reasons},
                ),
            )
        return error_result(
            "; ".join(gate.reasons) or "app_pause_print blocked by safety gate",
            error_code=err_code,
            details={"paused": False, "state": snap.state.value, "reasons": gate.reasons},
        )

    try:
        paused = server.adapter.pause_print()
        after_snap = server.adapter.get_telemetry()
    except (RuntimeError, OSError, OverflowError, ValueError) as exc:
        if proj_dir is not None:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="print_paused",
                    project_id=proj_dir.name,
                    actor="user",
                    status="fail",
                    summary="Printer adapter failed pausing print (app_pause_print)",
                    details={"error": str(exc)},
                ),
            )
        return error_result(
            f"Failed to pause print: {exc}",
            error_code="printer_adapter_error",
            details={"paused": False},
        )

    clean_reason = reason.strip() if isinstance(reason, str) else ""
    if proj_dir is not None:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_paused",
                project_id=proj_dir.name,
                actor="user",
                status="ok" if paused else "warn",
                summary=(
                    f"Paused active print ({clean_reason or 'human UI request'})"
                    if paused
                    else "Pause requested (printer did not transition to PAUSE)"
                ),
                details={
                    "printer_state": after_snap.state.value,
                    "reason": clean_reason,
                },
            ),
        )
    return tool_result(
        f"app_pause_print -> paused={paused}, printer state={after_snap.state.value}.",
        {
            "ok": True,
            "paused": paused,
            "state": after_snap.state.value,
            "telemetry": after_snap.model_dump(mode="json"),
        },
        enforce_model_cap=False,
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
            cur_state = load_project_state(proj_dir)
            tier3_waiver = server.get_tier3_waiver(proj_dir.name, ticket.ticket_id)
            try:
                gate = server.adapter.start_print(
                    ticket,
                    plate_path,
                    ack,
                    raise_on_block=False,
                    tier3_waiver=tier3_waiver,
                    project_tier=cur_state.tier,
                )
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
    post_start_tel = server.adapter.get_telemetry()
    server.start_watchdog(proj_dir, started_ticket, initial_telemetry=post_start_tel)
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
            "telemetry": post_start_tel.model_dump(mode="json"),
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
    ams_id: int | None = None,
    project_id: str | None = None,
) -> types.CallToolResult:
    """Human-only AMS 2 Pro active drying command with >48 C PLA-melt & 24V interlocks."""
    if ams_id is not None and (
        isinstance(ams_id, bool) or not isinstance(ams_id, int) or ams_id < 0
    ):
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

    if ams_id is not None:
        resolved_ams_id = ams_id
    else:
        try:
            tel_snap = server.adapter.get_telemetry()
            resolved_ams_id = (
                tel_snap.primary_ams_id if tel_snap.primary_ams_id is not None else 0
            )
        except Exception:
            resolved_ams_id = 0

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
                    details={"ams_id": resolved_ams_id, "error": str(exc)},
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
            ams_id=resolved_ams_id,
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
        ams_id=resolved_ams_id,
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
                    "ams_id": resolved_ams_id,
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


def handle_app_resume_print(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    human_issue_resolved_confirmed: bool = False,
) -> types.CallToolResult:
    """Human-only physical print resume gate (app-only)."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    clean_pid = print_id.strip()
    if not PRINT_ID_RE.fullmatch(clean_pid):
        return error_result(
            f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001).",
            error_code="invalid_print_id",
        )
    if not isinstance(human_issue_resolved_confirmed, bool):
        return error_result(
            "human_issue_resolved_confirmed must be a boolean.",
            error_code="invalid_confirmation",
            details={"allowed": False, "resumed": False},
        )

    tel = server.adapter.get_telemetry()
    gate = verify_resume_print(
        tel, human_issue_resolved_confirmed=human_issue_resolved_confirmed
    )
    if not gate.allowed:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_blocked",
                project_id=proj_dir.name,
                actor="user",
                ticket_id=clean_pid,
                status="blocked",
                summary=f"Blocked print resume for {clean_pid}",
                details={"reasons": gate.reasons},
            ),
        )
        return tool_result(
            "Print resume blocked: " + "; ".join(gate.reasons),
            {
                "ok": False,
                "allowed": False,
                "resumed": False,
                "ticket_id": clean_pid,
                "reasons": gate.reasons,
            },
            is_error=True,
            enforce_model_cap=False,
        )

    try:
        resumed = server.adapter.resume_print()
    except (RuntimeError, OSError, ValueError, NotImplementedError) as exc:
        return error_result(
            f"Printer adapter failed resuming print: {exc}",
            error_code="printer_adapter_error",
            details={"allowed": False, "resumed": False, "ticket_id": clean_pid},
        )

    if resumed:
        wd = server.get_watchdog(project_id=proj_dir.name, print_id=clean_pid)
        if wd is not None:
            wd.notify_resumed()

    after_tel = server.adapter.get_telemetry()
    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="print_resumed",
            project_id=proj_dir.name,
            actor="user",
            ticket_id=clean_pid,
            status="ok" if resumed else "warn",
            summary=(
                f"Resumed print {clean_pid} after human confirmation"
                if resumed
                else f"Resume declined by printer for {clean_pid}"
            ),
            details={"printer_state": after_tel.state.value},
        ),
    )
    return tool_result(
        f"Print {clean_pid} resumed={resumed} (state={after_tel.state.value}).",
        {
            "ok": resumed,
            "allowed": True,
            "resumed": resumed,
            "ticket_id": clean_pid,
            "reasons": [],
            "telemetry": after_tel.model_dump(mode="json"),
        },
        is_error=not resumed,
        enforce_model_cap=False,
    )


def handle_app_stop_print(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    confirm_cancel: bool = False,
    reason: str = "",
) -> types.CallToolResult:
    """Human-only destructive print stop/cancel gate (app-only; requires confirm_cancel=True)."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    clean_pid = print_id.strip()
    if not PRINT_ID_RE.fullmatch(clean_pid):
        return error_result(
            f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001).",
            error_code="invalid_print_id",
        )
    if not isinstance(confirm_cancel, bool):
        return error_result(
            "confirm_cancel must be a boolean.",
            error_code="invalid_confirmation",
            details={"allowed": False, "stopped": False},
        )

    tel = server.adapter.get_telemetry()
    gate = verify_stop_print(tel, confirm_cancel=confirm_cancel)
    if not gate.allowed:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_blocked",
                project_id=proj_dir.name,
                actor="user",
                ticket_id=clean_pid,
                status="blocked",
                summary=f"Blocked print stop/cancel for {clean_pid}",
                details={"reasons": gate.reasons},
            ),
        )
        return tool_result(
            "Print stop blocked: " + "; ".join(gate.reasons),
            {
                "ok": False,
                "allowed": False,
                "stopped": False,
                "ticket_id": clean_pid,
                "reasons": gate.reasons,
            },
            is_error=True,
            enforce_model_cap=False,
        )

    try:
        stopped = server.adapter.stop_print()
    except (RuntimeError, OSError, ValueError, NotImplementedError) as exc:
        return error_result(
            f"Printer adapter failed stopping print: {exc}",
            error_code="printer_adapter_error",
            details={"allowed": False, "stopped": False, "ticket_id": clean_pid},
        )

    if stopped:
        staged_path = proj_dir / ProjectFiles.PRINTS_DIR / clean_pid / PrintFiles.STAGED_JSON
        with flock_directory(proj_dir):
            if staged_path.is_file():
                try:
                    existing = StagedPrintTicket.model_validate_json(
                        staged_path.read_text(encoding="utf-8")
                    )
                    updated = existing.model_copy(update={"status": "cancelled"})
                    atomic_write_text(staged_path, updated.model_dump_json(indent=2) + "\n")
                except (OSError, ValidationError, ValueError):
                    pass

        wd = server.get_watchdog(project_id=proj_dir.name, print_id=clean_pid)
        if wd is not None:
            wd.notify_stopped(reason=reason)

    after_tel = server.adapter.get_telemetry()
    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="print_stopped",
            project_id=proj_dir.name,
            actor="user",
            ticket_id=clean_pid,
            status="ok" if stopped else "warn",
            summary=(
                f"Stopped/cancelled print {clean_pid}"
                if stopped
                else f"Stop declined by printer for {clean_pid}"
            ),
            details={"reason": reason.strip(), "printer_state": after_tel.state.value},
        ),
    )
    return tool_result(
        f"Print {clean_pid} stopped={stopped} (state={after_tel.state.value}).",
        {
            "ok": stopped,
            "allowed": True,
            "stopped": stopped,
            "ticket_id": clean_pid,
            "reasons": [],
            "telemetry": after_tel.model_dump(mode="json"),
        },
        is_error=not stopped,
        enforce_model_cap=False,
    )


def handle_app_skip_objects(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    object_ids: list[int],
    human_skip_confirmed: bool = False,
) -> types.CallToolResult:
    """Human-only plate object skip gate validated against ``slice_info.config`` (app-only)."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    clean_pid = print_id.strip()
    if not PRINT_ID_RE.fullmatch(clean_pid):
        return error_result(
            f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001).",
            error_code="invalid_print_id",
        )
    if not isinstance(human_skip_confirmed, bool):
        return error_result(
            "human_skip_confirmed must be a boolean.",
            error_code="invalid_confirmation",
            details={"allowed": False, "skipped": False},
        )
    if not isinstance(object_ids, list):
        return error_result(
            "object_ids must be a list of integer identify_id values.",
            error_code="invalid_object_ids",
            details={"allowed": False, "skipped": False},
        )

    staged_path = proj_dir / ProjectFiles.PRINTS_DIR / clean_pid / PrintFiles.STAGED_JSON
    if not staged_path.is_file():
        return error_result(
            f"Staged print ticket not found: {clean_pid}",
            error_code="ticket_not_found",
            details={"allowed": False, "skipped": False},
        )
    try:
        ticket = StagedPrintTicket.model_validate_json(staged_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        return error_result(f"Corrupt staged print ticket: {exc}", error_code="corrupt_ticket")

    if ticket.project_id != proj_dir.name:
        return error_result(
            f"Ticket project_id mismatch ({ticket.project_id!r} != {proj_dir.name!r})",
            error_code="ticket_project_mismatch",
            details={"allowed": False, "skipped": False},
        )

    label_enabled = ticket.label_object_enabled
    plate_objects = list(ticket.plate_objects)
    if not plate_objects:
        plate_path = (proj_dir / ticket.plate_rel_path).resolve()
        if plate_path.is_relative_to(proj_dir.resolve()) and plate_path.is_file():
            extracted_label, extracted_objs = extract_plate_objects_from_3mf(plate_path)
            if extracted_objs:
                label_enabled = label_enabled or extracted_label
                plate_objects = extracted_objs

    tel = server.adapter.get_telemetry()
    wd = server.get_watchdog(project_id=proj_dir.name, print_id=clean_pid)
    wd_skipped = wd.get_status(live_telemetry=tel).skipped_object_ids if wd is not None else []
    gate, cumulative_ids = verify_skip_objects(
        tel,
        plate_objects,
        label_enabled,
        object_ids,
        human_skip_confirmed=human_skip_confirmed,
        already_skipped_ids=wd_skipped,
    )
    if not gate.allowed:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_blocked",
                project_id=proj_dir.name,
                actor="user",
                iteration=ticket.iteration,
                ticket_id=clean_pid,
                status="blocked",
                summary=f"Blocked skip_objects for {clean_pid}",
                details={"requested_object_ids": object_ids, "reasons": gate.reasons},
            ),
        )
        return tool_result(
            "Skip objects blocked: " + "; ".join(gate.reasons),
            {
                "ok": False,
                "allowed": False,
                "skipped": False,
                "ticket_id": clean_pid,
                "reasons": gate.reasons,
            },
            is_error=True,
            enforce_model_cap=False,
        )

    try:
        skipped = server.adapter.skip_objects(cumulative_ids)
    except (RuntimeError, OSError, ValueError, NotImplementedError) as exc:
        return error_result(
            f"Printer adapter failed skipping objects: {exc}",
            error_code="printer_adapter_error",
            details={"allowed": False, "skipped": False, "ticket_id": clean_pid},
        )

    if skipped:
        wd = server.get_watchdog(project_id=proj_dir.name, print_id=clean_pid)
        if wd is not None:
            wd.notify_objects_skipped(cumulative_ids)

    after_tel = server.adapter.get_telemetry()
    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="objects_skipped",
            project_id=proj_dir.name,
            actor="user",
            iteration=ticket.iteration,
            ticket_id=clean_pid,
            status="ok" if skipped else "warn",
            summary=f"Skipped plate object(s) {sorted(set(object_ids))} on {clean_pid}",
            details={
                "requested_object_ids": sorted(set(object_ids)),
                "skipped_object_ids": cumulative_ids,
            },
        ),
    )
    return tool_result(
        f"Skipped plate objects {cumulative_ids} on {clean_pid}.",
        {
            "ok": skipped,
            "allowed": True,
            "skipped": skipped,
            "ticket_id": clean_pid,
            "skipped_object_ids": cumulative_ids,
            "reasons": [],
            "telemetry": after_tel.model_dump(mode="json"),
        },
        is_error=not skipped,
        enforce_model_cap=False,
    )


def handle_app_set_chamber_light(
    server: HarnessFastMCP,
    on: bool,
    project_id: str | None = None,
) -> types.CallToolResult:
    """Human-only Bambu P2S chamber LED toggle (app-only)."""
    if not isinstance(on, bool):
        return error_result(
            f"Invalid 'on' flag {on!r}; expected boolean.",
            error_code="invalid_chamber_light_flag",
        )
    proj_dir: Path | None = None
    if project_id is not None and project_id.strip():
        try:
            proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return error_result(str(exc), error_code="project_not_found")

    try:
        toggled = server.adapter.set_chamber_light(on)
    except (RuntimeError, OSError, ValueError) as exc:
        return error_result(
            f"Failed to toggle chamber light: {exc}",
            error_code="printer_adapter_error",
        )

    after_tel = server.adapter.get_telemetry()
    if proj_dir is not None:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="chamber_light_toggled",
                project_id=proj_dir.name,
                actor="user",
                status="ok" if toggled else "warn",
                summary=f"Set P2S chamber LED {'ON' if on else 'OFF'}",
                details={"chamber_light_on": on},
            ),
        )
    return tool_result(
        f"P2S chamber light set to {'ON' if on else 'OFF'}.",
        {
            "ok": toggled,
            "chamber_light_on": on,
            "telemetry": after_tel.model_dump(mode="json"),
        },
        is_error=not toggled,
        enforce_model_cap=False,
    )


def handle_app_acknowledge_watchdog_alert(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    event_id: str,
    dismiss: bool = True,
) -> types.CallToolResult:
    """Human-only watchdog alert acknowledgment / false-alarm dismissal (app-only)."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    clean_pid = print_id.strip()
    if not PRINT_ID_RE.fullmatch(clean_pid):
        return error_result(
            f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001).",
            error_code="invalid_print_id",
        )
    clean_eid = event_id.strip()
    if not clean_eid:
        return error_result("event_id must not be empty.", error_code="invalid_event_id")

    wd = server.get_watchdog(project_id=proj_dir.name, print_id=clean_pid)
    if wd is None:
        return error_result(
            f"No active print monitor for {proj_dir.name}/{clean_pid}.",
            error_code="watchdog_not_found",
        )
    acked = wd.acknowledge_alert(clean_eid, dismiss=bool(dismiss))
    if not acked:
        return error_result(
            f"Watchdog alert {clean_eid!r} not found.",
            error_code="alert_not_found",
        )
    projects_dir = get_projects_dir(server.repo_root)
    updated_monitor = sanitize_print_monitor_status(
        projects_dir, wd.get_status(live_telemetry=server.adapter.get_telemetry())
    )
    return tool_result(
        f"Acknowledged watchdog alert {clean_eid}.",
        {
            "ok": True,
            "acknowledged": True,
            "event_id": clean_eid,
            "print_monitor": updated_monitor,
        },
        enforce_model_cap=False,
    )


def register_printer_tools(server: HarnessFastMCP) -> None:
    """Register printer staging/read tools (model) and physical actuation tools (app-only)."""

    @server.tool(
        name="stage_print_job",
        title="Stage Print Job (No Physical Actuation)",
        description=(
            "Verify strict Tier 1/2/3 PASS proofs and SHA-256 of plate.gcode.3mf, auto-lock "
            "the iteration, and stage prints/pNNN/staged.json for human confirmation in 3D "
            "Studio. Never starts printing; T1_express Tier 3 waiver is human-only via "
            "app_waive_tier3_review."
        ),
    )
    def tool_stage_print_job(
        project_id: str,
        iteration: str,
        material_info: dict[str, Any] | None = None,
    ) -> types.CallToolResult:
        return handle_stage_print_job(
            server,
            project_id=project_id,
            iteration=iteration,
            material_info=material_info,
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
        ams_id: int | None = None,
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
        name="get_print_monitor_status",
        title="Get Live Print Watchdog Status",
        description=(
            "Read Phase P5 Live Print Watchdog health, milestones, Edge CV EWMA scores, "
            "15 m² air timers, alerts, and skippable plate objects (read-only)."
        ),
    )
    def tool_get_print_monitor_status(
        project_id: str,
        print_id: str | None = None,
    ) -> types.CallToolResult:
        return handle_get_print_monitor_status(
            server,
            project_id=project_id,
            print_id=print_id,
        )

    @server.tool(
        name="pause_print",
        title="Pause Active Print (Fail-Closed Evidence Gate)",
        description=(
            "Pause a RUNNING Bambu P2S print job (reversible). Strictly requires >= 2 distinct "
            "existing image evidence frames (visual) or verified live critical HMS/thermal "
            "telemetry. Manual human pause is exposed exclusively via app_pause_print."
        ),
    )
    def tool_pause_print(
        project_id: Annotated[
            str | None,
            Field(description="Optional project ID scoping evidence paths and ledger logging."),
        ] = None,
        reason: Annotated[str, Field(description="Plain-language reason for pausing.")] = "",
        evidence_frames: Annotated[
            list[str] | None,
            Field(
                description=(
                    "Project-relative paths to >= 2 distinct snapshot images (required for visual)."
                )
            ),
        ] = None,
        evidence_kind: Annotated[
            PauseEvidenceKind | None,
            Field(
                description=(
                    "Fail-closed evidence type: 'visual' (>= 2 frames), 'hms_critical', "
                    "or 'thermal'."
                )
            ),
        ] = None,
    ) -> types.CallToolResult:
        return handle_pause_print(
            server,
            project_id=project_id,
            reason=reason,
            evidence_frames=evidence_frames,
            evidence_kind=evidence_kind,
        )

    @server.tool(
        name="app_pause_print",
        title="Pause Active Print (App-Only)",
        description=(
            "Human-only manual print pause gate for an active RUNNING or PREPARE Bambu P2S "
            "print job (requires UI session token or Touch ID confirmation)."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_pause_print(
        project_id: str | None = None,
        reason: str = "Paused by user in 3D Studio",
    ) -> types.CallToolResult:
        return handle_app_pause_print(
            server,
            project_id=project_id,
            reason=reason,
        )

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
        ams_id: int | None = None,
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

    @server.tool(
        name="app_resume_print",
        title="Confirm Resolved & Resume Print (App-Only)",
        description=(
            "Human-only physical print resume gate. Requires human_issue_resolved_confirmed=True, "
            "printer PAUSE state, and zero critical or hotend-clumping HMS alerts."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_resume_print(
        project_id: str,
        print_id: str,
        human_issue_resolved_confirmed: bool = False,
    ) -> types.CallToolResult:
        return handle_app_resume_print(
            server,
            project_id=project_id,
            print_id=print_id,
            human_issue_resolved_confirmed=human_issue_resolved_confirmed,
        )

    @server.tool(
        name="app_stop_print",
        title="Stop / Cancel Print (App-Only)",
        description=(
            "Human-only destructive print stop/cancel gate. Strictly requires confirm_cancel=True "
            "and finalizes P5 telemetry logs."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_stop_print(
        project_id: str,
        print_id: str,
        confirm_cancel: bool = False,
        reason: str = "",
    ) -> types.CallToolResult:
        return handle_app_stop_print(
            server,
            project_id=project_id,
            print_id=print_id,
            confirm_cancel=confirm_cancel,
            reason=reason,
        )

    @server.tool(
        name="app_skip_objects",
        title="Skip Failed Plate Objects (App-Only)",
        description=(
            "Human-only skip_objects gate validated against slice_info.config identify_ids; "
            "sends cumulative obj_list and forbids skipping all remaining objects."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_skip_objects(
        project_id: str,
        print_id: str,
        object_ids: list[int],
        human_skip_confirmed: bool = False,
    ) -> types.CallToolResult:
        return handle_app_skip_objects(
            server,
            project_id=project_id,
            print_id=print_id,
            object_ids=object_ids,
            human_skip_confirmed=human_skip_confirmed,
        )

    @server.tool(
        name="app_set_chamber_light",
        title="Toggle P2S Chamber Light (App-Only)",
        description="Human-only Bambu P2S chamber LED ON/OFF toggle.",
        meta=APP_ONLY_META,
    )
    def tool_app_set_chamber_light(
        on: bool,
        project_id: str | None = None,
    ) -> types.CallToolResult:
        return handle_app_set_chamber_light(
            server,
            on=on,
            project_id=project_id,
        )

    @server.tool(
        name="app_acknowledge_watchdog_alert",
        title="Acknowledge Watchdog Alert (App-Only)",
        description="Human-only watchdog alert acknowledgment / false-alarm dismissal.",
        meta=APP_ONLY_META,
    )
    def tool_app_acknowledge_watchdog_alert(
        project_id: str,
        print_id: str,
        event_id: str,
        dismiss: bool = True,
    ) -> types.CallToolResult:
        return handle_app_acknowledge_watchdog_alert(
            server,
            project_id=project_id,
            print_id=print_id,
            event_id=event_id,
            dismiss=dismiss,
        )

    @server.tool(
        name="app_waive_tier3_review",
        title="Waive Tier 3 Critic Review (T1_express Only, App-Only)",
        description=(
            "Human-only T1_express Tier 3 critic review waiver (requires UI session token or "
            "Touch ID). Strictly rejects T2_studio projects and Tier 3 FAIL verdicts; verifies "
            "Tier 1/2 proofs, auto-locks the iteration, and binds an authenticated waiver to "
            "the staged print ticket."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_waive_tier3_review(
        project_id: str,
        iteration: str,
        reason: str,
        material_info: dict[str, Any] | None = None,
        print_id: str | None = None,
    ) -> types.CallToolResult:
        return handle_app_waive_tier3_review(
            server,
            project_id=project_id,
            iteration=iteration,
            reason=reason,
            material_info=material_info,
            print_id=print_id,
        )

    server.register_app_tool_handler("app_start_print", tool_app_start_print)
    server.register_app_tool_handler("app_start_ams_drying", tool_app_start_ams_drying)
    server.register_app_tool_handler("app_capture_bed_snapshot", tool_app_capture_bed_snapshot)
    server.register_app_tool_handler("app_pause_print", tool_app_pause_print)
    server.register_app_tool_handler("app_resume_print", tool_app_resume_print)
    server.register_app_tool_handler("app_stop_print", tool_app_stop_print)
    server.register_app_tool_handler("app_skip_objects", tool_app_skip_objects)
    server.register_app_tool_handler("app_set_chamber_light", tool_app_set_chamber_light)
    server.register_app_tool_handler(
        "app_acknowledge_watchdog_alert", tool_app_acknowledge_watchdog_alert
    )
    server.register_app_tool_handler("app_waive_tier3_review", tool_app_waive_tier3_review)


__all__ = [
    "PauseEvidenceKind",
    "handle_app_acknowledge_watchdog_alert",
    "handle_app_capture_bed_snapshot",
    "handle_app_pause_print",
    "handle_app_resume_print",
    "handle_app_set_chamber_light",
    "handle_app_skip_objects",
    "handle_app_start_ams_drying",
    "handle_app_start_print",
    "handle_app_stop_print",
    "handle_app_waive_tier3_review",
    "handle_get_print_monitor_status",
    "handle_get_printer_telemetry",
    "handle_pause_print",
    "handle_stage_ams_dry",
    "handle_stage_print_job",
    "normalize_checklist_ack",
    "register_printer_tools",
]
