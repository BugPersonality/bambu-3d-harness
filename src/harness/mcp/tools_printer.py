"""Printer staging, telemetry, pause, and human-only physical actuation MCP handlers."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from mcp import types
from pydantic import Field, ValidationError

from harness.asset_server import AssetSecurityError
from harness.cad_lib.profiles import load_calibration_profile
from harness.config import (
    PRINT_ID_RE,
    STAGED_AMS_DRY_FILENAME,
    VERSION_RE,
    IterationFiles,
    ProjectFiles,
    get_cache_dir,
    get_projects_dir,
)
from harness.contracts import (
    AMS_2_PRO_MAX_TEMP_C,
    CeremonyTier,
    CriticReviewRecord,
    LedgerEntry,
    LockedItem,
    PrintChecklistAck,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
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
    verify_staged_evidence,
    verify_stop_print,
)
from harness.guards.print_guard import stage_ams_dry as guard_stage_ams_dry
from harness.guards.print_guard import stage_print_job as guard_stage_print_job
from harness.io_atomic import atomic_write_text, flock_directory, sha256_file
from harness.mcp.runtime import (
    APP_ONLY_META,
    HarnessFastMCP,
    error_result,
    tool_result,
)
from harness.printer.base import submitted_job_name, valid_dry_settings
from harness.printer.submission import (
    TicketError,
    blocked,
    dispatch_ticket,
    read_print_ticket,
    submit_print,
)
from harness.printer.watchdog import load_persisted_print_monitor_status, matches_print_job
from harness.project import (
    ProjectError,
    append_ledger,
    get_iteration_dir,
    load_project_state,
    update_project_state,
)
from harness.studio_state import (
    resolve_strict_project_dir,
    sanitize_bed_snapshot_url,
    sanitize_print_monitor_status,
)

PauseEvidenceKind = Literal["visual", "hms_critical", "thermal"]
DryTemperature = Annotated[
    float, Field(ge=30.0, le=AMS_2_PRO_MAX_TEMP_C, multiple_of=1, strict=True)
]
DryDuration = Annotated[float, Field(ge=1.0, le=24.0, multiple_of=1, strict=True)]
_GLOBAL_DRY_LOCK = threading.Lock()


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


def _mark_preflight(project: Path, ticket: StagedPrintTicket, actor: str) -> LockedItem:
    """Staging an older iteration must never advance the active iteration's phase."""
    previous: ProjectPhase | None = None

    def _advance(st: ProjectState) -> ProjectState:
        nonlocal previous
        if st.active_version != ticket.iteration or st.phase in {
            ProjectPhase.PREFLIGHT,
            ProjectPhase.PRINT,
            ProjectPhase.RETRO,
            ProjectPhase.DONE,
        }:
            return st
        previous = st.phase
        return st.model_copy(update={"phase": ProjectPhase.PREFLIGHT})

    state = update_project_state(project, _advance)
    if previous is not None:
        append_ledger(
            project,
            LedgerEntry(
                event_type="phase_changed",
                project_id=state.project_id,
                actor=actor,
                iteration=ticket.iteration,
                status="ok",
                summary=f"Staged print ticket {ticket.ticket_id} for {ticket.iteration}",
                details={"from": previous.value, "to": ProjectPhase.PREFLIGHT.value},
            ),
        )
    return next(
        item for item in state.locked
        if item.kind == "iteration" and item.target == ticket.iteration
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

    lock_item = _mark_preflight(proj_dir, ticket, "mcp")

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

    if print_id is not None and print_id.strip():
        clean_pid = print_id.strip()
        if not PRINT_ID_RE.fullmatch(clean_pid):
            return error_result(
                f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001).",
                error_code="invalid_print_id",
                details={"waived": False},
            )
        try:
            ticket = read_print_ticket(proj_dir, clean_pid)
        except TicketError as exc:
            return error_result(str(exc), error_code=exc.code, details={"waived": False})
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
    try:
        with flock_directory(proj_dir):
            if read_print_ticket(proj_dir, ticket.ticket_id) != ticket:
                raise ValueError("Staged ticket changed. Review it again.")
            verify_staged_evidence(proj_dir, ticket, tier3_waiver=waiver)
            server.register_tier3_waiver(waiver)
    except (OSError, ValueError, ProjectError) as exc:
        return error_result(str(exc), error_code="waiver_blocked", details={"waived": False})
    lock_item = _mark_preflight(proj_dir, ticket, "user")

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
    if not valid_dry_settings(temp_c, duration_h):
        return error_result(
            "Use whole degrees (30–65 °C) and hours (1–24).", error_code="invalid_ams_dry_ticket"
        )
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
            ticket_id=f"dry-{uuid4().hex}",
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
        with flock_directory(proj_dir):
            if prints_dir.is_symlink():
                return error_result("Unsafe AMS ticket path.", error_code="invalid_ams_dry_ticket")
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
        with _GLOBAL_DRY_LOCK:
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
        sent = server.adapter.pause_print()
        submitted = sent and snap.mode is not PrinterConnectionMode.MOCK
        paused = sent and not submitted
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
                event_type="print_submission" if submitted else "print_paused",
                project_id=proj_dir.name,
                actor="mcp",
                status="ok" if paused else "warn",
                artifact_sha256=verified_digests[0] if verified_digests else None,
                summary=(
                    f"Paused active print ({reason.strip() or evidence_kind or 'verified'})"
                    if paused
                    else "Pause request sent. Waiting for printer confirmation."
                    if submitted
                    else "Pause declined."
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
        "Pause request sent. Waiting for printer confirmation."
        if submitted
        else f"Paused={paused}, printer state={after_snap.state.value}.",
        {
            "ok": sent,
            "submission_status": "submitted" if submitted else "simulated" if paused else "blocked",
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
        sent = server.adapter.pause_print()
        submitted = sent and snap.mode is not PrinterConnectionMode.MOCK
        paused = sent and not submitted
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
                event_type="print_submission" if submitted else "print_paused",
                project_id=proj_dir.name,
                actor="user",
                status="ok" if paused else "warn",
                summary=(
                    f"Paused active print ({clean_reason or 'human UI request'})"
                    if paused
                    else "Pause request sent. Waiting for printer confirmation."
                    if submitted
                    else "Pause declined."
                ),
                details={
                    "printer_state": after_snap.state.value,
                    "reason": clean_reason,
                },
            ),
        )
    return tool_result(
        "Pause request sent. Waiting for printer confirmation."
        if submitted
        else f"Paused={paused}, printer state={after_snap.state.value}.",
        {
            "ok": sent,
            "submission_status": "submitted" if submitted else "simulated" if paused else "blocked",
            "paused": paused,
            "state": after_snap.state.value,
            "telemetry": after_snap.model_dump(mode="json"),
        },
        enforce_model_cap=False,
    )


def _submission_result(result: dict[str, Any]) -> types.CallToolResult:
    return tool_result(
        result["message"], result, is_error=not result["ok"], enforce_model_cap=False
    )


def handle_app_start_print(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    checklist_ack: dict[str, Any],
    *,
    iteration: str = "",
    view_id: str = "",
    view_revision: str = "",
    plate_sha256: str = "",
) -> types.CallToolResult:
    """Only submit the exact version, view and slice the human just reviewed."""
    if not isinstance(project_id, str) or not isinstance(print_id, str):
        return _submission_result(blocked("invalid_arguments", "Invalid project or ticket ID."))
    try:
        project = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")
    ack, errors = normalize_checklist_ack(checklist_ack)
    if ack is None:
        return _submission_result(blocked("invalid_checklist", *errors))
    result = submit_print(
        project,
        lambda: server.adapter,
        print_id,
        ack,
        selection={
            "iteration": iteration,
            "view_id": view_id,
            "view_revision": view_revision,
            "plate_sha256": plate_sha256,
        },
        waiver=server.get_tier3_waiver(project.name, print_id),
    )
    if result["ok"]:
        try:
            server.start_watchdog(
                project,
                StagedPrintTicket.model_validate(result["ticket"]),
                initial_telemetry=(
                    PrinterTelemetrySnapshot.model_validate(result["telemetry"])
                    if "telemetry" in result else None
                ),
            )
        except Exception:
            result["warnings"].append("Monitoring unavailable. Check the device directly.")
    return _submission_result(result)


def handle_app_start_ams_drying(
    server: HarnessFastMCP,
    temp_c: float,
    duration_h: float,
    human_pla_removed_confirmed: bool = False,
    has_external_24v_adapter: bool = False,
    rotate_tray: bool = False,
    ams_id: int | None = None,
    project_id: str | None = None,
    *,
    ticket_id: str = "",
) -> types.CallToolResult:
    """Match the exact staged cycle before consulting any adapter or changing state."""
    if project_id is not None and not isinstance(project_id, str):
        return _submission_result(blocked("invalid_arguments", "Invalid project ID."))
    if ams_id is not None and (
        isinstance(ams_id, bool) or not isinstance(ams_id, int) or ams_id < 0
    ):
        return _submission_result(blocked("invalid_ams_id", "ams_id must be >= 0."))
    if not isinstance(rotate_tray, bool):
        return _submission_result(blocked("invalid_rotate_tray", "Expected a boolean."))
    if not valid_dry_settings(temp_c, duration_h):
        return _submission_result(
            blocked("invalid_ams_dry_ticket", "Use whole degrees (30–65 °C) and hours (1–24).")
        )
    try:
        project = (
            resolve_strict_project_dir(server.repo_root, project_id)
            if project_id is not None else None
        )
        with flock_directory(project) if project is not None else _GLOBAL_DRY_LOCK:
            path = (
                project / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME
                if project is not None else None
            )
            if path is not None and path.resolve() != path.absolute():
                raise ValueError("Unsafe AMS ticket path.")
            ticket = (
                StagedAmsDryTicket.model_validate_json(path.read_bytes())
                if path is not None else server.get_staged_ams_dry()
            )
            if (
                ticket is None
                or ticket.ticket_id != ticket_id
                or ticket.project_id != project_id
                or ticket.temp_c != temp_c
                or ticket.duration_h != duration_h
                or ticket.rotate_tray != rotate_tray
                or (ams_id is not None and ticket.ams_id != ams_id)
            ):
                return _submission_result(
                    blocked("ticket_mismatch", "AMS ticket changed. Refresh Studio.")
                )

            def save(updated: StagedAmsDryTicket) -> None:
                if path is not None:
                    atomic_write_text(path, updated.model_dump_json(indent=2) + "\n")
                server.set_staged_ams_dry(updated)

            profile = load_calibration_profile(repo_root=server.repo_root)
            confirmed = human_pla_removed_confirmed is True
            return _submission_result(
                dispatch_ticket(
                    project,
                    ticket.model_copy(update={"human_pla_removed_confirmed": confirmed}),
                    server.adapter,
                    save,
                    lambda: server.adapter.start_ams_drying(
                        ticket.temp_c,
                        ticket.duration_h,
                        human_pla_removed_confirmed=confirmed,
                        has_external_24v_adapter=has_external_24v_adapter is True,
                        rotate_tray=ticket.rotate_tray,
                        ams_id=ticket.ams_id,
                        profile=profile,
                    ),
                )
            )
    except (OSError, ValueError, AssetSecurityError) as exc:
        return _submission_result(blocked("ticket_unavailable", str(exc)))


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


def _control_print(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    action: Literal["resume", "stop", "skip"],
    confirmed: bool,
    *,
    reason: str = "",
    object_ids: list[int] | None = None,
) -> types.CallToolResult:
    """Bind every job-specific control to a confirmed, uniquely named attempt."""
    key = {"resume": "resumed", "stop": "stopped", "skip": "skipped"}[action]
    denied = {"allowed": False, key: False}
    try:
        project = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found", details=denied)
    if not isinstance(confirmed, bool):
        return error_result(
            "Expected a boolean.", error_code="invalid_confirmation", details=denied
        )
    if action == "skip" and not isinstance(object_ids, list):
        return error_result("Expected a list.", error_code="invalid_object_ids", details=denied)

    try:
        ticket = read_print_ticket(project, print_id)
        tel = server.adapter.get_telemetry()
        if not matches_print_job(ticket, tel):
            raise TicketError("job_mismatch", "The printer has not confirmed this print job.")
    except TicketError as exc:
        return error_result(str(exc), error_code=exc.code, details=denied)

    wd = server.get_watchdog(project_id=project.name, print_id=print_id)
    cumulative: list[int] = []
    if action == "resume":
        gate = verify_resume_print(tel, human_issue_resolved_confirmed=confirmed)
        event: Literal["print_resumed", "print_stopped", "objects_skipped"] = "print_resumed"
    elif action == "stop":
        gate = verify_stop_print(tel, confirm_cancel=confirmed)
        event = "print_stopped"
    else:
        event = "objects_skipped"
        gate, cumulative = verify_skip_objects(
            tel,
            ticket.plate_objects,
            ticket.label_object_enabled,
            object_ids or [],
            human_skip_confirmed=confirmed,
            already_skipped_ids=wd.get_status(live_telemetry=tel).skipped_object_ids if wd else [],
        )
    if not gate.allowed:
        append_ledger(
            project,
            LedgerEntry(
                event_type="print_blocked",
                project_id=project.name,
                actor="user",
                ticket_id=print_id,
                status="blocked",
                summary=f"Blocked {action} for {print_id}",
                details={"reasons": gate.reasons},
            ),
        )
        return error_result(
            "; ".join(gate.reasons),
            error_code="print_control_blocked",
            details={**denied, "ticket_id": print_id, "reasons": gate.reasons},
        )

    name = submitted_job_name(ticket)
    try:
        with flock_directory(project):
            if read_print_ticket(project, print_id) != ticket:
                raise TicketError("ticket_mismatch", "The ticket changed before dispatch.")
            if action == "resume":
                sent = server.adapter.resume_print(expected_job_name=name)
            elif action == "stop":
                sent = server.adapter.stop_print(expected_job_name=name)
            else:
                sent = server.adapter.skip_objects(cumulative, expected_job_name=name)
    except TicketError as exc:
        return error_result(str(exc), error_code=exc.code, details=denied)
    except (RuntimeError, OSError, ValueError) as exc:
        return error_result(
            f"Check printer before retrying {action}: {exc}",
            error_code="printer_adapter_error",
            details=denied,
        )

    simulated = tel.mode is PrinterConnectionMode.MOCK
    applied = simulated and sent
    if applied and wd is not None:
        if action == "resume":
            wd.notify_resumed()
        elif action == "stop":
            wd.notify_stopped(reason=reason)
        else:
            wd.notify_objects_skipped(cumulative)

    message = (
        f"Simulated {action} for {print_id}."
        if applied
        else f"{action.capitalize()} request sent. Waiting for printer confirmation."
        if sent
        else f"{action.capitalize()} request declined. Check the printer."
    )
    append_ledger(
        project,
        LedgerEntry(
            event_type=event if applied else "print_submission" if sent else "print_blocked",
            project_id=project.name,
            actor="user",
            iteration=ticket.iteration,
            ticket_id=print_id,
            status="ok" if sent else "blocked",
            summary=message,
            details={"action": action, "reason": reason, "requested_object_ids": object_ids},
        ),
    )
    result: dict[str, Any] = {
        "ok": sent,
        "allowed": sent,
        key: applied,
        "ticket_id": print_id,
        "submission_status": "simulated" if applied else "submitted" if sent else "blocked",
    }
    if applied:
        result["telemetry"] = server.adapter.get_telemetry().model_dump(mode="json")
        if action == "skip":
            result["skipped_object_ids"] = cumulative
    return tool_result(message, result, is_error=not sent, enforce_model_cap=False)


def handle_app_resume_print(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    human_issue_resolved_confirmed: bool = False,
) -> types.CallToolResult:
    return _control_print(server, project_id, print_id, "resume", human_issue_resolved_confirmed)


def handle_app_stop_print(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    confirm_cancel: bool = False,
    reason: str = "",
) -> types.CallToolResult:
    return _control_print(server, project_id, print_id, "stop", confirm_cancel, reason=reason)


def handle_app_skip_objects(
    server: HarnessFastMCP,
    project_id: str,
    print_id: str,
    object_ids: list[int],
    human_skip_confirmed: bool = False,
) -> types.CallToolResult:
    return _control_print(
        server, project_id, print_id, "skip", human_skip_confirmed, object_ids=object_ids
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
        temp_c: DryTemperature,
        duration_h: DryDuration,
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
        iteration: str,
        view_id: str,
        view_revision: str,
        plate_sha256: str,
    ) -> types.CallToolResult:
        return handle_app_start_print(
            server,
            project_id=project_id,
            print_id=print_id,
            checklist_ack=checklist_ack,
            iteration=iteration,
            view_id=view_id,
            view_revision=view_revision,
            plate_sha256=plate_sha256,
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
        ticket_id: str,
        temp_c: DryTemperature,
        duration_h: DryDuration,
        human_pla_removed_confirmed: Annotated[bool, Field(strict=True)] = False,
        has_external_24v_adapter: Annotated[bool, Field(strict=True)] = False,
        rotate_tray: Annotated[bool, Field(strict=True)] = False,
        ams_id: Annotated[int, Field(strict=True)] | None = None,
        project_id: str | None = None,
    ) -> types.CallToolResult:
        return handle_app_start_ams_drying(
            server,
            ticket_id=ticket_id,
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
