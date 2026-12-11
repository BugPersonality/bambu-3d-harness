"""Shared, single-use submission boundary for human-authorized CLI and Studio actions."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from harness.config import PRINT_ID_RE, PrintFiles, ProjectFiles
from harness.contracts import (
    LedgerEntry,
    PrintChecklistAck,
    SafetyGateResult,
    StagedAmsDryTicket,
    StagedPrintTicket,
)
from harness.guards.print_guard import (
    PrintGuardError,
    Tier3ReviewWaiver,
    verify_staged_evidence,
)
from harness.io_atomic import atomic_write_text, flock_directory
from harness.printer.base import PrinterAdapter
from harness.printer.mock_adapter import MockP2SAdapter
from harness.project import ProjectError, append_ledger, load_project_state


class TicketError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def read_print_ticket(project: Path, print_id: str) -> StagedPrintTicket:
    """Resolve only a canonical local ticket. Re-read inside the dispatch lock after auth."""
    if not PRINT_ID_RE.fullmatch(print_id):
        raise TicketError("invalid_print_id", "Expected a print ID like p001.")
    path = project / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.STAGED_JSON
    if path.resolve() != path.absolute() or not path.is_file():
        raise TicketError("ticket_not_found", f"Missing or unsafe staged ticket {print_id}.")
    try:
        ticket = StagedPrintTicket.model_validate_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise TicketError("corrupt_ticket", f"Corrupt staged print ticket {print_id}.") from exc
    if ticket.project_id != project.name:
        raise TicketError("ticket_project_mismatch", "Ticket project has changed.")
    if ticket.ticket_id != print_id:
        raise TicketError("ticket_mismatch", "Ticket ID does not match the selected directory.")
    if not (project / ticket.plate_rel_path).resolve().is_relative_to(project.resolve()):
        raise TicketError("plate_path_escape", "Staged plate path escapes the project.")
    return ticket


def print_selection(ticket: StagedPrintTicket) -> dict[str, str | None]:
    return {
        "iteration": ticket.iteration,
        "view_id": ticket.view_id,
        "view_revision": ticket.view_revision,
        "plate_sha256": ticket.plate_sha256,
    }


def blocked(code: str, *reasons: str) -> dict[str, Any]:
    return {
        "ok": False,
        "allowed": False,
        "started": False,
        "error": code,
        "message": "Blocked: " + "; ".join(reasons),
        "reasons": list(reasons),
        "warnings": [],
    }


def _record(
    project: Path | None, ticket: StagedPrintTicket | StagedAmsDryTicket, result: dict[str, Any]
) -> dict[str, Any]:
    result["ticket_id"] = ticket.ticket_id
    if project is None:
        return result
    attempted = "submission_status" in result
    if isinstance(ticket, StagedPrintTicket):
        result.update(print_selection(ticket))
        iteration, plate = ticket.iteration, ticket.plate_sha256
    else:
        iteration, plate = None, None
    try:
        append_ledger(
            project,
            LedgerEntry(
                project_id=project.name,
                event_type=(
                    ("print_submission" if attempted else "print_blocked")
                    if iteration is not None
                    else ("ams_dry_submission" if attempted else "ams_dry_blocked")
                ),
                actor="user",
                ticket_id=ticket.ticket_id,
                iteration=iteration,
                artifact_sha256=plate,
                status=("ok" if result["ok"] else "warn") if attempted else "blocked",
                summary=result["message"],
                details={
                    key: result[key]
                    for key in ("submission_status", "reasons", "warnings")
                    if key in result
                },
            ),
        )
    except OSError:
        result["warnings"].append("Could not write the submission log.")
    return result


def dispatch_ticket[T: (StagedPrintTicket, StagedAmsDryTicket)](
    project: Path | None,
    ticket: T,
    adapter: PrinterAdapter,
    save: Callable[[T], None],
    send: Callable[[], SafetyGateResult],
) -> dict[str, Any]:
    """Caller holds the ticket lock. Never retry a send whose outcome is uncertain."""
    if ticket.status != "staged":
        return _record(
            project, ticket, blocked("ticket_not_staged", f"Ticket status is {ticket.status!r}.")
        )
    # Persist a non-replayable state *before* the first possible hardware side effect.
    pending = ticket.model_copy(update={"status": "dispatching"})
    save(pending)
    try:
        gate = send()
        if not isinstance(gate, SafetyGateResult):
            raise ValueError("Invalid adapter response")
    except Exception:
        status = "unknown"
        result = blocked("printer_adapter_error", "Check the device before another attempt.")
        result["message"] = "Submission outcome unknown. Check the device before retrying."
    else:
        if not gate.allowed:
            # A negative pre-dispatch safety check is the only safe retry on this ticket.
            save(ticket)
            result = blocked("safety_gate_blocked", *gate.reasons)
            result["warnings"] = gate.warnings
            return _record(project, ticket, result)
        simulated = isinstance(adapter, MockP2SAdapter)
        status = "simulated" if simulated else "submitted"
        result = {
            "ok": True,
            "allowed": True,
            "started": False,
            "message": (
                "Simulation only. No command was sent."
                if simulated
                else "Command submitted. Device start has not been confirmed."
            ),
            "reasons": [],
            "warnings": list(gate.warnings),
        }
    updated = ticket.model_copy(update={"status": status})
    try:
        save(updated)
    except OSError:
        # The durable dispatching marker still prevents another click after a crash.
        updated = pending
        status = "unknown"
        result = blocked("submission_unrecorded", "Could not save ticket result. Do not retry.")
        result["message"] = "Could not record submission outcome. Check the device."
    result["submission_status"] = status
    result["ticket"] = updated.model_dump(mode="json")
    if result["ok"]:
        try:
            result["telemetry"] = adapter.get_telemetry().model_dump(mode="json")
        except Exception:
            result["warnings"].append("No post-submission telemetry available.")
    return _record(project, ticket, result)


def submit_print(
    project: Path,
    open_adapter: Callable[[], PrinterAdapter],
    print_id: str,
    ack: PrintChecklistAck,
    *,
    selection: dict[str, str | None],
    approved_ticket: StagedPrintTicket | None = None,
    waiver: Tier3ReviewWaiver | None = None,
) -> dict[str, Any]:
    """Revalidate the selected image, slice, review and ticket under the same project lock."""
    try:
        with flock_directory(project):
            ticket = read_print_ticket(project, print_id)
            if (
                not ticket.view_revision
                or ticket.view_id != "default"
                or print_selection(ticket) != selection
                or (approved_ticket is not None and approved_ticket != ticket)
            ):
                return _record(
                    project, ticket, blocked("ticket_mismatch", "Selection changed. Refresh.")
                )
            if ticket.status != "staged":
                return _record(
                    project, ticket, blocked("ticket_not_staged", f"Ticket is {ticket.status!r}.")
                )
            if not ack.all_confirmed:
                return _record(
                    project, ticket, blocked("checklist_incomplete", "Confirm all four checks.")
                )
            try:
                verify_staged_evidence(project, ticket, tier3_waiver=waiver)
            except PrintGuardError as exc:
                return _record(project, ticket, blocked("safety_gate_blocked", *exc.reasons))
            tier = load_project_state(project).tier
            path = project / ProjectFiles.PRINTS_DIR / print_id / PrintFiles.STAGED_JSON
            try:
                adapter = open_adapter()
            except Exception:
                return _record(
                    project, ticket, blocked("printer_adapter_error", "Adapter unavailable.")
                )
            return dispatch_ticket(
                project,
                ticket,
                adapter,
                lambda t: atomic_write_text(path, t.model_dump_json(indent=2) + "\n"),
                lambda: adapter.start_print(
                    ticket,
                    project / ticket.plate_rel_path,
                    ack,
                    tier3_waiver=waiver,
                    project_tier=tier,
                ),
            )
    except TicketError as exc:
        return blocked(exc.code, str(exc))
    except (OSError, ValueError, ProjectError) as exc:
        return blocked("ticket_unavailable", str(exc))
