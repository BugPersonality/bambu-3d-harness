"""Local operator approval for a specific CAD repair stop."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from harness.contracts import DecisionCard, EscalationOption, LedgerEntry
from harness.guards.circuit_breaker import (
    PROJECT_CUMULATIVE_MILESTONE,
    CircuitBreaker,
    ProjectBreakers,
    ProjectFailureCap,
    evaluate_human_breaker_unlock,
)
from harness.io_atomic import flock_directory
from harness.printer.local_auth import (
    LocalAuthContext,
    LocalAuthVerifier,
    default_local_auth_verifier,
)
from harness.project import (
    append_decision,
    append_ledger,
    read_decisions,
    read_ledger,
    resolve_project_dir,
)


def _active_breakers(project_dir: Path) -> dict[str, CircuitBreaker | ProjectFailureCap]:
    store = ProjectBreakers.load(project_dir)
    breakers: dict[str, CircuitBreaker | ProjectFailureCap] = {
        **store.milestones,
        PROJECT_CUMULATIVE_MILESTONE: store.failure_cap,
    }
    return {milestone: breaker for milestone, breaker in breakers.items() if breaker.is_tripped}


def _find_trip(
    project_dir: Path, trip_id: str, option: str
) -> tuple[str, datetime, EscalationOption]:
    for milestone, breaker in _active_breakers(project_dir).items():
        if breaker.trip_id != trip_id:
            continue
        escalation = breaker.last_escalation
        if (
            breaker.tripped_at is None
            or escalation is None
            or escalation.project_id != project_dir.name
            or escalation.milestone != milestone
        ):
            raise ValueError(f"Trip {trip_id} is missing the escalation needed for approval.")
        for choice in escalation.options:
            if choice.label == option:
                return milestone, breaker.tripped_at, choice
        raise ValueError(f"Option {option!r} is unavailable for trip {trip_id}.")
    raise ValueError(f"Trip {trip_id!r} is no longer active. Run `harness breaker status` again.")


def authorize_breaker_resume(
    project_dir: Path,
    *,
    trip_id: str,
    option: str,
    rationale: str,
    auth_verifier: LocalAuthVerifier | None = None,
) -> DecisionCard:
    """Record one decision after operator authentication and a locked recheck of the stop."""
    rationale = rationale.strip()
    if not rationale:
        raise ValueError("Give the reason for resuming CAD repair.")
    trip = _find_trip(project_dir, trip_id, option)
    milestone, tripped_at, choice = trip
    verifier = auth_verifier if auth_verifier is not None else default_local_auth_verifier()
    auth = verifier.verify(
        LocalAuthContext(
            action="Resume CAD repair",
            project_id=project_dir.name,
            summary=f"{milestone} / {trip_id[:12]} / Option {option}: {choice.title}",
        )
    )
    if not auth.approved or auth.status != "approved":
        raise ValueError(f"Operator approval failed. {auth.reason}")

    with flock_directory(project_dir):
        if _find_trip(project_dir, trip_id, option) != trip:
            raise ValueError("The active stop changed during approval. Review its current options.")
        decisions = read_decisions(project_dir)
        ledger = read_ledger(project_dir)
        prior = evaluate_human_breaker_unlock(
            project_id=project_dir.name,
            milestone=milestone,
            tripped_at=tripped_at,
            trip_id=trip_id,
            decisions=decisions,
            ledger_entries=ledger,
        )
        if prior.unlocked:
            raise ValueError(f"Trip {trip_id} already has approval {prior.matched_decision_id}.")
        card = DecisionCard(
            id=f"D-RESUME-{uuid4().hex}",
            author="human",
            category="workflow",
            title=f"Resume {milestone}: Option {option} — {choice.title}",
            rationale=rationale,
        )
        entry = LedgerEntry(
            event_type="decision_logged",
            project_id=project_dir.name,
            actor="user",
            summary=f"[{card.id}] {card.title}",
            details={
                "decision_id": card.id,
                "category": card.category,
                "author": card.author,
                "breaker_trip_id": trip_id,
                "breaker_milestone": milestone,
                "breaker_option": option,
            },
        )
        check = evaluate_human_breaker_unlock(
            project_id=project_dir.name,
            milestone=milestone,
            tripped_at=tripped_at,
            trip_id=trip_id,
            decisions=[*decisions, card],
            ledger_entries=[*ledger, entry],
            override_decision_id=card.id,
        )
        if not check.unlocked:
            raise ValueError(check.rejection_reason)
        append_decision(project_dir, card, record_ledger=False)
        append_ledger(project_dir, entry)
        return card


def register_breaker_cli(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="breaker_cmd", required=True)
    status = commands.add_parser("status", help="List active stops and the available options.")
    status.add_argument("project", help="Project ID or project directory.")
    approve = commands.add_parser("approve", help="Approve one stop using macOS authentication.")
    approve.add_argument("project", help="Project ID or project directory.")
    approve.add_argument("--trip-id", required=True, help="Current stop ID from breaker status.")
    approve.add_argument("--option", required=True, choices=("A", "B", "C"))
    approve.add_argument("--reason", required=True, help="Explain why CAD repair can resume.")


def handle_breaker_cli(args: argparse.Namespace, repo_root: Path | None) -> int:
    try:
        project_dir = resolve_project_dir(args.project, repo_root=repo_root)
        if args.breaker_cmd == "status":
            with flock_directory(project_dir):
                active = _active_breakers(project_dir)
                decisions = read_decisions(project_dir) if active else []
                ledger = read_ledger(project_dir) if active else []
            if not active:
                print("No active CAD repair stops.")
            for milestone, breaker in sorted(active.items()):
                print(f"{milestone}  {breaker.trip_id or 'missing stop ID'}")
                escalation = breaker.last_escalation
                if escalation is not None:
                    print(escalation.summary)
                    for option in escalation.options:
                        print(f"  {option.label}. {option.title}. {option.description}")
                approval = evaluate_human_breaker_unlock(
                    project_id=project_dir.name,
                    milestone=milestone,
                    tripped_at=breaker.tripped_at,
                    trip_id=breaker.trip_id,
                    decisions=decisions,
                    ledger_entries=ledger,
                )
                if approval.unlocked:
                    print(f"  Approved for the next CAD attempt ({approval.matched_decision_id}).")
        else:
            card = authorize_breaker_resume(
                project_dir, trip_id=args.trip_id, option=args.option, rationale=args.reason
            )
            print(f"Recorded {card.id} for stop {args.trip_id}. Retry the CAD build to continue.")
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0
