"""CircuitBreaker unit tests (canonical hashing, max attempts, oscillation, degradation)."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from harness.breaker_cli import handle_breaker_cli, register_breaker_cli
from harness.contracts import DecisionCard, LedgerEntry
from harness.guards import (
    PROJECT_CUMULATIVE_MILESTONE,
    CircuitBreaker,
    ProjectFailureCap,
    compute_state_hash,
    evaluate_human_breaker_unlock,
)
from harness.guards.circuit_breaker import ProjectBreakers
from harness.printer.local_auth import CallbackLocalAuthVerifier, LocalAuthContext
from harness.project import create_project, read_decisions, read_ledger


def test_circuit_breaker_canonical_hash_and_non_finite_rejection() -> None:
    # 1. Canonical hash stability across key order, defect order, float noise, and -0.0 (W5)
    h1 = compute_state_hash(
        {"b": 2.0, "a": 1.20001, "z": -0.0}, ["overhang", "thin_wall"], {"wall_mm": 0.41001}
    )
    h2 = compute_state_hash(
        {"a": 1.2, "b": 2.0, "z": 0.0}, ["thin_wall", "overhang"], {"wall_mm": 0.41}
    )
    assert h1 == h2

    # W5: Non-finite severity or metric values are rejected cleanly
    cb_nan = CircuitBreaker("demo", "nan_guard")
    with pytest.raises(ValueError, match="finite"):
        cb_nan.record_attempt(
            {"x": 1.0}, ["thin_wall"], {}, iteration="v001", defect_severity_score=float("nan")
        )
    with pytest.raises(ValueError, match="finite"):
        cb_nan.record_attempt(
            {"x": 1.0}, ["thin_wall"], {"hard_fail_count": float("inf")}, iteration="v001"
        )


def test_circuit_breaker_trips_at_max_attempts_ceiling() -> None:
    cb_max = CircuitBreaker("demo", "wall_fix", max_attempts=3)
    d1 = cb_max.record_attempt(
        {"wall": 0.6}, ["thin_wall"], {"hard_fail_count": 3}, iteration="v001"
    )
    assert d1.tripped is False
    d2 = cb_max.record_attempt(
        {"wall": 0.8}, ["thin_wall"], {"hard_fail_count": 2}, iteration="v002"
    )
    assert d2.tripped is False
    d3 = cb_max.record_attempt(
        {"wall": 1.0}, ["thin_wall"], {"hard_fail_count": 1}, iteration="v003"
    )
    assert d3.tripped is True
    assert d3.reason == "max_attempts_exceeded"
    assert d3.best_iteration == "v003"
    assert d3.escalation is not None
    assert {opt.label for opt in d3.escalation.options} >= {"A", "B"}


def test_circuit_breaker_detects_oscillation() -> None:
    cb_osc = CircuitBreaker("demo", "fillet_loop", max_attempts=5)
    o1 = cb_osc.record_attempt({"fillet": 2.0}, ["thin_wall"], {"min_wall": 0.4}, iteration="v001")
    o2 = cb_osc.record_attempt(
        {"fillet": 0.5}, ["overhang"], {"overhang_deg": 60.0}, iteration="v002"
    )
    o3 = cb_osc.record_attempt(
        {"fillet": 2.00001}, ["thin_wall"], {"min_wall": 0.4}, iteration="v003"
    )
    assert o1.tripped is False and o2.tripped is False
    assert o3.tripped is True
    assert o3.reason == "oscillation_detected"
    assert o3.escalation is not None
    assert o3.escalation.state_hashes[0] == o3.escalation.state_hashes[2]


def test_circuit_breaker_detects_monotonic_degradation_and_recommends_rollback() -> None:
    cb_deg = CircuitBreaker("demo", "overhang_fix", max_attempts=5)
    g1 = cb_deg.record_attempt(
        {"angle": 45},
        ["overhang"],
        {"high_risk_overhang_area_mm2": 5.0},
        iteration="v001",
        defect_severity_score=15.0,
    )
    g2 = cb_deg.record_attempt(
        {"angle": 50},
        ["overhang"],
        {"high_risk_overhang_area_mm2": 20.0},
        iteration="v002",
        defect_severity_score=30.0,
    )
    g3 = cb_deg.record_attempt(
        {"angle": 55},
        ["overhang", "floating_island"],
        {"high_risk_overhang_area_mm2": 50.0},
        iteration="v003",
        defect_severity_score=65.0,
    )
    assert g1.tripped is False and g2.tripped is False
    assert g3.tripped is True
    assert g3.reason == "monotonic_degradation"
    assert g3.rollback_recommended is True
    assert g3.best_iteration == "v001"
    assert g3.escalation is not None
    assert g3.escalation.best_iteration == "v001"
    assert len(g3.escalation.options) >= 2


def test_evaluate_human_breaker_unlock_enforces_exact_human_approval() -> None:
    trip_at = datetime(2026, 12, 10, 12, tzinfo=UTC)
    after = trip_at + timedelta(seconds=30)
    milestone = "geometry_qa:plate_a"
    trip_id = "a" * 32
    card = DecisionCard(
        id="D-APPROVAL",
        created_at=after,
        author="human",
        title="Revise wall",
        rationale="Use the agreed thickness.",
    )
    trip = LedgerEntry(
        timestamp=trip_at,
        event_type="circuit_breaker",
        project_id="demo",
        actor="mcp",
        status="blocked",
        details={"milestone": milestone, "trip_id": trip_id},
    )
    approval = LedgerEntry(
        timestamp=after,
        event_type="decision_logged",
        project_id="demo",
        actor="user",
        details={
            "decision_id": card.id,
            "author": "human",
            "breaker_milestone": milestone,
            "breaker_trip_id": trip_id,
            "breaker_option": "A",
        },
    )
    color_decision = approval.model_copy(
        update={"details": {"decision_id": card.id, "author": "human"}}
    )
    wrong_plate = approval.model_copy(
        update={"details": {**approval.details, "breaker_milestone": "geometry_qa:plate_b"}}
    )
    wrong_trip = approval.model_copy(
        update={"details": {**approval.details, "breaker_trip_id": "b" * 32}}
    )

    invalid_records = [
        ([card.model_copy(update={"created_at": trip_at})], [trip, approval]),
        ([card], [trip, approval.model_copy(update={"timestamp": trip_at})]),
        ([card], [approval, trip]),
        ([card.model_copy(update={"author": "agent"})], [trip, approval]),
        ([card], [trip, approval.model_copy(update={"actor": "mcp"})]),
        ([card.model_copy(update={"status": "superseded"})], [trip, approval]),
        ([card], [trip, color_decision]),
        ([card], [trip, wrong_plate]),
        ([card], [trip, wrong_trip]),
        ([card], [trip, approval.model_copy(update={"project_id": "other-project"})]),
        ([card], [trip]),
        ([], [trip, approval]),
        ([card, card], [trip, approval]),
        ([card], [trip, approval, color_decision]),
    ]

    for override in (None, card.id):
        for cards, ledger in invalid_records:
            assert not evaluate_human_breaker_unlock(
                project_id="demo",
                milestone=milestone,
                trip_id=trip_id,
                tripped_at=trip_at,
                decisions=cards,
                ledger_entries=ledger,
                override_decision_id=override,
            ).unlocked

        result = evaluate_human_breaker_unlock(
            project_id="demo",
            milestone=milestone,
            trip_id=trip_id,
            tripped_at=trip_at,
            decisions=[card],
            ledger_entries=[trip, approval],
            override_decision_id=override,
        )
        assert result.unlocked and result.matched_decision_id == card.id

    assert not evaluate_human_breaker_unlock(
        project_id="demo",
        milestone=milestone,
        trip_id=trip_id,
        tripped_at=None,
        decisions=[card],
        ledger_entries=[trip, approval],
    ).unlocked


def test_breaker_cli_binds_authenticated_operator_to_the_current_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    project_dir = create_project(slug="demo", goal="Test stop approvals", projects_dir=tmp_path)
    milestone = "geometry_qa:plate_a"
    breaker = CircuitBreaker(project_dir.name, milestone, max_attempts=1)
    breaker.record_attempt({"wall": 1}, ["thin_wall"], {})
    trip_id = breaker.trip_id
    assert trip_id is not None
    store = ProjectBreakers({milestone: breaker}, ProjectFailureCap(project_dir.name))
    store.save(project_dir)

    parser = argparse.ArgumentParser()
    register_breaker_cli(parser)
    assert handle_breaker_cli(parser.parse_args(["status", str(project_dir)]), None) == 0
    assert f"{milestone}  {trip_id}" in capsys.readouterr().out
    args = parser.parse_args([
        "approve", str(project_dir), "--trip-id", trip_id,
        "--option", "B", "--reason", "Change wall geometry.",
    ])

    def replace_stop(_: LocalAuthContext) -> bool:
        breaker.reset()
        breaker.record_attempt({"wall": 2}, ["thin_wall"], {})
        store.save(project_dir)
        return True

    denied = CallbackLocalAuthVerifier(lambda _: False)
    monkeypatch.setattr("harness.breaker_cli.default_local_auth_verifier", lambda: denied)
    assert handle_breaker_cli(args, None) == 2
    assert not read_decisions(project_dir)

    changed = CallbackLocalAuthVerifier(replace_stop)
    monkeypatch.setattr("harness.breaker_cli.default_local_auth_verifier", lambda: changed)
    assert handle_breaker_cli(args, None) == 2
    assert not read_decisions(project_dir)
    assert "no longer active" in capsys.readouterr().err
    assert breaker.trip_id != trip_id

    approved = CallbackLocalAuthVerifier(lambda _: True)
    monkeypatch.setattr("harness.breaker_cli.default_local_auth_verifier", lambda: approved)
    args.trip_id = breaker.trip_id
    assert handle_breaker_cli(args, None) == 0
    card, = read_decisions(project_dir)
    entry = read_ledger(project_dir)[-1]
    assert card.author == "human" and entry.actor == "user"
    assert entry.details["breaker_trip_id"] == breaker.trip_id
    assert entry.details["breaker_option"] == "B"
    assert handle_breaker_cli(args, None) == 2
    assert read_decisions(project_dir) == [card]


def test_saved_legacy_breaker_without_trip_id_has_a_stable_scoped_id() -> None:
    breaker = CircuitBreaker("demo", "geometry_qa:plate_a", max_attempts=1)
    breaker.record_attempt({"wall": 1}, ["thin_wall"], {})
    legacy = breaker.to_dict()
    del legacy["trip_id"]
    restored = CircuitBreaker.from_dict(legacy)
    assert restored.trip_id is not None
    assert restored.trip_id == CircuitBreaker.from_dict(legacy).trip_id
    other_scope = {**legacy, "milestone": "geometry_qa:plate_b"}
    assert restored.trip_id != CircuitBreaker.from_dict(other_scope).trip_id


def test_project_failure_cap_trips_at_six_across_plates_and_roundtrips() -> None:
    cap = ProjectFailureCap("demo-project")
    assert cap.max_failures == 6
    assert cap.is_tripped is False

    plates = [
        ("geometry_qa:plate_a", "v001"),
        ("geometry_qa:plate_a", "v002"),
        ("geometry_qa:plate_b", "v003"),
        ("geometry_qa:plate_b", "v004"),
        ("cad_build:plate_c", "v005"),
    ]
    for idx, (ms, ver) in enumerate(plates, start=1):
        dec = cap.record_failure(milestone=ms, iteration=ver, defect_classes=["thin_wall"])
        assert dec.tripped is False
        assert cap.cumulative_failures == idx

    d6 = cap.record_failure(
        milestone="cad_build:plate_c",
        iteration="v006",
        defect_classes=["cad_build_failed"],
    )
    assert d6.tripped is True
    assert d6.reason == "project_failure_cap_exceeded"
    assert d6.attempt_number == 6
    assert d6.escalation is not None
    assert d6.escalation.milestone == PROJECT_CUMULATIVE_MILESTONE
    assert {opt.label for opt in d6.escalation.options} >= {"A", "B"}
    assert cap.is_tripped is True
    assert cap.tripped_at is not None

    # Serialization round-trip preserves tripped state and failure history
    restored = ProjectFailureCap.from_dict(cap.to_dict())
    assert restored.is_tripped is True
    assert restored.cumulative_failures == 6
    assert restored.tripped_at == cap.tripped_at
    assert restored.trip_id == cap.trip_id
    assert len(restored.failed_milestones) == 6
    restored.record_failure(milestone="cad_build:plate_d", iteration="v007")
    assert restored.to_dict() == cap.to_dict()

    restored.reset()
    assert restored.is_tripped is False
    assert restored.cumulative_failures == 0
    assert restored.failed_milestones == []


def test_tripped_circuit_breaker_stays_sticky_on_passed_and_failed_attempts() -> None:
    """Once tripped, neither passed=True nor passed=False may clear trip state before reset()."""
    cb = CircuitBreaker("demo", "geometry_qa:plate_a", max_attempts=3)
    cb.record_attempt({"wall": 0.6}, ["thin_wall"], {"hard_fail_count": 3}, iteration="v001")
    cb.record_attempt({"wall": 0.7}, ["thin_wall"], {"hard_fail_count": 2}, iteration="v002")
    d3 = cb.record_attempt({"wall": 0.8}, ["thin_wall"], {"hard_fail_count": 1}, iteration="v003")
    assert d3.tripped is True
    assert d3.reason == "max_attempts_exceeded"
    tripped_at_orig = cb.tripped_at
    assert tripped_at_orig is not None
    orig_esc = cb.last_escalation
    assert orig_esc is not None

    # Recording a passing attempt on another/older iteration MUST NOT clear the tripped state!
    d_pass = cb.record_attempt({"wall": 2.0}, [], {}, iteration="v004", passed=True)
    assert d_pass.tripped is True
    assert d_pass.reason == "max_attempts_exceeded"
    assert d_pass.escalation is not None
    assert cb.is_tripped is True
    assert cb.tripped_reason == "max_attempts_exceeded"
    assert cb.tripped_at == tripped_at_orig
    assert cb.last_escalation == orig_esc
    assert cb.best_snapshot is not None and cb.best_snapshot.iteration == "v003"

    # Subsequent failing attempt also stays sticky with the active trip state
    d_fail = cb.record_attempt(
        {"wall": 0.9}, ["overhang"], {"hard_fail_count": 1}, iteration="v005", passed=False
    )
    assert d_fail.tripped is True
    assert d_fail.reason == "max_attempts_exceeded"
    assert cb.is_tripped is True
    assert cb.tripped_at == tripped_at_orig

    # Explicit reset() clears the breaker cleanly
    cb.reset()
    assert cb.is_tripped is False
    assert cb.tripped_reason == "ok"
    assert cb.tripped_at is None
    assert cb.last_escalation is None
