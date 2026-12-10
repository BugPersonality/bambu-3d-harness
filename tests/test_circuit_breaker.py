"""CircuitBreaker unit tests (canonical hashing, max attempts, oscillation, degradation)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from harness.contracts import DecisionCard, LedgerEntry
from harness.guards import (
    PROJECT_CUMULATIVE_MILESTONE,
    CircuitBreaker,
    ProjectFailureCap,
    compute_state_hash,
    evaluate_human_breaker_unlock,
)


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


def test_evaluate_human_breaker_unlock_enforces_timestamp_and_human_author() -> None:
    t_trip = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
    t_before = t_trip - timedelta(seconds=30)
    t_after = t_trip + timedelta(seconds=30)
    ms = "geometry_qa:plate_a"

    trip_entry = LedgerEntry(
        timestamp=t_trip,
        event_type="circuit_breaker",
        project_id="demo",
        actor="mcp",
        status="blocked",
        details={"milestone": ms, "reason": "max_attempts_exceeded"},
    )
    stale_human_card = DecisionCard(
        id="D-001",
        created_at=t_before,
        author="human",
        title="Intake constraint",
        rationale="Pre-trip human decision.",
    )
    stale_human_ledger = LedgerEntry(
        timestamp=t_before,
        event_type="decision_logged",
        project_id="demo",
        actor="user",
        details={"decision_id": "D-001", "author": "human"},
    )
    equal_ts_human_card = DecisionCard(
        id="D-EQ",
        created_at=t_trip,
        author="human",
        title="Same-timestamp decision",
        rationale="Not strictly after tripped_at.",
    )
    post_agent_card = DecisionCard(
        id="D-002",
        created_at=t_after,
        author="agent",
        title="Agent self-override attempt",
        rationale="Logged via model-visible MCP log_decision.",
    )
    post_agent_ledger = LedgerEntry(
        timestamp=t_after,
        event_type="decision_logged",
        project_id="demo",
        actor="mcp",
        details={"decision_id": "D-002", "author": "agent"},
    )
    mismatched_actor_card = DecisionCard(
        id="D-MISMATCH",
        created_at=t_after,
        author="human",
        title="Mismatched actor",
        rationale="Card claims human but ledger says mcp.",
    )
    mismatched_actor_ledger = LedgerEntry(
        timestamp=t_after,
        event_type="decision_logged",
        project_id="demo",
        actor="mcp",
        details={"decision_id": "D-MISMATCH", "author": "human"},
    )

    # 1. Stale pre-trip human decision is rejected both implicitly and via override_decision_id
    r_stale_auto = evaluate_human_breaker_unlock(
        milestone=ms,
        tripped_at=t_trip,
        decisions=[stale_human_card],
        ledger_entries=[stale_human_ledger, trip_entry],
    )
    assert r_stale_auto.unlocked is False
    assert r_stale_auto.rejection_reason is not None

    r_stale_explicit = evaluate_human_breaker_unlock(
        milestone=ms,
        tripped_at=t_trip,
        decisions=[stale_human_card],
        ledger_entries=[stale_human_ledger, trip_entry],
        override_decision_id="D-001",
    )
    assert r_stale_explicit.unlocked is False
    assert r_stale_explicit.rejection_reason is not None
    assert "predates" in r_stale_explicit.rejection_reason

    # 2. Equal timestamp (not strictly >) is rejected
    r_equal = evaluate_human_breaker_unlock(
        milestone=ms,
        tripped_at=t_trip,
        decisions=[equal_ts_human_card],
        ledger_entries=[trip_entry],
        override_decision_id="D-EQ",
    )
    assert r_equal.unlocked is False

    # 3. Post-trip agent-authored decision cannot self-reset the breaker
    r_agent_auto = evaluate_human_breaker_unlock(
        milestone=ms,
        tripped_at=t_trip,
        decisions=[stale_human_card, post_agent_card],
        ledger_entries=[stale_human_ledger, trip_entry, post_agent_ledger],
    )
    assert r_agent_auto.unlocked is False
    assert r_agent_auto.rejection_reason is not None
    assert "agent-authored" in r_agent_auto.rejection_reason

    r_agent_explicit = evaluate_human_breaker_unlock(
        milestone=ms,
        tripped_at=t_trip,
        decisions=[post_agent_card],
        ledger_entries=[trip_entry, post_agent_ledger],
        override_decision_id="D-002",
    )
    assert r_agent_explicit.unlocked is False
    assert r_agent_explicit.rejection_reason is not None
    assert "agent-authored" in r_agent_explicit.rejection_reason

    # 4. Card claiming author='human' but logged with non-human ledger actor='mcp' is rejected
    r_mismatch = evaluate_human_breaker_unlock(
        milestone=ms,
        tripped_at=t_trip,
        decisions=[mismatched_actor_card],
        ledger_entries=[trip_entry, mismatched_actor_ledger],
        override_decision_id="D-MISMATCH",
    )
    assert r_mismatch.unlocked is False
    assert r_mismatch.rejection_reason is not None
    assert "non-human" in r_mismatch.rejection_reason

    # 5. Missing tripped_at without a ledger trip event fails closed
    post_human_card = DecisionCard(
        id="D-003",
        created_at=t_after,
        author="human",
        title="Human chose Option A",
        rationale="Approved wall thickening after reviewing 3D Studio.",
    )
    post_human_ledger = LedgerEntry(
        timestamp=t_after,
        event_type="decision_logged",
        project_id="demo",
        actor="user",
        details={"decision_id": "D-003", "author": "human"},
    )
    r_missing_ts = evaluate_human_breaker_unlock(
        milestone=ms,
        tripped_at=None,
        decisions=[post_human_card],
        ledger_entries=[post_human_ledger],
    )
    assert r_missing_ts.unlocked is False

    # 6. Genuine post-trip human decision unlocks both implicitly and explicitly
    r_ok_auto = evaluate_human_breaker_unlock(
        milestone=ms,
        tripped_at=t_trip,
        decisions=[stale_human_card, post_agent_card, post_human_card],
        ledger_entries=[stale_human_ledger, trip_entry, post_agent_ledger, post_human_ledger],
    )
    assert r_ok_auto.unlocked is True
    assert r_ok_auto.matched_decision_id == "D-003"

    r_ok_explicit = evaluate_human_breaker_unlock(
        milestone=ms,
        tripped_at=t_trip,
        decisions=[post_human_card],
        ledger_entries=[trip_entry, post_human_ledger],
        override_decision_id="D-003",
    )
    assert r_ok_explicit.unlocked is True
    assert r_ok_explicit.matched_decision_id == "D-003"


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
    assert len(restored.failed_milestones) == 6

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
