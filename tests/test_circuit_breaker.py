"""CircuitBreaker unit tests (canonical hashing, max attempts, oscillation, degradation)."""

from __future__ import annotations

import pytest

from harness.guards import CircuitBreaker, compute_state_hash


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
