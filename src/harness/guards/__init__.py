"""Safety guards: LOCKED-iteration guard, fail-closed review guard, circuit breaker, print guard."""

from harness.guards.circuit_breaker import (
    AttemptSnapshot,
    CircuitBreaker,
    CircuitBreakerDecision,
    compute_defect_severity,
    compute_state_hash,
)
from harness.guards.lock_guard import (
    LockCheckResult,
    LockViolationError,
    assert_path_unlocked,
    check_path_lock,
    evaluate_pre_tool_lock,
    find_enclosing_project_dir,
)
from harness.guards.print_guard import (
    PrintGuardError,
    build_air_quality_advisory,
    stage_ams_dry,
    stage_print_job,
    validate_ams_drying,
    verify_print_execution,
)
from harness.guards.review_guard import (
    ReviewGuardError,
    log_review,
    verify_review_evidence,
)

__all__ = [
    "AttemptSnapshot",
    "CircuitBreaker",
    "CircuitBreakerDecision",
    "LockCheckResult",
    "LockViolationError",
    "PrintGuardError",
    "ReviewGuardError",
    "assert_path_unlocked",
    "build_air_quality_advisory",
    "check_path_lock",
    "compute_defect_severity",
    "compute_state_hash",
    "evaluate_pre_tool_lock",
    "find_enclosing_project_dir",
    "log_review",
    "stage_ams_dry",
    "stage_print_job",
    "validate_ams_drying",
    "verify_print_execution",
    "verify_review_evidence",
]
