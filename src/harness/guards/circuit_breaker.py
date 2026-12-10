"""Autonomous repair circuit breaker with oscillation & monotonic degradation detection.

Prevents runaway CAD/DfAM repair loops via three mechanical stops:
1. Hard ceiling: ``max_attempts = 3`` per milestone
2. Oscillation detection: canonical SHA-256 of ``(params, sorted(defect_classes), rounded_metrics)``
   catches ``State A -> State B -> State A`` cycles or repeated identical error signatures
3. Monotonic degradation detection: 2 consecutive edits that strictly worsen defect
   severity trigger immediate rollback recommendation to the best snapshot + an
   ``EscalationPacket`` presenting concrete ``A / B`` trade-off options.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, ValidationError

from harness.config import (
    CIRCUIT_BREAKER_MAX_ATTEMPTS,
    CIRCUIT_BREAKER_MONOTONIC_WORSEN_LIMIT,
    CIRCUIT_BREAKER_PROJECT_FAILURE_CAP,
)
from harness.contracts import (
    DecisionCard,
    EscalationOption,
    EscalationPacket,
    HarnessModel,
    LedgerEntry,
    VersionTag,
    utc_now,
)
from harness.io_atomic import atomic_write_text

_PART_TAG_SANITIZE_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9_-]+")
HUMAN_DECISION_ACTORS: Final[frozenset[str]] = frozenset({"user", "human"})
PROJECT_CUMULATIVE_MILESTONE: Final[str] = "project_cumulative"

CircuitBreakerTripReason = Literal[
    "max_attempts_exceeded",
    "oscillation_detected",
    "monotonic_degradation",
    "project_failure_cap_exceeded",
]
CircuitBreakerReason = Literal[
    "ok",
    "max_attempts_exceeded",
    "oscillation_detected",
    "monotonic_degradation",
    "project_failure_cap_exceeded",
]


def _to_utc(dt: datetime) -> datetime:
    """Normalize a datetime to timezone-aware UTC for safe monotonic comparisons."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def format_scoped_milestone(milestone: str, part_tag: str | None = None) -> str:
    """Return ``milestone`` scoped to an optional ``part_tag`` (e.g. ``geometry_qa:plate_a``)."""
    base = milestone.strip()
    if part_tag is None or not part_tag.strip():
        return base
    clean = _PART_TAG_SANITIZE_RE.sub("_", part_tag.strip().lower()).strip("_")
    if not clean:
        return base
    return f"{base}:{clean[:48]}"

_SEVERITY_METRIC_KEYS: Final[frozenset[str]] = frozenset(
    {
        "defect_count",
        "hard_fail_count",
        "warn_count",
        "floating_island_count",
        "non_manifold_edges",
        "interference_volume_mm3",
        "high_risk_overhang_area_mm2",
        "thin_wall_fail_count",
    }
)


def _canonicalize_value(value: Any, *, precision: int) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float value not allowed in circuit breaker: {value!r}")
        rounded = round(value, precision)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(value, int):
        return value
    if isinstance(value, str) or value is None:
        return value
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize_value(v, precision=precision)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(item, precision=precision) for item in value]
    if isinstance(value, (set, frozenset)):
        canon_items = [_canonicalize_value(item, precision=precision) for item in value]
        return sorted(canon_items, key=lambda x: json.dumps(x, sort_keys=True))
    return str(value)


def compute_state_hash(
    params: Mapping[str, Any],
    defect_classes: Sequence[str],
    metrics: Mapping[str, Any],
    *,
    precision: int = 3,
) -> str:
    """Compute canonical SHA-256 over ``(params, sorted(defect_classes), rounded_metrics)``."""
    canonical_defects = sorted({d.strip().lower() for d in defect_classes if d.strip()})
    payload = {
        "params": _canonicalize_value(params, precision=precision),
        "defect_classes": canonical_defects,
        "metrics": _canonicalize_value(metrics, precision=precision),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_defect_severity(
    defect_classes: Sequence[str],
    metrics: Mapping[str, Any],
) -> float:
    """Derive a comparable non-negative scalar defect severity score when none is provided."""
    unique_defects = {d.strip().lower() for d in defect_classes if d.strip()}
    score = float(len(unique_defects)) * 10.0
    for key, val in metrics.items():
        if (
            key in _SEVERITY_METRIC_KEYS
            and isinstance(val, (int, float))
            and not isinstance(val, bool)
        ):
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Non-finite metric {key!r}={val!r} in circuit breaker")
            score += max(0.0, fval)
    return round(score, 4)


class AttemptSnapshot(HarnessModel):
    """Recorded state for a single autonomous repair attempt."""

    attempt_number: int = Field(ge=1)
    iteration: VersionTag | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    defect_classes: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    defect_severity_score: float = Field(ge=0.0)
    state_hash: str
    error_signature: str | None = None
    passed: bool = False


class CircuitBreakerDecision(HarnessModel):
    """Decision returned after recording an attempt in ``CircuitBreaker``."""

    tripped: bool
    reason: CircuitBreakerReason = "ok"
    attempt_number: int = Field(ge=1)
    state_hash: str
    best_iteration: VersionTag | None = None
    best_attempt_number: int | None = None
    rollback_recommended: bool = False
    escalation: EscalationPacket | None = None


class CircuitBreakerState(HarnessModel):
    """JSON-serializable persistence snapshot of a ``CircuitBreaker`` instance."""

    schema_version: str = "1.0"
    project_id: str = Field(min_length=1)
    milestone: str = Field(min_length=1)
    max_attempts: int = Field(default=CIRCUIT_BREAKER_MAX_ATTEMPTS, ge=1)
    monotonic_worsen_limit: int = Field(default=CIRCUIT_BREAKER_MONOTONIC_WORSEN_LIMIT, ge=1)
    metric_precision: int = Field(default=3, ge=0)
    history: list[AttemptSnapshot] = Field(default_factory=list)
    tripped: bool = False
    tripped_reason: CircuitBreakerReason = "ok"
    tripped_at: datetime | None = None
    last_escalation: EscalationPacket | None = None


class ProjectFailureCapState(HarnessModel):
    """JSON-serializable persistence snapshot of cross-plate cumulative project failures."""

    schema_version: str = "1.0"
    project_id: str = Field(min_length=1)
    max_failures: int = Field(default=CIRCUIT_BREAKER_PROJECT_FAILURE_CAP, ge=1)
    cumulative_failures: int = Field(default=0, ge=0)
    failed_milestones: list[str] = Field(default_factory=list)
    failed_iterations: list[str] = Field(default_factory=list)
    state_hashes: list[str] = Field(default_factory=list)
    tripped: bool = False
    tripped_at: datetime | None = None
    last_escalation: EscalationPacket | None = None


class ProjectFailureCap:
    """Cross-plate cumulative failure cap preventing unbounded retries across ``part_tag``s."""

    def __init__(
        self,
        project_id: str,
        *,
        max_failures: int = CIRCUIT_BREAKER_PROJECT_FAILURE_CAP,
    ) -> None:
        if max_failures < 1:
            raise ValueError("max_failures must be >= 1")
        self.project_id = project_id
        self.max_failures = max_failures
        self._cumulative_failures: int = 0
        self._failed_milestones: list[str] = []
        self._failed_iterations: list[str] = []
        self._state_hashes: list[str] = []
        self._tripped: bool = False
        self._tripped_at: datetime | None = None
        self._last_escalation: EscalationPacket | None = None

    @property
    def cumulative_failures(self) -> int:
        """Return total cross-plate failed attempts since the last human decision reset."""
        return self._cumulative_failures

    @property
    def failed_milestones(self) -> list[str]:
        """Return a shallow copy of failed milestone keys in chronological order."""
        return list(self._failed_milestones)

    @property
    def failed_iterations(self) -> list[str]:
        """Return a shallow copy of failed iteration tags in chronological order."""
        return list(self._failed_iterations)

    @property
    def is_tripped(self) -> bool:
        """Return True when the cross-plate cumulative failure cap is currently tripped."""
        return self._tripped

    @property
    def tripped_reason(self) -> CircuitBreakerReason:
        """Return ``'project_failure_cap_exceeded'`` when tripped, else ``'ok'``."""
        return "project_failure_cap_exceeded" if self._tripped else "ok"

    @property
    def tripped_at(self) -> datetime | None:
        """Return UTC timestamp of the active cumulative-cap trip, or ``None``."""
        return self._tripped_at

    @property
    def last_escalation(self) -> EscalationPacket | None:
        """Return the ``EscalationPacket`` for the active cumulative-cap trip, or ``None``."""
        return self._last_escalation

    def reset(self) -> None:
        """Reset cross-plate cumulative failure tracking after a verified human decision."""
        self._cumulative_failures = 0
        self._failed_milestones.clear()
        self._failed_iterations.clear()
        self._state_hashes.clear()
        self._tripped = False
        self._tripped_at = None
        self._last_escalation = None

    def to_state(self) -> ProjectFailureCapState:
        """Return a validated :class:`ProjectFailureCapState` snapshot."""
        return ProjectFailureCapState(
            project_id=self.project_id,
            max_failures=self.max_failures,
            cumulative_failures=self._cumulative_failures,
            failed_milestones=list(self._failed_milestones),
            failed_iterations=list(self._failed_iterations),
            state_hashes=list(self._state_hashes),
            tripped=self._tripped,
            tripped_at=self._tripped_at,
            last_escalation=(
                self._last_escalation.model_copy(deep=True)
                if self._last_escalation is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize cross-plate failure cap state to a JSON-safe dict."""
        return self.to_state().model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProjectFailureCap:
        """Reconstruct a :class:`ProjectFailureCap` from a serialized dictionary."""
        state = ProjectFailureCapState.model_validate(data)
        cap = cls(project_id=state.project_id, max_failures=state.max_failures)
        cap._cumulative_failures = state.cumulative_failures
        cap._failed_milestones = list(state.failed_milestones)
        cap._failed_iterations = list(state.failed_iterations)
        cap._state_hashes = list(state.state_hashes)
        cap._tripped = bool(state.tripped)
        cap._tripped_at = state.tripped_at
        cap._last_escalation = (
            state.last_escalation.model_copy(deep=True)
            if state.last_escalation is not None
            else None
        )
        return cap

    def record_failure(
        self,
        *,
        milestone: str,
        iteration: VersionTag | None = None,
        defect_classes: Sequence[str] = (),
        state_hash: str = "",
    ) -> CircuitBreakerDecision:
        """Record one failed attempt across any plate/milestone and enforce the project cap."""
        self._cumulative_failures += 1
        clean_ms = milestone.strip() or PROJECT_CUMULATIVE_MILESTONE
        self._failed_milestones.append(clean_ms)
        if iteration is not None:
            self._failed_iterations.append(iteration)

        resolved_hash = state_hash.strip() or compute_state_hash(
            {"milestone": clean_ms, "cumulative_failures": self._cumulative_failures},
            defect_classes,
            {},
        )
        self._state_hashes.append(resolved_hash)

        if self._cumulative_failures >= self.max_failures:
            unique_milestones = sorted(set(self._failed_milestones))
            defects_text = (
                ", ".join(sorted({d.strip() for d in defect_classes if d.strip()}))
                or "recurring cross-plate failures"
            )
            summary = (
                f"Reached cross-plate project cumulative failure cap of {self.max_failures} "
                f"failed attempts ({self._cumulative_failures} total across "
                f"{', '.join(unique_milestones)}; latest: {defects_text}). "
                "Human decision required before further autonomous CAD retries."
            )
            options = [
                EscalationOption(
                    label="A",
                    title="Review all failing plates in 3D Studio and pick one root redesign",
                    description=(
                        "Pause multi-plate churn, inspect the failing plates together, and "
                        "record a human design decision to reset the cross-plate failure budget."
                    ),
                    tradeoff="Requires explicit human direction before further CAD builds.",
                ),
                EscalationOption(
                    label="B",
                    title="Simplify multi-plate layout or consolidate into fewer parts",
                    description=(
                        "Reduce part count/constraints across plates or accept a fast 10-minute "
                        "fit-test coupon on the highest-risk joint first."
                    ),
                    tradeoff="Smaller immediate scope in exchange for faster verified progress.",
                ),
            ]
            escalation = EscalationPacket(
                project_id=self.project_id,
                milestone=PROJECT_CUMULATIVE_MILESTONE,
                reason="project_failure_cap_exceeded",
                attempts_count=self._cumulative_failures,
                best_iteration=None,
                state_hashes=list(self._state_hashes),
                summary=summary,
                options=options,
            )
            was_tripped = self._tripped
            self._tripped = True
            if not was_tripped or self._tripped_at is None:
                self._tripped_at = utc_now()
            self._last_escalation = escalation
            return CircuitBreakerDecision(
                tripped=True,
                reason="project_failure_cap_exceeded",
                attempt_number=self._cumulative_failures,
                state_hash=resolved_hash,
                best_iteration=None,
                best_attempt_number=None,
                rollback_recommended=False,
                escalation=escalation,
            )

        return CircuitBreakerDecision(
            tripped=False,
            reason="ok",
            attempt_number=self._cumulative_failures,
            state_hash=resolved_hash,
            best_iteration=None,
            best_attempt_number=None,
            rollback_recommended=False,
            escalation=None,
        )


@dataclass(frozen=True)
class BreakerUnlockCheck:
    """Outcome of checking whether a verified post-trip human decision unlocks a breaker."""

    unlocked: bool
    matched_decision_id: str | None = None
    rejection_reason: str | None = None


def evaluate_human_breaker_unlock(
    *,
    milestone: str,
    tripped_at: datetime | None,
    decisions: Sequence[DecisionCard],
    ledger_entries: Sequence[LedgerEntry],
    override_decision_id: str | None = None,
) -> BreakerUnlockCheck:
    """Verify whether a strictly post-trip, human-authored decision unlocks a tripped breaker.

    Security invariants (fail-closed):
    1. Every unlocking decision MUST have ``timestamp > tripped_at`` (strictly newer than the
       trip, and strictly after the latest ``circuit_breaker`` ledger entry for ``milestone``).
    2. Agent-authored decisions (``DecisionCard.author != 'human'`` or non-human ledger
       ``actor`` such as ``'mcp'`` / ``'harness'``) NEVER unlock a tripped breaker.
    3. When ``override_decision_id`` is explicitly provided, that specific ID must satisfy (1)
       and (2); invalid, stale, or agent-authored override IDs stay blocked.
    """
    last_trip_idx = -1
    last_trip_ts: datetime | None = None
    for idx, le in enumerate(ledger_entries):
        if (
            le.event_type == "circuit_breaker"
            and str(le.details.get("milestone", "")) == milestone
        ):
            last_trip_idx = idx
            last_trip_ts = _to_utc(le.timestamp)

    effective_tripped_at: datetime | None = None
    if tripped_at is not None and last_trip_ts is not None:
        effective_tripped_at = max(_to_utc(tripped_at), last_trip_ts)
    elif tripped_at is not None:
        effective_tripped_at = _to_utc(tripped_at)
    elif last_trip_ts is not None:
        effective_tripped_at = last_trip_ts

    if effective_tripped_at is None:
        return BreakerUnlockCheck(
            unlocked=False,
            rejection_reason="Tripped breaker is missing tripped_at timestamp (fail-closed).",
        )

    cards_by_id: dict[str, list[DecisionCard]] = {}
    for card in decisions:
        cards_by_id.setdefault(card.id, []).append(card)

    ledger_by_id: dict[str, list[tuple[int, LedgerEntry]]] = {}
    unidentified_ledger: list[tuple[int, LedgerEntry]] = []
    for idx, le in enumerate(ledger_entries):
        if le.event_type != "decision_logged":
            continue
        raw_did = le.details.get("decision_id")
        clean_did = raw_did.strip() if isinstance(raw_did, str) and raw_did.strip() else None
        if clean_did is not None:
            ledger_by_id.setdefault(clean_did, []).append((idx, le))
        else:
            unidentified_ledger.append((idx, le))

    def _is_human_ledger_entry(le: LedgerEntry) -> bool:
        actor_ok = le.actor.strip().lower() in HUMAN_DECISION_ACTORS
        detail_author = le.details.get("author")
        author_ok = detail_author is None or str(detail_author).strip().lower() == "human"
        return actor_ok and author_ok

    def _is_post_trip_ledger_entry(idx: int, le: LedgerEntry) -> bool:
        return _to_utc(le.timestamp) > effective_tripped_at and (
            last_trip_idx < 0 or idx > last_trip_idx
        )

    def _check_one_id(did: str) -> tuple[bool, str]:
        cards = cards_by_id.get(did, [])
        ledgers = ledger_by_id.get(did, [])
        if not cards and not ledgers:
            return (
                False,
                f"Decision {did!r} was not found in decisions.jsonl or ledger.jsonl.",
            )

        if cards:
            human_cards = [c for c in cards if c.author == "human"]
            if not human_cards:
                return (
                    False,
                    f"Decision {did!r} is agent-authored; only a human decision can unlock "
                    "a tripped CircuitBreaker.",
                )
            post_trip_cards = [
                c for c in human_cards if _to_utc(c.created_at) > effective_tripped_at
            ]
            if not post_trip_cards:
                return (
                    False,
                    f"Decision {did!r} predates the CircuitBreaker trip (timestamp <= tripped_at); "
                    "record a new post-trip human decision.",
                )
            if ledgers:
                human_ledgers = [(idx, le) for idx, le in ledgers if _is_human_ledger_entry(le)]
                if not human_ledgers:
                    return (
                        False,
                        f"Decision {did!r} ledger actor is non-human; only a human decision "
                        "can unlock a tripped CircuitBreaker.",
                    )
                post_trip_ledgers = [
                    (idx, le)
                    for idx, le in human_ledgers
                    if _is_post_trip_ledger_entry(idx, le)
                ]
                if not post_trip_ledgers:
                    return (
                        False,
                        f"Decision {did!r} ledger entry predates the CircuitBreaker trip "
                        "(timestamp <= tripped_at); record a new post-trip human decision.",
                    )
            return True, ""

        # Ledger-only decision record (no DecisionCard in decisions.jsonl)
        human_ledgers = [(idx, le) for idx, le in ledgers if _is_human_ledger_entry(le)]
        if not human_ledgers:
            return (
                False,
                f"Decision {did!r} ledger actor is non-human; only a human decision can unlock "
                "a tripped CircuitBreaker.",
            )
        post_trip_ledgers = [
            (idx, le) for idx, le in human_ledgers if _is_post_trip_ledger_entry(idx, le)
        ]
        if not post_trip_ledgers:
            return (
                False,
                f"Decision {did!r} predates the CircuitBreaker trip (timestamp <= tripped_at); "
                "record a new post-trip human decision.",
            )
        return True, ""

    clean_override = (
        override_decision_id.strip()
        if isinstance(override_decision_id, str) and override_decision_id.strip()
        else None
    )
    if clean_override is not None:
        ok, reason = _check_one_id(clean_override)
        return BreakerUnlockCheck(
            unlocked=ok,
            matched_decision_id=clean_override if ok else None,
            rejection_reason=None if ok else reason,
        )

    saw_post_trip_agent_decision = False
    saw_stale_human_decision = False
    for did in sorted(set(cards_by_id.keys()) | set(ledger_by_id.keys())):
        ok, _ = _check_one_id(did)
        if ok:
            return BreakerUnlockCheck(unlocked=True, matched_decision_id=did)
        cards = cards_by_id.get(did, [])
        ledgers = ledger_by_id.get(did, [])
        if any(c.author == "human" for c in cards) or any(
            _is_human_ledger_entry(le) for _, le in ledgers
        ):
            saw_stale_human_decision = True
        if any(_to_utc(c.created_at) > effective_tripped_at for c in cards) or any(
            _is_post_trip_ledger_entry(idx, le) for idx, le in ledgers
        ):
            saw_post_trip_agent_decision = True

    for idx, le in unidentified_ledger:
        if _is_human_ledger_entry(le) and _is_post_trip_ledger_entry(idx, le):
            return BreakerUnlockCheck(unlocked=True, matched_decision_id=None)
        if _is_post_trip_ledger_entry(idx, le) and not _is_human_ledger_entry(le):
            saw_post_trip_agent_decision = True

    if saw_post_trip_agent_decision:
        return BreakerUnlockCheck(
            unlocked=False,
            rejection_reason=(
                "Only agent-authored decisions exist after the CircuitBreaker trip; "
                "a human decision (author='human', actor='user') is required to unlock."
            ),
        )
    if saw_stale_human_decision:
        return BreakerUnlockCheck(
            unlocked=False,
            rejection_reason=(
                "Existing human decisions predate the CircuitBreaker trip "
                "(timestamp <= tripped_at); a new post-trip human decision is required."
            ),
        )
    return BreakerUnlockCheck(
        unlocked=False,
        rejection_reason="No post-trip human decision found after CircuitBreaker trip.",
    )


class CircuitBreaker:
    """Stateful circuit breaker guarding one autonomous repair milestone."""

    def __init__(
        self,
        project_id: str,
        milestone: str,
        *,
        max_attempts: int = CIRCUIT_BREAKER_MAX_ATTEMPTS,
        monotonic_worsen_limit: int = CIRCUIT_BREAKER_MONOTONIC_WORSEN_LIMIT,
        metric_precision: int = 3,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if monotonic_worsen_limit < 1:
            raise ValueError("monotonic_worsen_limit must be >= 1")
        self.project_id = project_id
        self.milestone = milestone
        self.max_attempts = max_attempts
        self.monotonic_worsen_limit = monotonic_worsen_limit
        self.metric_precision = metric_precision
        self._history: list[AttemptSnapshot] = []
        self._tripped: bool = False
        self._tripped_reason: CircuitBreakerReason = "ok"
        self._tripped_at: datetime | None = None
        self._last_escalation: EscalationPacket | None = None

    @property
    def history(self) -> list[AttemptSnapshot]:
        """Return a shallow copy of recorded attempts."""
        return list(self._history)

    @property
    def is_tripped(self) -> bool:
        """Return True when this milestone breaker is currently tripped."""
        return self._tripped

    @property
    def tripped_reason(self) -> CircuitBreakerReason:
        """Return the reason code for the active trip (or ``'ok'``)."""
        return self._tripped_reason

    @property
    def tripped_at(self) -> datetime | None:
        """Return UTC timestamp of the active trip, or ``None``."""
        return self._tripped_at

    @property
    def last_escalation(self) -> EscalationPacket | None:
        """Return the ``EscalationPacket`` for the active trip, or ``None``."""
        return self._last_escalation

    @property
    def best_snapshot(self) -> AttemptSnapshot | None:
        """Return the lowest-severity attempt snapshot recorded so far (earliest wins ties)."""
        if not self._history:
            return None
        return min(
            self._history,
            key=lambda snap: (snap.defect_severity_score, snap.attempt_number),
        )

    def reset(self) -> None:
        """Clear attempt history and trip state for a fresh milestone run."""
        self._history.clear()
        self._tripped = False
        self._tripped_reason = "ok"
        self._tripped_at = None
        self._last_escalation = None

    def to_state(self) -> CircuitBreakerState:
        """Return a validated :class:`CircuitBreakerState` snapshot."""
        return CircuitBreakerState(
            project_id=self.project_id,
            milestone=self.milestone,
            max_attempts=self.max_attempts,
            monotonic_worsen_limit=self.monotonic_worsen_limit,
            metric_precision=self.metric_precision,
            history=[snap.model_copy(deep=True) for snap in self._history],
            tripped=self._tripped,
            tripped_reason=self._tripped_reason,
            tripped_at=self._tripped_at,
            last_escalation=(
                self._last_escalation.model_copy(deep=True)
                if self._last_escalation is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize circuit breaker configuration and attempt history to a JSON-safe dict."""
        return self.to_state().model_dump(mode="json")

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize circuit breaker state to formatted JSON text."""
        return self.to_state().model_dump_json(indent=indent) + "\n"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CircuitBreaker:
        """Reconstruct a :class:`CircuitBreaker` from a serialized dictionary."""
        state = CircuitBreakerState.model_validate(data)
        breaker = cls(
            project_id=state.project_id,
            milestone=state.milestone,
            max_attempts=state.max_attempts,
            monotonic_worsen_limit=state.monotonic_worsen_limit,
            metric_precision=state.metric_precision,
        )
        breaker._history = [snap.model_copy(deep=True) for snap in state.history]
        breaker._tripped = bool(state.tripped)
        breaker._tripped_reason = state.tripped_reason
        breaker._tripped_at = state.tripped_at
        breaker._last_escalation = (
            state.last_escalation.model_copy(deep=True)
            if state.last_escalation is not None
            else None
        )
        return breaker

    @classmethod
    def from_json(cls, raw_json: str) -> CircuitBreaker:
        """Reconstruct a :class:`CircuitBreaker` from a serialized JSON string."""
        state = CircuitBreakerState.model_validate_json(raw_json)
        return cls.from_dict(state.model_dump(mode="json"))

    def save(self, path: Path | str) -> Path:
        """Atomically persist circuit breaker state JSON to ``path``."""
        target = Path(path)
        atomic_write_text(target, self.to_json())
        return target

    @classmethod
    def load(cls, path: Path | str) -> CircuitBreaker:
        """Load a previously saved :class:`CircuitBreaker` from ``path``."""
        target = Path(path)
        return cls.from_json(target.read_text(encoding="utf-8"))

    @classmethod
    def load_or_create(
        cls,
        path: Path | str,
        project_id: str,
        milestone: str,
        *,
        max_attempts: int = CIRCUIT_BREAKER_MAX_ATTEMPTS,
        monotonic_worsen_limit: int = CIRCUIT_BREAKER_MONOTONIC_WORSEN_LIMIT,
        metric_precision: int = 3,
    ) -> CircuitBreaker:
        """Load breaker from ``path`` if present and matching ``(project_id, milestone)``.

        Returns a fresh :class:`CircuitBreaker` when the file is missing, unreadable,
        corrupt, or belongs to a different project/milestone.
        """
        target = Path(path)
        if target.is_file():
            try:
                loaded = cls.load(target)
                if loaded.project_id == project_id and loaded.milestone == milestone:
                    return loaded
            except (OSError, ValidationError, ValueError):
                pass
        return cls(
            project_id=project_id,
            milestone=milestone,
            max_attempts=max_attempts,
            monotonic_worsen_limit=monotonic_worsen_limit,
            metric_precision=metric_precision,
        )

    def _is_monotonically_degrading(self) -> bool:
        needed = self.monotonic_worsen_limit + 1
        if len(self._history) < needed:
            return False
        tail = [snap.defect_severity_score for snap in self._history[-needed:]]
        return all(tail[idx] < tail[idx + 1] for idx in range(len(tail) - 1))

    def _build_escalation(
        self,
        reason: CircuitBreakerTripReason,
        best: AttemptSnapshot | None,
        latest: AttemptSnapshot,
    ) -> EscalationPacket:
        best_label = (
            best.iteration or f"attempt #{best.attempt_number}"
            if best is not None
            else "baseline"
        )
        defects_text = (
            ", ".join(latest.defect_classes) if latest.defect_classes else "unresolved QA failure"
        )

        if reason == "oscillation_detected":
            summary = (
                f"Oscillation detected on milestone '{self.milestone}' after "
                f"{len(self._history)} attempts: repair edits cycled back to a prior state "
                f"({defects_text}). Recommend rolling back to {best_label}."
            )
            options = [
                EscalationOption(
                    label="A",
                    title=f"Roll back to {best_label} and relax conflicting geometric constraint",
                    description=(
                        "Restore the lowest-defect snapshot and adjust the conflicting fillet, "
                        "wall thickness, or overhang angle instead of retrying the same loop."
                    ),
                    tradeoff="Minor aesthetic or envelope adjustment in exchange for clean DfAM.",
                ),
                EscalationOption(
                    label="B",
                    title="Split part or change print orientation",
                    description=(
                        "Re-orient the part on the P2S plate or split into two keyed halves "
                        "to eliminate the conflicting constraint structurally."
                    ),
                    tradeoff="Adds a simple snap/glue seam but removes the recurring defect.",
                ),
            ]
        elif reason == "monotonic_degradation":
            summary = (
                f"Monotonic degradation detected on milestone '{self.milestone}': "
                f"{self.monotonic_worsen_limit} consecutive edits worsened defect severity "
                f"(latest score={latest.defect_severity_score}, defects={defects_text}). "
                f"Rolling back to best snapshot {best_label}."
            )
            options = [
                EscalationOption(
                    label="A",
                    title=f"Roll back to best snapshot ({best_label}) and change approach",
                    description=(
                        "Discard the worsening edits, return to the cleanest snapshot, and "
                        "apply a targeted manual parameter choice."
                    ),
                    tradeoff="Requires explicit user pick on which dimension/feature has priority.",
                ),
                EscalationOption(
                    label="B",
                    title="Accept slicer-level mitigation (tree supports / outer brim)",
                    description=(
                        f"Keep {best_label} geometry and let Bambu Studio handle the remaining "
                        "printability constraint via same-material tree supports or brim."
                    ),
                    tradeoff="Slightly more post-processing on underside, zero further CAD churn.",
                ),
            ]
        else:
            summary = (
                f"Reached hard ceiling of {self.max_attempts} autonomous attempts on milestone "
                f"'{self.milestone}' ({defects_text}). Best snapshot so far: {best_label}."
            )
            options = [
                EscalationOption(
                    label="A",
                    title=f"Approve best snapshot ({best_label}) with documented trade-off",
                    description=(
                        "Review the best snapshot in 3D Studio and decide whether to relax a "
                        "non-critical constraint or print a 10-minute fit-test coupon."
                    ),
                    tradeoff="Fast path to hardware validation without further autonomous churn.",
                ),
                EscalationOption(
                    label="B",
                    title="Steer CAD strategy via design-log.md and start a fresh milestone",
                    description=(
                        "Log a concrete geometry or material direction change (e.g., thicker wall, "
                        "chamfer instead of fillet, or multi-part split) and re-run."
                    ),
                    tradeoff="Adds one steered iteration but resolves the root geometric conflict.",
                ),
            ]

        return EscalationPacket(
            project_id=self.project_id,
            milestone=self.milestone,
            reason=reason,
            attempts_count=len(self._history),
            best_iteration=best.iteration if best is not None else None,
            state_hashes=[snap.state_hash for snap in self._history],
            summary=summary,
            options=options,
        )

    def record_attempt(
        self,
        params: Mapping[str, Any],
        defect_classes: Sequence[str],
        metrics: Mapping[str, Any],
        *,
        iteration: VersionTag | None = None,
        defect_severity_score: float | None = None,
        error_signature: str | None = None,
        passed: bool = False,
    ) -> CircuitBreakerDecision:
        """Record an attempt and evaluate oscillation, degradation, and attempt-limit trips."""
        state_hash = compute_state_hash(
            params,
            defect_classes,
            metrics,
            precision=self.metric_precision,
        )
        if defect_severity_score is not None:
            if isinstance(defect_severity_score, bool) or not math.isfinite(
                float(defect_severity_score)
            ):
                raise ValueError(
                    f"defect_severity_score must be a finite number; got {defect_severity_score!r}"
                )
            score = float(defect_severity_score)
            if score < 0.0:
                raise ValueError(
                    f"defect_severity_score must be >= 0.0; got {defect_severity_score!r}"
                )
        else:
            score = 0.0 if passed else compute_defect_severity(defect_classes, metrics)

        # Sticky trip invariant: once tripped, neither passed=True nor subsequent attempts may
        # clear or alter trip state — only explicit .reset() after a verified human unlock can.
        if self._tripped:
            best = self.best_snapshot
            active_reason: CircuitBreakerTripReason = (
                self._tripped_reason
                if self._tripped_reason != "ok"
                else "max_attempts_exceeded"
            )
            return CircuitBreakerDecision(
                tripped=True,
                reason=active_reason,
                attempt_number=max(1, len(self._history)),
                state_hash=state_hash,
                best_iteration=best.iteration if best is not None else None,
                best_attempt_number=best.attempt_number if best is not None else None,
                rollback_recommended=(
                    best is not None and best.attempt_number != len(self._history)
                ),
                escalation=(
                    self._last_escalation.model_copy(deep=True)
                    if self._last_escalation is not None
                    else None
                ),
            )

        attempt_num = len(self._history) + 1

        prior_hashes = {snap.state_hash for snap in self._history}
        prev_error = self._history[-1].error_signature if self._history else None

        snapshot = AttemptSnapshot(
            attempt_number=attempt_num,
            iteration=iteration,
            params=dict(params),
            defect_classes=sorted({d.strip() for d in defect_classes if d.strip()}),
            metrics=dict(metrics),
            defect_severity_score=max(0.0, score),
            state_hash=state_hash,
            error_signature=error_signature.strip() if error_signature else None,
            passed=passed,
        )
        self._history.append(snapshot)
        best = self.best_snapshot

        if passed:
            self._tripped = False
            self._tripped_reason = "ok"
            self._tripped_at = None
            self._last_escalation = None
            return CircuitBreakerDecision(
                tripped=False,
                reason="ok",
                attempt_number=attempt_num,
                state_hash=state_hash,
                best_iteration=best.iteration if best is not None else iteration,
                best_attempt_number=best.attempt_number if best is not None else attempt_num,
                rollback_recommended=False,
                escalation=None,
            )

        # 1. Oscillation detection: repeated state hash (A -> B -> A) or duplicate error signature
        repeated_hash = state_hash in prior_hashes
        repeated_error = (
            snapshot.error_signature is not None
            and prev_error is not None
            and snapshot.error_signature == prev_error
        )
        if repeated_hash or repeated_error:
            escalation = self._build_escalation("oscillation_detected", best, snapshot)
            self._tripped = True
            self._tripped_reason = "oscillation_detected"
            self._tripped_at = utc_now()
            self._last_escalation = escalation
            return CircuitBreakerDecision(
                tripped=True,
                reason="oscillation_detected",
                attempt_number=attempt_num,
                state_hash=state_hash,
                best_iteration=best.iteration if best is not None else None,
                best_attempt_number=best.attempt_number if best is not None else None,
                rollback_recommended=best is not None and best.attempt_number != attempt_num,
                escalation=escalation,
            )

        # 2. Monotonic degradation detection (2 consecutive edits worsen severity -> rollback)
        if self._is_monotonically_degrading():
            escalation = self._build_escalation("monotonic_degradation", best, snapshot)
            self._tripped = True
            self._tripped_reason = "monotonic_degradation"
            self._tripped_at = utc_now()
            self._last_escalation = escalation
            return CircuitBreakerDecision(
                tripped=True,
                reason="monotonic_degradation",
                attempt_number=attempt_num,
                state_hash=state_hash,
                best_iteration=best.iteration if best is not None else None,
                best_attempt_number=best.attempt_number if best is not None else None,
                rollback_recommended=True,
                escalation=escalation,
            )

        # 3. Hard attempt ceiling (max_attempts = 3)
        if attempt_num >= self.max_attempts:
            escalation = self._build_escalation("max_attempts_exceeded", best, snapshot)
            self._tripped = True
            self._tripped_reason = "max_attempts_exceeded"
            self._tripped_at = utc_now()
            self._last_escalation = escalation
            return CircuitBreakerDecision(
                tripped=True,
                reason="max_attempts_exceeded",
                attempt_number=attempt_num,
                state_hash=state_hash,
                best_iteration=best.iteration if best is not None else None,
                best_attempt_number=best.attempt_number if best is not None else None,
                rollback_recommended=best is not None and best.attempt_number != attempt_num,
                escalation=escalation,
            )

        return CircuitBreakerDecision(
            tripped=False,
            reason="ok",
            attempt_number=attempt_num,
            state_hash=state_hash,
            best_iteration=best.iteration if best is not None else None,
            best_attempt_number=best.attempt_number if best is not None else None,
            rollback_recommended=False,
            escalation=None,
        )


__all__ = [
    "HUMAN_DECISION_ACTORS",
    "PROJECT_CUMULATIVE_MILESTONE",
    "AttemptSnapshot",
    "BreakerUnlockCheck",
    "CircuitBreaker",
    "CircuitBreakerDecision",
    "CircuitBreakerReason",
    "CircuitBreakerState",
    "CircuitBreakerTripReason",
    "ProjectFailureCap",
    "ProjectFailureCapState",
    "compute_defect_severity",
    "compute_state_hash",
    "evaluate_human_breaker_unlock",
    "format_scoped_milestone",
]
