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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, ValidationError

from harness.config import CIRCUIT_BREAKER_MAX_ATTEMPTS, CIRCUIT_BREAKER_MONOTONIC_WORSEN_LIMIT
from harness.contracts import (
    EscalationOption,
    EscalationPacket,
    HarnessModel,
    VersionTag,
)
from harness.io_atomic import atomic_write_text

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
    reason: Literal[
        "ok",
        "max_attempts_exceeded",
        "oscillation_detected",
        "monotonic_degradation",
    ] = "ok"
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

    @property
    def history(self) -> list[AttemptSnapshot]:
        """Return a shallow copy of recorded attempts."""
        return list(self._history)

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
        """Clear attempt history for a fresh milestone run."""
        self._history.clear()

    def to_state(self) -> CircuitBreakerState:
        """Return a validated :class:`CircuitBreakerState` snapshot."""
        return CircuitBreakerState(
            project_id=self.project_id,
            milestone=self.milestone,
            max_attempts=self.max_attempts,
            monotonic_worsen_limit=self.monotonic_worsen_limit,
            metric_precision=self.metric_precision,
            history=[snap.model_copy(deep=True) for snap in self._history],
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
        reason: Literal[
            "max_attempts_exceeded",
            "oscillation_detected",
            "monotonic_degradation",
        ],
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
    "AttemptSnapshot",
    "CircuitBreaker",
    "CircuitBreakerDecision",
    "CircuitBreakerState",
    "compute_defect_severity",
    "compute_state_hash",
]
