"""Fail-closed Tier 3 Critic Review guard (``src/harness/guards/review_guard.py``).

Mechanically rejects ``ReviewVerdict.PASS`` unless ALL deterministic proofs
exist on disk and match SHA-256 integrity hashes:
- ``qa-geometry.json`` exists, validates as ``GeometryQAReport``, and has ``ok is True``
- Model artifact SHA-256 on disk matches both ``qa-geometry.json`` and ``review.evidence``
- ``qa-geometry.json`` SHA-256 matches ``review.evidence.qa_geometry_sha256``
- Diagnostic render PNG files exist on disk with valid PNG headers and matching SHA-256
- When Bambu Studio CLI is available (or ``qa-slice.json`` is not ``slicer_unavailable``),
  ``qa-slice.json`` exists with ``ok is True`` and matching SHA-256 hashes; otherwise
  ``slicer_unavailable_acknowledged`` must be explicitly ``True``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from harness.config import IterationFiles, ProjectFiles, get_bambu_studio_cli_path
from harness.contracts import (
    CeremonyTier,
    CriticReviewRecord,
    GeometryQAReport,
    LedgerEntry,
    ProjectPhase,
    ReviewVerdict,
    SafetyGateResult,
    SlicerQAReport,
    utc_now,
)
from harness.guards._artifact_proofs import (
    resolve_contained as _resolve_contained,
)
from harness.guards._artifact_proofs import (
    verify_geometry_qa_artifact,
    verify_png_file_proof,
    verify_slicer_qa_artifact,
)
from harness.guards.lock_guard import assert_path_unlocked
from harness.io_atomic import atomic_write_text, flock_directory
from harness.project import (
    append_ledger,
    get_iteration_dir,
    load_project_state,
)

_PRE_REVIEW_PHASES: Final[frozenset[ProjectPhase]] = frozenset(
    {
        ProjectPhase.INTAKE,
        ProjectPhase.CONCEPT,
        ProjectPhase.MODEL,
        ProjectPhase.QA,
        ProjectPhase.SLICE,
    }
)

CANONICAL_RENDER_SHEETS: Final[tuple[str, str, str, str]] = (
    IterationFiles.SHEET1_ISO,
    IterationFiles.SHEET2_ORTHO_DIMS,
    IterationFiles.SHEET3_SECTIONS,
    IterationFiles.SHEET4_PRINTABILITY,
)
MIN_BLIND_READ_CHARS: Final[int] = 80
MIN_T2_VQA_CHECKS: Final[int] = 3


class ReviewGuardError(ValueError):
    """Raised when ``log_review`` rejects a review verdict on fail-closed proof checks."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__("Critic review rejected (fail-closed): " + "; ".join(reasons))


def _strip_outer_quotes(raw: str) -> str:
    """Strip accidental stray outer single/double quotes from MCP-serialized keys/hex values."""
    cleaned = raw.strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned.strip("\"'").strip()


def _resolve_render_file(iter_dir: Path, render_key: str) -> Path | None:
    """Resolve a render PNG entry strictly under ``<iter_dir>/renders/``."""
    renders_dir = (iter_dir / IterationFiles.RENDERS_DIR).resolve()
    # Accept either "sheet1_iso.png" or "renders/sheet1_iso.png" (stripping stray outer quotes)
    trimmed = _strip_outer_quotes(render_key)
    prefix = f"{IterationFiles.RENDERS_DIR}/"
    if trimmed.startswith(prefix):
        trimmed = trimmed[len(prefix) :]
    return _resolve_contained(renders_dir, trimmed)


def verify_review_evidence(
    project_dir: Path,
    review: CriticReviewRecord,
    *,
    slicer_available: bool | None = None,
    required_renders: Sequence[str] | None = None,
    tier: CeremonyTier | None = None,
) -> SafetyGateResult:
    """Verify all deterministic Tier 1 / Tier 2 / Render proofs for ``review``.

    ``FAIL`` and ``CONCERNS`` verdicts are always allowed so negative outcomes can
    be recorded cleanly. ``PASS`` fails closed on any missing or tampered artifact,
    enforcing all 4 canonical render sheets by default, a substantive Blind Functional
    Read (>= 80 chars), and >= 3 distinct VQA checks on ``T2_studio`` iterations.
    """
    resolved_project = project_dir.resolve()
    iter_dir = get_iteration_dir(resolved_project, review.iteration).resolve()
    reasons: list[str] = []
    warnings: list[str] = []

    if not iter_dir.is_dir():
        return SafetyGateResult(
            allowed=False,
            reasons=[f"Iteration directory does not exist: {iter_dir}"],
        )

    if review.verdict is not ReviewVerdict.PASS:
        return SafetyGateResult(allowed=True, reasons=[], warnings=[])

    # 1. Blind Functional Read and VQA checks must be substantive & all PASS for PASS verdict
    blind_read = review.blind_read_description.strip()
    if not blind_read:
        reasons.append(
            "Cannot log PASS with empty blind_read_description "
            "(Blind Functional Read description is required)"
        )
    elif len(blind_read) < MIN_BLIND_READ_CHARS:
        reasons.append(
            f"Cannot log PASS with insufficient blind_read_description "
            f"({len(blind_read)} chars < {MIN_BLIND_READ_CHARS} minimum required "
            "for a substantive Blind Functional Read)"
        )
    if not review.vqa_checks:
        reasons.append(
            "Cannot log PASS with empty vqa_checks "
            "(at least one PASS CADCodeVerify VQA check is required)"
        )
    bad_vqa = [c for c in review.vqa_checks if c.status != "PASS"]
    if bad_vqa:
        reasons.append(
            f"Cannot log PASS with {len(bad_vqa)} non-PASS VQA check(s): "
            + ", ".join(f"{c.status}({c.question[:40]})" for c in bad_vqa)
        )

    effective_tier = tier
    if effective_tier is None:
        try:
            effective_tier = load_project_state(resolved_project).tier
        except (OSError, ValidationError, ValueError):
            effective_tier = None
    distinct_vqa_questions = {
        re.sub(r"\s+", " ", c.question.strip().casefold())
        for c in review.vqa_checks
        if c.question.strip()
    }
    if effective_tier is CeremonyTier.T2_STUDIO and len(distinct_vqa_questions) < MIN_T2_VQA_CHECKS:
        reasons.append(
            f"Cannot log PASS on T2_studio iteration with fewer than {MIN_T2_VQA_CHECKS} "
            f"distinct VQA checks (got {len(distinct_vqa_questions)})"
        )

    # 2 & 3. Tier 1 qa-geometry.json + model & STEP SHA-256 binding
    geom_proof = verify_geometry_qa_artifact(
        resolved_project,
        iter_dir,
        review.iteration,
        expected_qa_sha256=review.evidence.qa_geometry_sha256,
        require_expected_qa_sha256=True,
        expected_model_sha256=review.evidence.model_sha256,
        require_expected_model_sha256=True,
        check_step_file=True,
    )
    reasons.extend(geom_proof.reasons)
    actual_model_sha = geom_proof.model_sha256

    # 4. Diagnostic PNG render files on disk + single-read valid PNG decode + SHA-256 match
    if not review.evidence.render_sha256:
        reasons.append("review.evidence.render_sha256 must list at least one diagnostic PNG")
    else:
        for render_name, claimed_sha in sorted(review.evidence.render_sha256.items()):
            clean_name = _strip_outer_quotes(render_name)
            clean_sha = _strip_outer_quotes(claimed_sha)
            render_path = _resolve_render_file(iter_dir, clean_name)
            if render_path is None or not render_path.is_file():
                reasons.append(f"Diagnostic render PNG missing on disk: {clean_name!r}")
                continue
            png_err = verify_png_file_proof(render_path, clean_sha)
            if png_err is not None:
                reasons.append(png_err)

    effective_required_renders = (
        CANONICAL_RENDER_SHEETS if required_renders is None else required_renders
    )
    if effective_required_renders:
        provided_names = {Path(_strip_outer_quotes(k)).name for k in review.evidence.render_sha256}
        for req in effective_required_renders:
            req_name = Path(req).name
            if req_name not in provided_names:
                reasons.append(f"Required diagnostic render missing from evidence: {req_name!r}")

    # 5. Tier 2 Slicer QA check (qa-slice.json) — single read + strict binding
    effective_slicer_available = (
        slicer_available
        if slicer_available is not None
        else get_bambu_studio_cli_path().is_file()
    )
    slice_proof = verify_slicer_qa_artifact(
        resolved_project,
        iter_dir,
        review.iteration,
        actual_model_sha=actual_model_sha,
        require_plate_binding=False,
        allow_slicer_unavailable=True,
        slicer_available=effective_slicer_available,
        slicer_unavailable_acknowledged=review.slicer_unavailable_acknowledged,
        expected_qa_sha256=review.evidence.qa_slice_sha256,
        require_expected_qa_sha256=True,
        expected_plate_sha256=review.evidence.plate_sha256,
    )
    reasons.extend(slice_proof.reasons)
    warnings.extend(slice_proof.warnings)

    return SafetyGateResult(allowed=len(reasons) == 0, reasons=reasons, warnings=warnings)


def log_review(
    project_dir: Path,
    review: CriticReviewRecord | dict[str, Any],
    *,
    slicer_available: bool | None = None,
    required_renders: Sequence[str] | None = None,
    actor: str = "critic-reviewer",
) -> CriticReviewRecord:
    """Validate proofs fail-closed, persist ``review.json``, and update project state/ledger.

    Raises:
        LockViolationError: if ``iterations/<version>`` is LOCKED.
        ReviewGuardError: if ``PASS`` fails any deterministic proof or SHA-256 check.
    """
    resolved_project = project_dir.resolve()
    record = (
        review
        if isinstance(review, CriticReviewRecord)
        else CriticReviewRecord.model_validate(review)
    )
    iter_dir = get_iteration_dir(resolved_project, record.iteration)
    review_path = iter_dir / IterationFiles.REVIEW_JSON

    # Enforce immutability, verify proofs, write review.json, and update state.json atomically
    # under a single exclusive project directory flock (prevents concurrent lock_iteration race).
    gate: SafetyGateResult | None = None
    project_id = ""
    with flock_directory(resolved_project):
        assert_path_unlocked(review_path, project_dir=resolved_project)
        current_state = load_project_state(resolved_project)
        project_id = current_state.project_id
        gate = verify_review_evidence(
            resolved_project,
            record,
            slicer_available=slicer_available,
            required_renders=required_renders,
            tier=current_state.tier,
        )
        if gate.allowed:
            atomic_write_text(review_path, record.model_dump_json(indent=2) + "\n")

            geom_ok: bool | None = None
            slice_ok: bool | None = None
            geom_path = iter_dir / IterationFiles.QA_GEOMETRY
            if geom_path.is_file():
                try:
                    geom_ok = GeometryQAReport.model_validate_json(
                        geom_path.read_text(encoding="utf-8")
                    ).ok
                except (OSError, ValidationError, ValueError):
                    geom_ok = None

            slice_path = iter_dir / IterationFiles.QA_SLICE
            if slice_path.is_file():
                try:
                    slice_ok = SlicerQAReport.model_validate_json(
                        slice_path.read_text(encoding="utf-8")
                    ).ok
                except (OSError, ValidationError, ValueError):
                    slice_ok = None

            updated_iters = [
                ref.model_copy(
                    update={
                        "review_verdict": record.verdict,
                        "qa_geometry_ok": geom_ok if geom_ok is not None else ref.qa_geometry_ok,
                        "qa_slice_ok": slice_ok if slice_ok is not None else ref.qa_slice_ok,
                        "model_sha256": record.evidence.model_sha256 or ref.model_sha256,
                    }
                )
                if ref.version == record.iteration
                else ref
                for ref in current_state.iterations
            ]
            state_updates: dict[str, Any] = {
                "iterations": updated_iters,
                "updated_at": utc_now(),
            }
            if current_state.phase in _PRE_REVIEW_PHASES:
                state_updates["phase"] = ProjectPhase.REVIEW
            updated_state = current_state.model_copy(update=state_updates)
            atomic_write_text(
                resolved_project / ProjectFiles.STATE,
                updated_state.model_dump_json(indent=2) + "\n",
            )

    assert gate is not None
    if not gate.allowed:
        append_ledger(
            resolved_project,
            LedgerEntry(
                event_type="critic_review",
                project_id=project_id,
                actor=actor,
                iteration=record.iteration,
                status="blocked",
                artifact_sha256=record.evidence.model_sha256,
                summary=f"Blocked invalid {record.verdict.value} review on {record.iteration}",
                details={"reasons": gate.reasons},
            ),
        )
        raise ReviewGuardError(gate.reasons)

    ledger_status = "ok" if record.verdict is ReviewVerdict.PASS else (
        "warn" if record.verdict is ReviewVerdict.CONCERNS else "fail"
    )
    append_ledger(
        resolved_project,
        LedgerEntry(
            event_type="critic_review",
            project_id=project_id,
            actor=actor,
            iteration=record.iteration,
            status=ledger_status,
            artifact_sha256=record.evidence.model_sha256,
            summary=(
                f"Critic verdict {record.verdict.value} on {record.iteration}: {record.summary}"
            ),
            details={
                "verdict": record.verdict.value,
                "defect_classes": record.defect_classes,
                "warnings": gate.warnings,
            },
        ),
    )

    return record


__all__ = [
    "CANONICAL_RENDER_SHEETS",
    "MIN_BLIND_READ_CHARS",
    "MIN_T2_VQA_CHECKS",
    "ReviewGuardError",
    "log_review",
    "verify_review_evidence",
]
