"""Fail-closed Tier 3 Critic Review guard (``src/harness/guards/review_guard.py``).

Mechanically rejects ``ReviewVerdict.PASS`` unless ALL deterministic proofs
exist on disk and match SHA-256 integrity hashes:
- The critic supplies the revision of the view they reviewed, and it still matches
- ``qa-geometry.json`` exists, validates as ``GeometryQAReport``, and has ``ok is True``
- Model artifact SHA-256 on disk matches both ``qa-geometry.json`` and ``review.evidence``
- ``qa-geometry.json`` SHA-256 matches ``review.evidence.qa_geometry_sha256``
- Diagnostic render PNG files exist on disk with valid PNG headers and matching SHA-256
- When Bambu Studio CLI is available (or ``qa-slice.json`` is not ``slicer_unavailable``),
  ``qa-slice.json`` exists with ``ok is True`` and matching SHA-256 hashes; otherwise
  ``slicer_unavailable_acknowledged`` must be explicitly ``True``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from harness.config import IterationFiles, ProjectFiles, get_bambu_studio_cli_path
from harness.contracts import (
    CeremonyTier,
    CriticReviewRecord,
    LedgerEntry,
    ProjectPhase,
    ReviewVerdict,
    SafetyGateResult,
    normalize_material_id,
    utc_now,
)
from harness.guards._artifact_proofs import (
    GeometryArtifactProof,
    SlicerArtifactProof,
    verify_geometry_qa_artifact,
    verify_png_file_proof,
    verify_slicer_qa_artifact,
)
from harness.guards._artifact_proofs import (
    resolve_contained as _resolve_contained,
)
from harness.guards.lock_guard import assert_path_unlocked
from harness.io_atomic import atomic_write_text, flock_directory
from harness.project import (
    append_ledger,
    get_iteration_dir,
    load_project_state,
)
from harness.selection import view_revision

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
    renders_dir = iter_dir / IterationFiles.RENDERS_DIR
    if renders_dir.is_symlink():
        return None
    # Accept either "sheet1_iso.png" or "renders/sheet1_iso.png" (stripping stray outer quotes)
    trimmed = _strip_outer_quotes(render_key)
    prefix = f"{IterationFiles.RENDERS_DIR}/"
    if trimmed.startswith(prefix):
        trimmed = trimmed[len(prefix) :]
    if trimmed != Path(trimmed).name:
        return None
    return _resolve_contained(renders_dir, trimmed)


def _check_view_revision(iter_dir: Path, review: CriticReviewRecord) -> list[str]:
    if review.view_revision is None:
        return (
            ["PASS requires view_revision from get_iteration_evidence"]
            if review.verdict is ReviewVerdict.PASS
            else []
        )
    try:
        revision = view_revision(iter_dir, "default")
    except (OSError, ValueError) as exc:
        return [str(exc)]
    if review.view_revision != revision:
        return ["Tier 3 review has an outdated view revision"]
    return []


def verify_review_evidence(
    project_dir: Path,
    review: CriticReviewRecord,
    *,
    slicer_available: bool | None = None,
    required_renders: Sequence[str] | None = None,
    tier: CeremonyTier | None = None,
) -> SafetyGateResult:
    """Verify all deterministic Tier 1 / Tier 2 / Render proofs for ``review``.

    Negative verdicts can omit artifact proofs. Any supplied view revision must
    still match. ``PASS`` fails closed on any missing or tampered artifact,
    enforcing all 4 canonical render sheets by default, a substantive Blind Functional
    Read (>= 80 chars), and >= 3 distinct VQA checks on ``T2_studio`` iterations.
    """
    resolved_project = project_dir.resolve()
    iter_dir = get_iteration_dir(resolved_project, review.iteration)
    if not iter_dir.is_dir() or iter_dir.resolve() != iter_dir:
        return SafetyGateResult(
            allowed=False,
            reasons=[f"Iteration directory does not exist or is unsafe: {iter_dir}"],
        )
    if review.verdict is not ReviewVerdict.PASS:
        reasons = _check_view_revision(iter_dir, review)
        return SafetyGateResult(allowed=not reasons, reasons=reasons)

    _, sliced, reasons = verify_iteration_evidence(
        resolved_project,
        iter_dir,
        tier or load_project_state(resolved_project).tier,
        review,
        required_renders=required_renders,
        allow_slicer_unavailable=True,
        slicer_available=(
            slicer_available
            if slicer_available is not None
            else get_bambu_studio_cli_path().is_file()
        ),
    )
    return SafetyGateResult(allowed=not reasons, reasons=reasons, warnings=sliced.warnings)


def verify_iteration_evidence(
    project_dir: Path,
    iter_dir: Path,
    tier: CeremonyTier,
    review: CriticReviewRecord | None,
    *,
    required_renders: Sequence[str] | None = None,
    allow_slicer_unavailable: bool = False,
    slicer_available: bool = True,
) -> tuple[GeometryArtifactProof, SlicerArtifactProof, list[str]]:
    """Read each report once for review, readiness, staging and human confirmation.

    With no PASS (a potential human waiver), Tier 1 and Tier 2 still apply in full.
    Only the review workflow can explicitly acknowledge CAD-only evidence.
    """
    reasons: list[str] = []
    if (iter_dir / ".build-incomplete").exists():
        reasons.append(f"Incomplete build in {iter_dir.name}")
    passing = review is not None and review.verdict is ReviewVerdict.PASS
    evidence = review.evidence if passing and review else None
    if review is not None:
        if review.iteration != iter_dir.name:
            reasons.append(
                f"review.json iteration mismatch: {review.iteration!r} != {iter_dir.name!r}"
            )
        reasons.extend(_check_view_revision(iter_dir, review))
    if review and passing:
        reasons.extend(_check_pass(iter_dir, review, tier, required_renders))

    geom = verify_geometry_qa_artifact(
        project_dir, iter_dir, iter_dir.name,
        expected_qa_sha256=evidence.qa_geometry_sha256 if evidence else None,
        require_expected_qa_sha256=passing,
        expected_model_sha256=evidence.model_sha256 if evidence else None,
        require_expected_model_sha256=passing,
        check_step_file=True,
        check_mixed_incompatible=True,
    )
    reasons.extend(geom.reasons)
    sliced = verify_slicer_qa_artifact(
        project_dir, iter_dir, iter_dir.name,
        actual_model_sha=geom.model_sha256,
        require_bambu_cli=True,
        allow_slicer_unavailable=allow_slicer_unavailable,
        slicer_available=slicer_available,
        slicer_unavailable_acknowledged=bool(review and review.slicer_unavailable_acknowledged),
        expected_qa_sha256=evidence.qa_slice_sha256 if evidence else None,
        require_expected_qa_sha256=passing,
        expected_plate_sha256=evidence.plate_sha256 if evidence else None,
        require_expected_plate_sha256=passing,
        check_floating_warning=True,
    )
    reasons.extend(sliced.reasons)
    if geom.report and sliced.report and sliced.report.ok:
        expected = {
            normalize_material_id(m)
            for m in (geom.report.part_materials or [geom.report.material])
        }
        usage = sliced.report.active_usage
        actual = {normalize_material_id(u.material) for u in usage}
        slots = {u.slot for u in usage}
        if len(slots) != len(usage) or (
            sliced.report.filament_slots and slots != set(sliced.report.filament_slots)
        ):
            reasons.append("Missing or ambiguous material for an active slicer slot")
        if not actual or expected != actual:
            reasons.append("Material mismatch between geometry and sliced plate")
    return geom, sliced, reasons


def _check_render_manifest(iter_dir: Path, review: CriticReviewRecord) -> list[str]:
    # Keep the optional rendering stack out of guard imports.
    from harness.render.render_pack import RENDER_MANIFEST_FILENAME

    manifest_path = iter_dir / IterationFiles.RENDERS_DIR / RENDER_MANIFEST_FILENAME
    if manifest_path.is_symlink() or manifest_path.parent.is_symlink():
        return ["Unsafe render_manifest.json path"]
    if not manifest_path.exists():
        return []
    if not manifest_path.is_file():
        return ["Unsafe render_manifest.json path"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"Invalid render_manifest.json: {exc}"]
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sheets"), dict):
        return ["Invalid render_manifest.json format"]
    if manifest.get("iteration") != iter_dir.name:
        return ["render_manifest.json iteration mismatch"]
    if manifest.get("model_sha256") != review.evidence.model_sha256:
        return ["render_manifest.json model SHA-256 mismatch"]
    claimed = {
        Path(_strip_outer_quotes(name)).name: _strip_outer_quotes(sha)
        for name, sha in review.evidence.render_sha256.items()
    }
    return [
        f"render_manifest.json SHA-256 mismatch for {name}"
        for name in CANONICAL_RENDER_SHEETS
        if manifest["sheets"].get(f"{IterationFiles.RENDERS_DIR}/{name}") != claimed.get(name)
    ]


def _check_pass(
    iter_dir: Path,
    review: CriticReviewRecord,
    effective_tier: CeremonyTier,
    required_renders: Sequence[str] | None,
) -> list[str]:
    reasons: list[str] = []
    if review.reviewer_role not in {
        "critic-reviewer",
        "critic-reviewer (mcp_role=critic)",
        "critic-reviewer (mcp_role=all)",
    }:
        reasons.append("PASS requires a critic-reviewer")
    # Blind Functional Read and VQA checks must be substantive.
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

    # Read each diagnostic PNG once for decoding and hashing.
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

    provided_names = {Path(_strip_outer_quotes(k)).name for k in review.evidence.render_sha256}
    for req in dict.fromkeys([*CANONICAL_RENDER_SHEETS, *(required_renders or ())]):
        req_name = Path(req).name
        if req_name not in provided_names:
            reasons.append(f"Required diagnostic render missing from evidence: {req_name!r}")

    reasons.extend(_check_render_manifest(iter_dir, review))
    return reasons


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
        if project_id != resolved_project.name or not any(
            ref.version == record.iteration for ref in current_state.iterations
        ):
            raise ReviewGuardError(["Project or iteration is not registered in state.json"])
        gate = verify_review_evidence(
            resolved_project,
            record,
            slicer_available=slicer_available,
            required_renders=required_renders,
            tier=current_state.tier,
        )
        if gate.allowed:
            atomic_write_text(review_path, record.model_dump_json(indent=2) + "\n")

            updates: dict[str, Any] = {"review_verdict": record.verdict}
            if record.verdict is ReviewVerdict.PASS:
                # A CAD-only PASS may have a report but never a plate binding.
                updates.update(
                    qa_geometry_ok=True,
                    qa_slice_ok=record.evidence.plate_sha256 is not None,
                    model_sha256=record.evidence.model_sha256,
                )
            updated_iters = [
                ref.model_copy(update=updates) if ref.version == record.iteration else ref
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
    "verify_iteration_evidence",
    "verify_review_evidence",
]
