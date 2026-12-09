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

import hmac
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from harness.config import IterationFiles, ProjectFiles, get_bambu_studio_cli_path
from harness.contracts import (
    CriticReviewRecord,
    GeometryQAReport,
    LedgerEntry,
    ReviewVerdict,
    SafetyGateResult,
    SlicerQAReport,
    utc_now,
)
from harness.guards.lock_guard import assert_path_unlocked
from harness.project import (
    _atomic_write_text,
    _flock_directory,
    append_ledger,
    get_iteration_dir,
    load_project_state,
    sha256_bytes,
    sha256_file,
)


class ReviewGuardError(ValueError):
    """Raised when ``log_review`` rejects a review verdict on fail-closed proof checks."""

    def __init__(self, reasons: list[str]) -> None:
        self.reasons = reasons
        super().__init__("Critic review rejected (fail-closed): " + "; ".join(reasons))


def _is_valid_png(path: Path) -> bool:
    """Verify ``path`` is a genuinely decodable, non-empty PNG image via Pillow."""
    if not path.is_file() or path.suffix.lower() != ".png":
        return False
    try:
        with Image.open(path) as img:
            if img.format != "PNG":
                return False
            width, height = img.size
            if width <= 0 or height <= 0:
                return False
            img.verify()
        # Re-open and load pixel data to catch truncated IDAT streams
        with Image.open(path) as img_load:
            img_load.load()
        return True
    except (OSError, UnidentifiedImageError, ValueError, SyntaxError):
        return False


def _resolve_contained(base_dir: Path, rel_or_name: str) -> Path | None:
    """Resolve ``rel_or_name`` strictly within ``base_dir`` (rejecting traversal/escapes)."""
    if not rel_or_name or "\x00" in rel_or_name:
        return None
    base_resolved = base_dir.resolve()
    raw = Path(rel_or_name)
    candidate = raw.resolve() if raw.is_absolute() else (base_resolved / raw).resolve()
    if not candidate.is_relative_to(base_resolved):
        return None
    return candidate


def _resolve_model_file(project_dir: Path, iter_dir: Path, geom: GeometryQAReport) -> Path | None:
    """Locate the primary model file referenced by ``qa-geometry.json`` inside ``iter_dir``."""
    if geom.model_path:
        # Support project-relative ("iterations/v001/model.3mf") or iter-relative ("model.3mf")
        for root in (project_dir, iter_dir):
            candidate = _resolve_contained(root, geom.model_path)
            if candidate is not None and candidate.is_relative_to(iter_dir.resolve()):
                return candidate
        # Explicit model_path failed containment check — fail closed rather than falling back
        return None

    for default_name in (
        IterationFiles.MODEL_3MF,
        IterationFiles.MODEL_STEP,
        IterationFiles.MODEL_STL,
    ):
        fallback = iter_dir / default_name
        if fallback.is_file():
            return fallback
    return None


def _resolve_render_file(iter_dir: Path, render_key: str) -> Path | None:
    """Resolve a render PNG entry strictly under ``<iter_dir>/renders/``."""
    renders_dir = (iter_dir / IterationFiles.RENDERS_DIR).resolve()
    # Accept either "sheet1_iso.png" or "renders/sheet1_iso.png"
    trimmed = render_key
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
) -> SafetyGateResult:
    """Verify all deterministic Tier 1 / Tier 2 / Render proofs for ``review``.

    ``FAIL`` and ``CONCERNS`` verdicts are always allowed so negative outcomes can
    be recorded cleanly. ``PASS`` fails closed on any missing or tampered artifact.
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

    # 1. VQA checks must have zero unresolved FAIL/OCCLUDED entries for PASS
    bad_vqa = [c for c in review.vqa_checks if c.status != "PASS"]
    if bad_vqa:
        reasons.append(
            f"Cannot log PASS with {len(bad_vqa)} non-PASS VQA check(s): "
            + ", ".join(f"{c.status}({c.question[:40]})" for c in bad_vqa)
        )

    # 2. Tier 1 qa-geometry.json must exist, parse cleanly, and have ok=True (single read)
    geom_path = iter_dir / IterationFiles.QA_GEOMETRY
    geom_report: GeometryQAReport | None = None
    if not geom_path.is_file():
        reasons.append(f"Missing {IterationFiles.QA_GEOMETRY} in {review.iteration}")
    else:
        try:
            geom_bytes = geom_path.read_bytes()
        except OSError as exc:
            reasons.append(f"Unreadable {IterationFiles.QA_GEOMETRY}: {exc}")
        else:
            actual_geom_sha = sha256_bytes(geom_bytes)
            if review.evidence.qa_geometry_sha256 is None or not hmac.compare_digest(
                actual_geom_sha, review.evidence.qa_geometry_sha256
            ):
                reasons.append(
                    f"SHA-256 mismatch for {IterationFiles.QA_GEOMETRY}: "
                    f"disk={actual_geom_sha} vs review={review.evidence.qa_geometry_sha256}"
                )
            try:
                geom_report = GeometryQAReport.model_validate_json(geom_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValidationError, ValueError) as exc:
                reasons.append(f"Invalid {IterationFiles.QA_GEOMETRY}: {exc}")
            else:
                if not geom_report.ok:
                    reasons.append(
                        f"{IterationFiles.QA_GEOMETRY} has ok=False (status={geom_report.status})"
                    )

    # 3. Model artifact SHA-256 binding
    actual_model_sha: str | None = None
    if geom_report is not None:
        model_path = _resolve_model_file(resolved_project, iter_dir, geom_report)
        if model_path is None or not model_path.is_file():
            reasons.append(
                f"Model artifact referenced by {IterationFiles.QA_GEOMETRY} "
                f"({geom_report.model_path!r}) is missing on disk"
            )
        else:
            actual_model_sha = sha256_file(model_path)
            if geom_report.model_sha256 is None:
                reasons.append(
                    f"{IterationFiles.QA_GEOMETRY} is missing model_sha256 integrity hash"
                )
            elif not hmac.compare_digest(actual_model_sha, geom_report.model_sha256):
                reasons.append(
                    f"Model file {model_path.name} tampered after geometry QA: "
                    f"disk={actual_model_sha} vs qa={geom_report.model_sha256}"
                )
            if review.evidence.model_sha256 is None or not hmac.compare_digest(
                actual_model_sha, review.evidence.model_sha256
            ):
                reasons.append(
                    f"Model SHA-256 mismatch between disk and review.evidence: "
                    f"disk={actual_model_sha} vs review={review.evidence.model_sha256}"
                )

        if geom_report.step_path and geom_report.step_sha256:
            step_file = None
            for root in (resolved_project, iter_dir):
                candidate = _resolve_contained(root, geom_report.step_path)
                if candidate is not None and candidate.is_relative_to(iter_dir):
                    step_file = candidate
                    break
            if step_file is None or not step_file.is_file():
                reasons.append(f"STEP file {geom_report.step_path!r} is missing on disk")
            else:
                actual_step_sha = sha256_file(step_file)
                if not hmac.compare_digest(actual_step_sha, geom_report.step_sha256):
                    reasons.append(
                        f"STEP file SHA-256 mismatch: disk={actual_step_sha} "
                        f"vs qa={geom_report.step_sha256}"
                    )

    # 4. Diagnostic PNG render files on disk + valid PNG magic + SHA-256 match
    if not review.evidence.render_sha256:
        reasons.append("review.evidence.render_sha256 must list at least one diagnostic PNG")
    else:
        for render_name, claimed_sha in sorted(review.evidence.render_sha256.items()):
            render_path = _resolve_render_file(iter_dir, render_name)
            if render_path is None or not render_path.is_file():
                reasons.append(f"Diagnostic render PNG missing on disk: {render_name!r}")
                continue
            if not _is_valid_png(render_path):
                reasons.append(f"Diagnostic render is not a valid PNG file: {render_name!r}")
                continue
            actual_render_sha = sha256_file(render_path)
            if not hmac.compare_digest(actual_render_sha, claimed_sha):
                reasons.append(
                    f"Render PNG SHA-256 mismatch for {render_name!r}: "
                    f"disk={actual_render_sha} vs review={claimed_sha}"
                )

    if required_renders:
        provided_names = {
            Path(k).name for k in review.evidence.render_sha256
        }
        for req in required_renders:
            req_name = Path(req).name
            if req_name not in provided_names:
                reasons.append(f"Required diagnostic render missing from evidence: {req_name!r}")

    # 5. Tier 2 Slicer QA check (qa-slice.json) — single read + strict binding
    effective_slicer_available = (
        slicer_available
        if slicer_available is not None
        else get_bambu_studio_cli_path().is_file()
    )
    slice_path = iter_dir / IterationFiles.QA_SLICE
    if slice_path.is_file():
        try:
            slice_bytes = slice_path.read_bytes()
        except OSError as exc:
            reasons.append(f"Unreadable {IterationFiles.QA_SLICE}: {exc}")
        else:
            actual_slice_sha = sha256_bytes(slice_bytes)
            try:
                slice_report = SlicerQAReport.model_validate_json(slice_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValidationError, ValueError) as exc:
                reasons.append(f"Invalid {IterationFiles.QA_SLICE}: {exc}")
            else:
                if slice_report.status == "slicer_unavailable":
                    if effective_slicer_available:
                        reasons.append(
                            f"{IterationFiles.QA_SLICE} reports slicer_unavailable while "
                            "Bambu Studio CLI is available"
                        )
                    elif not review.slicer_unavailable_acknowledged:
                        reasons.append(
                            "PASS with slicer_unavailable requires "
                            "slicer_unavailable_acknowledged=True"
                        )
                    else:
                        warnings.append(
                            "Tier 2 slicer QA skipped (slicer_unavailable acknowledged)"
                        )
                else:
                    if not slice_report.ok:
                        reasons.append(
                            f"{IterationFiles.QA_SLICE} has ok=False "
                            f"(status={slice_report.status})"
                        )
                    if review.evidence.qa_slice_sha256 is None or not hmac.compare_digest(
                        actual_slice_sha, review.evidence.qa_slice_sha256
                    ):
                        reasons.append(
                            f"SHA-256 mismatch for {IterationFiles.QA_SLICE}: "
                            f"disk={actual_slice_sha} vs review={review.evidence.qa_slice_sha256}"
                        )
                    if slice_report.model_sha256 is None:
                        reasons.append(
                            f"{IterationFiles.QA_SLICE} is missing model_sha256 integrity binding"
                        )
                    elif actual_model_sha is not None and not hmac.compare_digest(
                        actual_model_sha, slice_report.model_sha256
                    ):
                        reasons.append(
                            f"Model SHA-256 mismatch between disk and {IterationFiles.QA_SLICE}"
                        )

                    default_plate = iter_dir / IterationFiles.PLATE_GCODE_3MF
                    if (
                        slice_report.plate_path
                        or slice_report.plate_sha256
                        or review.evidence.plate_sha256
                        or default_plate.is_file()
                    ):
                        plate_rel = slice_report.plate_path or IterationFiles.PLATE_GCODE_3MF
                        plate_file = None
                        for root in (resolved_project, iter_dir):
                            candidate = _resolve_contained(root, plate_rel)
                            if candidate is not None and candidate.is_relative_to(iter_dir):
                                plate_file = candidate
                                break
                        if plate_file is None or not plate_file.is_file():
                            reasons.append(f"Sliced plate file missing on disk: {plate_rel!r}")
                        else:
                            actual_plate_sha = sha256_file(plate_file)
                            if slice_report.plate_sha256 is None:
                                reasons.append(
                                    f"{IterationFiles.QA_SLICE} is missing plate_sha256 binding"
                                )
                            elif not hmac.compare_digest(
                                actual_plate_sha, slice_report.plate_sha256
                            ):
                                reasons.append(
                                    "plate.gcode.3mf SHA-256 mismatch vs qa-slice.json"
                                )
                            if review.evidence.plate_sha256 and not hmac.compare_digest(
                                actual_plate_sha, review.evidence.plate_sha256
                            ):
                                reasons.append(
                                    "plate.gcode.3mf SHA-256 mismatch vs review.evidence"
                                )
    else:
        if effective_slicer_available:
            reasons.append(
                f"Missing {IterationFiles.QA_SLICE} while Bambu Studio CLI is available"
            )
        elif not review.slicer_unavailable_acknowledged:
            reasons.append(
                f"Missing {IterationFiles.QA_SLICE}: PASS requires either valid slicer QA "
                "or explicit slicer_unavailable_acknowledged=True when slicer is absent"
            )
        else:
            warnings.append("Tier 2 qa-slice.json absent (slicer_unavailable acknowledged)")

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

    # Enforce immutability of LOCKED iterations before doing anything else
    assert_path_unlocked(review_path, project_dir=resolved_project)

    state = load_project_state(resolved_project)
    gate = verify_review_evidence(
        resolved_project,
        record,
        slicer_available=slicer_available,
        required_renders=required_renders,
    )

    if not gate.allowed:
        append_ledger(
            resolved_project,
            LedgerEntry(
                event_type="critic_review",
                project_id=state.project_id,
                actor=actor,
                iteration=record.iteration,
                status="blocked",
                artifact_sha256=record.evidence.model_sha256,
                summary=f"Blocked invalid {record.verdict.value} review on {record.iteration}",
                details={"reasons": gate.reasons},
            ),
        )
        raise ReviewGuardError(gate.reasons)

    _atomic_write_text(review_path, record.model_dump_json(indent=2) + "\n")

    # Update IterationRef summary inside state.json atomically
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

    with _flock_directory(resolved_project):
        current_state = load_project_state(resolved_project)
        updated_iters = []
        for ref in current_state.iterations:
            if ref.version == record.iteration:
                updated_iters.append(
                    ref.model_copy(
                        update={
                            "review_verdict": record.verdict,
                            "qa_geometry_ok": (
                                geom_ok if geom_ok is not None else ref.qa_geometry_ok
                            ),
                            "qa_slice_ok": slice_ok if slice_ok is not None else ref.qa_slice_ok,
                            "model_sha256": record.evidence.model_sha256 or ref.model_sha256,
                        }
                    )
                )
            else:
                updated_iters.append(ref)
        updated_state = current_state.model_copy(
            update={"iterations": updated_iters, "updated_at": utc_now()}
        )
        _atomic_write_text(
            resolved_project / ProjectFiles.STATE,
            updated_state.model_dump_json(indent=2) + "\n",
        )

    ledger_status = "ok" if record.verdict is ReviewVerdict.PASS else (
        "warn" if record.verdict is ReviewVerdict.CONCERNS else "fail"
    )
    append_ledger(
        resolved_project,
        LedgerEntry(
            event_type="critic_review",
            project_id=state.project_id,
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
    "ReviewGuardError",
    "log_review",
    "verify_review_evidence",
]
