"""Shared fail-closed Tier 1 / Tier 2 iteration artifact & SHA-256 proof verifier.

Single source of truth for ``review_guard.py`` and ``print_guard.py``:
- Containment checks (rejects ``..`` traversal, NUL bytes, and symlink escapes outside ``iter_dir``)
- Single-read byte hashing + constant-time ``hmac.compare_digest`` verification
- Strict cross-artifact SHA-256 binding across ``model.*``, ``qa-geometry.json``,
  ``qa-slice.json``, and ``plate.gcode.3mf``
"""

from __future__ import annotations

import hmac
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from harness.config import IterationFiles
from harness.contracts import GeometryQAReport, SlicerQAReport
from harness.io_atomic import sha256_bytes, sha256_file, validate_png_bytes


@dataclass(frozen=True)
class GeometryArtifactProof:
    """Verified Tier 1 ``qa-geometry.json`` and primary model artifact hashes."""

    report: GeometryQAReport | None
    qa_sha256: str | None
    model_path: Path | None
    model_sha256: str | None
    reasons: list[str]


@dataclass(frozen=True)
class SlicerArtifactProof:
    """Verified Tier 2 ``qa-slice.json`` and optional ``plate.gcode.3mf`` hashes."""

    report: SlicerQAReport | None
    qa_sha256: str | None
    plate_path: Path | None
    plate_sha256: str | None
    reasons: list[str]
    warnings: list[str]


def is_single_plate_archive(path: Path) -> bool:
    """The adapter addresses plate 1. Never silently choose it from a multi-plate job."""
    try:
        with zipfile.ZipFile(path) as archive:
            programs = [
                member for member in archive.infolist()
                if member.filename.lower().endswith(".gcode")
            ]
            return (
                len(programs) == 1
                and programs[0].filename == "Metadata/plate_1.gcode"
                and programs[0].file_size > 0
                and not (programs[0].flag_bits & 1)
            )
    except (OSError, ValueError, zipfile.BadZipFile):
        return False


def resolve_contained(base_dir: Path, rel_or_name: str) -> Path | None:
    """Resolve ``rel_or_name`` strictly within ``base_dir`` (rejecting traversal/escapes)."""
    if not rel_or_name or "\x00" in rel_or_name:
        return None
    base_resolved = base_dir.resolve()
    raw = Path(rel_or_name)
    candidate = raw if raw.is_absolute() else base_resolved / raw
    try:
        normalized = Path(os.path.normpath(candidate))
        if not normalized.is_relative_to(base_resolved) or candidate.resolve() != normalized:
            return None
    except (OSError, RuntimeError):
        return None
    return normalized


def resolve_iter_artifact(project_dir: Path, iter_dir: Path, rel_or_abs: str) -> Path | None:
    """Resolve a project-relative or iter-relative path strictly inside ``iter_dir``.

    Fail-closed: if a project-relative path (e.g. ``iterations/v001/link.3mf``) escapes
    ``iter_dir`` via symlink or traversal, returns ``None`` instead of falling back to
    ``iter_dir / rel_or_abs``.
    """
    if not rel_or_abs or "\x00" in rel_or_abs:
        return None
    resolved_project = project_dir.resolve()
    resolved_iter = iter_dir.resolve()
    raw = Path(rel_or_abs)
    if raw.is_absolute():
        return resolve_contained(resolved_iter, rel_or_abs)

    proj_raw = resolved_project / raw
    try:
        iter_rel = resolved_iter.relative_to(resolved_project).as_posix()
    except ValueError:
        iter_rel = ""

    is_explicit_proj_rel = bool(
        (iter_rel and (rel_or_abs == iter_rel or rel_or_abs.startswith(f"{iter_rel}/")))
        or proj_raw.is_symlink()
        or proj_raw.exists()
    )
    if is_explicit_proj_rel:
        cand = resolve_contained(resolved_project, rel_or_abs)
        if cand is not None and cand.is_relative_to(resolved_iter):
            return cand
        return None

    return resolve_contained(resolved_iter, rel_or_abs)


def resolve_model_file(
    project_dir: Path,
    iter_dir: Path,
    geom: GeometryQAReport,
) -> Path | None:
    """Locate the primary model file referenced by ``qa-geometry.json`` inside ``iter_dir``.

    Fail-closed: when ``geom.model_path`` is explicitly set and escapes ``iter_dir``,
    returns ``None`` rather than falling back to default filenames.
    """
    if geom.model_path:
        return resolve_iter_artifact(project_dir, iter_dir, geom.model_path)

    for default_name in (
        IterationFiles.MODEL_3MF,
        IterationFiles.MODEL_STEP,
        IterationFiles.MODEL_STL,
    ):
        fallback = iter_dir / default_name
        if fallback.is_file():
            return resolve_contained(iter_dir, default_name)
    return None


def verify_geometry_qa_artifact(
    project_dir: Path,
    iter_dir: Path,
    iteration: str,
    *,
    expected_qa_sha256: str | None = None,
    require_expected_qa_sha256: bool = False,
    expected_model_sha256: str | None = None,
    require_expected_model_sha256: bool = False,
    check_step_file: bool = False,
    check_mixed_incompatible: bool = False,
) -> GeometryArtifactProof:
    """Single-read verify ``qa-geometry.json`` and cryptographically bind the model artifact."""
    reasons: list[str] = []
    geom_path = iter_dir / IterationFiles.QA_GEOMETRY
    geom_report: GeometryQAReport | None = None
    actual_geom_sha: str | None = None
    model_path: Path | None = None
    actual_model_sha: str | None = None

    if geom_path.is_symlink() or not geom_path.is_file():
        reasons.append(f"Missing {IterationFiles.QA_GEOMETRY} in {iteration}")
        return GeometryArtifactProof(None, None, None, None, reasons)

    try:
        geom_bytes = geom_path.read_bytes()
    except OSError as exc:
        reasons.append(f"Unreadable {IterationFiles.QA_GEOMETRY}: {exc}")
        return GeometryArtifactProof(None, None, None, None, reasons)

    actual_geom_sha = sha256_bytes(geom_bytes)
    if (require_expected_qa_sha256 or expected_qa_sha256 is not None) and (
        expected_qa_sha256 is None or not hmac.compare_digest(actual_geom_sha, expected_qa_sha256)
    ):
        reasons.append(
            f"SHA-256 mismatch for {IterationFiles.QA_GEOMETRY}: "
            f"disk={actual_geom_sha} vs review={expected_qa_sha256}"
        )

    try:
        geom_report = GeometryQAReport.model_validate_json(geom_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValidationError, ValueError) as exc:
        reasons.append(f"Invalid {IterationFiles.QA_GEOMETRY}: {exc}")
        return GeometryArtifactProof(None, actual_geom_sha, None, None, reasons)

    if not geom_report.ok:
        reasons.append(
            f"{IterationFiles.QA_GEOMETRY} has ok=False (status={geom_report.status})"
        )
    if check_mixed_incompatible and geom_report.mixed_incompatible_materials:
        reasons.append("Tier 1 QA flagged mixed incompatible materials (PLA + PETG-CF)")

    # Resolve model artifact strictly inside iter_dir (fail-closed on escape or NUL byte)
    if geom_report.model_path:
        if "\x00" in geom_report.model_path:
            reasons.append(f"Invalid NUL byte in qa-geometry model_path in {iteration}")
        else:
            model_path = resolve_iter_artifact(project_dir, iter_dir, geom_report.model_path)
            if model_path is None:
                reasons.append(
                    f"qa-geometry model_path {geom_report.model_path!r} escapes {iteration}"
                )
            elif not model_path.is_file():
                reasons.append(
                    f"Model artifact referenced by {IterationFiles.QA_GEOMETRY} "
                    f"({geom_report.model_path!r}) is missing on disk"
                )
    else:
        model_path = resolve_model_file(project_dir, iter_dir, geom_report)
        if model_path is None or not model_path.is_file():
            reasons.append(f"Model file missing in {iteration}")

    if model_path is not None and model_path.is_file():
        if model_path.stat().st_size == 0:
            reasons.append(f"Empty model file in {iteration}")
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
        if (require_expected_model_sha256 or expected_model_sha256 is not None) and (
            expected_model_sha256 is None
            or not hmac.compare_digest(actual_model_sha, expected_model_sha256)
        ):
            reasons.append(
                f"Model SHA-256 mismatch between disk and review.evidence: "
                f"disk={actual_model_sha} vs review={expected_model_sha256}"
            )

    if check_step_file:
        if geom_report.step_path:
            if "\x00" in geom_report.step_path:
                reasons.append(f"Invalid NUL byte in qa-geometry step_path in {iteration}")
            else:
                step_file = resolve_iter_artifact(project_dir, iter_dir, geom_report.step_path)
                if step_file is None:
                    reasons.append(
                        f"qa-geometry step_path {geom_report.step_path!r} escapes {iteration}"
                    )
                elif not step_file.is_file():
                    reasons.append(f"STEP file {geom_report.step_path!r} is missing on disk")
                elif geom_report.step_sha256 is None:
                    reasons.append(f"{IterationFiles.QA_GEOMETRY} is missing step_sha256")
                else:
                    actual_step_sha = sha256_file(step_file)
                    if not hmac.compare_digest(actual_step_sha, geom_report.step_sha256):
                        reasons.append(
                            f"STEP file SHA-256 mismatch: disk={actual_step_sha} "
                            f"vs qa={geom_report.step_sha256}"
                        )
        elif geom_report.step_sha256 is not None:
            default_step = iter_dir / IterationFiles.MODEL_STEP
            if default_step.is_symlink() or not default_step.is_file():
                reasons.append(
                    f"STEP file {IterationFiles.MODEL_STEP!r} is missing on disk"
                )
            else:
                actual_step_sha = sha256_file(default_step)
                if not hmac.compare_digest(actual_step_sha, geom_report.step_sha256):
                    reasons.append(
                        f"STEP file SHA-256 mismatch: disk={actual_step_sha} "
                        f"vs qa={geom_report.step_sha256}"
                    )

    return GeometryArtifactProof(
        report=geom_report,
        qa_sha256=actual_geom_sha,
        model_path=model_path,
        model_sha256=actual_model_sha,
        reasons=reasons,
    )


def verify_slicer_qa_artifact(
    project_dir: Path,
    iter_dir: Path,
    iteration: str,
    *,
    actual_model_sha: str | None,
    actual_plate_sha: str | None = None,
    require_plate_binding: bool = True,
    require_bambu_cli: bool = False,
    allow_slicer_unavailable: bool = False,
    slicer_available: bool = True,
    slicer_unavailable_acknowledged: bool = False,
    expected_qa_sha256: str | None = None,
    require_expected_qa_sha256: bool = False,
    expected_plate_sha256: str | None = None,
    require_expected_plate_sha256: bool = False,
    check_floating_warning: bool = False,
) -> SlicerArtifactProof:
    """Verify hashes. Release paths also require a versioned single-plate CLI run."""
    reasons: list[str] = []
    warnings: list[str] = []
    slice_path = iter_dir / IterationFiles.QA_SLICE

    if slice_path.is_symlink():
        reasons.append(f"Unsafe symlink for {IterationFiles.QA_SLICE}")
        return SlicerArtifactProof(None, None, None, None, reasons, warnings)
    if not slice_path.is_file():
        if allow_slicer_unavailable:
            if slicer_available:
                reasons.append(
                    f"Missing {IterationFiles.QA_SLICE} while Bambu Studio CLI is available"
                )
            elif not slicer_unavailable_acknowledged:
                reasons.append(
                    f"Missing {IterationFiles.QA_SLICE}: PASS requires either valid slicer QA "
                    "or explicit slicer_unavailable_acknowledged=True when slicer is absent"
                )
            else:
                if expected_qa_sha256 is not None:
                    reasons.append(
                        f"review.evidence claims qa_slice_sha256={expected_qa_sha256} "
                        f"but {IterationFiles.QA_SLICE} is missing on disk"
                    )
                if expected_plate_sha256 is not None:
                    reasons.append(
                        f"review.evidence claims plate_sha256={expected_plate_sha256} "
                        f"but {IterationFiles.QA_SLICE} is missing on disk"
                    )
                if not reasons:
                    warnings.append(
                        "Tier 2 qa-slice.json absent (slicer_unavailable acknowledged)"
                    )
        else:
            reasons.append(f"Missing Tier 2 {IterationFiles.QA_SLICE} in {iteration}")
        return SlicerArtifactProof(None, None, None, actual_plate_sha, reasons, warnings)

    try:
        slice_bytes = slice_path.read_bytes()
    except OSError as exc:
        reasons.append(f"Unreadable {IterationFiles.QA_SLICE}: {exc}")
        return SlicerArtifactProof(None, None, None, actual_plate_sha, reasons, warnings)

    actual_slice_sha = sha256_bytes(slice_bytes)
    try:
        slice_report = SlicerQAReport.model_validate_json(slice_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValidationError, ValueError) as exc:
        reasons.append(f"Invalid {IterationFiles.QA_SLICE}: {exc}")
        return SlicerArtifactProof(
            None, actual_slice_sha, None, actual_plate_sha, reasons, warnings
        )

    if (require_expected_qa_sha256 or expected_qa_sha256 is not None) and (
        expected_qa_sha256 is None
        or not hmac.compare_digest(actual_slice_sha, expected_qa_sha256)
    ):
        reasons.append(
            f"SHA-256 mismatch for {IterationFiles.QA_SLICE}: "
            f"disk={actual_slice_sha} vs review={expected_qa_sha256}"
        )

    if slice_report.model_sha256 is None:
        reasons.append(f"{IterationFiles.QA_SLICE} is missing model_sha256 integrity binding")
    elif actual_model_sha is not None and not hmac.compare_digest(
        actual_model_sha, slice_report.model_sha256
    ):
        reasons.append(f"Model SHA-256 mismatch between disk and {IterationFiles.QA_SLICE}")

    if allow_slicer_unavailable and slice_report.status == "slicer_unavailable":
        if slicer_available:
            reasons.append(
                f"{IterationFiles.QA_SLICE} reports slicer_unavailable while "
                "Bambu Studio CLI is available"
            )
        elif not slicer_unavailable_acknowledged:
            reasons.append(
                "PASS with slicer_unavailable requires slicer_unavailable_acknowledged=True"
            )
        if expected_plate_sha256 is not None:
            reasons.append(
                f"review.evidence claims plate_sha256={expected_plate_sha256} "
                f"but {IterationFiles.QA_SLICE} reports slicer_unavailable"
            )
        if not reasons:
            warnings.append("Tier 2 slicer QA skipped (slicer_unavailable acknowledged)")
        return SlicerArtifactProof(
            slice_report, actual_slice_sha, None, actual_plate_sha, reasons, warnings
        )

    if require_bambu_cli:
        if slice_report.source != "bambu_cli":
            reasons.append(
                f"{IterationFiles.QA_SLICE} source={slice_report.source!r}, bambu_cli required"
            )
        if (slice_report.slicer_version or "").strip().lower() in {"", "unknown"}:
            reasons.append(f"{IterationFiles.QA_SLICE} is missing the Bambu Studio version")
        if not slice_report.plate_path:
            reasons.append(f"{IterationFiles.QA_SLICE} is missing plate_path")
    if not slice_report.ok:
        reasons.append(f"{IterationFiles.QA_SLICE} has ok=False (status={slice_report.status})")
    if check_floating_warning and slice_report.has_floating_region_warning:
        reasons.append("Tier 2 slicer QA detected floating region warning")

    plate_rel = slice_report.plate_path or IterationFiles.PLATE_GCODE_3MF
    resolved_plate = resolve_iter_artifact(project_dir, iter_dir, plate_rel)
    verified_plate_sha = None
    if resolved_plate is None or not resolved_plate.is_file():
        reasons.append(f"Sliced plate file missing on disk: {plate_rel!r}")
    elif resolved_plate != iter_dir.resolve() / IterationFiles.PLATE_GCODE_3MF:
        reasons.append(f"Unexpected sliced plate path: {plate_rel!r}")
    elif resolved_plate.stat().st_size == 0:
        reasons.append(f"Empty (0-byte) {IterationFiles.PLATE_GCODE_3MF} in {iteration}")
    else:
        verified_plate_sha = sha256_file(resolved_plate)
        if require_bambu_cli and not is_single_plate_archive(resolved_plate):
            reasons.append("Expected exactly one non-empty Metadata/plate_1.gcode")
        if actual_plate_sha is not None and actual_plate_sha != verified_plate_sha:
            reasons.append("plate.gcode.3mf SHA-256 mismatch vs supplied hash")
        if slice_report.plate_sha256 and verified_plate_sha != slice_report.plate_sha256:
            reasons.append("plate.gcode.3mf SHA-256 mismatch vs qa-slice.json")
        if expected_plate_sha256 and verified_plate_sha != expected_plate_sha256:
            reasons.append("plate.gcode.3mf SHA-256 mismatch vs review.evidence")
    if slice_report.plate_sha256 is None and (require_plate_binding or resolved_plate):
        reasons.append(f"{IterationFiles.QA_SLICE} is missing plate_sha256 integrity hash")
    if require_expected_plate_sha256 and expected_plate_sha256 is None:
        reasons.append("Missing plate_sha256 in review.evidence")

    return SlicerArtifactProof(
        report=slice_report,
        qa_sha256=actual_slice_sha,
        plate_path=resolved_plate,
        plate_sha256=verified_plate_sha,
        reasons=reasons,
        warnings=warnings,
    )


def verify_png_file_proof(path: Path, expected_sha256: str) -> str | None:
    """Single-read PNG decode + SHA-256 verification (zero double-read TOCTOU).

    Returns an error reason string on failure, or ``None`` if the file is a valid
    decodable PNG whose exact bytes match ``expected_sha256``.
    """
    if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".png":
        return f"Diagnostic render is not a valid PNG file: {path.name!r}"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return f"Unreadable diagnostic render PNG {path.name!r}: {exc}"
    try:
        validate_png_bytes(raw)
    except ValueError:
        return f"Diagnostic render is not a valid PNG file: {path.name!r}"
    actual_sha = sha256_bytes(raw)
    if not hmac.compare_digest(actual_sha, expected_sha256):
        return (
            f"Render PNG SHA-256 mismatch for {path.name!r}: "
            f"disk={actual_sha} vs review={expected_sha256}"
        )
    return None


__all__ = [
    "GeometryArtifactProof",
    "SlicerArtifactProof",
    "is_single_plate_archive",
    "resolve_contained",
    "resolve_iter_artifact",
    "resolve_model_file",
    "verify_geometry_qa_artifact",
    "verify_png_file_proof",
    "verify_slicer_qa_artifact",
]
