"""Resolve the same view for Studio, CAD checks, handoff and material accounting."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pydantic import BaseModel

from harness.config import IterationFiles as Files
from harness.contracts import (
    CriticReviewRecord,
    GeometryQAReport,
    IterationParams,
    ProjectState,
    ReviewVerdict,
    SlicerQAReport,
)
from harness.io_atomic import sha256_file

_PLATE = re.compile(r"plate:([A-Za-z0-9][A-Za-z0-9_-]{0,63})")
_MODELS = (Files.PREVIEW_GLB, Files.MODEL_STL, Files.MODEL_3MF, Files.MODEL_STEP)
_ASSEMBLY = ("assembly.glb", "assembly.stl", "assembly.3mf", "assembly.step")


def _check_iteration(iter_dir: Path) -> None:
    if iter_dir.is_symlink() or iter_dir.parent.is_symlink() or not iter_dir.is_dir():
        raise ValueError("Invalid iteration directory")
    if (iter_dir / ".build-incomplete").exists():
        raise ValueError("Build interrupted. Rebuild this draft before continuing.")


def view_directory(iter_dir: Path, view_id: str) -> Path:
    """Only a concrete plate or the single root model can supply a print file."""
    _check_iteration(iter_dir)
    if view_id == "default":
        return iter_dir
    match = _PLATE.fullmatch(view_id)
    if not match:
        raise ValueError("Select a plate, not an assembly")
    folder = iter_dir / "plates" / match[1]
    if folder.parent.is_symlink() or folder.is_symlink() or not folder.is_dir():
        raise ValueError("Selected plate is unavailable")
    return folder


def plate_views(iter_dir: Path) -> list[str]:
    """Never count a combined model in addition to its individual plates."""
    _check_iteration(iter_dir)
    plates = iter_dir / "plates"
    if plates.is_symlink():
        raise ValueError("Linked plate directory")
    views = []
    for folder in sorted(plates.iterdir()) if plates.exists() else []:
        if folder.name.startswith(".") or not (folder.is_dir() or folder.is_symlink()):
            continue
        view_id = f"plate:{folder.name}"
        view_directory(iter_dir, view_id)
        views.append(view_id)
    actual = views or ["default"]
    params_file = iter_dir / Files.PARAMS_JSON
    if params_file.is_symlink():
        raise ValueError("Linked iteration parameters")
    if params_file.is_file():
        params = IterationParams.model_validate_json(params_file.read_bytes())
        if params.version != iter_dir.name or (
            params.plate_ids is not None and sorted(params.plate_ids) != actual
        ):
            raise ValueError("Plate list differs from the last build. Rebuild this draft.")
    return actual


def view_hashes(iter_dir: Path, view_id: str) -> tuple[str, str]:
    """Hash model files in display priority order. QA/status changes keep the camera."""
    assembly = view_id == "assembly"
    folder = view_directory(iter_dir, "default" if assembly else view_id)
    digest = hashlib.sha256()
    preview = None
    for name in _ASSEMBLY if assembly else _MODELS:
        path = folder / name
        if path.is_symlink():
            raise ValueError("Linked view artifact")
        if path.is_file():
            sha = sha256_file(path)
            preview = preview or sha
            digest.update(f"{name}:{sha}\n".encode())
    if preview is None:
        raise ValueError("No model in this view")
    digest.update(f"{iter_dir.parent.parent.name}/{iter_dir.name}/{view_id}".encode())
    return digest.hexdigest(), preview


def view_revision(iter_dir: Path, view_id: str) -> str:
    return view_hashes(iter_dir, view_id)[0]


def verify_selection(iter_dir: Path, view_id: str, expected_revision: str) -> Path:
    """Revalidate the visible revision under the project lock before a handoff."""
    folder = view_directory(iter_dir, view_id)
    if view_id not in plate_views(iter_dir):
        raise ValueError("Choose an individual plate for this operation")
    if not expected_revision or view_revision(iter_dir, view_id) != expected_revision:
        raise ValueError("The model has changed. Refresh and review the selected plate.")
    return folder


def verified_slice(project_dir: Path, iter_dir: Path, view_id: str) -> SlicerQAReport | None:
    """Return only a current, single-plate CLI result. A parsed archive is not a run."""
    # guards.print_guard also imports the selection helpers above.
    from harness.guards._artifact_proofs import verify_slicer_qa_artifact

    try:
        folder = view_directory(iter_dir, view_id)
        model = folder / Files.MODEL_3MF
        if model.is_symlink() or not model.is_file() or not (folder / Files.QA_SLICE).is_file():
            return None
        proof = verify_slicer_qa_artifact(
            project_dir,
            folder,
            iter_dir.name,
            actual_model_sha=sha256_file(model),
            check_floating_warning=True,
            require_bambu_cli=True,
        )
        return None if proof.reasons else proof.report
    except (OSError, ValueError):
        return None


def _read_report[T: BaseModel](path: Path, model: type[T]) -> T | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        return model.model_validate_json(path.read_bytes())
    except (OSError, ValueError):
        return None


def current_reports(
    project: Path,
    directory: Path,
    state: ProjectState,
) -> tuple[GeometryQAReport | None, SlicerQAReport | None, CriticReviewRecord | None]:
    """Keep negative diagnostics, but only expose successes for the visible model."""
    from harness.guards._artifact_proofs import verify_geometry_qa_artifact
    from harness.guards.review_guard import verify_review_evidence

    try:
        revision = view_revision(directory, "default")
        proof = verify_geometry_qa_artifact(
            project, directory, directory.name, check_step_file=True
        )
        single = plate_views(directory) == ["default"]
    except (OSError, ValueError):
        return None, None, None
    geometry = proof.report
    if geometry and geometry.ok and proof.reasons:
        geometry = None
    sliced = _read_report(directory / Files.QA_SLICE, SlicerQAReport)
    if sliced and sliced.ok:
        sliced = verified_slice(project, directory, "default") if single else None
    review = _read_report(directory / Files.REVIEW_JSON, CriticReviewRecord)
    if review and (
        review.iteration != directory.name
        or review.view_revision not in (None, revision)
        or (
            review.verdict is ReviewVerdict.PASS
            and (
                not review.view_revision
                or not single
                or not verify_review_evidence(
                    project,
                    review,
                    tier=state.tier,
                    slicer_available=not review.slicer_unavailable_acknowledged,
                ).allowed
            )
        )
    ):
        review = None
    return geometry, sliced, review
