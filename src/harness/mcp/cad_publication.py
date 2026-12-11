"""Publish one draft or QA result while holding the project state lock."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.config import IterationFiles as Files
from harness.contracts import GeometryQAReport, ProjectPhase, ProjectState, SlicerQAReport
from harness.guards.lock_guard import assert_path_unlocked
from harness.io_atomic import atomic_write_bytes, atomic_write_text, sha256_bytes, sha256_file
from harness.project import ProjectError, update_project_state
from harness.render.render_pack import (
    RENDER_MANIFEST_FILENAME,
    RENDER_SHEET_NAMES,
    SHEET5_TARGETED_SLICES,
)
from harness.selection import plate_views, view_directory, view_revision

INCOMPLETE = ".build-incomplete"

_RENDER_OUTPUTS = {
    *RENDER_SHEET_NAMES,
    Files.SHEET4_FOOTPRINT,
    SHEET5_TARGETED_SLICES,
    RENDER_MANIFEST_FILENAME,
}
_PLATE_OUTPUTS = {
    Files.MODEL_STEP,
    Files.MODEL_STL,
    Files.MODEL_3MF,
    Files.PREVIEW_GLB,
    Files.QA_GEOMETRY,
    Files.QA_SLICE,
    Files.PLATE_GCODE_3MF,
    Files.REVIEW_JSON,
}


def generated_paths(iter_dir: Path) -> list[Path]:
    """Prove tree ownership before any mutation. Never recursively delete a draft."""
    paths = []
    for folder in (iter_dir / "plates", iter_dir / Files.RENDERS_DIR):
        if not folder.exists():
            continue
        if not folder.is_dir() or folder.is_symlink():
            raise ProjectError(f"Unexpected {folder.name} path. Build a new iteration.")
        for path in folder.rglob("*"):
            relative = path.relative_to(iter_dir)
            parts = relative.parts
            known = (
                path.is_dir()
                or (parts[0] == "plates" and len(parts) == 3 and path.name in _PLATE_OUTPUTS)
                or (
                    path.name in _RENDER_OUTPUTS
                    and (
                        (parts[0] == "renders" and len(parts) == 2)
                        or (parts[:2] == ("renders", "assembly") and len(parts) == 3)
                        or (parts[:2] == ("renders", "plates") and len(parts) == 4)
                        or (parts[0] == "plates" and len(parts) == 4 and parts[2] == "renders")
                    )
                )
            )
            if path.is_symlink() or not known:
                raise ProjectError(
                    f"Preserving {relative}. Build a new iteration by omitting iteration."
                )
            paths.append(path)
        paths.append(folder)
    return sorted(paths, key=lambda p: len(p.parts), reverse=True)


def build_inputs(iter_dir: Path) -> dict[str, str]:
    """Include script, parameters, read-only sibling inputs and all CAD outputs."""
    if iter_dir.is_symlink() or iter_dir.parent.is_symlink():
        raise ProjectError("Linked iteration directory")
    files = list(iter_dir.iterdir())
    plates = iter_dir / "plates"
    if plates.is_dir() and not plates.is_symlink():
        for plate in plates.iterdir():
            if plate.is_symlink():
                raise ProjectError(f"Linked CAD plate: {plate.name}")
            if plate.is_dir():
                files.extend(plate.iterdir())
    inputs = {}
    for path in files:
        if path.name in (
            Files.QA_SLICE,
            Files.QA_GEOMETRY,
            Files.PLATE_GCODE_3MF,
            Files.REVIEW_JSON,
        ):
            continue
        if path.is_symlink() or path.parent.is_symlink():
            raise ProjectError(f"Linked CAD input: {path.name}")
        if path.is_file() and (not path.name.startswith(".") or path.name == INCOMPLETE):
            inputs[path.relative_to(iter_dir).as_posix()] = sha256_file(path)
    return inputs


def begin_publication(iter_dir: Path) -> None:
    """The marker survives write errors and process interruption until state.json commits."""
    atomic_write_text(iter_dir / INCOMPLETE, "Interrupted publication. Rebuild this draft.\n")


@dataclass(frozen=True)
class QATarget:
    """Snapshot for a calculation outside the lock. Never inherit another view's report."""

    iteration: Path
    view_id: str
    revision: str
    model: Path
    model_sha: str
    params_sha: str | None
    report: Path
    previous_sha: str | None
    attachment: Path

    def check_revision(self, expected: str | None) -> None:
        if expected is not None and expected != self.revision:
            raise ProjectError("The selected view has changed. Refresh before checking it.")

    @classmethod
    def capture(cls, iteration: Path, view_id: str, *, slice_qa: bool) -> QATarget:
        folder = view_directory(iteration, view_id)
        if view_id not in plate_views(iteration):
            raise ValueError("Select a specific plate for QA")
        models = [Files.MODEL_3MF, Files.MODEL_STL]
        if slice_qa:
            report = folder / Files.QA_SLICE
            attachment = folder / Files.PLATE_GCODE_3MF
        else:
            models.append(Files.PREVIEW_GLB)
            report = folder / Files.QA_GEOMETRY
            attachment = folder / Files.RENDERS_DIR / Files.SHEET4_FOOTPRINT
        params = iteration / Files.PARAMS_JSON
        project = iteration.parent.parent
        for path in (report, attachment, folder / Files.REVIEW_JSON, iteration / INCOMPLETE):
            if path.resolve() != path:
                raise ValueError(f"Linked QA output: {path.name}")
            assert_path_unlocked(path, project_dir=project)
        if params.is_symlink():
            raise ValueError("Linked iteration parameters")
        revision = view_revision(iteration, view_id)
        model = next((folder / name for name in models if (folder / name).is_file()), None)
        if model is None:
            raise ValueError(f"No suitable model for {view_id}")
        return cls(
            iteration,
            view_id,
            revision,
            model,
            sha256_file(model),
            sha256_file(params) if params.is_file() else None,
            report,
            sha256_file(report) if report.is_file() else None,
            attachment,
        )

    def publish(self, result: GeometryQAReport | SlicerQAReport | None, data: bytes | None) -> str:
        """Publish the report and its output together. None retracts a failed run."""
        encoded = (result.model_dump_json(indent=2) + "\n").encode() if result else b""
        slice_qa = self.report.name == Files.QA_SLICE

        def persist(state: ProjectState) -> ProjectState:
            if self.capture(self.iteration, self.view_id, slice_qa=slice_qa) != self:
                raise ProjectError("The view or its QA has changed. Discarding stale result.")
            if state.project_id != self.iteration.parent.parent.name or not any(
                r.version == self.iteration.name for r in state.iterations
            ):
                raise ProjectError("Iteration is no longer registered")
            if result and result.ok and result.model_sha256 != self.model_sha:
                raise ProjectError("QA was computed for a different model")

            begin_publication(self.iteration)
            (self.report.parent / Files.REVIEW_JSON).unlink(missing_ok=True)
            if data is not None:
                atomic_write_bytes(self.attachment, data)
            else:
                self.attachment.unlink(missing_ok=True)
            if result is None:
                self.report.unlink(missing_ok=True)
            else:
                atomic_write_bytes(self.report, encoded)

            # Nested checks describe their own plate only. Never mark the root checked.
            if self.view_id != "default":
                return state
            updates: dict[str, Any] = {"review_verdict": None}
            phase = state.phase
            if slice_qa:
                updates["qa_slice_ok"] = bool(result and result.ok and data)
                if updates["qa_slice_ok"] and phase in {ProjectPhase.MODEL, ProjectPhase.QA}:
                    phase = ProjectPhase.SLICE
            else:
                updates.update(
                    qa_geometry_ok=bool(result and result.ok), model_sha256=self.model_sha
                )
                if phase in {ProjectPhase.INTAKE, ProjectPhase.CONCEPT, ProjectPhase.MODEL}:
                    phase = ProjectPhase.QA
            refs = [
                r.model_copy(update=updates) if r.version == self.iteration.name else r
                for r in state.iterations
            ]
            return state.model_copy(update={"iterations": refs, "phase": phase})

        update_project_state(
            self.iteration.parent.parent,
            persist,
            after_save=lambda: (self.iteration / INCOMPLETE).unlink(),
        )
        return sha256_bytes(encoded)
