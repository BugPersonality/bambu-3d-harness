"""Build view-local Studio links and evidence while holding the project lock."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from harness.config import IterationFiles as Files
from harness.contracts import StudioArtifacts, StudioRenderLink, StudioViewAsset
from harness.guards.print_guard import preflight_ready
from harness.production import studio_costs
from harness.selection import plate_views, verified_slice, view_directory, view_hashes


def _label(name: str) -> str:
    words = name.replace("-", " ").replace("_", " ").split()
    return " ".join(
        word.upper()
        if len(word) == 1 or word.lower() in {"pla", "petg", "cf", "tpu", "ams", "cad"}
        else word.capitalize()
        for word in words
    )


def _view(
    project: Path,
    directory: Path,
    kind: Literal["default", "assembly", "plate"],
    view_id: str,
    label: str,
    costs: dict[str, float | None],
    *,
    printable: bool,
) -> StudioViewAsset | None:
    assembly = kind == "assembly"
    try:
        folder = view_directory(directory, "default" if assembly else view_id)
        revision, preview = view_hashes(directory, view_id)
    except (ValueError, OSError):
        return None

    def link(name: str) -> str | None:
        path = folder / name
        if path.is_symlink() or not path.is_file():
            return None
        return f"/projects/{project.name}/{path.relative_to(project).as_posix()}"

    view = StudioViewAsset(
        id=view_id,
        label=label,
        kind=kind,
        view_revision=revision,
        preview_sha256=preview,
        glb_url=link("assembly.glb" if assembly else Files.PREVIEW_GLB),
        stl_url=link("assembly.stl" if assembly else Files.MODEL_STL),
        model_3mf_url=link("assembly.3mf" if assembly else Files.MODEL_3MF),
    )
    if not (view.glb_url or view.stl_url or view.model_3mf_url):
        return None
    if not printable:
        view.readiness_note = "Inspection only. Choose an individual plate."
        return view
    if not view.model_3mf_url:
        view.readiness_note = "Export this plate as 3MF before slicing."
        return view
    report = verified_slice(project, directory, view_id)
    if report is None:
        view.readiness_note = "CAD preview only. Slice this plate in Bambu Studio and verify it."
        return view
    view.qa_slice = report
    view.slice_verified = True
    view.plate_gcode_3mf_url = link(Files.PLATE_GCODE_3MF)
    view.material_cost_rub = costs.get(view_id)
    if kind == "plate":
        view.readiness_note = "Slice verified. Check this plate and start manually in Bambu Studio."
    elif preflight_ready(project, directory):
        view.preflight_ready = True
        view.readiness_note = "Pre-flight verified. Review the layers before confirming."
    else:
        view.readiness_note = "Slice verified. Check geometry, render sheets and critic review."
    return view


def studio_artifacts(project: Path, directory: Path) -> StudioArtifacts:
    """Keep the original single-part layout. Assemblies and combined views are read-only."""
    assets = StudioArtifacts()
    if (directory / ".build-incomplete").exists():
        assets.readiness_note = "Build interrupted. Rebuild this draft before continuing."
        return assets
    try:
        printable = plate_views(directory)
    except (ValueError, OSError):
        printable = []  # Still allow inspecting valid views next to a broken plate.
    costs = studio_costs(project, directory.name) if printable else {}
    plates_dir = directory / "plates"
    plates = []
    if plates_dir.is_dir() and not plates_dir.is_symlink():
        for folder in sorted(plates_dir.iterdir()):
            key = f"plate:{folder.name}"
            plate = _view(
                project,
                directory,
                "plate",
                key,
                _label(folder.name),
                costs,
                printable=key in printable,
            )
            if plate:
                plates.append(plate)
    assembly = _view(project, directory, "assembly", "assembly", "Assembly", costs, printable=False)
    root = _view(
        project,
        directory,
        "default",
        "default",
        "Combined" if plates else "Part",
        costs,
        printable=printable == ["default"],
    )
    if root:
        assets = StudioArtifacts(
            preview_glb_url=root.glb_url,
            model_stl_url=root.stl_url,
            model_3mf_url=root.model_3mf_url,
            view_revision=root.view_revision,
            preview_sha256=root.preview_sha256,
            plate_gcode_3mf_url=root.plate_gcode_3mf_url,
            slice_verified=root.slice_verified,
            preflight_ready=root.preflight_ready,
            material_cost_rub=root.material_cost_rub,
            readiness_note=root.readiness_note,
        )
    if assembly:
        assets.view_assets.append(assembly)
    if root and (assembly or plates) and not (assembly and plates):
        assets.view_assets.append(root)
    assets.view_assets.extend(plates)
    if not printable:
        assets.readiness_note = "Check the plate list and rebuild the incomplete draft."
        for item in assets.view_assets:
            item.readiness_note = assets.readiness_note
            item.view_revision = None
        assets.view_revision = None
    renders = directory / Files.RENDERS_DIR
    if renders.is_dir() and not renders.is_symlink():
        assets.renders = [
            StudioRenderLink(name=p.name, url=f"/projects/{project.name}/{p.relative_to(project)}")
            for p in sorted(renders.glob("*.png"))
            if p.is_file()
            and not p.is_symlink()
            and not p.name.startswith(".")
            and p.name != Files.SHEET4_FOOTPRINT
        ]
    return assets
