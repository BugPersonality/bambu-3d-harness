"""3D Studio domain state aggregation shared by MCP tools and HTTP endpoints.

Separates project/QA/telemetry/artifact state assembly from the pure loopback
HTTP transport in :mod:`harness.asset_server`. Imports containment primitives
one-way from :mod:`harness.asset_server` (no circular import).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from harness.asset_server import (
    AssetSecurityError,
    resolve_safe_project_artifact,
    validate_project_id,
)
from harness.cad_lib.profiles import load_calibration_profile
from harness.config import (
    ENV_BAMBU_STUDIO_APP,
    STAGED_AMS_DRY_FILENAME,
    VERSION_RE,
    IterationFiles,
    PrintFiles,
    ProjectFiles,
    get_projects_dir,
)
from harness.contracts import (
    CriticReviewRecord,
    FeedbackSubmission,
    GeometryQAReport,
    PrinterConnectionMode,
    PrinterTelemetrySnapshot,
    PrintMonitorStatus,
    SlicerQAReport,
    StagedAmsDryTicket,
    StagedPrintTicket,
    StudioStatePayload,
)
from harness.printer.watchdog import load_persisted_print_monitor_status
from harness.project import (
    list_projects,
    load_project_state,
    read_decisions,
    resolve_project_dir,
)
from harness.validators.slicer_qa import detect_bambu_studio_cli

_PLATE_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_PLATE_UPPER_TOKENS: Final[frozenset[str]] = frozenset({"pla", "petg", "cf", "tpu", "ams", "cad"})
_ASSEMBLY_GLB_NAME: Final[str] = "assembly.glb"
_ASSEMBLY_STL_NAME: Final[str] = "assembly.stl"
_ASSEMBLY_3MF_NAME: Final[str] = "assembly.3mf"
_PLATES_DIR_NAME: Final[str] = "plates"


def _is_contained_regular_file(path: Path, root_real: Path) -> bool:
    """Return True if ``path`` exists, is a regular file, and resolves inside ``root_real``."""
    try:
        resolved = Path(os.path.realpath(path))
        return resolved.is_relative_to(root_real) and resolved.is_file()
    except OSError:
        return False


def _format_plate_label(plate_name: str) -> str:
    """Turn a directory slug like ``plate_a`` into a clean UI pill label ``Plate A``."""
    cleaned = plate_name.replace("-", " ").replace("_", " ").strip()
    words: list[str] = []
    for word in cleaned.split():
        lower = word.lower()
        if len(word) == 1 or lower in _PLATE_UPPER_TOKENS:
            words.append(word.upper())
        else:
            words.append(word.capitalize())
    return " ".join(words) or plate_name


def _discover_iteration_view_assets(
    iter_dir: Path,
    url_prefix: str,
    *,
    root_glb_url: str | None,
    root_stl_url: str | None,
    root_3mf_url: str | None,
) -> list[dict[str, Any]]:
    """Detect optional ``assembly.glb`` and ``plates/<name>/*`` views inside ``iter_dir``."""
    iter_real = Path(os.path.realpath(iter_dir))

    assembly_entry: dict[str, Any] | None = None
    asm_glb = iter_dir / _ASSEMBLY_GLB_NAME
    if _is_contained_regular_file(asm_glb, iter_real):
        asm_stl = iter_dir / _ASSEMBLY_STL_NAME
        asm_3mf = iter_dir / _ASSEMBLY_3MF_NAME
        assembly_entry = {
            "id": "assembly",
            "label": "Assembly",
            "kind": "assembly",
            "glb_url": f"{url_prefix}/{_ASSEMBLY_GLB_NAME}",
            "stl_url": (
                f"{url_prefix}/{_ASSEMBLY_STL_NAME}"
                if _is_contained_regular_file(asm_stl, iter_real)
                else None
            ),
            "model_3mf_url": (
                f"{url_prefix}/{_ASSEMBLY_3MF_NAME}"
                if _is_contained_regular_file(asm_3mf, iter_real)
                else None
            ),
        }

    plate_entries: list[dict[str, Any]] = []
    plates_dir = iter_dir / _PLATES_DIR_NAME
    if plates_dir.is_dir():
        try:
            plates_real = Path(os.path.realpath(plates_dir))
            plates_ok = plates_real.is_relative_to(iter_real)
        except OSError:
            plates_ok = False
        if plates_ok:
            for plate_dir in sorted(plates_dir.iterdir(), key=lambda p: p.name):
                plate_name = plate_dir.name
                if (
                    plate_name.startswith(".")
                    or not _PLATE_NAME_RE.fullmatch(plate_name)
                    or not plate_dir.is_dir()
                ):
                    continue
                try:
                    plate_real = Path(os.path.realpath(plate_dir))
                    if not plate_real.is_relative_to(iter_real):
                        continue
                except OSError:
                    continue

                p_glb = plate_dir / IterationFiles.PREVIEW_GLB
                p_stl = plate_dir / IterationFiles.MODEL_STL
                p_3mf = plate_dir / IterationFiles.MODEL_3MF
                glb_url = (
                    f"{url_prefix}/{_PLATES_DIR_NAME}/{plate_name}/{IterationFiles.PREVIEW_GLB}"
                    if _is_contained_regular_file(p_glb, iter_real)
                    else None
                )
                stl_url = (
                    f"{url_prefix}/{_PLATES_DIR_NAME}/{plate_name}/{IterationFiles.MODEL_STL}"
                    if _is_contained_regular_file(p_stl, iter_real)
                    else None
                )
                m3mf_url = (
                    f"{url_prefix}/{_PLATES_DIR_NAME}/{plate_name}/{IterationFiles.MODEL_3MF}"
                    if _is_contained_regular_file(p_3mf, iter_real)
                    else None
                )
                if glb_url or stl_url or m3mf_url:
                    plate_entries.append(
                        {
                            "id": f"plate:{plate_name}",
                            "label": _format_plate_label(plate_name),
                            "kind": "plate",
                            "glb_url": glb_url,
                            "stl_url": stl_url,
                            "model_3mf_url": m3mf_url,
                        }
                    )

    if assembly_entry is None and not plate_entries:
        return []

    has_root_model = bool(root_glb_url or root_stl_url or root_3mf_url)
    views: list[dict[str, Any]] = []
    if assembly_entry is not None:
        views.append(assembly_entry)
        views.extend(plate_entries)
        if not plate_entries and has_root_model:
            views.append(
                {
                    "id": "default",
                    "label": "Part",
                    "kind": "default",
                    "glb_url": root_glb_url,
                    "stl_url": root_stl_url,
                    "model_3mf_url": root_3mf_url,
                }
            )
    else:
        if has_root_model:
            views.append(
                {
                    "id": "default",
                    "label": "Combined",
                    "kind": "default",
                    "glb_url": root_glb_url,
                    "stl_url": root_stl_url,
                    "model_3mf_url": root_3mf_url,
                }
            )
        views.extend(plate_entries)
    return views


def resolve_strict_project_dir(
    repo_root: Path,
    project_id: str,
    *,
    projects_dir: Path | None = None,
) -> Path:
    """Resolve ``project_id`` strictly inside ``<projects_dir>/<project_id>``.

    Combines :func:`harness.asset_server.validate_project_id`, symlink refusal
    (blocking cross-project symlink pivots), and :func:`harness.project.resolve_project_dir`
    with post-resolution containment verification.
    """
    clean_pid = validate_project_id(project_id.strip())
    base_dir = projects_dir if projects_dir is not None else get_projects_dir(repo_root)
    projects_root_real = Path(os.path.realpath(base_dir))
    candidate_raw = projects_root_real / clean_pid
    if candidate_raw.is_symlink():
        raise AssetSecurityError("Project directory symlinks are forbidden")

    resolved_raw = resolve_project_dir(candidate_raw, projects_dir=projects_root_real)
    candidate = Path(os.path.realpath(resolved_raw))
    if (
        not candidate.is_relative_to(projects_root_real)
        or candidate.parent != projects_root_real
        or candidate.name != clean_pid
        or not candidate.is_dir()
        or not (candidate / ProjectFiles.STATE).is_file()
    ):
        raise FileNotFoundError(f"Project not found: {clean_pid}")
    return candidate


def resolve_bambu_studio_app_path() -> Path:
    """Return the configured macOS BambuStudio.app path (honoring env override)."""
    override_app = os.environ.get(ENV_BAMBU_STUDIO_APP)
    if override_app:
        return Path(override_app).expanduser()
    return Path("/Applications/BambuStudio.app")


def is_bambu_studio_available() -> bool:
    """Return True if Bambu Studio app or CLI binary is present on this host."""
    override_app = os.environ.get(ENV_BAMBU_STUDIO_APP)
    if override_app:
        return Path(override_app).expanduser().exists()
    if Path("/Applications/BambuStudio.app").exists():
        return True
    return detect_bambu_studio_cli() is not None


def _load_feedback_submissions(
    project_dir: Path,
    iteration: str | None,
) -> list[FeedbackSubmission]:
    """Load and chronologically sort valid ``FeedbackSubmission`` records."""
    interventions_dir = project_dir / ProjectFiles.INTERVENTIONS_DIR
    if not interventions_dir.is_dir():
        return []

    submissions: list[FeedbackSubmission] = []
    for path in sorted(interventions_dir.glob("feedback_*.json")):
        try:
            sub = FeedbackSubmission.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            continue
        if iteration is None or sub.iteration == iteration:
            submissions.append(sub)

    submissions.sort(key=lambda s: (s.created_at, s.feedback_id))
    return submissions


def read_feedback_pins(project_dir: Path, iteration: str | None) -> list[dict[str, Any]]:
    """Load flattened canonical ``FeedbackPin`` dicts for ``iteration`` from interventions/."""
    pins: list[dict[str, Any]] = []
    for sub in _load_feedback_submissions(project_dir, iteration):
        for pin in sub.pins:
            pins.append(pin.model_dump(mode="json"))
    return pins


def count_existing_pins(project_dir: Path, iteration: str) -> int:
    """Count existing saved ``FeedbackPin`` annotations for ``iteration``."""
    return sum(len(sub.pins) for sub in _load_feedback_submissions(project_dir, iteration))


def read_latest_staged_print(
    project_dir: Path,
    active_iteration: str | None,
) -> dict[str, Any] | None:
    """Return the latest ``StagedPrintTicket`` dict, preferring ``active_iteration``."""
    prints_dir = project_dir / ProjectFiles.PRINTS_DIR
    if not prints_dir.is_dir():
        return None

    tickets: list[StagedPrintTicket] = []
    for pdir in sorted(prints_dir.iterdir()):
        staged_path = pdir / PrintFiles.STAGED_JSON
        if not (pdir.is_dir() and staged_path.is_file()):
            continue
        try:
            tickets.append(
                StagedPrintTicket.model_validate_json(staged_path.read_text(encoding="utf-8"))
            )
        except (OSError, ValidationError, ValueError):
            continue

    if not tickets:
        return None

    if active_iteration is not None:
        matching = [t for t in tickets if t.iteration == active_iteration]
        if matching:
            matching.sort(key=lambda t: (t.created_at, t.ticket_id), reverse=True)
            return matching[0].model_dump(mode="json")

    tickets.sort(key=lambda t: (t.created_at, t.ticket_id), reverse=True)
    return tickets[0].model_dump(mode="json")


def read_staged_ams_dry(
    project_dir: Path | None,
    fallback_ticket: StagedAmsDryTicket | None = None,
) -> dict[str, Any] | None:
    """Read staged AMS 2 Pro drying ticket from project prints dir or server cache."""
    if project_dir is not None:
        candidate = project_dir / ProjectFiles.PRINTS_DIR / STAGED_AMS_DRY_FILENAME
        if candidate.is_file():
            try:
                ticket = StagedAmsDryTicket.model_validate_json(
                    candidate.read_text(encoding="utf-8")
                )
                if ticket.project_id is None or ticket.project_id == project_dir.name:
                    return ticket.model_dump(mode="json")
            except (OSError, ValidationError, ValueError):
                pass
    if fallback_ticket is not None and (
        fallback_ticket.project_id is None
        or project_dir is None
        or fallback_ticket.project_id == project_dir.name
    ):
        return fallback_ticket.model_dump(mode="json")
    return None


def sanitize_bed_snapshot_url(projects_dir: Path, raw_snap: Any) -> str | None:
    """Convert an in-project bed snapshot path into a validated loopback URL, or ``None``."""
    if not isinstance(raw_snap, str) or not raw_snap.strip():
        return None
    if raw_snap.startswith("/projects/"):
        rem = raw_snap[len("/projects/") :]
        sp_pid, sp_sep, sp_rel = rem.partition("/")
        if sp_sep and sp_pid and sp_rel:
            try:
                resolve_safe_project_artifact(projects_dir, sp_pid, sp_rel)
                return f"/projects/{sp_pid}/{sp_rel}"
            except (AssetSecurityError, FileNotFoundError):
                return None
        return None

    projects_root_real = Path(os.path.realpath(projects_dir))
    try:
        snap_real = Path(os.path.realpath(raw_snap))
        if snap_real.is_relative_to(projects_root_real):
            rel_parts = snap_real.relative_to(projects_root_real).parts
            if len(rel_parts) >= 2:
                sp_pid = rel_parts[0]
                sp_rel = "/".join(rel_parts[1:])
                resolve_safe_project_artifact(projects_dir, sp_pid, sp_rel)
                return f"/projects/{sp_pid}/{sp_rel}"
    except (OSError, ValueError, AssetSecurityError, FileNotFoundError):
        return None
    return None


def sanitize_print_monitor_status(
    projects_dir: Path,
    monitor: PrintMonitorStatus | None,
) -> dict[str, Any] | None:
    """Serialize ``PrintMonitorStatus`` with every snapshot URL sanitized via containment rules."""
    if monitor is None:
        return None
    data = monitor.model_dump(mode="json")
    data["latest_snapshot_url"] = sanitize_bed_snapshot_url(
        projects_dir, data.get("latest_snapshot_url")
    )
    for ms in data.get("milestones", []):
        if isinstance(ms, dict):
            ms["url"] = sanitize_bed_snapshot_url(projects_dir, ms.get("url"))
    for list_key in ("events", "active_alerts"):
        for evt in data.get(list_key, []):
            if isinstance(evt, dict):
                evt["snapshot_rel_url"] = sanitize_bed_snapshot_url(
                    projects_dir, evt.get("snapshot_rel_url")
                )
    return data


def build_studio_state_payload(
    repo_root: Path,
    asset_base_url: str,
    *,
    project_id: str | None = None,
    iteration: str | None = None,
    telemetry: PrinterTelemetrySnapshot | None = None,
    staged_ams_dry: StagedAmsDryTicket | None = None,
    print_monitor: PrintMonitorStatus | None = None,
    bambu_studio_available: bool | None = None,
) -> dict[str, Any]:
    """Assemble and validate the canonical ``StudioStatePayload`` dict for MCP and HTTP."""
    resolved_root = Path(repo_root).expanduser().resolve()
    projects_dir = get_projects_dir(resolved_root)
    summaries = list_projects(projects_dir=projects_dir, repo_root=resolved_root)

    project_entries = [
        {
            "project_id": item.project_id,
            "slug": item.slug,
            "title": item.title,
            "phase": item.phase.value,
            "active_iteration": item.active_version,
            "updated_at": item.updated_at.isoformat(),
        }
        for item in summaries
    ]

    selected_project_id: str | None = None
    project_dir: Path | None = None
    if project_id is not None and project_id.strip():
        project_dir = resolve_strict_project_dir(
            resolved_root,
            project_id,
            projects_dir=projects_dir,
        )
        selected_project_id = project_dir.name
    elif summaries:
        selected_project_id = summaries[0].project_id
        project_dir = Path(summaries[0].project_dir).resolve()

    active_iteration: str | None = None
    prev_iteration: str | None = None
    state_dict: dict[str, Any] | None = None
    qa_geometry: dict[str, Any] | None = None
    qa_slice: dict[str, Any] | None = None
    review: dict[str, Any] | None = None
    decisions: list[dict[str, Any]] = []
    feedback_pins: list[dict[str, Any]] = []
    staged_print: dict[str, Any] | None = None
    artifacts: dict[str, Any] = {
        "preview_glb_url": None,
        "prev_preview_glb_url": None,
        "model_stl_url": None,
        "model_3mf_url": None,
        "plate_gcode_3mf_url": None,
        "renders": [],
        "view_assets": [],
    }

    if project_dir is not None and selected_project_id is not None:
        state = load_project_state(project_dir)
        state_dict = state.model_dump(mode="json")
        decisions = [d.model_dump(mode="json") for d in read_decisions(project_dir)]

        if iteration is not None and iteration.strip():
            clean_iter = iteration.strip()
            if not VERSION_RE.fullmatch(clean_iter):
                raise ValueError(f"Invalid iteration tag {clean_iter!r}; expected vNNN")
            iter_dir_check = project_dir / ProjectFiles.ITERATIONS_DIR / clean_iter
            if not iter_dir_check.is_dir():
                raise FileNotFoundError(
                    f"Iteration {clean_iter!r} not found in project {selected_project_id!r}"
                )
            active_iteration = clean_iter
        elif state.active_version is not None:
            active_iteration = state.active_version
        elif state.iterations:
            active_iteration = state.iterations[-1].version

        if active_iteration is not None:
            iter_versions = [ref.version for ref in state.iterations]
            active_ref = next(
                (ref for ref in state.iterations if ref.version == active_iteration),
                None,
            )
            if active_ref is not None and active_ref.parent_version:
                cand_prev = project_dir / ProjectFiles.ITERATIONS_DIR / active_ref.parent_version
                if cand_prev.is_dir():
                    prev_iteration = active_ref.parent_version
            if prev_iteration is None and active_iteration in iter_versions:
                idx = iter_versions.index(active_iteration)
                if idx > 0:
                    prev_iteration = iter_versions[idx - 1]

            iter_dir = project_dir / ProjectFiles.ITERATIONS_DIR / active_iteration
            url_prefix = f"/projects/{selected_project_id}/iterations/{active_iteration}"
            if (iter_dir / IterationFiles.PREVIEW_GLB).is_file():
                artifacts["preview_glb_url"] = f"{url_prefix}/{IterationFiles.PREVIEW_GLB}"
            if (iter_dir / IterationFiles.MODEL_STL).is_file():
                artifacts["model_stl_url"] = f"{url_prefix}/{IterationFiles.MODEL_STL}"
            if (iter_dir / IterationFiles.MODEL_3MF).is_file():
                artifacts["model_3mf_url"] = f"{url_prefix}/{IterationFiles.MODEL_3MF}"
            if (iter_dir / IterationFiles.PLATE_GCODE_3MF).is_file():
                artifacts["plate_gcode_3mf_url"] = f"{url_prefix}/{IterationFiles.PLATE_GCODE_3MF}"

            artifacts["view_assets"] = _discover_iteration_view_assets(
                iter_dir,
                url_prefix,
                root_glb_url=artifacts["preview_glb_url"],
                root_stl_url=artifacts["model_stl_url"],
                root_3mf_url=artifacts["model_3mf_url"],
            )

            if prev_iteration is not None:
                prev_glb = (
                    project_dir
                    / ProjectFiles.ITERATIONS_DIR
                    / prev_iteration
                    / IterationFiles.PREVIEW_GLB
                )
                if prev_glb.is_file():
                    artifacts["prev_preview_glb_url"] = (
                        f"/projects/{selected_project_id}/iterations/"
                        f"{prev_iteration}/{IterationFiles.PREVIEW_GLB}"
                    )

            renders_dir = iter_dir / IterationFiles.RENDERS_DIR
            if renders_dir.is_dir():
                artifacts["renders"] = [
                    {
                        "name": png.name,
                        "url": f"{url_prefix}/{IterationFiles.RENDERS_DIR}/{png.name}",
                    }
                    for png in sorted(renders_dir.glob("*.png"))
                    if (
                        png.is_file()
                        and not png.name.startswith(".")
                        and png.name != IterationFiles.SHEET4_FOOTPRINT
                    )
                ]

            geom_path = iter_dir / IterationFiles.QA_GEOMETRY
            if geom_path.is_file():
                try:
                    qa_geometry = GeometryQAReport.model_validate_json(
                        geom_path.read_text(encoding="utf-8")
                    ).model_dump(mode="json")
                except (OSError, ValidationError, ValueError):
                    qa_geometry = None

            slice_path = iter_dir / IterationFiles.QA_SLICE
            if slice_path.is_file():
                try:
                    qa_slice = SlicerQAReport.model_validate_json(
                        slice_path.read_text(encoding="utf-8")
                    ).model_dump(mode="json")
                except (OSError, ValidationError, ValueError):
                    qa_slice = None

            review_path = iter_dir / IterationFiles.REVIEW_JSON
            if review_path.is_file():
                try:
                    review = CriticReviewRecord.model_validate_json(
                        review_path.read_text(encoding="utf-8")
                    ).model_dump(mode="json")
                except (OSError, ValidationError, ValueError):
                    review = None

        feedback_pins = read_feedback_pins(project_dir, active_iteration)
        staged_print = read_latest_staged_print(project_dir, active_iteration)

    staged_ams_dict = read_staged_ams_dry(project_dir, fallback_ticket=staged_ams_dry)
    calibration_dict = load_calibration_profile(repo_root=resolved_root).model_dump(mode="json")
    telemetry_dict = telemetry.model_dump(mode="json") if telemetry is not None else None
    if telemetry_dict is not None:
        telemetry_dict["bed_snapshot_path"] = sanitize_bed_snapshot_url(
            projects_dir,
            telemetry_dict.get("bed_snapshot_path"),
        )

    resolved_monitor: PrintMonitorStatus | None = None
    if print_monitor is not None and (
        selected_project_id is None or print_monitor.project_id == selected_project_id
    ):
        resolved_monitor = print_monitor
    elif project_dir is not None:
        resolved_monitor = load_persisted_print_monitor_status(
            project_dir,
            live_telemetry=telemetry,
        )
    print_monitor_dict = sanitize_print_monitor_status(projects_dir, resolved_monitor)

    bambu_avail = (
        bool(bambu_studio_available)
        if bambu_studio_available is not None
        else is_bambu_studio_available()
    )
    studio_mode = (
        "phase1_lan"
        if telemetry is not None and telemetry.mode is PrinterConnectionMode.PHASE1_LAN_DEV
        else "phase0_offline"
    )

    payload = StudioStatePayload.model_validate(
        {
            "asset_base_url": asset_base_url.rstrip("/"),
            "projects": project_entries,
            "active_project_id": selected_project_id,
            "active_iteration": active_iteration,
            "prev_iteration": prev_iteration,
            "state": state_dict,
            "artifacts": artifacts,
            "qa_geometry": qa_geometry,
            "qa_slice": qa_slice,
            "review": review,
            "decisions": decisions,
            "feedback_pins": feedback_pins,
            "staged_print": staged_print,
            "staged_ams_dry": staged_ams_dict,
            "telemetry": telemetry_dict,
            "print_monitor": print_monitor_dict,
            "calibration": calibration_dict,
            "bambu_studio_available": bambu_avail,
            "studio_mode": studio_mode,
        }
    )
    return payload.model_dump(mode="json")


__all__ = [
    "build_studio_state_payload",
    "count_existing_pins",
    "is_bambu_studio_available",
    "read_feedback_pins",
    "read_latest_staged_print",
    "read_staged_ams_dry",
    "resolve_bambu_studio_app_path",
    "resolve_strict_project_dir",
    "sanitize_bed_snapshot_url",
    "sanitize_print_monitor_status",
]
