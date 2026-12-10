"""App-only 3D Studio UI helper MCP tool handlers (strict ``visibility: ["app"]``)."""

from __future__ import annotations

import base64
import binascii
import os
import re
import secrets
import stat
import subprocess
from pathlib import Path
from typing import Any, Final

from mcp import types
from pydantic import ValidationError

from harness.asset_server import AssetSecurityError, resolve_safe_project_artifact
from harness.config import VERSION_RE, ProjectFiles, get_projects_dir
from harness.contracts import (
    ConceptSelection,
    FeedbackPin,
    FeedbackSubmission,
    LedgerEntry,
    ProjectPhase,
    ProjectState,
    utc_now,
)
from harness.io_atomic import (
    atomic_write_bytes,
    atomic_write_text,
    flock_directory,
    sha256_bytes,
    validate_png_bytes,
)
from harness.mcp.runtime import (
    APP_ONLY_META,
    MAX_ARTIFACT_B64_RAW_BYTES,
    HarnessFastMCP,
    error_result,
    tool_result,
)
from harness.project import ProjectError, append_ledger, get_iteration_dir, update_project_state
from harness.studio_state import (
    count_existing_pins,
    resolve_bambu_studio_app_path,
    resolve_strict_project_dir,
)

_SAFE_CAD_FILENAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def normalize_feedback_pin(raw: dict[str, Any], default_pin_number: int) -> FeedbackPin:
    """Normalize canonical ``FeedbackPin`` fields and brief #22 aliases."""
    if not isinstance(raw, dict):
        raise ValueError("pin must be an object")

    pin_num_raw = raw.get("pin_number", raw.get("number", default_pin_number))
    comment_raw = raw.get("comment", raw.get("note", ""))
    cam_pos = raw.get("camera_position_cad_mm", raw.get("camera_position_mm"))
    cam_tgt = raw.get("camera_target_cad_mm", raw.get("camera_target_mm"))

    normalized: dict[str, Any] = {
        "pin_number": pin_num_raw,
        "cad_mm": raw.get("cad_mm"),
        "normal_cad": raw.get("normal_cad", (0.0, 0.0, 1.0)),
        "brep_face_index": raw.get("brep_face_index"),
        "comment": str(comment_raw).strip(),
        "severity": raw.get("severity", "change"),
        "camera_position_cad_mm": cam_pos,
        "camera_target_cad_mm": cam_tgt,
    }
    return FeedbackPin.model_validate(normalized)


def decode_validated_png_b64(raw_b64: str) -> bytes:
    """Base64-decode a PNG screenshot and verify magic + full pixel decode via Pillow."""
    cleaned = raw_b64.strip()
    if cleaned.lower().startswith("data:image/png;base64,"):
        cleaned = cleaned.split(",", 1)[1].strip()
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 PNG payload: {exc}") from None
    if len(raw) == 0:
        raise ValueError("Empty PNG screenshot payload")
    if len(raw) > MAX_ARTIFACT_B64_RAW_BYTES:
        raise ValueError(
            f"PNG screenshot exceeds {MAX_ARTIFACT_B64_RAW_BYTES} byte limit ({len(raw)} bytes)"
        )
    validate_png_bytes(raw)
    return raw


def handle_app_get_studio_state(
    server: HarnessFastMCP,
    project_id: str | None = None,
    iteration: str | None = None,
) -> types.CallToolResult:
    """Fetch fresh ``StudioStatePayload`` for the 3D Studio iframe."""
    try:
        payload = server.build_studio_state(project_id=project_id, iteration=iteration)
    except (AssetSecurityError, FileNotFoundError, ValueError) as exc:
        return error_result(str(exc), error_code="studio_state_error")
    return tool_result(
        f"Studio state for {payload['active_project_id'] or 'welcome'}.",
        payload,
        enforce_model_cap=False,
    )


def handle_app_get_artifact_b64(
    server: HarnessFastMCP,
    project_id: str,
    rel_path: str,
) -> types.CallToolResult:
    """Read-only base64 fallback for artifacts <= 6 MiB inside ``projects/<project_id>/``."""
    projects_root = get_projects_dir(server.repo_root)
    try:
        resolved_file, mime_type = resolve_safe_project_artifact(
            projects_root, project_id, rel_path
        )
    except AssetSecurityError as exc:
        return error_result(str(exc), error_code="forbidden_artifact")
    except FileNotFoundError as exc:
        return error_result(str(exc), error_code="artifact_not_found")

    try:
        with resolved_file.open("rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                return error_result(
                    f"Artifact {rel_path!r} is not a regular file",
                    error_code="forbidden_artifact",
                )
            raw = fh.read(MAX_ARTIFACT_B64_RAW_BYTES + 1)
    except FileNotFoundError:
        return error_result(f"Artifact not found: {rel_path!r}", error_code="artifact_not_found")
    except OSError as exc:
        return error_result(
            f"Failed to read artifact {rel_path!r}: {exc}", error_code="artifact_read_error"
        )

    if len(raw) > MAX_ARTIFACT_B64_RAW_BYTES:
        return error_result(
            f"Artifact {rel_path!r} exceeds 6 MiB base64 fallback limit; "
            "stream it over the loopback asset server instead.",
            error_code="artifact_too_large",
            details={"size_bytes": len(raw), "max_bytes": MAX_ARTIFACT_B64_RAW_BYTES},
        )

    encoded = base64.b64encode(raw).decode("ascii")
    return tool_result(
        f"Loaded {rel_path} ({len(raw)} bytes, {mime_type}).",
        {
            "ok": True,
            "project_id": project_id,
            "rel_path": rel_path,
            "mime_type": mime_type,
            "size_bytes": len(raw),
            "sha256": sha256_bytes(raw),
            "data_b64": encoded,
        },
        enforce_model_cap=False,
    )


def handle_app_save_feedback_pin(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str,
    pin: dict[str, Any],
    screenshot_png_b64: str | None = None,
    summary: str = "",
) -> types.CallToolResult:
    """Persist a human 3D spatial annotation pin and optional PNG snapshot."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        clean_iter = iteration.strip()
        if not VERSION_RE.fullmatch(clean_iter):
            raise ProjectError(f"Invalid iteration tag {clean_iter!r}; expected vNNN")
        iter_dir = get_iteration_dir(proj_dir, clean_iter)
        if not iter_dir.is_dir():
            raise FileNotFoundError(f"Iteration {clean_iter!r} not found")
    except (AssetSecurityError, FileNotFoundError, ProjectError) as exc:
        return error_result(str(exc), error_code="feedback_target_invalid")

    png_bytes: bytes | None = None
    if screenshot_png_b64 is not None and screenshot_png_b64.strip():
        try:
            png_bytes = decode_validated_png_b64(screenshot_png_b64)
        except ValueError as exc:
            return error_result(str(exc), error_code="invalid_screenshot_png")

    interventions_dir = proj_dir / ProjectFiles.INTERVENTIONS_DIR
    interventions_dir.mkdir(parents=True, exist_ok=True)

    with flock_directory(proj_dir):
        next_num = count_existing_pins(proj_dir, clean_iter) + 1
        try:
            validated_pin = normalize_feedback_pin(pin, default_pin_number=next_num)
        except (ValidationError, ValueError) as exc:
            return error_result(f"Invalid feedback pin: {exc}", error_code="invalid_feedback_pin")

        now = utc_now()
        feedback_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(4)}"

        screenshot_rel: str | None = None
        screenshot_sha: str | None = None
        if png_bytes is not None:
            png_path = interventions_dir / f"feedback_{feedback_id}.png"
            atomic_write_bytes(png_path, png_bytes)
            screenshot_rel = str(png_path.relative_to(proj_dir))
            screenshot_sha = sha256_bytes(png_bytes)

        submission = FeedbackSubmission(
            feedback_id=feedback_id,
            project_id=proj_dir.name,
            iteration=clean_iter,
            created_at=now,
            pins=[validated_pin],
            general_comment=summary.strip(),
            screenshot_rel_path=screenshot_rel,
            screenshot_sha256=screenshot_sha,
        )
        json_path = interventions_dir / f"feedback_{feedback_id}.json"
        atomic_write_text(json_path, submission.model_dump_json(indent=2) + "\n")

    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="feedback_pin",
            project_id=proj_dir.name,
            actor="user",
            iteration=clean_iter,
            status="ok",
            artifact_sha256=screenshot_sha,
            summary=(
                f"Saved 3D feedback pin #{validated_pin.pin_number}: {validated_pin.comment}"
            ),
            details={
                "feedback_id": feedback_id,
                "cad_mm": list(validated_pin.cad_mm),
                "brep_face_index": validated_pin.brep_face_index,
            },
        ),
    )
    refreshed = server.build_studio_state(project_id=proj_dir.name, iteration=clean_iter)
    return tool_result(
        f"Saved feedback pin #{validated_pin.pin_number} ({feedback_id}) on {clean_iter}.",
        {
            "ok": True,
            "feedback_id": feedback_id,
            "submission": submission.model_dump(mode="json"),
            "pin": validated_pin.model_dump(mode="json"),
            "feedback_pins": refreshed["feedback_pins"],
        },
        enforce_model_cap=False,
    )


def handle_app_open_in_bambu_studio(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str,
    filename: str = "model.3mf",
) -> types.CallToolResult:
    """Safely open an iteration 3MF/STL/STEP in macOS ``BambuStudio.app`` when installed."""
    clean_iter = iteration.strip()
    clean_file = filename.strip()
    if not VERSION_RE.fullmatch(clean_iter):
        return error_result(f"Invalid iteration tag: {iteration!r}", error_code="invalid_iteration")
    if (
        not _SAFE_CAD_FILENAME_RE.fullmatch(clean_file)
        or ".." in clean_file
        or Path(clean_file).suffix.lower() not in {".3mf", ".stl", ".step"}
    ):
        return error_result(
            f"Invalid CAD filename {filename!r}; expected safe .3mf, .stl, or .step name.",
            error_code="invalid_filename",
        )

    rel_path = f"{ProjectFiles.ITERATIONS_DIR}/{clean_iter}/{clean_file}"
    projects_root = get_projects_dir(server.repo_root)
    try:
        resolved_file, _ = resolve_safe_project_artifact(projects_root, project_id, rel_path)
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except AssetSecurityError as exc:
        return error_result(str(exc), error_code="forbidden_artifact")
    except FileNotFoundError as exc:
        return error_result(str(exc), error_code="artifact_not_found")

    app_path = resolve_bambu_studio_app_path()
    if not app_path.exists():
        return tool_result(
            f"Bambu Studio is not installed at {app_path}. "
            f"Install BambuStudio.app to open {clean_file}.",
            {
                "ok": False,
                "opened": False,
                "status": "bambu_studio_unavailable",
                "path": str(resolved_file),
                "bambu_studio_available": False,
            },
            enforce_model_cap=False,
        )

    try:
        proc = subprocess.run(
            ["open", "-a", str(app_path), str(resolved_file)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return error_result(
            f"Failed to launch Bambu Studio: {exc}",
            error_code="bambu_launch_failed",
        )

    opened = proc.returncode == 0
    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="opened_in_bambu_studio",
            project_id=proj_dir.name,
            actor="user",
            iteration=clean_iter,
            status="ok" if opened else "fail",
            summary=(
                f"Opened {clean_file} in Bambu Studio"
                if opened
                else f"Failed opening {clean_file}"
            ),
            details={"filename": clean_file, "returncode": proc.returncode},
        ),
    )
    return tool_result(
        f"{'Opened' if opened else 'Failed to open'} {clean_file} in Bambu Studio.",
        {
            "ok": opened,
            "opened": opened,
            "status": "opened" if opened else "launch_failed",
            "path": str(resolved_file),
            "bambu_studio_available": True,
        },
        is_error=not opened,
        enforce_model_cap=False,
    )


def handle_app_select_concept(
    server: HarnessFastMCP,
    project_id: str,
    concept_id: str,
    notes: str = "",
) -> types.CallToolResult:
    """Persist user concept choice in ``concepts/selection.json`` and ``state.json``."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    clean_concept = concept_id.strip()
    if not clean_concept:
        return error_result("concept_id must not be empty", error_code="invalid_concept_id")

    concepts_dir = proj_dir / ProjectFiles.CONCEPTS_DIR
    concepts_dir.mkdir(parents=True, exist_ok=True)
    selection = ConceptSelection(
        selected_concept_id=clean_concept,
        rationale=notes.strip(),
    )

    def _apply_concept_selection(cur: ProjectState) -> ProjectState:
        atomic_write_text(
            concepts_dir / ProjectFiles.CONCEPT_SELECTION,
            selection.model_dump_json(indent=2) + "\n",
        )
        updates: dict[str, Any] = {"selected_concept_id": clean_concept}
        if cur.phase in {ProjectPhase.INTAKE, ProjectPhase.CONCEPT}:
            updates["phase"] = ProjectPhase.MODEL
        return cur.model_copy(update=updates)

    update_project_state(proj_dir, _apply_concept_selection)

    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="concept_selected",
            project_id=proj_dir.name,
            actor="user",
            status="ok",
            summary=f"Selected concept {clean_concept}",
            details={"concept_id": clean_concept, "notes": notes.strip()},
        ),
    )
    return tool_result(
        f"Selected concept {clean_concept} for {proj_dir.name}.",
        {
            "ok": True,
            "project_id": proj_dir.name,
            "selected_concept_id": clean_concept,
            "selection": selection.model_dump(mode="json"),
        },
        enforce_model_cap=False,
    )


def register_studio_app_tools(server: HarnessFastMCP) -> None:
    """Register all 5 Studio UI app-only tools (strict ``visibility: ["app"]``)."""

    @server.tool(
        name="app_get_studio_state",
        title="Studio State Refresh (App-Only)",
        description="Fetch fresh StudioStatePayload for the 3D Studio iframe.",
        meta=APP_ONLY_META,
    )
    def tool_app_get_studio_state(
        project_id: str | None = None,
        iteration: str | None = None,
    ) -> types.CallToolResult:
        return handle_app_get_studio_state(server, project_id=project_id, iteration=iteration)

    @server.tool(
        name="app_get_artifact_b64",
        title="Fetch Base64 Artifact Fallback (App-Only)",
        description=(
            "Read-only base64 fallback for artifacts <= 6 MiB inside projects/<project_id>/."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_get_artifact_b64(
        project_id: str,
        rel_path: str,
    ) -> types.CallToolResult:
        return handle_app_get_artifact_b64(server, project_id=project_id, rel_path=rel_path)

    @server.tool(
        name="app_save_feedback_pin",
        title="Save 3D Spatial Feedback Pin (App-Only)",
        description=(
            "Persist a human 3D spatial annotation pin and optional PNG snapshot "
            "to interventions/."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_save_feedback_pin(
        project_id: str,
        iteration: str,
        pin: dict[str, Any],
        screenshot_png_b64: str | None = None,
        summary: str = "",
    ) -> types.CallToolResult:
        return handle_app_save_feedback_pin(
            server,
            project_id=project_id,
            iteration=iteration,
            pin=pin,
            screenshot_png_b64=screenshot_png_b64,
            summary=summary,
        )

    @server.tool(
        name="app_open_in_bambu_studio",
        title="Open Model in Bambu Studio (App-Only)",
        description=(
            "Safely open an iteration 3MF/STL/STEP in macOS BambuStudio.app when installed."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_open_in_bambu_studio(
        project_id: str,
        iteration: str,
        filename: str = "model.3mf",
    ) -> types.CallToolResult:
        return handle_app_open_in_bambu_studio(
            server,
            project_id=project_id,
            iteration=iteration,
            filename=filename,
        )

    @server.tool(
        name="app_select_concept",
        title="Select Design Concept (App-Only)",
        description="Persist user concept choice in concepts/selection.json and state.json.",
        meta=APP_ONLY_META,
    )
    def tool_app_select_concept(
        project_id: str,
        concept_id: str,
        notes: str = "",
    ) -> types.CallToolResult:
        return handle_app_select_concept(
            server,
            project_id=project_id,
            concept_id=concept_id,
            notes=notes,
        )

    server.register_app_tool_handler("app_get_studio_state", tool_app_get_studio_state)
    server.register_app_tool_handler("app_get_artifact_b64", tool_app_get_artifact_b64)
    server.register_app_tool_handler("app_save_feedback_pin", tool_app_save_feedback_pin)
    server.register_app_tool_handler("app_open_in_bambu_studio", tool_app_open_in_bambu_studio)
    server.register_app_tool_handler("app_select_concept", tool_app_select_concept)


__all__ = [
    "decode_validated_png_b64",
    "handle_app_get_artifact_b64",
    "handle_app_get_studio_state",
    "handle_app_open_in_bambu_studio",
    "handle_app_save_feedback_pin",
    "handle_app_select_concept",
    "normalize_feedback_pin",
    "register_studio_app_tools",
]
