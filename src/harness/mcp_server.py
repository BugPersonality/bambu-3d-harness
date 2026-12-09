"""Unified Antigravity MCP Server + MCP App host for 3d-harness.

Exposes:
- Single UI resource ``ui://3d-harness/studio.html`` (``text/html;profile=mcp-app``)
  with strict loopback ``_meta.ui.csp`` origins pointing at the companion
  :class:`harness.asset_server.LoopbackAssetServer` and ``prefersBorder: False``.
- 14 model-visible tools (all returning ``CallToolResult`` with both text
  ``content`` and ``structuredContent`` safely under Antigravity's 1 MiB cap),
  including ``open_studio`` with ``aux_pane`` + ``global`` entrypoints.
- 8 app-only tools declared strictly with ``meta={"ui": {"visibility": ["app"]}}``
  so the LLM can NEVER invoke physical hardware actuation (``app_start_print``,
  ``app_start_ams_drying``) or UI-only helpers directly.
"""

from __future__ import annotations

import argparse
import ast
import base64
import binascii
import contextlib
import io
import json
import logging
import os
import re
import secrets
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Final, Literal, cast

from mcp import types
from mcp.server.fastmcp import FastMCP
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError

from harness.asset_server import (
    AssetSecurityError,
    LoopbackAssetServer,
    build_studio_state_payload,
    resolve_safe_project_artifact,
    validate_project_id,
)
from harness.cad_lib.profiles import load_calibration_profile
from harness.config import (
    MCP_APP_MIME_TYPE,
    MCP_STUDIO_RESOURCE_URI,
    STUDIO_LOOPBACK_HOST,
    IterationFiles,
    PrintFiles,
    ProjectFiles,
    get_cache_dir,
    get_p2s_template_path,
    get_projects_dir,
    get_studio_html_path,
    resolve_repo_root,
)
from harness.contracts import (
    CameraFocusTarget,
    ConceptSelection,
    CriticReviewRecord,
    DecisionCard,
    FeedbackPin,
    FeedbackSubmission,
    LedgerEntry,
    PrintChecklistAck,
    PrinterRunState,
    ProjectPhase,
    StagedAmsDryTicket,
    StagedPrintTicket,
    utc_now,
)
from harness.guards.lock_guard import LockViolationError, assert_path_unlocked
from harness.guards.print_guard import (
    PrintGuardError,
    validate_ams_drying,
    verify_print_execution,
)
from harness.guards.print_guard import (
    stage_ams_dry as guard_stage_ams_dry,
)
from harness.guards.print_guard import (
    stage_print_job as guard_stage_print_job,
)
from harness.guards.review_guard import ReviewGuardError, log_review
from harness.printer.keychain import MacOSKeychainStore
from harness.printer.p2s_adapter import BambuP2SLanAdapter, MockP2SAdapter, PrinterAdapter
from harness.project import (
    ProjectError,
    _atomic_write_text,
    _flock_directory,
    append_decision,
    append_ledger,
    get_iteration_dir,
    get_project_snapshot,
    load_project_state,
    next_iteration,
    read_decisions,
    set_project_phase,
    sha256_bytes,
    sha256_file,
)
from harness.project import (
    create_project as ledger_create_project,
)
from harness.project import (
    list_projects as ledger_list_projects,
)
from harness.render.render_pack import generate_render_pack as run_render_pack
from harness.validators.geometry_qa import run_geometry_qa as run_tier1_geometry_qa
from harness.validators.slicer_qa import run_slicer_qa as run_tier2_slicer_qa

logger = logging.getLogger(__name__)

APP_ONLY_META: Final[dict[str, Any]] = {"ui": {"visibility": ["app"]}}
STUDIO_PANE_META: Final[dict[str, Any]] = {
    "ui": {"resourceUri": MCP_STUDIO_RESOURCE_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "3D Studio"},
            {"type": "global", "title": "3D Studio"},
        ]
    },
}

MODEL_VISIBLE_TOOL_NAMES: Final[tuple[str, ...]] = (
    "list_projects",
    "create_project",
    "get_project_state",
    "build_cad_iteration",
    "run_geometry_qa",
    "run_slicer_qa",
    "generate_render_pack",
    "log_decision",
    "log_critic_review",
    "stage_print_job",
    "stage_ams_dry",
    "get_printer_telemetry",
    "pause_print",
    "open_studio",
)

APP_ONLY_TOOL_NAMES: Final[tuple[str, ...]] = (
    "app_get_studio_state",
    "app_get_artifact_b64",
    "app_save_feedback_pin",
    "app_open_in_bambu_studio",
    "app_start_print",
    "app_start_ams_drying",
    "app_capture_bed_snapshot",
    "app_select_concept",
)

_MAX_MODEL_TOOL_RESULT_BYTES: Final[int] = 950_000  # Strictly below Antigravity's 1 MiB cap
_MAX_ARTIFACT_B64_RAW_BYTES: Final[int] = 6 * 1024 * 1024  # 6 MiB raw binary cap
_MAX_STUDIO_HTML_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB Antigravity resource cap
_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"^v\d{3}$")
_PRINT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^p\d{3}$")
_SAFE_CAD_FILENAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_STAGED_AMS_DRY_FILENAME: Final[str] = "staged_ams_dry.json"

_FALLBACK_STUDIO_HTML: Final[str] = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>3D Studio (Fallback)</title></head>
<body style="background:#0F1117;color:#F1F5F9;font-family:system-ui,sans-serif;padding:24px;">
<h1>3D Studio — Bundle Not Built</h1>
<p>Build <code>studio/dist/index.html</code> via <code>pnpm --dir studio build</code>
or set <code>HARNESS_STUDIO_HTML</code>.</p>
</body>
</html>
"""

_ALLOWED_CAD_IMPORT_ROOTS: Final[frozenset[str]] = frozenset(
    {
        "__future__",
        "abc",
        "bd_warehouse",
        "bisect",
        "build123d",
        "cmath",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "ezdxf",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "library",
        "manifold3d",
        "math",
        "numbers",
        "numpy",
        "OCP",
        "operator",
        "pathlib",
        "PIL",
        "pygltflib",
        "re",
        "scipy",
        "shapely",
        "statistics",
        "string",
        "svgpathtools",
        "textwrap",
        "trimesh",
        "typing",
        "uuid",
    }
)
_ALLOWED_HARNESS_CAD_SUBMODULES: Final[frozenset[str]] = frozenset(
    {"cad_lib", "config", "contracts"}
)
_FORBIDDEN_CAD_CALL_NAMES: Final[frozenset[str]] = frozenset(
    {"eval", "exec", "__import__", "compile", "breakpoint"}
)
_FORBIDDEN_CAD_DUNDER_ATTRS: Final[frozenset[str]] = frozenset(
    {
        "__import__",
        "__builtins__",
        "__subclasses__",
        "__globals__",
        "__loader__",
        "__spec__",
        "__reduce__",
        "__reduce_ex__",
    }
)
_FORBIDDEN_CAD_METHOD_CALLS: Final[frozenset[str]] = frozenset(
    {
        "system",
        "popen",
        "rmtree",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "posix_spawn",
        "posix_spawnp",
    }
)


def _is_allowed_cad_module(module_name: str) -> bool:
    """Return True iff ``module_name`` is explicitly allowlisted for CAD scripts."""
    parts = module_name.split(".")
    if not parts or not parts[0]:
        return False
    root = parts[0]
    if root == "harness":
        return len(parts) >= 2 and parts[1] in _ALLOWED_HARNESS_CAD_SUBMODULES
    return root in _ALLOWED_CAD_IMPORT_ROOTS


def _validate_cad_script_ast(source_code: str) -> str | None:
    """Fail-closed static AST validation for LLM/user-supplied CAD scripts.

    Returns an error reason string if any forbidden import, dynamic eval/exec,
    or destructive/network/hardware call is detected; returns ``None`` if safe.
    """
    if "\x00" in source_code:
        return "CAD script contains NUL byte (rejected fail-closed)."
    try:
        tree = ast.parse(source_code)
    except (SyntaxError, ValueError) as exc:
        return f"CAD script failed syntax validation (fail-closed): {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_cad_module(alias.name):
                    return (
                        f"Forbidden import {alias.name!r} in CAD script. "
                        "Only allowlisted CAD/math modules (build123d, bd_warehouse, "
                        "harness.cad_lib, library, math, json, pathlib, numpy, shapely, "
                        "manifold3d, trimesh, OCP, etc.) are permitted."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0:
                return "Relative imports are forbidden in CAD scripts (fail-closed)."
            mod = node.module or ""
            if mod == "harness":
                for alias in node.names:
                    if alias.name == "*" or alias.name not in _ALLOWED_HARNESS_CAD_SUBMODULES:
                        return (
                            f"Forbidden import 'from harness import {alias.name}' in CAD script."
                        )
            elif not _is_allowed_cad_module(mod):
                return (
                    f"Forbidden import from {mod!r} in CAD script. "
                    "Network, hardware printer, keyring, subprocess, and filesystem-destruction "
                    "modules are prohibited inside build_cad_iteration."
                )
        elif isinstance(node, ast.Name):
            if node.id in {"__import__", "__builtins__"}:
                return f"Forbidden builtin reference {node.id!r} in CAD script."
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_CAD_DUNDER_ATTRS:
                return f"Forbidden reflection attribute {node.attr!r} in CAD script."
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CAD_CALL_NAMES:
                return f"Forbidden call {node.func.id}() in CAD script."
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _FORBIDDEN_CAD_METHOD_CALLS
            ):
                return f"Forbidden call .{node.func.attr}() in CAD script."

    return None


_CAD_SUBPROCESS_RUNNER: Final[str] = r"""
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

from harness.cad_lib.export import export_iteration_artifacts
from harness.config import IterationFiles

iter_dir = Path(os.environ["HARNESS_ITER_DIR"]).resolve()
model_py = Path(os.environ["HARNESS_MODEL_PY"]).resolve()
cad_tmpdir = Path(os.environ.get("HARNESS_CAD_TMPDIR") or tempfile.gettempdir()).resolve()
tempfile.tempdir = str(cad_tmpdir)
material = os.environ.get("HARNESS_MATERIAL", "pla_basic")
part_materials = json.loads(os.environ.get("HARNESS_PART_MATERIALS", "null"))
part_slots = json.loads(os.environ.get("HARNESS_PART_SLOTS", "null"))

_allowed_roots = (
    os.path.realpath(str(iter_dir)),
    os.path.realpath(str(cad_tmpdir)),
)

def _path_is_allowed_write(raw_path) -> bool:
    if isinstance(raw_path, int):
        return True
    try:
        p_str = os.fsdecode(raw_path)
    except TypeError:
        return False
    if "\x00" in p_str:
        return False
    resolved = os.path.realpath(p_str)
    if resolved == "/dev/null":
        return True
    for root in _allowed_roots:
        if resolved == root or resolved.startswith(root + os.sep):
            return True
    return False

_BLOCKED_NET_EVENTS = frozenset({
    "socket.connect",
    "socket.bind",
    "socket.sendto",
    "socket.sendmsg",
})
_BLOCKED_PROC_EVENTS = frozenset({
    "subprocess.Popen",
    "os.system",
    "os.posix_spawn",
    "os.posix_spawnp",
    "os.exec",
    "os.fork",
    "os.forkpty",
})
_MUTATING_FS_EVENTS = frozenset({
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.rename",
    "os.replace",
    "os.truncate",
    "os.chmod",
    "os.symlink",
    "os.link",
    "shutil.rmtree",
    "shutil.move",
    "shutil.copyfile",
    "shutil.copytree",
})
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

def _cad_audit_hook(event: str, args: tuple) -> None:
    if event in _BLOCKED_NET_EVENTS:
        raise PermissionError(f"CAD sandbox denied network operation: {event}")
    if event in _BLOCKED_PROC_EVENTS:
        raise PermissionError(f"CAD sandbox denied process execution: {event}")
    if event == "open":
        path_arg = args[0] if len(args) > 0 else None
        mode_arg = args[1] if len(args) > 1 else None
        flags_arg = args[2] if len(args) > 2 else None
        is_write = (
            (isinstance(mode_arg, str) and any(ch in mode_arg for ch in ("w", "a", "x", "+")))
            or (isinstance(flags_arg, int) and bool(flags_arg & _WRITE_FLAGS))
        )
        if is_write and path_arg is not None and not _path_is_allowed_write(path_arg):
            raise PermissionError(f"CAD sandbox denied write outside iteration dir: {path_arg!r}")
    elif event in _MUTATING_FS_EVENTS:
        for arg in args:
            if isinstance(arg, (str, bytes, os.PathLike)):
                if not _path_is_allowed_write(arg):
                    raise PermissionError(
                        f"CAD sandbox denied {event} outside iteration dir: {arg!r}"
                    )

sys.addaudithook(_cad_audit_hook)

ns = runpy.run_path(str(model_py), run_name="__main__")

has_3mf = (iter_dir / IterationFiles.MODEL_3MF).is_file()
has_glb = (iter_dir / IterationFiles.PREVIEW_GLB).is_file()
has_step = (iter_dir / IterationFiles.MODEL_STEP).is_file()

if not (has_3mf and has_glb and has_step):
    candidate = None
    for fn_name in ("build_part", "build", "create_part"):
        fn = ns.get(fn_name)
        if callable(fn):
            try:
                candidate = fn(material=material)
            except TypeError:
                candidate = fn()
            break
    if candidate is None:
        for var_name in ("PART", "RESULT", "MODEL", "part", "result", "model"):
            val = ns.get(var_name)
            if val is not None and hasattr(val, "wrapped"):
                candidate = val
                break
    if candidate is None:
        raise RuntimeError(
            "CAD script neither wrote model.step/model.3mf/preview.glb nor defined "
            "build_part()/build()/part"
        )
    res = export_iteration_artifacts(
        candidate,
        iter_dir,
        material=material,
        part_materials=part_materials,
        part_slots=part_slots,
    )
    summary = {
        "bbox_mm": list(res.bbox_mm),
        "solid_count": res.solid_count,
        "triangle_count": res.triangle_count,
        "step_sha256": res.step_sha256,
        "stl_sha256": res.stl_sha256,
        "threemf_sha256": res.threemf_sha256,
        "glb_sha256": res.glb_sha256,
    }
    print(json.dumps(summary))
"""


def _tool_result(
    text: str,
    structured: dict[str, Any],
    *,
    is_error: bool = False,
    enforce_model_cap: bool = True,
) -> types.CallToolResult:
    """Build a ``CallToolResult`` with both text ``content`` and ``structuredContent``."""
    payload = structured
    if enforce_model_cap:
        encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        if len(encoded) > _MAX_MODEL_TOOL_RESULT_BYTES:
            trimmed = dict(payload)
            for list_key in ("recent_ledger", "decisions", "feedback_pins"):
                val = trimmed.get(list_key)
                if isinstance(val, list) and len(val) > 25:
                    trimmed[list_key] = val[-25:]
            for text_key in ("brief_text", "design_active_text"):
                tval = trimmed.get(text_key)
                if isinstance(tval, str) and len(tval) > 16_000:
                    trimmed[text_key] = tval[:16_000] + "\n... [truncated]"
            trimmed["_truncated_for_mcp_cap"] = True
            re_encoded = json.dumps(trimmed, ensure_ascii=False, default=str).encode("utf-8")
            if len(re_encoded) > _MAX_MODEL_TOOL_RESULT_BYTES:
                payload = {
                    "ok": bool(trimmed.get("ok", True)),
                    "_truncated_for_mcp_cap": True,
                    "summary": text[:4096],
                    "keys": sorted(trimmed.keys()),
                }
            else:
                payload = trimmed

    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structuredContent=payload,
        isError=is_error,
    )


def _error_result(
    message: str,
    *,
    error_code: str = "error",
    details: dict[str, Any] | None = None,
) -> types.CallToolResult:
    payload: dict[str, Any] = {"ok": False, "error": error_code, "message": message}
    if details:
        payload.update(details)
    return _tool_result(message, payload, is_error=True, enforce_model_cap=False)


def _resolve_strict_project_dir(repo_root: Path, project_id: str) -> Path:
    """Resolve ``project_id`` strictly inside ``<repo_root>/projects/<project_id>``."""
    clean_pid = validate_project_id(project_id.strip())
    projects_dir = Path(os.path.realpath(get_projects_dir(repo_root)))
    candidate_raw = projects_dir / clean_pid
    if candidate_raw.is_symlink():
        raise AssetSecurityError("Project directory symlinks are forbidden")
    candidate = Path(os.path.realpath(candidate_raw))
    if (
        not candidate.is_relative_to(projects_dir)
        or candidate.parent != projects_dir
        or candidate.name != clean_pid
        or not candidate.is_dir()
        or not (candidate / ProjectFiles.STATE).is_file()
    ):
        raise FileNotFoundError(f"Project not found: {clean_pid}")
    return candidate


def _resolve_active_or_explicit_iteration(project_dir: Path, iteration: str | None) -> str:
    state = load_project_state(project_dir)
    if iteration is not None and iteration.strip():
        clean = iteration.strip()
        if not _VERSION_RE.fullmatch(clean):
            raise ProjectError(f"Invalid iteration tag {clean!r}; expected vNNN (e.g. v001)")
        iter_dir = get_iteration_dir(project_dir, clean)
        if not iter_dir.is_dir():
            raise FileNotFoundError(f"Iteration {clean!r} does not exist in {state.project_id}")
        return clean
    if state.active_version is None:
        raise ProjectError(f"Project {state.project_id!r} has no active iteration yet")
    return state.active_version


def _normalize_checklist_ack(raw: dict[str, Any]) -> tuple[PrintChecklistAck | None, list[str]]:
    """Normalize both canonical ``PrintChecklistAck`` and brief #22 aliases strictly fail-closed."""
    if not isinstance(raw, dict):
        return None, ["checklist_ack must be an object of boolean confirmations"]

    errors: list[str] = []
    if "confirmed_by_human" in raw and raw["confirmed_by_human"] is not True:
        errors.append("checklist_ack.confirmed_by_human must be True when provided")

    def _pick_bool(canonical_key: str, alias_key: str | None = None) -> bool:
        if canonical_key in raw:
            val = raw[canonical_key]
            if not isinstance(val, bool):
                errors.append(f"checklist_ack.{canonical_key} must be a boolean")
                return False
            return val is True
        if alias_key is not None and alias_key in raw:
            val = raw[alias_key]
            if not isinstance(val, bool):
                errors.append(f"checklist_ack.{alias_key} must be a boolean")
                return False
            return val is True
        return False

    ack = PrintChecklistAck(
        bed_clear_confirmed=_pick_bool("bed_clear_confirmed"),
        plate_clean_and_correct=_pick_bool("plate_clean_and_correct", "plate_verified"),
        material_and_ventilation_ok=_pick_bool(
            "material_and_ventilation_ok", "ventilation_noted"
        ),
        nozzle_and_preview_verified=_pick_bool(
            "nozzle_and_preview_verified", "nozzle_verified"
        ),
    )
    if errors:
        return None, errors
    return ack, []


def _normalize_feedback_pin(raw: dict[str, Any], default_pin_number: int) -> FeedbackPin:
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


def _decode_validated_png_b64(raw_b64: str) -> bytes:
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
    if len(raw) > _MAX_ARTIFACT_B64_RAW_BYTES:
        raise ValueError(
            f"PNG screenshot exceeds {_MAX_ARTIFACT_B64_RAW_BYTES} byte limit ({len(raw)} bytes)"
        )
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "PNG":
                raise ValueError(f"Expected PNG image, got {img.format!r}")
            w, h = img.size
            if w <= 0 or h <= 0:
                raise ValueError("PNG image has non-positive dimensions")
            img.verify()
        with Image.open(io.BytesIO(raw)) as img_load:
            img_load.load()
    except (OSError, UnidentifiedImageError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Corrupt or non-PNG screenshot payload: {exc}") from None
    return raw


def _update_iteration_ref(
    project_dir: Path,
    iteration: str,
    updates: dict[str, Any],
    *,
    advance_phase_to: ProjectPhase | None = None,
    allowed_prior_phases: set[ProjectPhase] | None = None,
) -> None:
    """Atomically update fields on one ``IterationRef`` inside ``state.json``."""
    with _flock_directory(project_dir):
        state = load_project_state(project_dir)
        new_iters = [
            ref.model_copy(update=updates) if ref.version == iteration else ref
            for ref in state.iterations
        ]
        state_updates: dict[str, Any] = {
            "iterations": new_iters,
            "updated_at": utc_now(),
        }
        if advance_phase_to is not None and (
            allowed_prior_phases is None or state.phase in allowed_prior_phases
        ):
            state_updates["phase"] = advance_phase_to
        updated = state.model_copy(update=state_updates)
        _atomic_write_text(
            project_dir / ProjectFiles.STATE,
            updated.model_dump_json(indent=2) + "\n",
        )


def _count_existing_pins(project_dir: Path, iteration: str) -> int:
    interventions_dir = project_dir / ProjectFiles.INTERVENTIONS_DIR
    if not interventions_dir.is_dir():
        return 0
    total = 0
    for fpath in sorted(interventions_dir.glob("feedback_*.json")):
        try:
            sub = FeedbackSubmission.model_validate_json(fpath.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError):
            continue
        if sub.iteration == iteration:
            total += len(sub.pins)
    return total


def _build_default_adapter() -> PrinterAdapter:
    """Select Phase 1 LAN adapter if enabled & Keychain configured, else MockP2SAdapter."""
    mode = os.environ.get("HARNESS_PRINTER_MODE", "mock").strip().lower()
    if mode in {"lan", "phase1", "phase1_lan", "phase1_lan_dev"}:
        store = MacOSKeychainStore()
        if store.has_credentials():
            adapter = BambuP2SLanAdapter(store)
            try:
                adapter.connect()
            except Exception as exc:
                logger.warning("BambuP2SLanAdapter initial connect deferred: %s", exc)
            return adapter
        logger.warning(
            "HARNESS_PRINTER_MODE=%r requested but no macOS Keychain credentials found; "
            "falling back to MockP2SAdapter",
            mode,
        )
    return MockP2SAdapter()


class HarnessFastMCP(FastMCP):
    """``FastMCP`` server owning the companion loopback asset server and printer adapter."""

    def __init__(
        self,
        name: str,
        *,
        repo_root: Path,
        asset_server: LoopbackAssetServer,
        adapter: PrinterAdapter,
        studio_html_path: Path | None,
        allow_missing_studio_html: bool,
    ) -> None:
        super().__init__(name)
        self.repo_root: Path = repo_root
        self.asset_server: LoopbackAssetServer = asset_server
        self.adapter: PrinterAdapter = adapter
        self.studio_html_path: Path | None = studio_html_path
        self.allow_missing_studio_html: bool = allow_missing_studio_html
        self.staged_ams_dry: StagedAmsDryTicket | None = None

    def resolve_studio_html_path(self) -> Path:
        """Resolve 3D Studio HTML path (explicit -> ``HARNESS_STUDIO_HTML`` -> ``studio/dist``)."""
        if self.studio_html_path is not None:
            return self.studio_html_path
        return get_studio_html_path(self.repo_root)

    def build_studio_state(
        self,
        project_id: str | None = None,
        iteration: str | None = None,
        asset_base_url: str | None = None,
    ) -> dict[str, Any]:
        """Build the canonical ``StudioStatePayload`` using live adapter telemetry."""
        origin = asset_base_url if asset_base_url is not None else self.asset_server.base_url
        return build_studio_state_payload(
            self.repo_root,
            origin,
            project_id=project_id,
            iteration=iteration,
            telemetry=self.adapter.get_telemetry(),
            staged_ams_dry=self.staged_ams_dry,
        )

    def close(self) -> None:
        """Disconnect printer adapter and stop the companion loopback asset server cleanly."""
        with contextlib.suppress(Exception):
            self.adapter.disconnect()
        self.asset_server.stop()

    def __enter__(self) -> HarnessFastMCP:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def create_mcp_server(
    repo_root: Path | None = None,
    *,
    adapter: PrinterAdapter | None = None,
    studio_html_path: Path | str | None = None,
    asset_host: str = STUDIO_LOOPBACK_HOST,
    asset_port: int = 0,
    allow_missing_studio_html: bool = False,
) -> HarnessFastMCP:
    """Create and configure the unified ``3d-harness`` FastMCP server.

    Starts the read-only loopback ``127.0.0.1`` asset server BEFORE registering
    ``ui://3d-harness/studio.html`` so ``_meta.ui.csp`` contains the exact bound
    origin ``http://127.0.0.1:<port>``.
    """
    resolved_root = (
        Path(repo_root).expanduser().resolve() if repo_root is not None else resolve_repo_root()
    )
    explicit_html = (
        Path(studio_html_path).expanduser().resolve() if studio_html_path is not None else None
    )
    resolved_adapter = adapter if adapter is not None else _build_default_adapter()

    asset_server = LoopbackAssetServer(
        repo_root=resolved_root,
        host=asset_host,
        port=asset_port,
        studio_html_path=explicit_html,
    )
    asset_origin = asset_server.start()

    server = HarnessFastMCP(
        "3d-harness",
        repo_root=resolved_root,
        asset_server=asset_server,
        adapter=resolved_adapter,
        studio_html_path=explicit_html,
        allow_missing_studio_html=allow_missing_studio_html,
    )
    asset_server.set_studio_state_provider(
        lambda pid, it, origin: server.build_studio_state(
            project_id=pid,
            iteration=it,
            asset_base_url=origin,
        )
    )

    # -----------------------------------------------------------------------
    # UI Resource: ui://3d-harness/studio.html
    # -----------------------------------------------------------------------
    studio_resource_meta: dict[str, Any] = {
        "ui": {
            "prefersBorder": False,
            "csp": {
                "connectDomains": [asset_origin],
                "resourceDomains": [asset_origin],
            },
        }
    }

    @server.resource(
        MCP_STUDIO_RESOURCE_URI,
        name="3D Studio",
        description=(
            "Interactive Antigravity 3D CAD inspector, Pre-Flight Safety Gate, "
            "and AMS 2 Pro controller."
        ),
        mime_type=MCP_APP_MIME_TYPE,
        meta=studio_resource_meta,
    )
    def read_studio_html() -> str:
        html_path = server.resolve_studio_html_path()
        if not html_path.is_file():
            if server.allow_missing_studio_html:
                return _FALLBACK_STUDIO_HTML
            raise FileNotFoundError(
                f"3D Studio HTML bundle not found at {html_path}. "
                "Build it with `pnpm --dir studio build` or set HARNESS_STUDIO_HTML."
            )
        raw = html_path.read_bytes()
        if len(raw) == 0:
            raise ValueError(f"3D Studio HTML bundle is empty: {html_path}")
        if len(raw) > _MAX_STUDIO_HTML_BYTES:
            raise ValueError(
                f"3D Studio HTML bundle ({len(raw)} bytes) exceeds Antigravity 10 MiB limit"
            )
        return raw.decode("utf-8")

    # -----------------------------------------------------------------------
    # Model-Visible Tools (14)
    # -----------------------------------------------------------------------
    @server.tool(
        name="list_projects",
        title="List 3D Projects",
        description=(
            "List all durable 3d-harness projects under projects/ sorted by most recently updated."
        ),
    )
    def tool_list_projects() -> types.CallToolResult:
        summaries = ledger_list_projects(repo_root=server.repo_root)
        items = [s.model_dump(mode="json") for s in summaries]
        text = (
            f"Found {len(items)} project(s): " + ", ".join(s.project_id for s in summaries[:10])
            if items
            else "No projects found in projects/."
        )
        return _tool_result(text, {"count": len(items), "projects": items})

    @server.tool(
        name="create_project",
        title="Create 3D Project",
        description="Scaffold a new durable project directory under projects/<YYYY-MM-DD>-<slug>/.",
    )
    def tool_create_project(
        slug: str,
        goal: str,
        track: str = "parametric_cad",
        tier: str = "T1_express",
        title: str | None = None,
        date_str: str | None = None,
    ) -> types.CallToolResult:
        try:
            proj_dir = ledger_create_project(
                slug=slug,
                goal=goal,
                track=track,
                tier=tier,
                title=title,
                date_str=date_str,
                repo_root=server.repo_root,
                actor="mcp",
            )
        except (ProjectError, FileExistsError, ValueError) as exc:
            return _error_result(str(exc), error_code="create_project_failed")

        state = load_project_state(proj_dir)
        return _tool_result(
            f"Created project {state.project_id} ({state.track.value}, {state.tier.value}).",
            {
                "ok": True,
                "project_id": state.project_id,
                "project_dir": str(proj_dir),
                "state": state.model_dump(mode="json"),
            },
        )

    @server.tool(
        name="get_project_state",
        title="Get Project State",
        description=(
            "Return structured project state, compiled design constraints, decisions, QA, "
            "and artifacts."
        ),
    )
    def tool_get_project_state(
        project_id: str,
        ledger_limit: int = 25,
    ) -> types.CallToolResult:
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return _error_result(str(exc), error_code="project_not_found")

        clamped_limit = max(0, min(int(ledger_limit), 100))
        snapshot = get_project_snapshot(proj_dir, ledger_limit=clamped_limit)
        st = snapshot.state
        summary = (
            f"Project {st.project_id}: phase={st.phase.value}, "
            f"active={st.active_version or 'none'}, iterations={len(st.iterations)}, "
            f"locked={len(st.locked)}, decisions={len(snapshot.decisions)}."
        )
        return _tool_result(summary, snapshot.model_dump(mode="json"))

    @server.tool(
        name="build_cad_iteration",
        title="Build CAD Iteration",
        description=(
            "Create or build a CAD iteration in an isolated subprocess, enforcing lock_guard "
            "and exporting STEP, STL, Bambu 3MF, and glTF 2.0 preview.glb."
        ),
    )
    def tool_build_cad_iteration(
        project_id: str,
        script_code: str | None = None,
        script_path: str | None = None,
        preset: str | None = None,
        iteration: str | None = None,
        material: str = "pla_basic",
        part_materials: list[str] | None = None,
        part_slots: list[int] | None = None,
        summary: str = "",
        parameters: dict[str, Any] | None = None,
        timeout_s: int = 120,
    ) -> types.CallToolResult:
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return _error_result(str(exc), error_code="project_not_found")

        # Step 1: Validate all script/preset inputs BEFORE allocating any new iteration
        resolved_source_code: str | None = None
        if preset is not None:
            if preset != "p2s_calibration_coupon":
                return _error_result(
                    f"Unsupported CAD preset {preset!r}; expected 'p2s_calibration_coupon'.",
                    error_code="invalid_preset",
                )
            resolved_source_code = (
                "from harness.cad_lib.coupons import build_p2s_calibration_coupon\n\n"
                f"def build_part(material={material!r}):\n"
                "    return build_p2s_calibration_coupon(material=material)\n"
            )
        elif script_code is not None:
            if not script_code.strip():
                return _error_result("script_code must not be empty", error_code="invalid_script")
            resolved_source_code = script_code
        elif script_path is not None:
            raw_sp = Path(script_path)
            if "\x00" in script_path or "\\" in script_path:
                return _error_result(
                    f"Invalid script_path {script_path!r}", error_code="invalid_script_path"
                )
            proj_real = Path(os.path.realpath(proj_dir))
            cand_sp = Path(
                os.path.realpath(raw_sp if raw_sp.is_absolute() else (proj_real / raw_sp))
            )
            if not cand_sp.is_relative_to(proj_real) or not cand_sp.is_file():
                return _error_result(
                    f"script_path {script_path!r} must exist inside the project directory",
                    error_code="invalid_script_path",
                )
            rel_sp = cand_sp.relative_to(proj_real)
            if cand_sp.suffix.lower() != ".py" or any(p.startswith(".") for p in rel_sp.parts):
                return _error_result(
                    f"script_path {script_path!r} must be a non-hidden .py file inside project",
                    error_code="invalid_script_path",
                )
            resolved_source_code = cand_sp.read_text(encoding="utf-8")
            if not resolved_source_code.strip():
                return _error_result(
                    f"script_path {script_path!r} is empty", error_code="invalid_script"
                )
        elif iteration is None:
            return _error_result(
                "Provide script_code, script_path, preset='p2s_calibration_coupon', "
                "or an existing unlocked iteration with model.py.",
                error_code="missing_cad_script",
            )

        # Fail-closed static AST validation BEFORE allocating any iteration or writing model.py
        if resolved_source_code is not None:
            ast_err = _validate_cad_script_ast(resolved_source_code)
            if ast_err is not None:
                return _error_result(ast_err, error_code="cad_script_forbidden")

        cad_output_names = (
            IterationFiles.MODEL_PY,
            IterationFiles.MODEL_STEP,
            IterationFiles.MODEL_STL,
            IterationFiles.MODEL_3MF,
            IterationFiles.PREVIEW_GLB,
        )

        try:
            if iteration is None:
                iter_dir = next_iteration(
                    proj_dir,
                    summary=summary,
                    material=material,
                    parameters=parameters,
                    part_materials=part_materials,
                    repo_root=server.repo_root,
                    actor="mcp",
                )
                ver = iter_dir.name
            else:
                ver = iteration.strip()
                iter_dir = get_iteration_dir(proj_dir, ver)
                # Enforce lock_guard across iter_dir AND every output CAD artifact
                assert_path_unlocked(iter_dir, project_dir=proj_dir)
                for fname in cad_output_names:
                    assert_path_unlocked(iter_dir / fname, project_dir=proj_dir)
                if not iter_dir.is_dir():
                    return _error_result(
                        f"Iteration {ver!r} does not exist; omit iteration to allocate next vNNN.",
                        error_code="iteration_not_found",
                    )

            model_py = iter_dir / IterationFiles.MODEL_PY
            assert_path_unlocked(iter_dir, project_dir=proj_dir)
            for fname in cad_output_names:
                assert_path_unlocked(iter_dir / fname, project_dir=proj_dir)

            if resolved_source_code is not None:
                _atomic_write_text(model_py, resolved_source_code)
            elif not model_py.is_file():
                return _error_result(
                    "Provide script_code, script_path, preset='p2s_calibration_coupon', "
                    "or an existing iterations/vNNN/model.py.",
                    error_code="missing_cad_script",
                )
            else:
                existing_err = _validate_cad_script_ast(model_py.read_text(encoding="utf-8"))
                if existing_err is not None:
                    return _error_result(existing_err, error_code="cad_script_forbidden")
        except (LockViolationError, ProjectError, OSError) as exc:
            return _error_result(str(exc), error_code="cad_prepare_failed")

        clamped_timeout = max(5, min(int(timeout_s), 300))
        env = dict(os.environ)
        src_dir = str((resolve_repo_root() / "src").resolve())
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}:{existing_py}" if existing_py else src_dir
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HARNESS_REPO_ROOT"] = str(server.repo_root)
        env["HARNESS_PROJECT_DIR"] = str(proj_dir)
        env["HARNESS_ITER_DIR"] = str(iter_dir)
        env["HARNESS_MODEL_PY"] = str(model_py)
        env["HARNESS_MATERIAL"] = material
        env["HARNESS_PART_MATERIALS"] = json.dumps(part_materials)
        env["HARNESS_PART_SLOTS"] = json.dumps(part_slots)

        try:
            with tempfile.TemporaryDirectory(prefix="harness-cad-tmp-") as cad_tmp:
                env["HARNESS_CAD_TMPDIR"] = cad_tmp
                env["TMPDIR"] = cad_tmp
                env["TEMP"] = cad_tmp
                env["TMP"] = cad_tmp
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", _CAD_SUBPROCESS_RUNNER],
                    cwd=str(iter_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=clamped_timeout,
                    check=False,
                )
        except subprocess.TimeoutExpired:
            return _error_result(
                f"CAD build timed out after {clamped_timeout} s in {ver}.",
                error_code="cad_timeout",
            )
        except OSError as exc:
            return _error_result(
                f"Failed to execute CAD subprocess: {exc}", error_code="cad_exec_error"
            )

        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            return _error_result(
                f"CAD build failed (exit={proc.returncode}) in {ver}: {err_tail}",
                error_code="cad_build_failed",
                details={"iteration": ver, "returncode": proc.returncode, "stderr_tail": err_tail},
            )

        runner_meta: dict[str, Any] = {}
        for line in reversed(proc.stdout.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, dict):
                        runner_meta = parsed
                        break
                except ValueError:
                    continue

        artifacts: dict[str, str] = {}
        digests: dict[str, str] = {}
        for fname in (
            IterationFiles.MODEL_STEP,
            IterationFiles.MODEL_STL,
            IterationFiles.MODEL_3MF,
            IterationFiles.PREVIEW_GLB,
        ):
            fpath = iter_dir / fname
            if fpath.is_file():
                artifacts[fname] = str(fpath.relative_to(proj_dir))
                digests[fname] = sha256_file(fpath)

        primary_sha = (
            digests.get(IterationFiles.MODEL_3MF)
            or digests.get(IterationFiles.MODEL_STEP)
            or digests.get(IterationFiles.MODEL_STL)
        )
        _update_iteration_ref(
            proj_dir,
            ver,
            {"model_sha256": primary_sha},
            advance_phase_to=ProjectPhase.MODEL,
            allowed_prior_phases={ProjectPhase.INTAKE, ProjectPhase.CONCEPT},
        )
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="cad_built",
                project_id=proj_dir.name,
                actor="mcp",
                iteration=ver,
                status="ok",
                artifact_sha256=primary_sha,
                summary=f"Built CAD iteration {ver} ({material})",
                details={
                    "material": material,
                    "artifacts": sorted(artifacts.keys()),
                    "bbox_mm": runner_meta.get("bbox_mm"),
                },
            ),
        )
        return _tool_result(
            f"Built CAD iteration {ver} in {proj_dir.name} ({len(artifacts)} artifacts exported).",
            {
                "ok": True,
                "project_id": proj_dir.name,
                "iteration": ver,
                "material": material,
                "artifacts": artifacts,
                "sha256": digests,
                "bbox_mm": runner_meta.get("bbox_mm"),
                "solid_count": runner_meta.get("solid_count"),
                "triangle_count": runner_meta.get("triangle_count"),
            },
        )

    @server.tool(
        name="run_geometry_qa",
        title="Run Tier 1 Geometry QA",
        description=(
            "Run deterministic Tier 1 B-Rep, manifold, overhang, Z-slice wall, and stability QA."
        ),
    )
    def tool_run_geometry_qa(
        project_id: str,
        iteration: str | None = None,
        material: str | None = None,
        part_materials: list[str] | None = None,
        ams_mode: bool = True,
        plate_coordinates: bool = False,
    ) -> types.CallToolResult:
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
            ver = _resolve_active_or_explicit_iteration(proj_dir, iteration)
            iter_dir = get_iteration_dir(proj_dir, ver)
            qa_path = iter_dir / IterationFiles.QA_GEOMETRY
            assert_path_unlocked(iter_dir, project_dir=proj_dir)
            assert_path_unlocked(qa_path, project_dir=proj_dir)
            assert_path_unlocked(
                iter_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET4_FOOTPRINT,
                project_dir=proj_dir,
            )
        except (
            AssetSecurityError,
            FileNotFoundError,
            ProjectError,
            LockViolationError,
        ) as exc:
            return _error_result(str(exc), error_code="geometry_qa_blocked")

        model_file: Path | None = None
        for name in (
            IterationFiles.MODEL_3MF,
            IterationFiles.MODEL_STL,
            IterationFiles.PREVIEW_GLB,
        ):
            cand = iter_dir / name
            if cand.is_file():
                model_file = cand
                break
        if model_file is None:
            return _error_result(
                f"No model artifact (.3mf, .stl, preview.glb) found in {ver}",
                error_code="model_missing",
            )

        step_cand = iter_dir / IterationFiles.MODEL_STEP
        step_file = step_cand if step_cand.is_file() else None

        resolved_mat = material or "pla_basic"
        params_path = iter_dir / IterationFiles.PARAMS_JSON
        if material is None and params_path.is_file():
            try:
                p_data = json.loads(params_path.read_text(encoding="utf-8"))
                if isinstance(p_data, dict) and p_data.get("material"):
                    resolved_mat = str(p_data["material"])
                if part_materials is None and isinstance(p_data.get("part_materials"), list):
                    part_materials = [str(m) for m in p_data["part_materials"]]
            except (OSError, ValueError):
                pass

        try:
            cal_profile = load_calibration_profile(repo_root=server.repo_root)
            report = run_tier1_geometry_qa(
                model_file,
                step_path=step_file,
                material=resolved_mat,
                part_materials=part_materials,
                profile=cal_profile,
                ams_mode=ams_mode,
                plate_coordinates=plate_coordinates,
            )
        except Exception as exc:
            return _error_result(f"Geometry QA error: {exc}", error_code="geometry_qa_error")

        # Normalize paths inside report to project-relative paths for clean containment
        rel_updates: dict[str, Any] = {"model_path": str(model_file.relative_to(proj_dir))}
        if step_file is not None:
            rel_updates["step_path"] = str(step_file.relative_to(proj_dir))
        if report.footprint_image_path:
            fp = Path(report.footprint_image_path).resolve()
            if fp.is_relative_to(proj_dir.resolve()):
                rel_updates["footprint_image_path"] = str(fp.relative_to(proj_dir.resolve()))
        portable_report = report.model_copy(update=rel_updates)

        _atomic_write_text(qa_path, portable_report.model_dump_json(indent=2) + "\n")
        qa_sha = sha256_file(qa_path)
        _update_iteration_ref(
            proj_dir,
            ver,
            {"qa_geometry_ok": portable_report.ok, "model_sha256": portable_report.model_sha256},
            advance_phase_to=ProjectPhase.QA,
            allowed_prior_phases={ProjectPhase.INTAKE, ProjectPhase.CONCEPT, ProjectPhase.MODEL},
        )
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="geometry_qa",
                project_id=proj_dir.name,
                actor="mcp",
                iteration=ver,
                status="ok" if portable_report.status == "pass" else (
                    "warn" if portable_report.status == "warn" else "fail"
                ),
                artifact_sha256=qa_sha,
                summary=f"Tier 1 Geometry QA {portable_report.status.upper()} on {ver}",
                details={"findings_count": len(portable_report.findings)},
            ),
        )
        payload = portable_report.model_dump(mode="json")
        payload["qa_geometry_sha256"] = qa_sha
        return _tool_result(
            f"Tier 1 Geometry QA on {proj_dir.name}/{ver}: {portable_report.status.upper()} "
            f"(ok={portable_report.ok}, findings={len(portable_report.findings)}).",
            payload,
        )

    @server.tool(
        name="run_slicer_qa",
        title="Run Tier 2 Slicer QA",
        description="Run headless Bambu Studio CLI slicing (or return honest slicer_unavailable).",
    )
    def tool_run_slicer_qa(
        project_id: str,
        iteration: str | None = None,
        timeout_s: int = 180,
    ) -> types.CallToolResult:
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
            ver = _resolve_active_or_explicit_iteration(proj_dir, iteration)
            iter_dir = get_iteration_dir(proj_dir, ver)
            slice_qa_path = iter_dir / IterationFiles.QA_SLICE
            plate_out_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
            assert_path_unlocked(iter_dir, project_dir=proj_dir)
            assert_path_unlocked(slice_qa_path, project_dir=proj_dir)
            assert_path_unlocked(plate_out_path, project_dir=proj_dir)
        except (
            AssetSecurityError,
            FileNotFoundError,
            ProjectError,
            LockViolationError,
        ) as exc:
            return _error_result(str(exc), error_code="slicer_qa_blocked")

        model_file: Path | None = None
        for name in (IterationFiles.MODEL_3MF, IterationFiles.MODEL_STL):
            cand = iter_dir / name
            if cand.is_file():
                model_file = cand
                break
        if model_file is None:
            return _error_result(
                f"No sliceable .3mf or .stl found in {ver}",
                error_code="model_missing",
            )

        clamped_timeout = max(10, min(int(timeout_s), 600))
        report = run_tier2_slicer_qa(
            model_file,
            out_plate_path=iter_dir / IterationFiles.PLATE_GCODE_3MF,
            template_path=get_p2s_template_path(server.repo_root),
            timeout_s=clamped_timeout,
        )
        if report.plate_path:
            pp = Path(report.plate_path).resolve()
            if pp.is_relative_to(proj_dir.resolve()):
                report = report.model_copy(
                    update={"plate_path": str(pp.relative_to(proj_dir.resolve()))}
                )

        _atomic_write_text(slice_qa_path, report.model_dump_json(indent=2) + "\n")
        slice_sha = sha256_file(slice_qa_path)
        _update_iteration_ref(
            proj_dir,
            ver,
            {"qa_slice_ok": report.ok},
            advance_phase_to=ProjectPhase.SLICE,
            allowed_prior_phases={ProjectPhase.MODEL, ProjectPhase.QA},
        )
        ledger_status: Literal["ok", "warn", "fail"] = (
            "ok"
            if report.status == "pass"
            else ("warn" if report.status in {"warn", "slicer_unavailable"} else "fail")
        )
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="slicer_qa",
                project_id=proj_dir.name,
                actor="mcp",
                iteration=ver,
                status=ledger_status,
                artifact_sha256=slice_sha,
                summary=f"Tier 2 Slicer QA {report.status.upper()} on {ver}",
                details={"plate_sha256": report.plate_sha256},
            ),
        )
        payload = report.model_dump(mode="json")
        payload["qa_slice_sha256"] = slice_sha
        return _tool_result(
            f"Tier 2 Slicer QA on {proj_dir.name}/{ver}: "
            f"{report.status.upper()} — {report.message}",
            payload,
        )

    @server.tool(
        name="generate_render_pack",
        title="Generate 4-Sheet Diagnostic Render Pack",
        description=(
            "Render 4 diagnostic PNG sheets (iso, ortho+dims, sections, printability) "
            "for Tier 3 review."
        ),
    )
    def tool_generate_render_pack(
        project_id: str,
        iteration: str | None = None,
        backend: str = "auto",
    ) -> types.CallToolResult:
        if backend not in {"auto", "playwright", "python"}:
            return _error_result(
                f"Invalid render backend {backend!r}; expected 'auto', 'playwright', or 'python'.",
                error_code="invalid_backend",
            )
        typed_backend = cast(Literal["auto", "playwright", "python"], backend)
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
            ver = _resolve_active_or_explicit_iteration(proj_dir, iteration)
            manifest = run_render_pack(
                proj_dir,
                ver,
                asset_base_url=server.asset_server.base_url,
                studio_html_path=server.studio_html_path,
                repo_root=server.repo_root,
                backend=typed_backend,
            )
        except (
            AssetSecurityError,
            FileNotFoundError,
            ProjectError,
            LockViolationError,
            RuntimeError,
            ValueError,
        ) as exc:
            return _error_result(str(exc), error_code="render_pack_failed")

        render_hashes = {s.name: s.sha256 for s in manifest.sheets}
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="render_pack",
                project_id=proj_dir.name,
                actor="mcp",
                iteration=ver,
                status="ok",
                summary=f"Generated {len(manifest.sheets)} diagnostic sheets for {ver}",
                details={
                    "renderer": manifest.sheets[0].renderer if manifest.sheets else "unknown",
                    "sheets": list(render_hashes.keys()),
                },
            ),
        )
        payload = manifest.model_dump(mode="json")
        payload["render_sha256"] = render_hashes
        return _tool_result(
            f"Generated {len(manifest.sheets)} diagnostic render sheets "
            f"for {proj_dir.name}/{ver}.",
            payload,
        )

    @server.tool(
        name="log_decision",
        title="Log Decision Card",
        description=(
            "Append a structured Mini-ADR DecisionCard to decisions.jsonl "
            "for 3D Studio visibility."
        ),
    )
    def tool_log_decision(
        project_id: str,
        title: str,
        rationale: str,
        category: str = "dfam",
        decision_id: str | None = None,
        iteration: str | None = None,
        alternatives: list[str] | None = None,
        supersedes: str | None = None,
        focus: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> types.CallToolResult:
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return _error_result(str(exc), error_code="project_not_found")

        try:
            focus_obj = CameraFocusTarget.model_validate(focus) if focus is not None else None
            with _flock_directory(proj_dir):
                existing = read_decisions(proj_dir)
                resolved_id = (
                    decision_id.strip()
                    if decision_id and decision_id.strip()
                    else f"D-{len(existing) + 1:03d}"
                )
                state = load_project_state(proj_dir)
                resolved_iter = iteration if iteration is not None else state.active_version
                card = DecisionCard.model_validate(
                    {
                        "id": resolved_id,
                        "iteration": resolved_iter,
                        "category": category,
                        "title": title,
                        "rationale": rationale,
                        "alternatives": list(alternatives) if alternatives else [],
                        "supersedes": supersedes,
                        "focus": focus_obj,
                        "metrics": dict(metrics) if metrics else {},
                    }
                )
                saved = append_decision(proj_dir, card, actor="mcp")
        except (ValidationError, ValueError, OSError) as exc:
            return _error_result(str(exc), error_code="invalid_decision")

        return _tool_result(
            f"Logged decision [{saved.id}] {saved.title} in {proj_dir.name}.",
            {
                "ok": True,
                "project_id": proj_dir.name,
                "decision": saved.model_dump(mode="json"),
            },
        )

    @server.tool(
        name="log_critic_review",
        title="Log Critic Review (Fail-Closed)",
        description=(
            "Persist a Tier 3 CriticReviewRecord via fail-closed SHA-256 proof verification."
        ),
    )
    def tool_log_critic_review(
        project_id: str,
        iteration: str,
        verdict: str,
        summary: str,
        evidence: dict[str, Any],
        blind_read_description: str = "",
        vqa_checks: list[dict[str, Any]] | None = None,
        defect_classes: list[str] | None = None,
        slicer_unavailable_acknowledged: bool = False,
        recommended_actions: list[str] | None = None,
    ) -> types.CallToolResult:
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return _error_result(str(exc), error_code="project_not_found")

        try:
            record = CriticReviewRecord.model_validate(
                {
                    "iteration": iteration,
                    "verdict": verdict,
                    "summary": summary,
                    "blind_read_description": blind_read_description,
                    "vqa_checks": list(vqa_checks) if vqa_checks else [],
                    "defect_classes": list(defect_classes) if defect_classes else [],
                    "evidence": evidence,
                    "slicer_unavailable_acknowledged": slicer_unavailable_acknowledged,
                    "recommended_actions": (
                        list(recommended_actions) if recommended_actions else []
                    ),
                }
            )
            saved = log_review(proj_dir, record, actor="critic-reviewer")
        except ReviewGuardError as exc:
            return _error_result(
                str(exc),
                error_code="review_blocked",
                details={"reasons": exc.reasons},
            )
        except (LockViolationError, ValidationError, ProjectError, ValueError) as exc:
            return _error_result(str(exc), error_code="review_invalid")

        return _tool_result(
            f"Logged Tier 3 critic review ({saved.verdict.value}) "
            f"for {proj_dir.name}/{saved.iteration}.",
            {"ok": True, "project_id": proj_dir.name, "review": saved.model_dump(mode="json")},
        )

    @server.tool(
        name="stage_print_job",
        title="Stage Print Job (No Physical Actuation)",
        description=(
            "Verify Tier 1/2/3 proofs and SHA-256 of plate.gcode.3mf, and stage "
            "prints/pNNN/staged.json for human confirmation in 3D Studio. Never starts printing."
        ),
    )
    def tool_stage_print_job(
        project_id: str,
        iteration: str,
        material_info: dict[str, Any] | None = None,
        require_tier3_pass: bool = True,
    ) -> types.CallToolResult:
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return _error_result(str(exc), error_code="project_not_found")

        try:
            ticket = guard_stage_print_job(
                proj_dir,
                iteration,
                material_info=material_info,
                require_tier3_pass=require_tier3_pass,
                actor="mcp",
            )
        except PrintGuardError as exc:
            return _error_result(
                str(exc),
                error_code="print_staging_blocked",
                details={"staged": False, "reasons": exc.reasons},
            )
        except (ProjectError, ValueError, FileNotFoundError) as exc:
            return _error_result(str(exc), error_code="print_staging_error")

        cur_state = load_project_state(proj_dir)
        if cur_state.phase not in {ProjectPhase.PRINT, ProjectPhase.RETRO, ProjectPhase.DONE}:
            set_project_phase(
                proj_dir,
                ProjectPhase.PREFLIGHT,
                actor="mcp",
                summary=f"Staged print ticket {ticket.ticket_id} for {iteration}",
            )

        return _tool_result(
            f"Staged print ticket {ticket.ticket_id} for {proj_dir.name}/{iteration} "
            f"(plate SHA-256: {ticket.plate_sha256[:12]}...). "
            "Open 3D Studio Pre-Flight to confirm & start.",
            {"ok": True, "staged": True, "ticket": ticket.model_dump(mode="json")},
        )

    @server.tool(
        name="stage_ams_dry",
        title="Stage AMS 2 Pro Drying Cycle (No Physical Actuation)",
        description=(
            "Create a validated StagedAmsDryTicket for human confirmation in 3D Studio. "
            "Temperatures > 48 C enforce mandatory PLA/TPU removal flag. Never starts drying."
        ),
    )
    def tool_stage_ams_dry(
        target_material: str,
        temp_c: float,
        duration_h: float,
        ams_id: int = 0,
        project_id: str | None = None,
        rotate_tray: bool = False,
        has_external_24v_adapter: bool = False,
    ) -> types.CallToolResult:
        proj_dir: Path | None = None
        resolved_pid: str | None = None
        if project_id is not None and project_id.strip():
            try:
                proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
                resolved_pid = proj_dir.name
            except (AssetSecurityError, FileNotFoundError) as exc:
                return _error_result(str(exc), error_code="project_not_found")

        try:
            ticket = guard_stage_ams_dry(
                target_material=target_material,
                temp_c=temp_c,
                duration_h=duration_h,
                ams_id=ams_id,
                project_id=resolved_pid,
                rotate_tray=rotate_tray,
                has_external_24v_adapter=has_external_24v_adapter,
            )
        except (ValidationError, ValueError) as exc:
            return _error_result(str(exc), error_code="invalid_ams_dry_ticket")

        server.staged_ams_dry = ticket
        if proj_dir is not None:
            prints_dir = proj_dir / ProjectFiles.PRINTS_DIR
            prints_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(
                prints_dir / _STAGED_AMS_DRY_FILENAME,
                ticket.model_dump_json(indent=2) + "\n",
            )
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="ams_dry_staged",
                    project_id=proj_dir.name,
                    actor="mcp",
                    ticket_id=ticket.ticket_id,
                    status="ok",
                    summary=(
                        f"Staged AMS 2 Pro dry {temp_c:g} C / {duration_h:g} h ({target_material})"
                    ),
                    details={
                        "temp_c": temp_c,
                        "duration_h": duration_h,
                        "requires_pla_removal": ticket.requires_pla_removal,
                    },
                ),
            )

        return _tool_result(
            f"Staged AMS 2 Pro drying ticket {ticket.ticket_id} ({temp_c:g} C / {duration_h:g} h). "
            "Human confirmation in 3D Studio is required to start drying.",
            {"ok": True, "staged": True, "ticket": ticket.model_dump(mode="json")},
        )

    @server.tool(
        name="get_printer_telemetry",
        title="Get Bambu P2S Telemetry",
        description=(
            "Read current normalized Bambu Lab P2S + AMS 2 Pro telemetry snapshot (read-only)."
        ),
    )
    def tool_get_printer_telemetry(project_id: str | None = None) -> types.CallToolResult:
        snap = server.adapter.get_telemetry()
        text = (
            f"P2S [{snap.mode.value}] online={snap.online} state={snap.state.value} "
            f"nozzle={snap.nozzle_temp_c:.1f}C bed={snap.bed_temp_c:.1f}C "
            f"AMS_RH={snap.ams_humidity_pct}% trays={len(snap.ams_trays)}."
        )
        return _tool_result(
            text,
            {
                "ok": True,
                "project_id": project_id,
                "telemetry": snap.model_dump(mode="json"),
            },
        )

    @server.tool(
        name="pause_print",
        title="Pause Active Print",
        description=(
            "Pause the currently running Bambu P2S print job (safe reversible intervention)."
        ),
    )
    def tool_pause_print(project_id: str | None = None) -> types.CallToolResult:
        paused = server.adapter.pause_print()
        snap = server.adapter.get_telemetry()
        if project_id is not None and project_id.strip():
            try:
                proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
                append_ledger(
                    proj_dir,
                    LedgerEntry(
                        event_type="print_paused",
                        project_id=proj_dir.name,
                        actor="mcp",
                        status="ok" if paused else "warn",
                        summary=(
                            "Paused active print"
                            if paused
                            else "Pause requested (printer not running)"
                        ),
                        details={"printer_state": snap.state.value},
                    ),
                )
            except (AssetSecurityError, FileNotFoundError):
                pass
        return _tool_result(
            f"pause_print -> paused={paused}, printer state={snap.state.value}.",
            {
                "ok": True,
                "paused": paused,
                "state": snap.state.value,
                "telemetry": snap.model_dump(mode="json"),
            },
        )

    @server.tool(
        name="open_studio",
        title="3D Studio",
        description=(
            "Open the interactive 3D Studio MCP App (side pane or full page). "
            "All arguments are optional; empty {} opens the most recent project."
        ),
        meta=STUDIO_PANE_META,
    )
    def tool_open_studio(
        project_id: str | None = None,
        iteration: str | None = None,
    ) -> types.CallToolResult:
        try:
            payload = server.build_studio_state(project_id=project_id, iteration=iteration)
        except (AssetSecurityError, FileNotFoundError, ValueError) as exc:
            return _error_result(str(exc), error_code="open_studio_failed")

        active_pid = payload["active_project_id"] or "welcome"
        active_it = payload["active_iteration"] or "none"
        text = (
            f"Opened 3D Studio for project={active_pid}, iteration={active_it} "
            f"(mode={payload['studio_mode']}, assets={payload['asset_base_url']})."
        )
        return _tool_result(text, payload)

    # -----------------------------------------------------------------------
    # App-Only Tools (8) — STRICT visibility: ["app"] (INVISIBLE TO LLM!)
    # -----------------------------------------------------------------------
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
        try:
            payload = server.build_studio_state(project_id=project_id, iteration=iteration)
        except (AssetSecurityError, FileNotFoundError, ValueError) as exc:
            return _error_result(str(exc), error_code="studio_state_error")
        return _tool_result(
            f"Studio state for {payload['active_project_id'] or 'welcome'}.",
            payload,
            enforce_model_cap=False,
        )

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
        projects_root = get_projects_dir(server.repo_root)
        try:
            resolved_file, mime_type = resolve_safe_project_artifact(
                projects_root, project_id, rel_path
            )
        except AssetSecurityError as exc:
            return _error_result(str(exc), error_code="forbidden_artifact")
        except FileNotFoundError as exc:
            return _error_result(str(exc), error_code="artifact_not_found")

        try:
            with resolved_file.open("rb") as fh:
                st = os.fstat(fh.fileno())
                if not stat.S_ISREG(st.st_mode):
                    return _error_result(
                        f"Artifact {rel_path!r} is not a regular file",
                        error_code="forbidden_artifact",
                    )
                raw = fh.read(_MAX_ARTIFACT_B64_RAW_BYTES + 1)
        except FileNotFoundError:
            return _error_result(
                f"Artifact not found: {rel_path!r}", error_code="artifact_not_found"
            )
        except OSError as exc:
            return _error_result(
                f"Failed to read artifact {rel_path!r}: {exc}", error_code="artifact_read_error"
            )

        if len(raw) > _MAX_ARTIFACT_B64_RAW_BYTES:
            return _error_result(
                f"Artifact {rel_path!r} exceeds 6 MiB base64 fallback limit; "
                "stream it over the loopback asset server instead.",
                error_code="artifact_too_large",
                details={"size_bytes": len(raw), "max_bytes": _MAX_ARTIFACT_B64_RAW_BYTES},
            )

        encoded = base64.b64encode(raw).decode("ascii")
        return _tool_result(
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
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
            clean_iter = iteration.strip()
            if not _VERSION_RE.fullmatch(clean_iter):
                raise ProjectError(f"Invalid iteration tag {clean_iter!r}; expected vNNN")
            iter_dir = get_iteration_dir(proj_dir, clean_iter)
            if not iter_dir.is_dir():
                raise FileNotFoundError(f"Iteration {clean_iter!r} not found")
        except (AssetSecurityError, FileNotFoundError, ProjectError) as exc:
            return _error_result(str(exc), error_code="feedback_target_invalid")

        png_bytes: bytes | None = None
        if screenshot_png_b64 is not None and screenshot_png_b64.strip():
            try:
                png_bytes = _decode_validated_png_b64(screenshot_png_b64)
            except ValueError as exc:
                return _error_result(str(exc), error_code="invalid_screenshot_png")

        interventions_dir = proj_dir / ProjectFiles.INTERVENTIONS_DIR
        interventions_dir.mkdir(parents=True, exist_ok=True)

        with _flock_directory(proj_dir):
            next_num = _count_existing_pins(proj_dir, clean_iter) + 1
            try:
                validated_pin = _normalize_feedback_pin(pin, default_pin_number=next_num)
            except (ValidationError, ValueError) as exc:
                return _error_result(
                    f"Invalid feedback pin: {exc}", error_code="invalid_feedback_pin"
                )

            now = utc_now()
            feedback_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(4)}"

            screenshot_rel: str | None = None
            screenshot_sha: str | None = None
            if png_bytes is not None:
                png_path = interventions_dir / f"feedback_{feedback_id}.png"
                png_path.write_bytes(png_bytes)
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
            _atomic_write_text(json_path, submission.model_dump_json(indent=2) + "\n")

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
                    f"Saved 3D feedback pin #{validated_pin.pin_number}: "
                    f"{validated_pin.comment}"
                ),
                details={
                    "feedback_id": feedback_id,
                    "cad_mm": list(validated_pin.cad_mm),
                    "brep_face_index": validated_pin.brep_face_index,
                },
            ),
        )
        refreshed = server.build_studio_state(project_id=proj_dir.name, iteration=clean_iter)
        return _tool_result(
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
        clean_iter = iteration.strip()
        clean_file = filename.strip()
        if not _VERSION_RE.fullmatch(clean_iter):
            return _error_result(
                f"Invalid iteration tag: {iteration!r}", error_code="invalid_iteration"
            )
        if (
            not _SAFE_CAD_FILENAME_RE.fullmatch(clean_file)
            or ".." in clean_file
            or Path(clean_file).suffix.lower() not in {".3mf", ".stl", ".step"}
        ):
            return _error_result(
                f"Invalid CAD filename {filename!r}; expected safe .3mf, .stl, or .step name.",
                error_code="invalid_filename",
            )

        rel_path = f"{ProjectFiles.ITERATIONS_DIR}/{clean_iter}/{clean_file}"
        projects_root = get_projects_dir(server.repo_root)
        try:
            resolved_file, _ = resolve_safe_project_artifact(projects_root, project_id, rel_path)
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
        except AssetSecurityError as exc:
            return _error_result(str(exc), error_code="forbidden_artifact")
        except FileNotFoundError as exc:
            return _error_result(str(exc), error_code="artifact_not_found")

        app_override = os.environ.get("HARNESS_BAMBU_STUDIO_APP")
        app_path = (
            Path(app_override).expanduser()
            if app_override
            else Path("/Applications/BambuStudio.app")
        )
        if not app_path.exists():
            return _tool_result(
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
            return _error_result(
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
        return _tool_result(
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

    @server.tool(
        name="app_start_print",
        title="Confirm & Start Physical Print (App-Only)",
        description=(
            "Human-only physical print execution gate. Re-verifies plate.gcode.3mf SHA-256, "
            "4-item checklist, printer IDLE state, nozzle, plate, and HMS before starting."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_start_print(
        project_id: str,
        print_id: str,
        checklist_ack: dict[str, Any],
    ) -> types.CallToolResult:
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return _error_result(str(exc), error_code="project_not_found")

        clean_print_id = print_id.strip()
        if not _PRINT_ID_RE.fullmatch(clean_print_id):
            return _error_result(
                f"Invalid print_id {print_id!r}; expected pNNN (e.g. p001).",
                error_code="invalid_print_id",
            )

        staged_path = proj_dir / ProjectFiles.PRINTS_DIR / clean_print_id / PrintFiles.STAGED_JSON
        if not staged_path.is_file():
            return _error_result(
                f"Staged print ticket not found: {clean_print_id}",
                error_code="ticket_not_found",
            )

        try:
            ticket = StagedPrintTicket.model_validate_json(staged_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            return _error_result(f"Corrupt staged print ticket: {exc}", error_code="corrupt_ticket")

        if ticket.project_id != proj_dir.name:
            return _error_result(
                f"Ticket project_id mismatch ({ticket.project_id!r} != {proj_dir.name!r})",
                error_code="ticket_project_mismatch",
            )

        plate_path = (proj_dir / ticket.plate_rel_path).resolve()
        if not plate_path.is_relative_to(proj_dir.resolve()):
            return _error_result(
                f"Staged plate path escapes project root: {ticket.plate_rel_path!r}",
                error_code="plate_path_escape",
            )

        ack, ack_errors = _normalize_checklist_ack(checklist_ack)
        if ack is None or ack_errors:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="print_blocked",
                    project_id=proj_dir.name,
                    actor="user",
                    iteration=ticket.iteration,
                    ticket_id=ticket.ticket_id,
                    status="blocked",
                    artifact_sha256=ticket.plate_sha256,
                    summary=f"Blocked print {ticket.ticket_id}: invalid checklist_ack",
                    details={"reasons": ack_errors},
                ),
            )
            return _tool_result(
                "Print blocked: " + "; ".join(ack_errors),
                {
                    "ok": False,
                    "allowed": False,
                    "started": False,
                    "ticket_id": ticket.ticket_id,
                    "reasons": ack_errors,
                    "warnings": [],
                },
                is_error=True,
                enforce_model_cap=False,
            )

        # Defense-in-depth: explicit verify_print_execution BEFORE adapter actuation
        plate_bytes = plate_path.read_bytes() if plate_path.is_file() else None
        pre_gate = verify_print_execution(
            ticket,
            plate_path,
            ack,
            server.adapter.get_telemetry(),
            plate_bytes=plate_bytes,
        )
        if not pre_gate.allowed:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="print_blocked",
                    project_id=proj_dir.name,
                    actor="user",
                    iteration=ticket.iteration,
                    ticket_id=ticket.ticket_id,
                    status="blocked",
                    artifact_sha256=ticket.plate_sha256,
                    summary=f"Blocked physical print {ticket.ticket_id}",
                    details={"reasons": pre_gate.reasons, "warnings": pre_gate.warnings},
                ),
            )
            return _tool_result(
                "Print blocked by safety gate: " + "; ".join(pre_gate.reasons),
                {
                    "ok": False,
                    "allowed": False,
                    "started": False,
                    "ticket_id": ticket.ticket_id,
                    "reasons": pre_gate.reasons,
                    "warnings": pre_gate.warnings,
                },
                is_error=True,
                enforce_model_cap=False,
            )

        gate = server.adapter.start_print(ticket, plate_path, ack, raise_on_block=False)
        if not gate.allowed:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="print_blocked",
                    project_id=proj_dir.name,
                    actor="user",
                    iteration=ticket.iteration,
                    ticket_id=ticket.ticket_id,
                    status="blocked",
                    artifact_sha256=ticket.plate_sha256,
                    summary=f"Printer adapter blocked print {ticket.ticket_id}",
                    details={"reasons": gate.reasons, "warnings": gate.warnings},
                ),
            )
            return _tool_result(
                "Print blocked by printer adapter: " + "; ".join(gate.reasons),
                {
                    "ok": False,
                    "allowed": False,
                    "started": False,
                    "ticket_id": ticket.ticket_id,
                    "reasons": gate.reasons,
                    "warnings": gate.warnings,
                },
                is_error=True,
                enforce_model_cap=False,
            )

        # Persist updated ticket status and project phase
        started_ticket = ticket.model_copy(update={"status": "started"})
        with _flock_directory(proj_dir):
            _atomic_write_text(staged_path, started_ticket.model_dump_json(indent=2) + "\n")
        set_project_phase(
            proj_dir,
            ProjectPhase.PRINT,
            actor="user",
            summary=f"Started physical print {ticket.ticket_id}",
        )
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="print_started",
                project_id=proj_dir.name,
                actor="user",
                iteration=ticket.iteration,
                ticket_id=ticket.ticket_id,
                status="ok",
                artifact_sha256=ticket.plate_sha256,
                summary=f"Started print {ticket.ticket_id} ({ticket.iteration})",
                details={"warnings": gate.warnings},
            ),
        )
        return _tool_result(
            f"Print {ticket.ticket_id} started on Bambu P2S (SHA-256 verified).",
            {
                "ok": True,
                "allowed": True,
                "started": True,
                "ticket_id": ticket.ticket_id,
                "reasons": [],
                "warnings": gate.warnings,
                "ticket": started_ticket.model_dump(mode="json"),
                "telemetry": server.adapter.get_telemetry().model_dump(mode="json"),
            },
            enforce_model_cap=False,
        )

    @server.tool(
        name="app_start_ams_drying",
        title="Start AMS 2 Pro Drying (App-Only)",
        description=(
            "Human-only AMS 2 Pro active drying command with hard >48 C PLA/TPU-melt "
            "and 24V power-budget hardware interlocks."
        ),
        meta=APP_ONLY_META,
    )
    def tool_app_start_ams_drying(
        temp_c: float,
        duration_h: float,
        human_pla_removed_confirmed: bool = False,
        has_external_24v_adapter: bool = False,
        rotate_tray: bool = False,
        ams_id: int = 0,
        project_id: str | None = None,
    ) -> types.CallToolResult:
        if isinstance(ams_id, bool) or not isinstance(ams_id, int) or ams_id < 0:
            return _error_result(
                f"Invalid ams_id {ams_id!r}; expected non-negative integer >= 0.",
                error_code="invalid_ams_id",
                details={"allowed": False, "started": False, "reasons": ["ams_id must be >= 0"]},
            )
        if not isinstance(rotate_tray, bool):
            return _error_result(
                f"Invalid rotate_tray {rotate_tray!r}; expected boolean.",
                error_code="invalid_rotate_tray",
                details={
                    "allowed": False,
                    "started": False,
                    "reasons": ["rotate_tray must be a boolean"],
                },
            )
        rotate_flag = rotate_tray is True

        proj_dir: Path | None = None
        if project_id is not None and project_id.strip():
            try:
                proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
            except (AssetSecurityError, FileNotFoundError) as exc:
                return _error_result(str(exc), error_code="project_not_found")

        telemetry = server.adapter.get_telemetry()
        effective_state = (
            PrinterRunState.OFFLINE if not telemetry.online else telemetry.state
        )
        # Fail-closed: both caller declaration AND hardware telemetry must confirm 24V adapter
        effective_24v = (has_external_24v_adapter is True) and (
            telemetry.has_external_24v_adapter is True
        )
        pla_confirmed = human_pla_removed_confirmed is True

        pre_gate = validate_ams_drying(
            temp_c=temp_c,
            duration_h=duration_h,
            trays=telemetry.ams_trays,
            human_pla_removed_confirmed=pla_confirmed,
            has_external_24v_adapter=effective_24v,
            printer_state=effective_state,
            rotate_tray=rotate_flag,
        )

        def _update_staged_dry_status(new_status: Literal["started", "blocked"]) -> None:
            if server.staged_ams_dry is not None:
                server.staged_ams_dry = server.staged_ams_dry.model_copy(
                    update={
                        "status": new_status,
                        "human_pla_removed_confirmed": pla_confirmed,
                    }
                )
            if proj_dir is not None:
                staged_dry_path = proj_dir / ProjectFiles.PRINTS_DIR / _STAGED_AMS_DRY_FILENAME
                if staged_dry_path.is_file():
                    try:
                        existing = StagedAmsDryTicket.model_validate_json(
                            staged_dry_path.read_text(encoding="utf-8")
                        )
                        updated = existing.model_copy(
                            update={
                                "status": new_status,
                                "human_pla_removed_confirmed": pla_confirmed,
                            }
                        )
                        _atomic_write_text(
                            staged_dry_path, updated.model_dump_json(indent=2) + "\n"
                        )
                    except (OSError, ValidationError, ValueError):
                        pass

        if not pre_gate.allowed:
            _update_staged_dry_status("blocked")
            if proj_dir is not None:
                append_ledger(
                    proj_dir,
                    LedgerEntry(
                        event_type="ams_dry_blocked",
                        project_id=proj_dir.name,
                        actor="user",
                        status="blocked",
                        summary=f"Blocked AMS 2 Pro dry {temp_c:g} C / {duration_h:g} h",
                        details={"reasons": pre_gate.reasons, "warnings": pre_gate.warnings},
                    ),
                )
            return _tool_result(
                "AMS 2 Pro drying blocked: " + "; ".join(pre_gate.reasons),
                {
                    "ok": False,
                    "allowed": False,
                    "started": False,
                    "reasons": pre_gate.reasons,
                    "warnings": pre_gate.warnings,
                },
                is_error=True,
                enforce_model_cap=False,
            )

        gate = server.adapter.start_ams_drying(
            temp_c,
            duration_h,
            human_pla_removed_confirmed=pla_confirmed,
            rotate_tray=rotate_flag,
            ams_id=ams_id,
            raise_on_block=False,
        )
        if not gate.allowed:
            _update_staged_dry_status("blocked")
            if proj_dir is not None:
                append_ledger(
                    proj_dir,
                    LedgerEntry(
                        event_type="ams_dry_blocked",
                        project_id=proj_dir.name,
                        actor="user",
                        status="blocked",
                        summary=f"Printer adapter blocked AMS dry {temp_c:g} C / {duration_h:g} h",
                        details={"reasons": gate.reasons, "warnings": gate.warnings},
                    ),
                )
            return _tool_result(
                "AMS 2 Pro drying blocked by adapter: " + "; ".join(gate.reasons),
                {
                    "ok": False,
                    "allowed": False,
                    "started": False,
                    "reasons": gate.reasons,
                    "warnings": gate.warnings,
                },
                is_error=True,
                enforce_model_cap=False,
            )

        _update_staged_dry_status("started")
        if proj_dir is not None:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="ams_dry_started",
                    project_id=proj_dir.name,
                    actor="user",
                    status="ok",
                    summary=f"Started AMS 2 Pro dry {temp_c:g} C / {duration_h:g} h",
                    details={
                        "ams_id": ams_id,
                        "temp_c": temp_c,
                        "duration_h": duration_h,
                        "rotate_tray": rotate_flag,
                        "warnings": gate.warnings,
                    },
                ),
            )
        return _tool_result(
            f"Started AMS 2 Pro drying cycle: {temp_c:g} C for {duration_h:g} h.",
            {
                "ok": True,
                "allowed": True,
                "started": True,
                "reasons": [],
                "warnings": gate.warnings,
                "telemetry": server.adapter.get_telemetry().model_dump(mode="json"),
            },
            enforce_model_cap=False,
        )

    @server.tool(
        name="app_capture_bed_snapshot",
        title="Capture Bed Camera Snapshot (App-Only)",
        description="Capture a single Bambu P2S bed camera snapshot for Pre-Flight verification.",
        meta=APP_ONLY_META,
    )
    def tool_app_capture_bed_snapshot(
        project_id: str | None = None,
        print_id: str | None = None,
    ) -> types.CallToolResult:
        proj_dir: Path | None = None
        rel_url: str | None = None
        if project_id is not None and project_id.strip():
            try:
                proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
            except (AssetSecurityError, FileNotFoundError) as exc:
                return _error_result(str(exc), error_code="project_not_found")
            if print_id is not None and print_id.strip():
                clean_pid = print_id.strip()
                if not _PRINT_ID_RE.fullmatch(clean_pid):
                    return _error_result(
                        f"Invalid print_id {print_id!r}", error_code="invalid_print_id"
                    )
                out_path = proj_dir / ProjectFiles.PRINTS_DIR / clean_pid / "bed_snapshot.png"
                rel_url = (
                    f"/projects/{proj_dir.name}/{ProjectFiles.PRINTS_DIR}/"
                    f"{clean_pid}/bed_snapshot.png"
                )
            else:
                out_path = proj_dir / ProjectFiles.PRINTS_DIR / "bed_snapshot.png"
                rel_url = f"/projects/{proj_dir.name}/{ProjectFiles.PRINTS_DIR}/bed_snapshot.png"
        else:
            out_path = get_cache_dir(server.repo_root) / "bed_snapshot.png"

        try:
            saved_path = server.adapter.capture_bed_snapshot(out_path)
            digest = sha256_file(saved_path)
        except Exception as exc:
            return _error_result(
                f"Failed to capture bed snapshot: {exc}",
                error_code="bed_snapshot_failed",
            )

        if proj_dir is not None:
            append_ledger(
                proj_dir,
                LedgerEntry(
                    event_type="bed_snapshot_captured",
                    project_id=proj_dir.name,
                    actor="user",
                    ticket_id=print_id,
                    status="ok",
                    artifact_sha256=digest,
                    summary="Captured P2S bed camera snapshot",
                    details={"rel_url": rel_url},
                ),
            )
        return _tool_result(
            f"Captured bed snapshot ({saved_path.name}).",
            {
                "ok": True,
                "captured": True,
                "path": str(saved_path),
                "rel_url": rel_url,
                "snapshot_url": rel_url,
                "sha256": digest,
                "captured_at": utc_now().isoformat(),
            },
            enforce_model_cap=False,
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
        try:
            proj_dir = _resolve_strict_project_dir(server.repo_root, project_id)
        except (AssetSecurityError, FileNotFoundError) as exc:
            return _error_result(str(exc), error_code="project_not_found")

        clean_concept = concept_id.strip()
        if not clean_concept:
            return _error_result("concept_id must not be empty", error_code="invalid_concept_id")

        concepts_dir = proj_dir / ProjectFiles.CONCEPTS_DIR
        concepts_dir.mkdir(parents=True, exist_ok=True)
        selection = ConceptSelection(
            selected_concept_id=clean_concept,
            rationale=notes.strip(),
        )
        _atomic_write_text(
            concepts_dir / ProjectFiles.CONCEPT_SELECTION,
            selection.model_dump_json(indent=2) + "\n",
        )

        with _flock_directory(proj_dir):
            cur = load_project_state(proj_dir)
            updates: dict[str, Any] = {
                "selected_concept_id": clean_concept,
                "updated_at": utc_now(),
            }
            if cur.phase in {ProjectPhase.INTAKE, ProjectPhase.CONCEPT}:
                updates["phase"] = ProjectPhase.MODEL
            updated = cur.model_copy(update=updates)
            _atomic_write_text(
                proj_dir / ProjectFiles.STATE,
                updated.model_dump_json(indent=2) + "\n",
            )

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
        return _tool_result(
            f"Selected concept {clean_concept} for {proj_dir.name}.",
            {
                "ok": True,
                "project_id": proj_dir.name,
                "selected_concept_id": clean_concept,
                "selection": selection.model_dump(mode="json"),
            },
            enforce_model_cap=False,
        )

    return server


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``harness-mcp`` (stdio by default; logs strictly to stderr)."""
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        prog="harness-mcp",
        description="Unified 3d-harness MCP Server and Antigravity 3D Studio App host.",
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root override.")
    parser.add_argument(
        "--studio-html",
        type=Path,
        default=None,
        help="Path to single-file 3D Studio HTML bundle.",
    )
    parser.add_argument(
        "--asset-port",
        type=int,
        default=0,
        help="Loopback 127.0.0.1 asset server port (default: 0 for ephemeral free port).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport (default: stdio).",
    )
    args = parser.parse_args(argv)

    server = create_mcp_server(
        repo_root=args.repo_root,
        studio_html_path=args.studio_html,
        asset_port=args.asset_port,
    )
    try:
        server.run(transport=args.transport)
    finally:
        server.close()
    return 0


__all__ = [
    "APP_ONLY_META",
    "APP_ONLY_TOOL_NAMES",
    "MODEL_VISIBLE_TOOL_NAMES",
    "STUDIO_PANE_META",
    "HarnessFastMCP",
    "create_mcp_server",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
