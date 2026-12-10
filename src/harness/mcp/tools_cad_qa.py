"""CAD iteration build, Tier 1/2 QA, Render Pack, evidence hashes, and Tier 3 critic handlers."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from mcp import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from harness.asset_server import AssetSecurityError
from harness.cad_lib.profiles import load_calibration_profile
from harness.cad_sandbox import (
    resolve_cad_source_input,
    run_cad_subprocess,
    validate_cad_script_ast,
)
from harness.config import (
    VERSION_RE,
    IterationFiles,
    ProjectFiles,
    get_calibration_path,
    get_p2s_template_path,
)
from harness.contracts import (
    CriticReviewRecord,
    GeometryQAReport,
    IterationParams,
    LedgerEntry,
    ProjectPhase,
    ProjectState,
    ReviewVerdict,
    Severity,
    SlicerQAReport,
    VqaCheckItem,
    utc_now,
)
from harness.guards._artifact_proofs import resolve_contained, resolve_iter_artifact
from harness.guards.circuit_breaker import (
    PROJECT_CUMULATIVE_MILESTONE,
    CircuitBreaker,
    CircuitBreakerDecision,
    ProjectFailureCap,
    evaluate_human_breaker_unlock,
    format_scoped_milestone,
)
from harness.guards.lock_guard import LockViolationError, assert_path_unlocked
from harness.guards.review_guard import ReviewGuardError, log_review
from harness.io_atomic import (
    atomic_write_bytes,
    atomic_write_text,
    flock_directory,
    sha256_bytes,
    sha256_file,
    validate_png_bytes,
)
from harness.mcp.runtime import (
    HarnessFastMCP,
    error_result,
    format_compact_json_block,
    resolve_active_or_explicit_iteration,
    tool_result,
)
from harness.project import (
    ProjectError,
    append_ledger,
    get_iteration_dir,
    load_project_state,
    next_iteration,
    read_decisions,
    read_ledger,
    update_project_state,
)
from harness.render.render_pack import RENDER_MANIFEST_FILENAME, RENDER_SHEET_NAMES
from harness.render.render_pack import generate_render_pack as run_render_pack
from harness.studio_state import resolve_strict_project_dir
from harness.validators.geometry_checks import PLATE_BOUNDS_TOL_MM
from harness.validators.geometry_qa import run_geometry_qa as run_tier1_geometry_qa
from harness.validators.slicer_qa import detect_bambu_studio_cli
from harness.validators.slicer_qa import run_slicer_qa as run_tier2_slicer_qa

MaterialLiteral = Literal["pla_basic", "petg_cf", "pla_plus", "tpu"]
RenderBackendLiteral = Literal["auto", "playwright", "python"]
RenderOnPassLiteral = Literal["never", "python", "auto"]
CriticVerdictLiteral = Literal["PASS", "CONCERNS", "FAIL"]
PrintSequenceLiteral = Literal["by layer", "by object"]

CIRCUIT_BREAKER_FILENAME = "circuit-breaker.json"

_CAD_PRIMARY_ARTIFACTS: tuple[str, ...] = (
    IterationFiles.MODEL_STEP,
    IterationFiles.MODEL_STL,
    IterationFiles.MODEL_3MF,
    IterationFiles.PREVIEW_GLB,
)
_CAD_OPTIONAL_ARTIFACTS: tuple[str, ...] = (
    "non_design.step",
    "assembly.glb",
    "assembly.stl",
    "assembly.3mf",
)
_CAD_OUTPUT_NAMES: tuple[str, ...] = (
    IterationFiles.MODEL_PY,
    *_CAD_PRIMARY_ARTIFACTS,
)
_REBUILD_INVALIDATION_FILES: tuple[str, ...] = (
    IterationFiles.QA_GEOMETRY,
    IterationFiles.QA_SLICE,
    IterationFiles.PLATE_GCODE_3MF,
    IterationFiles.REVIEW_JSON,
)
_STAGE_SKIP_SYMLINK_NAMES: frozenset[str] = frozenset(
    {
        *_CAD_OUTPUT_NAMES,
        *_CAD_OPTIONAL_ARTIFACTS,
        *_REBUILD_INVALIDATION_FILES,
        IterationFiles.PARAMS_JSON,
        IterationFiles.RENDERS_DIR,
        "plates",
    }
)
_PLATE_ARTIFACT_SUFFIXES: frozenset[str] = frozenset({".glb", ".3mf", ".stl", ".step"})


class ExtraSliceSpec(BaseModel):
    """Targeted planar cross-section slice rendered into ``sheet5_targeted_slices.png``."""

    model_config = ConfigDict(extra="forbid")

    axis: Literal["x", "y", "z"] = Field(description="Slice plane axis ('x', 'y', or 'z').")
    pos_mm: float = Field(description="Slice plane coordinate along axis in CAD millimeters.")
    label: str = Field(default="", description="Optional panel label for this slice.")


class ReviewEvidenceInput(BaseModel):
    """SHA-256 artifact proofs from ``get_iteration_evidence`` for ``log_critic_review``."""

    model_config = ConfigDict(extra="forbid")

    model_sha256: str | None = Field(
        default=None, description="64-hex SHA-256 of the primary model artifact."
    )
    qa_geometry_sha256: str | None = Field(
        default=None, description="64-hex SHA-256 of qa-geometry.json."
    )
    qa_slice_sha256: str | None = Field(
        default=None,
        description="64-hex SHA-256 of qa-slice.json (required whenever qa-slice.json exists).",
    )
    plate_sha256: str | None = Field(
        default=None,
        description="64-hex SHA-256 of plate.gcode.3mf (omit/null when slicer_unavailable).",
    )
    render_sha256: dict[str, str] = Field(
        default_factory=dict,
        description="Map of render PNG filename (e.g. 'sheet1_iso.png') to 64-hex SHA-256.",
    )


def _rollback_fresh_iteration(proj_dir: Path, ver: str, iter_dir: Path) -> None:
    """Remove an unlocked freshly allocated iteration directory and state entry on build failure."""
    with flock_directory(proj_dir):
        try:
            state = load_project_state(proj_dir)
        except (OSError, ValidationError, ValueError):
            return
        if any(item.kind == "iteration" and item.target == ver for item in state.locked):
            return
        target_ref = next((ref for ref in state.iterations if ref.version == ver), None)
        if target_ref is None or target_ref.is_locked:
            return
        remaining = [ref for ref in state.iterations if ref.version != ver]
        new_active = state.active_version
        if new_active == ver:
            if target_ref.parent_version and any(
                ref.version == target_ref.parent_version for ref in remaining
            ):
                new_active = target_ref.parent_version
            else:
                new_active = remaining[-1].version if remaining else None
        updated = state.model_copy(
            update={
                "iterations": remaining,
                "active_version": new_active,
                "updated_at": utc_now(),
            }
        )
        atomic_write_text(
            proj_dir / ProjectFiles.STATE,
            updated.model_dump_json(indent=2) + "\n",
        )
        if iter_dir.is_dir():
            shutil.rmtree(iter_dir, ignore_errors=True)


def _assert_rebuild_targets_unlocked(proj_dir: Path, iter_dir: Path) -> None:
    """Verify ``iter_dir`` and all CAD/QA/render rebuild targets are unlocked."""
    assert_path_unlocked(iter_dir, project_dir=proj_dir)
    for fname in (
        *_CAD_OUTPUT_NAMES,
        IterationFiles.PARAMS_JSON,
        *_REBUILD_INVALIDATION_FILES,
    ):
        assert_path_unlocked(iter_dir / fname, project_dir=proj_dir)
    assert_path_unlocked(iter_dir / IterationFiles.RENDERS_DIR, project_dir=proj_dir)


def _link_readonly_iter_inputs(iter_dir: Path, stage_dir: Path) -> None:
    """Symlink non-CAD-output sibling files (e.g. ``topopt_organic.stl``) into ``stage_dir``.

    Because the runtime audit hook checks ``os.path.realpath``, user CAD scripts can read
    these inputs via relative paths while writes through the symlinks remain blocked.
    """
    if not iter_dir.is_dir():
        return
    try:
        for child in iter_dir.iterdir():
            name = child.name
            if name.startswith(".") or name in _STAGE_SKIP_SYMLINK_NAMES:
                continue
            if child.is_symlink() or not child.is_file():
                continue
            dst = stage_dir / name
            if not dst.exists():
                os.symlink(child.resolve(), dst)
    except OSError:
        return


def _collect_staged_cad_outputs(stage_dir: Path, source_code: str) -> dict[str, bytes]:
    """Read newly written regular CAD outputs from ``stage_dir`` into memory for atomic commit."""
    staged: dict[str, bytes] = {IterationFiles.MODEL_PY: source_code.encode("utf-8")}
    for fname in (*_CAD_PRIMARY_ARTIFACTS, *_CAD_OPTIONAL_ARTIFACTS):
        cand = stage_dir / fname
        if cand.is_file() and not cand.is_symlink():
            staged[fname] = cand.read_bytes()

    plates_root = stage_dir / "plates"
    if plates_root.is_dir() and not plates_root.is_symlink():
        stage_real = stage_dir.resolve()
        for child in sorted(plates_root.rglob("*")):
            if child.is_symlink() or not child.is_file():
                continue
            if child.suffix.lower() not in _PLATE_ARTIFACT_SUFFIXES:
                continue
            resolved = child.resolve()
            if not resolved.is_relative_to(stage_real):
                continue
            rel = resolved.relative_to(stage_real)
            if any(part.startswith(".") for part in rel.parts):
                continue
            staged[rel.as_posix()] = resolved.read_bytes()

    return staged


def _build_refreshed_iteration_params(
    *,
    iter_dir: Path,
    version: str,
    material: str,
    part_materials: list[str] | None,
    summary: str,
    parameters: dict[str, Any] | None,
    repo_root: Path,
) -> IterationParams:
    """Build refreshed ``IterationParams`` preserving prior parameters/notes if omitted."""
    existing_params: dict[str, Any] = {}
    existing_notes = ""
    params_path = iter_dir / IterationFiles.PARAMS_JSON
    if params_path.is_file():
        try:
            prev = IterationParams.model_validate_json(params_path.read_text(encoding="utf-8"))
            existing_params = dict(prev.parameters)
            existing_notes = prev.notes
        except (OSError, ValidationError, ValueError):
            pass

    cal_hash: str | None = None
    cal_path = get_calibration_path(repo_root)
    if cal_path.is_file():
        cal_hash = sha256_file(cal_path)

    return IterationParams(
        version=version,
        material=material,
        part_materials=list(part_materials) if part_materials is not None else [material],
        calibration_profile_sha256=cal_hash,
        parameters=dict(parameters) if parameters is not None else existing_params,
        notes=summary if summary else existing_notes,
    )


def _invalidate_stale_verification_artifacts(iter_dir: Path) -> None:
    """Remove stale QA, slice, render, and review outputs after rebuilding an iteration."""
    for fname in _REBUILD_INVALIDATION_FILES:
        (iter_dir / fname).unlink(missing_ok=True)
    renders_dir = iter_dir / IterationFiles.RENDERS_DIR
    if renders_dir.is_dir() and not renders_dir.is_symlink():
        for child in renders_dir.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
    else:
        renders_dir.mkdir(parents=True, exist_ok=True)


def _load_iteration_params_for_breaker(
    iter_dir: Path, fallback_material: str = ""
) -> dict[str, Any]:
    """Load compact parameter dict from ``params.json`` for ``CircuitBreaker`` state hashing."""
    params_path = iter_dir / IterationFiles.PARAMS_JSON
    if params_path.is_file():
        try:
            parsed = IterationParams.model_validate_json(params_path.read_text(encoding="utf-8"))
            out: dict[str, Any] = {"material": parsed.material}
            out.update(parsed.parameters)
            return out
        except (OSError, ValidationError, ValueError):
            pass
    return {"material": fallback_material} if fallback_material else {}


def _load_project_failure_cap(
    envelope: Mapping[str, Any],
    project_id: str,
) -> ProjectFailureCap:
    """Load persisted cross-plate ``ProjectFailureCap`` from a breaker envelope, or create fresh."""
    raw_cap = envelope.get("project_failure_cap")
    if isinstance(raw_cap, Mapping):
        try:
            loaded = ProjectFailureCap.from_dict(raw_cap)
            if loaded.project_id == project_id:
                return loaded
        except (ValidationError, ValueError, TypeError):
            pass
    return ProjectFailureCap(project_id=project_id)


def _record_project_circuit_breaker(
    proj_dir: Path,
    *,
    milestone: str,
    iteration: str,
    params: dict[str, Any],
    defect_classes: Sequence[str],
    metrics: dict[str, Any],
    passed: bool,
    error_signature: str | None = None,
) -> CircuitBreakerDecision:
    """Persistently record one QA/review attempt in ``<proj_dir>/circuit-breaker.json``."""
    cb_path = proj_dir / CIRCUIT_BREAKER_FILENAME
    cap_decision: CircuitBreakerDecision | None = None
    cap_milestones_snapshot: list[str] = []
    cap_max_failures = 0
    with flock_directory(proj_dir):
        envelope: dict[str, Any] = {"schema_version": "1.0", "milestones": {}}
        if cb_path.is_file():
            try:
                raw = json.loads(cb_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("milestones"), dict):
                    envelope = raw
            except (OSError, ValueError):
                pass

        milestones = envelope.setdefault("milestones", {})
        breaker: CircuitBreaker | None = None
        existing_entry = milestones.get(milestone)
        if isinstance(existing_entry, dict):
            try:
                loaded = CircuitBreaker.from_dict(existing_entry)
                if loaded.project_id == proj_dir.name and loaded.milestone == milestone:
                    breaker = loaded
            except (ValidationError, ValueError, TypeError):
                breaker = None
        if breaker is None:
            breaker = CircuitBreaker(project_id=proj_dir.name, milestone=milestone)

        # Start a clean attempt window once the previous untripped cycle resolved with PASS.
        if not breaker.is_tripped and breaker.history and breaker.history[-1].passed:
            breaker.reset()

        was_tripped = breaker.is_tripped
        decision = breaker.record_attempt(
            params,
            defect_classes,
            metrics,
            iteration=iteration,
            error_signature=error_signature,
            passed=passed,
        )
        milestones[milestone] = breaker.to_dict()

        # Cross-plate cumulative failure cap: counts every failed attempt across all part_tags
        # without resetting on a single-plate PASS (only a verified human decision resets it).
        project_cap = _load_project_failure_cap(envelope, proj_dir.name)
        cap_was_tripped = project_cap.is_tripped
        if not passed:
            cap_decision = project_cap.record_failure(
                milestone=milestone,
                iteration=iteration,
                defect_classes=defect_classes,
                state_hash=decision.state_hash,
            )
            cap_milestones_snapshot = project_cap.failed_milestones
            cap_max_failures = project_cap.max_failures
            envelope["project_failure_cap"] = project_cap.to_dict()
        elif "project_failure_cap" in envelope:
            envelope["project_failure_cap"] = project_cap.to_dict()

        atomic_write_text(cb_path, json.dumps(envelope, indent=2) + "\n")

    if decision.tripped and not was_tripped:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="circuit_breaker",
                project_id=proj_dir.name,
                actor="mcp",
                iteration=iteration,
                status="blocked",
                summary=(
                    f"Circuit breaker tripped on {milestone} ({decision.reason}, "
                    f"attempt #{decision.attempt_number})"
                ),
                details={
                    "milestone": milestone,
                    "reason": decision.reason,
                    "attempt_number": decision.attempt_number,
                    "best_iteration": decision.best_iteration,
                    "rollback_recommended": decision.rollback_recommended,
                },
            ),
        )

    if cap_decision is not None and cap_decision.tripped and not cap_was_tripped:
        append_ledger(
            proj_dir,
            LedgerEntry(
                event_type="circuit_breaker",
                project_id=proj_dir.name,
                actor="mcp",
                iteration=iteration,
                status="blocked",
                summary=(
                    f"Cross-plate project CircuitBreaker tripped ({cap_decision.reason}, "
                    f"{cap_decision.attempt_number}/{cap_max_failures} cumulative failures)"
                ),
                details={
                    "milestone": PROJECT_CUMULATIVE_MILESTONE,
                    "trigger_milestone": milestone,
                    "reason": cap_decision.reason,
                    "attempt_number": cap_decision.attempt_number,
                    "max_failures": cap_max_failures,
                    "failed_milestones": cap_milestones_snapshot,
                },
            ),
        )

    if decision.tripped:
        return decision
    if cap_decision is not None and cap_decision.tripped:
        return cap_decision
    return decision


def _strip_outer_quotes(raw: str) -> str:
    """Strip accidental stray outer single/double quotes from MCP tool arguments."""
    cleaned = raw.strip()
    while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned.strip("\"'").strip()


def _normalize_critic_evidence(
    evidence: ReviewEvidenceInput | Mapping[str, Any] | str | None,
) -> dict[str, Any]:
    """Coerce dict, BaseModel, JSON string, or None into a clean ``ReviewEvidenceHashes`` dict."""
    if evidence is None:
        return {}
    raw_obj: Any
    if isinstance(evidence, BaseModel):
        raw_obj = evidence.model_dump()
    elif isinstance(evidence, str):
        stripped = evidence.strip()
        if not stripped or stripped.lower() in {"null", "none"}:
            return {}
        try:
            raw_obj = json.loads(stripped)
        except ValueError as exc:
            raise ValueError(f"evidence JSON string is invalid: {exc}") from exc
        if raw_obj is None:
            return {}
    elif isinstance(evidence, Mapping):
        raw_obj = dict(evidence)
    else:
        raise ValueError(
            f"evidence must be a dict, JSON string, or None; got {type(evidence).__name__}"
        )

    if not isinstance(raw_obj, Mapping):
        raise ValueError("evidence must decode to a JSON object/dict")

    # Allow callers who accidentally wrap {"evidence": {...}} directly from EVIDENCE_JSON
    if (
        "evidence" in raw_obj
        and isinstance(raw_obj["evidence"], Mapping)
        and not any(
            k in raw_obj
            for k in (
                "model_sha256",
                "qa_geometry_sha256",
                "qa_slice_sha256",
                "plate_sha256",
                "render_sha256",
            )
        )
    ):
        raw_obj = raw_obj["evidence"]

    out: dict[str, Any] = {}
    for sha_key in ("model_sha256", "qa_geometry_sha256", "qa_slice_sha256", "plate_sha256"):
        if sha_key in raw_obj:
            val = raw_obj[sha_key]
            if val is None:
                out[sha_key] = None
            elif isinstance(val, str):
                cleaned = _strip_outer_quotes(val)
                out[sha_key] = (
                    None if (not cleaned or cleaned.lower() in {"null", "none"}) else cleaned
                )
            else:
                out[sha_key] = val

    if "render_sha256" in raw_obj:
        raw_renders = raw_obj["render_sha256"]
        if raw_renders is None:
            out["render_sha256"] = {}
        else:
            if isinstance(raw_renders, str):
                rs = raw_renders.strip()
                if not rs or rs.lower() in {"null", "none"}:
                    raw_renders = {}
                else:
                    try:
                        raw_renders = json.loads(rs)
                    except ValueError as exc:
                        raise ValueError(f"render_sha256 JSON string is invalid: {exc}") from exc
            if not isinstance(raw_renders, Mapping):
                raise ValueError("evidence.render_sha256 must be a mapping of filename -> sha256")
            clean_renders: dict[str, str] = {}
            for k, v in raw_renders.items():
                if v is None:
                    continue
                ck = _strip_outer_quotes(str(k))
                cv = _strip_outer_quotes(str(v))
                if ck:
                    clean_renders[ck] = cv
            out["render_sha256"] = clean_renders

    # Forward any unexpected keys so Pydantic extra="forbid" still rejects invalid fields cleanly
    for k, v in raw_obj.items():
        if k not in {
            "model_sha256",
            "qa_geometry_sha256",
            "qa_slice_sha256",
            "plate_sha256",
            "render_sha256",
        }:
            out[k] = v
    return out


def _normalize_vqa_checks(
    vqa_checks: Sequence[VqaCheckItem | Mapping[str, Any] | str] | str | None,
) -> list[dict[str, Any]]:
    """Coerce list of VqaCheckItem/dict/JSON-string or JSON-encoded list string into dicts."""
    if vqa_checks is None:
        return []
    raw_items: Any
    if isinstance(vqa_checks, str):
        stripped = vqa_checks.strip()
        if not stripped or stripped.lower() in {"null", "none"}:
            return []
        try:
            raw_items = json.loads(stripped)
        except ValueError as exc:
            raise ValueError(f"vqa_checks JSON string is invalid: {exc}") from exc
        if raw_items is None:
            return []
        if not isinstance(raw_items, list):
            raise ValueError("vqa_checks JSON string must decode to a list")
    else:
        raw_items = list(vqa_checks)

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if isinstance(item, BaseModel):
            out.append(item.model_dump())
        elif isinstance(item, str):
            s = item.strip()
            try:
                parsed = json.loads(s)
            except ValueError as exc:
                raise ValueError(f"vqa_checks[{idx}] JSON string is invalid: {exc}") from exc
            if not isinstance(parsed, Mapping):
                raise ValueError(f"vqa_checks[{idx}] must decode to a JSON object")
            out.append(dict(parsed))
        elif isinstance(item, Mapping):
            out.append(dict(item))
        else:
            raise ValueError(
                f"vqa_checks[{idx}] must be a dict, VqaCheckItem, or JSON string; "
                f"got {type(item).__name__}"
            )
    return out


def _normalize_str_list(items: Sequence[str] | str | None) -> list[str]:
    """Coerce optional ``list[str]`` or JSON-encoded string list into ``list[str]``."""
    if items is None:
        return []
    if isinstance(items, str):
        stripped = items.strip()
        if not stripped or stripped.lower() in {"null", "none"}:
            return []
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed if x is not None]
            except ValueError:
                pass
        return [stripped]
    return [str(x) for x in items if x is not None]


def _resolve_part_tag(
    explicit_part_tag: str | None,
    *,
    iter_dir: Path | None = None,
    parameters: Mapping[str, Any] | None = None,
) -> str | None:
    """Resolve optional ``part_tag`` from explicit arg, ``parameters``, or ``params.json``."""
    if explicit_part_tag is not None and explicit_part_tag.strip():
        return explicit_part_tag.strip()
    if parameters is not None:
        raw = parameters.get("part_tag")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    if iter_dir is not None:
        params_path = iter_dir / IterationFiles.PARAMS_JSON
        if params_path.is_file():
            try:
                parsed = IterationParams.model_validate_json(
                    params_path.read_text(encoding="utf-8")
                )
                raw = parsed.parameters.get("part_tag")
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
            except (OSError, ValidationError, ValueError):
                pass
    return None


def _call_with_supported_kwargs(
    fn: Any,
    *args: Any,
    optional_kwargs: Mapping[str, Any],
    **required_kwargs: Any,
) -> Any:
    """Invoke ``fn`` forwarding only ``optional_kwargs`` supported by its signature."""
    call_kwargs = dict(required_kwargs)
    try:
        sig = inspect.signature(fn)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        for key, val in optional_kwargs.items():
            if has_var_kw or key in sig.parameters:
                call_kwargs[key] = val
    except (TypeError, ValueError):
        pass
    return fn(*args, **call_kwargs)


def _compute_plate_centering_ok(
    bbox_min_mm: Sequence[float] | None,
    bbox_max_mm: Sequence[float] | None,
    build_volume_mm: tuple[float, float, float],
    exceeds_build_volume: bool,
    findings: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True iff XY coordinates lie inside canonical centered ``[-bx/2, +bx/2]`` bounds."""
    if exceeds_build_volume:
        return False
    if any(str(f.get("code", "")) == "OFF_CENTER_EXCEEDS_PLATE" for f in findings):
        return False
    if (
        bbox_min_mm is not None
        and bbox_max_mm is not None
        and len(bbox_min_mm) >= 2
        and len(bbox_max_mm) >= 2
    ):
        half_x = build_volume_mm[0] * 0.5
        half_y = build_volume_mm[1] * 0.5
        if (
            float(bbox_min_mm[0]) < -half_x - PLATE_BOUNDS_TOL_MM
            or float(bbox_max_mm[0]) > half_x + PLATE_BOUNDS_TOL_MM
            or float(bbox_min_mm[1]) < -half_y - PLATE_BOUNDS_TOL_MM
            or float(bbox_max_mm[1]) > half_y + PLATE_BOUNDS_TOL_MM
        ):
            return False
    return True


def _format_qa_findings_lines(
    findings: Sequence[Mapping[str, Any]],
    *,
    max_items: int = 6,
) -> str:
    """Format top QA findings (code, severity, location_cad_mm, message) for ``TextContent``."""
    if not findings:
        return ""
    sev_rank = {"critical": 0, "fail": 1, "warn": 2, "info": 3}
    ranked = sorted(
        findings,
        key=lambda f: sev_rank.get(str(f.get("severity", "info")).lower(), 4),
    )
    lines: list[str] = []
    for f in ranked[:max_items]:
        sev = str(f.get("severity", "info")).upper()
        code = str(f.get("code", "UNKNOWN"))
        msg = str(f.get("message", "")).strip()
        loc = f.get("location_cad_mm")
        loc_str = ""
        if isinstance(loc, (list, tuple)) and len(loc) == 3:
            loc_str = f" @ ({float(loc[0]):.1f}, {float(loc[1]):.1f}, {float(loc[2]):.1f})"
        lines.append(f"- [{sev}] {code}{loc_str}: {msg}")
    if len(ranked) > max_items:
        lines.append(f"- ... (+{len(ranked) - max_items} more findings)")
    return "\n".join(lines)


def _format_slicer_metrics_line(slice_payload: Mapping[str, Any]) -> str:
    """Format concise slicer time/weight/flush/toolchanges line for ``TextContent``."""
    status = str(slice_payload.get("status", "unknown"))
    if status == "slicer_unavailable":
        return "Slicer: unavailable (no Bambu Studio CLI)"
    t_s = int(slice_payload.get("estimated_time_s") or 0)
    wt = float(slice_payload.get("total_weight_g") or 0.0)
    fl = float(slice_payload.get("total_flush_g") or 0.0)
    fl_ratio = float(slice_payload.get("flush_ratio") or 0.0)
    tcs = int(slice_payload.get("toolchange_count") or 0)
    layers = int(slice_payload.get("layer_count") or 0)
    mins = t_s // 60
    parts = [
        f"time={t_s}s ({mins}m)",
        f"layers={layers}",
        f"weight={wt:.2f}g",
        f"flush={fl:.2f}g ({fl_ratio * 100.0:.1f}%)",
        f"toolchanges={tcs}",
    ]
    warns = slice_payload.get("warnings")
    if isinstance(warns, list) and warns:
        w_tags = [str(w.get("code", "")) for w in warns[:4] if isinstance(w, Mapping)]
        if w_tags:
            parts.append(f"warnings=[{', '.join(w_tags)}]")
    return "Slicer metrics: " + ", ".join(parts)


def _format_breaker_banner(
    cb_dict: Mapping[str, Any] | None,
    *,
    milestone: str = "",
) -> str:
    """Format an unmistakable CircuitBreaker tripped banner with EscalationPacket A/B options."""
    if not cb_dict or not cb_dict.get("tripped"):
        return ""
    reason = str(cb_dict.get("reason", "tripped"))
    attempt = cb_dict.get("attempt_number", "?")
    best_iter = cb_dict.get("best_iteration")
    esc = cb_dict.get("escalation")
    ms_label = milestone
    opt_bits: list[str] = []
    if isinstance(esc, Mapping):
        ms_label = str(esc.get("milestone") or ms_label)
        options = esc.get("options")
        if isinstance(options, list):
            for opt in options[:4]:
                if isinstance(opt, Mapping):
                    lbl = str(opt.get("label", ""))
                    title = str(opt.get("title", ""))
                    if lbl and title:
                        opt_bits.append(f"{lbl}: {title}")
    ms_part = f" milestone={ms_label}" if ms_label else ""
    best_part = f" best={best_iter}" if best_iter else ""
    opts_part = f" Options: {' | '.join(opt_bits)}." if opt_bits else ""
    return (
        f"[CIRCUIT BREAKER TRIPPED: {reason}{ms_part} on attempt #{attempt}{best_part}; "
        f"escalate with A/B options and record a post-trip human decision to unlock.{opts_part}]"
    )


def _resolve_copy_script_from(
    server: HarnessFastMCP,
    copy_script_from: Mapping[str, Any],
) -> tuple[str | None, tuple[str, str] | None]:
    """Read-only cross-project ``model.py`` copy strictly jailed under ``projects/``."""
    raw_pid = copy_script_from.get("project_id")
    raw_iter = copy_script_from.get("iteration")
    if not isinstance(raw_pid, str) or not raw_pid.strip():
        return None, (
            "invalid_copy_script_from",
            "copy_script_from requires non-empty string 'project_id' and 'iteration'.",
        )
    if not isinstance(raw_iter, str) or not VERSION_RE.fullmatch(raw_iter.strip()):
        return None, (
            "invalid_copy_script_from",
            f"copy_script_from.iteration {raw_iter!r} must be a valid vNNN tag (e.g. 'v001').",
        )
    src_ver = raw_iter.strip()
    try:
        src_proj_dir = resolve_strict_project_dir(server.repo_root, raw_pid.strip())
    except (AssetSecurityError, FileNotFoundError) as exc:
        return None, ("invalid_copy_script_from", str(exc))

    src_iter_dir = get_iteration_dir(src_proj_dir, src_ver)
    if not src_iter_dir.is_dir():
        return None, (
            "invalid_copy_script_from",
            f"Source iteration {src_ver!r} not found in project {src_proj_dir.name!r}.",
        )
    src_model = resolve_contained(src_iter_dir, IterationFiles.MODEL_PY)
    if src_model is None or not src_model.is_file() or src_model.is_symlink():
        return None, (
            "invalid_copy_script_from",
            f"Source model.py not found in {src_proj_dir.name}/{src_ver}.",
        )
    try:
        source_code = src_model.read_text(encoding="utf-8")
    except OSError as exc:
        return None, ("invalid_copy_script_from", f"Failed to read source model.py: {exc}")
    if not source_code.strip():
        return None, (
            "invalid_copy_script_from",
            f"Source {src_proj_dir.name}/{src_ver}/model.py is empty.",
        )
    return source_code, None


def _check_and_unlock_tripped_breakers(
    proj_dir: Path,
    *,
    part_tag: str | None = None,
    override_breaker_decision_id: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Enforce mechanical CircuitBreaker gate before CAD builds.

    Returns ``(None, None)`` when clear (or unlocked by a newer human decision in
    ``ledger.jsonl`` or matching ``override_breaker_decision_id``). Returns
    ``(details_dict, error_message)`` when a scoped milestone remains tripped.
    """
    cb_path = proj_dir / CIRCUIT_BREAKER_FILENAME
    if not cb_path.is_file():
        return None, None

    target_milestones = {
        format_scoped_milestone(base, part_tag)
        for base in ("cad_build", "geometry_qa", "critic_review")
    }
    clean_override = (
        override_breaker_decision_id.strip()
        if isinstance(override_breaker_decision_id, str) and override_breaker_decision_id.strip()
        else None
    )

    with flock_directory(proj_dir):
        try:
            envelope = json.loads(cb_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, None
        if not isinstance(envelope, dict) or not isinstance(envelope.get("milestones"), dict):
            return None, None

        milestones = envelope["milestones"]
        tripped_entries: list[tuple[str, CircuitBreaker]] = []
        for ms_key in sorted(target_milestones):
            entry = milestones.get(ms_key)
            if not isinstance(entry, dict):
                continue
            try:
                cb = CircuitBreaker.from_dict(entry)
            except (ValidationError, ValueError, TypeError):
                continue
            if cb.is_tripped:
                tripped_entries.append((ms_key, cb))

        project_cap = _load_project_failure_cap(envelope, proj_dir.name)
        project_cap_tripped = project_cap.is_tripped

        if not tripped_entries and not project_cap_tripped:
            return None, None

        decisions = read_decisions(proj_dir)
        ledger_entries = read_ledger(proj_dir)

        still_blocked_milestones: list[tuple[str, CircuitBreaker, str | None]] = []
        unlocked_keys: list[str] = []
        envelope_dirty = False

        for ms_key, cb in tripped_entries:
            unlock_check = evaluate_human_breaker_unlock(
                milestone=ms_key,
                tripped_at=cb.tripped_at,
                decisions=decisions,
                ledger_entries=ledger_entries,
                override_decision_id=clean_override,
            )
            if unlock_check.unlocked:
                cb.reset()
                milestones[ms_key] = cb.to_dict()
                unlocked_keys.append(ms_key)
                envelope_dirty = True
            else:
                still_blocked_milestones.append((ms_key, cb, unlock_check.rejection_reason))

        project_cap_blocked_reason: str | None = None
        if project_cap_tripped:
            cap_unlock = evaluate_human_breaker_unlock(
                milestone=PROJECT_CUMULATIVE_MILESTONE,
                tripped_at=project_cap.tripped_at,
                decisions=decisions,
                ledger_entries=ledger_entries,
                override_decision_id=clean_override,
            )
            if cap_unlock.unlocked:
                project_cap.reset()
                envelope["project_failure_cap"] = project_cap.to_dict()
                unlocked_keys.append(PROJECT_CUMULATIVE_MILESTONE)
                envelope_dirty = True
            else:
                project_cap_blocked_reason = cap_unlock.rejection_reason
        elif unlocked_keys and project_cap.cumulative_failures > 0:
            # A verified human decision unlocked a tripped milestone, restarting the
            # cross-plate failures-without-human-decision window cleanly.
            project_cap.reset()
            envelope["project_failure_cap"] = project_cap.to_dict()
            envelope_dirty = True

        if envelope_dirty:
            atomic_write_text(cb_path, json.dumps(envelope, indent=2) + "\n")

        if not still_blocked_milestones and project_cap_blocked_reason is None:
            return None, None

        tripped_ms_names = [k for k, _, _ in still_blocked_milestones]
        if project_cap_blocked_reason is not None:
            tripped_ms_names.append(PROJECT_CUMULATIVE_MILESTONE)

        if still_blocked_milestones:
            block_ms, block_cb, rejection_reason = still_blocked_milestones[0]
            best = block_cb.best_snapshot
            best_iter = best.iteration if best is not None else None
            block_reason = block_cb.tripped_reason
            attempt_count = len(block_cb.history)
            escalation_dict = (
                block_cb.last_escalation.model_dump(mode="json")
                if block_cb.last_escalation is not None
                else None
            )
        else:
            block_ms = PROJECT_CUMULATIVE_MILESTONE
            best_iter = None
            block_reason = project_cap.tripped_reason
            attempt_count = project_cap.cumulative_failures
            rejection_reason = project_cap_blocked_reason
            escalation_dict = (
                project_cap.last_escalation.model_dump(mode="json")
                if project_cap.last_escalation is not None
                else None
            )

        cb_summary: dict[str, Any] = {
            "tripped": True,
            "milestone": block_ms,
            "reason": block_reason,
            "attempt_number": attempt_count,
            "best_iteration": best_iter,
            "escalation": escalation_dict,
        }
        banner = _format_breaker_banner(cb_summary, milestone=block_ms)
        rejection_note = f" {rejection_reason}" if rejection_reason else ""
        msg = (
            f"Build blocked by active CircuitBreaker on milestone {block_ms!r} "
            f"({block_reason}).{rejection_note} {banner}"
        )
        details: dict[str, Any] = {
            "milestone": block_ms,
            "reason": block_reason,
            "best_iteration": best_iter,
            "escalation": escalation_dict,
            "tripped_milestones": tripped_ms_names,
            "cumulative_failures": project_cap.cumulative_failures,
            "max_failures": project_cap.max_failures,
        }
        if rejection_reason:
            details["unlock_rejection_reason"] = rejection_reason
        return details, msg


def _clear_existing_cad_build_breaker_on_success(
    proj_dir: Path,
    *,
    milestone: str,
    iteration: str,
    params: dict[str, Any],
) -> None:
    """Record ``passed=True`` on ``cad_build`` ONLY when that milestone already exists on disk."""
    cb_path = proj_dir / CIRCUIT_BREAKER_FILENAME
    if not cb_path.is_file():
        return
    try:
        raw = json.loads(cb_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or milestone not in raw.get("milestones", {}):
            return
    except (OSError, ValueError):
        return
    _record_project_circuit_breaker(
        proj_dir,
        milestone=milestone,
        iteration=iteration,
        params=params,
        defect_classes=[],
        metrics={},
        passed=True,
    )


def handle_build_cad_iteration(
    server: HarnessFastMCP,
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
    run_qa: bool = False,
    render_on_pass: str = "never",
    center_xy: bool = True,
    part_colors_hex: list[str] | None = None,
    copy_script_from: dict[str, str] | None = None,
    part_tag: str | None = None,
    override_breaker_decision_id: str | None = None,
) -> types.CallToolResult:
    """Validate, stage-execute in an isolated temp dir, and atomically commit a CAD iteration.

    When ``run_qa=True``, runs Tier 1 Geometry QA and Tier 2 Slicer QA immediately after
    atomic commit, skipping renders on Geometry QA ``FAIL`` and optionally generating the
    Render Pack via ``render_on_pass`` (``'python'`` or ``'auto'``) on ``PASS``/``WARN``.
    """
    if render_on_pass not in {"never", "python", "auto"}:
        return error_result(
            f"Invalid render_on_pass {render_on_pass!r}; expected 'never', 'python', or 'auto'.",
            error_code="invalid_render_on_pass",
        )
    typed_render_on_pass = cast(RenderOnPassLiteral, render_on_pass)

    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    existing_iter_dir = (
        get_iteration_dir(proj_dir, iteration.strip())
        if isinstance(iteration, str) and VERSION_RE.fullmatch(iteration.strip())
        else None
    )
    resolved_part_tag = _resolve_part_tag(
        part_tag,
        iter_dir=existing_iter_dir if (existing_iter_dir and existing_iter_dir.is_dir()) else None,
        parameters=parameters,
    )

    # Step 0: Mechanical CircuitBreaker gate (blocks retries on tripped scoped milestones
    # unless a newer ledger decision or explicit override_breaker_decision_id unlocks)
    breaker_block_details, breaker_block_msg = _check_and_unlock_tripped_breakers(
        proj_dir,
        part_tag=resolved_part_tag,
        override_breaker_decision_id=override_breaker_decision_id,
    )
    if breaker_block_msg is not None:
        return error_result(
            breaker_block_msg,
            error_code="circuit_breaker_tripped",
            details=breaker_block_details,
        )

    # Step 1: Validate all script/preset/copy_script_from inputs & AST BEFORE touching disk/state
    copied_from_meta: dict[str, str] | None = None
    if copy_script_from is not None:
        if any(x is not None for x in (script_code, script_path, preset)):
            return error_result(
                "copy_script_from cannot be combined with script_code, script_path, or preset.",
                error_code="invalid_copy_script_from",
            )
        resolved_source_code, copy_err = _resolve_copy_script_from(server, copy_script_from)
        if copy_err is not None:
            code, message = copy_err
            return error_result(message, error_code=code)
        copied_from_meta = {
            "project_id": str(copy_script_from.get("project_id", "")).strip(),
            "iteration": str(copy_script_from.get("iteration", "")).strip(),
        }
    else:
        resolved_source_code, source_err = resolve_cad_source_input(
            proj_dir=proj_dir,
            preset=preset,
            script_code=script_code,
            script_path=script_path,
            iteration=iteration,
            material=material,
        )
        if source_err is not None:
            code, message = source_err
            return error_result(message, error_code=code)

    if resolved_source_code is not None:
        ast_err = validate_cad_script_ast(resolved_source_code)
        if ast_err is not None:
            return error_result(ast_err, error_code="cad_script_forbidden")

    # Step 2: Verify target iteration lock status & resolve effective script source (read-only)
    is_rebuild = iteration is not None
    ver = ""
    target_iter_dir: Path | None = None
    effective_source_code = resolved_source_code

    try:
        if is_rebuild:
            assert iteration is not None
            ver = iteration.strip()
            target_iter_dir = get_iteration_dir(proj_dir, ver)
            _assert_rebuild_targets_unlocked(proj_dir, target_iter_dir)
            if not target_iter_dir.is_dir():
                return error_result(
                    f"Iteration {ver!r} does not exist; omit iteration to allocate next vNNN.",
                    error_code="iteration_not_found",
                )
            if effective_source_code is None:
                existing_model = target_iter_dir / IterationFiles.MODEL_PY
                if not existing_model.is_file():
                    return error_result(
                        "Provide script_code, script_path, preset='p2s_calibration_coupon', "
                        "copy_script_from, or an existing iterations/vNNN/model.py.",
                        error_code="missing_cad_script",
                    )
                effective_source_code = existing_model.read_text(encoding="utf-8")
                existing_err = validate_cad_script_ast(effective_source_code)
                if existing_err is not None:
                    return error_result(existing_err, error_code="cad_script_forbidden")
    except (LockViolationError, ProjectError, OSError) as exc:
        return error_result(str(exc), error_code="cad_prepare_failed")

    if effective_source_code is None:
        return error_result(
            "Provide script_code, script_path, preset='p2s_calibration_coupon', "
            "copy_script_from, or an existing iterations/vNNN/model.py.",
            error_code="missing_cad_script",
        )

    # Step 3: Stage execution in an isolated temporary directory so failures never corrupt iter_dir
    clamped_timeout = max(5, min(int(timeout_s), 300))
    staged_files: dict[str, bytes] = {}
    runner_meta: dict[str, Any] = {}
    label_ver = ver or "new iteration"
    cad_build_milestone = format_scoped_milestone("cad_build", resolved_part_tag)
    script_hash_short = hashlib.sha256(effective_source_code.encode("utf-8")).hexdigest()[:16]
    breaker_build_params: dict[str, Any] = {
        "material": material,
        "script_sha16": script_hash_short,
        **(parameters or {}),
    }

    with tempfile.TemporaryDirectory(prefix="harness_cad_stage_") as stage_raw:
        stage_dir = Path(stage_raw).resolve()
        stage_model_py = stage_dir / IterationFiles.MODEL_PY
        atomic_write_text(stage_model_py, effective_source_code)
        if target_iter_dir is not None:
            _link_readonly_iter_inputs(target_iter_dir, stage_dir)

        run_res = _call_with_supported_kwargs(
            run_cad_subprocess,
            optional_kwargs={
                "center_xy": center_xy,
                "part_colors_hex": part_colors_hex,
            },
            repo_root=server.repo_root,
            proj_dir=proj_dir,
            iter_dir=stage_dir,
            model_py=stage_model_py,
            material=material,
            part_materials=part_materials,
            part_slots=part_slots,
            timeout_s=clamped_timeout,
        )
        if run_res.timed_out:
            cb_fail = _record_project_circuit_breaker(
                proj_dir,
                milestone=cad_build_milestone,
                iteration=ver or "v000",
                params=breaker_build_params,
                defect_classes=["cad_timeout"],
                metrics={"hard_fail_count": 1},
                passed=False,
                error_signature=f"cad_timeout:{clamped_timeout}s",
            )
            msg = f"CAD build timed out after {clamped_timeout} s in {label_ver}."
            cb_dict = cb_fail.model_dump(mode="json")
            banner = _format_breaker_banner(cb_dict, milestone=cad_build_milestone)
            if banner:
                msg += f" {banner}"
            return error_result(
                msg,
                error_code="cad_timeout",
                details={"circuit_breaker": cb_dict},
            )
        if run_res.exec_error is not None:
            cb_fail = _record_project_circuit_breaker(
                proj_dir,
                milestone=cad_build_milestone,
                iteration=ver or "v000",
                params=breaker_build_params,
                defect_classes=["cad_exec_error"],
                metrics={"hard_fail_count": 1},
                passed=False,
                error_signature=f"cad_exec_error:{run_res.exec_error[:160]}",
            )
            msg = f"Failed to execute CAD subprocess: {run_res.exec_error}"
            cb_dict = cb_fail.model_dump(mode="json")
            banner = _format_breaker_banner(cb_dict, milestone=cad_build_milestone)
            if banner:
                msg += f" {banner}"
            return error_result(
                msg,
                error_code="cad_exec_error",
                details={"circuit_breaker": cb_dict},
            )
        if not run_res.ok:
            err_tail = (run_res.stderr or run_res.stdout or "").strip()[-800:]
            err_last_line = err_tail.splitlines()[-1].strip()[:160] if err_tail else ""
            cb_fail = _record_project_circuit_breaker(
                proj_dir,
                milestone=cad_build_milestone,
                iteration=ver or "v000",
                params=breaker_build_params,
                defect_classes=["cad_build_failed"],
                metrics={"hard_fail_count": 1},
                passed=False,
                error_signature=f"cad_build_failed:{run_res.returncode}:{err_last_line}",
            )
            msg = f"CAD build failed (exit={run_res.returncode}) in {label_ver}: {err_tail}"
            cb_dict = cb_fail.model_dump(mode="json")
            banner = _format_breaker_banner(cb_dict, milestone=cad_build_milestone)
            if banner:
                msg += f"\n{banner}"
            return error_result(
                msg,
                error_code="cad_build_failed",
                details={
                    "iteration": ver or None,
                    "returncode": run_res.returncode,
                    "stderr_tail": err_tail,
                    "circuit_breaker": cb_dict,
                },
            )

        runner_meta = run_res.runner_meta
        staged_files = _collect_staged_cad_outputs(stage_dir, effective_source_code)

    # Persist part_tag in params.json when explicitly provided so downstream QA/critic auto-scope
    effective_parameters = dict(parameters) if parameters is not None else None
    if resolved_part_tag is not None and part_tag is not None and part_tag.strip():
        if effective_parameters is None:
            effective_parameters = {"part_tag": resolved_part_tag}
        else:
            effective_parameters.setdefault("part_tag", resolved_part_tag)

    # Step 4: Allocate fresh iteration (only after exit 0) and atomically commit staged outputs
    allocated_fresh = False
    try:
        if target_iter_dir is None:
            iter_dir = next_iteration(
                proj_dir,
                summary=summary,
                material=material,
                parameters=effective_parameters,
                part_materials=part_materials,
                repo_root=server.repo_root,
                actor="mcp",
            )
            ver = iter_dir.name
            allocated_fresh = True
        else:
            iter_dir = target_iter_dir
    except (LockViolationError, ProjectError, OSError) as exc:
        return error_result(str(exc), error_code="cad_prepare_failed")

    artifacts: dict[str, str] = {}
    digests: dict[str, str] = {}
    primary_sha: str | None = None

    def _commit_cad_build(cur_state: ProjectState) -> ProjectState:
        nonlocal primary_sha
        _assert_rebuild_targets_unlocked(proj_dir, iter_dir)
        target_ref = next((ref for ref in cur_state.iterations if ref.version == ver), None)
        if target_ref is not None and target_ref.is_locked:
            raise ProjectError(f"Iteration {ver!r} is LOCKED; cannot commit CAD build.")

        with flock_directory(iter_dir):
            for rel_name, raw_bytes in staged_files.items():
                dst = iter_dir / rel_name
                assert_path_unlocked(dst, project_dir=proj_dir)
                atomic_write_bytes(dst, raw_bytes)

            if is_rebuild:
                # Remove stale CAD outputs not emitted by this rebuild (e.g. old model.step)
                for fname in _CAD_PRIMARY_ARTIFACTS:
                    if fname not in staged_files:
                        (iter_dir / fname).unlink(missing_ok=True)
                refreshed_params = _build_refreshed_iteration_params(
                    iter_dir=iter_dir,
                    version=ver,
                    material=material,
                    part_materials=part_materials,
                    summary=summary,
                    parameters=effective_parameters,
                    repo_root=server.repo_root,
                )
                atomic_write_text(
                    iter_dir / IterationFiles.PARAMS_JSON,
                    refreshed_params.model_dump_json(indent=2) + "\n",
                )
                _invalidate_stale_verification_artifacts(iter_dir)

        for fname in _CAD_PRIMARY_ARTIFACTS:
            fpath = iter_dir / fname
            if fpath.is_file():
                artifacts[fname] = str(fpath.relative_to(proj_dir))
                digests[fname] = sha256_file(fpath)

        for rel_name in sorted(staged_files):
            if rel_name == IterationFiles.MODEL_PY or rel_name in artifacts:
                continue
            fpath = iter_dir / rel_name
            if fpath.is_file():
                artifacts[rel_name] = str(fpath.relative_to(proj_dir))
                digests[rel_name] = sha256_file(fpath)

        primary_sha = (
            digests.get(IterationFiles.MODEL_3MF)
            or digests.get(IterationFiles.MODEL_STEP)
            or digests.get(IterationFiles.MODEL_STL)
        )

        ref_updates: dict[str, Any] = {
            "model_sha256": primary_sha,
            "material": material,
        }
        if summary:
            ref_updates["summary"] = summary
        if is_rebuild:
            ref_updates["qa_geometry_ok"] = None
            ref_updates["qa_slice_ok"] = None
            ref_updates["review_verdict"] = None

        new_iters = [
            ref.model_copy(update=ref_updates) if ref.version == ver else ref
            for ref in cur_state.iterations
        ]
        state_updates: dict[str, Any] = {"iterations": new_iters}
        if cur_state.phase in {ProjectPhase.INTAKE, ProjectPhase.CONCEPT}:
            state_updates["phase"] = ProjectPhase.MODEL
        return cur_state.model_copy(update=state_updates)

    try:
        update_project_state(proj_dir, _commit_cad_build)
    except (LockViolationError, ProjectError, OSError) as exc:
        if allocated_fresh:
            _rollback_fresh_iteration(proj_dir, ver, iter_dir)
        return error_result(str(exc), error_code="cad_iteration_locked")

    _clear_existing_cad_build_breaker_on_success(
        proj_dir,
        milestone=cad_build_milestone,
        iteration=ver,
        params=breaker_build_params,
    )

    ledger_details: dict[str, Any] = {
        "material": material,
        "rebuild": is_rebuild,
        "artifacts": sorted(artifacts.keys()),
        "bbox_mm": runner_meta.get("bbox_mm"),
    }
    if copied_from_meta is not None:
        ledger_details["copied_from"] = copied_from_meta
    if resolved_part_tag is not None:
        ledger_details["part_tag"] = resolved_part_tag

    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="cad_built",
            project_id=proj_dir.name,
            actor="mcp",
            iteration=ver,
            status="ok",
            artifact_sha256=primary_sha,
            summary=f"{'Rebuilt' if is_rebuild else 'Built'} CAD iteration {ver} ({material})",
            details=ledger_details,
        ),
    )
    response_payload: dict[str, Any] = {
        "ok": True,
        "project_id": proj_dir.name,
        "iteration": ver,
        "rebuild": is_rebuild,
        "material": material,
        "artifacts": artifacts,
        "sha256": digests,
        "bbox_mm": runner_meta.get("bbox_mm"),
        "solid_count": runner_meta.get("solid_count"),
        "triangle_count": runner_meta.get("triangle_count"),
    }
    if resolved_part_tag is not None:
        response_payload["part_tag"] = resolved_part_tag
    if copied_from_meta is not None:
        response_payload["copied_from"] = copied_from_meta

    bbox_val = runner_meta.get("bbox_mm")
    bbox_str = (
        f", bbox_mm=[{bbox_val[0]:.1f}, {bbox_val[1]:.1f}, {bbox_val[2]:.1f}]"
        if isinstance(bbox_val, (list, tuple)) and len(bbox_val) == 3
        else ""
    )
    response_text = (
        f"{'Rebuilt' if is_rebuild else 'Built'} CAD iteration {ver} in {proj_dir.name} "
        f"({len(artifacts)} artifacts exported{bbox_str})."
    )

    if run_qa:
        qa_geom_res = handle_run_geometry_qa(
            server,
            project_id=proj_dir.name,
            iteration=ver,
            material=material,
            part_materials=part_materials,
            part_tag=resolved_part_tag,
        )
        qa_geom_payload = qa_geom_res.structuredContent or {}
        geom_ok = not qa_geom_res.isError and bool(qa_geom_payload.get("ok") is True)
        geom_status = str(qa_geom_payload.get("status", "error" if qa_geom_res.isError else "fail"))
        findings = qa_geom_payload.get("findings")
        findings_list = list(findings) if isinstance(findings, list) else []
        overhangs_dict = qa_geom_payload.get("overhangs")
        high_risk_regions = (
            list(overhangs_dict.get("high_risk_regions_cad_mm", []))
            if isinstance(overhangs_dict, dict)
            else []
        )
        walls_dict = qa_geom_payload.get("walls")
        thin_regions = (
            list(walls_dict.get("thin_regions_cad_mm", []))
            if isinstance(walls_dict, dict)
            else []
        )

        qa_slice_res = handle_run_slicer_qa(
            server,
            project_id=proj_dir.name,
            iteration=ver,
        )
        qa_slice_payload = qa_slice_res.structuredContent or {}
        slice_status = str(
            qa_slice_payload.get("status", "error" if qa_slice_res.isError else "fail")
        )

        render_pack_payload: dict[str, Any] | None = None
        render_skipped = False
        if geom_ok and typed_render_on_pass != "never":
            rp_res = handle_generate_render_pack(
                server,
                project_id=proj_dir.name,
                iteration=ver,
                backend=typed_render_on_pass,
            )
            render_pack_payload = rp_res.structuredContent or {}
        elif not geom_ok and typed_render_on_pass != "never":
            render_skipped = True

        ev_res = handle_get_iteration_evidence(
            server,
            project_id=proj_dir.name,
            iteration=ver,
        )
        ev_payload = ev_res.structuredContent or {}

        response_payload["qa_geometry"] = qa_geom_payload
        response_payload["qa_slice"] = qa_slice_payload
        response_payload["findings"] = findings_list
        response_payload["high_risk_regions_cad_mm"] = high_risk_regions
        response_payload["thin_regions_cad_mm"] = thin_regions
        response_payload["render_pack"] = render_pack_payload
        response_payload["bbox_min_mm"] = qa_geom_payload.get("bbox_min_mm")
        response_payload["bbox_max_mm"] = qa_geom_payload.get("bbox_max_mm")
        response_payload["plate_centering_ok"] = qa_geom_payload.get("plate_centering_ok")
        geom_cb = qa_geom_payload.get("circuit_breaker")
        if isinstance(geom_cb, dict):
            response_payload["circuit_breaker"] = geom_cb
        if render_skipped:
            response_payload["render_skipped"] = True
            response_payload["render_skip_reason"] = "geometry_qa_failed"
        if isinstance(ev_payload.get("evidence"), dict):
            response_payload["evidence"] = ev_payload["evidence"]

        qa_summary_parts = [
            f"Tier 1 QA: {geom_status.upper()} ({len(findings_list)} findings)",
            f"Tier 2 Slicer: {slice_status.upper()}",
        ]
        if render_skipped:
            qa_summary_parts.append(
                f"Render Pack skipped on QA FAIL "
                f"(high_risk_overhang_regions={len(high_risk_regions)}, "
                f"thin_wall_regions={len(thin_regions)})"
            )
        elif render_pack_payload is not None:
            sheets_val = render_pack_payload.get("sheets")
            n_sheets = len(sheets_val) if isinstance(sheets_val, list) else 0
            qa_summary_parts.append(
                f"Render Pack: {n_sheets} sheets (backend={typed_render_on_pass})"
            )
        response_text += " " + "; ".join(qa_summary_parts) + "."

        # Embed bounds, findings, slicer metrics, and breaker status directly in TextContent
        extra_lines: list[str] = []
        bmin_g = qa_geom_payload.get("bbox_min_mm")
        bmax_g = qa_geom_payload.get("bbox_max_mm")
        plate_ok = qa_geom_payload.get("plate_centering_ok")
        if bmin_g is not None and bmax_g is not None:
            extra_lines.append(
                f"Bounds: bbox_min_mm={bmin_g}, bbox_max_mm={bmax_g}, "
                f"plate_centering_ok={plate_ok}"
            )
        findings_block = _format_qa_findings_lines(findings_list)
        if findings_block:
            extra_lines.append("QA Findings:\n" + findings_block)
        extra_lines.append(_format_slicer_metrics_line(qa_slice_payload))
        if isinstance(geom_cb, dict) and geom_cb.get("tripped"):
            extra_lines.append(
                _format_breaker_banner(
                    geom_cb,
                    milestone=format_scoped_milestone("geometry_qa", resolved_part_tag),
                )
            )
        if extra_lines:
            response_text += "\n" + "\n".join(extra_lines)

    return tool_result(response_text, response_payload)


def handle_run_geometry_qa(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str | None = None,
    material: str | None = None,
    part_materials: list[str] | None = None,
    ams_mode: bool = True,
    plate_coordinates: bool = False,
    part_tag: str | None = None,
) -> types.CallToolResult:
    """Run deterministic Tier 1 B-Rep, manifold, overhang, Z-slice wall, and stability QA."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        ver = resolve_active_or_explicit_iteration(proj_dir, iteration)
        iter_dir = get_iteration_dir(proj_dir, ver)
        qa_path = iter_dir / IterationFiles.QA_GEOMETRY
        assert_path_unlocked(iter_dir, project_dir=proj_dir)
        assert_path_unlocked(qa_path, project_dir=proj_dir)
        assert_path_unlocked(
            iter_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET4_FOOTPRINT,
            project_dir=proj_dir,
        )
    except (AssetSecurityError, FileNotFoundError, ProjectError, LockViolationError) as exc:
        return error_result(str(exc), error_code="geometry_qa_blocked")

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
        return error_result(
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

    resolved_part_tag = _resolve_part_tag(part_tag, iter_dir=iter_dir)
    geom_milestone = format_scoped_milestone("geometry_qa", resolved_part_tag)

    footprint_dst = iter_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET4_FOOTPRINT
    footprint_bytes: bytes | None = None
    try:
        cal_profile = load_calibration_profile(repo_root=server.repo_root)
        with tempfile.TemporaryDirectory(prefix="harness_geom_qa_") as tmp_dir:
            tmp_footprint = Path(tmp_dir) / IterationFiles.SHEET4_FOOTPRINT
            report = run_tier1_geometry_qa(
                model_file,
                step_path=step_file,
                material=resolved_mat,
                part_materials=part_materials,
                footprint_out_path=tmp_footprint,
                profile=cal_profile,
                ams_mode=ams_mode,
                plate_coordinates=plate_coordinates,
            )
            if tmp_footprint.is_file():
                footprint_bytes = tmp_footprint.read_bytes()
    except Exception as exc:
        return error_result(f"Geometry QA error: {exc}", error_code="geometry_qa_error")

    rel_updates: dict[str, Any] = {"model_path": str(model_file.relative_to(proj_dir))}
    if step_file is not None:
        rel_updates["step_path"] = str(step_file.relative_to(proj_dir))
    if footprint_bytes is not None:
        rel_updates["footprint_image_path"] = str(footprint_dst.relative_to(proj_dir))
    elif report.footprint_image_path:
        fp = Path(report.footprint_image_path).resolve()
        if fp.is_relative_to(proj_dir.resolve()):
            rel_updates["footprint_image_path"] = str(fp.relative_to(proj_dir.resolve()))
    portable_report = report.model_copy(update=rel_updates)

    qa_sha = ""

    def _persist_geom_qa(cur_state: ProjectState) -> ProjectState:
        nonlocal qa_sha
        assert_path_unlocked(iter_dir, project_dir=proj_dir)
        assert_path_unlocked(qa_path, project_dir=proj_dir)
        assert_path_unlocked(footprint_dst, project_dir=proj_dir)
        target_ref = next((r for r in cur_state.iterations if r.version == ver), None)
        if target_ref is not None and target_ref.is_locked:
            raise ProjectError(f"Iteration {ver!r} is LOCKED; cannot persist geometry QA.")
        if footprint_bytes is not None:
            atomic_write_bytes(footprint_dst, footprint_bytes)
        atomic_write_text(qa_path, portable_report.model_dump_json(indent=2) + "\n")
        qa_sha = sha256_file(qa_path)
        new_iters = [
            ref.model_copy(
                update={
                    "qa_geometry_ok": portable_report.ok,
                    "model_sha256": portable_report.model_sha256,
                }
            )
            if ref.version == ver
            else ref
            for ref in cur_state.iterations
        ]
        state_updates: dict[str, Any] = {"iterations": new_iters}
        if cur_state.phase in {ProjectPhase.INTAKE, ProjectPhase.CONCEPT, ProjectPhase.MODEL}:
            state_updates["phase"] = ProjectPhase.QA
        return cur_state.model_copy(update=state_updates)

    try:
        update_project_state(proj_dir, _persist_geom_qa)
    except (LockViolationError, ProjectError) as exc:
        return error_result(str(exc), error_code="geometry_qa_blocked")

    fail_codes = sorted(
        {
            f.code
            for f in portable_report.findings
            if f.severity in {Severity.FAIL, Severity.CRITICAL}
        }
    )
    if not portable_report.ok and not fail_codes:
        fail_codes = ["geometry_qa_fail"]
    cb_metrics: dict[str, Any] = {
        "hard_fail_count": sum(
            1
            for f in portable_report.findings
            if f.severity in {Severity.FAIL, Severity.CRITICAL}
        ),
        "warn_count": sum(1 for f in portable_report.findings if f.severity is Severity.WARN),
        "floating_island_count": len(portable_report.floating_islands),
        "high_risk_overhang_area_mm2": (
            portable_report.overhangs.high_risk_area_mm2
            if portable_report.overhangs is not None
            else 0.0
        ),
        "thin_wall_fail_count": (
            portable_report.walls.hard_fail_count if portable_report.walls is not None else 0
        ),
    }
    cb_decision = _record_project_circuit_breaker(
        proj_dir,
        milestone=geom_milestone,
        iteration=ver,
        params=_load_iteration_params_for_breaker(iter_dir, fallback_material=resolved_mat),
        defect_classes=fail_codes,
        metrics=cb_metrics,
        passed=portable_report.ok,
    )

    payload = portable_report.model_dump(mode="json")
    findings_json = payload.get("findings")
    findings_list = list(findings_json) if isinstance(findings_json, list) else []
    plate_centering_ok = _compute_plate_centering_ok(
        portable_report.bbox_min_mm,
        portable_report.bbox_max_mm,
        cal_profile.build_volume_mm,
        portable_report.exceeds_build_volume,
        findings_list,
    )
    payload["plate_centering_ok"] = plate_centering_ok
    payload["qa_geometry_sha256"] = qa_sha
    cb_dict = cb_decision.model_dump(mode="json")
    payload["circuit_breaker"] = cb_dict
    if resolved_part_tag is not None:
        payload["part_tag"] = resolved_part_tag

    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="geometry_qa",
            project_id=proj_dir.name,
            actor="mcp",
            iteration=ver,
            status=(
                "ok"
                if portable_report.status == "pass"
                else ("warn" if portable_report.status == "warn" else "fail")
            ),
            artifact_sha256=qa_sha,
            summary=f"Tier 1 Geometry QA {portable_report.status.upper()} on {ver}",
            details={
                "findings_count": len(portable_report.findings),
                "plate_centering_ok": plate_centering_ok,
                "milestone": geom_milestone,
                "circuit_breaker_tripped": cb_decision.tripped,
            },
        ),
    )

    bmin_out = (
        list(portable_report.bbox_min_mm) if portable_report.bbox_min_mm is not None else None
    )
    bmax_out = (
        list(portable_report.bbox_max_mm) if portable_report.bbox_max_mm is not None else None
    )
    lines = [
        f"Tier 1 Geometry QA on {proj_dir.name}/{ver}: {portable_report.status.upper()} "
        f"(ok={portable_report.ok}, findings={len(portable_report.findings)}).",
        f"Bounds: bbox_min_mm={bmin_out}, "
        f"bbox_max_mm={bmax_out}, "
        f"plate_centering_ok={plate_centering_ok}",
    ]
    findings_block = _format_qa_findings_lines(findings_list)
    if findings_block:
        lines.append("QA Findings:\n" + findings_block)
    if cb_decision.tripped:
        lines.append(_format_breaker_banner(cb_dict, milestone=geom_milestone))
    return tool_result("\n".join(lines), payload)


def handle_run_slicer_qa(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str | None = None,
    timeout_s: int = 180,
    print_sequence: str = "by layer",
    arrange: bool = False,
) -> types.CallToolResult:
    """Run headless Bambu Studio CLI slicing (or return honest ``slicer_unavailable``)."""
    if print_sequence not in {"by layer", "by object"}:
        return error_result(
            f"Invalid print_sequence {print_sequence!r}; expected 'by layer' or 'by object'.",
            error_code="invalid_print_sequence",
        )
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        ver = resolve_active_or_explicit_iteration(proj_dir, iteration)
        iter_dir = get_iteration_dir(proj_dir, ver)
        slice_qa_path = iter_dir / IterationFiles.QA_SLICE
        plate_out_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
        assert_path_unlocked(iter_dir, project_dir=proj_dir)
        assert_path_unlocked(slice_qa_path, project_dir=proj_dir)
        assert_path_unlocked(plate_out_path, project_dir=proj_dir)
    except (AssetSecurityError, FileNotFoundError, ProjectError, LockViolationError) as exc:
        return error_result(str(exc), error_code="slicer_qa_blocked")

    model_file: Path | None = None
    for name in (IterationFiles.MODEL_3MF, IterationFiles.MODEL_STL):
        cand = iter_dir / name
        if cand.is_file():
            model_file = cand
            break
    if model_file is None:
        return error_result(
            f"No sliceable .3mf or .stl found in {ver}",
            error_code="model_missing",
        )

    clamped_timeout = max(10, min(int(timeout_s), 600))
    plate_bytes: bytes | None = None
    try:
        cal_profile = load_calibration_profile(repo_root=server.repo_root)
        with tempfile.TemporaryDirectory(prefix="harness_slice_qa_") as tmp_dir:
            tmp_plate = Path(tmp_dir) / IterationFiles.PLATE_GCODE_3MF
            report = _call_with_supported_kwargs(
                run_tier2_slicer_qa,
                model_file,
                optional_kwargs={
                    "print_sequence": print_sequence,
                    "arrange": arrange,
                },
                out_plate_path=tmp_plate,
                template_path=get_p2s_template_path(server.repo_root),
                timeout_s=clamped_timeout,
                profile=cal_profile,
            )
            if tmp_plate.is_file():
                plate_bytes = tmp_plate.read_bytes()
    except Exception as exc:
        return error_result(f"Slicer QA error: {exc}", error_code="slicer_qa_error")

    if plate_bytes is not None:
        report = report.model_copy(
            update={"plate_path": str(plate_out_path.relative_to(proj_dir))}
        )
    elif report.plate_path:
        pp = Path(report.plate_path).resolve()
        if pp.is_relative_to(proj_dir.resolve()):
            report = report.model_copy(
                update={"plate_path": str(pp.relative_to(proj_dir.resolve()))}
            )

    slice_sha = ""

    def _persist_slice_qa(cur_state: ProjectState) -> ProjectState:
        nonlocal slice_sha
        assert_path_unlocked(iter_dir, project_dir=proj_dir)
        assert_path_unlocked(slice_qa_path, project_dir=proj_dir)
        assert_path_unlocked(plate_out_path, project_dir=proj_dir)
        target_ref = next((r for r in cur_state.iterations if r.version == ver), None)
        if target_ref is not None and target_ref.is_locked:
            raise ProjectError(f"Iteration {ver!r} is LOCKED; cannot persist slicer QA.")
        if plate_bytes is not None:
            atomic_write_bytes(plate_out_path, plate_bytes)
        atomic_write_text(slice_qa_path, report.model_dump_json(indent=2) + "\n")
        slice_sha = sha256_file(slice_qa_path)
        new_iters = [
            ref.model_copy(update={"qa_slice_ok": report.ok}) if ref.version == ver else ref
            for ref in cur_state.iterations
        ]
        state_updates: dict[str, Any] = {"iterations": new_iters}
        if report.status != "slicer_unavailable" and cur_state.phase in {
            ProjectPhase.MODEL,
            ProjectPhase.QA,
        }:
            state_updates["phase"] = ProjectPhase.SLICE
        return cur_state.model_copy(update=state_updates)

    try:
        update_project_state(proj_dir, _persist_slice_qa)
    except (LockViolationError, ProjectError) as exc:
        return error_result(str(exc), error_code="slicer_qa_blocked")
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
            details={
                "plate_sha256": report.plate_sha256,
                "print_sequence": print_sequence,
                "arrange": arrange,
            },
        ),
    )
    payload = report.model_dump(mode="json")
    payload["qa_slice_sha256"] = slice_sha
    payload["print_sequence"] = print_sequence
    payload["arrange"] = arrange

    lines = [
        f"Tier 2 Slicer QA on {proj_dir.name}/{ver}: {report.status.upper()} — {report.message}",
        _format_slicer_metrics_line(payload),
    ]
    warns = payload.get("warnings")
    if isinstance(warns, list) and warns:
        for w in warns[:5]:
            if isinstance(w, Mapping):
                w_sev = str(w.get("severity", "warn")).upper()
                w_code = str(w.get("code", "SLICER_WARNING"))
                w_msg = str(w.get("message", "")).strip()
                lines.append(f"- [{w_sev}] {w_code}: {w_msg}")
    return tool_result("\n".join(lines), payload)


def handle_generate_render_pack(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str | None = None,
    backend: str = "auto",
    extra_slices: Sequence[ExtraSliceSpec | dict[str, Any]] | None = None,
    slices_only: bool = False,
    view_asset: str | None = None,
) -> types.CallToolResult:
    """Render 4 diagnostic PNG sheets (plus optional targeted ``sheet5_targeted_slices.png``)."""
    if backend not in {"auto", "playwright", "python"}:
        return error_result(
            f"Invalid render backend {backend!r}; expected 'auto', 'playwright', or 'python'.",
            error_code="invalid_backend",
        )
    typed_backend = cast(Literal["auto", "playwright", "python"], backend)

    normalized_slices: list[dict[str, Any]] = []
    if extra_slices:
        try:
            for item in extra_slices:
                spec = (
                    item
                    if isinstance(item, ExtraSliceSpec)
                    else ExtraSliceSpec.model_validate(item)
                )
                normalized_slices.append(spec.model_dump())
        except (ValidationError, ValueError) as exc:
            return error_result(f"Invalid extra_slices: {exc}", error_code="invalid_extra_slices")

    if slices_only and not normalized_slices:
        return error_result(
            "slices_only=True requires at least one entry in extra_slices.",
            error_code="invalid_extra_slices",
        )

    clean_view_asset = (
        view_asset.strip() if isinstance(view_asset, str) and view_asset.strip() else None
    )

    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        ver = resolve_active_or_explicit_iteration(proj_dir, iteration)
        rp_kwargs: dict[str, Any] = {
            "asset_base_url": server.asset_server.base_url,
            "studio_html_path": server.studio_html_path,
            "repo_root": server.repo_root,
            "backend": typed_backend,
        }
        if normalized_slices:
            rp_kwargs["extra_slices"] = normalized_slices
        if slices_only:
            rp_kwargs["slices_only"] = True
        if clean_view_asset is not None:
            rp_kwargs["view_asset"] = clean_view_asset
        manifest = run_render_pack(proj_dir, ver, **rp_kwargs)
    except Exception as exc:
        return error_result(str(exc), error_code="render_pack_failed")

    render_hashes = {s.name: s.sha256 for s in manifest.sheets}
    ledger_details: dict[str, Any] = {
        "renderer": manifest.sheets[0].renderer if manifest.sheets else "unknown",
        "sheets": list(render_hashes.keys()),
        "extra_slice_count": len(normalized_slices),
        "slices_only": bool(slices_only),
    }
    if clean_view_asset is not None:
        ledger_details["view_asset"] = clean_view_asset

    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="render_pack",
            project_id=proj_dir.name,
            actor="mcp",
            iteration=ver,
            status="ok",
            summary=(
                f"Updated targeted slice sheet for {ver} ({len(manifest.sheets)} total sheets)"
                if slices_only
                else f"Generated {len(manifest.sheets)} diagnostic sheets for {ver}"
                + (f" (view_asset={clean_view_asset})" if clean_view_asset else "")
            ),
            details=ledger_details,
        ),
    )
    payload = manifest.model_dump(mode="json")
    payload["render_sha256"] = render_hashes
    payload["slices_only"] = bool(slices_only)
    if clean_view_asset is not None:
        payload["view_asset"] = clean_view_asset

    asset_note = f" (view_asset={clean_view_asset})" if clean_view_asset else ""
    sheet_paths = ", ".join(s.rel_path for s in manifest.sheets)
    summary_line = (
        f"Updated sheet5_targeted_slices.png for {proj_dir.name}/{ver}{asset_note} "
        f"(slices_only=True, {len(manifest.sheets)} sheets in manifest)."
        if slices_only
        else f"Generated {len(manifest.sheets)} diagnostic render sheets "
        f"for {proj_dir.name}/{ver}{asset_note}."
    )
    if sheet_paths:
        summary_line += f"\nSheets: {sheet_paths}"
    return tool_result(summary_line, payload)


def handle_get_iteration_evidence(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str | None = None,
) -> types.CallToolResult:
    """Compute live on-disk SHA-256 digests and artifact paths for an iteration (read-only)."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        ver = resolve_active_or_explicit_iteration(proj_dir, iteration)
        iter_dir = get_iteration_dir(proj_dir, ver).resolve()
        if not iter_dir.is_dir():
            return error_result(
                f"Iteration {ver!r} does not exist in {proj_dir.name}",
                error_code="iteration_not_found",
            )
    except (AssetSecurityError, FileNotFoundError, ProjectError) as exc:
        return error_result(str(exc), error_code="iteration_evidence_unavailable")

    resolved_proj = proj_dir.resolve()
    artifacts: dict[str, str] = {}

    for root_file in (ProjectFiles.BRIEF, ProjectFiles.DESIGN_ACTIVE):
        p = resolved_proj / root_file
        if p.is_file() and not p.is_symlink():
            artifacts[root_file] = root_file

    for name in (
        IterationFiles.MODEL_PY,
        IterationFiles.PARAMS_JSON,
        *_CAD_PRIMARY_ARTIFACTS,
        IterationFiles.QA_GEOMETRY,
        IterationFiles.QA_SLICE,
        IterationFiles.PLATE_GCODE_3MF,
        IterationFiles.REVIEW_JSON,
    ):
        cand = iter_dir / name
        if cand.is_file() and not cand.is_symlink():
            artifacts[name] = str(cand.relative_to(resolved_proj))

    # 1. Tier 1 qa-geometry.json + primary model binding
    qa_geom_sha: str | None = None
    geom_ok: bool | None = None
    geom_report: GeometryQAReport | None = None
    geom_path = iter_dir / IterationFiles.QA_GEOMETRY
    if geom_path.is_file() and not geom_path.is_symlink():
        try:
            geom_bytes = geom_path.read_bytes()
            qa_geom_sha = sha256_bytes(geom_bytes)
            geom_report = GeometryQAReport.model_validate_json(geom_bytes.decode("utf-8"))
            geom_ok = geom_report.ok
        except (OSError, UnicodeDecodeError, ValidationError, ValueError):
            pass

    model_file: Path | None = None
    if geom_report is not None and geom_report.model_path:
        resolved_model = resolve_iter_artifact(resolved_proj, iter_dir, geom_report.model_path)
        if resolved_model is not None and resolved_model.is_file():
            model_file = resolved_model
    if model_file is None:
        for name in (
            IterationFiles.MODEL_3MF,
            IterationFiles.MODEL_STL,
            IterationFiles.MODEL_STEP,
            IterationFiles.PREVIEW_GLB,
        ):
            cand = iter_dir / name
            if cand.is_file() and not cand.is_symlink():
                model_file = cand
                break
    model_sha: str | None = sha256_file(model_file) if model_file is not None else None

    # 2. Tier 2 qa-slice.json + optional plate.gcode.3mf binding
    qa_slice_sha: str | None = None
    slice_ok: bool | None = None
    slicer_status = "missing"
    plate_sha: str | None = None
    slice_report: SlicerQAReport | None = None
    slice_path = iter_dir / IterationFiles.QA_SLICE
    if slice_path.is_file() and not slice_path.is_symlink():
        try:
            slice_bytes = slice_path.read_bytes()
            qa_slice_sha = sha256_bytes(slice_bytes)
            slice_report = SlicerQAReport.model_validate_json(slice_bytes.decode("utf-8"))
            slice_ok = slice_report.ok
            slicer_status = slice_report.status
        except (OSError, UnicodeDecodeError, ValidationError, ValueError):
            slicer_status = "invalid"

    if slicer_status != "slicer_unavailable":
        plate_file: Path | None = None
        if slice_report is not None and slice_report.plate_path:
            resolved_plate = resolve_iter_artifact(resolved_proj, iter_dir, slice_report.plate_path)
            if resolved_plate is not None and resolved_plate.is_file():
                plate_file = resolved_plate
        if plate_file is None:
            default_plate = iter_dir / IterationFiles.PLATE_GCODE_3MF
            if default_plate.is_file() and not default_plate.is_symlink():
                plate_file = default_plate
        if plate_file is not None:
            plate_sha = sha256_file(plate_file)

    # 3. Diagnostic render PNGs + optional render_manifest.json
    render_sha256: dict[str, str] = {}
    invalid_renders: list[str] = []
    renders_dir = (iter_dir / IterationFiles.RENDERS_DIR).resolve()
    render_manifest_present = False
    if renders_dir.is_dir() and renders_dir.is_relative_to(iter_dir):
        manifest_path = renders_dir / RENDER_MANIFEST_FILENAME
        if manifest_path.is_file() and not manifest_path.is_symlink():
            render_manifest_present = True
            artifacts[f"{IterationFiles.RENDERS_DIR}/{RENDER_MANIFEST_FILENAME}"] = str(
                manifest_path.relative_to(resolved_proj)
            )
        for png in sorted(renders_dir.glob("*.png")):
            contained = resolve_contained(renders_dir, png.name)
            if contained is None or not contained.is_file():
                continue
            try:
                raw_png = contained.read_bytes()
                validate_png_bytes(raw_png)
            except (OSError, ValueError):
                invalid_renders.append(png.name)
                continue
            render_sha256[png.name] = sha256_bytes(raw_png)
            artifacts[f"{IterationFiles.RENDERS_DIR}/{png.name}"] = str(
                contained.relative_to(resolved_proj)
            )

    missing_required_renders = [name for name in RENDER_SHEET_NAMES if name not in render_sha256]
    slicer_available = detect_bambu_studio_cli() is not None

    evidence: dict[str, Any] = {
        "model_sha256": model_sha,
        "qa_geometry_sha256": qa_geom_sha,
        "qa_slice_sha256": qa_slice_sha,
        "plate_sha256": plate_sha,
        "render_sha256": render_sha256,
    }
    payload: dict[str, Any] = {
        "ok": True,
        "project_id": proj_dir.name,
        "iteration": ver,
        "iteration_dir": str(iter_dir.relative_to(resolved_proj)),
        "slicer_available": slicer_available,
        "slicer_status": slicer_status,
        "geometry_qa_ok": geom_ok,
        "slicer_qa_ok": slice_ok,
        "evidence": evidence,
        "model_sha256": model_sha,
        "qa_geometry_sha256": qa_geom_sha,
        "qa_slice_sha256": qa_slice_sha,
        "plate_sha256": plate_sha,
        "render_sha256": render_sha256,
        "artifacts": artifacts,
        "missing_required_renders": missing_required_renders,
        "invalid_renders": invalid_renders,
        "render_manifest_present": render_manifest_present,
    }
    summary_line = (
        f"Live evidence for {proj_dir.name}/{ver}: "
        f"model={'present' if model_sha else 'missing'}, "
        f"qa_geometry={'ok' if geom_ok else ('present' if qa_geom_sha else 'missing')}, "
        f"qa_slice={slicer_status}, renders={len(render_sha256)} PNG(s) "
        f"(missing_required={len(missing_required_renders)})."
    )
    text = f"{summary_line}\n{format_compact_json_block('EVIDENCE_JSON', evidence)}"
    return tool_result(text, payload)


def handle_log_critic_review(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str,
    verdict: str,
    summary: str,
    evidence: ReviewEvidenceInput | Mapping[str, Any] | str | None = None,
    blind_read_description: str = "",
    vqa_checks: Sequence[VqaCheckItem | Mapping[str, Any] | str] | str | None = None,
    defect_classes: Sequence[str] | str | None = None,
    slicer_unavailable_acknowledged: bool = False,
    recommended_actions: Sequence[str] | str | None = None,
    part_tag: str | None = None,
) -> types.CallToolResult:
    """Persist a Tier 3 ``CriticReviewRecord`` via fail-closed SHA-256 proof verification."""
    if not server.is_tool_allowed_for_role("log_critic_review"):
        return error_result(
            f"log_critic_review is forbidden under MCP server role {server.server_role!r}.",
            error_code="role_tool_forbidden",
            details={"tool": "log_critic_review", "server_role": server.server_role},
        )
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    try:
        evidence_payload = _normalize_critic_evidence(evidence)
        vqa_payload = _normalize_vqa_checks(vqa_checks)
        defect_list = _normalize_str_list(defect_classes)
        actions_list = _normalize_str_list(recommended_actions)
    except ValueError as exc:
        return error_result(str(exc), error_code="review_invalid")

    reviewer_role_stamp = f"critic-reviewer (mcp_role={server.server_role})"
    review_actor = f"critic-reviewer:{server.server_role}"
    try:
        record = CriticReviewRecord.model_validate(
            {
                "iteration": iteration,
                "reviewer_role": reviewer_role_stamp,
                "verdict": verdict,
                "summary": summary,
                "blind_read_description": blind_read_description,
                "vqa_checks": vqa_payload,
                "defect_classes": defect_list,
                "evidence": evidence_payload,
                "slicer_unavailable_acknowledged": slicer_unavailable_acknowledged,
                "recommended_actions": actions_list,
            }
        )
        saved = log_review(
            proj_dir,
            record,
            actor=review_actor,
            required_renders=RENDER_SHEET_NAMES,
        )
    except ReviewGuardError as exc:
        return error_result(
            str(exc),
            error_code="review_blocked",
            details={"reasons": exc.reasons},
        )
    except (LockViolationError, ValidationError, ProjectError, ValueError) as exc:
        return error_result(str(exc), error_code="review_invalid")

    iter_dir = get_iteration_dir(proj_dir, saved.iteration)
    resolved_part_tag = _resolve_part_tag(part_tag, iter_dir=iter_dir)
    critic_milestone = format_scoped_milestone("critic_review", resolved_part_tag)

    cb_passed = saved.verdict is ReviewVerdict.PASS
    cb_defects = list(saved.defect_classes)
    if not cb_passed and not cb_defects:
        vqa_defects = [f"vqa_{c.status.lower()}" for c in saved.vqa_checks if c.status != "PASS"]
        cb_defects = vqa_defects or [f"critic_{saved.verdict.value.lower()}"]
    cb_metrics: dict[str, Any] = {
        "defect_count": len(saved.defect_classes),
        "hard_fail_count": sum(1 for c in saved.vqa_checks if c.status == "FAIL"),
        "warn_count": sum(1 for c in saved.vqa_checks if c.status == "OCCLUDED"),
    }
    cb_decision = _record_project_circuit_breaker(
        proj_dir,
        milestone=critic_milestone,
        iteration=saved.iteration,
        params=_load_iteration_params_for_breaker(iter_dir),
        defect_classes=cb_defects,
        metrics=cb_metrics,
        passed=cb_passed,
    )

    cb_dict = cb_decision.model_dump(mode="json")
    text = (
        f"Logged Tier 3 critic review ({saved.verdict.value}) "
        f"for {proj_dir.name}/{saved.iteration}."
    )
    if cb_decision.tripped:
        text += "\n" + _format_breaker_banner(cb_dict, milestone=critic_milestone)
    res_payload: dict[str, Any] = {
        "ok": True,
        "project_id": proj_dir.name,
        "server_role": server.server_role,
        "review": saved.model_dump(mode="json"),
        "circuit_breaker": cb_dict,
    }
    if resolved_part_tag is not None:
        res_payload["part_tag"] = resolved_part_tag
    return tool_result(text, res_payload)


def register_cad_qa_tools(server: HarnessFastMCP) -> None:
    """Register CAD build, Tier 1/2 QA, Render Pack, evidence, and Tier 3 critic tools."""

    @server.tool(
        name="build_cad_iteration",
        title="Build CAD Iteration",
        description=(
            "Build or rebuild a CAD iteration in an isolated temp-staged subprocess and "
            "atomically commit model.py, params.json, STEP/STL, Bambu 3MF, and glTF 2.0 "
            "preview.glb on exit 0. Script build_part(material=...) may return build123d "
            "shapes or manifold3d.Manifold / trimesh.Trimesh; parameters populates params.json. "
            "Recommended single-call pipeline: pass run_qa=True, render_on_pass='python' for "
            "fast iterative drafts, or run_qa=True, render_on_pass='auto' for release candidates."
        ),
    )
    def tool_build_cad_iteration(
        project_id: Annotated[str, Field(description="Project directory ID (YYYY-MM-DD-slug).")],
        script_code: Annotated[
            str | None,
            Field(
                description=(
                    "Python CAD script defining build_part(material=...) returning build123d "
                    "shape(s) or manifold3d.Manifold / trimesh.Trimesh."
                )
            ),
        ] = None,
        script_path: Annotated[
            str | None,
            Field(description="Project-relative .py script path (alternative to script_code)."),
        ] = None,
        preset: Annotated[
            str | None,
            Field(description="Built-in preset name ('p2s_calibration_coupon')."),
        ] = None,
        copy_script_from: Annotated[
            dict[str, str] | None,
            Field(
                description=(
                    "Read-only cross-project copy: {'project_id': '<id>', 'iteration': 'vNNN'} "
                    "(jailed under projects/, alternative to script_code/script_path/preset)."
                )
            ),
        ] = None,
        iteration: Annotated[
            str | None,
            Field(
                description=(
                    "Existing unlocked vNNN to rebuild (invalidates stale QA/renders/review); "
                    "omit to allocate next vNNN."
                )
            ),
        ] = None,
        material: Annotated[
            MaterialLiteral,
            Field(description="Primary material ID: pla_basic, petg_cf, pla_plus, or tpu."),
        ] = "pla_basic",
        part_materials: Annotated[
            list[str] | None,
            Field(description="Optional per-body material IDs for multi-body exports."),
        ] = None,
        part_slots: Annotated[
            list[int] | None,
            Field(
                description=(
                    "Optional 1-based AMS slot indices (1..16 or 254 for external spool) per body."
                )
            ),
        ] = None,
        part_colors_hex: Annotated[
            list[str] | None,
            Field(description="Optional per-body hex RGB colors (e.g. ['#1E1E22', '#E8833A'])."),
        ] = None,
        center_xy: Annotated[
            bool,
            Field(
                description=(
                    "Auto-center exported model XY around (0, 0) on P2S bed (default True; "
                    "set False only for deliberate asymmetric/plate-fixed layouts)."
                )
            ),
        ] = True,
        summary: Annotated[
            str, Field(description="Short change summary recorded in params.json and state.json.")
        ] = "",
        parameters: Annotated[
            dict[str, Any] | None,
            Field(
                description=(
                    "Key design dimensions/parameters persisted in iterations/vNNN/params.json."
                )
            ),
        ] = None,
        part_tag: Annotated[
            str | None,
            Field(
                description=(
                    "Optional sub-plate/part tag (e.g. 'plate_a') to scope CircuitBreaker "
                    "tracking independently across multi-plate iterations."
                )
            ),
        ] = None,
        override_breaker_decision_id: Annotated[
            str | None,
            Field(
                description=(
                    "Optional post-trip human decision ID (author='human', timestamp > tripped_at) "
                    "to unlock a tripped CircuitBreaker for this milestone."
                )
            ),
        ] = None,
        timeout_s: Annotated[
            int, Field(description="Subprocess timeout in seconds (clamped 5..300).")
        ] = 120,
        run_qa: Annotated[
            bool,
            Field(
                description=(
                    "When True, immediately run Tier 1 Geometry QA + Tier 2 Slicer QA after "
                    "commit and return findings + live evidence digests in one call."
                )
            ),
        ] = False,
        render_on_pass: Annotated[
            RenderOnPassLiteral,
            Field(
                description=(
                    "Auto-render when run_qa=True and geometry QA returns PASS/WARN: "
                    "'never' (default), 'python' (fast drafts), or 'auto' (WebGL release)."
                )
            ),
        ] = "never",
    ) -> types.CallToolResult:
        return handle_build_cad_iteration(
            server,
            project_id=project_id,
            script_code=script_code,
            script_path=script_path,
            preset=preset,
            copy_script_from=copy_script_from,
            iteration=iteration,
            material=material,
            part_materials=part_materials,
            part_slots=part_slots,
            part_colors_hex=part_colors_hex,
            center_xy=center_xy,
            summary=summary,
            parameters=parameters,
            part_tag=part_tag,
            override_breaker_decision_id=override_breaker_decision_id,
            timeout_s=timeout_s,
            run_qa=run_qa,
            render_on_pass=render_on_pass,
        )

    @server.tool(
        name="run_geometry_qa",
        title="Run Tier 1 Geometry QA",
        description=(
            "Run deterministic Tier 1 B-Rep, manifold, overhang, Z-slice wall, and stability QA "
            "with persistent CircuitBreaker tracking."
        ),
    )
    def tool_run_geometry_qa(
        project_id: Annotated[str, Field(description="Project directory ID (YYYY-MM-DD-slug).")],
        iteration: Annotated[
            str | None, Field(description="Iteration tag vNNN (defaults to active_version).")
        ] = None,
        material: Annotated[
            MaterialLiteral | None,
            Field(description="Optional material override (defaults to params.json)."),
        ] = None,
        part_materials: Annotated[
            list[str] | None, Field(description="Optional per-body material IDs.")
        ] = None,
        ams_mode: Annotated[
            bool, Field(description="Check safe AMS placement envelope when True.")
        ] = True,
        plate_coordinates: Annotated[
            bool,
            Field(description="True if coordinates are exact plate positions (cutter keep-out)."),
        ] = False,
        part_tag: Annotated[
            str | None,
            Field(
                description=(
                    "Optional sub-plate/part tag (e.g. 'plate_a') to scope CircuitBreaker "
                    "milestone as geometry_qa:<part_tag>."
                )
            ),
        ] = None,
    ) -> types.CallToolResult:
        return handle_run_geometry_qa(
            server,
            project_id=project_id,
            iteration=iteration,
            material=material,
            part_materials=part_materials,
            ams_mode=ams_mode,
            plate_coordinates=plate_coordinates,
            part_tag=part_tag,
        )

    @server.tool(
        name="run_slicer_qa",
        title="Run Tier 2 Slicer QA",
        description="Run headless Bambu Studio CLI slicing (or return honest slicer_unavailable).",
    )
    def tool_run_slicer_qa(
        project_id: Annotated[str, Field(description="Project directory ID (YYYY-MM-DD-slug).")],
        iteration: Annotated[
            str | None, Field(description="Iteration tag vNNN (defaults to active_version).")
        ] = None,
        timeout_s: Annotated[
            int, Field(description="Slicer timeout in seconds (clamped 10..600).")
        ] = 180,
        print_sequence: Annotated[
            PrintSequenceLiteral,
            Field(description="Slicer print sequence: 'by layer' (default) or 'by object'."),
        ] = "by layer",
        arrange: Annotated[
            bool,
            Field(
                description="Allow Bambu Studio CLI auto-arrange before slicing (default False)."
            ),
        ] = False,
    ) -> types.CallToolResult:
        return handle_run_slicer_qa(
            server,
            project_id=project_id,
            iteration=iteration,
            timeout_s=timeout_s,
            print_sequence=print_sequence,
            arrange=arrange,
        )

    @server.tool(
        name="generate_render_pack",
        title="Generate Diagnostic Render Pack",
        description=(
            "Render 4 diagnostic PNG sheets (iso, ortho+dims, sections, printability) plus "
            "optional sheet5_targeted_slices.png when extra_slices is provided. Set "
            "slices_only=True with extra_slices to incrementally update only sheet5 (<1 s). "
            "Pass view_asset='assembly' or 'plates/<name>' to render sub-assets."
        ),
    )
    def tool_generate_render_pack(
        project_id: Annotated[str, Field(description="Project directory ID (YYYY-MM-DD-slug).")],
        iteration: Annotated[
            str | None, Field(description="Iteration tag vNNN (defaults to active_version).")
        ] = None,
        backend: Annotated[
            RenderBackendLiteral,
            Field(
                description=(
                    "Render backend: 'auto' (WebGL+fallback), 'playwright', or "
                    "'python' (fast software rasterizer)."
                )
            ),
        ] = "auto",
        extra_slices: Annotated[
            list[ExtraSliceSpec] | None,
            Field(
                description=(
                    "Optional targeted cross-sections rendered into sheet5_targeted_slices.png "
                    "(e.g. to resolve OCCLUDED critic checks)."
                )
            ),
        ] = None,
        slices_only: Annotated[
            bool,
            Field(
                description=(
                    "When True (requires extra_slices), skip Playwright and sheets 1-4 and "
                    "incrementally render only sheet5_targeted_slices.png."
                )
            ),
        ] = False,
        view_asset: Annotated[
            str | None,
            Field(
                description=(
                    "Optional secondary asset inside the iteration to render into an isolated "
                    "subdir: e.g. 'assembly' or 'plates/<name>'."
                )
            ),
        ] = None,
    ) -> types.CallToolResult:
        return handle_generate_render_pack(
            server,
            project_id=project_id,
            iteration=iteration,
            backend=backend,
            extra_slices=extra_slices,
            slices_only=slices_only,
            view_asset=view_asset,
        )

    @server.tool(
        name="get_iteration_evidence",
        title="Get Iteration Evidence Hashes (Read-Only)",
        description=(
            "Compute live on-disk SHA-256 digests (model, qa-geometry, qa-slice, plate, and "
            "render PNGs) plus project-relative artifact paths for fail-closed log_critic_review. "
            "Compact EVIDENCE_JSON is embedded directly in TextContent."
        ),
    )
    def tool_get_iteration_evidence(
        project_id: Annotated[str, Field(description="Project directory ID (YYYY-MM-DD-slug).")],
        iteration: Annotated[
            str | None, Field(description="Iteration tag vNNN (defaults to active_version).")
        ] = None,
    ) -> types.CallToolResult:
        return handle_get_iteration_evidence(
            server,
            project_id=project_id,
            iteration=iteration,
        )

    @server.tool(
        name="log_critic_review",
        title="Log Critic Review (Fail-Closed)",
        description=(
            "Persist a Tier 3 CriticReviewRecord via fail-closed SHA-256 proof verification "
            "(obtain exact live digests from get_iteration_evidence) with CircuitBreaker tracking. "
            "Accepts evidence and vqa_checks as structured dict/list OR JSON-encoded strings; "
            "evidence may be omitted on FAIL/CONCERNS (PASS stays 100% fail-closed)."
        ),
    )
    def tool_log_critic_review(
        project_id: Annotated[str, Field(description="Project directory ID (YYYY-MM-DD-slug).")],
        iteration: Annotated[str, Field(description="Iteration tag vNNN being reviewed.")],
        verdict: Annotated[
            CriticVerdictLiteral,
            Field(description="Tier 3 critic verdict: 'PASS', 'CONCERNS', or 'FAIL'."),
        ],
        summary: Annotated[str, Field(description="Concise critic verdict summary.")],
        evidence: Annotated[
            ReviewEvidenceInput | dict[str, Any] | str | None,
            Field(
                description=(
                    "Live SHA-256 artifact proofs from get_iteration_evidence "
                    "(dict, ReviewEvidenceInput, or JSON string; optional on FAIL/CONCERNS, "
                    "strictly required & verified against disk on PASS)."
                )
            ),
        ] = None,
        blind_read_description: Annotated[
            str,
            Field(
                description=(
                    "Cold Blind Functional Read describing the part from pixels alone "
                    "(required for PASS)."
                )
            ),
        ] = "",
        vqa_checks: Annotated[
            list[VqaCheckItem | dict[str, Any] | str] | str | None,
            Field(
                description=(
                    "Falsifiable CADCodeVerify VQA items as list or JSON-encoded string "
                    "(question, expected, observed, status='PASS'|'FAIL'|'OCCLUDED', "
                    "optional evidence_sheet)."
                )
            ),
        ] = None,
        defect_classes: Annotated[
            list[str] | str | None,
            Field(description="Canonical defect tags observed (list or JSON string)."),
        ] = None,
        slicer_unavailable_acknowledged: Annotated[
            bool,
            Field(
                description=(
                    "Must be True on PASS only when Bambu Studio CLI is absent and "
                    "qa-slice.json is absent or status='slicer_unavailable'."
                )
            ),
        ] = False,
        recommended_actions: Annotated[
            list[str] | str | None,
            Field(description="Actionable follow-ups when not PASS (list or JSON string)."),
        ] = None,
        part_tag: Annotated[
            str | None,
            Field(
                description=(
                    "Optional sub-plate/part tag (e.g. 'plate_a') to scope CircuitBreaker "
                    "milestone as critic_review:<part_tag>."
                )
            ),
        ] = None,
    ) -> types.CallToolResult:
        return handle_log_critic_review(
            server,
            project_id=project_id,
            iteration=iteration,
            verdict=verdict,
            summary=summary,
            evidence=evidence,
            blind_read_description=blind_read_description,
            vqa_checks=vqa_checks,
            defect_classes=defect_classes,
            slicer_unavailable_acknowledged=slicer_unavailable_acknowledged,
            recommended_actions=recommended_actions,
            part_tag=part_tag,
        )


__all__ = [
    "CIRCUIT_BREAKER_FILENAME",
    "CriticVerdictLiteral",
    "ExtraSliceSpec",
    "MaterialLiteral",
    "PrintSequenceLiteral",
    "RenderBackendLiteral",
    "RenderOnPassLiteral",
    "ReviewEvidenceInput",
    "handle_build_cad_iteration",
    "handle_generate_render_pack",
    "handle_get_iteration_evidence",
    "handle_log_critic_review",
    "handle_run_geometry_qa",
    "handle_run_slicer_qa",
    "register_cad_qa_tools",
]
