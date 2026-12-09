"""CAD iteration build, Tier 1/2 QA, Render Pack, evidence hashes, and Tier 3 critic handlers."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Sequence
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
from harness.guards.circuit_breaker import CircuitBreaker, CircuitBreakerDecision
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
    resolve_active_or_explicit_iteration,
    tool_result,
)
from harness.project import (
    ProjectError,
    append_ledger,
    get_iteration_dir,
    load_project_state,
    next_iteration,
    update_project_state,
)
from harness.render.render_pack import RENDER_MANIFEST_FILENAME, RENDER_SHEET_NAMES
from harness.render.render_pack import generate_render_pack as run_render_pack
from harness.studio_state import resolve_strict_project_dir
from harness.validators.geometry_qa import run_geometry_qa as run_tier1_geometry_qa
from harness.validators.slicer_qa import detect_bambu_studio_cli
from harness.validators.slicer_qa import run_slicer_qa as run_tier2_slicer_qa

MaterialLiteral = Literal["pla_basic", "petg_cf", "pla_plus", "tpu"]
RenderBackendLiteral = Literal["auto", "playwright", "python"]
RenderOnPassLiteral = Literal["never", "python", "auto"]
CriticVerdictLiteral = Literal["PASS", "CONCERNS", "FAIL"]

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

        # Start a clean attempt window once the previous cycle already resolved with PASS.
        if breaker.history and breaker.history[-1].passed:
            breaker.reset()

        decision = breaker.record_attempt(
            params,
            defect_classes,
            metrics,
            iteration=iteration,
            error_signature=error_signature,
            passed=passed,
        )
        milestones[milestone] = breaker.to_dict()
        atomic_write_text(cb_path, json.dumps(envelope, indent=2) + "\n")

    if decision.tripped:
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

    return decision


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

    # Step 1: Validate all script/preset inputs & AST strictly BEFORE touching disk or state.json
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
                        "or an existing iterations/vNNN/model.py.",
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
            "or an existing iterations/vNNN/model.py.",
            error_code="missing_cad_script",
        )

    # Step 3: Stage execution in an isolated temporary directory so failures never corrupt iter_dir
    clamped_timeout = max(5, min(int(timeout_s), 300))
    staged_files: dict[str, bytes] = {}
    runner_meta: dict[str, Any] = {}
    label_ver = ver or "new iteration"

    with tempfile.TemporaryDirectory(prefix="harness_cad_stage_") as stage_raw:
        stage_dir = Path(stage_raw).resolve()
        stage_model_py = stage_dir / IterationFiles.MODEL_PY
        atomic_write_text(stage_model_py, effective_source_code)
        if target_iter_dir is not None:
            _link_readonly_iter_inputs(target_iter_dir, stage_dir)

        run_res = run_cad_subprocess(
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
            return error_result(
                f"CAD build timed out after {clamped_timeout} s in {label_ver}.",
                error_code="cad_timeout",
            )
        if run_res.exec_error is not None:
            return error_result(
                f"Failed to execute CAD subprocess: {run_res.exec_error}",
                error_code="cad_exec_error",
            )
        if not run_res.ok:
            err_tail = (run_res.stderr or run_res.stdout or "").strip()[-800:]
            return error_result(
                f"CAD build failed (exit={run_res.returncode}) in {label_ver}: {err_tail}",
                error_code="cad_build_failed",
                details={
                    "iteration": ver or None,
                    "returncode": run_res.returncode,
                    "stderr_tail": err_tail,
                },
            )

        runner_meta = run_res.runner_meta
        staged_files = _collect_staged_cad_outputs(stage_dir, effective_source_code)

    # Step 4: Allocate fresh iteration (only after exit 0) and atomically commit staged outputs
    allocated_fresh = False
    try:
        if target_iter_dir is None:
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
                    parameters=parameters,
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
            details={
                "material": material,
                "rebuild": is_rebuild,
                "artifacts": sorted(artifacts.keys()),
                "bbox_mm": runner_meta.get("bbox_mm"),
            },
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
    response_text = (
        f"{'Rebuilt' if is_rebuild else 'Built'} CAD iteration {ver} in {proj_dir.name} "
        f"({len(artifacts)} artifacts exported)."
    )

    if run_qa:
        qa_geom_res = handle_run_geometry_qa(
            server,
            project_id=proj_dir.name,
            iteration=ver,
            material=material,
            part_materials=part_materials,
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

    return tool_result(response_text, response_payload)


def handle_run_geometry_qa(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str | None = None,
    material: str | None = None,
    part_materials: list[str] | None = None,
    ams_mode: bool = True,
    plate_coordinates: bool = False,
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
        milestone="geometry_qa",
        iteration=ver,
        params=_load_iteration_params_for_breaker(iter_dir, fallback_material=resolved_mat),
        defect_classes=fail_codes,
        metrics=cb_metrics,
        passed=portable_report.ok,
    )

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
                "circuit_breaker_tripped": cb_decision.tripped,
            },
        ),
    )
    payload = portable_report.model_dump(mode="json")
    payload["qa_geometry_sha256"] = qa_sha
    payload["circuit_breaker"] = cb_decision.model_dump(mode="json")
    text = (
        f"Tier 1 Geometry QA on {proj_dir.name}/{ver}: {portable_report.status.upper()} "
        f"(ok={portable_report.ok}, findings={len(portable_report.findings)})."
    )
    if cb_decision.tripped:
        text += (
            f" [CIRCUIT BREAKER TRIPPED: {cb_decision.reason} on attempt "
            f"#{cb_decision.attempt_number}; escalate with A/B options.]"
        )
    return tool_result(text, payload)


def handle_run_slicer_qa(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str | None = None,
    timeout_s: int = 180,
) -> types.CallToolResult:
    """Run headless Bambu Studio CLI slicing (or return honest ``slicer_unavailable``)."""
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
            report = run_tier2_slicer_qa(
                model_file,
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
            details={"plate_sha256": report.plate_sha256},
        ),
    )
    payload = report.model_dump(mode="json")
    payload["qa_slice_sha256"] = slice_sha
    return tool_result(
        f"Tier 2 Slicer QA on {proj_dir.name}/{ver}: {report.status.upper()} — {report.message}",
        payload,
    )


def handle_generate_render_pack(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str | None = None,
    backend: str = "auto",
    extra_slices: Sequence[ExtraSliceSpec | dict[str, Any]] | None = None,
    slices_only: bool = False,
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
        manifest = run_render_pack(proj_dir, ver, **rp_kwargs)
    except Exception as exc:
        return error_result(str(exc), error_code="render_pack_failed")

    render_hashes = {s.name: s.sha256 for s in manifest.sheets}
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
            ),
            details={
                "renderer": manifest.sheets[0].renderer if manifest.sheets else "unknown",
                "sheets": list(render_hashes.keys()),
                "extra_slice_count": len(normalized_slices),
                "slices_only": bool(slices_only),
            },
        ),
    )
    payload = manifest.model_dump(mode="json")
    payload["render_sha256"] = render_hashes
    payload["slices_only"] = bool(slices_only)
    return tool_result(
        (
            f"Updated sheet5_targeted_slices.png for {proj_dir.name}/{ver} "
            f"(slices_only=True, {len(manifest.sheets)} sheets in manifest)."
            if slices_only
            else f"Generated {len(manifest.sheets)} diagnostic render sheets "
            f"for {proj_dir.name}/{ver}."
        ),
        payload,
    )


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
    text = (
        f"Live evidence for {proj_dir.name}/{ver}: "
        f"model={'present' if model_sha else 'missing'}, "
        f"qa_geometry={'ok' if geom_ok else ('present' if qa_geom_sha else 'missing')}, "
        f"qa_slice={slicer_status}, renders={len(render_sha256)} PNG(s) "
        f"(missing_required={len(missing_required_renders)})."
    )
    return tool_result(text, payload)


def handle_log_critic_review(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str,
    verdict: str,
    summary: str,
    evidence: ReviewEvidenceInput | dict[str, Any],
    blind_read_description: str = "",
    vqa_checks: Sequence[VqaCheckItem | dict[str, Any]] | None = None,
    defect_classes: list[str] | None = None,
    slicer_unavailable_acknowledged: bool = False,
    recommended_actions: list[str] | None = None,
) -> types.CallToolResult:
    """Persist a Tier 3 ``CriticReviewRecord`` via fail-closed SHA-256 proof verification."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    evidence_payload = (
        evidence.model_dump() if isinstance(evidence, BaseModel) else dict(evidence)
    )
    vqa_payload = (
        [c.model_dump() if isinstance(c, BaseModel) else c for c in vqa_checks]
        if vqa_checks
        else []
    )

    try:
        record = CriticReviewRecord.model_validate(
            {
                "iteration": iteration,
                "verdict": verdict,
                "summary": summary,
                "blind_read_description": blind_read_description,
                "vqa_checks": vqa_payload,
                "defect_classes": list(defect_classes) if defect_classes else [],
                "evidence": evidence_payload,
                "slicer_unavailable_acknowledged": slicer_unavailable_acknowledged,
                "recommended_actions": list(recommended_actions) if recommended_actions else [],
            }
        )
        saved = log_review(
            proj_dir,
            record,
            actor="critic-reviewer",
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
        milestone="critic_review",
        iteration=saved.iteration,
        params=_load_iteration_params_for_breaker(iter_dir),
        defect_classes=cb_defects,
        metrics=cb_metrics,
        passed=cb_passed,
    )

    text = (
        f"Logged Tier 3 critic review ({saved.verdict.value}) "
        f"for {proj_dir.name}/{saved.iteration}."
    )
    if cb_decision.tripped:
        text += (
            f" [CIRCUIT BREAKER TRIPPED: {cb_decision.reason} on attempt "
            f"#{cb_decision.attempt_number}; escalate with A/B options.]"
        )
    return tool_result(
        text,
        {
            "ok": True,
            "project_id": proj_dir.name,
            "review": saved.model_dump(mode="json"),
            "circuit_breaker": cb_decision.model_dump(mode="json"),
        },
    )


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
            Field(description="Optional 1-based AMS slot indices (1..4) per body."),
        ] = None,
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
            iteration=iteration,
            material=material,
            part_materials=part_materials,
            part_slots=part_slots,
            summary=summary,
            parameters=parameters,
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
    ) -> types.CallToolResult:
        return handle_run_geometry_qa(
            server,
            project_id=project_id,
            iteration=iteration,
            material=material,
            part_materials=part_materials,
            ams_mode=ams_mode,
            plate_coordinates=plate_coordinates,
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
    ) -> types.CallToolResult:
        return handle_run_slicer_qa(
            server,
            project_id=project_id,
            iteration=iteration,
            timeout_s=timeout_s,
        )

    @server.tool(
        name="generate_render_pack",
        title="Generate Diagnostic Render Pack",
        description=(
            "Render 4 diagnostic PNG sheets (iso, ortho+dims, sections, printability) plus "
            "optional sheet5_targeted_slices.png when extra_slices is provided. Set "
            "slices_only=True with extra_slices to incrementally update only sheet5 (<1 s)."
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
    ) -> types.CallToolResult:
        return handle_generate_render_pack(
            server,
            project_id=project_id,
            iteration=iteration,
            backend=backend,
            extra_slices=extra_slices,
            slices_only=slices_only,
        )

    @server.tool(
        name="get_iteration_evidence",
        title="Get Iteration Evidence Hashes (Read-Only)",
        description=(
            "Compute live on-disk SHA-256 digests (model, qa-geometry, qa-slice, plate, and "
            "render PNGs) plus project-relative artifact paths for fail-closed log_critic_review."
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
            "(obtain exact live digests from get_iteration_evidence) with CircuitBreaker tracking."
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
            ReviewEvidenceInput,
            Field(
                description=(
                    "Live SHA-256 artifact proofs from get_iteration_evidence "
                    "(model_sha256, qa_geometry_sha256, qa_slice_sha256, plate_sha256, "
                    "render_sha256)."
                )
            ),
        ],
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
            list[VqaCheckItem] | None,
            Field(
                description=(
                    "Falsifiable CADCodeVerify VQA items (question, expected, observed, "
                    "status='PASS'|'FAIL'|'OCCLUDED', optional evidence_sheet)."
                )
            ),
        ] = None,
        defect_classes: Annotated[
            list[str] | None, Field(description="Canonical defect tags observed (if any).")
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
            list[str] | None, Field(description="Actionable follow-ups when not PASS.")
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
        )


__all__ = [
    "CIRCUIT_BREAKER_FILENAME",
    "CriticVerdictLiteral",
    "ExtraSliceSpec",
    "MaterialLiteral",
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
