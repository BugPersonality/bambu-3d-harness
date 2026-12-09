"""CAD iteration build, Tier 1/2 QA, Render Pack, and Tier 3 critic review MCP handlers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, cast

from mcp import types
from pydantic import ValidationError

from harness.asset_server import AssetSecurityError
from harness.cad_lib.profiles import load_calibration_profile
from harness.cad_sandbox import (
    resolve_cad_source_input,
    run_cad_subprocess,
    validate_cad_script_ast,
)
from harness.config import IterationFiles, get_p2s_template_path
from harness.contracts import CriticReviewRecord, LedgerEntry, ProjectPhase
from harness.guards.lock_guard import LockViolationError, assert_path_unlocked
from harness.guards.review_guard import ReviewGuardError, log_review
from harness.io_atomic import atomic_write_text, sha256_file
from harness.mcp.runtime import (
    HarnessFastMCP,
    error_result,
    resolve_active_or_explicit_iteration,
    tool_result,
    update_iteration_ref,
)
from harness.project import ProjectError, append_ledger, get_iteration_dir, next_iteration
from harness.render.render_pack import generate_render_pack as run_render_pack
from harness.studio_state import resolve_strict_project_dir
from harness.validators.geometry_qa import run_geometry_qa as run_tier1_geometry_qa
from harness.validators.slicer_qa import run_slicer_qa as run_tier2_slicer_qa

_CAD_OUTPUT_NAMES: tuple[str, ...] = (
    IterationFiles.MODEL_PY,
    IterationFiles.MODEL_STEP,
    IterationFiles.MODEL_STL,
    IterationFiles.MODEL_3MF,
    IterationFiles.PREVIEW_GLB,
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
) -> types.CallToolResult:
    """Validate, sandbox-execute, and export a CAD iteration."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    # Step 1: Validate all script/preset inputs & AST strictly BEFORE next_iteration()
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
            assert_path_unlocked(iter_dir, project_dir=proj_dir)
            for fname in _CAD_OUTPUT_NAMES:
                assert_path_unlocked(iter_dir / fname, project_dir=proj_dir)
            if not iter_dir.is_dir():
                return error_result(
                    f"Iteration {ver!r} does not exist; omit iteration to allocate next vNNN.",
                    error_code="iteration_not_found",
                )

        model_py = iter_dir / IterationFiles.MODEL_PY
        assert_path_unlocked(iter_dir, project_dir=proj_dir)
        for fname in _CAD_OUTPUT_NAMES:
            assert_path_unlocked(iter_dir / fname, project_dir=proj_dir)

        if resolved_source_code is not None:
            atomic_write_text(model_py, resolved_source_code)
        elif not model_py.is_file():
            return error_result(
                "Provide script_code, script_path, preset='p2s_calibration_coupon', "
                "or an existing iterations/vNNN/model.py.",
                error_code="missing_cad_script",
            )
        else:
            existing_err = validate_cad_script_ast(model_py.read_text(encoding="utf-8"))
            if existing_err is not None:
                return error_result(existing_err, error_code="cad_script_forbidden")
    except (LockViolationError, ProjectError, OSError) as exc:
        return error_result(str(exc), error_code="cad_prepare_failed")

    clamped_timeout = max(5, min(int(timeout_s), 300))
    run_res = run_cad_subprocess(
        repo_root=server.repo_root,
        proj_dir=proj_dir,
        iter_dir=iter_dir,
        model_py=model_py,
        material=material,
        part_materials=part_materials,
        part_slots=part_slots,
        timeout_s=clamped_timeout,
    )
    if run_res.timed_out:
        return error_result(
            f"CAD build timed out after {clamped_timeout} s in {ver}.",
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
            f"CAD build failed (exit={run_res.returncode}) in {ver}: {err_tail}",
            error_code="cad_build_failed",
            details={"iteration": ver, "returncode": run_res.returncode, "stderr_tail": err_tail},
        )

    runner_meta = run_res.runner_meta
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
    update_iteration_ref(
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
    return tool_result(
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
        return error_result(f"Geometry QA error: {exc}", error_code="geometry_qa_error")

    rel_updates: dict[str, Any] = {"model_path": str(model_file.relative_to(proj_dir))}
    if step_file is not None:
        rel_updates["step_path"] = str(step_file.relative_to(proj_dir))
    if report.footprint_image_path:
        fp = Path(report.footprint_image_path).resolve()
        if fp.is_relative_to(proj_dir.resolve()):
            rel_updates["footprint_image_path"] = str(fp.relative_to(proj_dir.resolve()))
    portable_report = report.model_copy(update=rel_updates)

    atomic_write_text(qa_path, portable_report.model_dump_json(indent=2) + "\n")
    qa_sha = sha256_file(qa_path)
    update_iteration_ref(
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
            status=(
                "ok"
                if portable_report.status == "pass"
                else ("warn" if portable_report.status == "warn" else "fail")
            ),
            artifact_sha256=qa_sha,
            summary=f"Tier 1 Geometry QA {portable_report.status.upper()} on {ver}",
            details={"findings_count": len(portable_report.findings)},
        ),
    )
    payload = portable_report.model_dump(mode="json")
    payload["qa_geometry_sha256"] = qa_sha
    return tool_result(
        f"Tier 1 Geometry QA on {proj_dir.name}/{ver}: {portable_report.status.upper()} "
        f"(ok={portable_report.ok}, findings={len(portable_report.findings)}).",
        payload,
    )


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

    atomic_write_text(slice_qa_path, report.model_dump_json(indent=2) + "\n")
    slice_sha = sha256_file(slice_qa_path)
    update_iteration_ref(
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
    return tool_result(
        f"Tier 2 Slicer QA on {proj_dir.name}/{ver}: {report.status.upper()} — {report.message}",
        payload,
    )


def handle_generate_render_pack(
    server: HarnessFastMCP,
    project_id: str,
    iteration: str | None = None,
    backend: str = "auto",
) -> types.CallToolResult:
    """Render 4 diagnostic PNG sheets (iso, ortho+dims, sections, printability)."""
    if backend not in {"auto", "playwright", "python"}:
        return error_result(
            f"Invalid render backend {backend!r}; expected 'auto', 'playwright', or 'python'.",
            error_code="invalid_backend",
        )
    typed_backend = cast(Literal["auto", "playwright", "python"], backend)
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
        ver = resolve_active_or_explicit_iteration(proj_dir, iteration)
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
            summary=f"Generated {len(manifest.sheets)} diagnostic sheets for {ver}",
            details={
                "renderer": manifest.sheets[0].renderer if manifest.sheets else "unknown",
                "sheets": list(render_hashes.keys()),
            },
        ),
    )
    payload = manifest.model_dump(mode="json")
    payload["render_sha256"] = render_hashes
    return tool_result(
        f"Generated {len(manifest.sheets)} diagnostic render sheets for {proj_dir.name}/{ver}.",
        payload,
    )


def handle_log_critic_review(
    server: HarnessFastMCP,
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
    """Persist a Tier 3 ``CriticReviewRecord`` via fail-closed SHA-256 proof verification."""
    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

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
                "recommended_actions": list(recommended_actions) if recommended_actions else [],
            }
        )
        saved = log_review(proj_dir, record, actor="critic-reviewer")
    except ReviewGuardError as exc:
        return error_result(
            str(exc),
            error_code="review_blocked",
            details={"reasons": exc.reasons},
        )
    except (LockViolationError, ValidationError, ProjectError, ValueError) as exc:
        return error_result(str(exc), error_code="review_invalid")

    return tool_result(
        f"Logged Tier 3 critic review ({saved.verdict.value}) "
        f"for {proj_dir.name}/{saved.iteration}.",
        {"ok": True, "project_id": proj_dir.name, "review": saved.model_dump(mode="json")},
    )


def register_cad_qa_tools(server: HarnessFastMCP) -> None:
    """Register CAD build, Tier 1/2 QA, Render Pack, and Tier 3 critic review tools."""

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
        project_id: str,
        iteration: str | None = None,
        timeout_s: int = 180,
    ) -> types.CallToolResult:
        return handle_run_slicer_qa(
            server,
            project_id=project_id,
            iteration=iteration,
            timeout_s=timeout_s,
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
        return handle_generate_render_pack(
            server,
            project_id=project_id,
            iteration=iteration,
            backend=backend,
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
    "handle_build_cad_iteration",
    "handle_generate_render_pack",
    "handle_log_critic_review",
    "handle_run_geometry_qa",
    "handle_run_slicer_qa",
    "register_cad_qa_tools",
]
