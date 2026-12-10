"""Topology optimization MCP tool handler (``run_topology_optimization``).

Strictly avoids eager imports of ``scipy``, ``pyamg``, ``mcubes``, ``PIL``,
``trimesh``, ``manifold3d``, ``OCP``, or ``build123d`` at module load.
Executes preview/solve jobs inside the bounded isolated subprocess
``python -B -m harness.topopt.worker``.
"""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from mcp import types
from pydantic import Field, ValidationError

from harness.asset_server import AssetSecurityError
from harness.cad_lib.profiles import load_calibration_profile
from harness.cad_sandbox import get_harness_package_src_dir, parse_runner_meta
from harness.config import IterationFiles, ProjectFiles
from harness.contracts import (
    IterationParams,
    LedgerEntry,
    MaterialId,
    ProjectPhase,
    ProjectState,
    utc_now,
)
from harness.guards.lock_guard import LockViolationError, assert_path_unlocked
from harness.io_atomic import atomic_write_bytes, atomic_write_text, flock_directory, sha256_file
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
from harness.studio_state import resolve_strict_project_dir
from harness.topopt.spec import (
    MAX_ACTIVE_VOXELS,
    BuildDirection,
    FixedRegion,
    LoadCase,
    TopOptDependencyError,
    TopOptReport,
    TopOptSpec,
    check_topopt_dependencies,
    compute_voxel_grid,
)

_TOPOPT_BASE_OUTPUTS: tuple[str, ...] = (
    "topopt_spec.json",
    "bc_preview.png",
    f"{IterationFiles.RENDERS_DIR}/bc_preview.png",
    "topopt_report.json",
)
_TOPOPT_SOLVE_OUTPUTS: tuple[str, ...] = (
    "density_field.npz",
    "topopt_organic.stl",
    "topopt_preview.png",
    f"{IterationFiles.RENDERS_DIR}/topopt_preview.png",
)
_TOPOPT_EXPORT_OUTPUTS: tuple[str, ...] = (
    IterationFiles.MODEL_STL,
    IterationFiles.MODEL_3MF,
    IterationFiles.PREVIEW_GLB,
    "non_design.step",
)
TOPOPT_SYNC_MAX_TIMEOUT_S: Final[int] = 155
TOPOPT_MAX_TIMEOUT_S: Final[int] = TOPOPT_SYNC_MAX_TIMEOUT_S
TOPOPT_DEFAULT_TIMEOUT_S: Final[int] = 145
_ORIG_SUBPROCESS_RUN: Final[Any] = subprocess.run


def _resolve_topopt_input_file(
    raw_path: str,
    *,
    proj_dir: Path,
    repo_root: Path,
    iter_dir: Path | None = None,
) -> Path:
    """Resolve an input mesh/STEP file safely within ``repo_root`` (fail-closed)."""
    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError("Input mesh/STEP path must not be empty")
    cand_in = Path(cleaned)
    root_resolved = repo_root.resolve()

    if cand_in.is_absolute():
        candidates = [cand_in]
    else:
        candidates = []
        if iter_dir is not None:
            candidates.append(iter_dir / cand_in)
        candidates.append(proj_dir / cand_in)
        candidates.append(root_resolved / cand_in)

    for cand in candidates:
        resolved = cand.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(
                f"TopOpt input path {raw_path!r} escapes repository root {root_resolved}"
            )
        if resolved.is_file():
            return resolved

    # Validate containment of the primary candidate before reporting missing file
    primary = candidates[0].resolve()
    if not primary.is_relative_to(root_resolved):
        raise ValueError(
            f"TopOpt input path {raw_path!r} escapes repository root {root_resolved}"
        )
    raise FileNotFoundError(f"TopOpt input mesh/STEP file not found: {raw_path!r}")


def _resolve_spec_mesh_regions(
    spec_payload: dict[str, Any],
    *,
    proj_dir: Path,
    repo_root: Path,
    iter_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve any relative ``MeshRegion.mesh_path`` values inside ``spec_payload`` safely."""
    resolved_payload = copy.deepcopy(spec_payload)
    for list_key in ("fixed_regions", "load_cases", "passive_solid", "passive_void"):
        entries = resolved_payload.get(list_key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            region = entry.get("region")
            if (
                isinstance(region, dict)
                and region.get("kind") == "mesh"
                and isinstance(region.get("mesh_path"), str)
            ):
                resolved_file = _resolve_topopt_input_file(
                    region["mesh_path"],
                    proj_dir=proj_dir,
                    repo_root=repo_root,
                    iter_dir=iter_dir,
                )
                region["mesh_path"] = str(resolved_file)
    return resolved_payload


def _rollback_fresh_iteration(proj_dir: Path, ver: str, iter_dir: Path) -> None:
    """Remove an unlocked freshly allocated iteration directory and state entry on failure."""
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


def _clamp_sync_timeout(timeout_s: int) -> tuple[int, float]:
    """Clamp sync MCP timeout safely below the 180 s client wall and compute soft solve budget."""
    clamped = max(10, min(int(timeout_s), TOPOPT_SYNC_MAX_TIMEOUT_S))
    wall_budget = float(max(15, clamped - 15)) if clamped >= 18 else float(max(5, clamped - 3))
    return clamped, wall_budget


def _run_topopt_worker_subprocess(
    *,
    repo_root: Path,
    spec_file: Path,
    out_dir: Path,
    mode: Literal["preview", "solve"],
    export_iteration_artifacts: bool,
    keep_in_mesh_paths: Sequence[Path] = (),
    keep_out_mesh_paths: Sequence[Path] = (),
    non_design_step_path: Path | None = None,
    timeout_s: int,
    max_wall_s: float | None = None,
    center_xy: bool = False,
) -> tuple[bool, int, str, str, bool, str | None, dict[str, Any]]:
    """Run ``python -B -m harness.topopt.worker`` in an OS-sandboxed subprocess."""
    clamped_timeout, default_wall_s = _clamp_sync_timeout(timeout_s)
    effective_wall_s = default_wall_s if max_wall_s is None else max(1.0, float(max_wall_s))

    # Preserve unit-test monkeypatch seam on `harness.mcp.tools_topopt.subprocess.run`
    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
        env = dict(os.environ)
        src_dir = get_harness_package_src_dir()
        pythonpath_parts = [str(src_dir)]
        existing_py = env.get("PYTHONPATH", "")
        if existing_py:
            pythonpath_parts.append(existing_py)
        env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HARNESS_REPO_ROOT"] = str(repo_root)

        cmd = [
            sys.executable,
            "-B",
            "-m",
            "harness.topopt.worker",
            "--spec",
            str(spec_file),
            "--out-dir",
            str(out_dir),
            "--mode",
            mode,
            "--repo-root",
            str(repo_root),
        ]
        if mode == "solve":
            cmd.extend(["--max-wall-s", f"{effective_wall_s:.1f}"])
        if export_iteration_artifacts:
            cmd.append("--export-iteration-artifacts")
        if center_xy:
            cmd.append("--center-xy")
        for mesh_path in keep_in_mesh_paths:
            cmd.extend(["--keep-in-mesh", str(mesh_path)])
        for mesh_path in keep_out_mesh_paths:
            cmd.extend(["--keep-out-mesh", str(mesh_path)])
        if non_design_step_path is not None:
            cmd.extend(["--non-design-step", str(non_design_step_path)])

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(out_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=clamped_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            return (False, -1, stdout, stderr, True, None, {})
        except OSError as exc:
            return (False, -1, "", "", False, str(exc), {})

        meta = parse_runner_meta(proc.stdout) if proc.returncode == 0 else {}
        return (proc.returncode == 0, proc.returncode, proc.stdout, proc.stderr, False, None, meta)

    from harness.topopt.worker import run_topopt_worker_subprocess

    res = run_topopt_worker_subprocess(
        repo_root=repo_root,
        spec_file=spec_file,
        out_dir=out_dir,
        mode=mode,
        export_iteration_artifacts=export_iteration_artifacts,
        keep_in_mesh_paths=keep_in_mesh_paths,
        keep_out_mesh_paths=keep_out_mesh_paths,
        non_design_step_path=non_design_step_path,
        timeout_s=clamped_timeout,
        max_wall_s=effective_wall_s,
        center_xy=center_xy,
    )
    return (
        res.ok,
        res.returncode,
        res.stdout,
        res.stderr,
        res.timed_out,
        res.exec_error,
        res.runner_meta,
    )


def handle_run_topology_optimization(
    server: HarnessFastMCP,
    project_id: str,
    spec: dict[str, Any],
    mode: Literal["preview", "solve"] = "preview",
    preview_approved: bool = False,
    iteration: str | None = None,
    material: str | None = None,
    summary: str = "",
    export_iteration_artifacts: bool = False,
    keep_in_meshes: list[str] | None = None,
    keep_out_meshes: list[str] | None = None,
    non_design_step_path: str | None = None,
    timeout_s: int = TOPOPT_DEFAULT_TIMEOUT_S,
    center_xy: bool = False,
) -> types.CallToolResult:
    """Validate spec, enforce Stage 1 preview gate & lock_guard, and run TopOpt in ``vNNN``."""
    if mode not in {"preview", "solve"}:
        return error_result(
            f"Invalid mode {mode!r}; expected 'preview' or 'solve'.",
            error_code="invalid_mode",
        )
    if mode == "solve" and not preview_approved:
        return error_result(
            "Stage 1 BC preview confirmation required before running mode='solve'. "
            "Run run_topology_optimization(..., mode='preview') first to generate bc_preview.png, "
            "open 3D Studio so the user visually confirms supports, loads, keep-in/keep-out "
            "regions, and build direction, then re-run with mode='solve' and "
            "preview_approved=True.",
            error_code="preview_approval_required",
            details={
                "required_stage": "preview",
                "required_flag": "preview_approved=True",
            },
        )
    if not isinstance(spec, dict):
        return error_result(
            "spec must be a JSON object matching TopOptSpec",
            error_code="invalid_topopt_spec",
        )

    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    existing_iter_dir: Path | None = None
    if iteration is not None and iteration.strip():
        try:
            cand_iter = get_iteration_dir(proj_dir, iteration.strip())
            if cand_iter.is_dir():
                existing_iter_dir = cand_iter
        except ProjectError:
            existing_iter_dir = None

    # Step 1: Resolve hybrid mesh/STEP paths & validate TopOptSpec strictly BEFORE allocation
    resolved_keep_in: list[Path] = []
    resolved_keep_out: list[Path] = []
    resolved_nd_step: Path | None = None
    try:
        spec_payload = _resolve_spec_mesh_regions(
            dict(spec),
            proj_dir=proj_dir,
            repo_root=server.repo_root,
            iter_dir=existing_iter_dir,
        )
        for p_str in keep_in_meshes or ():
            resolved_keep_in.append(
                _resolve_topopt_input_file(
                    p_str,
                    proj_dir=proj_dir,
                    repo_root=server.repo_root,
                    iter_dir=existing_iter_dir,
                )
            )
        for p_str in keep_out_meshes or ():
            resolved_keep_out.append(
                _resolve_topopt_input_file(
                    p_str,
                    proj_dir=proj_dir,
                    repo_root=server.repo_root,
                    iter_dir=existing_iter_dir,
                )
            )
        if non_design_step_path is not None and non_design_step_path.strip():
            resolved_nd_step = _resolve_topopt_input_file(
                non_design_step_path,
                proj_dir=proj_dir,
                repo_root=server.repo_root,
                iter_dir=existing_iter_dir,
            )
    except FileNotFoundError as exc:
        return error_result(str(exc), error_code="topopt_input_not_found")
    except ValueError as exc:
        return error_result(str(exc), error_code="invalid_topopt_input_path")

    if material is not None and material.strip():
        spec_payload["material_id"] = material.strip()

    try:
        cal_profile = load_calibration_profile(repo_root=server.repo_root)
        parsed_spec = TopOptSpec.model_validate(spec_payload)
        _ = compute_voxel_grid(parsed_spec, profile=cal_profile)
    except (ValidationError, ValueError, KeyError) as exc:
        return error_result(str(exc), error_code="invalid_topopt_spec")

    if mode == "solve":
        try:
            check_topopt_dependencies(("pyamg", "mcubes"))
        except TopOptDependencyError as exc:
            return error_result(
                str(exc),
                error_code="topopt_dependency_missing",
                details={"missing": list(exc.missing), "install_hint": "uv sync --extra topopt"},
            )

    target_outputs: list[str] = list(_TOPOPT_BASE_OUTPUTS)
    if mode == "solve":
        target_outputs.extend(_TOPOPT_SOLVE_OUTPUTS)
        if export_iteration_artifacts:
            target_outputs.extend(_TOPOPT_EXPORT_OUTPUTS)
        elif resolved_nd_step is not None:
            target_outputs.append("non_design.step")

    # Step 2: Pre-check LOCKED status on existing iteration (stage-first when iteration is None!)
    target_iter_dir: Path | None = None
    ver = ""
    try:
        if iteration is not None:
            ver = iteration.strip()
            target_iter_dir = get_iteration_dir(proj_dir, ver)
            assert_path_unlocked(target_iter_dir, project_dir=proj_dir)
            for rel_name in target_outputs:
                assert_path_unlocked(target_iter_dir / rel_name, project_dir=proj_dir)
            if not target_iter_dir.is_dir():
                return error_result(
                    f"Iteration {ver!r} does not exist; omit iteration to allocate next vNNN.",
                    error_code="iteration_not_found",
                )
    except LockViolationError as exc:
        return error_result(str(exc), error_code="iteration_locked")
    except (ProjectError, OSError) as exc:
        return error_result(str(exc), error_code="topopt_prepare_failed")

    # Step 3: Execute isolated worker in temporary staging dir FIRST (zero orphaned ledger rows!)
    clamped_timeout, wall_budget_s = _clamp_sync_timeout(timeout_s)
    staged_files: dict[str, bytes] = {}
    parsed_report: TopOptReport | None = None
    ver_label = ver or "staged new iteration"

    with tempfile.TemporaryDirectory(prefix="harness_topopt_") as stage_raw:
        stage_dir = Path(stage_raw)
        in_spec_path = stage_dir / "_input_spec.json"
        atomic_write_text(in_spec_path, parsed_spec.model_dump_json(indent=2) + "\n")

        ok, rc, stdout, stderr, timed_out, exec_err, _meta = _run_topopt_worker_subprocess(
            repo_root=server.repo_root,
            spec_file=in_spec_path,
            out_dir=stage_dir,
            mode=mode,
            export_iteration_artifacts=export_iteration_artifacts,
            keep_in_mesh_paths=resolved_keep_in,
            keep_out_mesh_paths=resolved_keep_out,
            non_design_step_path=resolved_nd_step,
            timeout_s=clamped_timeout,
            max_wall_s=wall_budget_s,
            center_xy=center_xy,
        )

        if timed_out:
            return error_result(
                f"Topology optimization timed out after {clamped_timeout} s in {ver_label}.",
                error_code="topopt_timeout",
            )
        if exec_err is not None:
            return error_result(
                f"Failed to launch topology optimization worker: {exec_err}",
                error_code="topopt_exec_error",
            )
        if not ok:
            err_tail = (stderr or stdout or "").strip()[-800:]
            err_code = "topopt_dependency_missing" if rc == 2 else "topopt_worker_failed"
            return error_result(
                f"Topology optimization failed (exit={rc}) in {ver_label}: {err_tail}",
                error_code=err_code,
                details={"iteration": ver or None, "returncode": rc, "stderr_tail": err_tail},
            )

        report_stage = stage_dir / "topopt_report.json"
        if not report_stage.is_file():
            return error_result(
                "Topology optimization worker did not produce topopt_report.json",
                error_code="topopt_missing_report",
            )
        try:
            parsed_report = TopOptReport.model_validate_json(
                report_stage.read_text(encoding="utf-8")
            )
        except (ValidationError, ValueError, OSError) as exc:
            return error_result(
                f"Invalid topopt_report.json produced in {ver_label}: {exc}",
                error_code="topopt_invalid_report",
            )

        for rel_name in (*target_outputs, "topopt_report.json"):
            cand = stage_dir / rel_name
            if cand.is_file():
                staged_files[rel_name] = cand.read_bytes()

    assert parsed_report is not None

    # Step 4: Allocate fresh iteration ONLY after exit 0 + valid report, then commit atomically
    allocated_fresh = False
    try:
        if target_iter_dir is None:
            iter_dir = next_iteration(
                proj_dir,
                summary=summary or f"TopOpt {mode} ({parsed_spec.material_id.value})",
                material=parsed_spec.material_id,
                parameters={
                    "topopt_mode": mode,
                    "volume_fraction": parsed_spec.volume_fraction,
                    "overhang_filter": parsed_spec.overhang_filter,
                    "build_direction": parsed_spec.build_direction,
                    "voxel_size_mm": (
                        parsed_report.grid.auto_fitted_voxel_size_mm
                        or parsed_spec.voxel_size_mm
                    ),
                },
                repo_root=server.repo_root,
                actor="mcp",
            )
            ver = iter_dir.name
            allocated_fresh = True
        else:
            iter_dir = target_iter_dir
    except LockViolationError as exc:
        return error_result(str(exc), error_code="iteration_locked")
    except (ProjectError, OSError) as exc:
        return error_result(str(exc), error_code="topopt_prepare_failed")

    # Step 4: Atomic flock-serialized commit into unlocked iter_dir + state.json
    artifacts_rel: dict[str, str] = {}
    digests: dict[str, str] = {}
    report_sha = ""
    primary_model_sha: str | None = None

    def _persist_topopt(cur_state: ProjectState) -> ProjectState:
        nonlocal report_sha, primary_model_sha
        assert_path_unlocked(iter_dir, project_dir=proj_dir)
        target_ref = next((r for r in cur_state.iterations if r.version == ver), None)
        if target_ref is not None and target_ref.is_locked:
            raise ProjectError(f"Iteration {ver!r} is LOCKED; cannot write TopOpt artifacts.")
        for rel_name in staged_files:
            assert_path_unlocked(iter_dir / rel_name, project_dir=proj_dir)

        with flock_directory(iter_dir):
            for rel_name, payload in staged_files.items():
                dst = iter_dir / rel_name
                atomic_write_bytes(dst, payload)
                artifacts_rel[rel_name] = str(dst.relative_to(proj_dir))
                digests[rel_name] = sha256_file(dst)

        report_sha = digests.get("topopt_report.json", "")
        primary_model_sha = (
            digests.get(IterationFiles.MODEL_3MF)
            or digests.get(IterationFiles.MODEL_STL)
            or digests.get("topopt_organic.stl")
        )

        ref_updates: dict[str, Any] = {"material": parsed_spec.material_id.value}
        if primary_model_sha is not None:
            ref_updates["model_sha256"] = primary_model_sha

        new_iters = [
            ref.model_copy(update=ref_updates) if ref.version == ver else ref
            for ref in cur_state.iterations
        ]
        state_updates: dict[str, Any] = {"iterations": new_iters}
        if mode == "solve" and cur_state.phase in {ProjectPhase.INTAKE, ProjectPhase.CONCEPT}:
            state_updates["phase"] = ProjectPhase.MODEL
        return cur_state.model_copy(update=state_updates)

    try:
        update_project_state(proj_dir, _persist_topopt)
    except LockViolationError as exc:
        if allocated_fresh:
            _rollback_fresh_iteration(proj_dir, ver, iter_dir)
        return error_result(str(exc), error_code="iteration_locked")
    except (ProjectError, OSError) as exc:
        if allocated_fresh:
            _rollback_fresh_iteration(proj_dir, ver, iter_dir)
        return error_result(str(exc), error_code="topopt_persist_failed")

    # Step 5: Append immutable audit entry to ledger.jsonl
    ledger_event: Literal["topopt_previewed", "topopt_solved"] = (
        "topopt_previewed" if mode == "preview" else "topopt_solved"
    )
    ledger_details: dict[str, Any] = {
        "mode": mode,
        "material_id": parsed_report.material_id,
        "build_direction": parsed_report.build_direction,
        "overhang_filter": parsed_report.overhang_filter,
        "overhang_safe_deg": parsed_report.overhang_safe_deg,
        "grid": [parsed_report.grid.nx, parsed_report.grid.ny, parsed_report.grid.nz],
        "active_voxels": parsed_report.grid.active_voxels,
        "artifacts": sorted(artifacts_rel.keys()),
    }
    if parsed_report.metrics is not None:
        ledger_details["achieved_volume_fraction"] = parsed_report.metrics.achieved_volume_fraction
        ledger_details["compliance_ratio"] = parsed_report.metrics.compliance_ratio
        ledger_details["iterations_completed"] = parsed_report.metrics.iterations_completed
        ledger_details["elapsed_total_s"] = parsed_report.metrics.elapsed_total_s

    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type=ledger_event,
            project_id=proj_dir.name,
            actor="mcp",
            iteration=ver,
            status="ok",
            artifact_sha256=primary_model_sha or (report_sha if len(report_sha) == 64 else None),
            summary=(
                f"Topology optimization {mode} completed on {ver} "
                f"({parsed_report.material_id}, {parsed_report.grid.nx}x"
                f"{parsed_report.grid.ny}x{parsed_report.grid.nz})"
            ),
            details=ledger_details,
        ),
    )

    # Compact scalar response strictly below Antigravity's 1 MiB MCP payload cap
    response_payload: dict[str, Any] = {
        "ok": True,
        "project_id": proj_dir.name,
        "iteration": ver,
        "mode": mode,
        "material_id": parsed_report.material_id,
        "build_direction": parsed_report.build_direction,
        "overhang_filter": parsed_report.overhang_filter,
        "overhang_safe_deg": parsed_report.overhang_safe_deg,
        "grid": parsed_report.grid.model_dump(mode="json"),
        "primary_load_case_count": parsed_report.primary_load_case_count,
        "effective_load_case_count": parsed_report.effective_load_case_count,
        "rbm_rank": parsed_report.rbm_rank,
        "estimated_solve_s": parsed_report.estimated_solve_s,
        "metrics": (
            parsed_report.metrics.model_dump(mode="json")
            if parsed_report.metrics is not None
            else None
        ),
        "warnings": list(parsed_report.warnings),
        "artifacts": artifacts_rel,
        "sha256": digests,
    }

    g = parsed_report.grid
    non_void = g.active_non_void_voxels if g.active_non_void_voxels > 0 else g.active_voxels
    tot_vox = g.total_grid_voxels if g.total_grid_voxels > 0 else g.active_voxels
    void_pct = 100.0 * float(g.passive_void_voxels) / float(max(1, tot_vox))
    free_pct = g.free_design_fraction * 100.0
    solid_pct = g.passive_solid_fraction * 100.0

    key_paths = [
        artifacts_rel[k]
        for k in (
            "bc_preview.png",
            "topopt_preview.png",
            "topopt_organic.stl",
            "density_field.npz",
            IterationFiles.MODEL_3MF,
            IterationFiles.PREVIEW_GLB,
            "topopt_report.json",
        )
        if k in artifacts_rel
    ]
    warnings_block = (
        "\nWarnings:\n" + "\n".join(f"- {w}" for w in parsed_report.warnings)
        if parsed_report.warnings
        else ""
    )

    if mode == "preview":
        text = (
            f"Generated TopOpt BC preview for {proj_dir.name}/{ver}\n"
            f"Grid: {g.nx}x{g.ny}x{g.nz} ({non_void:,} active / {tot_vox:,} total, "
            f"{void_pct:.0f}% void) | Free space: {free_pct:.1f}% "
            f"(passive_solid: {solid_pct:.1f}%) | "
            f"Est. solve: ~{parsed_report.estimated_solve_s:.1f} s\n"
            f"Artifacts: {', '.join(key_paths)}"
            f"{warnings_block}\n"
            "Open 3D Studio to confirm supports and loads before running mode='solve' "
            "with preview_approved=True."
        )
    else:
        m = parsed_report.metrics
        if m is not None:
            status_tag = (
                "converged"
                if m.converged
                else ("wall-budget stop" if m.stopped_early_wall_budget else "max-iters")
            )
            oh_str = (
                f"{m.overhang_area_pct:.2f}% (max {m.max_overhang_deg:.1f} deg)"
                if m.overhang_area_pct is not None and m.max_overhang_deg is not None
                else "n/a"
            )
            comp_str = (
                f"{m.component_count} "
                f"(bc_connected={m.bc_connected}, dropped={m.dropped_island_count})"
                if m.component_count is not None
                else "n/a"
            )
            free_m_pct = (
                m.free_design_fraction * 100.0 if m.free_design_fraction is not None else free_pct
            )
            solid_m_pct = (
                m.passive_solid_fraction * 100.0
                if m.passive_solid_fraction is not None
                else solid_pct
            )
            fos_str = f", min_fos={m.min_fos:.2f}" if m.min_fos is not None else ""
            disp_str = (
                f", max_disp={m.max_displacement_mm:.4f}mm"
                if m.max_displacement_mm is not None
                else ""
            )
            metrics_line = (
                f"Metrics: vf={m.achieved_volume_fraction * 100:.1f}%, "
                f"compliance_ratio={m.compliance_ratio:.3f}, "
                f"iters={m.iterations_completed} ({status_tag}), "
                f"elapsed={m.elapsed_total_s:.1f}s, "
                f"active_dofs={m.active_fem_dofs:,}, "
                f"tris={m.triangle_count:,}, "
                f"watertight={m.is_watertight}, manifold={m.is_manifold}, "
                f"overhangs={oh_str}, components={comp_str}{fos_str}{disp_str}"
            )
        else:
            free_m_pct, solid_m_pct = free_pct, solid_pct
            metrics_line = "Metrics: n/a"
        text = (
            f"Solved 3D topology optimization on {proj_dir.name}/{ver} "
            f"({parsed_report.material_id})\n"
            f"Grid: {g.nx}x{g.ny}x{g.nz} ({non_void:,} active / {tot_vox:,} total, "
            f"{void_pct:.0f}% void) | Free space: {free_m_pct:.1f}% "
            f"(passive_solid: {solid_m_pct:.1f}%)\n"
            f"{metrics_line}\n"
            f"Artifacts ({len(artifacts_rel)}): {', '.join(key_paths)}"
            f"{warnings_block}"
        )

    return tool_result(text, response_payload)


# Direct callable alias matching MCP tool contract
tool_run_topology_optimization = handle_run_topology_optimization


_FEA_OUTPUTS: Final[tuple[str, ...]] = (
    "fea_report.json",
    "fea_heatmap.png",
    f"{IterationFiles.RENDERS_DIR}/fea_heatmap.png",
)


def _resolve_fea_model_file(
    *,
    explicit_path: str | None,
    proj_dir: Path,
    repo_root: Path,
    iter_dir: Path,
) -> Path:
    if explicit_path is not None and explicit_path.strip():
        return _resolve_topopt_input_file(
            explicit_path,
            proj_dir=proj_dir,
            repo_root=repo_root,
            iter_dir=iter_dir,
        )
    for cand_name in (
        IterationFiles.MODEL_3MF,
        IterationFiles.MODEL_STL,
        "topopt_organic.stl",
        IterationFiles.PREVIEW_GLB,
        IterationFiles.MODEL_STEP,
    ):
        cand = iter_dir / cand_name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No CAD/mesh model (.3mf, .stl, topopt_organic.stl, .glb, or .step) found in {iter_dir}"
    )


def _resolve_fea_material(iter_dir: Path, explicit_material: str | None) -> str:
    if explicit_material is not None and explicit_material.strip():
        return explicit_material.strip()
    params_path = iter_dir / IterationFiles.PARAMS_JSON
    if params_path.is_file():
        try:
            params = IterationParams.model_validate_json(params_path.read_text(encoding="utf-8"))
            return str(params.material)
        except (OSError, ValidationError, ValueError):
            pass
    return str(MaterialId.PLA_BASIC)


def handle_run_structural_fea(
    server: HarnessFastMCP,
    project_id: str,
    fixed_regions: list[dict[str, Any]],
    load_cases: list[dict[str, Any]],
    iteration: str | None = None,
    material: str | None = None,
    build_direction: BuildDirection = "+Z",
    voxel_size_mm: float = 2.0,
    max_voxels: int = MAX_ACTIVE_VOXELS,
    target_fos: float = 2.0,
    model_path: str | None = None,
    use_sandbox: bool = True,
    timeout_s: int = 60,
) -> types.CallToolResult:
    """Run a 1-step static orthotropic linear FEA sanity-check on an unlocked iteration mesh."""
    if not isinstance(fixed_regions, list) or not fixed_regions:
        return error_result(
            "fixed_regions must be a non-empty list of FixedRegion objects",
            error_code="invalid_fea_spec",
        )
    if not isinstance(load_cases, list) or not load_cases:
        return error_result(
            "load_cases must be a non-empty list of LoadCase objects",
            error_code="invalid_fea_spec",
        )

    try:
        proj_dir = resolve_strict_project_dir(server.repo_root, project_id)
    except (AssetSecurityError, FileNotFoundError) as exc:
        return error_result(str(exc), error_code="project_not_found")

    try:
        ver = resolve_active_or_explicit_iteration(proj_dir, iteration)
        iter_dir = get_iteration_dir(proj_dir, ver)
    except FileNotFoundError as exc:
        return error_result(str(exc), error_code="iteration_not_found")
    except ProjectError as exc:
        return error_result(str(exc), error_code="fea_prepare_failed")

    try:
        assert_path_unlocked(iter_dir, project_dir=proj_dir)
        for rel_name in _FEA_OUTPUTS:
            assert_path_unlocked(iter_dir / rel_name, project_dir=proj_dir)
    except LockViolationError as exc:
        return error_result(str(exc), error_code="iteration_locked")

    try:
        resolved_mesh = _resolve_fea_model_file(
            explicit_path=model_path,
            proj_dir=proj_dir,
            repo_root=server.repo_root,
            iter_dir=iter_dir,
        )
        resolved_regions = _resolve_spec_mesh_regions(
            {"fixed_regions": fixed_regions, "load_cases": load_cases},
            proj_dir=proj_dir,
            repo_root=server.repo_root,
            iter_dir=iter_dir,
        )
    except FileNotFoundError as exc:
        return error_result(str(exc), error_code="fea_model_not_found")
    except ValueError as exc:
        return error_result(str(exc), error_code="invalid_fea_input_path")

    resolved_material = _resolve_fea_material(iter_dir, material)

    # Validate FixedRegion & LoadCase before checking optional deps or launching worker
    try:
        parsed_fixed = [
            FixedRegion.model_validate(item) for item in resolved_regions["fixed_regions"]
        ]
        parsed_loads = [LoadCase.model_validate(item) for item in resolved_regions["load_cases"]]
        if voxel_size_mm <= 0.0:
            raise ValueError(f"voxel_size_mm must be > 0, got {voxel_size_mm}")
        if target_fos <= 0.0:
            raise ValueError(f"target_fos must be > 0, got {target_fos}")
        if max_voxels < 8 or max_voxels > MAX_ACTIVE_VOXELS:
            raise ValueError(f"max_voxels must be in [8, {MAX_ACTIVE_VOXELS}], got {max_voxels}")
    except (ValidationError, ValueError) as exc:
        return error_result(str(exc), error_code="invalid_fea_spec")

    try:
        check_topopt_dependencies(("pyamg",))
    except TopOptDependencyError as exc:
        return error_result(
            str(exc),
            error_code="topopt_dependency_missing",
            details={"missing": list(exc.missing), "install_hint": "uv sync --extra topopt"},
        )

    from harness.topopt.fea_check import (
        FEA_HEATMAP_PNG,
        FEA_REPORT_JSON,
        StructuralFeaReport,
        StructuralFeaSpec,
        run_fea_worker_subprocess,
        run_structural_fea,
    )

    try:
        fea_spec = StructuralFeaSpec.model_validate(
            {
                "material_id": resolved_material,
                "build_direction": build_direction,
                "voxel_size_mm": float(voxel_size_mm),
                "max_voxels": int(max_voxels),
                "target_fos": float(target_fos),
                "fixed_regions": parsed_fixed,
                "load_cases": parsed_loads,
            }
        )
    except (ValidationError, ValueError, KeyError) as exc:
        return error_result(str(exc), error_code="invalid_fea_spec")

    staged_files: dict[str, bytes] = {}
    parsed_report: StructuralFeaReport | None = None
    clamped_timeout = max(10, min(int(timeout_s), TOPOPT_SYNC_MAX_TIMEOUT_S))

    with tempfile.TemporaryDirectory(prefix="harness_fea_") as stage_raw:
        stage_dir = Path(stage_raw)
        if use_sandbox:
            spec_path = stage_dir / "_fea_spec.json"
            atomic_write_text(spec_path, fea_spec.model_dump_json(indent=2) + "\n")
            sub = run_fea_worker_subprocess(
                repo_root=server.repo_root,
                spec_file=spec_path,
                mesh_file=resolved_mesh,
                out_dir=stage_dir,
                timeout_s=clamped_timeout,
            )
            if sub.timed_out:
                return error_result(
                    f"Structural FEA timed out after {clamped_timeout} s on {ver}.",
                    error_code="fea_timeout",
                )
            if sub.exec_error is not None:
                return error_result(
                    f"Failed to launch structural FEA worker: {sub.exec_error}",
                    error_code="fea_exec_error",
                )
            if not sub.ok:
                err_tail = (sub.stderr or sub.stdout or "").strip()[-800:]
                err_code = "topopt_dependency_missing" if sub.returncode == 2 else "fea_failed"
                return error_result(
                    f"Structural FEA failed (exit={sub.returncode}) on {ver}: {err_tail}",
                    error_code=err_code,
                    details={
                        "iteration": ver,
                        "returncode": sub.returncode,
                        "stderr_tail": err_tail,
                    },
                )
            report_file = stage_dir / FEA_REPORT_JSON
            if not report_file.is_file():
                return error_result(
                    "Structural FEA worker did not produce fea_report.json",
                    error_code="fea_missing_report",
                )
            try:
                parsed_report = StructuralFeaReport.model_validate_json(
                    report_file.read_text(encoding="utf-8")
                )
            except (ValidationError, ValueError, OSError) as exc:
                return error_result(
                    f"Invalid fea_report.json produced on {ver}: {exc}",
                    error_code="fea_invalid_report",
                )
        else:
            try:
                cal_profile = load_calibration_profile(repo_root=server.repo_root)
                heatmap_stage = stage_dir / FEA_HEATMAP_PNG
                fea_res = run_structural_fea(
                    mesh_or_path=resolved_mesh,
                    fixed_regions=fea_spec.fixed_regions,
                    load_cases=fea_spec.load_cases,
                    material=fea_spec.material_id,
                    build_direction=fea_spec.build_direction,
                    voxel_size_mm=fea_spec.voxel_size_mm,
                    max_voxels=fea_spec.max_voxels,
                    target_fos=fea_spec.target_fos,
                    heatmap_path=heatmap_stage,
                    profile=cal_profile,
                )
                renders_stage = stage_dir / IterationFiles.RENDERS_DIR
                renders_stage.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(renders_stage / FEA_HEATMAP_PNG, heatmap_stage.read_bytes())
                parsed_report = fea_res.report.model_copy(update={"heatmap_path": FEA_HEATMAP_PNG})
                atomic_write_text(
                    stage_dir / FEA_REPORT_JSON,
                    parsed_report.model_dump_json(indent=2) + "\n",
                )
            except TopOptDependencyError as exc:
                return error_result(
                    str(exc),
                    error_code="topopt_dependency_missing",
                    details={
                        "missing": list(exc.missing),
                        "install_hint": "uv sync --extra topopt",
                    },
                )
            except Exception as exc:
                return error_result(
                    f"Structural FEA failed on {ver}: {exc}",
                    error_code="fea_failed",
                )

        for rel_name in _FEA_OUTPUTS:
            cand = stage_dir / rel_name
            if cand.is_file():
                staged_files[rel_name] = cand.read_bytes()

    assert parsed_report is not None

    artifacts_rel: dict[str, str] = {}
    digests: dict[str, str] = {}

    def _persist_fea(cur_state: ProjectState) -> ProjectState:
        assert_path_unlocked(iter_dir, project_dir=proj_dir)
        target_ref = next((r for r in cur_state.iterations if r.version == ver), None)
        if target_ref is not None and target_ref.is_locked:
            raise ProjectError(f"Iteration {ver!r} is LOCKED; cannot write FEA artifacts.")
        for rel_name in staged_files:
            assert_path_unlocked(iter_dir / rel_name, project_dir=proj_dir)
        with flock_directory(iter_dir):
            for rel_name, payload in staged_files.items():
                dst = iter_dir / rel_name
                atomic_write_bytes(dst, payload)
                artifacts_rel[rel_name] = str(dst.relative_to(proj_dir))
                digests[rel_name] = sha256_file(dst)
        return cur_state

    try:
        update_project_state(proj_dir, _persist_fea)
    except LockViolationError as exc:
        return error_result(str(exc), error_code="iteration_locked")
    except (ProjectError, OSError) as exc:
        return error_result(str(exc), error_code="fea_persist_failed")

    heatmap_rel = artifacts_rel.get(FEA_HEATMAP_PNG)
    report_sha = digests.get(FEA_REPORT_JSON, "")
    ledger_status: Literal["ok", "warn", "fail"] = (
        "ok"
        if parsed_report.verdict == "PASS"
        else ("warn" if parsed_report.verdict == "WARN" else "fail")
    )
    append_ledger(
        proj_dir,
        LedgerEntry(
            event_type="geometry_qa",
            project_id=proj_dir.name,
            actor="mcp",
            iteration=ver,
            status=ledger_status,
            artifact_sha256=report_sha if len(report_sha) == 64 else None,
            summary=(
                f"1-step orthotropic static FEA [{parsed_report.verdict}] on {ver}: "
                f"min_fos={parsed_report.min_fos:.2f}, "
                f"max_sigma_z={parsed_report.max_sigma_z_mpa:.2f} MPa, "
                f"max_disp={parsed_report.max_displacement_mm:.4f} mm"
            ),
            details={
                "kind": "structural_fea",
                "verdict": parsed_report.verdict,
                "material_id": parsed_report.material_id,
                "build_direction": parsed_report.build_direction,
                "min_fos": parsed_report.min_fos,
                "max_sigma_z_mpa": parsed_report.max_sigma_z_mpa,
                "max_sigma_xy_mpa": parsed_report.max_sigma_xy_mpa,
                "max_von_mises_mpa": parsed_report.max_von_mises_mpa,
                "max_displacement_mm": parsed_report.max_displacement_mm,
                "governing_failure_mode": parsed_report.governing_failure_mode,
                "hotspot_cad_mm": list(parsed_report.hotspot_cad_mm),
                "artifacts": sorted(artifacts_rel.keys()),
            },
        ),
    )

    response_payload: dict[str, Any] = {
        "ok": True,
        "project_id": proj_dir.name,
        "iteration": ver,
        "model_path": str(resolved_mesh.relative_to(proj_dir))
        if resolved_mesh.is_relative_to(proj_dir)
        else resolved_mesh.name,
        "material_id": parsed_report.material_id,
        "build_direction": parsed_report.build_direction,
        "target_fos": parsed_report.target_fos,
        "verdict": parsed_report.verdict,
        "min_fos": parsed_report.min_fos,
        "max_displacement_mm": parsed_report.max_displacement_mm,
        "max_sigma_z_mpa": parsed_report.max_sigma_z_mpa,
        "max_sigma_xy_mpa": parsed_report.max_sigma_xy_mpa,
        "max_tau_xz_mpa": parsed_report.max_tau_xz_mpa,
        "max_von_mises_mpa": parsed_report.max_von_mises_mpa,
        "governing_failure_mode": parsed_report.governing_failure_mode,
        "governing_load_case": parsed_report.governing_load_case,
        "hotspot_cad_mm": list(parsed_report.hotspot_cad_mm),
        "allowables_mpa": dict(parsed_report.allowables_mpa),
        "grid": parsed_report.grid.model_dump(mode="json"),
        "active_voxels": parsed_report.active_voxels,
        "active_dofs": parsed_report.active_dofs,
        "fixed_dofs": parsed_report.fixed_dofs,
        "load_case_results": [
            lc.model_dump(mode="json") for lc in parsed_report.load_case_results
        ],
        "elapsed_solve_s": parsed_report.elapsed_solve_s,
        "elapsed_total_s": parsed_report.elapsed_total_s,
        "heatmap_path": heatmap_rel,
        "warnings": list(parsed_report.warnings),
        "artifacts": artifacts_rel,
        "sha256": digests,
        "sandboxed": bool(use_sandbox),
    }

    allow_z = parsed_report.allowables_mpa.get("sigma_z_allow_mpa", 14.0)
    allow_xy = parsed_report.allowables_mpa.get("sigma_xy_allow_mpa", 35.0)
    warnings_block = (
        "\nWarnings:\n" + "\n".join(f"- {w}" for w in parsed_report.warnings)
        if parsed_report.warnings
        else ""
    )
    text = (
        f"Static orthotropic FEA [{parsed_report.verdict}] on {proj_dir.name}/{ver} "
        f"({parsed_report.material_id}, build {parsed_report.build_direction})\n"
        f"Min FoS: {parsed_report.min_fos:.2f} (target >= {parsed_report.target_fos:.1f}, "
        f"mode={parsed_report.governing_failure_mode}, case={parsed_report.governing_load_case})\n"
        f"Stresses: sigma_z={parsed_report.max_sigma_z_mpa:.2f}/{allow_z:.1f} MPa, "
        f"sigma_xy={parsed_report.max_sigma_xy_mpa:.2f}/{allow_xy:.1f} MPa, "
        f"von_mises={parsed_report.max_von_mises_mpa:.2f} MPa | "
        f"Max disp: {parsed_report.max_displacement_mm:.4f} mm\n"
        f"Hotspot (CAD mm): ({parsed_report.hotspot_cad_mm[0]:.1f}, "
        f"{parsed_report.hotspot_cad_mm[1]:.1f}, {parsed_report.hotspot_cad_mm[2]:.1f}) | "
        f"Heatmap: {heatmap_rel or 'n/a'} | Solve: {parsed_report.elapsed_solve_s:.2f} s"
        f"{warnings_block}"
    )
    return tool_result(text, response_payload)


tool_run_structural_fea = handle_run_structural_fea


def register_structural_fea_tool(mcp: HarnessFastMCP) -> None:
    """Register the ``run_structural_fea`` model-visible MCP tool on ``mcp``."""

    @mcp.tool(
        name="run_structural_fea",
        title="Run 1-Step Orthotropic Static FEA",
        description=(
            "Run a fast 1-step static orthotropic linear FEA sanity-check (no SIMP loop) "
            "on a Track A CAD mesh or iteration model. Reports interlayer Z-tension delamination "
            "risk, in-plane XY stress, von Mises stress, max displacement, min orthotropic FoS, "
            "hotspot CAD coordinates, and renders fea_heatmap.png."
        ),
    )
    def run_structural_fea_tool(
        project_id: Annotated[str, Field(description="Project slug (YYYY-MM-DD-<slug>).")],
        fixed_regions: Annotated[
            list[dict[str, Any]],
            Field(description="Non-empty list of FixedRegion dicts constraining all 6 RBMs."),
        ],
        load_cases: Annotated[
            list[dict[str, Any]],
            Field(description="Non-empty list of LoadCase dicts (region + force_n in Newtons)."),
        ],
        iteration: Annotated[
            str | None,
            Field(description="Target unlocked iteration vNNN (defaults to active_version)."),
        ] = None,
        material: Annotated[
            str | None,
            Field(description="Optional material override ('pla_basic', 'petg_cf', etc.)."),
        ] = None,
        build_direction: Annotated[
            BuildDirection,
            Field(description="Print build axis for interlayer Z-tension orientation ('+Z')."),
        ] = "+Z",
        voxel_size_mm: Annotated[
            float,
            Field(description="Target H8 voxel pitch in mm (auto-fits if over voxel budget)."),
        ] = 2.0,
        max_voxels: Annotated[
            int,
            Field(description="Maximum active solid voxel budget."),
        ] = MAX_ACTIVE_VOXELS,
        target_fos: Annotated[
            float,
            Field(description="Target safety factor threshold for PASS vs WARN (default 2.0)."),
        ] = 2.0,
        model_path: Annotated[
            str | None,
            Field(description="Optional explicit mesh/STEP file path inside the repo."),
        ] = None,
        use_sandbox: Annotated[
            bool,
            Field(description="Execute FEA inside isolated OS-sandboxed subprocess worker."),
        ] = True,
        timeout_s: Annotated[
            int,
            Field(description="Worker timeout in seconds (clamped to 10..155 s)."),
        ] = 60,
    ) -> types.CallToolResult:
        return handle_run_structural_fea(
            mcp,
            project_id=project_id,
            fixed_regions=fixed_regions,
            load_cases=load_cases,
            iteration=iteration,
            material=material,
            build_direction=build_direction,
            voxel_size_mm=voxel_size_mm,
            max_voxels=max_voxels,
            target_fos=target_fos,
            model_path=model_path,
            use_sandbox=use_sandbox,
            timeout_s=timeout_s,
        )


def register_topopt_tools(mcp: HarnessFastMCP) -> None:
    """Register the ``run_topology_optimization`` model-visible MCP tool on ``mcp``."""

    @mcp.tool(
        name="run_topology_optimization",
        title="Run 3D Topology Optimization",
        description=(
            "Run FDM-aware 3D topology optimization (Track C sub-flow) in an unlocked iteration. "
            "Stage 1 (mode='preview') renders bc_preview.png for user confirmation in 3D Studio. "
            "Stage 2 (mode='solve') requires preview_approved=True and optionally boolean-merges "
            "CAD keep_in_meshes / keep_out_meshes and archives non_design_step_path."
        ),
    )
    def run_topology_optimization(
        project_id: Annotated[str, Field(description="Project slug (YYYY-MM-DD-<slug>).")],
        spec: Annotated[
            dict[str, Any],
            Field(
                description=(
                    "TopOptSpec JSON object (domain_mm, origin_mm, voxel_size_mm, fixed_regions "
                    "with axes or fix_x/fix_y/fix_z, load_cases, passive_solid/passive_void, "
                    "auto_fit_voxel_size, base_trim_mm, taubin_iterations, symmetry_x/y)."
                )
            ),
        ],
        mode: Annotated[
            Literal["preview", "solve"],
            Field(description="Stage 1 'preview' (bc_preview.png) or Stage 2 'solve' (full FEM)."),
        ] = "preview",
        preview_approved: Annotated[
            bool,
            Field(
                description=(
                    "Mechanical Stage 1 gate: must be True when mode='solve' after the user "
                    "visually confirms bc_preview.png in 3D Studio."
                )
            ),
        ] = False,
        iteration: Annotated[
            str | None,
            Field(description="Existing unlocked vNNN to update, or omit to allocate next vNNN."),
        ] = None,
        material: Annotated[
            str | None,
            Field(description="Optional material override ('pla_basic' or 'petg_cf')."),
        ] = None,
        summary: Annotated[str, Field(description="Short iteration summary.")] = "",
        export_iteration_artifacts: Annotated[
            bool,
            Field(description="Also export canonical model.stl, model.3mf, and preview.glb."),
        ] = False,
        keep_in_meshes: Annotated[
            list[str] | None,
            Field(
                description=(
                    "Optional project/repo mesh or STEP paths to boolean-union onto organic STL."
                )
            ),
        ] = None,
        keep_out_meshes: Annotated[
            list[str] | None,
            Field(
                description=(
                    "Optional project/repo mesh or STEP paths to boolean-subtract from organic STL."
                )
            ),
        ] = None,
        non_design_step_path: Annotated[
            str | None,
            Field(description="Optional archival build123d STEP file copied to non_design.step."),
        ] = None,
        timeout_s: Annotated[
            int,
            Field(
                description=(
                    "Sync worker timeout in seconds (default 145 s, clamped to 10..155 s below "
                    "the 180 s MCP wall; soft solve budget auto-stops cleanly at timeout_s - 15 s)."
                )
            ),
        ] = TOPOPT_DEFAULT_TIMEOUT_S,
        center_xy: Annotated[
            bool,
            Field(
                description=(
                    "Center standalone exported model.* / preview.glb at XY (0, 0) while keeping "
                    "topopt_organic.stl in spec.origin_mm domain coordinates."
                )
            ),
        ] = False,
    ) -> types.CallToolResult:
        return handle_run_topology_optimization(
            mcp,
            project_id=project_id,
            spec=spec,
            mode=mode,
            preview_approved=preview_approved,
            iteration=iteration,
            material=material,
            summary=summary,
            export_iteration_artifacts=export_iteration_artifacts,
            keep_in_meshes=keep_in_meshes,
            keep_out_meshes=keep_out_meshes,
            non_design_step_path=non_design_step_path,
            timeout_s=timeout_s,
            center_xy=center_xy,
        )


__all__ = [
    "TOPOPT_DEFAULT_TIMEOUT_S",
    "TOPOPT_MAX_TIMEOUT_S",
    "TOPOPT_SYNC_MAX_TIMEOUT_S",
    "handle_run_structural_fea",
    "handle_run_topology_optimization",
    "register_structural_fea_tool",
    "register_topopt_tools",
    "tool_run_structural_fea",
    "tool_run_topology_optimization",
]
