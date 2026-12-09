"""Topology optimization MCP tool handler (``run_topology_optimization``).

Strictly avoids eager imports of ``scipy``, ``pyamg``, ``mcubes``, ``PIL``,
``trimesh``, ``manifold3d``, ``OCP``, or ``build123d`` at module load.
Executes preview/solve jobs inside the bounded isolated subprocess
``python -B -m harness.topopt.worker``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

from mcp import types
from pydantic import ValidationError

from harness.asset_server import AssetSecurityError
from harness.cad_lib.profiles import load_calibration_profile
from harness.cad_sandbox import get_harness_package_src_dir, parse_runner_meta
from harness.config import IterationFiles, ProjectFiles
from harness.contracts import LedgerEntry, ProjectPhase, ProjectState, utc_now
from harness.guards.lock_guard import LockViolationError, assert_path_unlocked
from harness.io_atomic import atomic_write_bytes, atomic_write_text, flock_directory, sha256_file
from harness.mcp.runtime import HarnessFastMCP, error_result, tool_result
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
)
_TOPOPT_EXPORT_OUTPUTS: tuple[str, ...] = (
    IterationFiles.MODEL_STL,
    IterationFiles.MODEL_3MF,
    IterationFiles.PREVIEW_GLB,
    "non_design.step",
)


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


def _run_topopt_worker_subprocess(
    *,
    repo_root: Path,
    spec_file: Path,
    out_dir: Path,
    mode: Literal["preview", "solve"],
    export_iteration_artifacts: bool,
    timeout_s: int,
) -> tuple[bool, int, str, str, bool, str | None, dict[str, Any]]:
    """Run ``python -B -m harness.topopt.worker`` in an isolated subprocess."""
    clamped_timeout = max(10, min(int(timeout_s), 300))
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
    if export_iteration_artifacts:
        cmd.append("--export-iteration-artifacts")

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


def handle_run_topology_optimization(
    server: HarnessFastMCP,
    project_id: str,
    spec: dict[str, Any],
    mode: Literal["preview", "solve"] = "preview",
    iteration: str | None = None,
    material: str | None = None,
    summary: str = "",
    export_iteration_artifacts: bool = False,
    timeout_s: int = 180,
) -> types.CallToolResult:
    """Validate spec, enforce lock_guard, and run TopOpt preview or solve in ``iterations/vNNN``."""
    if mode not in {"preview", "solve"}:
        return error_result(
            f"Invalid mode {mode!r}; expected 'preview' or 'solve'.",
            error_code="invalid_mode",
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

    # Step 1: Validate TopOptSpec & grid strictly BEFORE allocating any iteration
    spec_payload = dict(spec)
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

    # Step 2: Check LOCKED status or allocate fresh unlocked iteration
    allocated_fresh = False
    ver = ""
    iter_dir = proj_dir
    try:
        if iteration is None:
            iter_dir = next_iteration(
                proj_dir,
                summary=summary or f"TopOpt {mode} ({parsed_spec.material_id.value})",
                material=parsed_spec.material_id,
                parameters={
                    "topopt_mode": mode,
                    "volume_fraction": parsed_spec.volume_fraction,
                    "overhang_filter": parsed_spec.overhang_filter,
                    "build_direction": parsed_spec.build_direction,
                    "voxel_size_mm": parsed_spec.voxel_size_mm,
                },
                repo_root=server.repo_root,
                actor="mcp",
            )
            ver = iter_dir.name
            allocated_fresh = True
        else:
            ver = iteration.strip()
            iter_dir = get_iteration_dir(proj_dir, ver)
            assert_path_unlocked(iter_dir, project_dir=proj_dir)
            for rel_name in target_outputs:
                assert_path_unlocked(iter_dir / rel_name, project_dir=proj_dir)
            if not iter_dir.is_dir():
                return error_result(
                    f"Iteration {ver!r} does not exist; omit iteration to allocate next vNNN.",
                    error_code="iteration_not_found",
                )
    except LockViolationError as exc:
        return error_result(str(exc), error_code="iteration_locked")
    except (ProjectError, OSError) as exc:
        if allocated_fresh:
            _rollback_fresh_iteration(proj_dir, ver, iter_dir)
        return error_result(str(exc), error_code="topopt_prepare_failed")

    # Step 3: Execute isolated worker into temporary staging dir (keeps proj_dir responsive)
    clamped_timeout = max(10, min(int(timeout_s), 300))
    staged_files: dict[str, bytes] = {}
    parsed_report: TopOptReport | None = None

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
            timeout_s=clamped_timeout,
        )

        if timed_out:
            if allocated_fresh:
                _rollback_fresh_iteration(proj_dir, ver, iter_dir)
            return error_result(
                f"Topology optimization timed out after {clamped_timeout} s in {ver}.",
                error_code="topopt_timeout",
            )
        if exec_err is not None:
            if allocated_fresh:
                _rollback_fresh_iteration(proj_dir, ver, iter_dir)
            return error_result(
                f"Failed to launch topology optimization worker: {exec_err}",
                error_code="topopt_exec_error",
            )
        if not ok:
            if allocated_fresh:
                _rollback_fresh_iteration(proj_dir, ver, iter_dir)
            err_tail = (stderr or stdout or "").strip()[-800:]
            err_code = "topopt_dependency_missing" if rc == 2 else "topopt_worker_failed"
            return error_result(
                f"Topology optimization failed (exit={rc}) in {ver}: {err_tail}",
                error_code=err_code,
                details={"iteration": ver, "returncode": rc, "stderr_tail": err_tail},
            )

        report_stage = stage_dir / "topopt_report.json"
        if not report_stage.is_file():
            if allocated_fresh:
                _rollback_fresh_iteration(proj_dir, ver, iter_dir)
            return error_result(
                "Topology optimization worker did not produce topopt_report.json",
                error_code="topopt_missing_report",
            )
        parsed_report = TopOptReport.model_validate_json(report_stage.read_text(encoding="utf-8"))

        for rel_name in (*target_outputs, "topopt_report.json"):
            cand = stage_dir / rel_name
            if cand.is_file():
                staged_files[rel_name] = cand.read_bytes()

    assert parsed_report is not None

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

    if mode == "preview":
        text = (
            f"Generated TopOpt BC preview for {proj_dir.name}/{ver} "
            f"({parsed_report.grid.nx}x{parsed_report.grid.ny}x{parsed_report.grid.nz} voxels, "
            f"est. solve ~{parsed_report.estimated_solve_s:.1f} s). "
            "Open 3D Studio to confirm supports and loads before running mode='solve'."
        )
    else:
        m = parsed_report.metrics
        vf_str = f"{m.achieved_volume_fraction * 100:.1f}%" if m is not None else "n/a"
        c_ratio = f"{m.compliance_ratio:.3f}" if m is not None else "n/a"
        text = (
            f"Solved 3D topology optimization on {proj_dir.name}/{ver} "
            f"({parsed_report.material_id}, vf={vf_str}, compliance_ratio={c_ratio}, "
            f"{len(artifacts_rel)} artifacts written)."
        )

    return tool_result(text, response_payload)


# Direct callable alias matching MCP tool contract
tool_run_topology_optimization = handle_run_topology_optimization


def register_topopt_tools(mcp: HarnessFastMCP) -> None:
    """Register the ``run_topology_optimization`` model-visible MCP tool on ``mcp``."""

    @mcp.tool(
        name="run_topology_optimization",
        title="Run 3D Topology Optimization",
        description=(
            "Run FDM-aware 3D topology optimization (Track C optional sub-flow) in an unlocked "
            "iteration. Use mode='preview' first to generate bc_preview.png for user confirmation "
            "of supports/loads before running mode='solve'."
        ),
    )
    def run_topology_optimization(
        project_id: str,
        spec: dict[str, Any],
        mode: Literal["preview", "solve"] = "preview",
        iteration: str | None = None,
        material: str | None = None,
        summary: str = "",
        export_iteration_artifacts: bool = False,
        timeout_s: int = 180,
    ) -> types.CallToolResult:
        return handle_run_topology_optimization(
            mcp,
            project_id=project_id,
            spec=spec,
            mode=mode,
            iteration=iteration,
            material=material,
            summary=summary,
            export_iteration_artifacts=export_iteration_artifacts,
            timeout_s=timeout_s,
        )


__all__ = [
    "handle_run_topology_optimization",
    "register_topopt_tools",
    "tool_run_topology_optimization",
]
