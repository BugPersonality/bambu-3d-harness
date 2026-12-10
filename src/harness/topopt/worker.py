"""Isolated subprocess worker for topology optimization (``python -B -m harness.topopt.worker``).

Keeps ``scipy``/``pyamg``/``mcubes``/``PIL`` memory isolated outside the long-lived
``harness-mcp`` server and guarantees clean timeout termination.

Writes strictly inside ``--out-dir``:
- ``topopt_spec.json``
- ``bc_preview.png`` (and mirrored ``renders/bc_preview.png`` for 3D Studio gallery)
- ``density_field.npz`` (in ``solve`` mode)
- ``topopt_organic.stl`` (in ``solve`` mode)
- ``topopt_report.json``
- optionally ``model.stl``, ``model.3mf``, ``preview.glb``, ``non_design.step``
  when ``--export-iteration-artifacts`` is set.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from harness.cad_lib.profiles import load_calibration_profile
from harness.cad_sandbox import (
    SEATBELT_EXECUTABLE,
    WORKER_MAX_RSS_MIB,
    apply_worker_rlimits,
    build_sandbox_env,
    build_seatbelt_profile,
    collect_python_runtime_read_roots,
    get_harness_package_src_dir,
    is_seatbelt_available,
    parse_runner_meta,
    run_monitored_subprocess,
    stage_readonly_calibration_root,
)
from harness.config import IterationFiles
from harness.io_atomic import atomic_write_bytes, atomic_write_text, sha256_file
from harness.topopt.spec import (
    TopOptDependencyError,
    TopOptReport,
    TopOptSpec,
    compute_voxel_grid,
    estimate_solve_time_s,
    expand_load_cases_with_perturbations,
)

TOPOPT_SPEC_JSON = "topopt_spec.json"
TOPOPT_BC_PREVIEW_PNG = "bc_preview.png"
TOPOPT_RESULT_PREVIEW_PNG = "topopt_preview.png"
TOPOPT_DENSITY_NPZ = "density_field.npz"
TOPOPT_ORGANIC_STL = "topopt_organic.stl"
TOPOPT_REPORT_JSON = "topopt_report.json"


@dataclass(frozen=True)
class TopOptSubprocessResult:
    """Outcome of running ``harness.topopt.worker`` inside the OS-sandboxed subprocess."""

    ok: bool
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    rss_exceeded: bool = False
    peak_rss_mib: float | None = None
    sandbox_backend: str = "audit_hook"
    exec_error: str | None = None
    runner_meta: dict[str, Any] = field(default_factory=dict)


def _extract_spec_mesh_files(spec_file: Path) -> list[Path]:
    """Collect any existing ``MeshRegion.mesh_path`` files referenced in ``spec_file``."""
    out: list[Path] = []
    try:
        raw = json.loads(spec_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    if not isinstance(raw, dict):
        return out
    for key in ("fixed_regions", "load_cases", "passive_solid", "passive_void"):
        entries = raw.get(key)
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
                and region["mesh_path"].strip()
            ):
                p = Path(os.path.realpath(region["mesh_path"].strip()))
                if p not in out:
                    out.append(p)
    return out


def run_topopt_worker_subprocess(
    *,
    repo_root: Path,
    spec_file: Path,
    out_dir: Path,
    mode: Literal["preview", "solve"],
    export_iteration_artifacts: bool = False,
    keep_in_mesh_paths: Sequence[Path] = (),
    keep_out_mesh_paths: Sequence[Path] = (),
    non_design_step_path: Path | None = None,
    timeout_s: int = 145,
    max_wall_s: float | None = None,
    center_xy: bool = False,
    max_rss_mib: int = WORKER_MAX_RSS_MIB,
    use_seatbelt: bool | None = None,
) -> TopOptSubprocessResult:
    """Execute ``python -B -m harness.topopt.worker`` under Seatbelt, minimal env & RSS cap."""
    clamped_timeout = max(10, min(int(timeout_s), 300))
    effective_wall_s = (
        float(max(15, clamped_timeout - 15))
        if max_wall_s is None
        else max(1.0, float(max_wall_s))
    )
    src_dir = get_harness_package_src_dir()
    repo_lib_dir = src_dir.parent / "library"
    real_out_dir = Path(os.path.realpath(out_dir))
    real_out_dir.mkdir(parents=True, exist_ok=True)
    real_spec_file = Path(os.path.realpath(spec_file))

    extra_read_files: list[Path] = [real_spec_file]
    for p in (*keep_in_mesh_paths, *keep_out_mesh_paths):
        rp = Path(os.path.realpath(p))
        if rp not in extra_read_files:
            extra_read_files.append(rp)
    if non_design_step_path is not None:
        rp = Path(os.path.realpath(non_design_step_path))
        if rp not in extra_read_files:
            extra_read_files.append(rp)
    for mp in _extract_spec_mesh_files(real_spec_file):
        if mp not in extra_read_files:
            extra_read_files.append(mp)

    seatbelt_enabled = (
        is_seatbelt_available()
        if use_seatbelt is None
        else (bool(use_seatbelt) and is_seatbelt_available())
    )

    with (
        tempfile.TemporaryDirectory(prefix="harness-topopt-tmp-") as work_tmp_raw,
        tempfile.TemporaryDirectory(prefix="harness-topopt-sb-") as sb_dir_raw,
    ):
        work_tmp = Path(os.path.realpath(work_tmp_raw))
        sb_dir = Path(os.path.realpath(sb_dir_raw))
        staged_root = stage_readonly_calibration_root(repo_root, sb_dir)

        pythonpath_parts = [os.path.realpath(src_dir)]
        read_dirs: list[Path | str] = [
            src_dir,
            real_out_dir,
            out_dir,
            work_tmp,
            staged_root,
        ]
        if repo_lib_dir.is_dir():
            lib_shim_root = work_tmp / "_library_pkg"
            lib_shim_root.mkdir(parents=True, exist_ok=True)
            (lib_shim_root / "library").symlink_to(
                os.path.realpath(repo_lib_dir), target_is_directory=True
            )
            pythonpath_parts.append(str(lib_shim_root))
            read_dirs.append(repo_lib_dir)

        all_read_roots = list(
            dict.fromkeys(
                [
                    *collect_python_runtime_read_roots(),
                    *(os.path.realpath(str(d)) for d in read_dirs),
                ]
            )
        )
        all_read_files = [os.path.realpath(str(f)) for f in extra_read_files]

        env = build_sandbox_env(
            work_tmp=work_tmp,
            pythonpath_parts=pythonpath_parts,
            staged_repo_root=staged_root,
            read_roots=all_read_roots,
            read_files=all_read_files,
            rlimit_cpu_s=clamped_timeout + 15,
        )

        worker_cmd = [
            sys.executable,
            "-B",
            "-m",
            "harness.topopt.worker",
            "--spec",
            str(real_spec_file),
            "--out-dir",
            str(real_out_dir),
            "--mode",
            mode,
            "--repo-root",
            str(staged_root),
        ]
        if mode == "solve":
            worker_cmd.extend(["--max-wall-s", f"{effective_wall_s:.1f}"])
        if export_iteration_artifacts:
            worker_cmd.append("--export-iteration-artifacts")
        if center_xy:
            worker_cmd.append("--center-xy")
        for mesh_path in keep_in_mesh_paths:
            worker_cmd.extend(["--keep-in-mesh", os.path.realpath(mesh_path)])
        for mesh_path in keep_out_mesh_paths:
            worker_cmd.extend(["--keep-out-mesh", os.path.realpath(mesh_path)])
        if non_design_step_path is not None:
            worker_cmd.extend(["--non-design-step", os.path.realpath(non_design_step_path)])

        sandbox_backend = "audit_hook"
        if seatbelt_enabled:
            sb_profile = build_seatbelt_profile(
                write_dirs=(real_out_dir, out_dir, work_tmp),
                read_dirs=read_dirs,
                read_files=extra_read_files,
                deny_write_dirs=(staged_root,),
                executable=sys.executable,
            )
            sb_path = Path(sb_dir_raw) / "topopt_worker.sb"
            sb_path.write_text(sb_profile, encoding="utf-8")
            cmd = [str(SEATBELT_EXECUTABLE), "-f", str(sb_path), *worker_cmd]
            sandbox_backend = "seatbelt+audit_hook"
        else:
            cmd = worker_cmd

        mon = run_monitored_subprocess(
            cmd,
            cwd=real_out_dir,
            env=env,
            timeout_s=clamped_timeout,
            max_rss_mib=max_rss_mib,
        )

    meta = (
        parse_runner_meta(mon.stdout)
        if mon.returncode == 0 and not mon.timed_out and not mon.rss_exceeded
        else {}
    )
    return TopOptSubprocessResult(
        ok=mon.returncode == 0 and not mon.timed_out and not mon.rss_exceeded,
        returncode=mon.returncode,
        stdout=mon.stdout,
        stderr=mon.stderr,
        timed_out=mon.timed_out,
        rss_exceeded=mon.rss_exceeded,
        peak_rss_mib=mon.peak_rss_mib,
        sandbox_backend=sandbox_backend,
        exec_error=mon.exec_error,
        runner_meta=meta,
    )


def run_topopt_job(
    *,
    spec: TopOptSpec,
    out_dir: Path,
    mode: Literal["preview", "solve"],
    repo_root: Path | None = None,
    export_iteration_artifacts: bool = False,
    keep_in_mesh_paths: Sequence[Path] = (),
    keep_out_mesh_paths: Sequence[Path] = (),
    non_design_step_path: Path | None = None,
    max_wall_s: float | None = None,
    center_xy: bool = False,
) -> TopOptReport:
    """Execute ``preview`` or ``solve`` topology optimization and persist canonical artifacts."""
    t_total_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    renders_dir = out_dir / IterationFiles.RENDERS_DIR
    renders_dir.mkdir(parents=True, exist_ok=True)

    cal_profile = load_calibration_profile(repo_root=repo_root)
    grid = compute_voxel_grid(spec, profile=cal_profile)

    # 1. Persist canonical topopt_spec.json
    spec_path = out_dir / TOPOPT_SPEC_JSON
    atomic_write_text(spec_path, spec.model_dump_json(indent=2) + "\n")

    # 2. Always render fast bc_preview.png and mirror into renders/bc_preview.png
    from harness.topopt.preview import render_bc_preview

    preview_path = out_dir / TOPOPT_BC_PREVIEW_PNG
    render_bc_preview(spec, grid, preview_path, profile=cal_profile)
    preview_bytes = preview_path.read_bytes()
    renders_preview_path = renders_dir / TOPOPT_BC_PREVIEW_PNG
    atomic_write_bytes(renders_preview_path, preview_bytes)

    artifacts: dict[str, str] = {
        TOPOPT_SPEC_JSON: TOPOPT_SPEC_JSON,
        TOPOPT_BC_PREVIEW_PNG: TOPOPT_BC_PREVIEW_PNG,
        f"{IterationFiles.RENDERS_DIR}/{TOPOPT_BC_PREVIEW_PNG}": (
            f"{IterationFiles.RENDERS_DIR}/{TOPOPT_BC_PREVIEW_PNG}"
        ),
    }
    digests: dict[str, str] = {
        TOPOPT_SPEC_JSON: sha256_file(spec_path),
        TOPOPT_BC_PREVIEW_PNG: sha256_file(preview_path),
        f"{IterationFiles.RENDERS_DIR}/{TOPOPT_BC_PREVIEW_PNG}": sha256_file(renders_preview_path),
    }

    expanded_loads = expand_load_cases_with_perturbations(spec)
    est_s = estimate_solve_time_s(spec, grid)

    if mode == "preview":
        report = TopOptReport(
            mode="preview",
            material_id=spec.material_id.value,
            build_direction=spec.build_direction,
            overhang_filter=spec.overhang_filter,
            overhang_safe_deg=grid.overhang_safe_deg,
            min_member_size_mm=spec.min_member_size_mm,
            grid=grid,
            primary_load_case_count=len(spec.load_cases),
            effective_load_case_count=len(expanded_loads),
            fixed_dof_count=0,
            rbm_rank=6,
            estimated_solve_s=est_s,
            metrics=None,
            history=[],
            warnings=list(grid.warnings),
            artifacts=artifacts,
            sha256=digests,
        )
        report_path = out_dir / TOPOPT_REPORT_JSON
        atomic_write_text(report_path, report.model_dump_json(indent=2) + "\n")
        return report

    # 3. Full solve mode: SIMP + Langelaar + SA-AMG + postprocess + post-solve preview
    import numpy as np

    from harness.topopt.postprocess import load_mesh_or_step_trimesh, postprocess_topopt_result
    from harness.topopt.preview import render_topopt_result_preview
    from harness.topopt.solver import solve_topology_optimization

    solver_out = solve_topology_optimization(
        spec,
        profile=cal_profile,
        max_wall_s=max_wall_s,
    )

    # Save compressed density_field.npz atomically
    npz_buf = io.BytesIO()
    np.savez_compressed(
        npz_buf,
        rho=solver_out.rho.astype(np.float64),
        xi=solver_out.xi.astype(np.float64),
        passive_solid_mask=solver_out.passive_solid_mask.astype(np.bool_),
        passive_void_mask=solver_out.passive_void_mask.astype(np.bool_),
        origin_mm=np.asarray(grid.origin_mm, dtype=np.float64),
        voxel_pitch_mm=np.asarray([grid.dx_mm, grid.dy_mm, grid.dz_mm], dtype=np.float64),
        grid_shape=np.asarray([grid.nx, grid.ny, grid.nz], dtype=np.int32),
        material_id=np.asarray(spec.material_id.value),
        build_direction=np.asarray(spec.build_direction),
    )
    npz_path = out_dir / TOPOPT_DENSITY_NPZ
    atomic_write_bytes(npz_path, npz_buf.getvalue())
    artifacts[TOPOPT_DENSITY_NPZ] = TOPOPT_DENSITY_NPZ
    digests[TOPOPT_DENSITY_NPZ] = sha256_file(npz_path)

    keep_in_loaded = [load_mesh_or_step_trimesh(p) for p in keep_in_mesh_paths]
    keep_out_loaded = [load_mesh_or_step_trimesh(p) for p in keep_out_mesh_paths]

    # Extract watertight mask-aware mesh & optional full iteration artifacts
    post_res = postprocess_topopt_result(
        solver_out.xi,
        spec,
        grid,
        out_dir,
        keep_in_meshes=keep_in_loaded,
        keep_out_meshes=keep_out_loaded,
        seat_on_bed=True,
        center_xy=center_xy,
        export_iteration_artifacts=export_iteration_artifacts,
        profile=cal_profile,
        non_design_step_path=non_design_step_path,
        void_mask=solver_out.passive_void_mask,
        solid_mask=solver_out.passive_solid_mask,
    )
    artifacts[TOPOPT_ORGANIC_STL] = TOPOPT_ORGANIC_STL
    digests[TOPOPT_ORGANIC_STL] = post_res.organic_stl_sha256

    if post_res.mesh_export is not None:
        me = post_res.mesh_export
        artifacts[IterationFiles.MODEL_STL] = IterationFiles.MODEL_STL
        artifacts[IterationFiles.MODEL_3MF] = IterationFiles.MODEL_3MF
        artifacts[IterationFiles.PREVIEW_GLB] = IterationFiles.PREVIEW_GLB
        digests[IterationFiles.MODEL_STL] = me.stl_sha256
        digests[IterationFiles.MODEL_3MF] = me.threemf_sha256
        digests[IterationFiles.PREVIEW_GLB] = me.glb_sha256
        if me.non_design_step_path is not None and me.non_design_step_sha256 is not None:
            artifacts[me.non_design_step_path.name] = me.non_design_step_path.name
            digests[me.non_design_step_path.name] = me.non_design_step_sha256
    elif non_design_step_path is not None:
        nd_step_file = out_dir / "non_design.step"
        if nd_step_file.is_file():
            artifacts[nd_step_file.name] = nd_step_file.name
            digests[nd_step_file.name] = sha256_file(nd_step_file)

    all_warnings: list[str] = list(solver_out.warnings)
    for w_msg in post_res.warnings:
        if w_msg not in all_warnings:
            all_warnings.append(w_msg)

    prelim_metrics = solver_out.metrics.model_copy(
        update={
            "triangle_count": post_res.triangle_count,
            "is_watertight": post_res.is_watertight,
            "is_manifold": post_res.is_manifold,
            "bbox_mm": post_res.bbox_mm,
            "z_min_mm": post_res.z_min_mm,
            "overhang_area_pct": post_res.overhang_area_pct,
            "max_overhang_deg": post_res.max_overhang_deg,
            "component_count": post_res.component_count,
            "dropped_island_count": post_res.dropped_island_count,
            "bc_connected": post_res.bc_connected,
        }
    )

    # Render 4-view shaded post-solve diagnostic sheet (topopt_preview.png + renders/ mirror)
    result_preview_path = out_dir / TOPOPT_RESULT_PREVIEW_PNG
    render_topopt_result_preview(
        post_res.mesh,
        spec,
        grid,
        result_preview_path,
        metrics=prelim_metrics,
        warnings_list=all_warnings,
    )
    result_preview_bytes = result_preview_path.read_bytes()
    renders_result_preview_path = renders_dir / TOPOPT_RESULT_PREVIEW_PNG
    atomic_write_bytes(renders_result_preview_path, result_preview_bytes)
    artifacts[TOPOPT_RESULT_PREVIEW_PNG] = TOPOPT_RESULT_PREVIEW_PNG
    artifacts[f"{IterationFiles.RENDERS_DIR}/{TOPOPT_RESULT_PREVIEW_PNG}"] = (
        f"{IterationFiles.RENDERS_DIR}/{TOPOPT_RESULT_PREVIEW_PNG}"
    )
    digests[TOPOPT_RESULT_PREVIEW_PNG] = sha256_file(result_preview_path)
    digests[f"{IterationFiles.RENDERS_DIR}/{TOPOPT_RESULT_PREVIEW_PNG}"] = sha256_file(
        renders_result_preview_path
    )

    elapsed_total = round(time.perf_counter() - t_total_start, 3)
    final_metrics = prelim_metrics.model_copy(update={"elapsed_total_s": elapsed_total})

    report = TopOptReport(
        mode="solve",
        material_id=spec.material_id.value,
        build_direction=spec.build_direction,
        overhang_filter=spec.overhang_filter,
        overhang_safe_deg=grid.overhang_safe_deg,
        min_member_size_mm=spec.min_member_size_mm,
        grid=grid,
        primary_load_case_count=len(spec.load_cases),
        effective_load_case_count=solver_out.effective_load_case_count,
        fixed_dof_count=solver_out.fixed_dof_count,
        rbm_rank=6,
        estimated_solve_s=est_s,
        metrics=final_metrics,
        history=solver_out.history,
        warnings=all_warnings,
        artifacts=artifacts,
        sha256=digests,
    )
    report_path = out_dir / TOPOPT_REPORT_JSON
    atomic_write_text(report_path, report.model_dump_json(indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -B -m harness.topopt.worker``."""
    parser = argparse.ArgumentParser(
        prog="harness.topopt.worker",
        description="Isolated 3D topology optimization preview/solve subprocess worker.",
    )
    parser.add_argument("--spec", type=Path, required=True, help="Input TopOptSpec JSON file.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output artifact directory.")
    parser.add_argument("--mode", choices=("preview", "solve"), required=True)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--export-iteration-artifacts", action="store_true", default=False)
    parser.add_argument(
        "--keep-in-mesh",
        action="append",
        type=Path,
        default=[],
        help="Mesh/STEP file to boolean-union with the organic TopOpt solid (repeatable).",
    )
    parser.add_argument(
        "--keep-out-mesh",
        action="append",
        type=Path,
        default=[],
        help="Mesh/STEP file to boolean-subtract from the organic TopOpt solid (repeatable).",
    )
    parser.add_argument("--non-design-step", type=Path, default=None)
    parser.add_argument(
        "--max-wall-s",
        type=float,
        default=None,
        help="Soft wall-clock solve budget (seconds) for graceful early-stop & crisp projection.",
    )
    parser.add_argument(
        "--center-xy",
        action="store_true",
        default=False,
        help=(
            "Center standalone exported model.* / preview.glb in XY "
            "(topopt_organic.stl stays in domain coords)."
        ),
    )
    args = parser.parse_args(argv)

    cpu_s = int(os.environ.get("HARNESS_RLIMIT_CPU_S", "180"))
    apply_worker_rlimits(cpu_seconds=cpu_s)

    out_dir_real = Path(os.path.realpath(args.out_dir))
    work_tmp_real = Path(
        os.path.realpath(os.environ.get("HARNESS_CAD_TMPDIR") or tempfile.gettempdir())
    )
    tempfile.tempdir = str(work_tmp_real)

    # Install defense-in-depth audit hook (strict writes + optional read allowlist)
    from harness.cad_subprocess_worker import make_cad_audit_hook

    read_roots: list[str] | None = None
    raw_read_roots = os.environ.get("HARNESS_SANDBOX_READ_ROOTS")
    if raw_read_roots:
        parsed_rr = json.loads(raw_read_roots)
        if isinstance(parsed_rr, list):
            read_roots = [os.path.realpath(str(r)) for r in parsed_rr if isinstance(r, str)]
    read_files: list[str] = [os.path.realpath(args.spec)]
    raw_read_files = os.environ.get("HARNESS_SANDBOX_READ_FILES")
    if raw_read_files:
        parsed_rf = json.loads(raw_read_files)
        if isinstance(parsed_rf, list):
            read_files.extend(os.path.realpath(str(f)) for f in parsed_rf if isinstance(f, str))
    for p in (*args.keep_in_mesh, *args.keep_out_mesh):
        read_files.append(os.path.realpath(p))
    if args.non_design_step is not None:
        read_files.append(os.path.realpath(args.non_design_step))

    sys.addaudithook(
        make_cad_audit_hook(
            allowed_roots=(out_dir_real, work_tmp_real),
            allowed_read_roots=read_roots,
            allowed_read_files=read_files,
        )
    )

    try:
        raw_spec = json.loads(args.spec.read_text(encoding="utf-8"))
        spec = TopOptSpec.model_validate(raw_spec)
        report = run_topopt_job(
            spec=spec,
            out_dir=out_dir_real,
            mode=args.mode,
            repo_root=args.repo_root.resolve() if args.repo_root is not None else None,
            export_iteration_artifacts=bool(args.export_iteration_artifacts),
            keep_in_mesh_paths=[p.resolve() for p in args.keep_in_mesh],
            keep_out_mesh_paths=[p.resolve() for p in args.keep_out_mesh],
            non_design_step_path=(
                args.non_design_step.resolve() if args.non_design_step is not None else None
            ),
            max_wall_s=args.max_wall_s,
            center_xy=bool(args.center_xy),
        )
    except TopOptDependencyError as exc:
        print(f"TopOptDependencyError: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    summary: dict[str, Any] = {
        "ok": True,
        "mode": report.mode,
        "material_id": report.material_id,
        "artifacts": report.artifacts,
        "sha256": report.sha256,
        "report_sha256": sha256_file(args.out_dir.resolve() / TOPOPT_REPORT_JSON),
    }
    print(json.dumps(summary, separators=(",", ":")))
    return 0


__all__ = [
    "TOPOPT_BC_PREVIEW_PNG",
    "TOPOPT_DENSITY_NPZ",
    "TOPOPT_ORGANIC_STL",
    "TOPOPT_REPORT_JSON",
    "TOPOPT_RESULT_PREVIEW_PNG",
    "TOPOPT_SPEC_JSON",
    "TopOptSubprocessResult",
    "main",
    "run_topopt_job",
    "run_topopt_worker_subprocess",
]

if __name__ == "__main__":
    raise SystemExit(main())
