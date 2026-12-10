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
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from harness.cad_lib.profiles import load_calibration_profile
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

    try:
        raw_spec = json.loads(args.spec.read_text(encoding="utf-8"))
        spec = TopOptSpec.model_validate(raw_spec)
        report = run_topopt_job(
            spec=spec,
            out_dir=args.out_dir.resolve(),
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
    "main",
    "run_topopt_job",
]

if __name__ == "__main__":
    raise SystemExit(main())
