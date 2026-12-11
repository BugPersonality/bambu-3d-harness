"""Diagnostic 4-sheet Render Pack generation & Tier 3 review_guard integration tests."""

from __future__ import annotations

from pathlib import Path

import build123d as bd
import numpy as np
import pytest
from PIL import Image

from harness.cad_lib.coupons import build_p2s_calibration_coupon
from harness.cad_lib.export import export_iteration_artifacts
from harness.config import IterationFiles
from harness.contracts import (
    CriticReviewRecord,
    ReviewEvidenceHashes,
    ReviewVerdict,
    VqaCheckItem,
)
from harness.guards.lock_guard import LockViolationError
from harness.guards.review_guard import log_review
from harness.project import create_project, lock_iteration, next_iteration, sha256_file
from harness.render.render_pack import RENDER_SHEET_NAMES, generate_render_pack
from harness.selection import view_revision
from harness.validators.geometry_qa import run_geometry_qa


def _verify_diagnostic_png(
    path: Path, expected_w: int = 1600, expected_h: int = 1000
) -> np.ndarray:
    """Validate genuine PNG decode, non-zero byte size, exact dims, and non-blank pixel variance."""
    assert path.is_file(), f"Missing rendered sheet: {path}"
    assert path.stat().st_size > 10_000, (
        f"Sheet {path.name} suspiciously small ({path.stat().st_size} B)"
    )

    with Image.open(path) as img_verify:
        assert img_verify.format == "PNG"
        assert img_verify.size == (expected_w, expected_h)
        img_verify.verify()

    with Image.open(path) as img_load:
        rgb = img_load.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32)

    assert arr.shape == (expected_h, expected_w, 3)
    assert float(arr.std()) > 10.0, (
        f"Sheet {path.name} appears blank or low-contrast (std={arr.std():.2f})"
    )
    # Must contain multiple distinct colors (not a 1-color solid rectangle)
    unique_samples = np.unique(arr[::8, ::8].reshape(-1, 3), axis=0)
    assert len(unique_samples) >= 20, (
        f"Sheet {path.name} has too few distinct colors ({len(unique_samples)})"
    )
    return arr


def test_render_pack_on_m1_calibration_coupon_and_review_guard_integration(tmp_path: Path) -> None:
    proj_dir = create_project(
        slug="coupon-render",
        goal="Generate 4 diagnostic sheets for Day-1 P2S calibration coupon",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Calibration coupon v001", repo_root=tmp_path)

    coupon = build_p2s_calibration_coupon("pla_basic")
    export_iteration_artifacts(coupon, iter_dir, material="pla_basic")

    model_3mf = iter_dir / IterationFiles.MODEL_3MF
    step_path = iter_dir / IterationFiles.MODEL_STEP
    qa_report = run_geometry_qa(model_3mf, step_path=step_path, material="pla_basic")
    qa_report = qa_report.model_copy(
        update={
            "model_path": str(model_3mf.relative_to(proj_dir)),
            "step_path": str(step_path.relative_to(proj_dir)),
        }
    )
    qa_path = iter_dir / IterationFiles.QA_GEOMETRY
    qa_path.write_text(qa_report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    manifest = generate_render_pack(
        proj_dir,
        "v001",
        repo_root=tmp_path,
        backend="python",
    )

    assert manifest.iteration == "v001"
    assert [s.name for s in manifest.sheets] == list(RENDER_SHEET_NAMES)

    renders_dir = iter_dir / IterationFiles.RENDERS_DIR
    render_hashes: dict[str, str] = {}
    for sheet in manifest.sheets:
        sheet_path = renders_dir / sheet.name
        _verify_diagnostic_png(sheet_path)
        assert sheet.width_px == 1600
        assert sheet.height_px == 1000
        assert sheet.renderer == "python_fallback"
        disk_sha = sha256_file(sheet_path)
        assert sheet.sha256 == disk_sha
        render_hashes[sheet.name] = disk_sha

    # End-to-end integration with fail-closed Tier 3 review_guard.log_review
    review = CriticReviewRecord(
        iteration="v001",
        view_revision=view_revision(iter_dir, "default"),
        verdict=ReviewVerdict.PASS,
        summary="Calibration coupon passed all 4 diagnostic sheets and Tier 1 QA.",
        blind_read_description=(
            "Rounded 78x46 mm calibration plate resting flat on the build bed with 8 circular "
            "clearance holes, 3 stiffening ribs, and a 6 mm gauge pin."
        ),
        vqa_checks=[
            VqaCheckItem(
                question="Are the 8 holes, 3 ribs, and 6 mm gauge pin crisp and seated?",
                expected="8 holes, 3 ribs, and seated 6 mm pin matching calibration spec",
                observed="Verified across sheet1-sheet4 diagnostic views with clean bed contact",
                status="PASS",
                evidence_sheet="sheet2_ortho_dims.png",
            )
        ],
        evidence=ReviewEvidenceHashes(
            model_sha256=sha256_file(model_3mf),
            qa_geometry_sha256=sha256_file(qa_path),
            render_sha256=render_hashes,
        ),
        slicer_unavailable_acknowledged=True,
    )
    saved_review = log_review(
        proj_dir,
        review,
        slicer_available=False,
        required_renders=RENDER_SHEET_NAMES,
    )
    assert saved_review.verdict is ReviewVerdict.PASS
    assert (iter_dir / IterationFiles.REVIEW_JSON).is_file()


def test_render_pack_overhang_heatmap_and_glb_fallback(tmp_path: Path) -> None:
    """Verify steep overhang red/emerald coloring and preview.glb Y-up -> CAD Z-up fallback."""
    proj_dir = create_project(
        slug="overhang-test",
        goal="Verify steep overhang coloring on sheet4_printability",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(
        proj_dir, summary="Overhang T-bar", material="petg_cf", repo_root=tmp_path
    )

    # T-shaped part with a 90-deg flat underside overhang at Z = 10 mm
    with bd.BuildPart() as bp:
        bd.Box(12, 12, 10, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0, 0, 10)):
            bd.Box(40, 20, 6, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    part = bp.part
    assert part is not None
    export_iteration_artifacts(part, iter_dir, material="petg_cf")

    # Remove .3mf and .stl to force preview.glb (glTF Y-up meters -> CAD Z-up mm) load path
    (iter_dir / IterationFiles.MODEL_3MF).unlink()
    (iter_dir / IterationFiles.MODEL_STL).unlink()

    manifest = generate_render_pack(
        proj_dir,
        "v001",
        material="petg_cf",
        repo_root=tmp_path,
        backend="python",
    )
    assert len(manifest.sheets) == 4

    sheet4_path = iter_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET4_PRINTABILITY
    arr = _verify_diagnostic_png(sheet4_path)
    # Top-right underside overhang panel must contain distinct high-risk red pixels (R >> G, B)
    top_right = arr[90:480, 820:1570]
    red_pixels = (top_right[:, :, 0] > 140) & (top_right[:, :, 1] < 90) & (top_right[:, :, 2] < 90)
    assert int(red_pixels.sum()) > 200, "Expected high-risk red overhang pixels on underside view"


def test_render_pack_sheet2_ortho_preserves_true_circle_aspect_ratio(tmp_path: Path) -> None:
    """Regression for M3: Sheet 2 top ortho view keeps circular features 1:1 (never stretched)."""
    proj_dir = create_project(
        slug="circle-ortho",
        goal="Verify 1:1 orthographic aspect ratio on Sheet 2",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Cylinder", repo_root=tmp_path)
    cyl = bd.Cylinder(
        radius=20.0, height=12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    export_iteration_artifacts(cyl, iter_dir, material="pla_basic")

    manifest = generate_render_pack(proj_dir, "v001", repo_root=tmp_path, backend="python")
    assert len(manifest.sheets) == 4

    sheet2_path = iter_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET2_ORTHO_DIMS
    arr = _verify_diagnostic_png(sheet2_path)
    # Top-left panel (Top XY view): measure the centered bright White PLA cylinder diameter
    # directly through its center chords (immune to external dimension text/callouts).
    top_left = arr[120:526, 18:790]
    bright = (
        (top_left[:, :, 0] > 110.0)
        & (top_left[:, :, 1] > 110.0)
        & (top_left[:, :, 2] > 110.0)
        & (np.abs(top_left[:, :, 0] - top_left[:, :, 2]) < 25.0)
    )
    cy = top_left.shape[0] // 2
    cx = top_left.shape[1] // 2

    def _contiguous_span(line_mask: np.ndarray, center_idx: int) -> int:
        assert bool(line_mask[center_idx]), "Expected rendered cylinder at panel center"
        lo = center_idx
        while lo > 0 and line_mask[lo - 1]:
            lo -= 1
        hi = center_idx
        while hi + 1 < len(line_mask) and line_mask[hi + 1]:
            hi += 1
        return hi - lo

    w_px = float(_contiguous_span(bright[cy, :], cx))
    h_px = float(_contiguous_span(bright[:, cx], cy))
    assert w_px > 100 and h_px > 100
    aspect = w_px / max(h_px, 1.0)
    assert 0.96 <= aspect <= 1.04, (
        f"Expected 1:1 circle on Sheet 2 Top view, got aspect={aspect:.3f}"
    )

    # L4 regression: <0.5 mm thin parts generate valid Sheet 3 sections without z_max overshoot
    thin_proj = create_project(
        slug="thin-shim",
        goal="Verify thin <0.5 mm part z-slice bounds",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    thin_iter = next_iteration(thin_proj, summary="0.4 mm shim", repo_root=tmp_path)
    shim = bd.Box(30.0, 20.0, 0.4, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    export_iteration_artifacts(shim, thin_iter, material="pla_basic")
    thin_manifest = generate_render_pack(thin_proj, "v001", repo_root=tmp_path, backend="python")
    assert len(thin_manifest.sheets) == 4
    _verify_diagnostic_png(
        thin_iter / IterationFiles.RENDERS_DIR / IterationFiles.SHEET3_SECTIONS
    )


def test_render_pack_respects_locked_iteration(tmp_path: Path) -> None:
    proj_dir = create_project(
        slug="locked-render",
        goal="Ensure render_pack cannot overwrite a LOCKED iteration",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Locked box", repo_root=tmp_path)
    export_iteration_artifacts(bd.Box(20, 20, 10), iter_dir, material="pla_basic")
    lock_iteration(proj_dir, "v001", reason="Frozen baseline")

    with pytest.raises(LockViolationError):
        generate_render_pack(proj_dir, "v001", repo_root=tmp_path, backend="python")
