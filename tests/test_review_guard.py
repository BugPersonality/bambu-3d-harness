"""Fail-closed review_guard tests (missing/failed QA, SHA-256 tamper, spoofed PNGs, locks)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from harness.config import IterationFiles
from harness.contracts import (
    CriticReviewRecord,
    GeometryQAReport,
    ReviewEvidenceHashes,
    ReviewVerdict,
    SlicerQAReport,
    VqaCheckItem,
)
from harness.guards import LockViolationError, ReviewGuardError, log_review
from harness.project import create_project, lock_iteration, next_iteration, sha256_file
from tests.factories import populate_valid_iteration, write_real_png


def _make_valid_pass_record(art: dict[str, Any]) -> CriticReviewRecord:
    return CriticReviewRecord(
        iteration="v001",
        verdict=ReviewVerdict.PASS,
        summary="All checks verified.",
        vqa_checks=[
            VqaCheckItem(
                question="Are walls >= 1.2 mm?",
                expected=">= 1.2 mm",
                observed="1.6 mm on sheet2",
                status="PASS",
            )
        ],
        evidence=ReviewEvidenceHashes(
            model_sha256=art["model_sha"],
            qa_geometry_sha256=art["geom_sha"],
            qa_slice_sha256=art["slice_sha"],
            plate_sha256=art["plate_sha"],
            render_sha256={IterationFiles.SHEET1_ISO: art["render_sha"]},
        ),
    )


@pytest.fixture
def review_iteration(tmp_path: Path) -> tuple[Path, Path, dict[str, Any], CriticReviewRecord]:
    proj_dir = create_project(
        slug="review-security",
        goal="Verify fail-closed critic review gate",
        projects_dir=tmp_path / "projects",
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="Test review", repo_root=tmp_path)
    art = populate_valid_iteration(proj_dir, v1, include_slice=True)
    return proj_dir, v1, art, _make_valid_pass_record(art)


def test_review_guard_rejects_missing_or_failed_geometry_and_tampered_model(
    review_iteration: tuple[Path, Path, dict[str, Any], CriticReviewRecord],
) -> None:
    proj_dir, v1, art, valid_pass = review_iteration

    # Case A: Missing qa-geometry.json -> REJECT
    (v1 / IterationFiles.QA_GEOMETRY).unlink()
    with pytest.raises(ReviewGuardError, match=r"Missing qa-geometry\.json"):
        log_review(proj_dir, valid_pass, slicer_available=True)

    # Case B: qa-geometry.json has ok=False -> REJECT
    failed_geom = GeometryQAReport(
        ok=False,
        status="fail",
        model_path=f"iterations/v001/{IterationFiles.MODEL_3MF}",
        model_sha256=art["model_sha"],
        bbox_mm=(40.0, 30.0, 20.0),
    )
    geom_path = v1 / IterationFiles.QA_GEOMETRY
    geom_path.write_text(failed_geom.model_dump_json(indent=2), encoding="utf-8")
    pass_with_failed_geom = valid_pass.model_copy(
        update={
            "evidence": valid_pass.evidence.model_copy(
                update={"qa_geometry_sha256": sha256_file(geom_path)}
            )
        }
    )
    with pytest.raises(ReviewGuardError, match="ok=False"):
        log_review(proj_dir, pass_with_failed_geom, slicer_available=True)

    # Restore valid artifacts & test Case C: Tampered model file (SHA-256 mismatch) -> REJECT
    art = populate_valid_iteration(proj_dir, v1, include_slice=True)
    fresh_pass = _make_valid_pass_record(art)
    art["model_path"].write_bytes(b"PK\x03\x04TAMPERED-1-BYTE")
    with pytest.raises(ReviewGuardError, match=r"tampered|mismatch"):
        log_review(proj_dir, fresh_pass, slicer_available=True)


@pytest.mark.parametrize(
    "bad_png",
    [
        b"not a real png file at all",
        b"\x89PNG\r\n\x1a\nX",
    ],
    ids=["plain_text", "truncated_png_header"],
)
def test_review_guard_rejects_spoofed_png_renders(
    review_iteration: tuple[Path, Path, dict[str, Any], CriticReviewRecord],
    bad_png: bytes,
) -> None:
    proj_dir, _v1, art, valid_pass = review_iteration

    art["render_path"].write_bytes(bad_png)
    fake_png_sha = sha256_file(art["render_path"])
    fake_png_pass = valid_pass.model_copy(
        update={
            "evidence": valid_pass.evidence.model_copy(
                update={"render_sha256": {IterationFiles.SHEET1_ISO: fake_png_sha}}
            )
        }
    )
    with pytest.raises(ReviewGuardError, match="not a valid PNG"):
        log_review(proj_dir, fake_png_pass, slicer_available=True)


def test_review_guard_rejects_missing_and_traversing_renders(
    tmp_path: Path,
    review_iteration: tuple[Path, Path, dict[str, Any], CriticReviewRecord],
) -> None:
    proj_dir, _v1, art, valid_pass = review_iteration

    # Case D: Missing PNG render on disk -> REJECT
    art["render_path"].unlink()
    with pytest.raises(ReviewGuardError, match="PNG missing"):
        log_review(proj_dir, valid_pass, slicer_available=True)

    # Case E2: Render path traversal escaping renders/ -> REJECT
    outside_png = tmp_path / "outside.png"
    outside_sha = write_real_png(outside_png)
    traversal_png_pass = valid_pass.model_copy(
        update={
            "evidence": valid_pass.evidence.model_copy(
                update={"render_sha256": {"../../../outside.png": outside_sha}}
            )
        }
    )
    with pytest.raises(ReviewGuardError, match="PNG missing"):
        log_review(proj_dir, traversal_png_pass, slicer_available=True)


def test_review_guard_rejects_slicer_and_vqa_violations(
    review_iteration: tuple[Path, Path, dict[str, Any], CriticReviewRecord],
) -> None:
    proj_dir, v1, _art, valid_pass = review_iteration

    # Case F0 (B5): Unbound qa-slice.json (missing model_sha256 / plate_sha256) -> REJECT
    unbound_slice = SlicerQAReport(ok=True, status="pass")
    slice_path = v1 / IterationFiles.QA_SLICE
    slice_path.write_text(unbound_slice.model_dump_json(indent=2), encoding="utf-8")
    unbound_pass = valid_pass.model_copy(
        update={
            "evidence": valid_pass.evidence.model_copy(
                update={"qa_slice_sha256": sha256_file(slice_path), "plate_sha256": None}
            )
        }
    )
    with pytest.raises(ReviewGuardError, match="missing model_sha256"):
        log_review(proj_dir, unbound_pass, slicer_available=True)

    # Case F: Slicer available but qa-slice.json missing -> REJECT
    slice_path.unlink()
    with pytest.raises(ReviewGuardError, match=r"Missing qa-slice\.json"):
        log_review(proj_dir, valid_pass, slicer_available=True)

    # Case G: Slicer unavailable WITHOUT explicit acknowledgement -> REJECT
    with pytest.raises(ReviewGuardError, match="slicer_unavailable_acknowledged"):
        log_review(proj_dir, valid_pass, slicer_available=False)

    # Case H: Unresolved OCCLUDED VQA check -> REJECT
    occluded_pass = valid_pass.model_copy(
        update={
            "slicer_unavailable_acknowledged": True,
            "vqa_checks": [
                VqaCheckItem(
                    question="Is internal boss clear?",
                    expected="clear",
                    observed="hidden in render",
                    status="OCCLUDED",
                )
            ],
        }
    )
    with pytest.raises(ReviewGuardError, match="non-PASS VQA"):
        log_review(proj_dir, occluded_pass, slicer_available=False)


def test_review_guard_accepts_full_proof_and_blocks_locked_overwrite(
    review_iteration: tuple[Path, Path, dict[str, Any], CriticReviewRecord],
) -> None:
    proj_dir, v1, _art, valid_pass = review_iteration

    # Case I: Full valid proof -> PASS succeeds!
    saved = log_review(proj_dir, valid_pass, slicer_available=True)
    assert saved.verdict is ReviewVerdict.PASS
    assert (v1 / IterationFiles.REVIEW_JSON).is_file()

    # Case J: Cannot overwrite review inside a LOCKED iteration
    lock_iteration(proj_dir, "v001", reason="Approved")
    with pytest.raises(LockViolationError):
        log_review(
            proj_dir,
            CriticReviewRecord(iteration="v001", verdict=ReviewVerdict.FAIL, summary="Overwrite"),
        )
