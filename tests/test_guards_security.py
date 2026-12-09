"""Adversarial security & safety guard tests for Stage M2.

Covers:
1. lock_guard.py: traversal, external/internal/dangling symlinks, parent delete, corrupt state
2. review_guard.py: fail-closed PASS rejection on missing/failed QA, SHA-256 tamper,
   missing/fake PNG renders, slicer availability, VQA failures, and locked iterations
3. circuit_breaker.py: max 3 attempts, A -> B -> A oscillation, monotonic degradation rollback
4. print_guard.py: 1-byte plate.gcode.3mf tamper after staging, checklist bypasses,
   printer/nozzle/plate/HMS mismatches, AND >48 C AMS 2 Pro PLA-melt / power / rotate interlocks
5. keychain.py: secret redaction and zero workspace file leakage
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from harness.config import IterationFiles, ProjectFiles
from harness.contracts import (
    AmsTrayInfo,
    CriticReviewRecord,
    FilamentUsage,
    GeometryQAReport,
    HmsAlert,
    MaterialId,
    PrintChecklistAck,
    PrinterConnectionMode,
    PrinterRunState,
    PrinterTelemetrySnapshot,
    ReviewEvidenceHashes,
    ReviewVerdict,
    Severity,
    SlicerQAReport,
    VqaCheckItem,
)
from harness.guards import (
    CircuitBreaker,
    LockViolationError,
    PrintGuardError,
    ReviewGuardError,
    assert_path_unlocked,
    check_path_lock,
    compute_state_hash,
    evaluate_pre_tool_lock,
    log_review,
    stage_ams_dry,
    stage_print_job,
    validate_ams_drying,
    verify_print_execution,
)
from harness.printer import (
    InMemoryCredentialStore,
    MacOSKeychainStore,
    PrinterCredentials,
    default_p2s_ams_trays,
)
from harness.project import (
    create_project,
    lock_iteration,
    next_iteration,
    sha256_file,
)


def _write_real_png(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 32), color=(40, 120, 200))
    img.save(path, format="PNG")
    return sha256_file(path)


def _populate_valid_iteration(
    project_dir: Path,
    iter_dir: Path,
    *,
    include_slice: bool = True,
    material: str = MaterialId.PLA_BASIC,
) -> dict[str, Any]:
    """Create a complete valid set of Tier 1, Tier 2, and Render artifacts for ``iter_dir``."""
    model_path = iter_dir / IterationFiles.MODEL_3MF
    model_path.write_bytes(b"PK\x03\x04valid-3mf-payload-v1")
    model_sha = sha256_file(model_path)

    geom = GeometryQAReport(
        ok=True,
        status="pass",
        material=material,
        part_materials=[material],
        model_path=f"iterations/{iter_dir.name}/{IterationFiles.MODEL_3MF}",
        model_sha256=model_sha,
        bbox_mm=(40.0, 30.0, 20.0),
        volume_cm3=10.5,
        triangle_count=512,
    )
    geom_path = iter_dir / IterationFiles.QA_GEOMETRY
    geom_path.write_text(geom.model_dump_json(indent=2), encoding="utf-8")
    geom_sha = sha256_file(geom_path)

    render_path = iter_dir / IterationFiles.RENDERS_DIR / IterationFiles.SHEET1_ISO
    render_sha = _write_real_png(render_path)

    plate_sha: str | None = None
    slice_sha: str | None = None
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
    if include_slice:
        plate_path.write_bytes(b"PK\x03\x04valid-sliced-gcode-3mf-payload")
        plate_sha = sha256_file(plate_path)
        slice_report = SlicerQAReport(
            ok=True,
            status="pass",
            slicer_version="02.09.02.62",
            plate_path=f"iterations/{iter_dir.name}/{IterationFiles.PLATE_GCODE_3MF}",
            plate_sha256=plate_sha,
            model_sha256=model_sha,
            estimated_time_s=1800,
            layer_count=100,
            total_weight_g=16.0,
            total_flush_g=1.0,
            flush_ratio=0.0625,
            filament_usage=[
                FilamentUsage(
                    slot=1 if material == MaterialId.PLA_BASIC else 4,
                    material="PLA",
                    used_g=16.0,
                )
            ],
        )
        slice_path = iter_dir / IterationFiles.QA_SLICE
        slice_path.write_text(slice_report.model_dump_json(indent=2), encoding="utf-8")
        slice_sha = sha256_file(slice_path)

    return {
        "model_path": model_path,
        "model_sha": model_sha,
        "geom_path": geom_path,
        "geom_sha": geom_sha,
        "render_path": render_path,
        "render_sha": render_sha,
        "plate_path": plate_path,
        "plate_sha": plate_sha,
        "slice_sha": slice_sha,
    }


def _full_checklist() -> PrintChecklistAck:
    return PrintChecklistAck(
        bed_clear_confirmed=True,
        plate_clean_and_correct=True,
        material_and_ventilation_ok=True,
        nozzle_and_preview_verified=True,
    )


def _idle_telemetry(**overrides: Any) -> PrinterTelemetrySnapshot:
    base: dict[str, Any] = {
        "mode": PrinterConnectionMode.MOCK,
        "online": True,
        "state": PrinterRunState.IDLE,
        "nozzle_diameter_mm": 0.4,
        "nozzle_temp_c": 26.0,
        "plate_type": "textured_pei",
        "chamber_light_on": True,
        "ams_humidity_pct": 22,
        "ams_trays": default_p2s_ams_trays(),
        "has_external_24v_adapter": False,
    }
    base.update(overrides)
    return PrinterTelemetrySnapshot(**base)


# ---------------------------------------------------------------------------
# 1. Adversarial lock_guard.py tests (symlinks, traversal, corrupt state)
# ---------------------------------------------------------------------------
def test_lock_guard_blocks_direct_traversal_symlinks_and_corrupt_state(tmp_path: Path) -> None:
    proj_dir = create_project(
        slug="lock-security",
        goal="Adversarial lock guard testing",
        projects_dir=tmp_path / "projects",
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="Initial", repo_root=tmp_path)
    (v1 / IterationFiles.MODEL_PY).write_text("print('v1')\n", encoding="utf-8")
    lock_iteration(proj_dir, "v001", reason="Frozen geometry")
    v2 = next_iteration(proj_dir, summary="Next unlocked", repo_root=tmp_path)

    # 1. Direct write inside locked iteration -> DENIED
    with pytest.raises(LockViolationError):
        assert_path_unlocked(v1 / IterationFiles.MODEL_PY)

    # 2. Relative .. traversal from unlocked v002 into locked v001 -> DENIED
    traversal_path = v2 / ".." / "v001" / IterationFiles.MODEL_PY
    res_trav = check_path_lock(traversal_path)
    assert res_trav.allowed is False and res_trav.locked is True

    # 3. External file symlink pointing to locked v001/model.py -> DENIED (no project_dir!)
    ext_file_link = tmp_path / "innocent_link.py"
    ext_file_link.symlink_to(v1 / IterationFiles.MODEL_PY)
    res_ext_file = check_path_lock(ext_file_link)
    assert res_ext_file.allowed is False and res_ext_file.locked is True

    # 4. External directory symlink pointing to locked v001/, targeting new child file -> DENIED
    ext_dir_link = tmp_path / "innocent_dir"
    ext_dir_link.symlink_to(v1)
    res_ext_dir = check_path_lock(ext_dir_link / "sneaky_new_file.py")
    assert res_ext_dir.allowed is False and res_ext_dir.locked is True

    # 5. Internal symlink inside unlocked v002 pointing into locked v001 -> DENIED
    inner_link = v2 / "bridge_to_v1.py"
    inner_link.symlink_to(Path("..") / "v001" / IterationFiles.MODEL_PY)
    res_inner = check_path_lock(inner_link)
    assert res_inner.allowed is False and res_inner.locked is True

    # 6. Dangling symlink pointing to non-existent file inside locked v001 -> DENIED
    dangling_link = tmp_path / "dangling_into_v1.py"
    dangling_link.symlink_to(v1 / "future_file.py")
    res_dangling = check_path_lock(dangling_link)
    assert res_dangling.allowed is False and res_dangling.locked is True

    # 7. Parent deletion check (for_delete=True) blocks deleting iterations/ -> DENIED
    res_del_parent = check_path_lock(proj_dir / ProjectFiles.ITERATIONS_DIR, for_delete=True)
    assert res_del_parent.allowed is False and res_del_parent.locked is True

    # 7b. macOS APFS case-insensitive bypass (ITERATIONS/V001/MODEL.PY) -> DENIED
    res_case = check_path_lock(proj_dir / "ITERATIONS" / "V001" / "MODEL.PY")
    assert res_case.allowed is False and res_case.locked is True

    # 7c. Project-relative path passed alongside explicit project_dir -> DENIED
    res_proj_rel = check_path_lock("iterations/v001/model.py", project_dir=proj_dir)
    assert res_proj_rel.allowed is False and res_proj_rel.locked is True

    # 7d. B6: Symlink INSIDE locked v001 pointing OUTSIDE project (relative + project_dir) -> DENIED
    outside_file = tmp_path / "outside_target.py"
    outside_file.write_text("# external\n", encoding="utf-8")
    escape_file_link = v1 / "escape.py"
    escape_file_link.symlink_to(outside_file)
    res_escape_rel = check_path_lock("iterations/v001/escape.py", project_dir=proj_dir)
    assert res_escape_rel.allowed is False and res_escape_rel.locked is True

    # 7e. B6: Directory symlink INSIDE locked v001 pointing OUTSIDE, targeting child -> DENIED
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    escape_dir_link = v1 / "sub"
    escape_dir_link.symlink_to(outside_dir)
    res_escape_child = check_path_lock(v1 / "sub" / "child.py")
    assert res_escape_child.allowed is False and res_escape_child.locked is True

    # 8. Unlocked v002 file -> ALLOWED
    res_v2 = check_path_lock(v2 / IterationFiles.MODEL_PY)
    assert res_v2.allowed is True and res_v2.locked is False

    # 9. PreToolUse camelCase evaluator helper (incl. old_path/new_path/for_delete)
    assert evaluate_pre_tool_lock({"Path": str(ext_file_link)})["decision"] == "deny"
    old_path_hook = evaluate_pre_tool_lock({"old_path": str(v1 / IterationFiles.MODEL_PY)})
    assert old_path_hook["decision"] == "deny"
    assert (
        evaluate_pre_tool_lock(
            {"Directory": str(proj_dir / ProjectFiles.ITERATIONS_DIR)}, for_delete=True
        )["decision"]
        == "deny"
    )
    v2_hook = evaluate_pre_tool_lock({"TargetFile": str(v2 / IterationFiles.MODEL_PY)})
    assert v2_hook["decision"] == "allow"

    # 10. Corrupt state.json -> FAIL CLOSED!
    (proj_dir / ProjectFiles.STATE).write_text("{corrupt json", encoding="utf-8")
    res_corrupt = check_path_lock(v2 / IterationFiles.MODEL_PY)
    assert res_corrupt.allowed is False and res_corrupt.locked is True
    assert "Corrupt" in res_corrupt.reason


# ---------------------------------------------------------------------------
# 2. Fail-closed review_guard.py tests
# ---------------------------------------------------------------------------
def test_review_guard_rejects_all_missing_failed_and_tampered_pass_cases(tmp_path: Path) -> None:
    proj_dir = create_project(
        slug="review-security",
        goal="Verify fail-closed critic review gate",
        projects_dir=tmp_path / "projects",
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="Test review", repo_root=tmp_path)
    art = _populate_valid_iteration(proj_dir, v1, include_slice=True)

    valid_pass = CriticReviewRecord(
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

    # Restore valid artifacts
    art = _populate_valid_iteration(proj_dir, v1, include_slice=True)
    valid_pass = valid_pass.model_copy(
        update={
            "evidence": ReviewEvidenceHashes(
                model_sha256=art["model_sha"],
                qa_geometry_sha256=art["geom_sha"],
                qa_slice_sha256=art["slice_sha"],
                plate_sha256=art["plate_sha"],
                render_sha256={IterationFiles.SHEET1_ISO: art["render_sha"]},
            )
        }
    )

    # Case C: Tampered model file (SHA-256 mismatch) -> REJECT
    art["model_path"].write_bytes(b"PK\x03\x04TAMPERED-1-BYTE")
    with pytest.raises(ReviewGuardError, match=r"tampered|mismatch"):
        log_review(proj_dir, valid_pass, slicer_available=True)

    # Restore model
    art = _populate_valid_iteration(proj_dir, v1, include_slice=True)
    valid_pass = valid_pass.model_copy(
        update={
            "evidence": ReviewEvidenceHashes(
                model_sha256=art["model_sha"],
                qa_geometry_sha256=art["geom_sha"],
                qa_slice_sha256=art["slice_sha"],
                plate_sha256=art["plate_sha"],
                render_sha256={IterationFiles.SHEET1_ISO: art["render_sha"]},
            )
        }
    )

    # Case D: Missing PNG render on disk -> REJECT
    art["render_path"].unlink()
    with pytest.raises(ReviewGuardError, match="PNG missing"):
        log_review(proj_dir, valid_pass, slicer_available=True)

    # Case E: Fake non-PNG text file AND 9-byte spoofed PNG signature (B5) -> REJECT
    for bad_png in (b"not a real png file at all", b"\x89PNG\r\n\x1a\nX"):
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

    # Case E2: Render path traversal escaping renders/ -> REJECT
    outside_png = tmp_path / "outside.png"
    outside_sha = _write_real_png(outside_png)
    traversal_png_pass = valid_pass.model_copy(
        update={
            "evidence": valid_pass.evidence.model_copy(
                update={"render_sha256": {"../../../outside.png": outside_sha}}
            )
        }
    )
    with pytest.raises(ReviewGuardError, match="PNG missing"):
        log_review(proj_dir, traversal_png_pass, slicer_available=True)

    # Restore real PNG
    art = _populate_valid_iteration(proj_dir, v1, include_slice=True)
    valid_pass = valid_pass.model_copy(
        update={
            "evidence": ReviewEvidenceHashes(
                model_sha256=art["model_sha"],
                qa_geometry_sha256=art["geom_sha"],
                qa_slice_sha256=art["slice_sha"],
                plate_sha256=art["plate_sha"],
                render_sha256={IterationFiles.SHEET1_ISO: art["render_sha"]},
            )
        }
    )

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
    (v1 / IterationFiles.QA_SLICE).unlink()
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

    # Case I: Full valid proof -> PASS succeeds!
    art = _populate_valid_iteration(proj_dir, v1, include_slice=True)
    final_pass = valid_pass.model_copy(
        update={
            "evidence": ReviewEvidenceHashes(
                model_sha256=art["model_sha"],
                qa_geometry_sha256=art["geom_sha"],
                qa_slice_sha256=art["slice_sha"],
                plate_sha256=art["plate_sha"],
                render_sha256={IterationFiles.SHEET1_ISO: art["render_sha"]},
            )
        }
    )
    saved = log_review(proj_dir, final_pass, slicer_available=True)
    assert saved.verdict is ReviewVerdict.PASS
    assert (v1 / IterationFiles.REVIEW_JSON).is_file()

    # Case J: Cannot overwrite review inside a LOCKED iteration
    lock_iteration(proj_dir, "v001", reason="Approved")
    with pytest.raises(LockViolationError):
        log_review(
            proj_dir,
            CriticReviewRecord(iteration="v001", verdict=ReviewVerdict.FAIL, summary="Overwrite"),
        )


# ---------------------------------------------------------------------------
# 3. Circuit Breaker tests (max 3 attempts, A -> B -> A oscillation, degradation)
# ---------------------------------------------------------------------------
def test_circuit_breaker_max_attempts_oscillation_and_degradation() -> None:
    # 1. Canonical hash stability across key order, defect order, float noise, and -0.0 (W5)
    h1 = compute_state_hash(
        {"b": 2.0, "a": 1.20001, "z": -0.0}, ["overhang", "thin_wall"], {"wall_mm": 0.41001}
    )
    h2 = compute_state_hash(
        {"a": 1.2, "b": 2.0, "z": 0.0}, ["thin_wall", "overhang"], {"wall_mm": 0.41}
    )
    assert h1 == h2

    # W5: Non-finite severity or metric values are rejected cleanly
    cb_nan = CircuitBreaker("demo", "nan_guard")
    with pytest.raises(ValueError, match="finite"):
        cb_nan.record_attempt(
            {"x": 1.0}, ["thin_wall"], {}, iteration="v001", defect_severity_score=float("nan")
        )
    with pytest.raises(ValueError, match="finite"):
        cb_nan.record_attempt(
            {"x": 1.0}, ["thin_wall"], {"hard_fail_count": float("inf")}, iteration="v001"
        )

    # 2. Hard max_attempts = 3 ceiling (improving slightly but still failing)
    cb_max = CircuitBreaker("demo", "wall_fix", max_attempts=3)
    d1 = cb_max.record_attempt(
        {"wall": 0.6}, ["thin_wall"], {"hard_fail_count": 3}, iteration="v001"
    )
    assert d1.tripped is False
    d2 = cb_max.record_attempt(
        {"wall": 0.8}, ["thin_wall"], {"hard_fail_count": 2}, iteration="v002"
    )
    assert d2.tripped is False
    d3 = cb_max.record_attempt(
        {"wall": 1.0}, ["thin_wall"], {"hard_fail_count": 1}, iteration="v003"
    )
    assert d3.tripped is True
    assert d3.reason == "max_attempts_exceeded"
    assert d3.best_iteration == "v003"
    assert d3.escalation is not None
    assert {opt.label for opt in d3.escalation.options} >= {"A", "B"}

    # 3. Oscillation A -> B -> A
    cb_osc = CircuitBreaker("demo", "fillet_loop", max_attempts=5)
    o1 = cb_osc.record_attempt({"fillet": 2.0}, ["thin_wall"], {"min_wall": 0.4}, iteration="v001")
    o2 = cb_osc.record_attempt(
        {"fillet": 0.5}, ["overhang"], {"overhang_deg": 60.0}, iteration="v002"
    )
    o3 = cb_osc.record_attempt(
        {"fillet": 2.00001}, ["thin_wall"], {"min_wall": 0.4}, iteration="v003"
    )
    assert o1.tripped is False and o2.tripped is False
    assert o3.tripped is True
    assert o3.reason == "oscillation_detected"
    assert o3.escalation is not None
    assert o3.escalation.state_hashes[0] == o3.escalation.state_hashes[2]

    # 4. Monotonic degradation (2 consecutive worsening edits -> rollback to best snapshot v001)
    cb_deg = CircuitBreaker("demo", "overhang_fix", max_attempts=5)
    g1 = cb_deg.record_attempt(
        {"angle": 45}, ["overhang"], {"high_risk_overhang_area_mm2": 5.0},
        iteration="v001", defect_severity_score=15.0,
    )
    g2 = cb_deg.record_attempt(
        {"angle": 50}, ["overhang"], {"high_risk_overhang_area_mm2": 20.0},
        iteration="v002", defect_severity_score=30.0,
    )
    g3 = cb_deg.record_attempt(
        {"angle": 55}, ["overhang", "floating_island"], {"high_risk_overhang_area_mm2": 50.0},
        iteration="v003", defect_severity_score=65.0,
    )
    assert g1.tripped is False and g2.tripped is False
    assert g3.tripped is True
    assert g3.reason == "monotonic_degradation"
    assert g3.rollback_recommended is True
    assert g3.best_iteration == "v001"
    assert g3.escalation is not None
    assert g3.escalation.best_iteration == "v001"
    assert len(g3.escalation.options) >= 2


# ---------------------------------------------------------------------------
# 4. Adversarial print_guard.py tests (1-byte tamper + AMS >48 C melt interlocks)
# ---------------------------------------------------------------------------
def test_print_guard_blocks_one_byte_plate_tamper_and_preflight_violations(tmp_path: Path) -> None:
    proj_dir = create_project(
        slug="tamper-test",
        goal="Adversarial SHA-256 print guard check",
        projects_dir=tmp_path / "projects",
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="Verified print", repo_root=tmp_path)
    art = _populate_valid_iteration(proj_dir, v1, include_slice=True, material=MaterialId.PETG_CF)

    # Log valid Tier 3 PASS review
    log_review(
        proj_dir,
        CriticReviewRecord(
            iteration="v001",
            verdict=ReviewVerdict.PASS,
            summary="Verified PETG-CF bracket",
            evidence=ReviewEvidenceHashes(
                model_sha256=art["model_sha"],
                qa_geometry_sha256=art["geom_sha"],
                qa_slice_sha256=art["slice_sha"],
                plate_sha256=art["plate_sha"],
                render_sha256={IterationFiles.SHEET1_ISO: art["render_sha"]},
            ),
        ),
        slicer_available=True,
    )

    ticket = stage_print_job(proj_dir, "v001", {"material_ids": [MaterialId.PETG_CF]})
    assert ticket.ticket_id == "p001"
    assert ticket.plate_sha256 == art["plate_sha"]
    assert "15 m²" in ticket.air_quality_advisory
    assert "wet-sand outdoors" in ticket.air_quality_advisory

    # Happy path passes
    ok_res = verify_print_execution(ticket, art["plate_path"], _full_checklist(), _idle_telemetry())
    assert ok_res.allowed is True

    # ADVERSARIAL 1: Modify plate.gcode.3mf by 1 single byte after staging -> HARD BLOCK!
    original_bytes = art["plate_path"].read_bytes()
    tampered_bytes = original_bytes[:-1] + bytes([original_bytes[-1] ^ 0x01])
    art["plate_path"].write_bytes(tampered_bytes)
    tamper_res = verify_print_execution(
        ticket, art["plate_path"], _full_checklist(), _idle_telemetry()
    )
    assert tamper_res.allowed is False
    assert any("SHA-256 mismatch" in r for r in tamper_res.reasons)

    # Restore exact plate bytes
    art["plate_path"].write_bytes(original_bytes)

    # ADVERSARIAL 2: Partial checklist (any 1 of 4 unchecked) -> BLOCKED
    for field in (
        "bed_clear_confirmed",
        "plate_clean_and_correct",
        "material_and_ventilation_ok",
        "nozzle_and_preview_verified",
    ):
        partial_ack = _full_checklist().model_copy(update={field: False})
        res = verify_print_execution(ticket, art["plate_path"], partial_ack, _idle_telemetry())
        assert res.allowed is False
        assert any(field in r for r in res.reasons)

    # ADVERSARIAL 3: Printer RUNNING, nozzle mismatch, plate mismatch, critical HMS -> BLOCKED
    busy_res = verify_print_execution(
        ticket, art["plate_path"], _full_checklist(), _idle_telemetry(state=PrinterRunState.RUNNING)
    )
    assert busy_res.allowed is False

    nozzle_res = verify_print_execution(
        ticket, art["plate_path"], _full_checklist(), _idle_telemetry(nozzle_diameter_mm=0.6)
    )
    assert nozzle_res.allowed is False

    plate_res = verify_print_execution(
        ticket, art["plate_path"], _full_checklist(), _idle_telemetry(plate_type="smooth_pei")
    )
    assert plate_res.allowed is False

    hms_res = verify_print_execution(
        ticket,
        art["plate_path"],
        _full_checklist(),
        _idle_telemetry(
            hms_alerts=[
                HmsAlert(
                    code="0300_0200_0001_0001",
                    module="mc",
                    severity=Severity.CRITICAL,
                    message="Thermal fault",
                )
            ]
        ),
    )
    assert hms_res.allowed is False

    # Empty AMS telemetry while required_ams_slots=[4] -> FAIL CLOSED!
    missing_ams_res = verify_print_execution(
        ticket, art["plate_path"], _full_checklist(), _idle_telemetry(ams_trays=[])
    )
    assert missing_ams_res.allowed is False
    assert any("Required AMS slot" in r for r in missing_ams_res.reasons)

    # ADVERSARIAL 4: Staging monolithic mixed PLA + PETG-CF -> BLOCKED
    with pytest.raises(PrintGuardError, match="Incompatible materials"):
        stage_print_job(
            proj_dir,
            "v001",
            {"material_ids": [MaterialId.PLA_BASIC, MaterialId.PETG_CF]},
        )

    # ADVERSARIAL 5 (W2): verify_print_execution blocks FAIL tier3 verdict and 0-byte plate
    failed_review_ticket = ticket.model_copy(update={"tier3_review_verdict": ReviewVerdict.FAIL})
    assert (
        verify_print_execution(
            failed_review_ticket, art["plate_path"], _full_checklist(), _idle_telemetry()
        ).allowed
        is False
    )
    assert (
        verify_print_execution(
            ticket, art["plate_path"], _full_checklist(), _idle_telemetry(), plate_bytes=b""
        ).allowed
        is False
    )

    # ADVERSARIAL 6 (W2): stage_print_job rejects 0-byte plate, copied wrong-iteration review,
    # fake qa_geometry_sha256 in review, unbound qa-slice.json, and escaping geom.model_path
    v2 = next_iteration(proj_dir, summary="W2 adversarial staging", repo_root=tmp_path)
    art2 = _populate_valid_iteration(proj_dir, v2, include_slice=True)

    # 6a. 0-byte plate -> REJECT
    art2["plate_path"].write_bytes(b"")
    with pytest.raises(PrintGuardError, match=r"Empty \(0-byte\)"):
        stage_print_job(proj_dir, "v002", require_tier3_pass=False)

    # 6b. Copied review.json from another iteration + fake qa_geometry_sha256 -> REJECT
    art2 = _populate_valid_iteration(proj_dir, v2, include_slice=True)
    copied_review = CriticReviewRecord(
        iteration="v001",
        verdict=ReviewVerdict.PASS,
        summary="Copied from v001",
        evidence=ReviewEvidenceHashes(
            model_sha256=art2["model_sha"],
            qa_geometry_sha256="0" * 64,
            qa_slice_sha256="0" * 64,
            render_sha256={IterationFiles.SHEET1_ISO: art2["render_sha"]},
        ),
    )
    (v2 / IterationFiles.REVIEW_JSON).write_text(
        copied_review.model_dump_json(indent=2), encoding="utf-8"
    )
    with pytest.raises(PrintGuardError, match="iteration mismatch"):
        stage_print_job(proj_dir, "v002", require_tier3_pass=True)

    # 6c. Escaping geom.model_path must NOT fall back to default model.3mf -> REJECT
    bad_geom = GeometryQAReport(
        ok=True,
        status="pass",
        model_path="../../outside.3mf",
        model_sha256=art2["model_sha"],
        bbox_mm=(40.0, 30.0, 20.0),
    )
    (v2 / IterationFiles.QA_GEOMETRY).write_text(
        bad_geom.model_dump_json(indent=2), encoding="utf-8"
    )
    with pytest.raises(PrintGuardError, match="escapes v002"):
        stage_print_job(proj_dir, "v002", require_tier3_pass=False)


def test_validate_ams_drying_hard_blocks_pla_melt_power_and_rotation() -> None:
    default_trays = default_p2s_ams_trays()  # 3x PLA Basic + 1x PETG-CF
    petg_only_trays = [
        AmsTrayInfo(slot=1, present=False),
        AmsTrayInfo(slot=2, present=False),
        AmsTrayInfo(slot=3, present=False),
        AmsTrayInfo(slot=4, present=True, material_type="PETG-CF", tray_sub_brands="PETG-CF"),
    ]
    unknown_spool_trays = [
        AmsTrayInfo(slot=1, present=True, material_type=""),  # non-RFID unknown spool!
        AmsTrayInfo(slot=4, present=True, material_type="PETG-CF"),
    ]
    tpu_trays = [
        AmsTrayInfo(slot=2, present=True, material_type="TPU", tray_sub_brands="TPU 95A"),
    ]

    # 1. 65 C with PLA in slot 1 -> HARD BLOCK (even if human mistakenly clicks confirmed!)
    res_pla = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=default_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_pla.allowed is False
    assert any("Slot 1" in r and "HARD BLOCK" in r for r in res_pla.reasons)

    # 2. 65 C with TPU in slot 2 -> HARD BLOCK
    res_tpu = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=tpu_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_tpu.allowed is False

    # 3. 65 C with unknown/non-RFID spool loaded -> HARD BLOCK
    res_unknown = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=unknown_spool_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_unknown.allowed is False
    assert any("unknown material" in r for r in res_unknown.reasons)

    # 4. 65 C with EMPTY slots, BUT human_pla_removed_confirmed=False -> HARD BLOCK!
    res_unconfirmed = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=[],
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_unconfirmed.allowed is False
    assert any("human_pla_removed_confirmed=True" in r for r in res_unconfirmed.reasons)

    # 5. 65 C with ONLY PETG-CF AND human_pla_removed_confirmed=True AND IDLE -> ALLOWED!
    res_petg_ok = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=petg_only_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
        rotate_tray=True,
    )
    assert res_petg_ok.allowed is True

    # 6. 45 C routine dry with all 4 spools (including PLA) while IDLE -> ALLOWED!
    res_45_ok = validate_ams_drying(
        temp_c=45.0,
        duration_h=8.0,
        trays=default_trays,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_45_ok.allowed is True

    # 7. Drying while RUNNING without external 24V/4A adapter -> HARD BLOCK!
    res_no_adapter = validate_ams_drying(
        temp_c=45.0,
        duration_h=6.0,
        trays=default_trays,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.RUNNING,
    )
    assert res_no_adapter.allowed is False
    assert any("24V/4A" in r for r in res_no_adapter.reasons)

    # 8. Drying while RUNNING WITH 24V/4A adapter and rotate_tray=True -> HARD BLOCK!
    res_rotate = validate_ams_drying(
        temp_c=45.0,
        duration_h=6.0,
        trays=default_trays,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=True,
        printer_state=PrinterRunState.RUNNING,
        rotate_tray=True,
    )
    assert res_rotate.allowed is False
    assert any("rotate_tray" in r for r in res_rotate.reasons)

    # 9. Drying while RUNNING WITH 24V/4A adapter and rotate_tray=False at 45 C -> ALLOWED!
    res_running_ok = validate_ams_drying(
        temp_c=45.0,
        duration_h=6.0,
        trays=default_trays,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=True,
        printer_state=PrinterRunState.RUNNING,
        rotate_tray=False,
    )
    assert res_running_ok.allowed is True

    # 10. Stage ticket helper enforces requires_pla_removal=True for >48 C
    staged_dry = stage_ams_dry("petg_cf", temp_c=65.0, duration_h=8.0)
    assert staged_dry.requires_pla_removal is True
    assert staged_dry.human_pla_removed_confirmed is False

    # 11. NaN / Inf / None / string inputs on temp_c & duration_h -> HARD BLOCK (no TypeError!)
    for bad_temp in (float("nan"), float("inf"), None, "65"):
        res_bad = validate_ams_drying(
            temp_c=bad_temp,  # type: ignore[arg-type]
            duration_h=8.0,
            trays=default_trays,
            human_pla_removed_confirmed=True,
            has_external_24v_adapter=True,
            printer_state=PrinterRunState.IDLE,
        )
        assert res_bad.allowed is False

    res_nan_dur = validate_ams_drying(
        temp_c=45.0,
        duration_h=float("nan"),
        trays=default_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=True,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_nan_dur.allowed is False

    # 12. B2: Non-bool truthy bypasses (rotate_tray=1, has_external_24v_adapter="false") -> BLOCK
    res_rot_int = validate_ams_drying(
        temp_c=45.0,
        duration_h=6.0,
        trays=default_trays,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=True,
        printer_state=PrinterRunState.RUNNING,
        rotate_tray=1,  # type: ignore[arg-type]
    )
    assert res_rot_int.allowed is False
    assert any("rotate_tray" in r for r in res_rot_int.reasons)

    res_str_adapter = validate_ams_drying(
        temp_c=45.0,
        duration_h=6.0,
        trays=default_trays,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter="false",  # type: ignore[arg-type]
        printer_state=PrinterRunState.RUNNING,
        rotate_tray=False,
    )
    assert res_str_adapter.allowed is False
    assert any("24V/4A" in r for r in res_str_adapter.reasons)

    # 13. B2: Generic/Generic unidentified spool BLOCKED at 65 C; Generic PETG ALLOWED w/ confirm
    generic_only_trays = [
        AmsTrayInfo(slot=1, present=True, material_type="Generic", tray_sub_brands="Generic"),
    ]
    res_generic_block = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=generic_only_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_generic_block.allowed is False

    generic_petg_trays = [
        AmsTrayInfo(slot=4, present=True, material_type="PETG", tray_sub_brands="Generic PETG"),
    ]
    res_generic_petg = validate_ams_drying(
        temp_c=65.0,
        duration_h=8.0,
        trays=generic_petg_trays,
        human_pla_removed_confirmed=True,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_generic_petg.allowed is True

    # 14. N3: Boundary 48.0 C allowed vs 48.01 C blocked with precise formatting & empty-tray warn
    res_48 = validate_ams_drying(
        temp_c=48.0,
        duration_h=6.0,
        trays=default_trays,
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_48.allowed is True

    res_4801 = validate_ams_drying(
        temp_c=48.01,
        duration_h=6.0,
        trays=[],
        human_pla_removed_confirmed=False,
        has_external_24v_adapter=False,
        printer_state=PrinterRunState.IDLE,
    )
    assert res_4801.allowed is False
    assert any("48.01" in r for r in res_4801.reasons)
    assert any("No AMS tray telemetry" in w for w in res_4801.warnings)


# ---------------------------------------------------------------------------
# 5. Keychain secret isolation & zero workspace leakage
# ---------------------------------------------------------------------------
class _FakeKeyringBackend:
    def __init__(self) -> None:
        self.data: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        return self.data.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self.data[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self.data.pop((service_name, username), None)


def test_keychain_never_writes_access_code_to_project_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    secret_code = "SUPERSECRET_LAN_98765432"
    creds = PrinterCredentials(ip="192.168.1.77", serial="01P00A123456789", access_code=secret_code)

    # Repr / str / redacted_dict must NEVER contain the access code
    assert secret_code not in repr(creds)
    assert secret_code not in str(creds)
    assert creds.redacted_dict()["access_code"] == "***"

    # Exercise both InMemoryCredentialStore and MacOSKeychainStore (with non-interactive backend)
    mem_store = InMemoryCredentialStore()
    mem_store.set_credentials(creds)
    assert mem_store.has_credentials() is True
    loaded_mem = mem_store.get_credentials()
    assert loaded_mem is not None and loaded_mem.access_code == secret_code
    mem_store.delete_credentials()
    assert mem_store.has_credentials() is False

    fake_kr = _FakeKeyringBackend()
    kc_store = MacOSKeychainStore(backend=fake_kr)
    kc_store.set_credentials(creds)
    assert kc_store.service_name == "com.3d-harness.bambu-p2s"
    loaded_kc = kc_store.get_credentials()
    assert loaded_kc is not None and loaded_kc.access_code == secret_code
    kc_store.delete_credentials()
    assert kc_store.get_credentials() is None

    # Verify ZERO files were created in tmp_path containing the secret!
    for file_path in tmp_path.rglob("*"):
        if file_path.is_file():
            raw = file_path.read_bytes()
            assert secret_code.encode("utf-8") not in raw
            assert hashlib.sha256(secret_code.encode()).hexdigest().encode() not in raw
