"""Direct unit tests for ``harness.guards._artifact_proofs``."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from harness.config import IterationFiles
from harness.contracts import FilamentUsage, GeometryQAReport, MaterialId, SlicerQAReport
from harness.guards._artifact_proofs import (
    is_single_plate_archive,
    resolve_contained,
    resolve_iter_artifact,
    resolve_model_file,
    verify_geometry_qa_artifact,
    verify_png_file_proof,
    verify_slicer_qa_artifact,
)
from harness.io_atomic import sha256_file
from harness.project import create_project, next_iteration
from tests.factories import write_real_png


def _setup_iter(tmp_path: Path) -> tuple[Path, Path]:
    proj_dir = create_project(
        slug="proofs-unit",
        goal="Unit test shared fail-closed artifact proofs",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="v001", repo_root=tmp_path)
    return proj_dir, iter_dir


@pytest.mark.parametrize(
    ("programs", "expected"),
    [
        ({"plate_1.gcode": "program"}, True),
        ({"plate_1.gcode": ""}, False),
        ({"plate_2.gcode": "only second"}, False),
        ({"plate_1.gcode": "first", "plate_2.gcode": "second"}, False),
        ({"plate_1.gcode": "first", "PLATE_1.GCODE": "duplicate"}, False),
    ],
)
def test_archive_must_address_exactly_one_program(
    tmp_path: Path, programs: dict[str, str], expected: bool
) -> None:
    plate = tmp_path / IterationFiles.PLATE_GCODE_3MF
    with zipfile.ZipFile(plate, "w") as archive:
        for name, program in programs.items():
            archive.writestr(f"Metadata/{name}", program)
    assert is_single_plate_archive(plate) is expected
    plate.write_bytes(b"truncated")
    assert not is_single_plate_archive(plate)


def test_resolve_contained_and_iter_artifact_block_escapes_symlinks_and_nuls(
    tmp_path: Path,
) -> None:
    proj_dir, iter_dir = _setup_iter(tmp_path)
    outside = tmp_path / "secret.3mf"
    outside.write_bytes(b"outside")

    escape_link = iter_dir / "link.3mf"
    escape_link.symlink_to(outside)

    assert resolve_contained(iter_dir, "") is None
    assert resolve_contained(iter_dir, "a\x00b") is None
    assert resolve_contained(iter_dir, "../../secret.3mf") is None
    assert resolve_contained(iter_dir, str(outside)) is None
    assert resolve_contained(iter_dir, "link.3mf") is None

    inner = iter_dir / "model.3mf"
    inner.write_bytes(b"inner")
    assert resolve_contained(iter_dir, "model.3mf") == inner.resolve()
    assert resolve_contained(iter_dir, str(inner)) == inner.resolve()

    assert resolve_iter_artifact(proj_dir, iter_dir, "iterations/v001/model.3mf") == inner.resolve()
    assert resolve_iter_artifact(proj_dir, iter_dir, "model.3mf") == inner.resolve()
    assert resolve_iter_artifact(proj_dir, iter_dir, "../../state.json") is None
    assert resolve_iter_artifact(proj_dir, iter_dir, str(proj_dir / "state.json")) is None
    assert resolve_iter_artifact(proj_dir, iter_dir, "iterations/v001/link.3mf") is None


def test_resolve_model_file_fail_closed_on_explicit_escape_and_fallback_order(
    tmp_path: Path,
) -> None:
    proj_dir, iter_dir = _setup_iter(tmp_path)
    stl = iter_dir / IterationFiles.MODEL_STL
    stl.write_bytes(b"stl")

    # Explicit escaping model_path MUST return None (never silently fall back to model.stl!)
    bad_geom = GeometryQAReport(
        ok=True,
        status="pass",
        model_path="../../outside.3mf",
        bbox_mm=(10.0, 10.0, 10.0),
    )
    assert resolve_model_file(proj_dir, iter_dir, bad_geom) is None

    # Empty model_path falls back in canonical priority order: 3mf -> step -> stl
    empty_geom = GeometryQAReport(ok=True, status="pass", model_path="", bbox_mm=(10.0, 10.0, 10.0))
    assert resolve_model_file(proj_dir, iter_dir, empty_geom) == stl
    step = iter_dir / IterationFiles.MODEL_STEP
    step.write_bytes(b"step")
    assert resolve_model_file(proj_dir, iter_dir, empty_geom) == step
    m3mf = iter_dir / IterationFiles.MODEL_3MF
    m3mf.write_bytes(b"3mf")
    assert resolve_model_file(proj_dir, iter_dir, empty_geom) == m3mf


def test_verify_geometry_qa_artifact_edge_and_step_cases(tmp_path: Path) -> None:
    proj_dir, iter_dir = _setup_iter(tmp_path)
    geom_path = iter_dir / IterationFiles.QA_GEOMETRY

    # 1. Missing qa-geometry.json
    p_missing = verify_geometry_qa_artifact(proj_dir, iter_dir, "v001")
    assert any("Missing qa-geometry.json" in r for r in p_missing.reasons)

    # 2. Non-UTF-8 / corrupt qa-geometry.json
    geom_path.write_bytes(b"\xff\xfe\xfd")
    p_corrupt = verify_geometry_qa_artifact(proj_dir, iter_dir, "v001")
    assert any("Invalid qa-geometry.json" in r for r in p_corrupt.reasons)

    # 3. ok=False + mixed_incompatible + missing model_sha256 + escaping step_path (step_sha=None)
    model_path = iter_dir / IterationFiles.MODEL_3MF
    model_path.write_bytes(b"PK\x03\x04m")
    model_sha = sha256_file(model_path)
    bad_geom = GeometryQAReport(
        ok=False,
        status="fail",
        mixed_incompatible_materials=True,
        material=str(MaterialId.PLA_BASIC),
        model_path="iterations/v001/model.3mf",
        model_sha256=None,
        step_path="../../etc/passwd",
        step_sha256=None,
        bbox_mm=(20.0, 20.0, 20.0),
    )
    geom_path.write_text(bad_geom.model_dump_json(), encoding="utf-8")
    p_bad = verify_geometry_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        expected_qa_sha256="0" * 64,
        require_expected_qa_sha256=True,
        expected_model_sha256="1" * 64,
        require_expected_model_sha256=True,
        check_step_file=True,
        check_mixed_incompatible=True,
    )
    joined = " | ".join(p_bad.reasons)
    assert "SHA-256 mismatch for qa-geometry.json" in joined
    assert "ok=False" in joined
    assert "mixed incompatible materials" in joined
    assert "missing model_sha256" in joined
    assert "Model SHA-256 mismatch between disk and review.evidence" in joined
    assert "step_path '../../etc/passwd' escapes v001" in joined

    # 4. Valid model + tampered STEP file (both explicit step_path and default model.step)
    step_path = iter_dir / IterationFiles.MODEL_STEP
    step_path.write_bytes(b"ISO-10303-21;orig")
    step_sha = sha256_file(step_path)
    ok_geom = GeometryQAReport(
        ok=True,
        status="pass",
        model_path="iterations/v001/model.3mf",
        model_sha256=model_sha,
        step_path="iterations/v001/model.step",
        step_sha256=step_sha,
        bbox_mm=(20.0, 20.0, 20.0),
    )
    geom_path.write_text(ok_geom.model_dump_json(), encoding="utf-8")
    assert (
        verify_geometry_qa_artifact(proj_dir, iter_dir, "v001", check_step_file=True).reasons == []
    )

    step_path.write_bytes(b"ISO-10303-21;TAMPERED")
    p_step_tamper = verify_geometry_qa_artifact(proj_dir, iter_dir, "v001", check_step_file=True)
    assert any("STEP file SHA-256 mismatch" in r for r in p_step_tamper.reasons)

    # 5. step_sha256 set with empty step_path still checks default model.step
    ok_geom_no_step_path = ok_geom.model_copy(update={"step_path": None})
    geom_path.write_text(ok_geom_no_step_path.model_dump_json(), encoding="utf-8")
    p_default_step_tamper = verify_geometry_qa_artifact(
        proj_dir, iter_dir, "v001", check_step_file=True
    )
    assert any("STEP file SHA-256 mismatch" in r for r in p_default_step_tamper.reasons)


def test_verify_slicer_qa_artifact_all_unavailable_and_binding_branches(tmp_path: Path) -> None:
    proj_dir, iter_dir = _setup_iter(tmp_path)
    model_path = iter_dir / IterationFiles.MODEL_3MF
    model_path.write_bytes(b"PK\x03\x04m")
    model_sha = sha256_file(model_path)
    slice_path = iter_dir / IterationFiles.QA_SLICE

    # 1. Missing qa-slice.json: strict vs slicer_unavailable matrix
    assert verify_slicer_qa_artifact(
        proj_dir, iter_dir, "v001", actual_model_sha=model_sha, allow_slicer_unavailable=False
    ).reasons
    assert verify_slicer_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        actual_model_sha=model_sha,
        allow_slicer_unavailable=True,
        slicer_available=True,
        slicer_unavailable_acknowledged=True,
    ).reasons
    assert verify_slicer_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        actual_model_sha=model_sha,
        allow_slicer_unavailable=True,
        slicer_available=False,
        slicer_unavailable_acknowledged=False,
    ).reasons
    # Missing file + acknowledged + NO fabricated hashes -> allowed with warning
    p_absent_ok = verify_slicer_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        actual_model_sha=model_sha,
        allow_slicer_unavailable=True,
        slicer_available=False,
        slicer_unavailable_acknowledged=True,
    )
    assert p_absent_ok.reasons == []
    assert p_absent_ok.warnings
    # Missing file + acknowledged + fabricated qa_slice_sha256 -> FAIL CLOSED!
    p_absent_fake = verify_slicer_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        actual_model_sha=model_sha,
        allow_slicer_unavailable=True,
        slicer_available=False,
        slicer_unavailable_acknowledged=True,
        expected_qa_sha256="f" * 64,
    )
    assert any("qa_slice_sha256" in r for r in p_absent_fake.reasons)

    # 2. On-disk slicer_unavailable MUST STILL verify expected_qa_sha256 & model_sha256!
    unavail_bad_model = SlicerQAReport(ok=False, status="slicer_unavailable", model_sha256="a" * 64)
    slice_path.write_text(unavail_bad_model.model_dump_json(), encoding="utf-8")
    p_unavail_bad = verify_slicer_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        actual_model_sha=model_sha,
        require_plate_binding=False,
        allow_slicer_unavailable=True,
        slicer_available=False,
        slicer_unavailable_acknowledged=True,
        expected_qa_sha256="f" * 64,
        require_expected_qa_sha256=True,
        expected_plate_sha256="e" * 64,
    )
    joined = " | ".join(p_unavail_bad.reasons)
    assert "SHA-256 mismatch for qa-slice.json" in joined
    assert "Model SHA-256 mismatch" in joined
    assert "plate_sha256" in joined

    # Matching on-disk slicer_unavailable + matching model_sha256 + matching qa_slice_sha256 -> OK
    unavail_good = SlicerQAReport(ok=False, status="slicer_unavailable", model_sha256=model_sha)
    slice_path.write_text(unavail_good.model_dump_json(), encoding="utf-8")
    p_unavail_ok = verify_slicer_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        actual_model_sha=model_sha,
        require_plate_binding=False,
        allow_slicer_unavailable=True,
        slicer_available=False,
        slicer_unavailable_acknowledged=True,
        expected_qa_sha256=sha256_file(slice_path),
        require_expected_qa_sha256=True,
    )
    assert p_unavail_ok.reasons == []
    assert p_unavail_ok.warnings

    # 3. Escaping plate_path and floating region warning
    plate_path = iter_dir / IterationFiles.PLATE_GCODE_3MF
    plate_path.write_bytes(b"PK\x03\x04plate")
    plate_sha = sha256_file(plate_path)
    escaping_slice = SlicerQAReport(
        ok=True,
        status="pass",
        plate_path="../../outside.gcode.3mf",
        plate_sha256=plate_sha,
        model_sha256=model_sha,
        filament_usage=[FilamentUsage(slot=1, material="PLA", used_g=5.0)],
    )
    slice_path.write_text(escaping_slice.model_dump_json(), encoding="utf-8")
    p_esc = verify_slicer_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        actual_model_sha=model_sha,
        require_plate_binding=False,
        expected_qa_sha256=sha256_file(slice_path),
        require_expected_qa_sha256=True,
    )
    assert any("Sliced plate file missing on disk" in r for r in p_esc.reasons)

    # Supplying the expected hash must not skip the reported path or on-disk binding.
    p_esc_hash = verify_slicer_qa_artifact(
        proj_dir, iter_dir, "v001", actual_model_sha=model_sha, actual_plate_sha=plate_sha
    )
    assert any("Sliced plate file missing on disk" in r for r in p_esc_hash.reasons)
    plate_path.unlink()
    plate_path.symlink_to(model_path)
    linked = escaping_slice.model_copy(update={"plate_path": plate_path.name})
    slice_path.write_text(linked.model_dump_json())
    assert verify_slicer_qa_artifact(
        proj_dir, iter_dir, "v001", actual_model_sha=model_sha, actual_plate_sha=plate_sha
    ).reasons
    plate_path.unlink()
    plate_path.write_bytes(b"PK\x03\x04plate")

    floating_slice = SlicerQAReport(
        ok=False,
        status="fail",
        has_floating_region_warning=True,
        plate_path=f"iterations/v001/{IterationFiles.PLATE_GCODE_3MF}",
        plate_sha256=plate_sha,
        model_sha256=model_sha,
    )
    slice_path.write_text(floating_slice.model_dump_json(), encoding="utf-8")
    p_float = verify_slicer_qa_artifact(
        proj_dir,
        iter_dir,
        "v001",
        actual_model_sha=model_sha,
        actual_plate_sha=plate_sha,
        check_floating_warning=True,
    )
    assert any("floating region warning" in r for r in p_float.reasons)


def test_verify_png_file_proof_single_read(tmp_path: Path) -> None:
    png_path = tmp_path / "sheet1_iso.png"
    good_sha = write_real_png(png_path)
    assert verify_png_file_proof(png_path, good_sha) is None

    mismatch = verify_png_file_proof(png_path, "0" * 64)
    assert mismatch is not None and "SHA-256 mismatch" in mismatch

    bad_png = tmp_path / "fake.png"
    bad_png.write_bytes(b"\x89PNG\r\n\x1a\ncorrupt")
    invalid = verify_png_file_proof(bad_png, sha256_file(bad_png))
    assert invalid is not None and "not a valid PNG" in invalid

    wrong_ext = tmp_path / "not_png.jpg"
    wrong_ext.write_bytes(png_path.read_bytes())
    ext_err = verify_png_file_proof(wrong_ext, good_sha)
    assert ext_err is not None and "not a valid PNG" in ext_err
