"""Wave 1 foundation, safety-guard, lazy-import, and shared mesh regression tests."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
import trimesh
from PIL import Image
from shapely.geometry import Polygon

import harness.project as project_mod
from harness.asset_server import build_studio_state_payload
from harness.cad_lib.profiles import default_calibration_profile
from harness.cad_lib.profiles import (
    has_incompatible_monolithic_materials as profiles_has_incompat,
)
from harness.cad_lib.profiles import (
    normalize_material_id as profiles_norm,
)
from harness.config import IterationFiles
from harness.contracts import (
    AmsSpoolSlotConfig,
    AmsTrayInfo,
    PrinterRunState,
    ProjectPhase,
    StudioStatePayload,
    has_incompatible_monolithic_materials,
    normalize_material_id,
)
from harness.guards.print_guard import (
    PrintGuardError,
    _check_incompatible_materials,
    stage_print_job,
    validate_ams_drying,
)
from harness.io_atomic import (
    atomic_write_bytes,
    atomic_write_text,
    sha256_file,
    validate_png_bytes,
)
from harness.mesh.io import load_mesh_cad_mm
from harness.mesh.slicing import (
    build_manifold_safe,
    morphological_thin_overlay,
    morphological_thin_regions,
)
from harness.mesh.threemf import inject_bambu_3mf_metadata
from harness.printer.keychain import InMemoryCredentialStore, PrinterCredentials
from harness.printer.p2s_adapter import BambuP2SLanAdapter, MockP2SAdapter
from harness.project import (
    ProjectError,
    create_project,
    load_project_state,
    lock_iteration,
    next_iteration,
    update_project_state,
)
from harness.render.panels import render_bed_footprint_panel
from harness.validators.slicer_qa import parse_sliced_3mf

_FIXTURE_NORMAL_PLATE = (
    Path(__file__).resolve().parent / "fixtures" / "slicer" / "normal_pla_p2s.gcode.3mf"
)


def test_incompatible_materials_blocks_display_labels_in_contracts_and_print_guard(
    tmp_path: Path,
) -> None:
    """Standard display labels like ['PLA', 'PETG-CF'] & ['PLA Basic', 'PETG-CF'] must block."""
    assert normalize_material_id("PLA") == "pla_basic"
    assert normalize_material_id("PLA Basic") == "pla_basic"
    assert normalize_material_id("PETG-CF") == "petg_cf"
    assert normalize_material_id("PLA+") == "pla_plus"
    assert profiles_norm is normalize_material_id
    assert profiles_has_incompat is has_incompatible_monolithic_materials

    for bad_pair in (
        ["PLA", "PETG-CF"],
        ["PLA Basic", "PETG-CF"],
        ["pla_matte", "petg_cf"],
        ["PLA+", "PETG"],
    ):
        assert has_incompatible_monolithic_materials(bad_pair) is True
        issues = _check_incompatible_materials(bad_pair)
        assert issues and "Incompatible materials" in issues[0]

    assert has_incompatible_monolithic_materials(["PLA", "PLA Basic"]) is False
    assert _check_incompatible_materials(["PETG-CF"]) == []

    # Verify full stage_print_job rejects display-label mixed PLA + PETG-CF
    proj_dir = create_project(
        slug="incompat-stage",
        goal="Block mixed PLA + PETG-CF labels",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="v001", repo_root=tmp_path)
    (iter_dir / IterationFiles.PLATE_GCODE_3MF).write_bytes(_FIXTURE_NORMAL_PLATE.read_bytes())

    for bad_labels in (["PLA", "PETG-CF"], ["PLA Basic", "PETG-CF"]):
        with pytest.raises(PrintGuardError, match="Incompatible materials"):
            stage_print_job(
                proj_dir,
                "v001",
                material_info={"material_ids": bad_labels},
                require_tier3_pass=False,
            )


def test_ams_tray_unified_low_temp_unknown_predicates_and_mock_remove_spools() -> None:
    """AmsTrayInfo catches PVA/BVOH and Generic/custom/other; MockP2SAdapter removes them."""
    pva = AmsTrayInfo(slot=1, present=True, material_type="PVA")
    bvoh = AmsTrayInfo(slot=2, present=True, tray_sub_brands="BVOH Support")
    tpu = AmsTrayInfo(slot=3, present=True, material_type="TPU", tray_sub_brands="TPU 95A")
    petg = AmsTrayInfo(slot=4, present=True, material_type="PETG-CF", tray_sub_brands="PETG-CF")

    assert pva.is_low_temp_meltable() is True
    assert bvoh.is_low_temp_meltable() is True
    assert tpu.is_low_temp_meltable() is True
    assert petg.is_low_temp_meltable() is False

    for tok in ("Generic", "custom", "OTHER", "unknown", ""):
        unk = AmsTrayInfo(slot=1, present=True, material_type=tok, tray_sub_brands=tok)
        assert unk.is_unknown_material() is True
        gate = validate_ams_drying(
            temp_c=65.0,
            duration_h=8.0,
            trays=[unk],
            human_pla_removed_confirmed=True,
            has_external_24v_adapter=False,
            printer_state=PrinterRunState.IDLE,
        )
        assert gate.allowed is False
        assert any("unknown material" in r for r in gate.reasons)

    for low_tray in (pva, bvoh):
        gate = validate_ams_drying(
            temp_c=65.0,
            duration_h=8.0,
            trays=[low_tray],
            human_pla_removed_confirmed=True,
            has_external_24v_adapter=False,
            printer_state=PrinterRunState.IDLE,
        )
        assert gate.allowed is False
        assert any("low-temp material" in r for r in gate.reasons)

    # MockP2SAdapter.remove_pla_spools must clear PVA/BVOH/TPU/PLA while keeping PETG-CF
    adapter = MockP2SAdapter()
    adapter.set_ams_trays([pva, bvoh, tpu, petg])
    adapter.remove_pla_spools()
    after = adapter.get_telemetry().ams_trays
    assert [t.present for t in after] == [False, False, False, True]
    assert after[3].material_type == "PETG-CF"


def test_go2rtc_snapshot_redacts_secrets_and_severs_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BambuP2SLanAdapter.capture_bed_snapshot must redact go2rtc credentials & raise from None."""
    store = InMemoryCredentialStore(
        {
            "default": PrinterCredentials(
                ip="192.168.1.50",
                serial="01P00A000000001",
                access_code="ACCESS_SECRET_99",
                go2rtc_frame_url=(
                    "http://admin:GO2RTC_PASS_XYZ@127.0.0.1:1984/api/frame.jpeg"
                    "?token=TOK_SECRET_777"
                ),
            )
        }
    )
    adapter = BambuP2SLanAdapter(store, timeout_s=2.0)

    def _fail_get(url: str, timeout: float = 2.0) -> object:
        raise httpx.ConnectError(f"Connection refused for {url} (code=ACCESS_SECRET_99)")

    monkeypatch.setattr(httpx, "get", _fail_get)

    with pytest.raises(RuntimeError, match="go2rtc bed snapshot failed") as exc_info:
        adapter.capture_bed_snapshot(tmp_path / "bed.jpg")

    msg = str(exc_info.value)
    assert "GO2RTC_PASS_XYZ" not in msg
    assert "TOK_SECRET_777" not in msg
    assert "ACCESS_SECRET_99" not in msg
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


def test_update_project_state_enforces_lock_immutability_and_no_unlock_symbol(
    tmp_path: Path,
) -> None:
    """update_project_state preserves lock invariants; harness.project exports no 'unlock' name."""
    assert not any("unlock" in name.lower() for name in dir(project_mod))

    proj_dir = create_project(
        slug="lock-safe",
        goal="Verify lock-safe update_project_state",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    next_iteration(proj_dir, summary="v001", repo_root=tmp_path)
    lock_iteration(proj_dir, "v001", reason="Freeze baseline")

    updated = update_project_state(
        proj_dir,
        lambda st: st.model_copy(
            update={"phase": ProjectPhase.MODEL, "selected_concept_id": "concept-a"}
        ),
    )
    assert updated.phase is ProjectPhase.MODEL
    assert updated.selected_concept_id == "concept-a"
    assert len(updated.locked) == 1

    # Clearing locked items or flipping is_locked=False MUST fail closed
    with pytest.raises(ProjectError, match="Cannot remove existing lock"):
        update_project_state(proj_dir, lambda st: st.model_copy(update={"locked": []}))

    with pytest.raises(ProjectError, match="Cannot unlock"):
        update_project_state(
            proj_dir,
            lambda st: st.model_copy(
                update={
                    "iterations": [
                        ref.model_copy(update={"is_locked": False}) for ref in st.iterations
                    ]
                }
            ),
        )

    still_locked = load_project_state(proj_dir)
    assert len(still_locked.locked) == 1
    assert still_locked.iterations[0].is_locked is True

    # Verify io_atomic helpers directly
    p_txt = tmp_path / "a.txt"
    atomic_write_text(p_txt, "hello\n")
    assert p_txt.read_text(encoding="utf-8") == "hello\n"
    p_bin = tmp_path / "b.bin"
    atomic_write_bytes(p_bin, b"\x01\x02\x03")
    assert len(sha256_file(p_bin)) == 64

    buf = io.BytesIO()
    Image.new("RGB", (12, 8), color=(10, 20, 30)).save(buf, format="PNG")
    assert validate_png_bytes(buf.getvalue()) == (12, 8)
    with pytest.raises(ValueError):
        validate_png_bytes(b"not-a-png")

    # Verify StudioStatePayload schema round-trip
    raw_payload = build_studio_state_payload(tmp_path, "http://127.0.0.1:9999")
    validated = StudioStatePayload.model_validate(raw_payload)
    assert validated.active_project_id == proj_dir.name


@pytest.mark.parametrize(
    "module_name",
    [
        "harness.contracts",
        "harness.cad_lib.profiles",
        "harness.validators.instruction_qa",
        "harness.printer.telemetry",
        "harness.topopt",
        "harness.topopt.spec",
        "harness.validators.slicer_qa",
        "harness.guards.print_guard",
        "harness.asset_server",
    ],
)
def test_lazy_imports_avoid_occt_build123d_trimesh(module_name: str) -> None:
    """Lightweight modules must not eagerly pull in heavy CAD/TopOpt/CV dependencies."""
    strict_zero_pil_scipy = module_name in {
        "harness.contracts",
        "harness.cad_lib.profiles",
        "harness.validators.instruction_qa",
        "harness.printer.telemetry",
        "harness.topopt",
        "harness.topopt.spec",
    }
    forbidden = (
        "('OCP', 'build123d', 'trimesh', 'PIL', 'pyamg', 'mcubes', 'scipy', 'onnxruntime')"
        if strict_zero_pil_scipy
        else "('OCP', 'build123d', 'trimesh', 'pyamg', 'mcubes', 'onnxruntime')"
    )
    code = (
        f"import {module_name}, sys; "
        f"heavy = [m for m in {forbidden} if m in sys.modules]; "
        "assert not heavy, f'Unexpected eager heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"Import check failed for {module_name}: {proc.stderr}"


def test_gltf_loading_xxe_hardening_tpu_filament_and_custom_flush_ratio(tmp_path: Path) -> None:
    """Verify .gltf Y-up m -> CAD Z-up mm, 3MF XXE/zip-slip block, TPU map, and flush profile."""
    # 1. .gltf load -> CAD Z-up mm (0.02x0.01x0.03 m glTF Y-up -> 20x30x10 mm CAD Z-up)
    box_gltf = trimesh.creation.box(extents=[0.02, 0.01, 0.03])
    gltf_path = tmp_path / "part.gltf"
    box_gltf.export(str(gltf_path))

    cad_mesh = load_mesh_cad_mm(gltf_path, process=False)
    extents = cad_mesh.bounds[1] - cad_mesh.bounds[0]
    assert extents[0] == pytest.approx(20.0, abs=1e-2)
    assert extents[1] == pytest.approx(30.0, abs=1e-2)
    assert extents[2] == pytest.approx(10.0, abs=1e-2)

    # 2. XXE DOCTYPE rejection in inject_bambu_3mf_metadata
    xxe_3mf = tmp_path / "xxe.3mf"
    with zipfile.ZipFile(xxe_3mf, "w") as zf:
        zf.writestr(
            "3D/3dmodel.model",
            '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"></model>',
        )
    cal = default_calibration_profile()
    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        inject_bambu_3mf_metadata(xxe_3mf, ["part"], [1], cal)

    # 3. ZIP-slip rejection in inject_bambu_3mf_metadata
    slip_3mf = tmp_path / "slip.3mf"
    with zipfile.ZipFile(slip_3mf, "w") as zf:
        zf.writestr("../escape.txt", "evil")
        zf.writestr(
            "3D/3dmodel.model",
            '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"></model>',
        )
    with pytest.raises(ValueError, match="Unsafe ZIP entry path"):
        inject_bambu_3mf_metadata(slip_3mf, ["part"], [1], cal)

    # 4. Non-PETG filament label mapping preserves TPU instead of collapsing to PLA
    clean_3mf = tmp_path / "tpu.3mf"
    with zipfile.ZipFile(clean_3mf, "w") as zf:
        zf.writestr(
            "3D/3dmodel.model",
            '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
            "<resources><object id='1' type='model'><mesh/></object></resources>"
            "<build><item objectid='1'/></build></model>",
        )
    tpu_profile = cal.model_copy(
        update={
            "ams_slots": [
                AmsSpoolSlotConfig(
                    slot=1, material_id="tpu", color_name="Clear", color_hex="#EEEEEE"
                ),
                AmsSpoolSlotConfig(
                    slot=2, material_id="petg_cf", color_name="Black", color_hex="#1F2937"
                ),
            ]
        }
    )
    inject_bambu_3mf_metadata(clean_3mf, ["flex_pad"], [1], tpu_profile)
    with zipfile.ZipFile(clean_3mf, "r") as zf:
        proj_cfg = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
    assert proj_cfg["filament_type"] == ["TPU", "PETG-CF"]

    # 5. parse_sliced_3mf honors CalibrationProfile.ams_flush_warn_ratio
    strict_profile = cal.model_copy(update={"ams_flush_warn_ratio": 0.01})
    report = parse_sliced_3mf(_FIXTURE_NORMAL_PLATE, profile=strict_profile)
    assert report.flush_warning is True
    assert any(w.code == "AMS_FLUSH_HIGH" for w in report.warnings)


def test_thin_wall_overlay_and_floating_bed_parity() -> None:
    """Render Pack thin-wall overlay filters corner slivers; floating parts get zero bed contact."""
    # Thick 20x20 mm square with sharp 90-degree corners must have ZERO thin-wall overlay
    thick_square = Polygon([(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)])
    assert morphological_thin_regions(thick_square, 1.2) == []
    assert morphological_thin_overlay(thick_square, 1.2).is_empty

    # Genuine 0.30 mm thin strip MUST be detected by both thin_regions and thin_overlay
    thin_strip = Polygon([(0.0, 0.0), (0.30, 0.0), (0.30, 10.0), (0.0, 10.0)])
    assert len(morphological_thin_regions(thin_strip, 0.45)) == 1
    assert not morphological_thin_overlay(thin_strip, 0.45).is_empty

    # Floating box at Z = [10, 20] mm must NOT render green bed-contact fill (20, 140, 102)
    bed_green = np.array([20, 140, 102], dtype=np.uint8)
    floating_box = trimesh.creation.box(extents=[40.0, 40.0, 10.0])
    floating_box.apply_translation([0.0, 0.0, 15.0])  # Z in [10, 20]
    img_float = render_bed_footprint_panel(
        floating_box, build_manifold_safe(floating_box), None, width=480, height=360
    )
    arr_float = np.asarray(img_float, dtype=np.uint8)
    assert not np.any(np.all(arr_float == bed_green, axis=-1))

    # Seated box at Z = [0, 10] mm MUST render green bed-contact fill (20, 140, 102)
    seated_box = trimesh.creation.box(extents=[40.0, 40.0, 10.0])
    seated_box.apply_translation([0.0, 0.0, 5.0])  # Z in [0, 10]
    img_seated = render_bed_footprint_panel(
        seated_box, build_manifold_safe(seated_box), None, width=480, height=360
    )
    arr_seated = np.asarray(img_seated, dtype=np.uint8)
    assert np.any(np.all(arr_seated == bed_green, axis=-1))
