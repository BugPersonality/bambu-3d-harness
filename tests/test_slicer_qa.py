"""Tests for Tier 2 Bambu Studio CLI wrapper, template injection, and .gcode.3mf parser."""

from __future__ import annotations

import json
import os
import shutil
import stat
import zipfile
from pathlib import Path

import build123d as bd
import pytest

from harness.cad_lib import export_iteration_artifacts
from harness.contracts import Severity
from harness.validators.slicer_qa import (
    detect_bambu_studio_cli,
    inject_model_into_template,
    parse_sliced_3mf,
    run_slicer_qa,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "slicer"


def test_parse_sliced_3mf_normal_pla() -> None:
    """Suite 7A: Clean single-color P2S PLA fixture parses as PASS with SHA-256."""
    fixture = FIXTURES_DIR / "normal_pla_p2s.gcode.3mf"
    report = parse_sliced_3mf(fixture)

    assert report.ok is True
    assert report.status == "pass"
    assert report.slicer_version == "02.08.03.66"
    assert report.plate_sha256 is not None and len(report.plate_sha256) == 64
    assert report.estimated_time_s == 1140
    assert report.layer_count == 70
    assert report.total_weight_g == pytest.approx(14.6)
    assert report.total_flush_g == pytest.approx(0.4)
    assert report.flush_ratio == pytest.approx(0.4 / 14.6, abs=1e-3)
    assert report.flush_warning is False
    assert report.has_floating_region_warning is False
    assert report.warnings == []
    assert len(report.filament_usage) == 1
    assert report.filament_usage[0].slot == 1
    assert report.filament_usage[0].color_hex == "#F4D03F"
    assert report.toolchanges == ["M620 S0A"]
    assert report.toolchange_count == 1


def test_parse_sliced_3mf_high_flush_35_pct_warns() -> None:
    """Suite 7B: High purge waste (flush_g = 35% > 25%) triggers WARN & flush_warning."""
    fixture = FIXTURES_DIR / "high_flush_multicolor.gcode.3mf"
    report = parse_sliced_3mf(fixture)

    assert report.ok is True
    assert report.status == "warn"
    assert report.total_weight_g == pytest.approx(40.0)
    assert report.total_flush_g == pytest.approx(14.0)
    assert report.flush_ratio == pytest.approx(0.35, abs=1e-3)
    assert report.flush_warning is True
    assert len(report.filament_usage) == 3
    assert any(w.code == "AMS_FLUSH_HIGH" and w.severity is Severity.WARN for w in report.warnings)
    assert report.toolchanges == ["M620 S0A", "M620 S1A", "M620 S2A", "M620 S0A", "M620 S1A"]
    assert report.toolchange_count == 5


def test_parse_sliced_3mf_floating_region_warning_hard_fails() -> None:
    """Suite 7C: Slicer floating-region warning enforces hard-fail (ok=False, status='fail')."""
    fixture = FIXTURES_DIR / "floating_region_warning.gcode.3mf"
    report = parse_sliced_3mf(fixture)

    assert report.ok is False
    assert report.status == "fail"
    assert report.has_floating_region_warning is True
    assert any(
        w.code == "1000C001" and w.is_hard_fail and w.severity is Severity.CRITICAL
        for w in report.warnings
    )


def test_parse_sliced_3mf_multicolor_m620_swaps_and_comment_filtering() -> None:
    """Suite 7D: Multi-color M620 S0A..S2A extraction ignores comments and M620 S255 unloads."""
    fixture = FIXTURES_DIR / "multicolor_m620_swaps.gcode.3mf"
    report = parse_sliced_3mf(fixture)

    assert report.ok is True
    assert report.status == "pass"
    assert report.layer_count == 120
    assert report.flush_ratio == pytest.approx(2.4 / 32.0, abs=1e-3)
    assert report.flush_warning is False
    assert report.toolchanges == ["M620 S0A", "M620 S1A", "M620 S2A"]
    assert report.toolchange_count == 3
    assert [f.slot for f in report.filament_usage] == [1, 2, 3]
    assert [f.color_hex for f in report.filament_usage] == ["#F4D03F", "#F8F9FA", "#DC2626"]


def test_run_slicer_qa_honest_unavailable_when_binary_absent(tmp_path: Path) -> None:
    """When BambuStudio CLI is absent, return honest status='slicer_unavailable' and ok=False."""
    box = bd.Box(20.0, 20.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res = export_iteration_artifacts(box, tmp_path, material="pla_basic")

    missing_cli = tmp_path / "NonExistentBambuStudio"
    assert detect_bambu_studio_cli(missing_cli) is None

    report = run_slicer_qa(res.threemf_path, cli_path=missing_cli)
    assert report.ok is False
    assert report.status == "slicer_unavailable"
    assert report.model_sha256 == res.threemf_sha256
    assert "not installed" in report.message.lower()


def test_template_injection_and_cli_pipeline_with_mock_cli(tmp_path: Path) -> None:
    """Verify template 3MF injection (.3mf and .stl) and end-to-end CLI invocation."""
    box = bd.Box(24.0, 18.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res = export_iteration_artifacts(box, tmp_path / "iter", material="pla_basic")

    # Create a mock P2S base template preserving distinctive project_settings.config
    template_path = tmp_path / "p2s_base_template.3mf"
    shutil.copy2(FIXTURES_DIR / "normal_pla_p2s.gcode.3mf", template_path)

    # Inject model.3mf into template
    working_3mf = inject_model_into_template(res.threemf_path, template_path, tmp_path / "work.3mf")
    with zipfile.ZipFile(working_3mf, "r") as zf:
        assert "3D/3dmodel.model" in zf.namelist()
        assert "Metadata/model_settings.config" in zf.namelist()
        proj = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        assert proj["printer_model"] == "Bambu Lab P2S"
        assert proj["xy_hole_compensation"] == "0"

    # Inject model.stl into template
    working_stl_3mf = inject_model_into_template(
        res.stl_path, template_path, tmp_path / "work_stl.3mf"
    )
    with zipfile.ZipFile(working_stl_3mf, "r") as zf:
        model_xml = zf.read("3D/3dmodel.model").decode("utf-8")
        assert "<vertices>" in model_xml and "<triangles>" in model_xml

    # Mock executable BambuStudio CLI copying our multicolor fixture to --export-3mf target
    fixture_src = FIXTURES_DIR / "multicolor_m620_swaps.gcode.3mf"
    mock_cli = tmp_path / "mock_bambu_cli.sh"
    mock_cli.write_text(
        "#!/bin/sh\n"
        "OUT=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = '--export-3mf' ]; then shift; OUT=\"$1\"; fi\n"
        "  shift\n"
        "done\n"
        f"cp \"{fixture_src}\" \"$OUT\"\n",
        encoding="utf-8",
    )
    os.chmod(mock_cli, os.stat(mock_cli).st_mode | stat.S_IXUSR)

    assert detect_bambu_studio_cli(mock_cli) == mock_cli.resolve()
    out_plate = tmp_path / "iter" / "plate.gcode.3mf"
    report = run_slicer_qa(
        res.threemf_path,
        out_plate_path=out_plate,
        template_path=template_path,
        cli_path=mock_cli,
    )
    assert out_plate.is_file()
    assert report.ok is True
    assert report.status == "pass"
    assert report.toolchange_count == 3
    assert report.model_sha256 == res.threemf_sha256
    assert report.plate_sha256 is not None and len(report.plate_sha256) == 64


def test_xml_xxe_malformed_and_zip_slip_safety(tmp_path: Path) -> None:
    """Warning 3: Rejects DOCTYPE/ENTITY XML, malformed XML, and zip-slip member paths."""
    # 3A: DOCTYPE / ENTITY injection in slice_info.config -> fail-closed SlicerQAReport
    xxe_3mf = tmp_path / "xxe.gcode.3mf"
    with zipfile.ZipFile(xxe_3mf, "w") as zf:
        zf.writestr(
            "Metadata/slice_info.config",
            '<?xml version="1.0"?>'
            '<!DOCTYPE config [<!ENTITY bomb "expanded">]>'
            "<config><plate><metadata key=\"prediction\" value=\"10\"/></plate></config>",
        )
    rep_xxe = parse_sliced_3mf(xxe_3mf)
    assert rep_xxe.ok is False
    assert rep_xxe.status == "fail"
    assert "doctype" in rep_xxe.message.lower() or "entity" in rep_xxe.message.lower()

    # 3B: Malformed XML -> fail-closed SlicerQAReport (no uncaught ET.ParseError)
    bad_xml_3mf = tmp_path / "malformed.gcode.3mf"
    with zipfile.ZipFile(bad_xml_3mf, "w") as zf:
        zf.writestr("Metadata/slice_info.config", "<config><unclosed>")
    rep_bad = parse_sliced_3mf(bad_xml_3mf)
    assert rep_bad.ok is False
    assert rep_bad.status == "fail"

    # 3C: Zip-slip traversal path -> rejected in both parse_sliced_3mf & inject_model_into_template
    slip_3mf = tmp_path / "zipslip.3mf"
    with zipfile.ZipFile(slip_3mf, "w") as zf:
        zf.writestr("3D/Objects/../../evil.model", "<model/>")
        zf.writestr("Metadata/slice_info.config", "<config/>")
    rep_slip = parse_sliced_3mf(slip_3mf)
    assert rep_slip.ok is False
    assert rep_slip.status == "fail"
    assert "unsafe zip" in rep_slip.message.lower()

    template_path = tmp_path / "tpl.3mf"
    shutil.copy2(FIXTURES_DIR / "normal_pla_p2s.gcode.3mf", template_path)
    with pytest.raises(ValueError, match="Unsafe ZIP entry"):
        inject_model_into_template(slip_3mf, template_path, tmp_path / "out.3mf")


def test_bambu_structured_template_strips_stale_opc_rels_and_slice_artifacts(
    tmp_path: Path,
) -> None:
    """Warning 4: Template injection cleans stale 3D/Objects rels, plate G-code, and old IDs."""
    # Construct a realistic Bambu-structured template with production objects, rels, & stale slice
    tpl_path = tmp_path / "bambu_p2s_template.3mf"
    with zipfile.ZipFile(tpl_path, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("_rels/.rels", "<Relationships/>")
        zf.writestr("3D/3dmodel.model", "<model/>")
        zf.writestr("3D/Objects/object_1.model", "<model/>")
        zf.writestr("3D/_rels/3dmodel.model.rels", "<Relationships/>")
        zf.writestr(
            "Metadata/project_settings.config",
            json.dumps({"printer_model": "Bambu Lab P2S", "xy_hole_compensation": "0"}),
        )
        zf.writestr(
            "Metadata/model_settings.config",
            '<config><object id="99"><metadata key="name" value="stale"/></object></config>',
        )
        zf.writestr("Metadata/slice_info.config", "<config/>")
        zf.writestr("Metadata/plate_1.gcode", "; stale gcode\n")
        zf.writestr("Metadata/plate_1.gcode.md5", "deadbeef")
        zf.writestr("Metadata/plate_1.json", "{}")

    box = bd.Box(20.0, 20.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res = export_iteration_artifacts(box, tmp_path / "iter", material="pla_basic")

    # Inject model.3mf -> strips stale rels/objects/gcode/slice_info, preserves project_settings
    out_3mf = inject_model_into_template(res.threemf_path, tpl_path, tmp_path / "work_3mf.3mf")
    with zipfile.ZipFile(out_3mf, "r") as zf:
        names = set(zf.namelist())
        assert "3D/3dmodel.model" in names
        assert "Metadata/project_settings.config" in names
        assert "Metadata/model_settings.config" in names
        assert "3D/Objects/object_1.model" not in names
        assert "3D/_rels/3dmodel.model.rels" not in names
        assert "Metadata/slice_info.config" not in names
        assert "Metadata/plate_1.gcode" not in names
        assert "Metadata/plate_1.gcode.md5" not in names
        assert "Metadata/plate_1.json" not in names

    # Inject model.stl -> replaces stale model_settings.config (id=99) with clean id=1
    out_stl = inject_model_into_template(res.stl_path, tpl_path, tmp_path / "work_stl.3mf")
    with zipfile.ZipFile(out_stl, "r") as zf:
        names = set(zf.namelist())
        assert "3D/_rels/3dmodel.model.rels" not in names
        assert "Metadata/plate_1.gcode" not in names
        ms_xml = zf.read("Metadata/model_settings.config").decode("utf-8")
        assert 'object id="1"' in ms_xml
        assert 'object id="99"' not in ms_xml


def test_parse_sliced_3mf_project_settings_and_mixed_materials_interlocks(tmp_path: Path) -> None:
    """M2 regression: flag xy_hole_compensation != 0, grid infill, and mixed PLA + PETG-CF."""
    base_slice_info = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config><plate>"
        '<metadata key="prediction" value="600"/>'
        '<metadata key="weight" value="12.0"/>'
        '<filament id="1" type="PLA" color="#F8F9FA" used_m="4.0" used_g="11.6" flush_g="0.4"/>'
        "</plate></config>"
    )
    base_gcode = "; total layer number: 40\nG28\n"

    # 1. Non-zero xy_hole_compensation ([CAL-04]) -> hard-fail
    xy_bad_path = tmp_path / "xy_comp_nonzero.gcode.3mf"
    with zipfile.ZipFile(xy_bad_path, "w") as zf:
        zf.writestr("Metadata/slice_info.config", base_slice_info)
        zf.writestr("Metadata/plate_1.gcode", base_gcode)
        zf.writestr(
            "Metadata/project_settings.config",
            json.dumps({"xy_hole_compensation": "0.15", "sparse_infill_pattern": "gyroid"}),
        )
    rep_xy = parse_sliced_3mf(xy_bad_path)
    assert rep_xy.ok is False
    assert rep_xy.status == "fail"
    assert any(w.code == "XY_HOLE_COMPENSATION_NONZERO" and w.is_hard_fail for w in rep_xy.warnings)

    # 2. Grid infill ([CAL-05]) -> warning
    grid_path = tmp_path / "grid_infill.gcode.3mf"
    with zipfile.ZipFile(grid_path, "w") as zf:
        zf.writestr("Metadata/slice_info.config", base_slice_info)
        zf.writestr("Metadata/plate_1.gcode", base_gcode)
        zf.writestr(
            "Metadata/project_settings.config",
            json.dumps({"xy_hole_compensation": ["0"], "sparse_infill_pattern": "grid"}),
        )
    rep_grid = parse_sliced_3mf(grid_path)
    assert rep_grid.ok is True
    assert rep_grid.status == "warn"
    assert any(
        w.code == "INFILL_GRID_DISALLOWED" and w.severity is Severity.WARN
        for w in rep_grid.warnings
    )

    # 3. Monolithic PLA + PETG-CF mixing ([CAL-06]) -> hard-fail ok=False
    mixed_path = tmp_path / "mixed_pla_petgcf.gcode.3mf"
    mixed_slice_info = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config><plate>"
        '<metadata key="prediction" value="1200"/>'
        '<metadata key="weight" value="20.0"/>'
        '<filament id="1" type="PLA" color="#F8F9FA" used_m="3.0" used_g="9.5" flush_g="0.5"/>'
        '<filament id="4" type="PETG-CF" color="#1F2937" used_m="3.0" used_g="9.5" flush_g="0.5"/>'
        "</plate></config>"
    )
    with zipfile.ZipFile(mixed_path, "w") as zf:
        zf.writestr("Metadata/slice_info.config", mixed_slice_info)
        zf.writestr("Metadata/plate_1.gcode", base_gcode)
        zf.writestr(
            "Metadata/project_settings.config",
            json.dumps({"xy_hole_compensation": "0", "sparse_infill_pattern": "gyroid"}),
        )
    rep_mixed = parse_sliced_3mf(mixed_path)
    assert rep_mixed.ok is False
    assert rep_mixed.status == "fail"
    assert any(
        w.code == "INCOMPATIBLE_MONOLITHIC_MATERIALS"
        and w.is_hard_fail
        and w.severity is Severity.CRITICAL
        for w in rep_mixed.warnings
    )
