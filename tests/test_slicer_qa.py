"""Tests for Tier 2 Bambu Studio CLI wrapper, template injection, and .gcode.3mf parser."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import build123d as bd
import pytest
import trimesh

from harness.cad_lib import export_iteration_artifacts
from harness.cad_lib.profiles import default_calibration_profile
from harness.config import (
    EXTRUDER_CLEARANCE_DIST_TO_ROD_MM,
    EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM,
    EXTRUDER_CLEARANCE_RADIUS_MM,
    resolve_repo_root,
)
from harness.contracts import Severity, SlicerQAReport
from harness.io_atomic import sha256_file
from harness.mesh import (
    AmsSlotOverride,
    ThreeMFObjectSpec,
    ThreeMFPartSpec,
    ZColorBand,
    export_mesh_iteration_artifacts,
    write_bambu_3mf,
)
from harness.validators.slicer_qa import (
    SlicerProfileOverrides,
    _inspect_3mf_xy_bounds,
    _prepare_bambu_p2s_profile_args,
    _resolve_bambu_profile_chain,
    _translate_3mf_to_plate_frame,
    detect_bambu_studio_cli,
    extract_plate_objects_from_3mf,
    inject_model_into_template,
    parse_sliced_3mf,
    recompute_plate_gcode_md5,
    run_slicer_qa,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "slicer"


def test_p2s_extruder_clearance_config_defaults() -> None:
    """Verify real Bambu Lab P2S 0.4 nozzle print-by-object clearance defaults in config.py."""
    assert EXTRUDER_CLEARANCE_RADIUS_MM == 72.0
    assert EXTRUDER_CLEARANCE_HEIGHT_TO_ROD_MM == 32.5
    assert EXTRUDER_CLEARANCE_DIST_TO_ROD_MM == 36.5


def test_parse_sliced_3mf_normal_pla() -> None:
    """Suite 7A: Clean single-color P2S PLA fixture parses as PASS with 0 color swaps."""
    fixture = FIXTURES_DIR / "normal_pla_p2s.gcode.3mf"
    report = parse_sliced_3mf(fixture)

    assert report.ok is True
    assert report.status == "pass"
    assert report.slicer_version == "02.08.03.66"
    assert report.source == "unknown"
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
    # Initial load M620 S0A is NOT a color swap
    assert report.toolchanges == []
    assert report.toolchange_count == 0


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
    # Initial load S0A skipped; 4 real transitions S0A->S1A->S2A->S0A->S1A
    assert report.toolchanges == ["M620 S1A", "M620 S2A", "M620 S0A", "M620 S1A"]
    assert report.toolchange_count == 4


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
    """Suite 7D: Multi-color M620 swaps count transitions only and ignore comments/S255."""
    fixture = FIXTURES_DIR / "multicolor_m620_swaps.gcode.3mf"
    report = parse_sliced_3mf(fixture)

    assert report.ok is True
    assert report.status == "pass"
    assert report.layer_count == 120
    assert report.flush_ratio == pytest.approx(2.4 / 32.0, abs=1e-3)
    assert report.flush_warning is False
    # S0A (initial load) -> S1A (swap 1) -> S2A (swap 2)
    assert report.toolchanges == ["M620 S1A", "M620 S2A"]
    assert report.toolchange_count == 2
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
    """Verify template 3MF injection (.3mf and .stl), cwd/--outputdir isolation, and mock CLI."""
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

    # Mock executable BambuStudio CLI recording cwd & --outputdir and writing result.json in cwd
    fixture_src = FIXTURES_DIR / "multicolor_m620_swaps.gcode.3mf"
    probe_log = tmp_path / "cli_probe.txt"
    mock_cli = tmp_path / "mock_bambu_cli.sh"
    mock_cli.write_text(
        "#!/bin/sh\n"
        "OUT=''\n"
        "OUTDIR=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = '--export-3mf' ]; then shift; OUT=\"$1\"; fi\n"
        "  if [ \"$1\" = '--outputdir' ]; then shift; OUTDIR=\"$1\"; fi\n"
        "  shift\n"
        "done\n"
        f"printf '%s\\n%s\\n' \"$(pwd)\" \"$OUTDIR\" > \"{probe_log}\"\n"
        "printf '{\"return_code\": 0, \"error_string\": \"Success.\"}' > result.json\n"
        f"cp \"{fixture_src}\" \"$OUTDIR/$OUT\"\n",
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
    assert report.toolchange_count == 2
    assert report.model_sha256 == res.threemf_sha256
    assert report.source == "synthetic"
    assert report.plate_sha256 is not None and len(report.plate_sha256) == 64

    # Verify cwd and --outputdir matched the isolated temp dir and NO result.json leaked
    logged_cwd, logged_outdir = probe_log.read_text(encoding="utf-8").splitlines()
    assert Path(logged_cwd).resolve() == Path(logged_outdir).resolve()
    assert Path(logged_cwd).resolve() != resolve_repo_root().resolve()
    assert not (resolve_repo_root() / "result.json").exists()


def test_cli_failure_result_json_parsing_collision_and_outside_volume(tmp_path: Path) -> None:
    """Subprocess non-zero exit parses tmp_root/result.json into structured SlicerWarnings."""
    box = bd.Box(20.0, 20.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res = export_iteration_artifacts(box, tmp_path / "iter", material="pla_basic")

    # 1. Print-by-object toolhead collision: return_code=-63, POSIX exit=193
    cli_collision = tmp_path / "mock_collision.sh"
    cli_collision.write_text(
        "#!/bin/sh\n"
        "cat <<'EOF' > result.json\n"
        "{\n"
        '  "return_code": -63,\n'
        '  "return_code_string": "CLI_SLICING_BY_OBJECT_COLLISION",\n'
        '  "error_string": "Object conflicts were detected when using print-by-object mode."\n'
        "}\n"
        "EOF\n"
        "exit 193\n",
        encoding="utf-8",
    )
    os.chmod(cli_collision, os.stat(cli_collision).st_mode | stat.S_IXUSR)

    rep_col = run_slicer_qa(
        res.threemf_path,
        out_plate_path=tmp_path / "col.gcode.3mf",
        template_path=tmp_path / "missing_tpl.3mf",
        cli_path=cli_collision,
        print_sequence="by object",
    )
    assert rep_col.ok is False
    assert rep_col.source == "unknown"
    assert rep_col.status == "fail"
    assert any(
        w.code == "CLI_SLICING_BY_OBJECT_COLLISION" and w.is_hard_fail for w in rep_col.warnings
    )
    assert "Object conflicts were detected" in rep_col.message
    assert not (resolve_repo_root() / "result.json").exists()

    # 2. Outside print volume: return_code=-50, POSIX exit=206
    cli_oob = tmp_path / "mock_oob.sh"
    cli_oob.write_text(
        "#!/bin/sh\n"
        "cat <<'EOF' > result.json\n"
        "{\n"
        '  "return_code": -50,\n'
        '  "error_string": "One of the plate is empty or has no object fully inside it."\n'
        "}\n"
        "EOF\n"
        "exit 206\n",
        encoding="utf-8",
    )
    os.chmod(cli_oob, os.stat(cli_oob).st_mode | stat.S_IXUSR)

    rep_oob = run_slicer_qa(
        res.threemf_path,
        out_plate_path=tmp_path / "oob.gcode.3mf",
        template_path=tmp_path / "missing_tpl.3mf",
        cli_path=cli_oob,
    )
    assert rep_oob.ok is False
    assert rep_oob.status == "fail"
    assert any(w.code == "CLI_OUTSIDE_PRINT_VOLUME" and w.is_hard_fail for w in rep_oob.warnings)
    assert "no object fully inside" in rep_oob.message
    assert not (resolve_repo_root() / "result.json").exists()


def test_bambu_profile_flattener_resolves_inherits_include_and_ssot_overrides(
    tmp_path: Path,
) -> None:
    """Recursive inherits+include flattener preserves from='system' and distinct slot names."""
    profiles_root = tmp_path / "BBL"
    for sub in ("machine", "process", "filament"):
        (profiles_root / sub).mkdir(parents=True)

    (profiles_root / "machine" / "base_machine.json").write_text(
        json.dumps(
            {
                "type": "machine",
                "name": "base_machine",
                "from": "system",
                "printable_area": ["0x0", "256x0", "256x256", "0x256"],
                "machine_start_gcode": "; base start",
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "machine" / "p2s_start_tpl.json").write_text(
        json.dumps(
            {
                "name": "p2s_start_tpl",
                "instantiation": "false",
                "machine_start_gcode": "; p2s start",
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "machine" / "Bambu Lab P2S 0.4 nozzle.json").write_text(
        json.dumps(
            {
                "type": "machine",
                "name": "Bambu Lab P2S 0.4 nozzle",
                "inherits": "base_machine",
                "include": ["p2s_start_tpl"],
                "from": "system",
                "instantiation": "true",
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "process" / "base_proc.json").write_text(
        json.dumps(
            {
                "type": "process",
                "name": "base_proc",
                "from": "system",
                "wall_loops": "2",
                "sparse_infill_pattern": "grid",
                "xy_hole_compensation": "0.1",
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "process" / "0.20mm Standard @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "process",
                "name": "0.20mm Standard @BBL P2S",
                "inherits": "base_proc",
                "from": "system",
                "layer_height": "0.2",
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "filament" / "base_pla.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "base_pla",
                "from": "system",
                "filament_density": ["1.26"],
                "filament_type": ["PLA"],
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "filament" / "Bambu PLA Basic @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu PLA Basic @BBL P2S",
                "inherits": "base_pla",
                "from": "system",
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "filament" / "Bambu PETG-CF @BBL P2S 0.4 nozzle.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu PETG-CF @BBL P2S 0.4 nozzle",
                "from": "system",
                "filament_density": ["1.27"],
                "filament_type": ["PETG-CF"],
            }
        ),
        encoding="utf-8",
    )

    flat_machine = _resolve_bambu_profile_chain(
        profiles_root, "machine", "Bambu Lab P2S 0.4 nozzle.json"
    )
    assert flat_machine["printable_area"] == ["0x0", "256x0", "256x256", "0x256"]
    assert flat_machine["machine_start_gcode"] == "; p2s start"
    assert flat_machine["from"] == "system"
    assert "inherits" not in flat_machine
    assert "include" not in flat_machine

    cal = default_calibration_profile()
    out_dir = tmp_path / "flat_out"
    cli_args = _prepare_bambu_p2s_profile_args(
        profiles_root,
        out_dir,
        model_3mf=None,
        profile=cal,
        print_sequence="by object",
    )
    assert cli_args[0] == "--load-settings"
    assert cli_args[2] == "--load-filaments"

    m_path, p_path = [Path(p) for p in cli_args[1].split(";")]
    m_cfg = json.loads(m_path.read_text(encoding="utf-8"))
    p_cfg = json.loads(p_path.read_text(encoding="utf-8"))
    assert m_cfg["from"] == "system"
    assert m_cfg["curr_bed_type"] == "Textured PEI Plate"
    assert m_cfg["extruder_clearance_radius"] == "72"
    assert m_cfg["extruder_clearance_height_to_rod"] == "32.5"
    assert m_cfg["extruder_clearance_dist_to_rod"] == "36.5"

    assert p_cfg["from"] == "system"
    assert p_cfg["xy_hole_compensation"] == "0"
    assert p_cfg["sparse_infill_pattern"] == "gyroid"
    assert p_cfg["curr_bed_type"] == "Textured PEI Plate"
    assert p_cfg["wall_loops"] == "3"
    assert p_cfg["print_sequence"] == "by object"

    fil_paths = [Path(p) for p in cli_args[3].split(";")]
    assert len(fil_paths) == 4
    fil_names = [json.loads(fp.read_text(encoding="utf-8"))["name"] for fp in fil_paths]
    # All slot names MUST be distinct (prevents Bambu Studio CLI rc=156)
    assert len(set(fil_names)) == 4
    for fp in fil_paths:
        assert json.loads(fp.read_text(encoding="utf-8"))["from"] == "system"


def test_centered_3mf_auto_translation_without_mutating_canonical_model(tmp_path: Path) -> None:
    """Centered [-62..+62, -80..+80] 3MF shifts to [66..190, 48..208] without mutating source."""
    box = bd.Box(124.0, 160.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res = export_iteration_artifacts(box, tmp_path / "centered", material="pla_basic")
    orig_sha = sha256_file(res.threemf_path)

    bounds_before = _inspect_3mf_xy_bounds(res.threemf_path)
    assert bounds_before is not None
    assert bounds_before == pytest.approx((-62.0, 62.0, -80.0, 80.0), abs=0.05)

    shifted_path, was_shifted = _translate_3mf_to_plate_frame(
        res.threemf_path, tmp_path / "working.3mf"
    )
    assert was_shifted is True
    assert shifted_path == tmp_path / "working.3mf"
    assert sha256_file(res.threemf_path) == orig_sha  # Canonical model.3mf never mutated!

    bounds_after = _inspect_3mf_xy_bounds(shifted_path)
    assert bounds_after is not None
    assert bounds_after == pytest.approx((66.0, 190.0, 48.0, 208.0), abs=0.05)

    # Idempotent: running again on already-positive plate coords does NOT double-shift
    again_path, shifted_again = _translate_3mf_to_plate_frame(
        shifted_path, tmp_path / "working2.3mf"
    )
    assert shifted_again is False
    assert again_path == shifted_path

    # Oversized 300 mm model is NOT silently shifted into bounds
    big = bd.Box(300.0, 40.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res_big = export_iteration_artifacts(big, tmp_path / "big", material="pla_basic")
    big_out, big_shifted = _translate_3mf_to_plate_frame(
        res_big.threemf_path, tmp_path / "big_work.3mf"
    )
    assert big_shifted is False
    assert big_out == res_big.threemf_path

    # Production OPC 3MF (3D/Objects/object_1.model via p:path + <components>) also works cleanly
    opc_3mf = tmp_path / "opc_centered.3mf"
    with zipfile.ZipFile(opc_3mf, "w") as zf:
        zf.writestr(
            "3D/Objects/object_1.model",
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'unit="millimeter"><resources><object id="1" type="model"><mesh><vertices>'
            '<vertex x="-20" y="-30" z="0"/><vertex x="20" y="30" z="10"/>'
            "</vertices><triangles/></mesh></object></resources><build/></model>",
        )
        zf.writestr(
            "3D/3dmodel.model",
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06" '
            'unit="millimeter"><resources><object id="2" type="model"><components>'
            '<component p:path="/3D/Objects/object_1.model" objectid="1"/>'
            "</components></object></resources>"
            '<build><item objectid="2"/></build></model>',
        )
    assert _inspect_3mf_xy_bounds(opc_3mf) == pytest.approx((-20.0, 20.0, -30.0, 30.0))
    opc_shifted, opc_did_shift = _translate_3mf_to_plate_frame(
        opc_3mf, tmp_path / "opc_shifted.3mf"
    )
    assert opc_did_shift is True
    assert _inspect_3mf_xy_bounds(opc_shifted) == pytest.approx((108.0, 148.0, 98.0, 158.0))


def test_strip_partial_project_settings_when_load_settings_used(tmp_path: Path) -> None:
    """Defense-in-depth: strip partial Metadata/project_settings.config when using --load-settings.

    Prevents Bambu Studio 02.09.02.62 SIGSEGV inside Slic3r::CLI::run on partial/legacy
    project_settings.config while still extracting filament hints and preserving model_settings.
    """
    # 1. Direct helper: strips project_settings even when mesh is already in positive plate coords
    partial_ps = json.dumps(
        {
            "printer_model": "Bambu Lab P2S",
            "filament_type": ["PLA", "PLA"],
            "filament_colour": ["#112233", "#AABBCC"],
            # Deliberately omits printer_settings_id, print_settings_id, printable_height,
            # and filament_extruder_variant (the exact Bambu Studio 02.09 SIGSEGV trigger).
        }
    )
    model_settings = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<config><object id="1"><metadata key="name" value="part_0"/>'
        '<metadata key="extruder" value="2"/></object></config>'
    )
    pos_3mf = tmp_path / "positive_partial.3mf"
    with zipfile.ZipFile(pos_3mf, "w") as zf:
        zf.writestr(
            "3D/3dmodel.model",
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
            'unit="millimeter"><resources><object id="1" type="model"><mesh><vertices>'
            '<vertex x="100" y="100" z="0"/><vertex x="150" y="150" z="10"/>'
            "</vertices><triangles/></mesh></object></resources>"
            '<build><item objectid="1"/></build></model>',
        )
        zf.writestr("Metadata/model_settings.config", model_settings)
        zf.writestr("Metadata/project_settings.config", partial_ps)

    orig_sha = sha256_file(pos_3mf)
    cleaned_path, was_shifted = _translate_3mf_to_plate_frame(
        pos_3mf, tmp_path / "cleaned.3mf", strip_project_settings=True
    )
    assert was_shifted is False
    assert cleaned_path == tmp_path / "cleaned.3mf"
    assert sha256_file(pos_3mf) == orig_sha  # Canonical model.3mf never mutated
    with zipfile.ZipFile(cleaned_path, "r") as zf:
        lower_names = {n.lower() for n in zf.namelist()}
        assert "metadata/project_settings.config" not in lower_names
        assert "metadata/model_settings.config" in lower_names
        assert "3d/3dmodel.model" in lower_names

    # 2. Full run_slicer_qa with synthetic bundled BBL profiles + mock CLI (zero live CLI calls):
    #    - reads filament hints (#112233, #AABBCC) BEFORE stripping
    #    - passes stripped working.3mf (no Metadata/project_settings.config) to CLI
    fake_app = tmp_path / "FakeBambu.app" / "Contents"
    profiles_root = fake_app / "Resources" / "profiles" / "BBL"
    for sub in ("machine", "process", "filament"):
        (profiles_root / sub).mkdir(parents=True)
    (profiles_root / "machine" / "Bambu Lab P2S 0.4 nozzle.json").write_text(
        json.dumps(
            {
                "type": "machine",
                "name": "Bambu Lab P2S 0.4 nozzle",
                "from": "system",
                "printable_area": ["0x0", "256x0", "256x256", "0x256"],
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "process" / "0.20mm Standard @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "process",
                "name": "0.20mm Standard @BBL P2S",
                "from": "system",
                "layer_height": "0.2",
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "filament" / "Bambu PLA Basic @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu PLA Basic @BBL P2S",
                "from": "system",
                "filament_type": ["PLA"],
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "filament" / "Bambu PETG-CF @BBL P2S 0.4 nozzle.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu PETG-CF @BBL P2S 0.4 nozzle",
                "from": "system",
                "filament_type": ["PETG-CF"],
            }
        ),
        encoding="utf-8",
    )

    captured_3mf = tmp_path / "cli_received.3mf"
    captured_fils = tmp_path / "cli_filaments.json"
    fixture_src = FIXTURES_DIR / "normal_pla_p2s.gcode.3mf"
    mock_cli = fake_app / "MacOS" / "BambuStudio"
    mock_cli.parent.mkdir(parents=True)
    mock_cli.write_text(
        "#!/bin/sh\n"
        "OUT=''\n"
        "OUTDIR=''\n"
        "FILS=''\n"
        "LAST=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  case \"$1\" in\n"
        "    --export-3mf) shift; OUT=\"$1\" ;;\n"
        "    --outputdir) shift; OUTDIR=\"$1\" ;;\n"
        "    --load-filaments) shift; FILS=\"$1\" ;;\n"
        "    *) LAST=\"$1\" ;;\n"
        "  esac\n"
        "  shift\n"
        "done\n"
        f"cp \"$LAST\" \"{captured_3mf}\"\n"
        f"\"{sys.executable}\" -c 'import json, pathlib, sys; "
        f"paths=[p for p in sys.argv[1].split(\";\") if p]; "
        f"cols=[json.loads(pathlib.Path(p).read_text())[\"filament_colour\"][0] for p in paths]; "
        f"pathlib.Path(sys.argv[2]).write_text(json.dumps(cols))' \"$FILS\" \"{captured_fils}\"\n"
        f"cp \"{fixture_src}\" \"$OUTDIR/$OUT\"\n",
        encoding="utf-8",
    )
    os.chmod(mock_cli, os.stat(mock_cli).st_mode | stat.S_IXUSR)

    report = run_slicer_qa(
        pos_3mf,
        out_plate_path=tmp_path / "out.gcode.3mf",
        template_path=tmp_path / "nonexistent_tpl.3mf",
        cli_path=mock_cli,
    )
    assert report.ok is True
    assert captured_3mf.is_file()
    with zipfile.ZipFile(captured_3mf, "r") as zf:
        cli_members = {n.lower() for n in zf.namelist()}
        assert "metadata/project_settings.config" not in cli_members
        assert "metadata/model_settings.config" in cli_members
    # Hints from the original partial project_settings.config were preserved in --load-filaments!
    loaded_colors = json.loads(captured_fils.read_text(encoding="utf-8"))
    assert loaded_colors[:2] == ["#112233", "#AABBCC"]
    assert sha256_file(pos_3mf) == orig_sha


def test_single_plate_cost_metadata(tmp_path: Path) -> None:
    plate = tmp_path / "one.3mf"
    first = '<filament id="1" type="PLA" color="#ABCDEF" used_g="12" flush_g="1"/>'

    def parse(extra: str = "", *, extra_gcode: bool = False) -> SlicerQAReport:
        with zipfile.ZipFile(plate, "w") as archive:
            archive.writestr(
                "Metadata/slice_info.config", f"<config><plate>{first}{extra}</plate></config>"
            )
            archive.writestr("Metadata/plate_1.gcode", "; total layer number: 5\nG1 X1 E1\n")
            if extra_gcode:
                archive.writestr("Metadata/plate_2.gcode", "; total layer number: 5\n")
        return parse_sliced_3mf(plate)

    assert parse().total_weight_g == 12
    assert not parse(extra_gcode=True).ok
    assert not parse("</plate><plate>").ok
    assert not parse('<filament id="1" type="PETG" used_g="1"/>').ok
    assert not parse('<filament id="1" color="#FFFFFF" used_g="1"/>').ok
    assert not parse('<filament type="PLA" used_g="1"/>').ok


def test_bambu_0209_parser_fixes_flush_toolchanges_objects_regex_and_no_false_pass(
    tmp_path: Path,
) -> None:
    """Verify all 5 real Bambu Studio 02.09.02.62 parser and validation fixes."""
    cal = default_calibration_profile()

    # 1. Real 02.09.02.62 2-color archive:
    #    - slice_info omits flush_g -> integrated from FLUSH_START..FLUSH_END + Prime tower
    #    - 4245.6 mm flush + 728.0 mm prime tower on 59.85 g total -> 25.2% -> AMS_FLUSH_HIGH!
    #    - plate_1.json IDs (63, 64, 1000=wipe_tower) differ from slice_info identify_id (8, 12)
    #    - M620 S0A (initial load) -> S1A -> S0A -> 2 transitions
    #    - Version without 'generated by ' and comma-separated weights in G-code
    two_color_3mf = tmp_path / "bambu_0209_2color.gcode.3mf"
    slice_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>"
        '<header><header_item key="X-BBL-Client-Version" value="02.09.02.62"/></header>'
        "<plate>"
        '<metadata key="prediction" value="7792"/>'
        '<metadata key="weight" value="59.85"/>'
        '<metadata key="label_object_enabled" value="true"/>'
        '<object identify_id="8" name="gothic_nameplate_ams_2color" skipped="false"/>'
        '<object identify_id="12" name="heavy_duty_hook_1_black" skipped="false"/>'
        '<filament id="1" type="PLA" color="#282D35" used_m="10.94" used_g="33.14"/>'
        '<filament id="2" type="PLA" color="#F3F5F8" used_m="8.81" used_g="26.71"/>'
        "</plate></config>"
    )
    plate_json = {
        "bbox_objects": [
            {
                "id": 63,
                "name": "gothic_nameplate_ams_2color",
                "bbox": [50.25, 55.98, 205.75, 92.02],
                "area": 5603.33,
            },
            {
                "id": 64,
                "name": "heavy_duty_hook_1_black",
                "bbox": [23.8, 159.8, 85.2, 188.2],
                "area": 942.21,
            },
            {
                "id": 1000,
                "name": "wipe_tower",
                "bbox": [11.78, 216.8, 39.21, 243.58],
                "area": 0.0,
            },
        ]
    }
    proj_cfg = {
        "printer_model": "Bambu Lab P2S",
        "printable_area": ["0x0", "256x0", "256x256", "0x256"],
        "curr_bed_type": "Textured PEI Plate",
        "xy_hole_compensation": "0",
        "sparse_infill_pattern": "gyroid",
    }
    gcode_text = "\n".join(
        [
            "; BambuStudio 02.09.02.62",
            "; model printing time: 2h 9m 32s; total estimated time: 2h 9m 52s",
            "; total layer number: 80",
            "; total filament weight [g] : 33.14,26.71",
            "M83",
            "M620 S0A",
            "M620 S0A",  # duplicate load in P2S start gcode -> NOT a swap
            "; FEATURE: Prime tower",
            "G1 X20 Y220 E364.0",
            "M620 S1A",  # swap #1
            "; FLUSH_START",
            "G1 E2122.8 F500",
            "G1 E-2.0 F1800",  # negative retract must not subtract
            "; FLUSH_END",
            "G1 X30 Y220 E364.0",  # still in Prime tower after FLUSH_END
            "; FEATURE: Outer wall",
            "G1 X50 Y50 E120.0",
            "M620 S0A",  # swap #2
            "; FLUSH_START",
            "G1 E2122.8 F500",
            "; FLUSH_END",
            "M620 S255",
        ]
    )
    with zipfile.ZipFile(two_color_3mf, "w") as zf:
        zf.writestr("Metadata/slice_info.config", slice_xml)
        zf.writestr("Metadata/plate_1.json", json.dumps(plate_json))
        zf.writestr("Metadata/project_settings.config", json.dumps(proj_cfg))
        zf.writestr("Metadata/plate_1.gcode", gcode_text)

    rep_2c = parse_sliced_3mf(two_color_3mf, profile=cal)
    assert rep_2c.ok is True
    assert rep_2c.status == "warn"
    assert rep_2c.slicer_version == "02.09.02.62"
    assert rep_2c.total_weight_g == pytest.approx(59.85)
    # 4245.6 mm flush + 728.0 mm prime tower ~= 15.075 g -> 25.2% > 25%
    assert rep_2c.total_flush_g == pytest.approx(15.075, abs=0.05)
    assert rep_2c.flush_ratio == pytest.approx(0.2519, abs=0.002)
    assert rep_2c.flush_warning is True
    assert any(w.code == "AMS_FLUSH_HIGH" for w in rep_2c.warnings)
    assert rep_2c.toolchanges == ["M620 S1A", "M620 S0A"]
    assert rep_2c.toolchange_count == 2

    # _merge_plate_objects joined by name fallback preserving identify_id & omitting wipe_tower
    assert len(rep_2c.plate_objects) == 2
    assert [o.identify_id for o in rep_2c.plate_objects] == [8, 12]
    assert rep_2c.plate_objects[0].bbox_mm == (50.25, 55.98, 205.75, 92.02)
    assert rep_2c.plate_objects[0].area_mm2 == pytest.approx(5603.33)
    assert rep_2c.plate_objects[1].bbox_mm == (23.8, 159.8, 85.2, 188.2)
    assert all(o.name != "wipe_tower" for o in rep_2c.plate_objects)

    lbl, extracted_objs = extract_plate_objects_from_3mf(two_color_3mf)
    assert lbl is True and len(extracted_objs) == 2
    assert extracted_objs[0].bbox_mm == (50.25, 55.98, 205.75, 92.02)

    # 2. G-code-only fallback (no slice_info): comma-separated weight + version + M82 + VFLUSH
    gcode_only_3mf = tmp_path / "gcode_only_0209.gcode.3mf"
    gcode_only = "\n".join(
        [
            "; BambuStudio 02.09.02.62",
            "; model printing time: 2h 9m 32s; total estimated time: 2h 9m 52s",
            "; total layer number: 80",
            "; total filament weight [g] : 33.14,26.71",
            "M82",
            "G92 E0",
            "M620 S0A",
            "; VFLUSH_START",
            ";VG1 E41.5 F523",
            ";VG1 E58.5 F523",
            "; VFLUSH_END",
            "; FEATURE: Prime tower",
            "G1 X10 Y10 E50.0",
            "G1 X20 Y10 E100.0",
        ]
    )
    with zipfile.ZipFile(gcode_only_3mf, "w") as zf:
        zf.writestr("Metadata/plate_1.gcode", gcode_only)

    rep_gc = parse_sliced_3mf(gcode_only_3mf, profile=cal)
    assert rep_gc.ok is True
    assert rep_gc.status == "pass"
    assert rep_gc.slicer_version == "02.09.02.62"
    assert rep_gc.estimated_time_s == 7792
    assert rep_gc.total_weight_g == pytest.approx(59.85)
    assert rep_gc.toolchange_count == 0
    # 100 mm VFLUSH + 100 mm absolute Prime tower = 200 mm @ 1.24 g/cm^3 ~= 0.5965 g
    assert rep_gc.total_flush_g == pytest.approx(0.5965, abs=0.01)

    # 3. No silent false-PASS: 200x200 Cool Plate 0.0 g fallback MUST hard-fail!
    fallback_bad_3mf = tmp_path / "fallback_200x200_0g.gcode.3mf"
    with zipfile.ZipFile(fallback_bad_3mf, "w") as zf:
        zf.writestr(
            "Metadata/slice_info.config",
            "<config><plate>"
            '<metadata key="prediction" value="3943"/>'
            '<metadata key="weight" value=""/>'
            '<filament id="1" type="PLA" used_m="15.10" used_g="0.00"/>'
            "</plate></config>",
        )
        zf.writestr(
            "Metadata/project_settings.config",
            json.dumps(
                {
                    "printable_area": ["0x0", "200x0", "200x200", "0x200"],
                    "curr_bed_type": "Cool Plate",
                    "xy_hole_compensation": "0",
                    "sparse_infill_pattern": "cubic",
                }
            ),
        )
        zf.writestr(
            "Metadata/plate_1.gcode",
            "; BambuStudio 02.09.02.62\n; total layer number: 80\n",
        )

    rep_bad = parse_sliced_3mf(fallback_bad_3mf, profile=cal)
    assert rep_bad.ok is False
    assert rep_bad.status == "fail"
    bad_codes = {w.code for w in rep_bad.warnings}
    assert "PRINTABLE_AREA_MISMATCH" in bad_codes
    assert "SLICE_ZERO_WEIGHT" in bad_codes
    assert "BED_TYPE_MISMATCH" in bad_codes

    # 4. Zero layers MUST hard-fail!
    zero_layers_3mf = tmp_path / "zero_layers.gcode.3mf"
    with zipfile.ZipFile(zero_layers_3mf, "w") as zf:
        zf.writestr(
            "Metadata/slice_info.config",
            '<config><plate><metadata key="weight" value="10.0"/>'
            '<filament id="1" type="PLA" used_m="3.3" used_g="10.0"/></plate></config>',
        )
        zf.writestr("Metadata/plate_1.gcode", "; BambuStudio 02.09.02.62\nG28\n")
    rep_zl = parse_sliced_3mf(zero_layers_3mf, profile=cal)
    assert rep_zl.ok is False and rep_zl.status == "fail"
    assert any(w.code == "SLICE_ZERO_LAYERS" and w.is_hard_fail for w in rep_zl.warnings)


def test_xml_xxe_malformed_and_zip_slip_safety(tmp_path: Path) -> None:
    """Warning 3: Rejects DOCTYPE/ENTITY XML, malformed XML, and zip-slip member paths."""
    # 3A: DOCTYPE / ENTITY injection in slice_info.config -> fail-closed SlicerQAReport
    xxe_3mf = tmp_path / "xxe.gcode.3mf"
    with zipfile.ZipFile(xxe_3mf, "w") as zf:
        zf.writestr(
            "Metadata/slice_info.config",
            '<?xml version="1.0"?>'
            '<!DOCTYPE config [<!ENTITY bomb "expanded">]>'
            '<config><plate><metadata key="prediction" value="10"/></plate></config>',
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


@pytest.mark.live_bambu
@pytest.mark.skipif(
    detect_bambu_studio_cli() is None,
    reason="BambuStudio.app CLI not installed on this host",
)
def test_live_bambu_studio_cli_end_to_end_p2s_slicing(tmp_path: Path) -> None:
    """Live macOS BambuStudio CLI verification: auto-profiles, shift, by-object, zero leak."""
    cal = default_calibration_profile()
    repo_result_json = resolve_repo_root() / "result.json"
    assert not repo_result_json.exists()

    # 1. Centered negative-XY single-color part (NO p2s_base_template.3mf!)
    box = bd.Box(80.0, 60.0, 14.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    exp_single = export_iteration_artifacts(box, tmp_path / "single", material="pla_basic")
    orig_sha = exp_single.threemf_sha256

    rep_single = run_slicer_qa(
        exp_single.threemf_path,
        out_plate_path=tmp_path / "single" / "plate.gcode.3mf",
        template_path=tmp_path / "nonexistent_template.3mf",
        profile=cal,
    )
    assert rep_single.ok is True
    assert rep_single.status == "pass"
    assert rep_single.layer_count == 70
    assert rep_single.total_weight_g > 10.0
    assert rep_single.toolchange_count == 0
    assert len(rep_single.plate_objects) == 1
    assert rep_single.plate_objects[0].bbox_mm == pytest.approx((88.0, 98.0, 168.0, 158.0), abs=0.5)
    assert sha256_file(exp_single.threemf_path) == orig_sha
    assert not repo_result_json.exists()

    # 2. Close 2-object print-by-object -> structured CLI_SLICING_BY_OBJECT_COLLISION (-63)
    b1 = bd.Box(40.0, 40.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).locate(
        bd.Location((-28.0, 0.0, 0.0))
    )
    b2 = bd.Box(40.0, 40.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).locate(
        bd.Location((28.0, 0.0, 0.0))
    )
    exp_col = export_iteration_artifacts(
        bd.Compound([b1, b2]),
        tmp_path / "close_by_obj",
        material="pla_basic",
        part_slots=[1, 2],
    )
    rep_col = run_slicer_qa(
        exp_col.threemf_path,
        out_plate_path=tmp_path / "close_by_obj" / "plate.gcode.3mf",
        template_path=tmp_path / "nonexistent_template.3mf",
        profile=cal,
        print_sequence="by object",
    )
    assert rep_col.ok is False
    assert rep_col.status == "fail"
    assert any(
        w.code == "CLI_SLICING_BY_OBJECT_COLLISION" and w.is_hard_fail for w in rep_col.warnings
    )
    assert not repo_result_json.exists()

    # 3. Wide 2-object print-by-object (slots 1 & 2) -> PASS with 1 color swap & populated bboxes
    b3 = bd.Box(30.0, 30.0, 14.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).locate(
        bd.Location((-72.0, 0.0, 0.0))
    )
    b4 = bd.Box(30.0, 30.0, 14.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).locate(
        bd.Location((72.0, 0.0, 0.0))
    )
    exp_wide = export_iteration_artifacts(
        bd.Compound([b3, b4]),
        tmp_path / "wide_by_obj",
        material="pla_basic",
        part_slots=[1, 2],
    )
    rep_wide = run_slicer_qa(
        exp_wide.threemf_path,
        out_plate_path=tmp_path / "wide_by_obj" / "plate.gcode.3mf",
        template_path=tmp_path / "nonexistent_template.3mf",
        profile=cal,
        print_sequence="by object",
    )
    assert rep_wide.ok is True
    assert rep_wide.status == "pass"
    assert rep_wide.toolchange_count == 1
    assert [f.slot for f in rep_wide.filament_usage] == [1, 2]
    assert len(rep_wide.plate_objects) == 2
    assert all(o.bbox_mm is not None and o.area_mm2 is not None for o in rep_wide.plate_objects)
    assert not repo_result_json.exists()

    # 4. Small 2-color by-layer -> high AMS flush triggers AMS_FLUSH_HIGH via real VFLUSH/prime
    s1 = bd.Box(14.0, 14.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).locate(
        bd.Location((-14.0, 0.0, 0.0))
    )
    s2 = bd.Box(14.0, 14.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)).locate(
        bd.Location((14.0, 0.0, 0.0))
    )
    exp_2c = export_iteration_artifacts(
        bd.Compound([s1, s2]),
        tmp_path / "high_flush_live",
        material="pla_basic",
        part_slots=[1, 2],
    )
    rep_2c = run_slicer_qa(
        exp_2c.threemf_path,
        out_plate_path=tmp_path / "high_flush_live" / "plate.gcode.3mf",
        template_path=tmp_path / "nonexistent_template.3mf",
        profile=cal,
        print_sequence="by layer",
    )
    assert rep_2c.ok is True
    assert rep_2c.status == "warn"
    assert rep_2c.total_flush_g > 5.0
    assert rep_2c.flush_warning is True
    assert any(w.code == "AMS_FLUSH_HIGH" for w in rep_2c.warnings)
    assert not repo_result_json.exists()

    # 5. Oversized 300 mm model -> structured CLI_OUTSIDE_PRINT_VOLUME (exit 206)
    big = bd.Box(300.0, 40.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    exp_big = export_iteration_artifacts(big, tmp_path / "oversized", material="pla_basic")
    rep_big = run_slicer_qa(
        exp_big.threemf_path,
        out_plate_path=tmp_path / "oversized" / "plate.gcode.3mf",
        template_path=tmp_path / "nonexistent_template.3mf",
        profile=cal,
    )
    assert rep_big.ok is False
    assert rep_big.status == "fail"
    assert any(w.code == "CLI_OUTSIDE_PRINT_VOLUME" and w.is_hard_fail for w in rep_big.warnings)
    assert not repo_result_json.exists()


def test_unmarked_live_bambu_name_stays_isolated(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    """Substring 'live_bambu' in a test name or ambient env var must NOT disable CLI isolation."""
    from tests.conftest import apply_bambu_cli_isolation

    assert os.environ.get("HARNESS_BAMBU_STUDIO_CLI", "").endswith("NoBambuStudioCLI")
    assert os.environ.get("HARNESS_BAMBU_STUDIO_APP", "").endswith("NoBambuStudio.app")
    assert detect_bambu_studio_cli() is None

    # Even if an ambient HARNESS_BAMBU_STUDIO_CLI env var is already set, unmarked tests isolate
    monkeypatch.setenv(
        "HARNESS_BAMBU_STUDIO_CLI",
        "/Applications/BambuStudio.app/Contents/MacOS/BambuStudio",
    )
    isolated = apply_bambu_cli_isolation(monkeypatch, request, tmp_path)
    assert isolated is True
    assert os.environ["HARNESS_BAMBU_STUDIO_CLI"] == str(tmp_path / "NoBambuStudioCLI")
    assert os.environ["HARNESS_BAMBU_STUDIO_APP"] == str(tmp_path / "NoBambuStudio.app")


@pytest.mark.live_bambu
def test_marked_live_bambu_skips_cli_isolation() -> None:
    """Explicit @pytest.mark.live_bambu disables the autouse NoBambuStudioCLI isolation."""
    assert not os.environ.get("HARNESS_BAMBU_STUDIO_CLI", "").endswith("NoBambuStudioCLI")
    assert not os.environ.get("HARNESS_BAMBU_STUDIO_APP", "").endswith("NoBambuStudio.app")


def _write_real_style_p2s_archive(
    out_path: Path,
    *,
    gcode: str,
    md5_value: str | None = "AUTO",
    prediction_s: int = 600,
    weight_g: float = 8.0,
    xml_flush_g: float | None = None,
    include_plate_png: bool = True,
) -> Path:
    """Create a realistic Bambu Studio 02.09 style .gcode.3mf fixture for P1-A checks."""
    flush_attr = f' flush_g="{xml_flush_g:.2f}"' if xml_flush_g is not None else ""
    slice_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>"
        '<header><header_item key="X-BBL-Client-Version" value="02.09.02.62"/></header>'
        "<plate>"
        f'<metadata key="prediction" value="{prediction_s}"/>'
        f'<metadata key="weight" value="{weight_g:.2f}"/>'
        f'<filament id="1" type="PLA" color="#F4D03F" used_m="2.65" '
        f'used_g="{weight_g:.2f}"{flush_attr}/>'
        "</plate></config>"
    )
    proj_cfg = {
        "printer_model": "Bambu Lab P2S",
        "printer_settings_id": "Bambu Lab P2S 0.4 nozzle",
        "printable_area": ["0x0", "256x0", "256x256", "0x256"],
        "curr_bed_type": "Textured PEI Plate",
        "xy_hole_compensation": "0",
        "sparse_infill_pattern": "gyroid",
    }
    gcode_bytes = gcode.encode("utf-8")
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Metadata/slice_info.config", slice_xml)
        zf.writestr("Metadata/project_settings.config", json.dumps(proj_cfg))
        zf.writestr("Metadata/plate_1.gcode", gcode_bytes)
        if include_plate_png:
            zf.writestr("Metadata/plate_1.png", b"\x89PNG\r\n\x1a\n")
        if md5_value == "AUTO":
            digest = hashlib.md5(gcode_bytes, usedforsecurity=False).hexdigest().upper()
            zf.writestr("Metadata/plate_1.gcode.md5", digest)
        elif md5_value is not None:
            zf.writestr("Metadata/plate_1.gcode.md5", md5_value)
    return out_path


def test_cli_source_and_profile_checks_with_stubbed_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate the native app boundary, never execute a binary."""
    from harness.validators import slicer_qa
    from tests.test_bambu_profiles import _make_minimal_p2s_bbl_tree

    contents = tmp_path / "Fixture.app" / "Contents"
    cli = contents / "MacOS" / "BambuStudio"
    cli.parent.mkdir(parents=True)
    cli.write_bytes(bytes.fromhex("cffaedfe"))
    cli.chmod(0o700)
    (contents / "Info.plist").touch()
    _make_minimal_p2s_bbl_tree(contents / "Resources" / "profiles" / "BBL")
    model = tmp_path / "model.stl"
    model.write_bytes(b"fixture")
    plate = tmp_path / "plate.gcode.3mf"
    calls = []

    def fake_run(cmd: list[str], **_: object) -> SimpleNamespace:
        calls.append(cmd)
        out = Path(cmd[cmd.index("--outputdir") + 1]) / plate.name
        _write_real_style_p2s_archive(
            out,
            gcode=(
                "; total layer number: 5\n;======== P2S start gcode==========\n"
                "M140 S55\nM109 S220\n"
            ),
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(slicer_qa, "subprocess", SimpleNamespace(run=fake_run))
    result = run_slicer_qa(model, cli_path=cli, template_path=tmp_path / "missing.3mf")
    assert result.ok and result.source == "bambu_cli"
    assert result.plate_sha256 == sha256_file(plate)
    assert parse_sliced_3mf(plate).source == "unknown"
    assert len(calls) == 1

    model = tmp_path / "model.3mf"
    for label in ("PETG-CF", "TPU", ""):
        with zipfile.ZipFile(model, "w") as archive:
            archive.writestr(
                "Metadata/project_settings.config", json.dumps({"filament_type": [label]})
            )
        report = run_slicer_qa(model, cli_path=cli, template_path=tmp_path / "missing.3mf")
        assert not report.ok and report.source == "unknown"
        assert report.plate_path is None
    assert len(calls) == 2  # only PETG-CF reached the CLI, which returned PLA


def test_plate_gcode_md5_verification_mismatch_missing_and_recompute(tmp_path: Path) -> None:
    """Verify GCODE_MD5_MISMATCH hard-fail, GCODE_MD5_MISSING warn, and recompute helper."""
    valid_p2s_gcode = (
        "; HEADER_BLOCK_START\n"
        "; BambuStudio 02.09.02.62\n"
        "; total layer number: 30\n"
        "; HEADER_BLOCK_END\n"
        "; CONFIG_BLOCK_START\n"
        "; layer_height = 0.2\n"
        "; CONFIG_BLOCK_END\n"
        "; EXECUTABLE_BLOCK_START\n"
        ";======== P2S start gcode==========\n"
        "  M140 S55 ; heat heatbed first\n"
        "  M109 S220\n"
        "M620 S0A\n"
        "G1 X128 Y128 E1.5\n"
        "M140 S0 ; turn off bed\n"
    )

    # 1. Valid real P2S slice with matching MD5 -> PASS
    ok_plate = _write_real_style_p2s_archive(tmp_path / "ok.gcode.3mf", gcode=valid_p2s_gcode)
    rep_ok = parse_sliced_3mf(ok_plate)
    assert rep_ok.ok is True
    assert rep_ok.status == "pass"
    assert rep_ok.warnings == []

    # 2. Mismatched MD5 -> hard-fail GCODE_MD5_MISMATCH
    bad_md5_plate = _write_real_style_p2s_archive(
        tmp_path / "bad_md5.gcode.3mf",
        gcode=valid_p2s_gcode,
        md5_value="00000000000000000000000000000000",
    )
    rep_bad = parse_sliced_3mf(bad_md5_plate)
    assert rep_bad.ok is False
    assert rep_bad.status == "fail"
    assert any(
        w.code == "GCODE_MD5_MISMATCH" and w.is_hard_fail and w.severity is Severity.CRITICAL
        for w in rep_bad.warnings
    )

    # 3. Malformed MD5 string -> hard-fail GCODE_MD5_MISMATCH
    malformed_plate = _write_real_style_p2s_archive(
        tmp_path / "malformed_md5.gcode.3mf",
        gcode=valid_p2s_gcode,
        md5_value="not-a-valid-md5",
    )
    rep_mal = parse_sliced_3mf(malformed_plate)
    assert rep_mal.ok is False
    assert any(w.code == "GCODE_MD5_MISMATCH" and w.is_hard_fail for w in rep_mal.warnings)

    # 4. recompute_plate_gcode_md5 fixes out_path (leaving source untouched) AND in-place
    fixed_copy = tmp_path / "fixed_copy.gcode.3mf"
    orig_bad_sha = sha256_file(bad_md5_plate)
    digests = recompute_plate_gcode_md5(bad_md5_plate, out_path=fixed_copy)
    expected_digest = (
        hashlib.md5(valid_p2s_gcode.encode("utf-8"), usedforsecurity=False).hexdigest().upper()
    )
    assert digests == {"Metadata/plate_1.gcode": expected_digest}
    assert sha256_file(bad_md5_plate) == orig_bad_sha
    assert parse_sliced_3mf(fixed_copy).ok is True

    # In-place recompute restores clean PASS
    digests_inplace = recompute_plate_gcode_md5(bad_md5_plate)
    assert digests_inplace == {"Metadata/plate_1.gcode": expected_digest}
    rep_fixed = parse_sliced_3mf(bad_md5_plate)
    assert rep_fixed.ok is True
    assert rep_fixed.status == "pass"

    # 5. Missing MD5 on real slicer archive -> GCODE_MD5_MISSING warning
    missing_md5_plate = _write_real_style_p2s_archive(
        tmp_path / "missing_md5.gcode.3mf",
        gcode=valid_p2s_gcode,
        md5_value=None,
    )
    rep_missing = parse_sliced_3mf(missing_md5_plate)
    assert rep_missing.ok is True
    assert rep_missing.status == "warn"
    assert any(w.code == "GCODE_MD5_MISSING" for w in rep_missing.warnings)

    # recompute_plate_gcode_md5 adds missing sidecars for multi-plate archives too
    multi_plate = tmp_path / "multi_plate.gcode.3mf"
    with zipfile.ZipFile(multi_plate, "w") as zf:
        zf.writestr("Metadata/plate_1.gcode", "; total layer number: 5\nG1 X1 E1\n")
        zf.writestr("Metadata/plate_2.gcode", "; total layer number: 6\nG1 X2 E2\n")
    multi_digests = recompute_plate_gcode_md5(multi_plate)
    assert set(multi_digests) == {"Metadata/plate_1.gcode", "Metadata/plate_2.gcode"}
    with zipfile.ZipFile(multi_plate, "r") as zf:
        assert zf.read("Metadata/plate_1.gcode.md5").decode("ascii") == multi_digests[
            "Metadata/plate_1.gcode"
        ]
        assert zf.read("Metadata/plate_2.gcode.md5").decode("ascii") == multi_digests[
            "Metadata/plate_2.gcode"
        ]

    # Archive with no plate G-code raises ValueError fail-closed
    no_gcode = tmp_path / "no_gcode.3mf"
    with zipfile.ZipFile(no_gcode, "w") as zf:
        zf.writestr("Metadata/slice_info.config", "<config/>")
    with pytest.raises(ValueError, match="no Metadata/plate_\\*\\.gcode"):
        recompute_plate_gcode_md5(no_gcode)


def test_strict_p2s_start_gcode_and_heating_verification(tmp_path: Path) -> None:
    """Real P2S slices without ';======== P2S start gcode' or M140/M109 hard-fail."""
    # 1. Spoofed P2S banner inside CONFIG_BLOCK only, while executable block uses X1 start gcode
    spoofed_x1_gcode = (
        "; HEADER_BLOCK_START\n"
        "; BambuStudio 02.09.02.62\n"
        "; total layer number: 25\n"
        "; HEADER_BLOCK_END\n"
        "; CONFIG_BLOCK_START\n"
        "; machine_start_gcode = ;======== P2S start gcode==========\\nM140 S55\\nM109 S220\n"
        "; CONFIG_BLOCK_END\n"
        "; EXECUTABLE_BLOCK_START\n"
        ";===== machine: X1-0.4 ====================\n"
        "M140 S55\n"
        "M109 S220\n"
        "G1 X128 Y128 E1.0\n"
    )
    x1_plate = _write_real_style_p2s_archive(
        tmp_path / "x1_spoof.gcode.3mf", gcode=spoofed_x1_gcode
    )
    rep_x1 = parse_sliced_3mf(x1_plate)
    assert rep_x1.ok is False
    assert rep_x1.status == "fail"
    assert any(
        w.code == "MACHINE_START_GCODE_MISMATCH"
        and w.is_hard_fail
        and "P2S start gcode" in w.message
        for w in rep_x1.warnings
    )

    # 2. Has P2S banner but missing M140 heating (only end-of-print M140 S0) & missing M109
    no_heat_gcode = (
        "; HEADER_BLOCK_START\n"
        "; BambuStudio 02.09.02.62\n"
        "; total layer number: 25\n"
        "; HEADER_BLOCK_END\n"
        "; EXECUTABLE_BLOCK_START\n"
        ";======== P2S start gcode==========\n"
        "G28\n"
        "G1 X128 Y128 E1.0\n"
        "M140 S0 ; turn off bed\n"
    )
    no_heat_plate = _write_real_style_p2s_archive(
        tmp_path / "no_heat.gcode.3mf", gcode=no_heat_gcode
    )
    rep_nh = parse_sliced_3mf(no_heat_plate)
    assert rep_nh.ok is False
    assert rep_nh.status == "fail"
    mismatch_warnings = [w for w in rep_nh.warnings if w.code == "MACHINE_START_GCODE_MISMATCH"]
    assert len(mismatch_warnings) == 1
    assert "M140" in mismatch_warnings[0].message and "M109" in mismatch_warnings[0].message

    # 3. Explicit strict_p2s_checks=True enforces P2S checks even on minimal synthetic fixtures
    rep_strict = parse_sliced_3mf(
        FIXTURES_DIR / "normal_pla_p2s.gcode.3mf", strict_p2s_checks=True
    )
    assert rep_strict.ok is False
    codes = {w.code for w in rep_strict.warnings}
    assert "MACHINE_START_GCODE_MISMATCH" in codes
    assert "GCODE_MD5_MISSING" in codes


def test_fit_coupon_rd_budget_warning_and_flush_priority_inversion(tmp_path: Path) -> None:
    """Verify COUPON_BUDGET_EXCEEDED boundaries and real G-code flush beating XML flush_g."""
    valid_p2s_gcode = (
        "; HEADER_BLOCK_START\n"
        "; BambuStudio 02.09.02.62\n"
        "; total layer number: 30\n"
        "; HEADER_BLOCK_END\n"
        "; EXECUTABLE_BLOCK_START\n"
        ";======== P2S start gcode==========\n"
        "M140 S55\n"
        "M109 S220\n"
        "M620 S0A\n"
        "G1 X128 Y128 E1.0\n"
    )

    # 1. Exactly at coupon budget (900 s, 15.0 g) -> PASS (no warning)
    at_limit = _write_real_style_p2s_archive(
        tmp_path / "coupon_ok.gcode.3mf",
        gcode=valid_p2s_gcode,
        prediction_s=900,
        weight_g=15.0,
    )
    rep_lim = parse_sliced_3mf(at_limit, preset="fit_coupon_rd")
    assert rep_lim.ok is True
    assert rep_lim.status == "pass"
    assert not any(w.code == "COUPON_BUDGET_EXCEEDED" for w in rep_lim.warnings)

    # 2. Over time budget (901 s) -> COUPON_BUDGET_EXCEEDED warning
    over_time = _write_real_style_p2s_archive(
        tmp_path / "coupon_slow.gcode.3mf",
        gcode=valid_p2s_gcode,
        prediction_s=901,
        weight_g=8.0,
    )
    rep_slow = parse_sliced_3mf(over_time, preset="fit_coupon_rd")
    assert rep_slow.ok is True
    assert rep_slow.status == "warn"
    assert any(
        w.code == "COUPON_BUDGET_EXCEEDED" and not w.is_hard_fail for w in rep_slow.warnings
    )

    # 3. Over mass budget (15.1 g) -> COUPON_BUDGET_EXCEEDED warning
    over_mass = _write_real_style_p2s_archive(
        tmp_path / "coupon_heavy.gcode.3mf",
        gcode=valid_p2s_gcode,
        prediction_s=600,
        weight_g=15.1,
    )
    rep_heavy = parse_sliced_3mf(over_mass, preset="fit_coupon_rd")
    assert rep_heavy.ok is True
    assert rep_heavy.status == "warn"
    assert any(w.code == "COUPON_BUDGET_EXCEEDED" for w in rep_heavy.warnings)

    # 4. Real G-code FLUSH_START / Prime tower overrides fabricated XML flush_g="0.10"
    real_flush_gcode = (
        valid_p2s_gcode
        + "; flush weight [g] = 0.20\n"
        + "M83\n"
        + "; FLUSH_START\n"
        + "G1 E2500.0 F500\n"
        + "; FLUSH_END\n"
        + "; FEATURE: Prime tower\n"
        + "G1 X30 Y220 E500.0\n"
    )
    flush_priority_plate = _write_real_style_p2s_archive(
        tmp_path / "flush_priority.gcode.3mf",
        gcode=real_flush_gcode,
        prediction_s=1800,
        weight_g=20.0,
        xml_flush_g=0.10,
    )
    rep_fp = parse_sliced_3mf(flush_priority_plate)
    # 3000 mm @ ~3.02 mg/mm ~= 9.06 g (> 45% of 20 g) MUST beat fabricated XML flush_g=0.10!
    assert rep_fp.total_flush_g > 8.0
    assert rep_fp.flush_warning is True
    assert any(w.code == "AMS_FLUSH_HIGH" for w in rep_fp.warnings)

    # 5. Legacy XML flush_g still works as last-resort fallback when G-code has zero flush markers
    xml_only_plate = _write_real_style_p2s_archive(
        tmp_path / "xml_flush_fallback.gcode.3mf",
        gcode=valid_p2s_gcode,
        prediction_s=600,
        weight_g=12.0,
        xml_flush_g=1.25,
    )
    rep_xml = parse_sliced_3mf(xml_only_plate)
    assert rep_xml.total_flush_g == pytest.approx(1.25)

    # 6. Invalid preset raises ValueError
    with pytest.raises(ValueError, match="Invalid slicer preset"):
        parse_sliced_3mf(at_limit, preset="bogus_preset")  # type: ignore[arg-type]


@pytest.mark.live_bambu
@pytest.mark.skipif(
    detect_bambu_studio_cli() is None,
    reason="BambuStudio.app CLI not installed on this host",
)
def test_live_bambu_p2s_start_gcode_md5_and_fit_coupon_rd(tmp_path: Path) -> None:
    """Live BambuStudio 02.09.02.62 check: P2S start G-code, MD5 recompute, and fit_coupon_rd."""
    cal = default_calibration_profile()
    repo_result_json = resolve_repo_root() / "result.json"
    assert not repo_result_json.exists()

    # 1. Small fast fit coupon with fit_coupon_rd + overrides (temps, flow, PA M900 K)
    coupon = bd.Box(24.0, 16.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    exp_coupon = export_iteration_artifacts(coupon, tmp_path / "coupon", material="pla_basic")
    plate_coupon = tmp_path / "coupon" / "plate.gcode.3mf"
    rep_coupon = run_slicer_qa(
        exp_coupon.threemf_path,
        out_plate_path=plate_coupon,
        template_path=tmp_path / "no_tpl.3mf",
        profile=cal,
        preset="fit_coupon_rd",
        overrides=SlicerProfileOverrides(
            nozzle_temp_c=215,
            bed_temp_c=60,
            flow_ratio=0.96,
            pressure_advance_k=0.025,
        ),
    )
    assert rep_coupon.ok is True
    assert rep_coupon.status == "pass"
    assert rep_coupon.warnings == []
    assert rep_coupon.estimated_time_s <= 900
    assert rep_coupon.total_weight_g <= 15.0
    assert not repo_result_json.exists()

    with zipfile.ZipFile(plate_coupon, "r") as zf:
        assert "Metadata/plate_1.gcode.md5" in zf.namelist()
        gcode_txt = zf.read("Metadata/plate_1.gcode").decode("utf-8")
        ps_cfg = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        assert ";======== P2S start gcode" in gcode_txt
        assert "M140 S60" in gcode_txt
        assert "M109 S215" in gcode_txt
        assert "M900 K0.025" in gcode_txt
        assert ps_cfg["wall_loops"] == "2"
        assert ps_cfg["sparse_infill_density"] == "10%"
        assert ps_cfg["sparse_infill_pattern"] == "gyroid"
        assert ps_cfg["top_shell_layers"] == "3"
        assert ps_cfg["bottom_shell_layers"] == "2"
        assert ps_cfg["xy_hole_compensation"] == "0"

    # 2. Tamper plate_1.gcode -> GCODE_MD5_MISMATCH hard-fail -> recompute restores PASS
    tampered = tmp_path / "coupon_tampered.gcode.3mf"
    with zipfile.ZipFile(plate_coupon, "r") as zin, zipfile.ZipFile(
        tampered, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for name in zin.namelist():
            payload = zin.read(name)
            if name == "Metadata/plate_1.gcode":
                payload += b"\n; post-process comment\n"
            zout.writestr(name, payload)

    rep_tampered = parse_sliced_3mf(tampered, profile=cal, preset="fit_coupon_rd")
    assert rep_tampered.ok is False
    assert any(w.code == "GCODE_MD5_MISMATCH" and w.is_hard_fail for w in rep_tampered.warnings)

    recompute_plate_gcode_md5(tampered)
    rep_recomputed = parse_sliced_3mf(tampered, profile=cal, preset="fit_coupon_rd")
    assert rep_recomputed.ok is True
    assert rep_recomputed.status == "pass"

    # 3. Oversized block under fit_coupon_rd emits COUPON_BUDGET_EXCEEDED warning
    huge = bd.Box(90.0, 90.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    exp_huge = export_iteration_artifacts(huge, tmp_path / "huge_coupon", material="pla_basic")
    rep_huge = run_slicer_qa(
        exp_huge.threemf_path,
        out_plate_path=tmp_path / "huge_coupon" / "plate.gcode.3mf",
        template_path=tmp_path / "no_tpl.3mf",
        profile=cal,
        preset="fit_coupon_rd",
    )
    assert rep_huge.ok is True
    assert rep_huge.status == "warn"
    assert any(w.code == "COUPON_BUDGET_EXCEEDED" for w in rep_huge.warnings)
    assert not repo_result_json.exists()


def test_bbs_3mf_replaces_project_settings_and_handles_multi_ams_and_vt_tray(
    tmp_path: Path,
) -> None:
    """BBS 3MFs replace partial project_settings.config (never delete under BBS header),
    emit 6 filament profiles for slot=6, and remap vt_tray extruder=254->1 in temp working.3mf.
    """
    fake_app = tmp_path / "FakeBambu.app" / "Contents"
    profiles_root = fake_app / "Resources" / "profiles" / "BBL"
    for sub in ("machine", "process", "filament"):
        (profiles_root / sub).mkdir(parents=True)
    (profiles_root / "machine" / "Bambu Lab P2S 0.4 nozzle.json").write_text(
        json.dumps(
            {
                "type": "machine",
                "name": "Bambu Lab P2S 0.4 nozzle",
                "from": "system",
                "printable_area": ["0x0", "256x0", "256x256", "0x256"],
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "process" / "0.20mm Standard @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "process",
                "name": "0.20mm Standard @BBL P2S",
                "from": "system",
                "layer_height": "0.2",
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "filament" / "Bambu PLA Basic @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu PLA Basic @BBL P2S",
                "from": "system",
                "filament_type": ["PLA"],
                "filament_id": "GFA00",
                "nozzle_temperature": ["220", "220", "220"],
                "filament_extruder_variant": [
                    "Direct Drive Standard",
                    "Direct Drive High Flow",
                    "Direct Drive E3D High Flow",
                ],
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "filament" / "Bambu PETG-CF @BBL P2S 0.4 nozzle.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu PETG-CF @BBL P2S 0.4 nozzle",
                "from": "system",
                "filament_type": ["PETG-CF"],
                "filament_id": "GFT01",
                "nozzle_temperature": ["260", "260", "260"],
            }
        ),
        encoding="utf-8",
    )
    (profiles_root / "filament" / "Bambu TPU 95A HF @BBL P2S.json").write_text(
        json.dumps(
            {
                "type": "filament",
                "name": "Bambu TPU 95A HF @BBL P2S",
                "from": "system",
                "filament_type": ["TPU"],
                "filament_id": "GFU01",
                "nozzle_temperature": ["230", "230", "230"],
            }
        ),
        encoding="utf-8",
    )

    captured_3mf = tmp_path / "cli_received.3mf"
    captured_fil_count = tmp_path / "cli_fil_count.txt"
    fixture_src = FIXTURES_DIR / "normal_pla_p2s.gcode.3mf"
    mock_cli = fake_app / "MacOS" / "BambuStudio"
    mock_cli.parent.mkdir(parents=True)
    mock_cli.write_text(
        "#!/bin/sh\n"
        "OUT=''\n"
        "OUTDIR=''\n"
        "FILS=''\n"
        "LAST=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  case \"$1\" in\n"
        "    --export-3mf) shift; OUT=\"$1\" ;;\n"
        "    --outputdir) shift; OUTDIR=\"$1\" ;;\n"
        "    --load-filaments) shift; FILS=\"$1\" ;;\n"
        "    *) LAST=\"$1\" ;;\n"
        "  esac\n"
        "  shift\n"
        "done\n"
        f"cp \"$LAST\" \"{captured_3mf}\"\n"
        f"\"{sys.executable}\" -c 'import pathlib, sys; "
        f"pathlib.Path(sys.argv[2]).write_text(str(len([p for p in sys.argv[1].split(\";\") "
        f"if p])))' \"$FILS\" \"{captured_fil_count}\"\n"
        f"cp \"{fixture_src}\" \"$OUTDIR/$OUT\"\n",
        encoding="utf-8",
    )
    os.chmod(mock_cli, os.stat(mock_cli).st_mode | stat.S_IXUSR)

    # 1. Multi-AMS slot=6 BBS 3MF from write_bambu_3mf
    box_mesh = trimesh.creation.box((20.0, 20.0, 10.0))
    box_mesh.apply_translation([0.0, 0.0, 5.0])
    slot6_3mf = write_bambu_3mf(
        [
            ThreeMFObjectSpec(
                name="slot6_cube",
                parts=[ThreeMFPartSpec(name="body", mesh=box_mesh, extruder=6)],
            )
        ],
        tmp_path / "slot6.3mf",
        ams_overrides={6: AmsSlotOverride(material_id="pla_basic", color_hex="#0EA5E9")},
    )
    orig_slot6_sha = sha256_file(slot6_3mf)

    rep6 = run_slicer_qa(
        slot6_3mf,
        out_plate_path=tmp_path / "slot6.gcode.3mf",
        template_path=tmp_path / "no_tpl.3mf",
        cli_path=mock_cli,
    )
    assert rep6.ok is True
    assert sha256_file(slot6_3mf) == orig_slot6_sha
    assert int(captured_fil_count.read_text(encoding="utf-8")) == 6
    with zipfile.ZipFile(captured_3mf, "r") as zf:
        assert "Metadata/project_settings.config" in zf.namelist()
        ps = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        assert ps["from"] == "project"
        assert ps["printer_settings_id"] == "Bambu Lab P2S 0.4 nozzle"
        assert ps["print_settings_id"] == "0.20mm Standard @BBL P2S"
        assert ps["printable_height"] == "256"
        assert len(ps["filament_settings_id"]) == 6
        assert len(ps["filament_extruder_variant"]) == 6
        assert len(ps["nozzle_temperature"]) == 6
        assert ps["filament_colour"][5] == "#0EA5E9"

    # 2. External spool vt_tray=254 BBS 3MF: never balloons to 254 profiles; remaps extruder->1
    vt_3mf = write_bambu_3mf(
        [
            ThreeMFObjectSpec(
                name="vt_cube",
                parts=[
                    ThreeMFPartSpec(
                        name="body", mesh=box_mesh, extruder=254, material_id="tpu"
                    )
                ],
            )
        ],
        tmp_path / "vt254.3mf",
        ams_overrides={254: AmsSlotOverride(material_id="tpu", color_hex="#6B7280")},
    )
    orig_vt_sha = sha256_file(vt_3mf)
    rep_vt = run_slicer_qa(
        vt_3mf,
        out_plate_path=tmp_path / "vt254.gcode.3mf",
        template_path=tmp_path / "no_tpl.3mf",
        cli_path=mock_cli,
    )
    assert rep_vt.ok is True
    assert sha256_file(vt_3mf) == orig_vt_sha
    assert int(captured_fil_count.read_text(encoding="utf-8")) <= 4
    with zipfile.ZipFile(captured_3mf, "r") as zf:
        ms_txt = zf.read("Metadata/model_settings.config").decode("utf-8")
        assert 'value="254"' not in ms_txt
        assert 'value="1"' in ms_txt
        ps_vt = json.loads(zf.read("Metadata/project_settings.config").decode("utf-8"))
        assert ps_vt["printer_settings_id"] == "Bambu Lab P2S 0.4 nozzle"
        assert ps_vt["filament_type"][0] == "TPU"


@pytest.mark.live_bambu
@pytest.mark.skipif(
    detect_bambu_studio_cli() is None,
    reason="BambuStudio.app CLI not installed on this host",
)
def test_live_bambu_write_bambu_3mf_multi_ams_and_z_swap_zero_sigsegv(tmp_path: Path) -> None:
    """Live BambuStudio 02.09.02.62 regression: write_bambu_3mf & export_mesh_iteration_artifacts
    must slice cleanly with ok=True and ZERO CLI_EXIT_-11 SIGSEGV crashes across slot 1,
    multi-AMS slot 6, external vt_tray=254, and Z-band color swaps.
    """
    cal = default_calibration_profile()
    repo_result_json = resolve_repo_root() / "result.json"
    assert not repo_result_json.exists()

    cube = trimesh.creation.box((20.0, 20.0, 10.0))
    cube.apply_translation([0.0, 0.0, 5.0])

    # 1. export_mesh_iteration_artifacts (write_bambu_3mf single-body Track B/C path)
    mesh_exp = export_mesh_iteration_artifacts(cube, tmp_path / "mesh_slot1", material="pla_basic")
    rep1 = run_slicer_qa(
        mesh_exp.threemf_path,
        out_plate_path=tmp_path / "mesh_slot1" / "plate.gcode.3mf",
        template_path=tmp_path / "no_tpl.3mf",
        profile=cal,
    )
    assert rep1.ok is True, f"slot=1 failed: {rep1.message} / {rep1.warnings}"
    assert not any(w.code == "CLI_EXIT_-11" for w in rep1.warnings)

    # 2. Multi-AMS slot=6 via write_bambu_3mf
    slot6_3mf = write_bambu_3mf(
        [
            ThreeMFObjectSpec(
                name="slot6_cube",
                parts=[ThreeMFPartSpec(name="body", mesh=cube, extruder=6)],
            )
        ],
        tmp_path / "slot6.3mf",
        profile=cal,
        ams_overrides={6: AmsSlotOverride(material_id="pla_basic", color_hex="#0EA5E9")},
    )
    rep6 = run_slicer_qa(
        slot6_3mf,
        out_plate_path=tmp_path / "slot6.gcode.3mf",
        template_path=tmp_path / "no_tpl.3mf",
        profile=cal,
    )
    assert rep6.ok is True, f"slot=6 failed: {rep6.message} / {rep6.warnings}"
    assert not any(w.code == "CLI_EXIT_-11" for w in rep6.warnings)

    # 3. External spool vt_tray=254 via write_bambu_3mf
    vt_3mf = write_bambu_3mf(
        [
            ThreeMFObjectSpec(
                name="vt_cube",
                parts=[ThreeMFPartSpec(name="body", mesh=cube, extruder=254, material_id="tpu")],
            )
        ],
        tmp_path / "vt254.3mf",
        profile=cal,
        ams_overrides={254: AmsSlotOverride(material_id="tpu", color_hex="#6B7280")},
    )
    rep_vt = run_slicer_qa(
        vt_3mf,
        out_plate_path=tmp_path / "vt254.gcode.3mf",
        template_path=tmp_path / "no_tpl.3mf",
        profile=cal,
    )
    assert rep_vt.ok is True, f"vt_tray=254 failed: {rep_vt.message} / {rep_vt.warnings}"
    assert not any(w.code == "CLI_EXIT_-11" for w in rep_vt.warnings)

    # 4. Z-band color swap (2 slots, PLA Basic) via export_mesh_iteration_artifacts
    zswap_exp = export_mesh_iteration_artifacts(
        cube,
        tmp_path / "mesh_zswap",
        material="pla_basic",
        z_color_swaps=[
            ZColorBand(0.0, 5.0, slot=1, color_hex="#F4D03F"),
            ZColorBand(5.0, 10.0, slot=2, color_hex="#DC2626"),
        ],
    )
    rep_z = run_slicer_qa(
        zswap_exp.threemf_path,
        out_plate_path=tmp_path / "mesh_zswap" / "plate.gcode.3mf",
        template_path=tmp_path / "no_tpl.3mf",
        profile=cal,
    )
    assert rep_z.ok is True, f"z_swap failed: {rep_z.message} / {rep_z.warnings}"
    assert not any(w.code == "CLI_EXIT_-11" for w in rep_z.warnings)
    assert not repo_result_json.exists()
