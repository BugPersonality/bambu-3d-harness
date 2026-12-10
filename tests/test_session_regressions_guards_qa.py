"""Session 25f0981b regression tests: PreToolUse guards, Geometry QA, Retro, CircuitBreaker."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import build123d as bd
import pytest
import trimesh

from harness.cad_lib.profiles import default_calibration_profile
from harness.config import PrintFiles, ProjectFiles
from harness.contracts import (
    GeometryQAReport,
    MaterialId,
    Severity,
    SolidStabilitySummary,
    StudioArtifacts,
    StudioViewAsset,
)
from harness.guards import CircuitBreaker
from harness.guards.lock_guard import check_path_lock, find_enclosing_project_dir
from harness.guards.pre_tool import evaluate_hook_payload
from harness.guards.pre_tool.path_policy import check_single_path, is_protected_workshop_path
from harness.guards.pre_tool.shell_lexer import extract_script_path_candidates
from harness.guards.pre_tool.shell_policy import (
    _SCRIPT_DELETE_MUTATION_RE,
    _SCRIPT_WRITE_MUTATION_RE,
    evaluate_shell_command,
)
from harness.memory.retro_harvest import (
    _DEFECT_TO_CAL_RULE,
    PrintPostmortemRecord,
    _parse_existing_cal_rules,
    harvest_retro,
)
from harness.project import create_project, lock_iteration, next_iteration
from harness.validators import run_geometry_qa
from harness.validators.geometry_checks import check_cutter_zone_intersection
from tests.factories import REPO_ROOT


def _export_stl(shape: bd.Shape, path: Path) -> Path:
    bd.export_stl(shape, str(path), tolerance=0.015, angular_tolerance=0.05)
    return path


def _eval_shell(cmd: str, cwd: Path | str) -> dict[str, str]:
    return evaluate_hook_payload(
        {
            "hookEventName": "PreToolUse",
            "cwd": str(cwd),
            "toolCall": {
                "id": "call_reg",
                "name": "run_command",
                "args": {"CommandLine": cmd},
            },
        }
    )


# ---------------------------------------------------------------------------
# 1. PreToolUse ReDoS Linearity, Write/Delete Split, Python AST, and OSError Guards
# ---------------------------------------------------------------------------
def test_pre_tool_regex_is_strictly_linear_under_redos_inputs() -> None:
    """Friedl's unrolled balanced-arg pattern must handle >=100-char adversarial args in < 50 ms."""
    adversarial_inputs = [
        'open("' + "a" * 100 + '"',
        'open("' + "a" * 2000 + '"',
        "open(" + "(x)" * 100 + "a" * 100,
        "open(" + "f(x), " * 100 + "'r')",
        'os.open("' + "a" * 100 + '"',
        'os.open("' + "a" * 2000 + '"',
        "os.open(" + "(a)" * 100 + "b" * 100,
    ]
    for payload in adversarial_inputs:
        t0 = time.perf_counter()
        assert _SCRIPT_WRITE_MUTATION_RE.search(payload) is None
        assert _SCRIPT_DELETE_MUTATION_RE.search(payload) is None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0, f"Regex took {elapsed_ms:.1f} ms on len={len(payload)}"

    # End-to-end hook evaluation on unparseable Python (triggers regex fallback) must stay < 50 ms
    bad_py = 'python3 -c \'open("' + "a" * 200 + '"\''
    t0 = time.perf_counter()
    res = _eval_shell(bad_py, REPO_ROOT)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res["decision"] == "allow"
    assert elapsed_ms < 50.0, f"Hook took {elapsed_ms:.1f} ms on ReDoS probe"


def test_pre_tool_python_ast_eliminates_replace_and_docstring_false_denies(tmp_path: Path) -> None:
    """Python AST inspection avoids false denies on str.replace, docstrings, and safe writes."""
    # 1. `"a".replace("a", "b")` + docstring mentioning protected workshop/ must be ALLOWED
    cmd_replace_docstring = (
        "python3 -c '\n"
        '"""Read workshop/printer-calibration.json and avoid open("workshop/x", "w")."""\n'
        's = "abc".replace("a", "b")\n'
        "print(s)\n"
        "'"
    )
    assert _eval_shell(cmd_replace_docstring, REPO_ROOT)["decision"] == "allow"

    # 2. Reading workshop/printer-calibration.json + str.replace + writing to /tmp must be ALLOWED
    out_file = tmp_path / "derived.json"
    cmd_read_ws_write_tmp = (
        "python3 -c '\n"
        '"""Process workshop/printer-calibration.json safely."""\n'
        "from pathlib import Path\n"
        'root = Path(".")\n'
        'raw = (root / "workshop" / "printer-calibration.json").read_text()\n'
        f'Path("{out_file}").write_text(raw.replace("pla_basic", "pla_plus"))\n'
        "'"
    )
    assert _eval_shell(cmd_read_ws_write_tmp, REPO_ROOT)["decision"] == "allow"

    # 3. Read-only open() and os.open(O_RDONLY) on workshop/ must be ALLOWED
    cmd_ro_open = (
        'python3 -c \'import os; open("workshop/printer-calibration.json", "r"); '
        'os.open("workshop/printer-calibration.json", os.O_RDONLY)\''
    )
    assert _eval_shell(cmd_ro_open, REPO_ROOT)["decision"] == "allow"

    # 4. Copying FROM workshop/ TO tmp is read-only on workshop -> ALLOWED
    cmd_copy_from_ws = (
        f"python3 -c 'import shutil; "
        f'shutil.copy("workshop/printer-calibration.json", "{tmp_path / "copy.json"}")\''
    )
    assert _eval_shell(cmd_copy_from_ws, REPO_ROOT)["decision"] == "allow"

    # 5. Non-Python write mentioning "." (write-only -> for_delete=False) must be ALLOWED
    cmd_node_write = (
        f"node -e 'const fs=require(\"fs\"); const root=\".\"; "
        f'fs.writeFileSync("{tmp_path / "ok.txt"}", root)\''
    )
    assert _eval_shell(cmd_node_write, REPO_ROOT)["decision"] == "allow"


def test_pre_tool_python_ast_and_delete_split_block_real_attacks(tmp_path: Path) -> None:
    """Write vs delete mutations and AST path resolution still block all real attacks."""
    proj_dir = create_project(
        slug="ast-guard-test",
        goal="Verify AST guard blocks locked and workshop mutations",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    v1 = next_iteration(proj_dir, summary="locked", repo_root=tmp_path)
    (v1 / "model.py").write_text("# v1\n", encoding="utf-8")
    lock_iteration(proj_dir, "v001", reason="freeze")

    blocked_in_proj = [
        # Aliased Path division
        (
            "python3 -c 'from pathlib import Path as P; "
            '(P("iterations") / "v001" / "model.py").write_bytes(b"x")\''
        ),
        # 1-arg Path.replace (positional AND keyword target=!)
        (
            "python3 -c 'from pathlib import Path; "
            'Path("iterations/v001/model.py").replace("/tmp/moved.py")\''
        ),
        (
            "python3 -c 'from pathlib import Path; "
            'Path("iterations/v001/model.py").replace(target="/tmp/moved.py")\''
        ),
        # Dynamic __import__ and importlib.import_module bypasses
        'python3 -c \'__import__("shutil").rmtree("iterations/v001")\'',
        'python3 -c \'__import__("os").remove("iterations/v001/model.py")\'',
        (
            "python3 -c 'import importlib; "
            'importlib.import_module("os").remove("iterations/v001/model.py")\''
        ),
        'python3 -c \'__import__("subprocess").run(["rm", "-rf", "iterations/v001"])\'',
        'python3 -c \'m = __import__("o" + "s"); m.remove("iterations/v001/model.py")\'',
        # Aliased/shadowed O_RDONLY flag in os.open
        (
            "python3 -c 'from os import O_WRONLY as O_RDONLY; import os; "
            'os.open("iterations/v001/model.py", O_RDONLY)\''
        ),
        (
            "python3 -c 'from os import O_RDONLY; import os; O_RDONLY = 1; "
            'os.open("iterations/v001/model.py", O_RDONLY)\''
        ),
        # Aliased os.remove
        'python3 -c \'from os import remove as rm; rm("iterations/v001/model.py")\'',
        # Variable indirection + tainted dynamic reassignment
        (
            "python3 -c 'import os; "
            'p = os.path.join("iterations", "v001", "model.py"); '
            'p = os.environ.get("X", p); open(p, "w")\''
        ),
        # shutil.rmtree on ancestor "." -> for_delete=True catches descendant LOCKED iteration!
        'python3 -c \'import shutil; shutil.rmtree(".")\'',
        # shutil.move on locked directory
        'python3 -c \'import shutil; shutil.move("iterations/v001", "/tmp/stolen")\'',
        # eval() wrapping write to locked iteration
        'python3 -c \'eval("open(\\"iterations/v001/model.py\\", \\"w\\")")\'',
        # Multiline os.system payload caught by AST subprocess inspector
        'python3 -c \'import os; os.system("echo ok\\nrm -rf iterations/v001")\'',
        # Node destructive rmSync on "." -> for_delete=True catches descendant LOCKED iteration
        'node -e \'require("fs").rmSync(".", {recursive: true})\'',
    ]
    for cmd in blocked_in_proj:
        res = _eval_shell(cmd, proj_dir)
        assert res["decision"] == "deny", f"Expected deny in proj_dir for: {cmd!r}"

    # shutil.unpack_archive with omitted extract_dir inside LOCKED v001 or workshop/ -> DENIED
    assert (
        _eval_shell('python3 -c \'import shutil; shutil.unpack_archive("/tmp/x.zip")\'', v1)[
            "decision"
        ]
        == "deny"
    )
    assert (
        _eval_shell(
            'python3 -c \'import shutil; shutil.unpack_archive("/tmp/x.zip")\'',
            REPO_ROOT / "workshop",
        )["decision"]
        == "deny"
    )

    blocked_in_repo = [
        # Direct write to workshop/
        'python3 -c \'open("workshop/printer-calibration.json", "w").write("{}")\'',
        # Keyword target= Path.replace on workshop/maker.md
        (
            "python3 -c 'from pathlib import Path; "
            'Path("workshop/maker.md").replace(target="/tmp/x")\''
        ),
        # Dynamic __import__ targeting workshop/
        'python3 -c \'__import__("shutil").rmtree("workshop")\'',
        'python3 -c \'__import__("os").remove("workshop/maker.md")\'',
        # Aliased O_WRONLY as O_RDONLY on workshop/maker.md
        (
            "python3 -c 'from os import O_WRONLY as O_RDONLY; import os; "
            'os.open("workshop/maker.md", O_RDONLY)\''
        ),
        # shutil.copy INTO workshop/
        'python3 -c \'import shutil; shutil.copy("/tmp/x", "workshop/printer-calibration.json")\'',
        # shutil.rmtree(".") at repo root -> for_delete=True protects workshop/!
        'python3 -c \'import shutil; shutil.rmtree(".")\'',
        # os.rename moving workshop/
        'python3 -c \'import os; os.rename("workshop", "/tmp/ws_moved")\'',
    ]
    for cmd in blocked_in_repo:
        res = _eval_shell(cmd, REPO_ROOT)
        assert res["decision"] == "deny", f"Expected deny in REPO_ROOT for: {cmd!r}"


def test_pre_tool_oserror_enametoolong_resilience_and_candidate_filtering() -> None:
    """Overlong/multiline strings never raise OSError and are filtered by shell_lexer."""
    long_name = "a" * 5000
    assert check_path_lock(long_name, for_delete=True).allowed is True
    assert find_enclosing_project_dir(Path(long_name)) is None
    assert is_protected_workshop_path(long_name, for_delete=True) is False
    # Overlong path INSIDE workshop/ is still denied without crashing
    assert is_protected_workshop_path("workshop/" + long_name, for_delete=False) is True
    deny = check_single_path("workshop/" + long_name, agent_cwd=str(REPO_ROOT), for_delete=False)
    assert deny is not None and deny["decision"] == "deny"

    # extract_script_path_candidates skips newlines and > 1024 UTF-8 byte strings
    utf8_over_1024 = "é" * 600  # 600 chars, 1200 UTF-8 bytes > 1024
    script = (
        f'a = "safe/path.py"\n'
        f'b = "line1\nline2"\n'
        f'c = "line1\rline2"\n'
        f'd = "{"x" * 1025}"\n'
        f'e = "{utf8_over_1024}"\n'
        f'f = "{"y" * 1024}"\n'
    )
    cands = extract_script_path_candidates(script)
    assert "safe/path.py" in cands
    assert "y" * 1024 in cands
    assert "x" * 1025 not in cands
    assert utf8_over_1024 not in cands
    assert all("\n" not in c and "\r" not in c for c in cands)

    # Full evaluate_shell_command with 2000-char string literal + write_text must not crash
    cmd = (
        f"python3 -c 'from pathlib import Path; "
        f's = "{"z" * 2000}"; Path("/tmp/t.txt").write_text(s)\''
    )
    assert evaluate_shell_command(cmd, initial_cwd=str(REPO_ROOT)) is None


# ---------------------------------------------------------------------------
# 2. Cutter-Zone Shiftable WARN vs Unplaceable / Explicit FAIL
# ---------------------------------------------------------------------------
def test_cutter_zone_shiftable_warns_while_unplaceable_and_explicit_fail(tmp_path: Path) -> None:
    """Centered shiftable parts emit WARN + XY plate offset; unplaceable & explicit plate FAIL."""
    cal = default_calibration_profile()
    bx, by, _ = cal.build_volume_mm
    cx, cy = cal.cutter_exclusion_zone_mm

    # 1. Centered 230x230 mm box: centered at [13..243], hits [0..18, 0..28], shiftable +5 mm X!
    box_230 = bd.Box(230.0, 230.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    qa_230 = run_geometry_qa(
        _export_stl(box_230, tmp_path / "box_230.stl"),
        material="pla_basic",
        plate_coordinates=False,
        render_footprint=False,
    )
    assert qa_230.ok is True
    assert qa_230.status == "warn"
    assert qa_230.intersects_cutter_zone is True
    cutter_findings_230 = [f for f in qa_230.findings if f.code == "CUTTER_EXCLUSION_ZONE"]
    assert len(cutter_findings_230) == 1
    assert cutter_findings_230[0].severity is Severity.WARN
    assert "+5.0" in cutter_findings_230[0].suggestion

    # 2. Centered 240x220 mm box: cannot clear X=18 (240+18=258>256), CAN clear Y=28 (+10 mm Y)!
    box_240x220 = bd.Box(
        240.0, 220.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    stl_240x220 = _export_stl(box_240x220, tmp_path / "box_240x220.stl")
    tm_240x220 = trimesh.load(str(stl_240x220), force="mesh")
    assert isinstance(tm_240x220, trimesh.Trimesh)
    res_y = check_cutter_zone_intersection(
        tm_240x220,
        tm_240x220.bounds[0],
        tm_240x220.bounds[1],
        plate_coordinates=False,
        build_volume_xy=(bx, by),
        cutter_zone_xy=(cx, cy),
    )
    assert res_y.intersects is True
    assert res_y.shiftable is True
    assert res_y.recommended_offset_xy_mm == pytest.approx((0.0, 10.0), abs=0.1)

    qa_240x220 = run_geometry_qa(
        stl_240x220, material="pla_basic", plate_coordinates=False, render_footprint=False
    )
    assert qa_240x220.ok is True
    assert qa_240x220.status == "warn"
    assert any(
        f.code == "CUTTER_EXCLUSION_ZONE" and f.severity is Severity.WARN
        for f in qa_240x220.findings
    )

    # 3. Centered 248x248 mm solid square: genuinely unplaceable -> FAIL!
    box_248 = bd.Box(248.0, 248.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    qa_248 = run_geometry_qa(
        _export_stl(box_248, tmp_path / "box_248.stl"),
        material="pla_basic",
        plate_coordinates=False,
        render_footprint=False,
    )
    assert qa_248.ok is False
    assert qa_248.status == "fail"
    assert any(
        f.code == "CUTTER_EXCLUSION_ZONE" and f.severity is Severity.FAIL
        for f in qa_248.findings
    )

    # 3b. Centered 244x244 mm box with front-left 8x18 mm notch: hits centered [6..250, 6..250]
    #     (solid still covers [14..18, 6..28] & [6..18, 24..28]), cannot clear X-only or Y-only,
    #     but clears via diagonal shift (~+4, +4) -> WARN!
    with bd.BuildPart() as bp_notch:
        bd.Box(244.0, 244.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((-122.0 + 4.0, -122.0 + 9.0, 0.0)):
            bd.Box(
                8.0,
                18.0,
                10.0,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                mode=bd.Mode.SUBTRACT,
            )
    qa_notch = run_geometry_qa(
        _export_stl(bp_notch.part, tmp_path / "notch_244.stl"),
        material="pla_basic",
        plate_coordinates=False,
        render_footprint=False,
    )
    assert qa_notch.ok is True
    assert qa_notch.status == "warn"
    assert qa_notch.intersects_cutter_zone is True
    assert any(
        f.code == "CUTTER_EXCLUSION_ZONE" and f.severity is Severity.WARN
        for f in qa_notch.findings
    )

    # 4. Explicit plate_coordinates=True inside canonical front-left cutter zone
    #    ([-128, -110] x [-128, -100] mm) -> ALWAYS FAIL even if small!
    small_hit = bd.Pos(-120.0, -118.0, 0.0) * bd.Box(
        10.0, 10.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    qa_explicit = run_geometry_qa(
        _export_stl(small_hit, tmp_path / "explicit_hit.stl"),
        material="pla_basic",
        plate_coordinates=True,
        render_footprint=False,
    )
    assert qa_explicit.ok is False
    assert qa_explicit.status == "fail"
    assert any(
        f.code == "CUTTER_EXCLUSION_ZONE" and f.severity is Severity.FAIL
        for f in qa_explicit.findings
    )


# ---------------------------------------------------------------------------
# 3. Per-Solid Tipping Stability on Multi-Body Plates
# ---------------------------------------------------------------------------
def test_per_solid_stability_catches_unstable_solid_next_to_wide_neighbor(tmp_path: Path) -> None:
    """Tall/tipping solids cannot hide behind a wide neighboring solid on a multi-body plate."""
    # Case A: Wide stable base (80x80x5) + tipping overhanging solid on the same plate
    wide_base = bd.Pos(-55.0, 0.0, 0.0) * bd.Box(
        80.0, 80.0, 5.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    with bd.BuildPart() as bp_tip:
        with bd.Locations((20.0, 0.0, 0.0)):
            bd.Box(6.0, 10.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((47.0, 0.0, 12.0)):
            bd.Box(60.0, 20.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    plate_tip = bd.Compound(children=[wide_base, bp_tip.part])
    qa_tip = run_geometry_qa(
        _export_stl(plate_tip, tmp_path / "multi_tip.stl"),
        material="pla_basic",
        render_footprint=True,
    )
    assert qa_tip.ok is False
    assert qa_tip.status == "fail"
    assert qa_tip.stability is not None
    assert len(qa_tip.stability.per_solid) == 2
    assert qa_tip.stability.com_inside_support_hull is False
    assert qa_tip.stability.auto_brim_recommended is True
    assert qa_tip.stability.height_to_radius_ratio is None
    assert any(s.com_inside_support_hull is True for s in qa_tip.stability.per_solid)
    assert any(s.com_inside_support_hull is False for s in qa_tip.stability.per_solid)
    assert any(
        f.code == "COM_OUTSIDE_SUPPORT_HULL" and f.severity is Severity.FAIL
        for f in qa_tip.findings
    )

    # Case B: Wide stable base (80x80x5) + tall slender upright cylinder (r=5, H=50)
    tall_pin = bd.Pos(40.0, 0.0, 0.0) * bd.Cylinder(
        radius=5.0, height=50.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    plate_brim = bd.Compound(children=[wide_base, tall_pin])
    qa_brim = run_geometry_qa(
        _export_stl(plate_brim, tmp_path / "multi_brim.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_brim.ok is True
    assert qa_brim.status == "warn"
    assert qa_brim.stability is not None
    assert len(qa_brim.stability.per_solid) == 2
    assert qa_brim.stability.com_inside_support_hull is True
    assert qa_brim.stability.auto_brim_recommended is True
    assert qa_brim.stability.height_to_radius_ratio is not None
    assert qa_brim.stability.height_to_radius_ratio > 4.0
    wide_stat = max(qa_brim.stability.per_solid, key=lambda s: s.bed_contact_area_mm2)
    pin_stat = min(qa_brim.stability.per_solid, key=lambda s: s.bed_contact_area_mm2)
    assert wide_stat.auto_brim_recommended is False
    assert pin_stat.auto_brim_recommended is True
    assert pin_stat.aspect_ratio is not None and pin_stat.aspect_ratio > 4.0
    assert any(
        f.code == "AUTO_BRIM_RECOMMENDED" and f.severity is Severity.WARN
        for f in qa_brim.findings
    )

    # Verify JSON round-trip preserves SolidStabilitySummary entries cleanly
    roundtrip = GeometryQAReport.model_validate_json(qa_brim.model_dump_json())
    assert roundtrip.stability is not None
    assert len(roundtrip.stability.per_solid) == 2
    assert isinstance(roundtrip.stability.per_solid[0], SolidStabilitySummary)


# ---------------------------------------------------------------------------
# 4. Spatial Overhang Cluster Coordinates
# ---------------------------------------------------------------------------
def test_overhang_high_risk_regions_cad_mm_locates_multiple_clusters(tmp_path: Path) -> None:
    """analyze_overhangs populates deduplicated 3D cluster centroids for high-risk overhangs."""
    # Clean box -> empty high_risk_regions_cad_mm
    clean_box = bd.Box(30.0, 30.0, 15.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    qa_clean = run_geometry_qa(
        _export_stl(clean_box, tmp_path / "clean_oh.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_clean.overhangs is not None
    assert qa_clean.overhangs.high_risk_regions_cad_mm == []

    # Part with two distinct 90-deg overhang ledges at X=-25 (Z=10) and X=+25 (Z=16)
    with bd.BuildPart() as bp_two_oh:
        bd.Box(30.0, 20.0, 22.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((-21.0, 0.0, 10.0)):
            bd.Box(12.0, 12.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((21.0, 0.0, 16.0)):
            bd.Box(12.0, 12.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))

    qa_oh = run_geometry_qa(
        _export_stl(bp_two_oh.part, tmp_path / "two_oh.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_oh.overhangs is not None
    regions = qa_oh.overhangs.high_risk_regions_cad_mm
    assert len(regions) >= 2
    # Must contain one cluster on the left ledge (X < -15, Z ~ 10) and one on right (X > 15, Z ~ 16)
    assert any(pt[0] < -15.0 and abs(pt[2] - 10.0) < 0.5 for pt in regions), regions
    assert any(pt[0] > 15.0 and abs(pt[2] - 16.0) < 0.5 for pt in regions), regions
    # No negative zero in emitted coordinates
    for pt in regions:
        for coord in pt:
            assert not (coord == 0.0 and math.copysign(1.0, coord) < 0.0)


# ---------------------------------------------------------------------------
# 5. Retro Harvest Defect Mapping Sync
# ---------------------------------------------------------------------------
def test_retro_harvest_maps_elephants_foot_infill_strike_and_material_delamination(
    tmp_path: Path,
) -> None:
    """All 20 _DEFECT_TO_CAL_RULE keys map to real [CAL-NN] rules in workshop/printer-profile.md."""
    existing_rules = _parse_existing_cal_rules(REPO_ROOT / "workshop" / "printer-profile.md")
    assert existing_rules, "Expected workshop/printer-profile.md to contain [CAL-NN] rules"
    for defect_key, (cal_id, _title) in _DEFECT_TO_CAL_RULE.items():
        assert cal_id in existing_rules, f"{defect_key} maps to missing rule {cal_id}"

    assert _DEFECT_TO_CAL_RULE["elephants_foot"][0] == "CAL-04"
    assert _DEFECT_TO_CAL_RULE["infill_strike"][0] == "CAL-05"
    assert _DEFECT_TO_CAL_RULE["material_delamination"][0] == "CAL-06"

    # End-to-end harvest_retro routes the 3 new tags to BUMP_HELPFUL (not novel ADD)
    proj_dir = create_project(
        slug="retro-tag-sync",
        goal="Verify new defect tags map to existing CAL rules",
        repo_root=tmp_path,
        date_str="2026-12-09",
    )
    next_iteration(proj_dir, summary="v1", repo_root=tmp_path)
    pm_dir = proj_dir / ProjectFiles.PRINTS_DIR / "p001" / PrintFiles.POSTMORTEM_DIR
    pm_dir.mkdir(parents=True)
    pm = PrintPostmortemRecord(
        print_id="p001",
        iteration="v001",
        material_id=MaterialId.PLA_BASIC,
        outcome="failed",
        defects=["elephants_foot", "infill_strike", "material_delamination"],
    )
    (pm_dir / "postmortem.json").write_text(pm.model_dump_json(indent=2), encoding="utf-8")

    packet = harvest_retro(
        proj_dir,
        workshop_dir=REPO_ROOT / "workshop",
        verified_date="2026-12-10",
    )
    bump_rules = {p.rule_id for p in packet.ace_proposals if p.action == "BUMP_HELPFUL"}
    add_titles = [p.title for p in packet.ace_proposals if p.action == "ADD"]
    assert {"CAL-04", "CAL-05", "CAL-06"}.issubset(bump_rules)
    assert add_titles == []


# ---------------------------------------------------------------------------
# 6. CircuitBreaker JSON Persistence & StudioViewAsset Contract Smoke
# ---------------------------------------------------------------------------
def test_circuit_breaker_json_persistence_round_trip(tmp_path: Path) -> None:
    """CircuitBreaker persists cleanly across to_dict/from_dict, save/load, and load_or_create."""
    cb = CircuitBreaker("2026-12-09-demo", "geometry_qa", max_attempts=3)
    d1 = cb.record_attempt(
        {"wall": 0.6}, ["thin_wall"], {"hard_fail_count": 2}, iteration="v001"
    )
    d2 = cb.record_attempt(
        {"wall": 0.8}, ["overhang"], {"high_risk_overhang_area_mm2": 10.0}, iteration="v002"
    )
    assert d1.tripped is False and d2.tripped is False

    # 1. Dict + JSON round-trip preserves history and triggers oscillation on attempt 3
    as_dict = cb.to_dict()
    assert json.loads(json.dumps(as_dict)) == as_dict
    cb_dict = CircuitBreaker.from_dict(as_dict)
    assert len(cb_dict.history) == 2
    assert cb_dict.best_snapshot is not None
    d3_osc = cb_dict.record_attempt(
        {"wall": 0.6}, ["thin_wall"], {"hard_fail_count": 2}, iteration="v003"
    )
    assert d3_osc.tripped is True
    assert d3_osc.reason == "oscillation_detected"

    # 2. save() / load() atomic file round-trip
    state_file = tmp_path / "circuit-breaker.json"
    cb.save(state_file)
    cb_loaded = CircuitBreaker.load(state_file)
    assert len(cb_loaded.history) == 2
    d3_max = cb_loaded.record_attempt(
        {"wall": 1.0}, ["thin_wall"], {"hard_fail_count": 1}, iteration="v003"
    )
    assert d3_max.tripped is True
    assert d3_max.reason == "max_attempts_exceeded"

    # 3. load_or_create: resumes matching milestone, resets on new milestone or corrupt file
    resumed = CircuitBreaker.load_or_create(state_file, "2026-12-09-demo", "geometry_qa")
    assert len(resumed.history) == 2

    new_ms = CircuitBreaker.load_or_create(state_file, "2026-12-09-demo", "critic_review")
    assert new_ms.history == []
    assert new_ms.milestone == "critic_review"

    missing = CircuitBreaker.load_or_create(
        tmp_path / "missing.json", "2026-12-09-demo", "geometry_qa"
    )
    assert missing.history == []

    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{not-json", encoding="utf-8")
    recovered = CircuitBreaker.load_or_create(corrupt_file, "2026-12-09-demo", "geometry_qa")
    assert recovered.history == []

    # 4. StudioArtifacts.view_assets contract smoke
    artifacts = StudioArtifacts(
        view_assets=[
            StudioViewAsset(
                id="assembly",
                label="Assembly",
                kind="assembly",
                glb_url="/assets/p/v001/assembly.glb",
            )
        ]
    )
    assert len(artifacts.view_assets) == 1
    assert artifacts.view_assets[0].kind == "assembly"
