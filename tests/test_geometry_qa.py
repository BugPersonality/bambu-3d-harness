"""Tests for Tier 1 deterministic geometry & FDM QA (Suites 2-6 + overhang/repair/perf)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import build123d as bd
import numpy as np
import pytest
import trimesh
from PIL import Image

from harness.cad_lib import (
    build_p2s_calibration_coupon,
    cantilever_snap_fit,
    export_iteration_artifacts,
)
from harness.contracts import GeometryQAReport, Severity
from harness.validators import run_geometry_qa


def _export_stl(shape: bd.Shape, path: Path) -> Path:
    bd.export_stl(shape, str(path), tolerance=0.015, angular_tolerance=0.05)
    return path


def test_clean_box_passes_with_zero_corner_false_positives(tmp_path: Path) -> None:
    """Plain 40x40x20 mm solid box passes with status='pass' and zero corner false positives."""
    box = bd.Box(40.0, 40.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res = export_iteration_artifacts(box, tmp_path, material="pla_basic")
    qa = run_geometry_qa(res.threemf_path, step_path=res.step_path, material="pla_basic")

    assert qa.ok is True
    assert qa.status == "pass"
    assert qa.brep_valid is True
    assert qa.is_manifold is True
    assert qa.is_watertight is True
    assert qa.walls is not None
    assert qa.walls.hard_fail_count == 0
    assert qa.walls.warn_count == 0
    assert qa.walls.below_target_count == 0
    assert qa.floating_islands == []
    assert qa.overhangs is not None
    assert qa.overhangs.max_overhang_angle_deg == pytest.approx(0.0, abs=0.1)
    assert qa.stability is not None
    assert qa.stability.com_inside_support_hull is True
    assert qa.stability.auto_brim_recommended is False


def test_thin_wall_0_3mm_hard_fails_and_0_6mm_warns(tmp_path: Path) -> None:
    """Suite 2: 0.3 mm wall fails (< 0.45 mm), 0.6 mm wall warns (< 0.84 mm)."""
    with bd.BuildPart() as bp_fail:
        bd.Box(25.0, 25.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 4.0)):
            bd.Box(0.30, 12.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))

    stl_fail = _export_stl(bp_fail.part, tmp_path / "thin_03.stl")
    qa_fail = run_geometry_qa(stl_fail, material="pla_basic", render_footprint=False)

    assert qa_fail.ok is False
    assert qa_fail.status == "fail"
    assert qa_fail.walls is not None
    assert qa_fail.walls.hard_fail_count > 0
    assert qa_fail.walls.min_detected_mm is not None
    assert qa_fail.walls.min_detected_mm < 0.45
    assert any(
        f.code == "THIN_WALL_HARD_FAIL" and f.severity is Severity.FAIL for f in qa_fail.findings
    )

    with bd.BuildPart() as bp_warn:
        bd.Box(25.0, 25.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 4.0)):
            bd.Box(0.60, 12.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))

    stl_warn = _export_stl(bp_warn.part, tmp_path / "thin_06.stl")
    qa_warn = run_geometry_qa(stl_warn, material="pla_basic", render_footprint=False)

    assert qa_warn.ok is True
    assert qa_warn.status == "warn"
    assert qa_warn.walls is not None
    assert qa_warn.walls.hard_fail_count == 0
    assert qa_warn.walls.warn_count > 0
    assert qa_warn.walls.min_detected_mm is not None
    assert 0.45 <= qa_warn.walls.min_detected_mm <= 0.84

    # Nit 8: Standalone Ø 0.30 mm pin (area=0.0707 mm^2 < 0.10) still triggers hard fail
    with bd.BuildPart() as bp_pin:
        bd.Box(20.0, 20.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 4.0)):
            bd.Cylinder(
                radius=0.15, height=5.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
            )
    qa_pin = run_geometry_qa(
        _export_stl(bp_pin.part, tmp_path / "pin_03.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_pin.ok is False
    assert qa_pin.walls is not None and qa_pin.walls.hard_fail_count > 0

    # Nit 11: 1.0 mm wall in PLA (between 0.84 warn and 1.2 target) emits INFO advisory, stays pass
    with bd.BuildPart() as bp_target:
        bd.Box(25.0, 25.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 4.0)):
            bd.Box(1.0, 12.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    qa_target = run_geometry_qa(
        _export_stl(bp_target.part, tmp_path / "wall_10.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_target.ok is True
    assert qa_target.status == "pass"
    assert any(
        f.code == "THIN_WALL_BELOW_TARGET" and f.severity is Severity.INFO
        for f in qa_target.findings
    )


def test_floating_island_exact_xyz_detection(tmp_path: Path) -> None:
    """Suite 3: Floating cube and downward-hanging inverted-L hook report exact (x, y, z)."""
    # 3A: Base plate + floating cube starting at (14, -6, 10)
    base = bd.Box(40.0, 40.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    floater = bd.Pos(14.0, -6.0, 10.0) * bd.Box(
        8.0, 8.0, 6.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    comp = bd.Compound(children=[base, floater])
    stl_float = _export_stl(comp, tmp_path / "floating_cube.stl")
    qa_float = run_geometry_qa(stl_float, material="pla_basic", render_footprint=False)

    assert qa_float.ok is False
    assert qa_float.status == "fail"
    assert len(qa_float.floating_islands) == 1
    island = qa_float.floating_islands[0]
    assert island.centroid_cad_mm[0] == pytest.approx(14.0, abs=0.5)
    assert island.centroid_cad_mm[1] == pytest.approx(-6.0, abs=0.5)
    assert island.layer_z_mm == pytest.approx(10.0, abs=0.5)
    assert any(f.code == "FLOATING_ISLAND" for f in qa_float.findings)

    # 3B: Single connected inverted-Г hook with downward-hanging tip at (18, 0, 8)
    with bd.BuildPart() as bp_hook:
        # Wide stable base + vertical stem + top arm + downward hanging prong at X=18, Z=8..16
        bd.Box(30.0, 20.0, 3.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((-6.0, 0.0, 3.0)):
            bd.Box(8.0, 8.0, 17.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((6.0, 0.0, 16.0)):
            bd.Box(32.0, 8.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((18.0, 0.0, 8.0)):
            bd.Box(6.0, 8.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))

    stl_hook = _export_stl(bp_hook.part, tmp_path / "inverted_g_hook.stl")
    qa_hook = run_geometry_qa(stl_hook, material="pla_basic", render_footprint=False)

    assert qa_hook.ok is False
    assert qa_hook.status == "fail"
    assert len(qa_hook.floating_islands) >= 1
    hook_island = qa_hook.floating_islands[0]
    assert hook_island.centroid_cad_mm[0] == pytest.approx(18.0, abs=0.6)
    assert hook_island.centroid_cad_mm[1] == pytest.approx(0.0, abs=0.6)
    assert hook_island.layer_z_mm == pytest.approx(8.0, abs=0.5)


def test_cantilever_and_bridge_span_detection(tmp_path: Path) -> None:
    """Detects unsupported horizontal cantilevers (> 3 mm) and bridge spans (> 25 mm)."""
    # Pure inverted-Г cantilever extending 16 mm past vertical stem
    with bd.BuildPart() as bp_cant:
        bd.Box(40.0, 24.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((-10.0, 0.0, 4.0)):
            bd.Box(10.0, 12.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 12.0)):
            bd.Box(30.0, 12.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))

    stl_cant = _export_stl(bp_cant.part, tmp_path / "cantilever.stl")
    qa_cant = run_geometry_qa(stl_cant, material="pla_basic", render_footprint=False)
    assert qa_cant.max_cantilever_mm >= 14.0
    assert any(f.code == "CANTILEVER_WARN" for f in qa_cant.findings)
    assert qa_cant.overhangs is not None
    assert qa_cant.overhangs.max_overhang_angle_deg == pytest.approx(90.0, abs=0.5)

    # Two pillars 30 mm apart connected by a flat bridge roof at Z = 10..14
    with bd.BuildPart() as bp_bridge:
        with bd.Locations((-19.0, 0.0, 0.0)):
            bd.Box(8.0, 16.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((19.0, 0.0, 0.0)):
            bd.Box(8.0, 16.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 10.0)):
            bd.Box(46.0, 16.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))

    stl_bridge = _export_stl(bp_bridge.part, tmp_path / "bridge_30mm.stl")
    qa_bridge = run_geometry_qa(stl_bridge, material="pla_basic", render_footprint=False)
    assert qa_bridge.max_bridge_span_mm == pytest.approx(30.0, abs=2.0)
    assert any(f.code == "BRIDGE_SPAN_WARN" for f in qa_bridge.findings)

    # Warning 5: Hollow 50x50x15 mm box (5 mm walls, 40x40 mm enclosed flat roof cavity at Z=10)
    with bd.BuildPart() as bp_hollow:
        bd.Box(50.0, 50.0, 15.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 0.0)):
            bd.Box(
                40.0,
                40.0,
                10.0,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                mode=bd.Mode.SUBTRACT,
            )
    stl_hollow = _export_stl(bp_hollow.part, tmp_path / "hollow_roof.stl")
    qa_hollow = run_geometry_qa(stl_hollow, material="pla_basic", render_footprint=False)
    assert qa_hollow.max_bridge_span_mm == pytest.approx(40.0, abs=1.5)
    assert any(f.code == "BRIDGE_SPAN_WARN" for f in qa_hollow.findings)


def test_unstable_part_com_outside_support_hull_fails_without_inf_nan(tmp_path: Path) -> None:
    """Suite 4: CoM outside bed hull fails with ``height_to_radius_ratio=None`` (no inf/nan)."""
    # Narrow 6x10 mm foot at X=-25.. -19, heavy 50x20x20 mm top mass shifted to X=+15
    with bd.BuildPart() as bp:
        with bd.Locations((-22.0, 0.0, 0.0)):
            bd.Box(6.0, 10.0, 12.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((5.0, 0.0, 12.0)):
            bd.Box(60.0, 20.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))

    stl_tip = _export_stl(bp.part, tmp_path / "tipping.stl")
    qa = run_geometry_qa(stl_tip, material="pla_basic", render_footprint=True)

    assert qa.ok is False
    assert qa.status == "fail"
    assert qa.stability is not None
    assert qa.stability.com_inside_support_hull is False
    assert qa.stability.height_to_radius_ratio is None
    assert qa.stability.auto_brim_recommended is True
    assert any(f.code == "COM_OUTSIDE_SUPPORT_HULL" for f in qa.findings)

    # Also test tall narrow stable pillar -> auto-brim recommended (A_0 < 400 mm^2 and H/r > 4)
    pillar = bd.Cylinder(
        radius=5.0, height=50.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    stl_pillar = _export_stl(pillar, tmp_path / "tall_pillar.stl")
    qa_pillar = run_geometry_qa(stl_pillar, material="pla_basic", render_footprint=False)
    assert qa_pillar.ok is True
    assert qa_pillar.stability is not None
    assert qa_pillar.stability.com_inside_support_hull is True
    assert qa_pillar.stability.auto_brim_recommended is True
    assert qa_pillar.stability.height_to_radius_ratio is not None
    assert qa_pillar.stability.height_to_radius_ratio > 4.0

    # Completely floating part (Z_min = 10 mm, zero bed contact) -> no inf/nan!
    floating_only = bd.Pos(0.0, 0.0, 10.0) * bd.Box(
        20.0, 20.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    stl_float_only = _export_stl(floating_only, tmp_path / "floating_only.stl")
    qa_fo = run_geometry_qa(stl_float_only, material="pla_basic", render_footprint=False)
    assert qa_fo.ok is False
    assert qa_fo.stability is not None
    assert qa_fo.stability.bed_contact_area_mm2 == pytest.approx(0.0)
    assert qa_fo.stability.min_hull_radius_mm == pytest.approx(0.0)
    assert qa_fo.stability.height_to_radius_ratio is None
    assert len(qa_fo.floating_islands) == 1
    assert qa_fo.floating_islands[0].layer_z_mm == pytest.approx(10.0, abs=0.2)
    # Warning 7: Mid-air bottom face at Z=10 must report 90-deg overhang (not masked by bed band)
    assert qa_fo.overhangs is not None
    assert qa_fo.overhangs.max_overhang_angle_deg == pytest.approx(90.0, abs=0.5)
    assert qa_fo.overhangs.high_risk_area_mm2 == pytest.approx(400.0, abs=5.0)


def test_p2s_build_volume_and_cutter_exclusion_zone(tmp_path: Path) -> None:
    """Suite 5: Exceeding 256 mm and encroaching on front-left 18x28 mm cutter zone both FAIL."""
    # 5A: Exceeds 256 mm build volume
    oversized = bd.Box(262.0, 40.0, 15.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    stl_big = _export_stl(oversized, tmp_path / "oversized.stl")
    qa_big = run_geometry_qa(stl_big, material="pla_basic", render_footprint=False)

    assert qa_big.ok is False
    assert qa_big.status == "fail"
    assert qa_big.exceeds_build_volume is True
    assert any(f.code == "EXCEEDS_BUILD_VOLUME" for f in qa_big.findings)

    # 5B: Exceeds 245 mm safe AMS envelope but fits within 256 mm and avoids front-left cutter
    wide_safe = bd.Box(248.0, 60.0, 15.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    stl_wide = _export_stl(wide_safe, tmp_path / "wide_248.stl")
    qa_wide = run_geometry_qa(stl_wide, material="pla_basic", render_footprint=False)

    assert qa_wide.exceeds_build_volume is False
    assert qa_wide.exceeds_safe_ams_envelope is True
    assert qa_wide.intersects_cutter_zone is False
    assert any(f.code == "EXCEEDS_SAFE_AMS_ENVELOPE" for f in qa_wide.findings)

    # 5C: Explicitly placed inside canonical front-left 18x28 mm cutter exclusion zone
    #     ([-128, -110] x [-128, -100] mm -> x=-124..-112, y=-124..-108)
    cutter_hit = bd.Pos(-118.0, -116.0, 0.0) * bd.Box(
        12.0, 16.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    stl_cut = _export_stl(cutter_hit, tmp_path / "cutter_zone.stl")
    qa_cut = run_geometry_qa(
        stl_cut, material="pla_basic", plate_coordinates=True, render_footprint=False
    )

    assert qa_cut.ok is False
    assert qa_cut.status == "fail"
    assert qa_cut.intersects_cutter_zone is True
    assert any(f.code == "CUTTER_EXCLUSION_ZONE" for f in qa_cut.findings)

    # 5D: Centered 248x248 mm box maps to [4..252, 4..252] on plate -> hits cutter corner!
    huge_sq = bd.Box(248.0, 248.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    stl_sq = _export_stl(huge_sq, tmp_path / "huge_248_sq.stl")
    qa_sq = run_geometry_qa(stl_sq, material="pla_basic", render_footprint=False)
    assert qa_sq.ok is False
    assert qa_sq.exceeds_build_volume is False
    assert qa_sq.intersects_cutter_zone is True

    # Blocker 2A: First-quadrant [0..20, 0..20] CAD box & cantilever_snap_fit() are bed-centered
    q1_box = bd.Box(20.0, 20.0, 10.0, align=(bd.Align.MIN, bd.Align.MIN, bd.Align.MIN))
    qa_q1 = run_geometry_qa(
        _export_stl(q1_box, tmp_path / "q1_box.stl"), material="pla_basic", render_footprint=False
    )
    assert qa_q1.ok is True
    assert qa_q1.intersects_cutter_zone is False

    snap_res = cantilever_snap_fit(material="pla_basic", orientation="xy")
    qa_snap = run_geometry_qa(
        _export_stl(snap_res.part, tmp_path / "snap_fit.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_snap.intersects_cutter_zone is False

    # Blocker 2B: Negative-X off-plate coords with plate_coordinates=True do not hit [0..18, 0..28]
    neg_x_box = bd.Pos(-15.0, 12.0, 0.0) * bd.Box(
        10.0, 10.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    qa_neg_x = run_geometry_qa(
        _export_stl(neg_x_box, tmp_path / "neg_x.stl"),
        material="pla_basic",
        plate_coordinates=True,
        render_footprint=False,
    )
    assert qa_neg_x.intersects_cutter_zone is False


def test_monolithic_pla_and_petg_cf_mixing_hard_fails(tmp_path: Path) -> None:
    """Suite 6: Monolithic mixing of PLA Basic and PETG-CF is a CRITICAL hard-fail."""
    part = bd.Box(30.0, 30.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res = export_iteration_artifacts(part, tmp_path, material="pla_basic")

    qa = run_geometry_qa(
        res.threemf_path,
        step_path=res.step_path,
        material="pla_basic",
        part_materials=["pla_basic", "petg_cf"],
        render_footprint=False,
    )

    assert qa.ok is False
    assert qa.status == "fail"
    assert qa.mixed_incompatible_materials is True
    assert any(
        f.code == "MIXED_INCOMPATIBLE_MATERIALS" and f.severity is Severity.CRITICAL
        for f in qa.findings
    )


def test_overhang_angle_sign_on_known_60deg_and_45deg_chamfers(tmp_path: Path) -> None:
    """Verify exact overhang sign (n_z = -sin(theta)) on 60 deg & 45 deg chamfers and bed band."""
    # 60-degree overhang from vertical (n_z = -sin(60) = -0.866)
    dx_60 = 6.0 * math.tan(math.radians(60.0))
    with bd.BuildPart() as bp60:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(
                    (-15.0, 0.0),
                    (10.0, 0.0),
                    (10.0, 4.0),
                    (10.0 + dx_60, 10.0),
                    (-15.0, 10.0),
                    close=True,
                )
            bd.make_face()
        bd.extrude(amount=10.0, both=True)

    stl_60 = _export_stl(bp60.part, tmp_path / "overhang_60.stl")
    qa_60 = run_geometry_qa(stl_60, material="pla_basic", render_footprint=False)
    assert qa_60.overhangs is not None
    assert qa_60.overhangs.max_overhang_angle_deg == pytest.approx(60.0, abs=0.5)
    assert qa_60.overhangs.high_risk_area_mm2 > 200.0
    assert any(f.code == "OVERHANG_HIGH_RISK" for f in qa_60.findings)

    # 45-degree chamfer from vertical: SAFE for PLA (<=45 deg), WARN for PETG-CF (safe <=40 deg)
    with bd.BuildPart() as bp45:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(
                    (-15.0, 0.0),
                    (10.0, 0.0),
                    (10.0, 4.0),
                    (16.0, 10.0),
                    (-15.0, 10.0),
                    close=True,
                )
            bd.make_face()
        bd.extrude(amount=10.0, both=True)

    stl_45 = _export_stl(bp45.part, tmp_path / "overhang_45.stl")
    qa_45_pla = run_geometry_qa(stl_45, material="pla_basic", render_footprint=False)
    qa_45_cf = run_geometry_qa(stl_45, material="petg_cf", render_footprint=False)

    assert qa_45_pla.overhangs is not None
    assert qa_45_pla.overhangs.max_overhang_angle_deg == pytest.approx(45.0, abs=0.5)
    assert qa_45_pla.overhangs.warn_area_mm2 == pytest.approx(0.0, abs=0.1)
    assert qa_45_pla.overhangs.high_risk_area_mm2 == pytest.approx(0.0, abs=0.1)

    assert qa_45_cf.overhangs is not None
    assert qa_45_cf.overhangs.safe_angle_deg == pytest.approx(40.0)
    assert qa_45_cf.overhangs.warn_area_mm2 > 100.0
    assert qa_45_cf.overhangs.high_risk_area_mm2 == pytest.approx(0.0, abs=0.1)


def test_mesh_repair_cascade_and_fast_footprint_png(tmp_path: Path) -> None:
    """Repair cascade fixes inverted normals and renders ``sheet4_footprint.png`` in < 200 ms."""
    # Create an inverted-winding box STL
    box_tm = trimesh.creation.box(extents=(30.0, 30.0, 15.0))
    box_tm.apply_translation([0.0, 0.0, 7.5])
    box_tm.faces = np.fliplr(box_tm.faces)  # invert normals -> negative volume!
    inverted_stl = tmp_path / "inverted.stl"
    box_tm.export(str(inverted_stl))

    out_png = tmp_path / "renders" / "sheet4_footprint.png"
    qa = run_geometry_qa(
        inverted_stl,
        material="pla_basic",
        render_footprint=True,
        footprint_out_path=out_png,
    )
    assert qa.is_manifold is True
    assert qa.is_watertight is True
    assert len(qa.repairs_applied) >= 1
    assert out_png.is_file()
    assert Image.open(out_png).size == (900, 900)

    # Benchmark footprint rendering alone (< 200 ms)
    from shapely.geometry import box as shapely_box

    from harness.validators.geometry_qa import render_footprint_map

    foot = shapely_box(-15.0, -15.0, 15.0, 15.0)
    assert qa.stability is not None and qa.walls is not None and qa.overhangs is not None
    t0 = time.perf_counter()
    render_footprint_map(
        tmp_path / "bench_footprint.png",
        footprint_geom=foot,
        hull_geom=foot,
        envelope_geom=foot,
        stability=qa.stability,
        walls=qa.walls,
        overhangs=qa.overhangs,
        floating_islands=[],
        bbox_mm=qa.bbox_mm,
        status=qa.status,
        is_manifold=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0


def test_open_non_watertight_shell_and_multisolid_stl_without_networkx(tmp_path: Path) -> None:
    """Blocker 1: Open shell fails cleanly (no networkx crash), pinhole fills, STL solid_count=2."""
    # 1A: Open box missing top & +X faces (non-planar boundary unfillable even with networkx)
    box_tm = trimesh.creation.box(extents=(20.0, 20.0, 10.0))
    box_tm.apply_translation([0.0, 0.0, 5.0])
    keep_mask = (box_tm.face_normals[:, 2] < 0.9) & (box_tm.face_normals[:, 0] < 0.9)
    open_shell = trimesh.Trimesh(
        vertices=box_tm.vertices, faces=box_tm.faces[keep_mask], process=False
    )
    open_stl = tmp_path / "open_shell.stl"
    open_shell.export(str(open_stl))

    qa_open = run_geometry_qa(open_stl, material="pla_basic", render_footprint=False)
    assert qa_open.ok is False
    assert qa_open.status == "fail"
    assert qa_open.is_manifold is False
    assert qa_open.is_watertight is False
    assert any(f.code == "NON_MANIFOLD_MESH" for f in qa_open.findings)
    # Must serialize/deserialize cleanly with zero NaN/inf
    roundtrip = GeometryQAReport.model_validate_json(qa_open.model_dump_json())
    assert roundtrip.ok is False

    # 1B: Single-triangle pinhole gets sealed cleanly by pure-Python pinhole filler
    pinhole_mesh = trimesh.Trimesh(
        vertices=box_tm.vertices, faces=box_tm.faces[1:], process=False
    )
    pinhole_stl = tmp_path / "pinhole.stl"
    pinhole_mesh.export(str(pinhole_stl))
    qa_pinhole = run_geometry_qa(pinhole_stl, material="pla_basic", render_footprint=False)
    assert qa_pinhole.is_manifold is True
    assert qa_pinhole.is_watertight is True
    assert any(r in qa_pinhole.repairs_applied for r in ("pinhole_fill", "trimesh_fill_holes"))

    # 1C: Multi-solid STL without STEP accurately counts solid_count == 2
    coupon = build_p2s_calibration_coupon("pla_basic", include_pin=True, engrave_labels=False)
    coupon_stl = _export_stl(coupon, tmp_path / "two_solids.stl")
    qa_two = run_geometry_qa(
        coupon_stl, step_path=None, material="pla_basic", render_footprint=False
    )
    assert qa_two.solid_count == 2


def test_glb_yuv_meters_matches_3mf_cad_mm_and_catches_oversized_volume(tmp_path: Path) -> None:
    """H3 regression: preview.glb (glTF 2.0 Y-up m) converts to CAD Z-up mm before QA."""
    # 1. Standard 40x50x20 mm box: .glb MUST match .3mf bbox_mm, volume, overhang, and pass status
    box_dir = tmp_path / "box_40_50_20"
    box = bd.Box(40.0, 50.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res_box = export_iteration_artifacts(box, box_dir, material="pla_basic")

    qa_3mf = run_geometry_qa(res_box.threemf_path, material="pla_basic", render_footprint=False)
    qa_glb = run_geometry_qa(res_box.glb_path, material="pla_basic", render_footprint=False)

    assert qa_3mf.ok is True
    assert qa_glb.ok is True
    assert qa_glb.bbox_mm == pytest.approx(qa_3mf.bbox_mm, abs=0.05)
    assert qa_glb.bbox_mm == pytest.approx((40.0, 50.0, 20.0), abs=0.05)
    assert qa_glb.volume_cm3 == pytest.approx(qa_3mf.volume_cm3, abs=0.1)
    assert qa_glb.volume_cm3 == pytest.approx(40.0, abs=0.1)
    assert qa_3mf.overhangs is not None and qa_glb.overhangs is not None
    assert qa_glb.overhangs.max_overhang_angle_deg == pytest.approx(
        qa_3mf.overhangs.max_overhang_angle_deg, abs=0.1
    )

    # 2. Oversized 500x500x500 mm cube: .glb MUST fail with EXCEEDS_BUILD_VOLUME just like .3mf!
    big_dir = tmp_path / "big_500"
    big_box = bd.Box(500.0, 500.0, 500.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    res_big = export_iteration_artifacts(big_box, big_dir, material="pla_basic")

    qa_big_3mf = run_geometry_qa(res_big.threemf_path, material="pla_basic", render_footprint=False)
    qa_big_glb = run_geometry_qa(res_big.glb_path, material="pla_basic", render_footprint=False)

    assert qa_big_3mf.ok is False
    assert qa_big_glb.ok is False
    assert qa_big_glb.bbox_mm == pytest.approx(qa_big_3mf.bbox_mm, abs=0.1)
    assert qa_big_glb.bbox_mm == pytest.approx((500.0, 500.0, 500.0), abs=0.1)
    assert any(f.code == "EXCEEDS_BUILD_VOLUME" for f in qa_big_3mf.findings)
    assert any(f.code == "EXCEEDS_BUILD_VOLUME" for f in qa_big_glb.findings)


def test_below_bed_plane_sunk_part_and_overhang_focus_locations(tmp_path: Path) -> None:
    """Sunk part (Z_min < -0.15) fails with BELOW_BED_PLANE; overhang findings carry focus XYZ."""
    sunk_box = bd.Pos(2.0, -3.0, -10.0) * bd.Box(
        24.0, 24.0, 15.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    qa_sunk = run_geometry_qa(
        _export_stl(sunk_box, tmp_path / "sunk.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert qa_sunk.ok is False
    assert qa_sunk.status == "fail"
    below_findings = [f for f in qa_sunk.findings if f.code == "BELOW_BED_PLANE"]
    assert len(below_findings) == 1
    assert below_findings[0].severity is Severity.FAIL
    assert below_findings[0].location_cad_mm is not None
    assert below_findings[0].location_cad_mm[2] == pytest.approx(-10.0, abs=0.1)
    assert qa_sunk.stability is not None
    assert qa_sunk.stability.bed_contact_area_mm2 == pytest.approx(0.0)
    assert qa_sunk.stability.com_inside_support_hull is False

    # 60-deg chamfer -> OVERHANG_HIGH_RISK with valid location_cad_mm on the overhang face
    dx_60 = 6.0 * math.tan(math.radians(60.0))
    with bd.BuildPart() as bp60:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(
                    (-15.0, 0.0),
                    (10.0, 0.0),
                    (10.0, 4.0),
                    (10.0 + dx_60, 10.0),
                    (-15.0, 10.0),
                    close=True,
                )
            bd.make_face()
        bd.extrude(amount=10.0, both=True)
    qa_60 = run_geometry_qa(
        _export_stl(bp60.part, tmp_path / "oh60_loc.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    high_f = next(f for f in qa_60.findings if f.code == "OVERHANG_HIGH_RISK")
    assert high_f.location_cad_mm is not None
    assert high_f.location_cad_mm[0] > 10.0
    assert 4.0 <= high_f.location_cad_mm[2] <= 10.0

    # 45-deg chamfer in PETG-CF -> OVERHANG_WARN with valid location_cad_mm
    with bd.BuildPart() as bp45:
        with bd.BuildSketch(bd.Plane.XZ):
            with bd.BuildLine():
                bd.Polyline(
                    (-15.0, 0.0),
                    (10.0, 0.0),
                    (10.0, 4.0),
                    (16.0, 10.0),
                    (-15.0, 10.0),
                    close=True,
                )
            bd.make_face()
        bd.extrude(amount=10.0, both=True)
    qa_45 = run_geometry_qa(
        _export_stl(bp45.part, tmp_path / "oh45_loc.stl"),
        material="petg_cf",
        render_footprint=False,
    )
    warn_f = next(f for f in qa_45.findings if f.code == "OVERHANG_WARN")
    assert warn_f.location_cad_mm is not None
    assert 10.0 <= warn_f.location_cad_mm[0] <= 16.0
    assert 4.0 <= warn_f.location_cad_mm[2] <= 10.0


def test_geometry_checks_pure_helper_unit_paths(tmp_path: Path) -> None:
    """Direct unit tests for geometry_checks helpers: STEP, slices, walls, solids, dedupe, spans."""
    from shapely.geometry import Polygon
    from shapely.geometry import box as shapely_box

    from harness.validators.geometry_checks import (
        build_slice_heights,
        check_brep_step,
        count_mesh_solids,
        dedupe_points_3d,
        estimate_min_wall_mm,
        measure_bridges_and_cantilevers,
    )

    # 1. check_brep_step: None / missing / valid STEP / corrupt STEP
    res_none = check_brep_step(None)
    assert res_none.brep_valid is None and res_none.solid_count == 0
    res_missing = check_brep_step(tmp_path / "does_not_exist.step")
    assert res_missing.brep_valid is None and res_missing.step_sha256 is None

    valid_step = tmp_path / "valid.step"
    bd.export_step(bd.Box(10.0, 10.0, 10.0), str(valid_step))
    res_ok = check_brep_step(valid_step)
    assert res_ok.brep_valid is True
    assert res_ok.solid_count == 1
    assert res_ok.step_sha256 is not None and len(res_ok.step_sha256) == 64

    corrupt_step = tmp_path / "corrupt.step"
    corrupt_step.write_text("NOT A VALID STEP FILE", encoding="utf-8")
    res_bad = check_brep_step(corrupt_step)
    assert res_bad.brep_valid is False
    assert any(f.code in {"NO_SOLIDS", "STEP_LOAD_ERROR"} for f in res_bad.findings)

    # 2. build_slice_heights: non-finite, zero-height, micro-thin, >40 horizontal levels
    box_tm = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    assert build_slice_heights(box_tm, float("nan"), 10.0) == []
    assert build_slice_heights(box_tm, 0.0, float("inf")) == []
    assert build_slice_heights(box_tm, 5.0, 5.0) == []
    micro = build_slice_heights(box_tm, 0.0, 0.05)
    assert len(micro) >= 1 and all(0.0 < z < 0.05 for z in micro)

    # Many distinct horizontal steps (>40 unique Z levels) caps cleanly
    stacked = [
        trimesh.creation.box(
            extents=(10.0, 10.0, 0.4),
            transform=trimesh.transformations.translation_matrix([0, 0, i * 1.0 + 0.2]),
        )
        for i in range(50)
    ]
    many_steps = trimesh.util.concatenate(stacked)
    assert isinstance(many_steps, trimesh.Trimesh)
    heights = build_slice_heights(many_steps, 0.0, 50.0, max_slices=80)
    assert len(heights) >= 10
    assert heights == sorted(heights)

    # 3. estimate_min_wall_mm: empty slices, large solid (>32 mm), and thin strip
    assert estimate_min_wall_mm([]) is None
    huge_poly = shapely_box(0.0, 0.0, 60.0, 50.0)
    assert estimate_min_wall_mm([(1.0, huge_poly)]) == pytest.approx(50.0, abs=0.1)
    thin_poly = shapely_box(0.0, 0.0, 0.6, 20.0)
    est_thin = estimate_min_wall_mm([(1.0, thin_poly)], warn_geoms=[thin_poly])
    assert est_thin is not None and 0.45 <= est_thin <= 0.84

    # 4. count_mesh_solids with manifold=None falls back to scipy face adjacency
    b1 = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    b2 = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    b2.apply_translation([30.0, 0.0, 0.0])
    two_boxes = trimesh.util.concatenate([b1, b2])
    assert isinstance(two_boxes, trimesh.Trimesh)
    assert count_mesh_solids(two_boxes, None) == 2

    # 5. dedupe_points_3d enforces tolerance and limit
    pts = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (5.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
    assert len(dedupe_points_3d(pts, tol_mm=2.0, limit=32)) == 3
    assert len(dedupe_points_3d(pts, tol_mm=0.1, limit=2)) == 2

    # 6. measure_bridges_and_cantilevers: empty/bad dz, bridge, hollow roof, cantilever
    p_base = shapely_box(-20.0, -10.0, 20.0, 10.0)
    assert measure_bridges_and_cantilevers(Polygon(), p_base, 0.4, 45.0) == (0.0, 0.0)
    assert measure_bridges_and_cantilevers(p_base, p_base, 0.0, 45.0) == (0.0, 0.0)

    pillars = shapely_box(-20.0, -6.0, -14.0, 6.0).union(shapely_box(14.0, -6.0, 20.0, 6.0))
    roof = shapely_box(-20.0, -6.0, 20.0, 6.0)
    b_span, cant = measure_bridges_and_cantilevers(pillars, roof, 0.4, 45.0)
    assert b_span == pytest.approx(28.0, abs=3.0)
    assert cant == pytest.approx(0.0)

    stem = shapely_box(-20.0, -6.0, -10.0, 6.0)
    arm = shapely_box(-20.0, -6.0, 10.0, 6.0)
    b_span2, cant2 = measure_bridges_and_cantilevers(stem, arm, 0.4, 45.0)
    assert b_span2 == pytest.approx(0.0)
    assert cant2 > 15.0


def test_tall_part_over_200mm_never_skips_bridge_check_and_prioritizes_ceilings(
    tmp_path: Path,
) -> None:
    """P1-C regression: >200 mm tall part maintains eff_step <= 1.0 mm and detects high bridge."""
    from harness.validators.geometry_checks import build_slice_heights

    # 220 mm tall dual-pillar frame with a 30 mm unsupported bridge roof at Z = 185..190 mm
    with bd.BuildPart() as bp_tall:
        with bd.Locations((-19.0, 0.0, 0.0)):
            bd.Box(8.0, 24.0, 220.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((19.0, 0.0, 0.0)):
            bd.Box(8.0, 24.0, 220.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 185.0)):
            bd.Box(46.0, 24.0, 5.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        # Wide base tying both pillars together on the bed
        bd.Box(54.0, 32.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))

    tall_stl = _export_stl(bp_tall.part, tmp_path / "tall_220_bridge.stl")
    tm = trimesh.load(str(tall_stl), force="mesh")
    assert isinstance(tm, trimesh.Trimesh)

    heights = build_slice_heights(tm, 0.0, 220.0, slice_step_mm=0.4)
    diffs = np.diff(np.asarray(heights, dtype=np.float64))
    assert float(diffs.max()) <= 1.05
    # Downward ceiling at Z=185.0 must be straddled tightly (184.92 & 185.08)
    assert any(abs(z - 184.92) < 0.05 for z in heights)
    assert any(abs(z - 185.08) < 0.05 for z in heights)

    qa_tall = run_geometry_qa(tall_stl, material="pla_basic", render_footprint=False)
    assert qa_tall.max_bridge_span_mm == pytest.approx(30.0, abs=2.5)
    assert any(f.code == "BRIDGE_SPAN_WARN" for f in qa_tall.findings)

    # Even with coarse caller slice_step_mm=2.5, max_bridge_dz = max(2.0, 1.5*eff_step) catches it
    qa_coarse = run_geometry_qa(
        tall_stl, material="pla_basic", slice_step_mm=2.5, render_footprint=False
    )
    assert qa_coarse.max_bridge_span_mm == pytest.approx(30.0, abs=2.5)

    # Downward ceilings (nz < -0.98) take priority over >100 upward ridges (cap raised 40 -> 120)
    up_boxes = [
        trimesh.creation.box(
            extents=(10.0, 10.0, 0.5),
            transform=trimesh.transformations.translation_matrix([0, 0, i * 2.0 + 0.25]),
        )
        for i in range(65)
    ]
    ceiling_slab = trimesh.creation.box(
        extents=(40.0, 40.0, 2.0),
        transform=trimesh.transformations.translation_matrix([0, 0, 191.0]),  # bottom at Z=190
    )
    stacked_mesh = trimesh.util.concatenate([*up_boxes, ceiling_slab])
    assert isinstance(stacked_mesh, trimesh.Trimesh)
    pri_heights = build_slice_heights(stacked_mesh, 0.0, 210.0, slice_step_mm=0.4)
    assert any(abs(z - 189.92) < 0.05 for z in pri_heights)
    assert any(abs(z - 190.08) < 0.05 for z in pri_heights)


def test_estimate_min_wall_no_slice_truncation_and_deduplication(tmp_path: Path) -> None:
    """P1-C regression: estimate_min_wall_mm never truncates at [:4] and finds thinnest slice."""
    from shapely.geometry import box as shapely_box

    from harness.validators.geometry_checks import estimate_min_wall_mm

    # 1. Thinnest warn wall (0.52 mm) placed at index 10 (well past old [:4] truncation!)
    warn_thick = shapely_box(0.0, 0.0, 0.78, 20.0)
    warn_thin = shapely_box(0.0, 0.0, 0.52, 20.0)
    warn_list = [warn_thick] * 10 + [warn_thin]
    slices = [(float(i + 1), g) for i, g in enumerate(warn_list)]
    est = estimate_min_wall_mm(slices, warn_geoms=warn_list)
    assert est is not None
    assert est == pytest.approx(0.52, abs=0.04)

    # 2. All slices > target_mm (1.2 mm): 30 identical 20 mm slabs + 1 thin 1.5 mm rib
    thick_slab = shapely_box(0.0, 0.0, 20.0, 20.0)
    thin_rib_gt_target = shapely_box(0.0, 0.0, 1.50, 20.0)
    gt_slices = [(float(i + 1), thick_slab) for i in range(30)] + [(31.0, thin_rib_gt_target)]
    est_gt = estimate_min_wall_mm(gt_slices, target_mm=1.2)
    assert est_gt is not None
    assert est_gt == pytest.approx(1.50, abs=0.06)

    # 3. End-to-end 3D part: tall 0.78 mm wall topped by a shorter 0.54 mm wall segment
    with bd.BuildPart() as bp_stepped_wall:
        bd.Box(25.0, 25.0, 4.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 4.0)):
            bd.Box(0.78, 12.0, 5.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 9.0)):
            bd.Box(0.54, 12.0, 1.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    qa_stepped = run_geometry_qa(
        _export_stl(bp_stepped_wall.part, tmp_path / "stepped_warn_wall.stl"),
        material="pla_basic",
        render_footprint=False,
        structural_exempt=True,
    )
    assert qa_stepped.walls is not None
    assert qa_stepped.walls.min_detected_mm is not None
    assert qa_stepped.walls.min_detected_mm == pytest.approx(0.54, abs=0.06)


def test_p2s_purge_and_wrapping_exclude_zones_qa_and_sheet4(tmp_path: Path) -> None:
    """P1-C: Front purge strip and rear-right wrapping zone emit WARN & render on Sheet 4."""
    from harness.render.panels import render_bed_footprint_panel

    # 1. Part placed inside front purge strip: centered Y in [-126, -118] (bed Y in [2, 10])
    purge_hit = bd.Pos(0.0, -122.0, 0.0) * bd.Box(
        30.0, 8.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    qa_purge = run_geometry_qa(
        _export_stl(purge_hit, tmp_path / "purge_hit.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    purge_findings = [f for f in qa_purge.findings if f.code == "PURGE_EXCLUSION_ZONE"]
    assert len(purge_findings) == 1
    assert purge_findings[0].severity is Severity.WARN
    assert "+Y" in purge_findings[0].suggestion or "+10.0" in purge_findings[0].suggestion

    # 2. Part placed in rear-right wrapping_exclude_area:
    #    bed X in [153, 216], Y in [235, 256] -> centered X in [25, 88], Y in [107, 128]
    wrap_hit = bd.Pos(56.0, 117.0, 0.0) * bd.Box(
        30.0, 14.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    qa_wrap = run_geometry_qa(
        _export_stl(wrap_hit, tmp_path / "wrap_hit.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    wrap_findings = [f for f in qa_wrap.findings if f.code == "WRAPPING_EXCLUSION_ZONE"]
    assert len(wrap_findings) == 1
    assert wrap_findings[0].severity is Severity.WARN
    assert "Shift placement" in wrap_findings[0].suggestion

    # 3. Rear-left mirrored position (X=-56, Y=+117) does NOT hit wrapping or purge zones
    rear_left = bd.Pos(-56.0, 117.0, 0.0) * bd.Box(
        30.0, 14.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    qa_rl = run_geometry_qa(
        _export_stl(rear_left, tmp_path / "rear_left.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    assert not any(
        f.code in {"PURGE_EXCLUSION_ZONE", "WRAPPING_EXCLUSION_ZONE"} for f in qa_rl.findings
    )

    # 4. Sheet 4 footprint panel & map visibly render both amber purge and violet wrapping zones
    clean_box = bd.Box(30.0, 30.0, 15.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    clean_stl = _export_stl(clean_box, tmp_path / "sheet4_zones.stl")
    fp_png = tmp_path / "sheet4_footprint.png"
    qa_clean = run_geometry_qa(
        clean_stl, material="pla_basic", render_footprint=True, footprint_out_path=fp_png
    )
    tm_clean = trimesh.load(str(clean_stl), force="mesh")
    assert isinstance(tm_clean, trimesh.Trimesh)

    panel_img = render_bed_footprint_panel(tm_clean, None, qa_clean, width=760, height=420)
    panel_arr = np.asarray(panel_img.convert("RGB"), dtype=np.int16)
    # Amber purge pixels (warm yellow-orange: R > 90, G > 55, B < 35)
    amber_px = int(
        ((panel_arr[:, :, 0] > 90) & (panel_arr[:, :, 1] > 55) & (panel_arr[:, :, 2] < 35)).sum()
    )
    # Violet wrapping pixels (R in [65..220], G < 150, B > 100 and B > G + 25)
    violet_px = int(
        (
            (panel_arr[:, :, 0] > 65)
            & (panel_arr[:, :, 2] > 100)
            & (panel_arr[:, :, 2] > panel_arr[:, :, 1] + 25)
        ).sum()
    )
    assert amber_px > 500, f"Expected visible amber front purge strip on Sheet 4, got {amber_px} px"
    assert violet_px > 300, f"Expected visible violet wrapping zone on Sheet 4, got {violet_px} px"

    fp_arr = np.asarray(Image.open(fp_png).convert("RGB"), dtype=np.int16)
    fp_amber = int(((fp_arr[:, :, 0] > 90) & (fp_arr[:, :, 1] > 55) & (fp_arr[:, :, 2] < 45)).sum())
    fp_violet = int(
        (
            (fp_arr[:, :, 0] > 60)
            & (fp_arr[:, :, 2] > 100)
            & (fp_arr[:, :, 2] > fp_arr[:, :, 1] + 25)
        ).sum()
    )
    assert fp_amber > 1000
    assert fp_violet > 500


def test_compute_lever_play_clearance_stackup_and_wobble_advisory() -> None:
    """P2-B: compute_lever_play solves exact pin-bore tilt, stackup, and wobble warning."""
    from harness.cad_lib.joints import compute_lever_play
    from harness.cad_lib.profiles import load_calibration_profile
    from harness.contracts import FitClass

    cal = load_calibration_profile()

    # 1. Calibrated PLA Basic sliding fit (0.28 mm/side, 0.56 mm diametral) on short hub -> warns
    short_hub = compute_lever_play(
        pin_diameter_mm=6.0,
        engagement_length_mm=8.0,
        lever_length_mm=80.0,
        material="pla_basic",
        fit=FitClass.SLIDING,
        max_tip_wobble_mm=2.0,
        profile=cal,
    )
    assert short_hub.material_id == "pla_basic"
    assert short_hub.bore_diameter_mm == pytest.approx(6.56, abs=1e-4)
    assert short_hub.radial_clearance_mm == pytest.approx(0.28, abs=1e-4)
    assert short_hub.diametral_clearance_mm == pytest.approx(0.56, abs=1e-4)
    assert short_hub.axial_clearance_mm == pytest.approx(0.28, abs=1e-4)
    # Exact pin-bore contact invariant: D * cos(theta) - h * sin(theta) == d
    theta = math.radians(short_hub.half_angle_deg)
    assert short_hub.bore_diameter_mm * math.cos(
        theta
    ) - short_hub.engagement_length_mm * math.sin(theta) == pytest.approx(6.0, abs=1e-3)
    assert short_hub.angular_play_deg == pytest.approx(2.0 * short_hub.half_angle_deg, abs=1e-3)
    assert short_hub.tip_wobble_mm > 10.0
    assert short_hub.within_tolerance is False
    assert len(short_hub.warnings) == 1
    assert "engagement_length_mm" in short_hub.warnings[0]

    # 2. Tighter snug fit + deeper engagement + shorter lever stays cleanly within tolerance
    deep_hub = compute_lever_play(
        pin_diameter_mm=6.0,
        engagement_length_mm=24.0,
        lever_length_mm=30.0,
        material="pla_basic",
        fit=FitClass.SNUG,
        axial_clearance_mm=0.15,
        max_tip_wobble_mm=1.5,
        profile=cal,
    )
    assert deep_hub.within_tolerance is True
    assert deep_hub.warnings == []
    assert deep_hub.tip_wobble_mm < 1.5

    # 3. PETG-CF calibrated sliding clearance (0.30 mm) + manufacturing tolerance stackup
    petg_res = compute_lever_play(
        pin_diameter_mm=5.0,
        engagement_length_mm=12.0,
        lever_length_mm=50.0,
        material="petg_cf",
        fit="sliding",
        manufacturing_tolerance_mm=0.05,
        profile=cal,
    )
    assert petg_res.bore_diameter_mm == pytest.approx(5.60, abs=1e-4)
    assert petg_res.radial_clearance_mm == pytest.approx(0.35, abs=1e-4)
    assert petg_res.axial_clearance_mm == pytest.approx(0.35, abs=1e-4)

    # 4. Zero clearance (bore == pin, axial == 0) yields exact 0.0 angular play and tip wobble
    zero_play = compute_lever_play(
        pin_diameter_mm=6.0,
        bore_diameter_mm=6.0,
        engagement_length_mm=10.0,
        lever_length_mm=50.0,
        axial_clearance_mm=0.0,
        profile=cal,
    )
    assert zero_play.angular_play_deg == pytest.approx(0.0)
    assert zero_play.tip_wobble_mm == pytest.approx(0.0)
    assert zero_play.within_tolerance is True

    # 5. Interference bore < pin raises ValueError
    with pytest.raises(ValueError, match="bore_diameter_mm"):
        compute_lever_play(
            pin_diameter_mm=6.0,
            bore_diameter_mm=5.8,
            engagement_length_mm=10.0,
            lever_length_mm=40.0,
        )


def test_2d_flex_slot_fusion_risk_detects_narrow_slots_and_ignores_normal_parts(
    tmp_path: Path,
) -> None:
    """P2-B: <0.45 mm flex slots emit NARROW_SLOT_FUSION_RISK while wide slots & brackets pass."""
    # 1. Plate with a narrow 0.26 mm compliant flex slot -> emits NARROW_SLOT_FUSION_RISK (WARN)
    with bd.BuildPart() as bp_narrow:
        bd.Box(30.0, 24.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 4.0, 0.0)):
            bd.Box(
                0.26,
                16.0,
                8.0,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                mode=bd.Mode.SUBTRACT,
            )
    qa_narrow = run_geometry_qa(
        _export_stl(bp_narrow.part, tmp_path / "narrow_flex_slot.stl"),
        material="pla_basic",
        render_footprint=False,
        structural_exempt=True,
    )
    assert qa_narrow.ok is True
    assert qa_narrow.status == "warn"
    slot_findings = [f for f in qa_narrow.findings if f.code == "NARROW_SLOT_FUSION_RISK"]
    assert len(slot_findings) == 1
    sf = slot_findings[0]
    assert sf.severity is Severity.WARN
    assert sf.metric_value is not None and 0.20 <= sf.metric_value <= 0.32
    assert sf.threshold_value == pytest.approx(0.45, abs=1e-3)
    assert sf.location_cad_mm is not None
    assert abs(sf.location_cad_mm[0]) < 0.5
    assert 0.0 < sf.location_cad_mm[2] < 8.0

    # 2. Same plate with a safe 0.70 mm wide flex slot -> ZERO NARROW_SLOT_FUSION_RISK warnings
    with bd.BuildPart() as bp_wide:
        bd.Box(30.0, 24.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 4.0, 0.0)):
            bd.Box(
                0.70,
                16.0,
                8.0,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                mode=bd.Mode.SUBTRACT,
            )
    qa_wide = run_geometry_qa(
        _export_stl(bp_wide.part, tmp_path / "wide_flex_slot.stl"),
        material="pla_basic",
        render_footprint=False,
        structural_exempt=True,
    )
    assert qa_wide.ok is True
    assert qa_wide.status == "pass"
    assert not any(f.code == "NARROW_SLOT_FUSION_RISK" for f in qa_wide.findings)

    # 3. Sharp 90-deg L-bracket AND concave-filleted L-bracket -> ZERO false positives!
    with bd.BuildPart() as bp_l:
        with bd.BuildSketch(bd.Plane.XY):
            with bd.BuildLine():
                bd.Polyline(
                    (-15.0, -15.0),
                    (15.0, -15.0),
                    (15.0, -5.0),
                    (-5.0, -5.0),
                    (-5.0, 15.0),
                    (-15.0, 15.0),
                    close=True,
                )
            bd.make_face()
        bd.extrude(amount=10.0)
    qa_l = run_geometry_qa(
        _export_stl(bp_l.part, tmp_path / "sharp_l_bracket.stl"),
        material="pla_basic",
        render_footprint=False,
        structural_exempt=True,
    )
    assert qa_l.ok is True
    assert qa_l.status == "pass"
    assert not any(f.code == "NARROW_SLOT_FUSION_RISK" for f in qa_l.findings)

    # Concave interior fillet (R=2.0 mm) + rounded exterior corners (R=2.0 mm)
    assert bp_l.part is not None
    vert_edges = bp_l.part.edges().filter_by(bd.Axis.Z)
    filleted_l = bd.fillet(vert_edges, radius=2.0)
    qa_fil_l = run_geometry_qa(
        _export_stl(filleted_l, tmp_path / "filleted_l_bracket.stl"),
        material="pla_basic",
        render_footprint=False,
        structural_exempt=True,
    )
    assert qa_fil_l.ok is True
    assert qa_fil_l.status == "pass"
    assert not any(f.code == "NARROW_SLOT_FUSION_RISK" for f in qa_fil_l.findings)

