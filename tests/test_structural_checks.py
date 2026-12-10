"""Tests for Tier 1 fragile-protrusion & Z-layer bending structural screening."""

from __future__ import annotations

import json
import time
from pathlib import Path

import build123d as bd

from harness.cad_lib import build_p2s_calibration_coupon, export_iteration_artifacts
from harness.contracts import Severity
from harness.validators.geometry_qa import run_geometry_qa
from harness.validators.structural_checks import analyze_structural_protrusions


def _export_stl(shape: bd.Shape, path: Path) -> Path:
    bd.export_stl(shape, str(path), tolerance=0.015, angular_tolerance=0.05)
    return path


def _build_housing_with_vertical_cable_ear(
    *,
    ear_thickness_mm: float = 2.4,
    ear_width_mm: float = 12.0,
    ear_height_mm: float = 18.0,
    fillet_radius_mm: float = 0.0,
    add_gusset: bool = False,
) -> bd.Part:
    """Build a 44x44x8 mm housing base with a vertical cable-winding ear sticking up (+Z)."""
    with bd.BuildPart() as bp:
        bd.Box(44.0, 44.0, 8.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 8.0)):
            bd.Box(
                ear_thickness_mm,
                ear_width_mm,
                ear_height_mm,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
            )
        if add_gusset:
            # 45-degree triangular gusset ribs bracing BOTH sides of the vertical ear
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    bd.Polyline(
                        (-ear_thickness_mm / 2.0 - 12.0, 8.0),
                        (ear_thickness_mm / 2.0 + 12.0, 8.0),
                        (ear_thickness_mm / 2.0, 8.0 + 14.0),
                        (-ear_thickness_mm / 2.0, 8.0 + 14.0),
                        close=True,
                    )
                bd.make_face()
            bd.extrude(amount=ear_width_mm / 2.0, both=True)
        if fillet_radius_mm > 0.0:
            root_edges = bp.edges().filter_by(
                lambda e: (
                    abs(e.center().Z - 8.0) < 0.05
                    and abs(abs(e.center().X) - ear_thickness_mm / 2.0) < 0.1
                )
            )
            if root_edges:
                bd.fillet(root_edges, radius=fillet_radius_mm)

    part = bp.part
    assert part is not None
    return part


def _build_housing_with_horizontal_cable_ear(
    *,
    ear_thickness_mm: float = 2.2,
    ear_width_mm: float = 10.0,
    ear_length_mm: float = 18.0,
    fillet_radius_mm: float = 0.0,
    add_gusset: bool = False,
) -> bd.Part:
    """Build a 40x36x24 mm housing block with a horizontal cable ear protruding along +X."""
    with bd.BuildPart() as bp:
        bd.Box(40.0, 36.0, 24.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((20.0, 0.0, 12.0)):
            bd.Box(
                ear_length_mm,
                ear_width_mm,
                ear_thickness_mm,
                align=(bd.Align.MIN, bd.Align.CENTER, bd.Align.CENTER),
            )
        if add_gusset:
            with bd.BuildSketch(bd.Plane.XZ):
                with bd.BuildLine():
                    bd.Polyline(
                        (20.0, 2.0),
                        (20.0 + 12.0, 12.0 - ear_thickness_mm / 2.0),
                        (20.0, 12.0 - ear_thickness_mm / 2.0),
                        close=True,
                    )
                bd.make_face()
            bd.extrude(amount=ear_width_mm / 2.0, both=True)
        if fillet_radius_mm > 0.0:
            root_edges = bp.edges().filter_by(
                lambda e: (
                    abs(e.center().X - 20.0) < 0.05
                    and abs(abs(e.center().Z - 12.0) - ear_thickness_mm / 2.0) < 0.1
                )
            )
            if root_edges:
                bd.fillet(root_edges, radius=fillet_radius_mm)

    part = bp.part
    assert part is not None
    return part


def test_fragile_unfilleted_vertical_cable_ear_fails_and_gusseted_ear_passes(
    tmp_path: Path,
) -> None:
    """Sharp vertical ear fails FRAGILE_PROTRUSION + Z_LAYER_BENDING + MISSING_ROOT_FILLET."""
    fragile_part = _build_housing_with_vertical_cable_ear(
        ear_thickness_mm=2.4, ear_width_mm=12.0, ear_height_mm=18.0, fillet_radius_mm=0.0
    )
    fragile_dir = tmp_path / "fragile_vert"
    exp_bad = export_iteration_artifacts(fragile_part, fragile_dir, material="pla_basic")
    qa_bad = run_geometry_qa(
        exp_bad.threemf_path,
        step_path=exp_bad.step_path,
        material="pla_basic",
        render_footprint=False,
    )

    codes_bad = {f.code for f in qa_bad.findings}
    assert qa_bad.ok is False
    assert qa_bad.status == "fail"
    assert "FRAGILE_PROTRUSION" in codes_bad
    assert "Z_LAYER_BENDING_RISK" in codes_bad
    assert "MISSING_ROOT_FILLET" in codes_bad

    frag_finding = next(f for f in qa_bad.findings if f.code == "FRAGILE_PROTRUSION")
    assert frag_finding.severity is Severity.FAIL
    assert "K_t=2.20" in frag_finding.message
    assert "t_req" in frag_finding.suggestion
    assert frag_finding.location_cad_mm is not None

    # Gusseted version of the exact same vertical ear passes cleanly
    gusset_part = _build_housing_with_vertical_cable_ear(
        ear_thickness_mm=2.4,
        ear_width_mm=12.0,
        ear_height_mm=18.0,
        add_gusset=True,
    )
    gusset_dir = tmp_path / "gusset_vert"
    exp_ok = export_iteration_artifacts(gusset_part, gusset_dir, material="pla_basic")
    qa_ok = run_geometry_qa(
        exp_ok.threemf_path,
        step_path=exp_ok.step_path,
        material="pla_basic",
        render_footprint=False,
    )

    codes_ok = {f.code for f in qa_ok.findings}
    assert qa_ok.ok is True
    assert "FRAGILE_PROTRUSION" not in codes_ok
    assert "Z_LAYER_BENDING_RISK" not in codes_ok
    assert "MISSING_ROOT_FILLET" not in codes_ok


def test_horizontal_fragile_ear_vs_thickened_filleted_ear_and_step_fillet_detection(
    tmp_path: Path,
) -> None:
    """Horizontal thin ear fails; thickened filleted ear passes with STEP fillet detection."""
    bad_horiz = _build_housing_with_horizontal_cable_ear(
        ear_thickness_mm=2.0, ear_width_mm=10.0, ear_length_mm=18.0, fillet_radius_mm=0.0
    )
    qa_bad = run_geometry_qa(
        _export_stl(bad_horiz, tmp_path / "bad_horiz.stl"),
        material="pla_basic",
        render_footprint=False,
    )
    bad_codes = {f.code for f in qa_bad.findings}
    assert qa_bad.ok is False
    assert "FRAGILE_PROTRUSION" in bad_codes
    assert "MISSING_ROOT_FILLET" in bad_codes

    # Thickened + R=3.0 mm filleted horizontal ear (in-plane XY) passes structural checks
    good_horiz = _build_housing_with_horizontal_cable_ear(
        ear_thickness_mm=5.2, ear_width_mm=14.0, ear_length_mm=18.0, fillet_radius_mm=3.0
    )
    good_dir = tmp_path / "good_horiz"
    exp_good = export_iteration_artifacts(good_horiz, good_dir, material="pla_basic")
    qa_good = run_geometry_qa(
        exp_good.threemf_path,
        step_path=exp_good.step_path,
        material="pla_basic",
        render_footprint=False,
    )
    good_codes = {f.code for f in qa_good.findings}
    assert qa_good.ok is True
    assert "FRAGILE_PROTRUSION" not in good_codes
    assert "MISSING_ROOT_FILLET" not in good_codes

    # Thin filleted ear (t=2.2 mm, R=2.0 mm): STEP B-Rep detects fillet (no MISSING_ROOT_FILLET),
    # while FRAGILE_PROTRUSION still flags insufficient section modulus!
    thin_filleted = _build_housing_with_vertical_cable_ear(
        ear_thickness_mm=2.2, ear_width_mm=10.0, ear_height_mm=18.0, fillet_radius_mm=2.0
    )
    tf_dir = tmp_path / "thin_filleted"
    exp_tf = export_iteration_artifacts(thin_filleted, tf_dir, material="pla_basic")
    qa_tf = run_geometry_qa(
        exp_tf.threemf_path,
        step_path=exp_tf.step_path,
        material="pla_basic",
        render_footprint=False,
    )
    tf_codes = {f.code for f in qa_tf.findings}
    assert "FRAGILE_PROTRUSION" in tf_codes
    assert "MISSING_ROOT_FILLET" not in tf_codes


def test_params_json_design_load_and_structural_exempt_opt_out(tmp_path: Path) -> None:
    """params.json honors both structural_exempt=true opt-out and custom design_load_n."""
    ear_part = _build_housing_with_vertical_cable_ear(
        ear_thickness_mm=3.2, ear_width_mm=12.0, ear_height_mm=15.0, fillet_radius_mm=1.5
    )

    # 1. structural_exempt: true in params.json skips structural screening cleanly
    exempt_dir = tmp_path / "exempt_iter"
    exempt_dir.mkdir()
    stl_exempt = _export_stl(ear_part, exempt_dir / "model.stl")
    (exempt_dir / "params.json").write_text(
        json.dumps(
            {
                "version": "v001",
                "material": "pla_basic",
                "parameters": {"structural_exempt": True},
            }
        ),
        encoding="utf-8",
    )
    qa_exempt = run_geometry_qa(stl_exempt, material="pla_basic", render_footprint=False)
    assert qa_exempt.ok is True
    assert not any(
        f.code in {"FRAGILE_PROTRUSION", "Z_LAYER_BENDING_RISK", "MISSING_ROOT_FILLET"}
        for f in qa_exempt.findings
    )

    # 2. Light custom design_load_n=2.0 passes, while heavy design_load_n=25.0 fails!
    light_dir = tmp_path / "light_iter"
    light_dir.mkdir()
    stl_light = _export_stl(ear_part, light_dir / "model.stl")
    (light_dir / "params.json").write_text(
        json.dumps(
            {
                "version": "v001",
                "material": "pla_basic",
                "parameters": {"design_load_n": 2.0},
            }
        ),
        encoding="utf-8",
    )
    qa_light = run_geometry_qa(stl_light, material="pla_basic", render_footprint=False)
    assert qa_light.ok is True
    assert not any(f.code == "FRAGILE_PROTRUSION" for f in qa_light.findings)

    heavy_dir = tmp_path / "heavy_iter"
    heavy_dir.mkdir()
    stl_heavy = _export_stl(ear_part, heavy_dir / "model.stl")
    (heavy_dir / "params.json").write_text(
        json.dumps(
            {
                "version": "v001",
                "material": "pla_basic",
                "parameters": {"design_load_n": 25.0},
            }
        ),
        encoding="utf-8",
    )
    qa_heavy = run_geometry_qa(stl_heavy, material="pla_basic", render_footprint=False)
    assert qa_heavy.ok is False
    assert any(
        f.code == "FRAGILE_PROTRUSION" and f.severity is Severity.FAIL for f in qa_heavy.findings
    )


def test_structural_screening_zero_false_positives_and_under_200ms(tmp_path: Path) -> None:
    """Closed boxes, base-plate towers, and calibration coupons avoid false fails (<200 ms)."""
    from harness.mesh.io import load_mesh_cad_mm
    from harness.mesh.slicing import build_manifold_with_repair

    # 1. Hollow open-top box enclosure (3 mm walls, 50x50x24 mm) -> closed shell, no ears
    with bd.BuildPart() as bp_box:
        bd.Box(50.0, 50.0, 24.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, 0.0, 3.0)):
            bd.Box(
                44.0,
                44.0,
                22.0,
                align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN),
                mode=bd.Mode.SUBTRACT,
            )
    stl_box = _export_stl(bp_box.part, tmp_path / "enclosure.stl")
    qa_box = run_geometry_qa(stl_box, material="pla_basic", render_footprint=False)
    assert qa_box.ok is True
    assert not any(f.code == "FRAGILE_PROTRUSION" for f in qa_box.findings)

    # 2. P2S calibration coupon (4.5 mm standing test ribs) -> zero structural false fails
    coupon = build_p2s_calibration_coupon("pla_basic", include_pin=True, engrave_labels=False)
    qa_coupon = run_geometry_qa(
        _export_stl(coupon, tmp_path / "coupon.stl"), material="pla_basic", render_footprint=False
    )
    assert not any(f.code == "FRAGILE_PROTRUSION" for f in qa_coupon.findings)

    # 3. Runtime performance budget (< 200 ms) on a housing with a cable ear
    ear_stl = _export_stl(_build_housing_with_vertical_cable_ear(), tmp_path / "perf_ear.stl")
    raw = load_mesh_cad_mm(ear_stl)
    mesh, manifold, _, _, _ = build_manifold_with_repair(raw)
    t0 = time.perf_counter()
    res = analyze_structural_protrusions(mesh, manifold, material="pla_basic")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"Structural screening took {elapsed_ms:.1f} ms (>= 200 ms)"
    assert len(res.protrusions) >= 1
    assert any(f.code == "FRAGILE_PROTRUSION" for f in res.findings)
