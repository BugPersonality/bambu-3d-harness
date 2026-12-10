"""Tests for deterministic layer-by-layer G-code PIP air-gap QA (G1 + G2/G3 + .gcode.3mf)."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import pytest

from harness.contracts import Severity
from harness.validators.gcode_pip_qa import (
    analyze_gcode_lines,
    linearize_gcode_arc,
    run_gcode_pip_qa,
)


def _rect_loop_gcode(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    e_step: float = 0.5,
) -> list[str]:
    """Emit relative-E G0/G1 moves tracing a closed rectangle perimeter."""
    return [
        f"G0 X{x0:.3f} Y{y0:.3f}",
        f"G1 X{x1:.3f} Y{y0:.3f} E{e_step:.4f}",
        f"G1 X{x1:.3f} Y{y1:.3f} E{e_step:.4f}",
        f"G1 X{x0:.3f} Y{y1:.3f} E{e_step:.4f}",
        f"G1 X{x0:.3f} Y{y0:.3f} E{e_step:.4f}",
    ]


def _make_dual_square_gcode(
    *,
    centerline_gap_mm: float,
    z_heights: tuple[float, ...] = (0.2, 0.4),
    include_arcs: bool = True,
    with_features: bool = False,
    with_objects: bool = False,
    arc_radial_gap_mm: float | None = None,
) -> str:
    """Build synthetic M83 G-code with two rectangular islands (and optional G2/G3 circles)."""
    lines = ["G90", "M83", "; LINE_WIDTH: 0.42"]
    for z in z_heights:
        lines.append(f"G0 Z{z:.3f}")
        if with_objects:
            lines.append("; printing object leaf_a")
        if with_features:
            lines.append("; FEATURE: Outer wall")
        lines.extend(_rect_loop_gcode(10.0, 10.0, 20.0, 20.0))
        if with_features:
            # Add inner wall & infill inside leaf_a (must NOT false-positive as fusion!)
            lines.append("; FEATURE: Inner wall")
            lines.extend(_rect_loop_gcode(10.42, 10.42, 19.58, 19.58))
            lines.append("; FEATURE: Sparse infill")
            lines.append("G0 X11.000 Y15.000")
            lines.append("G1 X19.000 Y15.000 E0.4000")
        if with_objects:
            lines.append("; stop printing object")
            lines.append("; printing object leaf_b")
        if with_features:
            lines.append("; FEATURE: Outer wall")
        bx0 = 20.0 + centerline_gap_mm
        lines.extend(_rect_loop_gcode(bx0, 10.0, bx0 + 10.0, 20.0))
        if with_objects:
            lines.append("; stop printing object")

        if include_arcs:
            # Concentric pin (G3 CCW full circle R=3.0) + bore (G2 CW two R-format arcs)
            r_pin = 3.0
            r_bore = r_pin + (
                arc_radial_gap_mm if arc_radial_gap_mm is not None else centerline_gap_mm
            )
            cx, cy = 50.0, 50.0
            if with_objects:
                lines.append("; printing object pin_inner")
            if with_features:
                lines.append("; FEATURE: Outer wall")
            lines.append(f"G0 X{cx + r_pin:.3f} Y{cy:.3f}")
            lines.append(f"G3 X{cx + r_pin:.3f} Y{cy:.3f} I{-r_pin:.3f} J0.000 E1.2000")
            if with_objects:
                lines.append("; stop printing object")
                lines.append("; printing object ring_outer")
            # Bore drawn as two G2 CW R-format semicircles
            lines.append(f"G0 X{cx + r_bore:.3f} Y{cy:.3f}")
            lines.append(f"G2 X{cx - r_bore:.3f} Y{cy:.3f} R{r_bore:.3f} E0.7000")
            lines.append(f"G2 X{cx + r_bore:.3f} Y{cy:.3f} R{r_bore:.3f} E0.7000")
            if with_objects:
                lines.append("; stop printing object")

    return "\n".join(lines) + "\n"


def test_linearize_gcode_arc_ij_and_r_cw_ccw_geometry() -> None:
    """Verifies CW/CCW arc linearization for both I/J full circles and +/-R radius arcs."""
    # Full 360 deg CCW circle centered at (10, 10) with R=5
    pts_ccw = linearize_gcode_arc(15.0, 10.0, 15.0, 10.0, clockwise=False, i_off=-5.0, j_off=0.0)
    assert len(pts_ccw) >= 32
    assert pts_ccw[0] == pytest.approx((15.0, 10.0))
    assert pts_ccw[-1] == pytest.approx((15.0, 10.0))
    # First quarter point should move into +Y (CCW)
    assert pts_ccw[len(pts_ccw) // 4][1] > 14.5
    for x, y in pts_ccw:
        assert math.hypot(x - 10.0, y - 10.0) == pytest.approx(5.0, abs=1e-6)

    # Semicircle CW using R > 0 from (0, 0) to (10, 0) -> curves through +Y (5, +5)
    pts_cw_r = linearize_gcode_arc(0.0, 0.0, 10.0, 0.0, clockwise=True, radius=5.0)
    mid_cw = pts_cw_r[len(pts_cw_r) // 2]
    assert mid_cw[0] == pytest.approx(5.0, abs=0.1)
    assert mid_cw[1] == pytest.approx(5.0, abs=0.1)

    # Semicircle CCW using R > 0 from (0, 0) to (10, 0) -> curves through -Y (5, -5)
    pts_ccw_r = linearize_gcode_arc(0.0, 0.0, 10.0, 0.0, clockwise=False, radius=5.0)
    mid_ccw = pts_ccw_r[len(pts_ccw_r) // 2]
    assert mid_ccw[0] == pytest.approx(5.0, abs=0.1)
    assert mid_ccw[1] == pytest.approx(-5.0, abs=0.1)


def test_opt_in_default_skips_non_pip_parts(tmp_path: Path) -> None:
    """Strictly opt-in: is_pip=False returns skipped with zero findings even on fused G-code."""
    fused_gcode = tmp_path / "monolithic.gcode"
    fused_gcode.write_text(_make_dual_square_gcode(centerline_gap_mm=0.25), encoding="utf-8")

    rep = run_gcode_pip_qa(fused_gcode)  # default is_pip=False
    assert rep.ok is True
    assert rep.status == "skipped"
    assert rep.pip_enabled is False
    assert rep.findings == []
    assert rep.layers_checked == 0


def test_clean_tight_and_fused_pip_gcode_with_g1_and_g2_g3_arcs(tmp_path: Path) -> None:
    """Verifies PASS (clean gap), WARN (PIP_AIR_GAP_TIGHT), and FAIL (PIP_LAYER_FUSION)."""
    # 1. Clean PIP gap: centerline spacing 0.72 mm with 0.42 mm bead -> 0.30 mm air gap (>= 0.15)
    clean_path = tmp_path / "pip_clean.gcode"
    clean_path.write_text(
        _make_dual_square_gcode(centerline_gap_mm=0.72, include_arcs=True, with_features=True),
        encoding="utf-8",
    )
    rep_clean = run_gcode_pip_qa(clean_path, is_pip=True, line_width_mm=0.42, min_safe_gap_mm=0.15)
    assert rep_clean.ok is True
    assert rep_clean.status == "pass"
    assert rep_clean.layers_checked == 2
    assert rep_clean.multi_island_layers == 2
    assert rep_clean.arcs_linearized == 6  # 3 arcs per layer x 2 layers
    assert rep_clean.min_observed_gap_mm is not None
    assert rep_clean.min_observed_gap_mm == pytest.approx(0.30, abs=0.03)
    assert rep_clean.findings == []

    # 2. Tight PIP gap: centerline spacing 0.50 mm with 0.42 mm bead -> 0.08 mm air gap (< 0.15)
    tight_path = tmp_path / "pip_tight.gcode"
    tight_path.write_text(
        _make_dual_square_gcode(centerline_gap_mm=0.50, include_arcs=True, with_features=True),
        encoding="utf-8",
    )
    rep_tight = run_gcode_pip_qa(tight_path, is_pip=True, line_width_mm=0.42, min_safe_gap_mm=0.15)
    assert rep_tight.ok is True
    assert rep_tight.status == "warn"
    assert rep_tight.min_observed_gap_mm is not None
    assert rep_tight.min_observed_gap_mm == pytest.approx(0.08, abs=0.03)
    assert rep_tight.tight_layers == [0.2, 0.4]
    tight_findings = [f for f in rep_tight.findings if f.code == "PIP_AIR_GAP_TIGHT"]
    assert len(tight_findings) == 1
    assert tight_findings[0].severity is Severity.WARN
    assert tight_findings[0].location_cad_mm is not None

    # 3. Fused PIP islands on G1 + G2/G3 arcs (centerline spacing 0.30 mm < 0.42 mm bead -> overlap)
    fused_path = tmp_path / "pip_fused.gcode"
    fused_path.write_text(
        _make_dual_square_gcode(centerline_gap_mm=0.30, include_arcs=True, with_features=False),
        encoding="utf-8",
    )
    rep_fused = run_gcode_pip_qa(fused_path, is_pip=True, line_width_mm=0.42, min_safe_gap_mm=0.15)
    assert rep_fused.ok is False
    assert rep_fused.status == "fail"
    assert rep_fused.fused_layers == [0.2, 0.4]
    fused_findings = [f for f in rep_fused.findings if f.code == "PIP_LAYER_FUSION"]
    assert len(fused_findings) == 1
    assert fused_findings[0].severity is Severity.FAIL

    # 4. Pure G2/G3 arc fusion while straight squares stay clean (proves arcs are checked!)
    arc_fused_path = tmp_path / "pip_arc_fused.gcode"
    arc_fused_path.write_text(
        _make_dual_square_gcode(
            centerline_gap_mm=0.80,
            arc_radial_gap_mm=0.30,
            include_arcs=True,
            with_features=True,
        ),
        encoding="utf-8",
    )
    rep_arc_fused = run_gcode_pip_qa(arc_fused_path, is_pip=True, line_width_mm=0.42)
    assert rep_arc_fused.ok is False
    assert rep_arc_fused.status == "fail"
    assert any(f.code == "PIP_LAYER_FUSION" for f in rep_arc_fused.findings)


def test_cross_layer_fusion_object_markers_and_ignored_features() -> None:
    """Detects cross-layer merge at Z=0.4, object-labeled fusion, and ignores brim/flush."""
    # 1. Cross-layer fusion: Layer Z=0.2 has 2 islands separated by 0.28 mm; Z=0.4 bridges them!
    cross_lines = [
        "G90",
        "M83",
        "; FLUSH_START",
        "G0 Z0.200",
        "G0 X0.0 Y0.0",
        "G1 X5.0 Y0.0 E1.0",
        "G0 X5.0 Y0.1",
        "G1 X0.0 Y0.1 E1.0",
        "; FLUSH_END",
        "; FEATURE: Brim",
        "G0 X5.0 Y5.0",
        "G1 X35.0 Y5.0 E2.0",
        "; FEATURE: Outer wall",
        *_rect_loop_gcode(10.0, 10.0, 20.0, 20.0),
        *_rect_loop_gcode(20.70, 10.0, 30.70, 20.0),
        "G0 Z0.400",
        # Single continuous outer wall spanning both previous islands (fused across the 0.28 mm gap)
        *_rect_loop_gcode(10.0, 10.0, 30.70, 20.0),
    ]
    rep_cross = analyze_gcode_lines(cross_lines, is_pip=True, line_width_mm=0.42)
    assert rep_cross.ok is False
    assert rep_cross.status == "fail"
    assert rep_cross.fused_layers == [0.4]
    assert rep_cross.layer_summaries[0].fused is False
    assert rep_cross.layer_summaries[0].min_gap_mm == pytest.approx(0.28, abs=0.02)
    assert rep_cross.layer_summaries[1].fused is True
    assert any(f.code == "PIP_LAYER_FUSION" and "Z=0.40" in f.message for f in rep_cross.findings)

    # 2. Object-labeled G-code (M624 / M625) with exact 0.00 mm touch (0.42 mm centerline spacing)
    obj_lines = _make_dual_square_gcode(
        centerline_gap_mm=0.42,
        z_heights=(0.2,),
        include_arcs=False,
        with_objects=True,
    ).splitlines()
    rep_obj = analyze_gcode_lines(obj_lines, is_pip=True, line_width_mm=0.42)
    assert rep_obj.ok is False
    assert rep_obj.status == "fail"
    assert any(f.code == "PIP_LAYER_FUSION" for f in rep_obj.findings)


def test_gcode_3mf_archive_and_security_guards(tmp_path: Path) -> None:
    """Reads Metadata/plate_1.gcode from .gcode.3mf and blocks ZIP-slip & oversized streams."""
    # 1. Valid .gcode.3mf with tight PIP gap -> WARN
    clean_3mf = tmp_path / "hinge.gcode.3mf"
    gcode_body = _make_dual_square_gcode(
        centerline_gap_mm=0.52, z_heights=(0.2,), include_arcs=True
    )
    with zipfile.ZipFile(clean_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Metadata/plate_1.gcode", gcode_body)

    rep_3mf = run_gcode_pip_qa(clean_3mf, is_pip=True, line_width_mm=0.42, min_safe_gap_mm=0.15)
    assert rep_3mf.ok is True
    assert rep_3mf.status == "warn"
    assert rep_3mf.gcode_entry == "Metadata/plate_1.gcode"
    assert rep_3mf.min_observed_gap_mm == pytest.approx(0.10, abs=0.03)
    assert any(f.code == "PIP_AIR_GAP_TIGHT" for f in rep_3mf.findings)

    # 2. ZIP-slip path traversal archive -> rejected fail-closed
    slip_3mf = tmp_path / "evil_slip.gcode.3mf"
    with zipfile.ZipFile(slip_3mf, "w") as zf:
        zf.writestr("../escape.gcode", "G1 X1 Y1 E1\n")
        zf.writestr("Metadata/plate_1.gcode", gcode_body)

    with pytest.raises(ValueError, match="zip-slip"):
        run_gcode_pip_qa(slip_3mf, is_pip=True)

    # 3. Decompressed size-cap enforcement
    with pytest.raises(ValueError, match="size cap"):
        run_gcode_pip_qa(clean_3mf, is_pip=True, max_bytes=32)


def test_bambu_config_block_vflush_and_nested_m624_masks_do_not_drop_layers(
    tmp_path: Path,
) -> None:
    """Regression (#77): Bambu CONFIG_BLOCK VFLUSH_START & nested multi-bit M624/M625."""
    bambu_lines = [
        "; HEADER_BLOCK_START",
        "; generated by BambuStudio 02.09.02.62",
        "; FLUSH_START",
        "; HEADER_BLOCK_END",
        "; CONFIG_BLOCK_START",
        "; change_filament_gcode = G92 E0\\n; VFLUSH_START\\nG1 E5\\n; VFLUSH_END\\n",
        "; WIPE_START embedded in config line",
        "; CONFIG_BLOCK_END",
        "; EXECUTABLE_BLOCK_START",
        "G90",
        "M83",
        "; LINE_WIDTH: 0.42",
        "G0 Z0.200",
        "; FEATURE: Outer wall",
        # Single-bit object 0 (AQAAAAAAAAA= -> bit 0) with nested multi-bit timelapse mask
        # (AwAAAAAAAAA= -> bits 0+1 = 0x03) and M625 pop that must NOT wipe object 0!
        "M624 AQAAAAAAAAA=",
        "M624 AwAAAAAAAAA=",
        "G0 X10.000 Y10.000",
        "G1 X20.000 Y10.000 E0.5000",
        "M625",
        "G1 X20.000 Y20.000 E0.5000",
        "G1 X10.000 Y20.000 E0.5000",
        "G1 X10.000 Y10.000 E0.5000",
        "M625",
        # Single-bit object 1 (AgAAAAAAAAA= -> bit 1) placed 0.48 mm center-to-center (0.06 mm gap!)
        "M624 AgAAAAAAAAA=",
        *_rect_loop_gcode(20.48, 10.0, 30.48, 20.0),
        "M625",
    ]
    tight_3mf = tmp_path / "bambu_real_style_tight.gcode.3mf"
    with zipfile.ZipFile(tight_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Metadata/plate_1.gcode", "\n".join(bambu_lines) + "\n")

    rep_tight = run_gcode_pip_qa(tight_3mf, is_pip=True, min_safe_gap_mm=0.15)
    assert rep_tight.ok is True
    assert rep_tight.status == "warn"
    assert rep_tight.layers_checked == 1
    assert rep_tight.multi_island_layers == 1
    assert rep_tight.min_observed_gap_mm == pytest.approx(0.06, abs=0.01)
    assert any(f.code == "PIP_AIR_GAP_TIGHT" for f in rep_tight.findings)

    # Same Bambu CONFIG_BLOCK + nested M624 with fused object 1 (0.38 mm spacing -> overlap!)
    fused_lines = [
        line.replace("20.480", "20.380").replace("30.480", "30.380") for line in bambu_lines
    ]
    rep_fused = analyze_gcode_lines(fused_lines, is_pip=True, min_safe_gap_mm=0.15)
    assert rep_fused.ok is False
    assert rep_fused.status == "fail"
    assert rep_fused.layers_checked == 1
    assert any(f.code == "PIP_LAYER_FUSION" for f in rep_fused.findings)

