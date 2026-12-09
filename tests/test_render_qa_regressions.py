"""Wave 2 regression tests for geometry_checks, render_pack decomposition, and instruction_qa."""

from __future__ import annotations

import inspect
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import trimesh
from pydantic import ValidationError

from harness.cad_lib.profiles import default_calibration_profile
from harness.config import resolve_repo_root
from harness.mesh.slicing import build_manifold_with_repair
from harness.render.panels import (
    render_bed_footprint_panel,
    render_footprint_map,
    render_qa_metrics_panel,
    render_scale_and_specs_panel,
)
from harness.render.playwright_backend import (
    CAPTURE_SCRIPT_REL_PATH,
    STUDIO_FRONT_RIGHT_AZIMUTH_DEG,
)
from harness.render.rasterizer import rasterize_mesh_view
from harness.validators.geometry_checks import (
    analyze_envelope_and_cutter,
    analyze_overhangs,
    analyze_stability,
    analyze_z_slices,
    resolve_wall_thresholds_mm,
)
from harness.validators.geometry_qa import (
    render_footprint_map as qa_render_footprint_map,
)
from harness.validators.instruction_qa import (
    HooksFileSchema,
    PluginManifestSchema,
    PluginMcpConfigSchema,
    _contains_token_number,
    _validate_calibration_consistency,
)

REPO_ROOT = resolve_repo_root()


def _make_seated_box(dx: float, dy: float, dz: float, z0: float = 0.0) -> trimesh.Trimesh:
    mesh: trimesh.Trimesh = trimesh.creation.box(extents=(dx, dy, dz))
    mesh.apply_translation([0.0, 0.0, z0 + dz / 2.0])
    return mesh


def test_geometry_checks_honors_custom_calibration_profile_in_memory() -> None:
    """Pure in-memory geometry_checks honors custom CalibrationProfile dimensions & nozzle."""
    base = default_calibration_profile()
    compact = base.model_copy(
        update={
            "printer_model": "Custom Mini 120",
            "nozzle_diameter_mm": 0.6,
            "build_volume_mm": (120.0, 120.0, 120.0),
            "safe_ams_envelope_mm": (100.0, 100.0, 100.0),
            "cutter_exclusion_zone_mm": (30.0, 40.0),
        }
    )

    # 1. Exceeds custom 120 mm build volume (would pass default 256 mm P2S!)
    box_150 = _make_seated_box(150.0, 40.0, 20.0)
    env_150 = analyze_envelope_and_cutter(box_150, profile=compact, ams_mode=True)
    assert env_150.exceeds_build_volume is True
    assert any(f.code == "EXCEEDS_BUILD_VOLUME" for f in env_150.findings)
    assert "Custom Mini 120" in env_150.findings[0].message

    # 2. Fits 120 mm build volume, exceeds 100 mm safe AMS envelope, hits custom 30x40 cutter zone
    # Centered on 120x120 plate -> [5..115, 5..115] overlaps [0..30, 0..40]
    box_110 = _make_seated_box(110.0, 110.0, 20.0)
    env_110 = analyze_envelope_and_cutter(box_110, profile=compact, ams_mode=True)
    assert env_110.exceeds_build_volume is False
    assert env_110.exceeds_safe_ams_envelope is True
    assert env_110.intersects_cutter_zone is True
    codes = {f.code for f in env_110.findings}
    assert {"EXCEEDS_SAFE_AMS_ENVELOPE", "CUTTER_EXCLUSION_ZONE"} <= codes

    # 3. Custom 0.6 mm nozzle scales hard-fail wall floor from 0.45 mm -> 0.675 mm
    hard_06, warn_06 = resolve_wall_thresholds_mm(compact)
    assert hard_06 == pytest.approx(0.675, abs=1e-3)
    assert warn_06 == pytest.approx(1.26, abs=1e-3)

    thin_rib = _make_seated_box(0.55, 16.0, 8.0)
    mesh_rep, manifold, _, is_manifold, _ = build_manifold_with_repair(thin_rib)
    assert is_manifold and manifold is not None

    # On 0.4 mm nozzle, 0.55 mm wall is WARN (between 0.45 and 0.84)
    res_04 = analyze_z_slices(
        mesh_rep,
        manifold,
        z_min_mm=0.0,
        z_max_mm=8.0,
        material="pla_basic",
        profile=base,
    )
    assert res_04.walls.hard_fail_count == 0
    assert res_04.walls.warn_count > 0

    # On 0.6 mm nozzle, 0.55 mm wall is HARD FAIL (< 0.675 mm)
    res_06 = analyze_z_slices(
        mesh_rep,
        manifold,
        z_min_mm=0.0,
        z_max_mm=8.0,
        material="pla_basic",
        profile=compact,
    )
    assert res_06.walls.hard_fail_count > 0
    assert any(f.code == "THIN_WALL_HARD_FAIL" and "0.6 mm" in f.message for f in res_06.findings)


def test_geometry_checks_overhang_and_stability_in_memory() -> None:
    """Pure in-memory overhang & stability checks respect custom profile and floating parts."""
    base = default_calibration_profile()

    # Floating box at Z=10..20 mm: zero bed contact, unstable CoM, 90-deg bottom overhang
    floating = _make_seated_box(20.0, 20.0, 10.0, z0=10.0)
    mesh_rep, manifold, _, is_manifold, _ = build_manifold_with_repair(floating)
    assert is_manifold and manifold is not None

    oh = analyze_overhangs(mesh_rep, 10.0, material="pla_basic", profile=base)
    assert oh.summary.max_overhang_angle_deg == pytest.approx(90.0, abs=0.5)
    assert any(f.code == "OVERHANG_HIGH_RISK" for f in oh.findings)

    stab = analyze_stability(mesh_rep, manifold, z_min_mm=10.0, height_mm=10.0)
    assert stab.summary.bed_contact_area_mm2 == pytest.approx(0.0)
    assert stab.summary.com_inside_support_hull is False
    assert any(f.code == "COM_OUTSIDE_SUPPORT_HULL" for f in stab.findings)


def test_scoped_calibration_regexes_reject_false_positives_and_catch_drift(tmp_path: Path) -> None:
    """SSOT + non-contradiction checks enforce guardrails and reject stale prose caches."""
    assert _contains_token_number("Use SHA-256 hashes", 256.0) is False
    assert _contains_token_number("Build volume > 256 × 256 × 256 mm", 256.0) is True

    # Copy calibration file into isolated temp workshop
    workshop = tmp_path / "workshop"
    workshop.mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "workshop" / "printer-calibration.json",
        workshop / "printer-calibration.json",
    )

    # 1. Clean SSOT prose without duplicated numbers passes, even with °C near overhang text
    clean_agents = "\n".join(
        [
            "SSOT: workshop/printer-calibration.json (xy_hole_compensation_mm = 0.0).",
            "Block AMS drying > 48 °C while PLA is loaded.",
            "Human-only tools: app_start_print, app_start_ams_drying.",
        ]
    )
    clean_dfam = "\n".join(
        [
            "Read workshop/printer-calibration.json; keep xy_hole_compensation_mm = 0.0.",
            "Use Gyroid infill. Block drying > 48 °C with PLA inside.",
            "PETG-CF has stricter overhang caps and > 48 °C drying interlock.",
        ]
    )
    clean_organic = "FORBIDDEN IN EU: never use Hunyuan3D."
    ok_errors: list[str] = []
    _validate_calibration_consistency(
        tmp_path,
        clean_agents,
        {"dfam-bambu-p2s": clean_dfam, "organic-and-hybrid-3d": clean_organic},
        ok_errors,
    )
    assert ok_errors == [], ok_errors

    # 2. Missing single-owner safety guardrails & Hunyuan3D ban are rejected
    trapped_agents = "Use SHA-256 hashes for all artifacts.\n"
    trapped_organic = "Hunyuan3D model notes.\n"
    guard_errors: list[str] = []
    _validate_calibration_consistency(
        tmp_path,
        trapped_agents,
        {"organic-and-hybrid-3d": trapped_organic},
        guard_errors,
    )
    assert any("printer-calibration.json" in e for e in guard_errors), guard_errors
    assert any("48 °C" in e for e in guard_errors), guard_errors
    assert any("xy_hole_compensation_mm = 0.0" in e for e in guard_errors), guard_errors
    assert any("app_start_print" in e for e in guard_errors), guard_errors
    assert any("forbid Hunyuan3D" in e for e in guard_errors), guard_errors

    # 3. Stale/contradictory cached calibration numbers in prose are caught dynamically
    cal_path = workshop / "printer-calibration.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
    cal_data["build_volume_mm"] = [240.0, 240.0, 240.0]
    cal_data["safe_ams_envelope_mm"] = [230.0, 230.0, 235.0]
    cal_data["cutter_exclusion_zone_mm"] = [20.0, 30.0]
    cal_data["elefant_foot_compensation_mm"] = 0.22
    cal_data["ams_flush_warn_ratio"] = 0.30
    cal_data["materials"]["pla_basic"]["clearances"]["snug_mm"] = 0.24
    cal_data["materials"]["pla_basic"]["min_wall_target_mm"] = 1.4
    cal_data["materials"]["pla_basic"]["overhang_safe_deg"] = 42.0
    cal_data["materials"]["petg_cf"]["min_wall_target_mm"] = 1.8
    cal_data["materials"]["petg_cf"]["overhang_safe_deg"] = 38.0
    cal_path.write_text(json.dumps(cal_data, indent=2), encoding="utf-8")

    stale_cached_dfam = "\n".join(
        [
            "Read workshop/printer-calibration.json; xy_hole_compensation_mm = 0.0.",
            "Block drying > 48 °C. Use Gyroid infill.",
            "Build volume: 256 × 256 × 256 mm. Safe AMS envelope: 245 × 245 × 250 mm.",
            "Cutter keep-out: 18 × 28 mm. elefant_foot_compensation_mm = 0.15 mm.",
            "Clearances: PLA 0.12 / 0.18 / 0.28 mm. AMS flush > 25%.",
            "Walls: PLA target >= 1.2 mm; PETG-CF target >= 1.6 mm.",
            "Overhangs: PLA <= 45°; PETG-CF <= 40°.",
        ]
    )
    drift_errors: list[str] = []
    _validate_calibration_consistency(
        tmp_path,
        clean_agents,
        {"dfam-bambu-p2s": stale_cached_dfam},
        drift_errors,
    )
    assert any("build volume" in e and "240 × 240 × 240 mm" in e for e in drift_errors), (
        drift_errors
    )
    assert any("safe AMS envelope" in e and "230 × 230 × 235 mm" in e for e in drift_errors), (
        drift_errors
    )
    assert any("cutter exclusion zone" in e and "20 × 30 mm" in e for e in drift_errors), (
        drift_errors
    )
    assert any("elephant-foot compensation" in e and "0.22 mm" in e for e in drift_errors), (
        drift_errors
    )
    assert any("pla_basic clearance triple" in e and "0.24" in e for e in drift_errors), (
        drift_errors
    )
    assert any("AMS flush ratio" in e and "30%" in e for e in drift_errors), drift_errors
    assert any("pla_basic wall target" in e and "1.4 mm" in e for e in drift_errors), drift_errors
    assert any("petg_cf wall target" in e and "1.8 mm" in e for e in drift_errors), drift_errors
    assert any("pla_basic overhang angle" in e and "42°" in e for e in drift_errors), drift_errors
    assert any("petg_cf overhang angle" in e and "38°" in e for e in drift_errors), drift_errors


def test_pydantic_plugin_and_hooks_schemas_validate_strictly() -> None:
    """Pydantic schemas enforce exact plugin.json, hooks.json, and mcp_config.json contracts."""
    valid_manifest = {
        "name": "3d-harness",
        "displayName": "3D Harness",
        "description": "Test",
        "logo": "assets/logo.svg",
        "suggestedPrompts": ["Prompt 1"],
    }
    parsed = PluginManifestSchema.model_validate(valid_manifest)
    assert parsed.disabled is False

    # Disallowed extra key
    with pytest.raises(ValidationError):
        PluginManifestSchema.model_validate({**valid_manifest, "unknownKey": True})

    # Disabled plugin forbidden
    with pytest.raises(ValidationError):
        PluginManifestSchema.model_validate({**valid_manifest, "disabled": True})

    # Path traversal in logo forbidden
    with pytest.raises(ValidationError):
        PluginManifestSchema.model_validate({**valid_manifest, "logo": "../outside.svg"})

    # Invalid regex matcher in hooks.json forbidden
    with pytest.raises(ValidationError, match="invalid regex matcher"):
        HooksFileSchema.model_validate(
            {
                "guard": {
                    "PreToolUse": [
                        {
                            "matcher": "[unclosed",
                            "hooks": [{"type": "command", "command": "python guard.py"}],
                        }
                    ]
                }
            }
        )

    # Disallowed 'variables' & bad ${HOME} placeholder in mcp_config.json forbidden
    with pytest.raises(ValidationError, match="variables"):
        PluginMcpConfigSchema.model_validate(
            {"mcpServers": {"harness": {"command": "uv", "variables": {"FOO": "bar"}}}}
        )
    with pytest.raises(ValidationError, match="unexpanded placeholders"):
        PluginMcpConfigSchema.model_validate(
            {"mcpServers": {"harness": {"command": "${HOME}/bin/uv"}}}
        )
    ok_mcp = PluginMcpConfigSchema.model_validate(
        {"mcpServers": {"harness": {"command": "${PLUGIN_ROOT}/run.sh"}}}
    )
    assert "harness" in ok_mcp.mcpServers


def test_render_pack_refactor_invariants_and_mjs_syntax() -> None:
    """Verify dead clip_axis removed, azimuth aligned, compat re-export, panels, & .mjs syntax."""
    # 1. Dead clip_axis parameters dropped from rasterize_mesh_view
    sig = inspect.signature(rasterize_mesh_view)
    assert "clip_axis" not in sig.parameters
    assert "clip_value" not in sig.parameters
    assert "clip_keep_greater" not in sig.parameters

    # 2. Azimuth aligned with Studio computePresetCameraPose (-45 deg Front-Right ISO)
    assert abs(STUDIO_FRONT_RIGHT_AZIMUTH_DEG - (-45.0)) < 1e-6

    # 3. Backwards-compatible re-export identity for render_footprint_map
    assert qa_render_footprint_map is render_footprint_map

    # 4. Panel renderers accept custom CalibrationProfile cleanly
    custom_cal = default_calibration_profile().model_copy(
        update={
            "build_volume_mm": (180.0, 180.0, 180.0),
            "safe_ams_envelope_mm": (170.0, 170.0, 175.0),
            "cutter_exclusion_zone_mm": (15.0, 20.0),
        }
    )
    box = _make_seated_box(30.0, 20.0, 12.0)
    mesh_rep, manifold, _, _, _ = build_manifold_with_repair(box)
    foot_img = render_bed_footprint_panel(
        mesh_rep, manifold, None, profile=custom_cal, width=400, height=300
    )
    specs_img = render_scale_and_specs_panel(
        mesh_rep,
        scale_px_per_mm=4.0,
        material="pla_basic",
        profile=custom_cal,
        width=400,
        height=300,
    )
    qa_img = render_qa_metrics_panel(
        mesh_rep, None, material="pla_basic", profile=custom_cal, width=400, height=300
    )
    for panel in (foot_img, specs_img, qa_img):
        assert panel.size == (400, 300)
        assert float(np.asarray(panel, dtype=np.float32).std()) > 5.0

    # 5. Standalone Playwright capture ESM script exists and passes node --check
    script_path = REPO_ROOT / "studio" / CAPTURE_SCRIPT_REL_PATH
    assert script_path.is_file(), f"Missing standalone capture script: {script_path}"
    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run(
            [node_bin, "--check", str(script_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed: {proc.stderr}"
