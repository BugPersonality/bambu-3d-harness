"""Tests for clean-room Blender 5.x showcase renderer, all 9 invariants, and soft degradation."""

from __future__ import annotations

import json
import py_compile
import stat
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from harness.render.blender_showcase import (
    BLENDER_BIN_ENV,
    ExplodeConfig,
    PartBounds,
    ShowcaseCliOverrides,
    ShowcaseManifest,
    ShowcasePartSpec,
    compose_transform_matrix,
    compose_transform_matrix_np,
    compute_aabb_min_separation_mm,
    compute_auto_explode_offsets,
    compute_camera_framing,
    default_blender_worker_script_path,
    detect_blender_executable,
    project_point_to_ndc,
    render_blender_showcase,
    resolve_showcase_config,
    resolve_showcase_output_dir,
    srgb_hex_to_linear_rgb,
    transform_aabb,
)


def _bolt_washer_lid_parts(tmp_path: Path) -> list[ShowcasePartSpec]:
    """Realistic coaxial stack where bolt shank penetrates inside lid & washer before explosion."""
    return [
        ShowcasePartSpec(
            name="lid",
            mesh_path=str(tmp_path / "lid.stl"),
            color_hex="#F4D03F",
            bbox_min_mm=(-30.0, -30.0, 0.0),
            bbox_max_mm=(30.0, 30.0, 10.0),
        ),
        ShowcasePartSpec(
            name="washer",
            mesh_path=str(tmp_path / "washer.stl"),
            color_hex="#9CA3AF",
            material_preset="metal_brushed",
            bbox_min_mm=(-6.0, -6.0, 10.0),
            bbox_max_mm=(6.0, 6.0, 12.0),
        ),
        ShowcasePartSpec(
            name="bolt",
            mesh_path=str(tmp_path / "bolt.stl"),
            color_hex="#4B5563",
            material_preset="metal_brushed",
            # Shank penetrates Z=5..12 through lid and washer; head at Z=12..22
            bbox_min_mm=(-4.0, -4.0, 5.0),
            bbox_max_mm=(4.0, 4.0, 22.0),
        ),
    ]


# ---------------------------------------------------------------------------
# Invariant 1 & 2: CLI > Manifest Precedence (None Sentinels) & Unified explode.enabled
# ---------------------------------------------------------------------------
def test_cli_over_manifest_precedence_and_unified_explode_flag(tmp_path: Path) -> None:
    manifest = ShowcaseManifest(
        parts=_bolt_washer_lid_parts(tmp_path),
        width=1080,
        height=1920,
        samples=128,
        background_hex="#E5E7EB",
        explode=ExplodeConfig(enabled=True, gap_mm=20.0),
    )

    # Omitted CLI flags (None sentinels) must preserve manifest values verbatim
    cfg_manifest_wins = resolve_showcase_config(
        manifest=manifest,
        cli_overrides=ShowcaseCliOverrides(),
        iter_dir=tmp_path / "v001",
    )
    assert cfg_manifest_wins.width == 1080
    assert cfg_manifest_wins.height == 1920
    assert cfg_manifest_wins.samples == 128
    assert cfg_manifest_wins.explode.enabled is True
    assert cfg_manifest_wins.explode.gap_mm == pytest.approx(20.0)
    assert any(p.explode_offset_mm != (0.0, 0.0, 0.0) for p in cfg_manifest_wins.parts)

    # Explicit CLI overrides (including False!) must override manifest values
    cfg_cli_wins = resolve_showcase_config(
        manifest=manifest,
        cli_overrides=ShowcaseCliOverrides(
            samples=32,
            explode_enabled=False,
            explode_gap_mm=30.0,
        ),
        iter_dir=tmp_path / "v001",
    )
    assert cfg_cli_wins.width == 1080  # untouched by CLI -> still manifest
    assert cfg_cli_wins.samples == 32  # overridden by CLI
    assert cfg_cli_wins.explode.enabled is False  # unified flag disables explosion
    assert all(p.explode_offset_mm == (0.0, 0.0, 0.0) for p in cfg_cli_wins.parts)


# ---------------------------------------------------------------------------
# Invariant 3 & 4: Single Path.resolve() Containment & Structured JSON Part Specs
# ---------------------------------------------------------------------------
def test_single_path_resolve_containment_and_structured_json_specs(tmp_path: Path) -> None:
    iter_dir = tmp_path / "v002"
    out = resolve_showcase_output_dir(iter_dir=iter_dir)
    assert out == (iter_dir / "renders" / "showcase").resolve()

    # Reject attempting to write directly into renders/ (protects Render Pack!)
    with pytest.raises(ValueError, match="Render Pack"):
        resolve_showcase_output_dir(iter_dir=iter_dir, output_dir=iter_dir / "renders")

    # Structured JSON part specs preserve paths containing spaces & colons cleanly
    tricky_path = tmp_path / "dir with spaces" / "part:v2,final.stl"
    part = ShowcasePartSpec(
        name="housing:main",
        mesh_path=str(tricky_path),
        bbox_min_mm=(-10.0, -10.0, 0.0),
        bbox_max_mm=(10.0, 10.0, 10.0),
    )
    cfg = resolve_showcase_config(parts=[part], iter_dir=iter_dir)
    assert cfg.parts[0].mesh_path == str(tricky_path.resolve())
    assert cfg.parts[0].name == "housing:main"
    # Round-trip through JSON strictly preserves every field
    reparsed = json.loads(cfg.model_dump_json())
    assert reparsed["parts"][0]["mesh_path"] == str(tricky_path.resolve())


# ---------------------------------------------------------------------------
# Invariant 5: Coaxial AABB-Clearance Auto-Explode (Bolt + Washer + Lid)
# ---------------------------------------------------------------------------
def test_coaxial_auto_explode_separates_bolt_washer_lid_with_zero_collisions(
    tmp_path: Path,
) -> None:
    parts = [
        PartBounds(
            name=p.name,
            bbox_min_mm=p.bbox_min_mm or (0.0, 0.0, 0.0),
            bbox_max_mm=p.bbox_max_mm or (0.0, 0.0, 0.0),
        )
        for p in _bolt_washer_lid_parts(tmp_path)
    ]
    gap = 15.0
    offsets = compute_auto_explode_offsets(
        parts, ExplodeConfig(enabled=True, mode="auto", axis=(0.0, 0.0, 1.0), gap_mm=gap)
    )

    # Lid is largest volume -> anchored at (0, 0, 0); washer & bolt pushed cleanly along +Z
    assert offsets["lid"] == (0.0, 0.0, 0.0)
    assert offsets["washer"][2] >= gap - 1e-6
    assert offsets["bolt"][2] > offsets["washer"][2]

    # Compute shifted 3D AABBs and verify ZERO intersections & pairwise clearance >= gap_mm!
    shifted: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
    for p in parts:
        ox, oy, oz = offsets[p.name]
        shifted[p.name] = (
            (p.bbox_min_mm[0] + ox, p.bbox_min_mm[1] + oy, p.bbox_min_mm[2] + oz),
            (p.bbox_max_mm[0] + ox, p.bbox_max_mm[1] + oy, p.bbox_max_mm[2] + oz),
        )

    assert compute_aabb_min_separation_mm(*shifted["lid"], *shifted["washer"]) >= gap - 1e-6
    assert compute_aabb_min_separation_mm(*shifted["washer"], *shifted["bolt"]) >= gap - 1e-6
    assert compute_aabb_min_separation_mm(*shifted["lid"], *shifted["bolt"]) >= 2.0 * gap - 1e-6
    # Strictly monotonic stacking order along +Z
    assert shifted["lid"][1][2] < shifted["washer"][0][2]
    assert shifted["washer"][1][2] < shifted["bolt"][0][2]

    # Side-by-side twin bolts over the same wide lid explode symmetrically at identical height!
    twin_parts = [
        PartBounds(name="lid", bbox_min_mm=(-40.0, -20.0, 0.0), bbox_max_mm=(40.0, 20.0, 8.0)),
        PartBounds(name="bolt_L", bbox_min_mm=(-25.0, -4.0, 4.0), bbox_max_mm=(-17.0, 4.0, 18.0)),
        PartBounds(name="bolt_R", bbox_min_mm=(17.0, -4.0, 4.0), bbox_max_mm=(25.0, 4.0, 18.0)),
    ]
    twin_off = compute_auto_explode_offsets(
        twin_parts, ExplodeConfig(enabled=True, gap_mm=12.0)
    )
    assert twin_off["bolt_L"][2] == pytest.approx(twin_off["bolt_R"][2], abs=1e-6)
    assert twin_off["bolt_L"][2] == pytest.approx(16.0, abs=1e-6)  # lifts Z_min 4 -> 8+12=20


# ---------------------------------------------------------------------------
# Invariant 6: Pure-Python 4x4 Transform Matrix Composition
# ---------------------------------------------------------------------------
def test_transform_matrix_composition_and_aabb_transform() -> None:
    mat_np = compose_transform_matrix_np(
        translation_mm=(10.0, 20.0, 5.0),
        rotation_deg=(0.0, 0.0, 90.0),
        scale=(2.0, 1.0, 3.0),
        extra_translation_mm=(0.0, 0.0, 15.0),
    )
    mat_list = compose_transform_matrix(
        translation_mm=(10.0, 20.0, 5.0),
        rotation_deg=(0.0, 0.0, 90.0),
        scale=(2.0, 1.0, 3.0),
        extra_translation_mm=(0.0, 0.0, 15.0),
    )
    assert np.allclose(np.asarray(mat_list), mat_np, atol=1e-6)

    # Point (1, 0, 1): scale -> (2, 0, 3), rotZ 90 -> (0, 2, 3), translate -> (10, 22, 23)
    pt = mat_np @ np.array([1.0, 0.0, 1.0, 1.0])
    assert pt[:3] == pytest.approx([10.0, 22.0, 23.0], abs=1e-6)

    wmin, wmax = transform_aabb((0.0, 0.0, 0.0), (1.0, 2.0, 1.0), mat_np)
    # After scale (2,2,3) and +90 deg Z: X in [-2, 0], Y in [0, 2], Z in [0, 3] + T(10, 20, 20)
    assert wmin == pytest.approx((8.0, 20.0, 20.0), abs=1e-6)
    assert wmax == pytest.approx((10.0, 22.0, 23.0), abs=1e-6)


# ---------------------------------------------------------------------------
# Invariant 7: Dual-Axis Camera Framing (Landscape 1920x1080 & Portrait 1080x1920)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("bmin", "bmax", "width", "height", "expected_fit"),
    [
        # Tall tower rendered in portrait 1080x1920 (height-bound)
        ((-15.0, -15.0, 0.0), (15.0, 15.0, 180.0), 1080, 1920, "VERTICAL"),
        # Wide bar rendered in portrait 1080x1920 (width-bound on narrow portrait FOV!)
        ((-110.0, -15.0, 0.0), (110.0, 15.0, 20.0), 1080, 1920, "VERTICAL"),
        # Tall tower rendered in landscape 1920x1080 (height-bound on shorter vertical FOV!)
        ((-15.0, -15.0, 0.0), (15.0, 15.0, 180.0), 1920, 1080, "HORIZONTAL"),
        # Wide assembly rendered in landscape 1920x1080
        ((-110.0, -90.0, 0.0), (110.0, 90.0, 45.0), 1920, 1080, "HORIZONTAL"),
    ],
)
def test_dual_axis_camera_framing_never_clips_any_corner(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    width: int,
    height: int,
    expected_fit: str,
) -> None:
    margin = 1.18
    framing = compute_camera_framing(
        bmin,
        bmax,
        width_px=width,
        height_px=height,
        margin=margin,
    )
    assert framing.sensor_fit == expected_fit
    xs = (bmin[0], bmax[0])
    ys = (bmin[1], bmax[1])
    zs = (bmin[2], bmax[2])
    max_abs_ndc = 0.0
    for x in xs:
        for y in ys:
            for z in zs:
                nx, ny = project_point_to_ndc((x, y, z), framing)
                assert abs(nx) <= (1.0 / margin) + 1e-4
                assert abs(ny) <= (1.0 / margin) + 1e-4
                max_abs_ndc = max(max_abs_ndc, abs(nx), abs(ny))
    # Tightly framed (not absurdly zoomed out)
    assert max_abs_ndc >= 0.70


# ---------------------------------------------------------------------------
# Invariant 8 & 9: Linear Shadow Catcher + preserve_coords=True + Worker Syntax
# ---------------------------------------------------------------------------
def test_linear_srgb_conversion_preserve_coords_and_worker_compile(tmp_path: Path) -> None:
    # Mid-grey #808080 in sRGB (~0.502) linearizes to ~0.2159 (NOT 0.502!)
    lin = srgb_hex_to_linear_rgb("#808080")
    assert lin == pytest.approx((0.215861, 0.215861, 0.215861), abs=1e-4)
    assert srgb_hex_to_linear_rgb("#000000") == (0.0, 0.0, 0.0)
    assert srgb_hex_to_linear_rgb("#FFFFFF") == (1.0, 1.0, 1.0)

    # preserve_coords=True default: floating part at Z in [25, 50] stays at Z in [25, 50]
    floating = ShowcasePartSpec(
        name="floating_bracket",
        mesh_path=str(tmp_path / "bracket.stl"),
        bbox_min_mm=(10.0, -5.0, 25.0),
        bbox_max_mm=(30.0, 15.0, 50.0),
    )
    cfg = resolve_showcase_config(parts=[floating], iter_dir=tmp_path / "v003")
    assert cfg.preserve_coords is True
    assert cfg.parts[0].preserve_coords is True
    assert cfg.parts[0].world_bbox_min_mm == pytest.approx((10.0, -5.0, 25.0))
    assert cfg.shadow_catcher_z_mm == pytest.approx(25.0)
    assert cfg.shadow_catcher_linear_compositing is True
    assert cfg.view_transform == "AgX"

    # Worker script compiles cleanly with zero syntax issues
    worker = default_blender_worker_script_path()
    assert worker.is_file()
    py_compile.compile(str(worker), doraise=True)


# ---------------------------------------------------------------------------
# Soft Degrade (blender_unavailable) & Mocked Subprocess Execution
# ---------------------------------------------------------------------------
def test_blender_unavailable_soft_degrade_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(BLENDER_BIN_ENV, raising=False)
    monkeypatch.setattr("harness.render.blender_showcase.MACOS_BLENDER_APP_BIN", tmp_path / "nope")
    monkeypatch.setattr("harness.render.blender_showcase.shutil.which", lambda _name: None)

    assert detect_blender_executable() is None

    res = render_blender_showcase(
        parts=_bolt_washer_lid_parts(tmp_path),
        iter_dir=tmp_path / "v004",
        cli_overrides=ShowcaseCliOverrides(explode_enabled=True),
    )
    assert res.ok is False
    assert res.status == "blender_unavailable"
    assert res.blender_path is None
    assert Path(res.config_path).is_file()
    assert Path(res.output_dir) == (tmp_path / "v004" / "renders" / "showcase").resolve()
    assert res.rendered_images == []


@pytest.mark.live_blender
def test_blender_renders_small_colored_part_with_opaque_backdrop(tmp_path: Path) -> None:
    """Exercise the compositor sockets and lighting that a mocked subprocess cannot check."""
    blender = detect_blender_executable()
    if blender is None:
        pytest.skip("Set HARNESS_BLENDER_BIN to run the Blender image check")

    import build123d as bd

    from tests.fixtures.desk_clip_cad import build_part

    mesh = tmp_path / "clip.stl"
    bd.export_stl(build_part(), str(mesh))
    result = render_blender_showcase(
        iter_dir=tmp_path,
        blender_bin=blender,
        save_scene=True,
        parts=[ShowcasePartSpec(name="clip", mesh_path=str(mesh), color_hex="#206A88")],
        cli_overrides=ShowcaseCliOverrides(
            device="CPU", width=256, height=192, samples=4, camera_elevation_deg=55.0
        ),
    )
    assert result.ok, (result.message, result.stdout_tail, result.stderr_tail)
    assert result.scene_path is not None and Path(result.scene_path).stat().st_size > 0
    with Image.open(result.rendered_images[0]) as image:
        assert image.size == (256, 192)
        rgba = np.asarray(image.convert("RGBA"), dtype=np.int16)
    assert rgba[:, :, 3].min() == 255
    # A blown-out clip or empty frame has almost no strongly blue pixels.
    assert (rgba[:, :, 2] - rgba[:, :, 0] > 45).mean() > 0.05
    # A missing shadow leaves the neutral backdrop uniformly lit.
    neutral = np.ptp(rgba[:, :, :3], axis=2) < 20
    darker = rgba[:, :, 1] < rgba[0, 0, 1] - 12
    assert (neutral & darker).mean() > 0.02


@pytest.mark.parametrize("filename", ["showcase.blend", "showcase.png", "showcase_config.json"])
def test_blender_preserves_existing_scene_files(tmp_path: Path, filename: str) -> None:
    existing = tmp_path / filename
    existing.write_bytes(b"edited")
    with pytest.raises(FileExistsError, match="new output directory"):
        render_blender_showcase(
            parts=_bolt_washer_lid_parts(tmp_path), output_dir=tmp_path, save_scene=True
        )
    assert existing.read_bytes() == b"edited"


def test_blender_showcase_mocked_subprocess_success_and_failure(tmp_path: Path) -> None:
    fake_blender = tmp_path / "fake_blender"
    fake_blender.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_blender.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)

    captured_cmds: list[list[str]] = []

    def fake_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        cfg_idx = cmd.index("--config") + 1
        cfg_data = json.loads(Path(cmd[cfg_idx]).read_text(encoding="utf-8"))
        out_png = Path(cfg_data["output_image_path"])
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNGDATA")
        return subprocess.CompletedProcess(cmd, 0, stdout="Cycles finished", stderr="")

    res = render_blender_showcase(
        parts=_bolt_washer_lid_parts(tmp_path),
        iter_dir=tmp_path / "v005",
        cli_overrides=ShowcaseCliOverrides(
            width=1080,
            height=1920,
            explode_enabled=True,
            output_filename="exploded_portrait.png",
        ),
        blender_bin=fake_blender,
        subprocess_runner=fake_runner,
    )
    assert res.ok is True
    assert res.status == "rendered"
    assert res.returncode == 0
    assert len(res.rendered_images) == 1
    assert Path(res.rendered_images[0]).name == "exploded_portrait.png"
    assert Path(res.rendered_images[0]).is_file()

    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "--background" in cmd
    assert "--factory-startup" in cmd
    assert "--python-exit-code" in cmd
    assert "--config" in cmd

    # Non-zero exit code reports structured render_failed without raising
    def failing_runner(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Cycles GPU error")

    res_fail = render_blender_showcase(
        parts=_bolt_washer_lid_parts(tmp_path),
        iter_dir=tmp_path / "v006",
        blender_bin=fake_blender,
        subprocess_runner=failing_runner,
    )
    assert res_fail.ok is False
    assert res_fail.status == "render_failed"
    assert res_fail.returncode == 1
    assert "Cycles GPU error" in res_fail.stderr_tail

    # Verify worker CLI parser handles Blender's `--` argument separator
    from scripts.blender_showcase_worker import parse_worker_args

    ns = parse_worker_args(
        ["--background", "--python", "worker.py", "--", "--config", "/tmp/cfg.json"]
    )
    assert ns.config == "/tmp/cfg.json"
