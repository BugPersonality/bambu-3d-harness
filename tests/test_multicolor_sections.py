"""Tests for multi-color AMS cross-sections on Sheet 3 and Sheet 5."""

from __future__ import annotations

from pathlib import Path

import build123d as bd
import numpy as np
import trimesh
from PIL import Image

from harness.cad_lib.export import export_iteration_artifacts
from harness.config import IterationFiles
from harness.mesh.export import export_mesh_iteration_artifacts
from harness.mesh.threemf import ThreeMFObjectSpec, ThreeMFPartSpec
from harness.project import create_project, next_iteration
from harness.render.render_pack import (
    SHEET5_TARGETED_SLICES,
    generate_render_pack,
)


def _count_rgb_matches(
    img_rgb: np.ndarray,
    target_rgb: tuple[int, int, int],
    *,
    tol: int = 18,
) -> int:
    diff = np.abs(img_rgb.astype(np.int16) - np.array(target_rgb, dtype=np.int16))
    return int(np.sum(np.all(diff <= tol, axis=2)))


def _load_rgb_array(path: Path) -> np.ndarray:
    assert path.is_file(), f"Expected sheet PNG not found: {path}"
    with Image.open(path) as im:
        assert im.format == "PNG"
        assert im.size == (1600, 1000)
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def test_multicolor_3mf_sheet3_and_sheet5_preserve_distinct_rgb_fills(tmp_path: Path) -> None:
    """2-color multi-body .3mf renders distinct RGB fills & legend on Sheet 3 and Sheet 5."""
    proj_dir = create_project(
        slug="multicolor-sections",
        goal="Verify distinct RGB cross-section fills on Sheet 3 and Sheet 5",
        repo_root=tmp_path,
        date_str="2026-12-10",
    )
    iter_dir = next_iteration(proj_dir, summary="2-color assembly v001", repo_root=tmp_path)

    # Two watertight touching blocks side-by-side in X: left RED (#E63946), right BLUE (#2563EB)
    left_box = trimesh.creation.box(extents=(20.0, 20.0, 16.0))
    left_box.apply_translation((-10.0, 0.0, 8.0))
    right_box = trimesh.creation.box(extents=(20.0, 20.0, 16.0))
    right_box.apply_translation((10.0, 0.0, 8.0))

    obj_spec = ThreeMFObjectSpec(
        name="two_tone_block",
        parts=[
            ThreeMFPartSpec(
                name="body_red",
                mesh=left_box,
                extruder=1,
                color_hex="#E63946",
                material_id="pla_basic",
            ),
            ThreeMFPartSpec(
                name="body_blue",
                mesh=right_box,
                extruder=2,
                color_hex="#2563EB",
                material_id="pla_basic",
            ),
        ],
    )
    export_mesh_iteration_artifacts(
        [obj_spec],
        iter_dir,
        material="pla_basic",
        center_xy=True,
        seat_on_bed=True,
    )

    manifest = generate_render_pack(
        proj_dir,
        "v001",
        repo_root=tmp_path,
        backend="python",
        extra_slices=[
            {"axis": "y", "pos_mm": 0.0, "label": "seam_xz"},
            {"axis": "z", "pos_mm": 8.0, "label": "mid_xy"},
        ],
    )
    sheet_names = [s.name for s in manifest.sheets]
    assert IterationFiles.SHEET3_SECTIONS in sheet_names
    assert SHEET5_TARGETED_SLICES in sheet_names

    renders_dir = iter_dir / IterationFiles.RENDERS_DIR
    s3_arr = _load_rgb_array(renders_dir / IterationFiles.SHEET3_SECTIONS)
    s5_arr = _load_rgb_array(renders_dir / SHEET5_TARGETED_SLICES)

    red_rgb = (230, 57, 70)
    blue_rgb = (37, 99, 235)
    # Exclude top header bar (y < 80) when counting cross-section fills
    s3_body = s3_arr[80:, :, :]
    s5_body = s5_arr[80:, :, :]

    assert _count_rgb_matches(s3_body, red_rgb) > 5_000
    assert _count_rgb_matches(s3_body, blue_rgb) > 5_000
    assert _count_rgb_matches(s5_body, red_rgb) > 5_000
    assert _count_rgb_matches(s5_body, blue_rgb) > 5_000

    # Verify incremental slices_only=True fast path also preserves multi-color Sheet 5 fills
    manifest_inc = generate_render_pack(
        proj_dir,
        "v001",
        repo_root=tmp_path,
        backend="python",
        extra_slices=[{"axis": "z", "pos_mm": 4.0, "label": "low_xy"}],
        slices_only=True,
    )
    assert any(s.name == SHEET5_TARGETED_SLICES for s in manifest_inc.sheets)
    s5_inc_body = _load_rgb_array(renders_dir / SHEET5_TARGETED_SLICES)[80:, :, :]
    assert _count_rgb_matches(s5_inc_body, red_rgb) > 5_000
    assert _count_rgb_matches(s5_inc_body, blue_rgb) > 5_000


def test_build123d_part_colors_hex_and_single_material_preserved(tmp_path: Path) -> None:
    """Track A part_colors_hex renders multi-color sections; single-material keeps teal style."""
    proj_dir = create_project(
        slug="cad-multicolor",
        goal="Verify build123d part_colors_hex multi-color sections and single-color fallback",
        repo_root=tmp_path,
        date_str="2026-12-10",
    )

    # v001: 2-color Track A assembly via part_colors_hex
    iter1 = next_iteration(proj_dir, summary="2-color CAD v001", repo_root=tmp_path)
    p_green = bd.Pos(-10, 0, 0) * bd.Box(
        20, 20, 14, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    p_green.label = "green_half"
    p_yellow = bd.Pos(10, 0, 0) * bd.Box(
        20, 20, 14, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN)
    )
    p_yellow.label = "yellow_half"
    export_iteration_artifacts(
        [p_green, p_yellow],
        iter1,
        material="pla_basic",
        part_slots=[1, 2],
        part_colors_hex=["#22C55E", "#FACC15"],
    )
    generate_render_pack(
        proj_dir,
        "v001",
        repo_root=tmp_path,
        backend="python",
        extra_slices=[{"axis": "z", "pos_mm": 7.0, "label": "mid_cut"}],
    )
    r1 = iter1 / IterationFiles.RENDERS_DIR
    s3_multi = _load_rgb_array(r1 / IterationFiles.SHEET3_SECTIONS)[80:, :, :]
    s5_multi = _load_rgb_array(r1 / SHEET5_TARGETED_SLICES)[80:, :, :]

    green_rgb = (34, 197, 94)
    yellow_rgb = (250, 204, 21)
    assert _count_rgb_matches(s3_multi, green_rgb) > 5_000
    assert _count_rgb_matches(s3_multi, yellow_rgb) > 5_000
    assert _count_rgb_matches(s5_multi, green_rgb) > 5_000
    assert _count_rgb_matches(s5_multi, yellow_rgb) > 5_000

    # v002: single-material part preserves classic teal (36, 98, 122) section styling cleanly
    iter2 = next_iteration(proj_dir, summary="Single-color CAD v002", repo_root=tmp_path)
    mono = bd.Box(30, 20, 14, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    export_iteration_artifacts(mono, iter2, material="pla_basic")
    generate_render_pack(
        proj_dir,
        "v002",
        repo_root=tmp_path,
        backend="python",
        extra_slices=[{"axis": "z", "pos_mm": 7.0, "label": "mono_cut"}],
    )
    r2 = iter2 / IterationFiles.RENDERS_DIR
    s3_mono = _load_rgb_array(r2 / IterationFiles.SHEET3_SECTIONS)[80:, :, :]
    assert _count_rgb_matches(s3_mono, (36, 98, 122), tol=6) > 5_000


def test_single_shell_painted_zband_glb_renders_multicolor_sections(tmp_path: Path) -> None:
    """Single watertight mesh with per-face Z-band RGB colors renders both colors on Sheet 3/5."""
    proj_dir = create_project(
        slug="painted-zband",
        goal="Verify single-shell per-face painted Z-band cross-sections",
        repo_root=tmp_path,
        date_str="2026-12-10",
    )
    iter_dir = next_iteration(proj_dir, summary="Painted Z-band cube v001", repo_root=tmp_path)

    cube = trimesh.creation.box(extents=(24.0, 24.0, 20.0)).subdivide().subdivide()
    cube.apply_translation((0.0, 0.0, 10.0))
    from harness.mesh.threemf import ZColorBand

    export_mesh_iteration_artifacts(
        cube,
        iter_dir,
        material="pla_basic",
        z_color_swaps=[
            ZColorBand(z_min_mm=0.0, z_max_mm=10.0, slot=1, color_hex="#F97316"),
            ZColorBand(z_min_mm=10.0, z_max_mm=20.0, slot=2, color_hex="#A855F7"),
        ],
    )
    # Remove .3mf and .stl so render_pack loads preview.glb (single-shell vertex-colored Z-bands)
    (iter_dir / IterationFiles.MODEL_3MF).unlink()
    (iter_dir / IterationFiles.MODEL_STL).unlink()

    generate_render_pack(
        proj_dir,
        "v001",
        repo_root=tmp_path,
        backend="python",
        extra_slices=[{"axis": "x", "pos_mm": 0.0, "label": "zband_yz"}],
    )
    renders_dir = iter_dir / IterationFiles.RENDERS_DIR
    s3_body = _load_rgb_array(renders_dir / IterationFiles.SHEET3_SECTIONS)[80:, :, :]
    s5_body = _load_rgb_array(renders_dir / SHEET5_TARGETED_SLICES)[80:, :, :]

    orange_rgb = (249, 115, 22)
    purple_rgb = (168, 85, 247)
    assert _count_rgb_matches(s3_body, orange_rgb, tol=36) > 3_000
    assert _count_rgb_matches(s3_body, purple_rgb, tol=36) > 3_000
    assert _count_rgb_matches(s5_body, orange_rgb, tol=36) > 3_000
    assert _count_rgb_matches(s5_body, purple_rgb, tol=36) > 3_000

