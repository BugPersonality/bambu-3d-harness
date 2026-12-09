"""Direct unit tests for render/{rasterizer,panels,playwright_backend,render_pack}.py."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from harness.cad_lib.profiles import default_calibration_profile
from harness.contracts import (
    GeometryQAReport,
    OverhangSummary,
    QAFinding,
    Severity,
    StabilitySummary,
    WallThicknessSummary,
)
from harness.mesh.slicing import build_manifold_safe
from harness.render import panels, playwright_backend, rasterizer
from harness.render.render_pack import generate_render_pack_for_iteration_dir


def _seated_box(dx: float, dy: float, dz: float, z0: float = 0.0) -> trimesh.Trimesh:
    m: trimesh.Trimesh = trimesh.creation.box(extents=(dx, dy, dz))
    m.apply_translation([0.0, 0.0, z0 + dz / 2.0])
    return m


def test_rasterizer_camera_basis_materials_empty_and_guards() -> None:
    """Verify pole gimbal basis, material colors, empty/backface handling, and input guards."""
    # Top and bottom orthographic poles (|dot(cam_dir, world_up)| > 0.999)
    for el in (90.0, -90.0, 35.264):
        r, u, c = rasterizer.compute_camera_basis(-45.0, el)
        assert np.linalg.norm(r) == pytest.approx(1.0)
        assert np.linalg.norm(u) == pytest.approx(1.0)
        assert np.linalg.norm(c) == pytest.approx(1.0)
        assert abs(float(np.dot(r, u))) < 1e-9
        assert abs(float(np.dot(r, c))) < 1e-9

    assert not np.allclose(
        rasterizer.material_base_rgb("pla_basic"), rasterizer.material_base_rgb("petg_cf")
    )
    assert not np.allclose(
        rasterizer.material_base_rgb("tpu"), rasterizer.material_base_rgb("pla_basic")
    )

    r, u, c = rasterizer.compute_camera_basis(-45.0, 35.0)
    # Empty mesh returns clean background image with finite scale
    empty_res = rasterizer.rasterize_mesh_view(
        np.empty((0, 3)),
        np.empty((0, 3), dtype=np.int64),
        width=120,
        height=80,
        right=r,
        up=u,
        cam_dir=c,
    )
    assert empty_res.image.size == (120, 80)
    assert empty_res.scale_px_per_mm == 1.0

    # All-backface-culled single triangle (normal points away from top camera +Z)
    verts_bf = np.array([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [10.0, 0.0, 0.0]])
    tris_bf = np.array([[0, 1, 2]], dtype=np.int64)
    bf_res = rasterizer.rasterize_mesh_view(
        verts_bf,
        tris_bf,
        width=100,
        height=100,
        right=np.array([1.0, 0.0, 0.0]),
        up=np.array([0.0, 1.0, 0.0]),
        cam_dir=np.array([0.0, 0.0, 1.0]),
    )
    assert bf_res.image.size == (100, 100)
    assert np.all(
        np.asarray(bf_res.image, dtype=np.uint8) == np.array(panels.BG_PANEL, dtype=np.uint8)
    )

    # Fixed scale and overhang shader mode
    box = _seated_box(20.0, 20.0, 10.0)
    oh_res = rasterizer.rasterize_mesh_view(
        box.vertices,
        box.faces,
        width=160,
        height=120,
        right=r,
        up=u,
        cam_dir=c,
        color_mode="overhang",
        fixed_scale_px_per_mm=2.5,
    )
    assert oh_res.scale_px_per_mm == pytest.approx(2.5)
    assert float(np.asarray(oh_res.image, dtype=np.float32).std()) > 5.0

    # Non-finite verts, out-of-bounds indices, and invalid dimensions raise ValueError
    with pytest.raises(ValueError, match="dimensions"):
        rasterizer.rasterize_mesh_view(
            box.vertices, box.faces, width=0, height=100, right=r, up=u, cam_dir=c
        )
    bad_verts = box.vertices.copy()
    bad_verts[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rasterizer.rasterize_mesh_view(
            bad_verts, box.faces, width=100, height=100, right=r, up=u, cam_dir=c
        )
    with pytest.raises(ValueError, match="bounds"):
        rasterizer.rasterize_mesh_view(
            box.vertices,
            np.array([[0, 1, 9999]], dtype=np.int64),
            width=100,
            height=100,
            right=r,
            up=u,
            cam_dir=c,
        )


def test_panels_grid_bounds_sections_specs_and_overhang_threshold_parity(tmp_path: Path) -> None:
    """Verify huge-coord grid scaling, section overlays, QA color parity, and STL volume."""
    # 1. draw_mm_grid handles 1e16 mm coordinates instantly (no infinite loop) and NaN safely
    img = Image.new("RGB", (200, 200), panels.BG_PANEL)
    draw = ImageDraw.Draw(img)
    t0 = time.perf_counter()
    panels.draw_mm_grid(
        draw,
        lambda u, v: (u * 1e-14, v * 1e-14),
        u_min=0.0,
        u_max=1e16,
        v_min=0.0,
        v_max=1e16,
        grid_step=20.0,
        color=panels.GRID_COLOR,
    )
    assert (time.perf_counter() - t0) < 0.25
    # NaN bounds do not crash
    panels.draw_mm_grid(
        draw,
        lambda u, v: (u, v),
        u_min=float("nan"),
        u_max=10.0,
        v_min=0.0,
        v_max=10.0,
        grid_step=5.0,
        color=panels.GRID_COLOR,
    )

    # 2. render_2d_section_panel: empty geom + thin-wall red/amber highlight + huge coords
    sec_empty = panels.render_2d_section_panel(
        Polygon(),
        width=320,
        height=240,
        axis_h_label="X",
        axis_v_label="Y",
        bounds_hint=(0.0, 0.0, 20.0, 20.0),
    )
    assert sec_empty.size == (320, 240)

    thin_strip = Polygon([(0.0, 0.0), (0.35, 0.0), (0.35, 6.0), (0.0, 6.0)])
    sec_thin = panels.render_2d_section_panel(
        thin_strip,
        width=320,
        height=240,
        axis_h_label="X",
        axis_v_label="Y",
        bounds_hint=(0.0, 0.0, 3.0, 6.0),
        highlight_walls=True,
    )
    arr_thin = np.asarray(sec_thin, dtype=np.uint8)
    # Red hard-fail pixels (ACCENT_RED = 239, 68, 68) must appear
    assert np.any(np.all(arr_thin == np.array(panels.ACCENT_RED, dtype=np.uint8), axis=-1))

    # 3. draw_dimension_callouts, draw_axes_triad, and paste_panel thumbnail scaling
    panel_src = Image.new("RGB", (600, 300), (40, 60, 80))
    panels.draw_axes_triad(panel_src, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    panels.draw_dimension_callouts(
        panel_src, (100.0, 60.0, 480.0, 220.0), horiz_label="40.0 mm", vert_label="20.0 mm"
    )
    canvas = Image.new("RGB", (400, 300), panels.BG_CANVAS)
    panels.paste_panel(canvas, panel_src, (10, 10, 390, 290), label="TEST PANEL", sublabel="1:1")
    assert float(np.asarray(canvas, dtype=np.float32).std()) > 5.0

    # 4. render_qa_metrics_panel aligns overhang row color with geometry_checks (>5.0 / >25.0 mm²)
    box = _seated_box(30.0, 20.0, 10.0)
    qa_minor_oh = GeometryQAReport(
        ok=True,
        status="pass",
        material="pla_basic",
        bbox_mm=(30.0, 20.0, 10.0),
        bbox_min_mm=(-15.0, -10.0, 0.0),
        bbox_max_mm=(15.0, 10.0, 10.0),
        z_min_mm=0.0,
        volume_cm3=6.0,
        triangle_count=12,
        is_watertight=True,
        is_manifold=True,
        walls=WallThicknessSummary(min_detected_mm=2.0, target_mm=1.2),
        overhangs=OverhangSummary(
            material="pla_basic",
            max_overhang_angle_deg=60.0,
            warn_area_mm2=10.0,  # <= 25.0 -> EMERALD
            high_risk_area_mm2=1.5,  # <= 5.0 -> EMERALD (was wrongly RED at > 0.5!)
        ),
        stability=StabilitySummary(
            bed_contact_area_mm2=600.0,
            com_cad_mm=(0.0, 0.0, 5.0),
            com_inside_support_hull=True,
            min_hull_radius_mm=10.0,
            height_to_radius_ratio=1.0,
            auto_brim_recommended=False,
        ),
        findings=[
            QAFinding(
                code="INFO_LONG",
                severity=Severity.INFO,
                message="A" * 120,
            )
        ],
    )
    qa_img = panels.render_qa_metrics_panel(
        box, qa_minor_oh, material="pla_basic", width=760, height=400
    )
    qa_arr = np.asarray(qa_img, dtype=np.uint8)
    # Zero ACCENT_RED pixels should appear on a passing report with minor overhang <= 5.0 mm²
    assert not np.any(np.all(qa_arr == np.array(panels.ACCENT_RED, dtype=np.uint8), axis=-1))

    # 5. render_scale_and_specs_panel displays real non-zero volume for unwelded STL (process=False)
    stl_path = tmp_path / "cube20.stl"
    _seated_box(20.0, 20.0, 20.0).export(str(stl_path))
    raw_stl_mesh = trimesh.load(str(stl_path), force="mesh", process=False)
    assert isinstance(raw_stl_mesh, trimesh.Trimesh)
    assert raw_stl_mesh.is_watertight is False
    # Compare rendered specs panel with explicit volume_cm3=8.0 vs auto-manifold fallback
    img_auto = panels.render_scale_and_specs_panel(
        raw_stl_mesh, scale_px_per_mm=4.0, material="pla_basic", width=640, height=360
    )
    img_explicit = panels.render_scale_and_specs_panel(
        raw_stl_mesh,
        scale_px_per_mm=4.0,
        material="pla_basic",
        volume_cm3=8.0,
        width=640,
        height=360,
    )
    img_zero = panels.render_scale_and_specs_panel(
        raw_stl_mesh,
        scale_px_per_mm=4.0,
        material="pla_basic",
        volume_cm3=0.0,
        width=640,
        height=360,
    )
    assert np.array_equal(np.asarray(img_auto), np.asarray(img_explicit))
    assert not np.array_equal(np.asarray(img_auto), np.asarray(img_zero))

    # 6. Sunk part (Z in [-10, 0]) must NOT render emerald bed-contact fill
    sunk_box = _seated_box(30.0, 30.0, 10.0, z0=-10.0)
    bed_green = np.array([20, 140, 102], dtype=np.uint8)
    sunk_img = panels.render_bed_footprint_panel(
        sunk_box, build_manifold_safe(sunk_box), None, width=400, height=300
    )
    assert not np.any(np.all(np.asarray(sunk_img) == bed_green, axis=-1))


def test_playwright_backend_fallbacks_cleanup_and_explicit_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise try_playwright_captures failure/cleanup branches and render_pack strict mode."""
    studio_dir = tmp_path / "studio"
    (studio_dir / "node_modules" / "playwright").mkdir(parents=True)
    capture_script = studio_dir / playwright_backend.CAPTURE_SCRIPT_REL_PATH
    capture_script.parent.mkdir(parents=True, exist_ok=True)
    capture_script.write_text("// stub\n", encoding="utf-8")

    missing_html = tmp_path / "missing.html"
    assert (
        playwright_backend.try_playwright_captures(
            repo_root=tmp_path,
            studio_dir=studio_dir,
            project_id="p1",
            iteration="v001",
            material="pla_basic",
            asset_base_url="http://127.0.0.1:9999",
            studio_html_path=missing_html,
            viewport_width=400,
            viewport_height=300,
            timeout_s=5,
        )
        is None
    )

    empty_html = tmp_path / "empty.html"
    empty_html.write_bytes(b"")
    assert (
        playwright_backend.try_playwright_captures(
            repo_root=tmp_path,
            studio_dir=studio_dir,
            project_id="p1",
            iteration="v001",
            material="pla_basic",
            asset_base_url="http://127.0.0.1:9999",
            studio_html_path=empty_html,
            viewport_width=400,
            viewport_height=300,
            timeout_s=5,
        )
        is None
    )

    valid_html = tmp_path / "index.html"
    valid_html.write_text("<html><body>ok</body></html>", encoding="utf-8")

    # Missing node binary -> None
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    assert (
        playwright_backend.try_playwright_captures(
            repo_root=tmp_path,
            studio_dir=studio_dir,
            project_id="p1",
            iteration="v001",
            material="pla_basic",
            asset_base_url="http://127.0.0.1:9999",
            studio_html_path=valid_html,
            viewport_width=400,
            viewport_height=300,
            timeout_s=5,
        )
        is None
    )

    monkeypatch.setattr(shutil, "which", lambda _cmd: "/usr/bin/node")

    # Non-zero exit -> None
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="boom"),
    )
    assert (
        playwright_backend.try_playwright_captures(
            repo_root=tmp_path,
            studio_dir=studio_dir,
            project_id="p1",
            iteration="v001",
            material="pla_basic",
            asset_base_url="http://127.0.0.1:9999",
            studio_html_path=valid_html,
            viewport_width=400,
            viewport_height=300,
            timeout_s=5,
        )
        is None
    )

    # Blank / low-variance PNG -> rejected (returns None)
    def _write_blank(_cmd: list[str], **kw: object) -> SimpleNamespace:
        env = kw["env"]
        assert isinstance(env, dict)
        out_dir = Path(env["HARNESS_RENDER_OUT"])
        for view in ("iso", "overhang"):
            Image.new("RGB", (320, 240), (15, 17, 23)).save(out_dir / f"{view}.png")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _write_blank)
    assert (
        playwright_backend.try_playwright_captures(
            repo_root=tmp_path,
            studio_dir=studio_dir,
            project_id="p1",
            iteration="v001",
            material="pla_basic",
            asset_base_url="http://127.0.0.1:9999",
            studio_html_path=valid_html,
            viewport_width=400,
            viewport_height=300,
            timeout_s=5,
        )
        is None
    )

    # Timeout triggers fallback AND stops temporary LoopbackAssetServer cleanly
    stopped = {"called": False}

    class _FakeServer:
        def __init__(self, **_kw: object) -> None:
            pass

        def start(self) -> str:
            return "http://127.0.0.1:54321"

        def stop(self) -> None:
            stopped["called"] = True

    monkeypatch.setattr(playwright_backend, "LoopbackAssetServer", _FakeServer)

    def _raise_timeout(*_a: object, **_kw: object) -> SimpleNamespace:
        raise subprocess.TimeoutExpired(cmd="node", timeout=5)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    assert (
        playwright_backend.try_playwright_captures(
            repo_root=tmp_path,
            studio_dir=studio_dir,
            project_id="p1",
            iteration="v001",
            material="pla_basic",
            asset_base_url=None,
            studio_html_path=valid_html,
            viewport_width=400,
            viewport_height=300,
            timeout_s=5,
        )
        is None
    )
    assert stopped["called"] is True

    # Happy path returns high-variance RGB images for both views
    def _write_good(_cmd: list[str], **kw: object) -> SimpleNamespace:
        env = kw["env"]
        assert isinstance(env, dict)
        out_dir = Path(env["HARNESS_RENDER_OUT"])
        arr = np.zeros((240, 320, 3), dtype=np.uint8)
        arr[:, :160] = (240, 240, 240)
        arr[:, 160:] = (20, 40, 80)
        for view in ("iso", "overhang"):
            Image.fromarray(arr, mode="RGB").save(out_dir / f"{view}.png")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _write_good)
    caps = playwright_backend.try_playwright_captures(
        repo_root=tmp_path,
        studio_dir=studio_dir,
        project_id="p1",
        iteration="v001",
        material="pla_basic",
        asset_base_url="http://127.0.0.1:9999",
        studio_html_path=valid_html,
        viewport_width=400,
        viewport_height=300,
        timeout_s=5,
    )
    assert caps is not None and set(caps.keys()) == {"iso", "overhang"}

    # Explicit backend="playwright" without project_id raises RuntimeError (no silent fallback)
    iter_dir = tmp_path / "iter_v001"
    iter_dir.mkdir()
    _seated_box(20.0, 20.0, 10.0).export(str(iter_dir / "model.stl"))
    with pytest.raises(RuntimeError, match="requires project_id"):
        generate_render_pack_for_iteration_dir(
            iter_dir,
            "v001",
            project_id=None,
            repo_root=tmp_path,
            backend="playwright",
        )
    # Default python backend on STL-only iteration succeeds cleanly
    manifest = generate_render_pack_for_iteration_dir(
        iter_dir, "v001", repo_root=tmp_path, backend="python"
    )
    assert len(manifest.sheets) == 4
    assert all(s.renderer == "python_fallback" for s in manifest.sheets)
    _ = default_calibration_profile()
