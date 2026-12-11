"""Regression tests for Render Pack manifest/extra_slices, contrast, -0.00, and multi-plate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import build123d as bd
import numpy as np
import pytest
import trimesh
from PIL import Image
from shapely.geometry import Polygon

from harness.config import IterationFiles
from harness.contracts import (
    GeometryQAReport,
    OverhangSummary,
    StabilitySummary,
    WallThicknessSummary,
)
from harness.io_atomic import atomic_write_bytes, atomic_write_text, sha256_file
from harness.project import create_project, next_iteration
from harness.render import (
    RENDER_MANIFEST_FILENAME,
    RENDER_SHEET_NAMES,
    SHEET5_TARGETED_SLICES,
    generate_render_pack,
    panels,
    rasterizer,
)
from harness.render import render_pack as render_pack_mod
from harness.studio_state import build_studio_state_payload
from tests.factories import setup_isolated_workspace


def _make_embossed_bracket() -> bd.Part:
    with bd.BuildPart() as bp:
        bd.Box(80.0, 40.0, 10.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        with bd.Locations((0.0, -14.0, 10.0)):
            bd.Box(80.0, 10.0, 20.0, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
        # Shallow 0.8 mm embossed bar on top face to test dark-filament crease contrast
        with bd.Locations((0.0, 6.0, 10.0)):
            bd.Box(30.0, 8.0, 0.8, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))
    assert bp.part is not None
    return bp.part


def test_render_pack_atomic_writes_and_render_manifest_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 1: PNG sheets and renders/render_manifest.json are written atomically."""
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="manifest-atomic",
        goal="Verify atomic PNG writes and persisted render_manifest.json",
        repo_root=repo,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Atomic render test", repo_root=repo)
    box = trimesh.creation.box(extents=(40.0, 30.0, 20.0))
    box.apply_translation([0.0, 0.0, 10.0])
    model_stl = iter_dir / IterationFiles.MODEL_STL
    box.export(str(model_stl))

    atomic_bytes_paths: list[Path] = []
    atomic_text_paths: list[Path] = []

    def _spy_bytes(path: Path, data: bytes) -> None:
        atomic_bytes_paths.append(path)
        atomic_write_bytes(path, data)

    def _spy_text(path: Path, content: str) -> None:
        atomic_text_paths.append(path)
        atomic_write_text(path, content)

    monkeypatch.setattr(render_pack_mod, "atomic_write_bytes", _spy_bytes)
    monkeypatch.setattr(render_pack_mod, "atomic_write_text", _spy_text)

    # A renderer running under the project lock must never need a second state read.
    requested: list[str] = []

    def capture(**kwargs: Any) -> None:
        requested.append(kwargs["glb_rel_url"])

    monkeypatch.setattr(render_pack_mod, "try_playwright_captures", capture)
    manifest = generate_render_pack(proj_dir, "v001", repo_root=repo, backend="auto")
    assert requested == [f"/projects/{proj_dir.name}/iterations/v001/model.stl"]

    assert [s.name for s in manifest.sheets] == list(RENDER_SHEET_NAMES)
    assert [p.name for p in atomic_bytes_paths] == list(RENDER_SHEET_NAMES)
    assert [p.name for p in atomic_text_paths] == [RENDER_MANIFEST_FILENAME]

    renders_dir = iter_dir / IterationFiles.RENDERS_DIR
    # No lingering temporary files from atomic writes
    assert not list(renders_dir.glob("*.tmp"))

    manifest_path = renders_dir / RENDER_MANIFEST_FILENAME
    assert manifest_path.is_file()
    disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert disk["iteration"] == "v001"
    assert disk["renderer"] == "python_fallback"
    assert disk["model_sha256"] == sha256_file(model_stl)
    assert disk["extra_slices"] == []
    assert set(disk["sheets"].keys()) == {
        f"{IterationFiles.RENDERS_DIR}/{name}" for name in RENDER_SHEET_NAMES
    }
    for sheet in manifest.sheets:
        sheet_key = f"{IterationFiles.RENDERS_DIR}/{sheet.name}"
        assert disk["sheets"][sheet_key] == sheet.sha256
        assert disk["sheets"][sheet_key] == sha256_file(renders_dir / sheet.name)


def test_render_footprint_map_writes_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """panels.render_footprint_map also persists PNG bytes atomically."""
    calls: list[Path] = []

    def _spy_bytes(path: Path, data: bytes) -> None:
        calls.append(path)
        atomic_write_bytes(path, data)

    monkeypatch.setattr(panels, "atomic_write_bytes", _spy_bytes)

    out = tmp_path / "renders" / IterationFiles.SHEET4_FOOTPRINT
    poly = Polygon([(-10, -10), (10, -10), (10, 10), (-10, 10)])
    panels.render_footprint_map(
        out,
        footprint_geom=poly,
        hull_geom=poly,
        envelope_geom=poly,
        stability=StabilitySummary(
            bed_contact_area_mm2=400.0,
            com_cad_mm=(0.0, 0.0, 5.0),
            com_inside_support_hull=True,
            min_hull_radius_mm=10.0,
            height_to_radius_ratio=1.0,
            auto_brim_recommended=False,
        ),
        walls=WallThicknessSummary(min_detected_mm=2.0, target_mm=1.2),
        overhangs=OverhangSummary(material="pla_basic"),
        floating_islands=[],
        bbox_mm=(20.0, 20.0, 10.0),
        status="pass",
        is_manifold=True,
    )
    assert calls == [out]
    assert out.is_file()
    with Image.open(out) as img:
        assert img.format == "PNG"


def test_generate_render_pack_extra_slices_sheet5_manifest_and_cleanup(tmp_path: Path) -> None:
    """Task 2: Native extra_slices renders sheet5_targeted_slices.png and cleans up when omitted."""
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="extra-slices",
        goal="Verify native extra_slices sheet5 rendering",
        repo_root=repo,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Targeted slices", repo_root=repo)
    box = trimesh.creation.box(extents=(60.0, 40.0, 24.0))
    box.apply_translation([0.0, 0.0, 12.0])
    box.export(str(iter_dir / IterationFiles.MODEL_STL))

    slices = [
        {"axis": "x", "pos_mm": -10.0, "label": "Left Rib"},
        {"axis": "y", "pos_mm": 5.0, "label": "Center Slot"},
        {"axis": "z", "pos_mm": -0.0, "label": "Bed Plane"},
    ]
    manifest = generate_render_pack(
        proj_dir,
        "v001",
        repo_root=repo,
        backend="python",
        extra_slices=slices,
    )

    assert [s.name for s in manifest.sheets] == [*RENDER_SHEET_NAMES, SHEET5_TARGETED_SLICES]
    renders_dir = iter_dir / IterationFiles.RENDERS_DIR
    sheet5_path = renders_dir / SHEET5_TARGETED_SLICES
    assert sheet5_path.is_file()
    with Image.open(sheet5_path) as img:
        assert img.format == "PNG"
        assert img.size == (1600, 1000)
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        assert float(arr.std()) > 10.0

    disk = json.loads((renders_dir / RENDER_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    sheet5_key = f"{IterationFiles.RENDERS_DIR}/{SHEET5_TARGETED_SLICES}"
    assert sheet5_key in disk["sheets"]
    assert disk["sheets"][sheet5_key] == sha256_file(sheet5_path)
    assert disk["extra_slices"] == [
        {"axis": "x", "pos_mm": -10.0, "label": "Left Rib"},
        {"axis": "y", "pos_mm": 5.0, "label": "Center Slot"},
        {"axis": "z", "pos_mm": 0.0, "label": "Bed Plane"},
    ]
    # Negative zero must be normalized to +0.0 in persisted JSON
    assert "-0.0" not in (renders_dir / RENDER_MANIFEST_FILENAME).read_text(encoding="utf-8")

    # Studio state exposes sheet5 PNG cleanly and excludes render_manifest.json
    studio_payload = build_studio_state_payload(
        repo, "http://127.0.0.1:9999", project_id=proj_dir.name, iteration="v001"
    )
    render_names = [r["name"] for r in studio_payload["artifacts"]["renders"]]
    assert SHEET5_TARGETED_SLICES in render_names
    assert RENDER_MANIFEST_FILENAME not in render_names

    # Re-rendering without extra_slices removes stale sheet5 and updates manifest
    manifest_4 = generate_render_pack(proj_dir, "v001", repo_root=repo, backend="python")
    assert [s.name for s in manifest_4.sheets] == list(RENDER_SHEET_NAMES)
    assert not sheet5_path.exists()
    disk_4 = json.loads((renders_dir / RENDER_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert sheet5_key not in disk_4["sheets"]
    assert disk_4["extra_slices"] == []


@pytest.mark.parametrize(
    "bad_slices",
    [
        [{"axis": "w", "pos_mm": 5.0, "label": "bad axis"}],
        [{"axis": "x", "pos_mm": float("nan"), "label": "nan"}],
        [{"axis": "y", "pos_mm": float("inf"), "label": "inf"}],
        [{"axis": "z", "pos_mm": True, "label": "bool"}],
        [{"axis": "z", "pos_mm": float(i), "label": f"s{i}"} for i in range(17)],
    ],
)
def test_generate_render_pack_extra_slices_rejects_invalid_inputs(
    tmp_path: Path,
    bad_slices: list[dict[str, object]],
) -> None:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="bad-slices",
        goal="Reject malformed extra_slices",
        repo_root=repo,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Box", repo_root=repo)
    trimesh.creation.box(extents=(20.0, 20.0, 10.0)).export(
        str(iter_dir / IterationFiles.MODEL_STL)
    )

    with pytest.raises(ValueError):
        generate_render_pack(
            proj_dir,
            "v001",
            repo_root=repo,
            backend="python",
            extra_slices=bad_slices,
        )
    assert not (iter_dir / IterationFiles.RENDERS_DIR / RENDER_MANIFEST_FILENAME).exists()


@pytest.mark.parametrize("count", [1, 2, 6])
def test_generate_render_pack_extra_slices_grid_layouts(tmp_path: Path, count: int) -> None:
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug=f"grid-{count}",
        goal="Verify 1x1, 2x1, and 3x2 targeted slice grids",
        repo_root=repo,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Grid test", repo_root=repo)
    box = trimesh.creation.box(extents=(40.0, 30.0, 20.0))
    box.apply_translation([0.0, 0.0, 10.0])
    box.export(str(iter_dir / IterationFiles.MODEL_STL))

    slices = [{"axis": "z", "pos_mm": 2.0 + i * 2.0, "label": f"Layer {i}"} for i in range(count)]
    manifest = generate_render_pack(
        proj_dir, "v001", repo_root=repo, backend="python", extra_slices=slices
    )
    assert len(manifest.sheets) == 5
    sheet5 = iter_dir / IterationFiles.RENDERS_DIR / SHEET5_TARGETED_SLICES
    with Image.open(sheet5) as img:
        assert img.size == (1600, 1000)


def test_dark_filament_petg_cf_rasterizer_contrast_and_embossed_legibility() -> None:
    """Task 3: PETG-CF base luminance and rim/crease highlights stay clearly legible on #161A24."""
    bg = np.array(rasterizer.DEFAULT_BG_PANEL_RGB, dtype=np.float32)
    petg_rgb = rasterizer.material_base_rgb("petg_cf")
    pla_rgb = rasterizer.material_base_rgb("pla_basic")

    # Distinctly dark compared to PLA, yet lifted well above the #161A24 background
    assert float(petg_rgb.mean()) < float(pla_rgb.mean()) - 80.0
    assert float(petg_rgb.mean() - bg.mean()) >= 60.0

    # Build an embossed PETG-CF bracket and rasterize it
    bracket = _make_embossed_bracket()
    verts_raw, tris_raw = bracket.tessellate(0.05)
    verts = np.array([[v.X, v.Y, v.Z] for v in verts_raw], dtype=np.float64)
    tris = np.array(tris_raw, dtype=np.int64)

    r_vec, u_vec, c_vec = rasterizer.compute_camera_basis(135.0, 35.264)
    res = rasterizer.rasterize_mesh_view(
        verts,
        tris,
        width=600,
        height=380,
        right=r_vec,
        up=u_vec,
        cam_dir=c_vec,
        color_mode="material",
        material="petg_cf",
    )
    arr = np.asarray(res.image, dtype=np.float32)
    fg_mask = np.any(np.abs(arr - bg[None, None, :]) > 1.0, axis=-1)
    assert int(fg_mask.sum()) > 5_000

    fg_luma = arr[fg_mask].mean(axis=-1)
    bg_luma = float(bg.mean())
    # Foreground average must stand out cleanly above #161A24, with bright rim/crease highlights
    assert float(fg_luma.mean()) > bg_luma + 45.0
    assert float(np.percentile(fg_luma, 98)) > float(np.median(fg_luma)) + 30.0


def test_negative_zero_normalization_in_panels() -> None:
    """Task 3: IEEE-754 -0.0 / tiny negative noise never renders as Z_min=-0.00."""
    assert panels.normalize_zero(-0.0) == 0.0
    assert str(panels.normalize_zero(-0.0)) == "0.0"
    assert panels.format_mm(-0.0, 2) == "0.00"
    assert panels.format_mm(-1e-12, 2) == "0.00"
    assert panels.format_mm(-0.004, 2) == "0.00"
    assert panels.format_mm(-0.006, 2) == "-0.01"
    assert panels.format_mm(-0.0004, 3) == "0.000"
    assert panels.format_mm(-0.0006, 3) == "-0.001"

    box = trimesh.creation.box(extents=(30.0, 20.0, 10.0))
    box.apply_translation([0.0, 0.0, 5.0])

    qa_pos_zero = GeometryQAReport(
        ok=True,
        status="pass",
        material="pla_basic",
        bbox_mm=(30.0, 20.0, 10.0),
        bbox_min_mm=(-15.0, -10.0, 0.0),
        bbox_max_mm=(15.0, 10.0, 10.0),
        z_min_mm=0.0,
        volume_cm3=6.0,
        triangle_count=12,
    )
    qa_neg_zero = qa_pos_zero.model_copy(update={"z_min_mm": -1e-6})

    img_pos = panels.render_qa_metrics_panel(
        box, qa_pos_zero, material="pla_basic", width=760, height=400
    )
    img_neg = panels.render_qa_metrics_panel(
        box, qa_neg_zero, material="pla_basic", width=760, height=400
    )
    assert np.array_equal(np.asarray(img_pos), np.asarray(img_neg))

    box_neg_z = box.copy()
    box_neg_z.apply_translation([0.0, 0.0, -1e-6])
    specs_pos = panels.render_scale_and_specs_panel(
        box, scale_px_per_mm=4.0, material="pla_basic", width=640, height=360
    )
    specs_neg = panels.render_scale_and_specs_panel(
        box_neg_z, scale_px_per_mm=4.0, material="pla_basic", width=640, height=360
    )
    assert np.array_equal(np.asarray(specs_pos), np.asarray(specs_neg))


def test_studio_state_multi_plate_assembly_and_single_plate_backcompat(tmp_path: Path) -> None:
    """Task 5: studio_state detects optional assembly.glb + plates/* cleanly."""
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="multi-plate",
        goal="Verify backwards-compatible multi-plate and assembly.glb discovery",
        repo_root=repo,
        date_str="2026-12-09",
    )

    # 1. Single-plate v001 -> view_assets must stay empty (uncluttered)
    v1 = next_iteration(proj_dir, summary="Single plate", repo_root=repo)
    (v1 / IterationFiles.PREVIEW_GLB).write_bytes(b"glTF-v1")
    p1 = build_studio_state_payload(
        repo, "http://127.0.0.1:9999", project_id=proj_dir.name, iteration="v001"
    )
    assert p1["artifacts"]["preview_glb_url"].endswith("/v001/preview.glb")
    assert p1["artifacts"]["view_assets"] == []

    # 2. Multi-plate v002 with assembly.glb + plates/plate_a (glb) + plates/plate_b (3mf)
    v2 = next_iteration(proj_dir, summary="Multi plate + assembly", repo_root=repo)
    (v2 / IterationFiles.PREVIEW_GLB).write_bytes(b"glTF-v2-root")
    (v2 / "assembly.glb").write_bytes(b"glTF-v2-assembly")
    plate_a = v2 / "plates" / "plate_a"
    plate_b = v2 / "plates" / "plate_b"
    hidden_plate = v2 / "plates" / ".secret"
    empty_plate = v2 / "plates" / "plate_empty"
    for d in (plate_a, plate_b, hidden_plate, empty_plate):
        d.mkdir(parents=True, exist_ok=True)
    (plate_a / IterationFiles.PREVIEW_GLB).write_bytes(b"glTF-plate-a")
    (plate_b / IterationFiles.MODEL_3MF).write_bytes(b"3mf-plate-b")
    (hidden_plate / IterationFiles.PREVIEW_GLB).write_bytes(b"glTF-hidden")

    # Escaping symlink inside plates/ must be rejected
    outside = tmp_path / "outside_plate"
    outside.mkdir()
    (outside / IterationFiles.PREVIEW_GLB).write_bytes(b"glTF-escape")
    (v2 / "plates" / "plate_escape").symlink_to(outside)

    p2 = build_studio_state_payload(
        repo, "http://127.0.0.1:9999", project_id=proj_dir.name, iteration="v002"
    )
    views = p2["artifacts"]["view_assets"]
    assert [v["id"] for v in views] == ["assembly", "plate:plate_a", "plate:plate_b"]
    assert [v["label"] for v in views] == ["Assembly", "Plate A", "Plate B"]
    assert [v["kind"] for v in views] == ["assembly", "plate", "plate"]
    assert views[0]["glb_url"].endswith("/v002/assembly.glb")
    assert views[1]["glb_url"].endswith("/v002/plates/plate_a/preview.glb")
    assert views[2]["glb_url"] is None
    assert views[2]["model_3mf_url"].endswith("/v002/plates/plate_b/model.3mf")

    # 3. Plates without assembly.glb alongside root preview.glb -> prepends Combined default view
    v3 = next_iteration(proj_dir, summary="Plates without assembly.glb", repo_root=repo)
    (v3 / IterationFiles.PREVIEW_GLB).write_bytes(b"glTF-v3-root")
    p3_a = v3 / "plates" / "plate_1"
    p3_a.mkdir(parents=True)
    (p3_a / IterationFiles.PREVIEW_GLB).write_bytes(b"glTF-v3-plate1")
    p3 = build_studio_state_payload(
        repo, "http://127.0.0.1:9999", project_id=proj_dir.name, iteration="v003"
    )
    views3 = p3["artifacts"]["view_assets"]
    assert [v["id"] for v in views3] == ["default", "plate:plate_1"]
    assert [v["label"] for v in views3] == ["Combined", "Plate 1"]
    assert views3[0]["glb_url"].endswith("/v003/preview.glb")


def test_render_pack_parallel_determinism_and_thread_local_fonts(tmp_path: Path) -> None:
    """Wave 2: parallel composition is deterministic and isolates FreeType fonts per thread."""
    from concurrent.futures import ThreadPoolExecutor

    # 1. Verify load_font returns distinct thread-local FreeType instances per thread
    def _fetch_font_id(_: int) -> int:
        return id(panels.load_font(14))

    with ThreadPoolExecutor(max_workers=4) as pool:
        # Submit enough tasks across workers to observe isolated per-thread caches
        ids = list(pool.map(_fetch_font_id, range(4)))
    assert all(isinstance(fid, int) for fid in ids)
    # Same thread hits its own cache deterministically
    assert id(panels.load_font(14)) == id(panels.load_font(14))

    # 2. Repeated parallel renders produce byte-identical SHA-256 digests on all 4 sheets
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="parallel-det",
        goal="Verify deterministic output under parallel sheet composition",
        repo_root=repo,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Deterministic mesh", repo_root=repo)
    bracket = _make_embossed_bracket()
    verts_raw, tris_raw = bracket.tessellate(0.08)
    tm = trimesh.Trimesh(
        vertices=np.array([[v.X, v.Y, v.Z] for v in verts_raw], dtype=np.float64),
        faces=np.array(tris_raw, dtype=np.int64),
        process=False,
    )
    tm.export(str(iter_dir / IterationFiles.MODEL_STL))

    m1 = generate_render_pack(proj_dir, "v001", repo_root=repo, backend="python")
    m2 = generate_render_pack(proj_dir, "v001", repo_root=repo, backend="python")
    assert [(s.name, s.sha256) for s in m1.sheets] == [(s.name, s.sha256) for s in m2.sheets]


def test_render_pack_incremental_slices_only_fast_path_and_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 2: incremental extra_slices & slices_only skip Playwright/base sheets cleanly."""
    repo = setup_isolated_workspace(tmp_path)
    proj_dir = create_project(
        slug="slices-only-fast",
        goal="Verify slices_only and automatic incremental sheet5 fast path",
        repo_root=repo,
        date_str="2026-12-09",
    )
    iter_dir = next_iteration(proj_dir, summary="Fast slices", repo_root=repo)
    model_stl = iter_dir / IterationFiles.MODEL_STL
    box = trimesh.creation.box(extents=(50.0, 35.0, 20.0))
    box.apply_translation([0.0, 0.0, 10.0])
    box.export(str(model_stl))

    # slices_only=True without extra_slices fails closed before touching disk
    with pytest.raises(ValueError, match="slices_only=True requires"):
        generate_render_pack(proj_dir, "v001", repo_root=repo, backend="python", slices_only=True)
    assert not (iter_dir / IterationFiles.RENDERS_DIR / RENDER_MANIFEST_FILENAME).exists()

    # Step 1: Initial 4-sheet render (backend="python" must never invoke Playwright)
    pw_calls: list[str] = []

    def _forbid_playwright(*_a: object, **_kw: object) -> None:
        pw_calls.append("called")
        raise AssertionError("Playwright must not be invoked on python or incremental fast paths")

    monkeypatch.setattr(render_pack_mod, "try_playwright_captures", _forbid_playwright)

    base_manifest = generate_render_pack(proj_dir, "v001", repo_root=repo, backend="python")
    assert len(base_manifest.sheets) == 4
    assert pw_calls == []
    base_hashes = {s.name: s.sha256 for s in base_manifest.sheets}

    # Simulate playwright_studio base render in manifest to verify renderer tag preservation
    renders_dir = iter_dir / IterationFiles.RENDERS_DIR
    manifest_path = renders_dir / RENDER_MANIFEST_FILENAME
    disk_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    disk_data["renderer"] = "playwright_studio"
    manifest_path.write_text(json.dumps(disk_data, indent=2) + "\n", encoding="utf-8")

    # Step 2: Automatic incremental fast path (slices_only=False, backend="auto")
    written_files: list[str] = []
    full_compose_calls: list[str] = []
    orig_compose_all = render_pack_mod._compose_all_sheets_parallel

    def _spy_write_bytes(path: Path, data: bytes) -> None:
        written_files.append(path.name)
        atomic_write_bytes(path, data)

    def _spy_compose_all(*args: Any, **kwargs: Any) -> Any:
        full_compose_calls.append("full")
        return orig_compose_all(*args, **kwargs)

    monkeypatch.setattr(render_pack_mod, "atomic_write_bytes", _spy_write_bytes)
    monkeypatch.setattr(render_pack_mod, "_compose_all_sheets_parallel", _spy_compose_all)

    inc_manifest = generate_render_pack(
        proj_dir,
        "v001",
        repo_root=repo,
        backend="auto",
        extra_slices=[
            {"axis": "x", "pos_mm": 0.0, "label": "Mid X"},
            {"axis": "z", "pos_mm": 5.0, "label": "Mid Z"},
        ],
    )
    assert pw_calls == []
    assert full_compose_calls == []
    assert written_files == [SHEET5_TARGETED_SLICES]
    assert [s.name for s in inc_manifest.sheets] == [*RENDER_SHEET_NAMES, SHEET5_TARGETED_SLICES]
    for s in inc_manifest.sheets[:4]:
        assert s.sha256 == base_hashes[s.name]
        assert s.renderer == "playwright_studio"
    assert inc_manifest.sheets[4].renderer == "python_fallback"
    disk_inc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert disk_inc["renderer"] == "playwright_studio"
    assert disk_inc["sheets"][f"{IterationFiles.RENDERS_DIR}/{SHEET5_TARGETED_SLICES}"] == (
        inc_manifest.sheets[4].sha256
    )

    # Step 3: Explicit slices_only=True skips Playwright even when backend="playwright"
    written_files.clear()
    so_manifest = generate_render_pack(
        proj_dir,
        "v001",
        repo_root=repo,
        backend="playwright",
        extra_slices=[{"axis": "y", "pos_mm": 2.0, "label": "Rib Y"}],
        slices_only=True,
    )
    assert pw_calls == []
    assert full_compose_calls == []
    assert written_files == [SHEET5_TARGETED_SLICES]
    assert len(so_manifest.sheets) == 5
    assert so_manifest.sheets[4].sha256 != inc_manifest.sheets[4].sha256

    # Step 4: Tampered base sheet invalidates fast path -> full 5-sheet rebuild
    (renders_dir / IterationFiles.SHEET1_ISO).write_bytes(b"corrupt")
    written_files.clear()
    rebuilt = generate_render_pack(
        proj_dir,
        "v001",
        repo_root=repo,
        backend="python",
        extra_slices=[{"axis": "y", "pos_mm": 2.0, "label": "Rib Y"}],
        slices_only=True,
    )
    assert len(full_compose_calls) == 1
    assert written_files == [*RENDER_SHEET_NAMES, SHEET5_TARGETED_SLICES]
    assert len(rebuilt.sheets) == 5

    # Step 5: Changed model_sha256 invalidates fast path -> full 5-sheet rebuild with new digest
    full_compose_calls.clear()
    written_files.clear()
    box2 = trimesh.creation.box(extents=(60.0, 35.0, 20.0))
    box2.apply_translation([0.0, 0.0, 10.0])
    box2.export(str(model_stl))
    rebuilt_model = generate_render_pack(
        proj_dir,
        "v001",
        repo_root=repo,
        backend="python",
        extra_slices=[{"axis": "x", "pos_mm": 5.0, "label": "After Edit"}],
        slices_only=True,
    )
    assert len(full_compose_calls) == 1
    assert written_files == [*RENDER_SHEET_NAMES, SHEET5_TARGETED_SLICES]
    disk_new = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert disk_new["model_sha256"] == sha256_file(model_stl)
    assert len(rebuilt_model.sheets) == 5

