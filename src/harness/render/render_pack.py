"""4-sheet diagnostic PNG Render Pack generator (``src/harness/render/render_pack.py``).

Composes four high-contrast 1600×1000 engineering diagnostic PNG sheets in
``iterations/vNNN/renders/`` for independent Tier 3 VLM review:
1. ``sheet1_iso.png`` — Multi-angle isometric hero views + part/material header
2. ``sheet2_ortho_dims.png`` — Top / Front / Right orthographic projections with
   pixel-calibrated Pillow mm dimension callouts and scale bar
3. ``sheet3_sections.png`` — X-mid & Y-mid planar cross-sections plus horizontal
   Z-slices with morphological wall-thickness diagnostics
4. ``sheet4_printability.png`` — Bed-aware overhang heatmap, build-plate footprint/
   CoM/cutter-zone map, and QA status badge + metrics panel

Dual backend:
- Primary (``playwright_studio``): headless Chromium WebGL via
  ``studio/scripts/capture_render_pack.mjs`` + Pillow engineering overlays.
- Fallback (``python_fallback``): pure-Python NumPy Z-buffer rasterizer
  (``harness.render.rasterizer``) + ``manifold3d``/``shapely`` cross-sections.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import manifold3d
import numpy as np
import trimesh
from PIL import Image
from pydantic import ValidationError

from harness.cad_lib.profiles import (
    get_min_wall_mm,
    get_overhang_thresholds,
    load_calibration_profile,
    normalize_material_id,
)
from harness.config import (
    BED_FOOTPRINT_Z_MAX_MM,
    OVERHANG_PLA_SAFE_DEG,
    OVERHANG_PLA_WARN_MAX_DEG,
    WALL_TARGET_PLA_MM,
    IterationFiles,
    ProjectFiles,
    get_studio_html_path,
    resolve_repo_root,
)
from harness.contracts import (
    CalibrationProfile,
    GeometryQAReport,
    IterationParams,
    MaterialId,
    RenderPackManifest,
    RenderSheetArtifact,
)
from harness.guards.lock_guard import assert_path_unlocked
from harness.io_atomic import sha256_file
from harness.mesh.io import load_mesh_cad_mm
from harness.mesh.slicing import build_manifold_safe, slice_plane_to_shapely
from harness.project import get_iteration_dir
from harness.render.panels import (
    ACCENT_AMBER,
    ACCENT_BLUE,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_RED,
    BG_CANVAS,
    draw_axes_triad,
    draw_dimension_callouts,
    draw_header,
    paste_panel,
    render_2d_section_panel,
    render_bed_footprint_panel,
    render_qa_metrics_panel,
    render_scale_and_specs_panel,
)
from harness.render.playwright_backend import (
    CAPTURE_SCRIPT_REL_PATH,
    STUDIO_FRONT_RIGHT_AZIMUTH_DEG,
    STUDIO_FRONT_RIGHT_ELEVATION_DEG,
    STUDIO_OVERHANG_AZIMUTH_DEG,
    STUDIO_OVERHANG_ELEVATION_DEG,
    try_playwright_captures,
)
from harness.render.rasterizer import (
    compute_camera_basis,
    rasterize_mesh_view,
)
from harness.validators.geometry_checks import resolve_wall_thresholds_mm

RENDER_SHEET_NAMES: Final[tuple[str, str, str, str]] = (
    IterationFiles.SHEET1_ISO,
    IterationFiles.SHEET2_ORTHO_DIMS,
    IterationFiles.SHEET3_SECTIONS,
    IterationFiles.SHEET4_PRINTABILITY,
)

_SHEET_HEADER_H: Final[int] = 72
_SHEET_PAD: Final[int] = 16


@dataclass(frozen=True)
class _SheetContext:
    mesh: trimesh.Trimesh
    verts: np.ndarray
    tris: np.ndarray
    bmin: np.ndarray
    bmax: np.ndarray
    ext: np.ndarray
    z_min_mm: float
    vol_cm3: float
    material: str
    profile: CalibrationProfile
    qa_report: GeometryQAReport | None
    safe_deg: float
    warn_deg: float
    wall_target_mm: float
    wall_hard_fail_mm: float
    wall_warn_mm: float
    width: int
    height: int
    header_h: int
    inner_w: int
    inner_h: int
    boxes: tuple[tuple[int, int, int, int], ...]
    meta_sub: str
    pw_captures: dict[str, Image.Image] | None


def _resolve_iteration_model(iter_dir: Path, explicit: Path | str | None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"Model file not found: {p}")
        return p
    for name in (IterationFiles.MODEL_3MF, IterationFiles.MODEL_STL, IterationFiles.PREVIEW_GLB):
        cand = iter_dir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No renderable mesh (.3mf, .stl, or preview.glb) found in {iter_dir}"
    )


def _load_optional_qa(iter_dir: Path) -> GeometryQAReport | None:
    qa_path = iter_dir / IterationFiles.QA_GEOMETRY
    if not qa_path.is_file():
        return None
    try:
        return GeometryQAReport.model_validate_json(qa_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None


def _load_optional_material(iter_dir: Path) -> str:
    params_path = iter_dir / IterationFiles.PARAMS_JSON
    if params_path.is_file():
        try:
            params = IterationParams.model_validate_json(params_path.read_text(encoding="utf-8"))
            return normalize_material_id(params.material)
        except (OSError, ValidationError, ValueError):
            pass
    return str(MaterialId.PLA_BASIC)


def _save_sheet(img: Image.Image, path: Path) -> tuple[int, int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return img.width, img.height, sha256_file(path)


def _compose_sheet1_iso(ctx: _SheetContext) -> Image.Image:
    sheet1 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    draw_header(
        sheet1,
        title="SHEET 1 / 4 — ISOMETRIC HERO VIEWS",
        subtitle=ctx.meta_sub,
        badge_text=ctx.material.upper(),
        badge_color=ACCENT_CYAN,
        header_h=ctx.header_h,
    )
    iso_specs = [
        (
            f"FRONT-RIGHT ISO ({STUDIO_FRONT_RIGHT_AZIMUTH_DEG:g}° / +35°)",
            STUDIO_FRONT_RIGHT_AZIMUTH_DEG,
            STUDIO_FRONT_RIGHT_ELEVATION_DEG,
            "iso",
        ),
        ("BACK-LEFT ISO (135° / +35°)", 135.0, 35.264, None),
        ("FRONT-LEFT ISO (225° / +30°)", 225.0, 30.0, None),
        ("UNDERSIDE ISO (-35° / -30°)", -35.0, -30.0, None),
    ]
    for idx, (lbl, az, el, pw_key) in enumerate(iso_specs):
        r_vec, u_vec, c_vec = compute_camera_basis(az, el)
        if ctx.pw_captures is not None and pw_key and pw_key in ctx.pw_captures:
            panel = ctx.pw_captures[pw_key].copy()
            draw_axes_triad(panel, r_vec, u_vec)
            paste_panel(
                sheet1,
                panel,
                ctx.boxes[idx],
                label=f"FRONT-RIGHT ISO ({STUDIO_FRONT_RIGHT_AZIMUTH_DEG:g}° / +35° WebGL)",
                sublabel="CAD Z-up",
            )
        else:
            res = rasterize_mesh_view(
                ctx.verts,
                ctx.tris,
                width=ctx.inner_w,
                height=ctx.inner_h,
                right=r_vec,
                up=u_vec,
                cam_dir=c_vec,
                color_mode="material",
                material=ctx.material,
                z_min_mm=ctx.z_min_mm,
            )
            panel = res.image
            draw_axes_triad(panel, r_vec, u_vec)
            paste_panel(sheet1, panel, ctx.boxes[idx], label=lbl, sublabel="CAD Z-up")
    return sheet1


def _compose_sheet2_ortho(ctx: _SheetContext) -> Image.Image:
    sheet2 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    draw_header(
        sheet2,
        title="SHEET 2 / 4 — ORTHOGRAPHIC PROJECTIONS & MM DIMENSIONS",
        subtitle=ctx.meta_sub,
        badge_text=f"{ctx.ext[0]:.1f}×{ctx.ext[1]:.1f}×{ctx.ext[2]:.1f} mm",
        badge_color=ACCENT_BLUE,
        header_h=ctx.header_h,
    )
    max_ortho_h = max(float(ctx.ext[0]), float(ctx.ext[1]), 1.0)
    max_ortho_v = max(float(ctx.ext[1]), float(ctx.ext[2]), 1.0)
    shared_scale = min(
        (ctx.inner_w * 0.68) / max_ortho_h,
        (ctx.inner_h * 0.68) / max_ortho_v,
    )

    ortho_specs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str, str]] = [
        (
            "TOP VIEW (XY PLANE)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            f"X = {ctx.ext[0]:.2f} mm",
            f"Y = {ctx.ext[1]:.2f} mm",
        ),
        (
            "FRONT VIEW (XZ PLANE)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, -1.0, 0.0]),
            f"X = {ctx.ext[0]:.2f} mm",
            f"Z = {ctx.ext[2]:.2f} mm",
        ),
        (
            "RIGHT VIEW (YZ PLANE)",
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            f"Y = {ctx.ext[1]:.2f} mm",
            f"Z = {ctx.ext[2]:.2f} mm",
        ),
    ]
    # Always render Sheet 2 with the exact 1:1 calibrated orthographic rasterizer so
    # circular features are never aspect-stretched and match the calibrated mm scale bar.
    for idx, (lbl, r_vec, u_vec, c_vec, h_lbl, v_lbl) in enumerate(ortho_specs):
        res = rasterize_mesh_view(
            ctx.verts,
            ctx.tris,
            width=ctx.inner_w,
            height=ctx.inner_h,
            right=r_vec,
            up=u_vec,
            cam_dir=c_vec,
            color_mode="material",
            material=ctx.material,
            z_min_mm=ctx.z_min_mm,
            fixed_scale_px_per_mm=shared_scale,
        )
        panel = res.image
        draw_dimension_callouts(panel, res.screen_bbox_px, horiz_label=h_lbl, vert_label=v_lbl)
        paste_panel(sheet2, panel, ctx.boxes[idx], label=lbl, sublabel="1:1 Ortho")

    specs_panel = render_scale_and_specs_panel(
        ctx.mesh,
        scale_px_per_mm=shared_scale,
        material=ctx.material,
        profile=ctx.profile,
        volume_cm3=ctx.vol_cm3,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    paste_panel(
        sheet2,
        specs_panel,
        ctx.boxes[3],
        label="SCALE BAR & COORDINATE VERIFICATION",
        sublabel="Z-up mm",
    )
    return sheet2


def _compose_sheet3_sections(
    ctx: _SheetContext, manifold: manifold3d.Manifold | None
) -> Image.Image:
    sheet3 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    draw_header(
        sheet3,
        title="SHEET 3 / 4 — CROSS-SECTIONS & WALL-THICKNESS HIGHLIGHTS",
        subtitle=ctx.meta_sub,
        badge_text=f"WALL TARGET >= {ctx.wall_target_mm:.1f} mm",
        badge_color=ACCENT_CYAN,
        header_h=ctx.header_h,
    )
    x_mid = 0.5 * float(ctx.bmin[0] + ctx.bmax[0])
    y_mid = 0.5 * float(ctx.bmin[1] + ctx.bmax[1])
    z_height = max(float(ctx.ext[2]), 1e-4)
    z_max_mm = float(ctx.bmax[2])
    if z_height <= 0.6:
        z_low = ctx.z_min_mm + z_height * 0.25
        z_high = ctx.z_min_mm + z_height * 0.60
    else:
        z_low = min(z_max_mm - 0.05, ctx.z_min_mm + max(0.3, z_height * 0.25))
        z_high = min(z_max_mm - 0.05, ctx.z_min_mm + max(0.5, z_height * 0.55))

    sec_x = slice_plane_to_shapely(ctx.mesh, manifold, axis="x", value=x_mid)
    sec_y = slice_plane_to_shapely(ctx.mesh, manifold, axis="y", value=y_mid)
    sec_z1 = slice_plane_to_shapely(ctx.mesh, manifold, axis="z", value=z_low)
    sec_z2 = slice_plane_to_shapely(ctx.mesh, manifold, axis="z", value=z_high)

    wall_legend = f"Red <{ctx.wall_hard_fail_mm:.2f} | Amb <{ctx.wall_warn_mm:.2f}"
    sec_specs = (
        (
            f"X-MID SECTION (YZ @ X={x_mid:.1f} mm)",
            sec_x,
            "Y",
            "Z",
            (float(ctx.bmin[1]), float(ctx.bmin[2]), float(ctx.bmax[1]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"Y-MID SECTION (XZ @ Y={y_mid:.1f} mm)",
            sec_y,
            "X",
            "Z",
            (float(ctx.bmin[0]), float(ctx.bmin[2]), float(ctx.bmax[0]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={z_low:.2f} mm (25%)",
            sec_z1,
            "X",
            "Y",
            (float(ctx.bmin[0]), float(ctx.bmin[1]), float(ctx.bmax[0]), float(ctx.bmax[1])),
            "XY Wall Check",
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={z_high:.2f} mm (55%)",
            sec_z2,
            "X",
            "Y",
            (float(ctx.bmin[0]), float(ctx.bmin[1]), float(ctx.bmax[0]), float(ctx.bmax[1])),
            f"Target >= {ctx.wall_target_mm:.1f} mm",
        ),
    )
    for idx, (lbl, geom, h_lbl, v_lbl, bounds_hint, sub) in enumerate(sec_specs):
        panel = render_2d_section_panel(
            geom,
            width=ctx.inner_w,
            height=ctx.inner_h,
            axis_h_label=h_lbl,
            axis_v_label=v_lbl,
            bounds_hint=bounds_hint,
            highlight_walls=True,
            wall_target_mm=ctx.wall_target_mm,
            wall_hard_fail_mm=ctx.wall_hard_fail_mm,
            wall_warn_mm=ctx.wall_warn_mm,
        )
        paste_panel(sheet3, panel, ctx.boxes[idx], label=lbl, sublabel=sub)
    return sheet3


def _compose_sheet4_printability(
    ctx: _SheetContext, manifold: manifold3d.Manifold | None
) -> Image.Image:
    qa_status = ctx.qa_report.status.upper() if ctx.qa_report is not None else "NO QA"
    qa_badge_col = (
        ACCENT_EMERALD
        if qa_status == "PASS"
        else (ACCENT_AMBER if qa_status in {"WARN", "NO QA"} else ACCENT_RED)
    )
    sheet4 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    draw_header(
        sheet4,
        title="SHEET 4 / 4 — PRINTABILITY, OVERHANG HEATMAP & QA STATUS",
        subtitle=ctx.meta_sub,
        badge_text=f"QA: {qa_status}",
        badge_color=qa_badge_col,
        header_h=ctx.header_h,
    )

    r_oh1, u_oh1, c_oh1 = compute_camera_basis(
        STUDIO_OVERHANG_AZIMUTH_DEG, STUDIO_OVERHANG_ELEVATION_DEG
    )
    if ctx.pw_captures is not None and "overhang" in ctx.pw_captures:
        oh_top_img = ctx.pw_captures["overhang"].copy()
    else:
        oh_top_img = rasterize_mesh_view(
            ctx.verts,
            ctx.tris,
            width=ctx.inner_w,
            height=ctx.inner_h,
            right=r_oh1,
            up=u_oh1,
            cam_dir=c_oh1,
            color_mode="overhang",
            material=ctx.material,
            safe_angle_deg=ctx.safe_deg,
            warn_max_angle_deg=ctx.warn_deg,
            z_min_mm=ctx.z_min_mm,
        ).image
    paste_panel(
        sheet4,
        oh_top_img,
        ctx.boxes[0],
        label="BED-AWARE OVERHANG HEATMAP — FRONT ISO",
        sublabel=(
            f"Safe <={ctx.safe_deg:.0f}° | Warn {ctx.safe_deg:.0f}-{ctx.warn_deg:.0f}° | "
            f"Red >{ctx.warn_deg:.0f}°"
        ),
    )

    r_oh2, u_oh2, c_oh2 = compute_camera_basis(35.0, -32.0)
    oh_bot_img = rasterize_mesh_view(
        ctx.verts,
        ctx.tris,
        width=ctx.inner_w,
        height=ctx.inner_h,
        right=r_oh2,
        up=u_oh2,
        cam_dir=c_oh2,
        color_mode="overhang",
        material=ctx.material,
        safe_angle_deg=ctx.safe_deg,
        warn_max_angle_deg=ctx.warn_deg,
        z_min_mm=ctx.z_min_mm,
    ).image
    paste_panel(
        sheet4,
        oh_bot_img,
        ctx.boxes[1],
        label="BED-AWARE OVERHANG HEATMAP — UNDERSIDE ISO",
        sublabel=f"Emerald: Bed Z<={BED_FOOTPRINT_Z_MAX_MM:.2f} mm",
    )

    bx, by, _ = ctx.profile.build_volume_mm
    plate_label = ctx.profile.plate_type.replace("_", " ").title()
    foot_panel = render_bed_footprint_panel(
        ctx.mesh,
        manifold,
        ctx.qa_report,
        profile=ctx.profile,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    paste_panel(
        sheet4,
        foot_panel,
        ctx.boxes[2],
        label="BUILD PLATE FOOTPRINT & CoM MAP",
        sublabel=f"{bx:g}×{by:g} mm {plate_label}",
    )

    qa_panel = render_qa_metrics_panel(
        ctx.mesh,
        ctx.qa_report,
        material=ctx.material,
        profile=ctx.profile,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    paste_panel(
        sheet4,
        qa_panel,
        ctx.boxes[3],
        label="TIER 1 QA METRICS & PRINTABILITY GATE",
        sublabel=f"Status: {qa_status}",
    )
    return sheet4


def generate_render_pack_for_iteration_dir(
    iter_dir: Path | str,
    iteration: str = "v001",
    *,
    project_id: str | None = None,
    project_dir: Path | None = None,
    repo_root: Path | None = None,
    model_path: Path | str | None = None,
    material: str | None = None,
    qa_report: GeometryQAReport | None = None,
    asset_base_url: str | None = None,
    studio_html_path: Path | str | None = None,
    backend: Literal["auto", "playwright", "python"] = "auto",
    sheet_width_px: int = 1600,
    sheet_height_px: int = 1000,
    playwright_timeout_s: int = 45,
) -> RenderPackManifest:
    """Generate the 4 diagnostic PNG sheets inside ``<iter_dir>/renders/``."""
    resolved_iter = Path(iter_dir).resolve()
    if not resolved_iter.is_dir():
        raise FileNotFoundError(f"Iteration directory does not exist: {resolved_iter}")

    if project_dir is not None and (project_dir / ProjectFiles.STATE).is_file():
        assert_path_unlocked(
            resolved_iter / IterationFiles.RENDERS_DIR,
            project_dir=project_dir,
        )

    resolved_root = (
        Path(repo_root).expanduser().resolve() if repo_root is not None else resolve_repo_root()
    )
    model_file = _resolve_iteration_model(resolved_iter, model_path)
    mesh = load_mesh_cad_mm(model_file, process=False)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.faces, dtype=np.int64)
    if not np.all(np.isfinite(verts)):
        raise ValueError(f"Mesh contains non-finite (NaN/Inf) vertices: {model_file}")
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    ext = bmax - bmin
    z_min_mm = float(bmin[2])

    resolved_qa = qa_report if qa_report is not None else _load_optional_qa(resolved_iter)
    resolved_mat = normalize_material_id(
        material
        or (resolved_qa.material if resolved_qa is not None else None)
        or _load_optional_material(resolved_iter)
    )
    cal = load_calibration_profile(repo_root=resolved_root)
    try:
        safe_deg, warn_deg = get_overhang_thresholds(resolved_mat, profile=cal)
        wall_target_mm = get_min_wall_mm(resolved_mat, profile=cal)
    except KeyError:
        safe_deg, warn_deg = (OVERHANG_PLA_SAFE_DEG, OVERHANG_PLA_WARN_MAX_DEG)
        wall_target_mm = WALL_TARGET_PLA_MM
    wall_hard_fail_mm, wall_warn_mm = resolve_wall_thresholds_mm(cal)

    header_h = _SHEET_HEADER_H
    pad = _SHEET_PAD
    w = max(960, sheet_width_px)
    h = max(640, sheet_height_px)
    col_w = (w - 3 * pad) // 2
    row_h = (h - header_h - 3 * pad) // 2
    inner_w = col_w - 4
    inner_h = row_h - 34

    pw_captures: dict[str, Image.Image] | None = None
    if backend in {"auto", "playwright"}:
        if project_id is None:
            if backend == "playwright":
                raise RuntimeError(
                    "Playwright render backend requires project_id so 3D Studio can fetch "
                    "iteration artifacts from the loopback asset server."
                )
        else:
            html_path = (
                Path(studio_html_path).expanduser().resolve()
                if studio_html_path is not None
                else get_studio_html_path(resolved_root)
            )
            asset_root = resolved_root
            if project_dir is not None:
                resolved_proj = project_dir.resolve()
                if resolved_proj.parent.name == "projects":
                    asset_root = resolved_proj.parent.parent
                else:
                    for anc in resolved_proj.parents:
                        if anc.name == "projects":
                            asset_root = anc.parent
                            break
            studio_dir = (
                resolved_root / "studio"
                if (resolved_root / "studio" / CAPTURE_SCRIPT_REL_PATH).is_file()
                else resolve_repo_root() / "studio"
            )
            pw_captures = try_playwright_captures(
                repo_root=asset_root,
                studio_dir=studio_dir,
                project_id=project_id,
                iteration=iteration,
                material=resolved_mat,
                asset_base_url=asset_base_url,
                studio_html_path=html_path,
                viewport_width=inner_w,
                viewport_height=inner_h,
                timeout_s=playwright_timeout_s,
            )
            if backend == "playwright" and pw_captures is None:
                raise RuntimeError(
                    "Playwright render backend requested but studio/dist/index.html or "
                    "Playwright Chromium capture failed."
                )

    renderer_tag: Literal["playwright_studio", "python_fallback"] = (
        "playwright_studio" if pw_captures is not None else "python_fallback"
    )

    renders_dir = resolved_iter / IterationFiles.RENDERS_DIR
    renders_dir.mkdir(parents=True, exist_ok=True)

    boxes = (
        (pad, header_h + pad, pad + col_w, header_h + pad + row_h),
        (2 * pad + col_w, header_h + pad, 2 * pad + 2 * col_w, header_h + pad + row_h),
        (pad, header_h + 2 * pad + row_h, pad + col_w, header_h + 2 * pad + 2 * row_h),
        (
            2 * pad + col_w,
            header_h + 2 * pad + row_h,
            2 * pad + 2 * col_w,
            header_h + 2 * pad + 2 * row_h,
        ),
    )

    manifold = build_manifold_safe(mesh)
    proj_label = project_id or resolved_iter.name
    if resolved_qa is not None:
        vol_cm3 = resolved_qa.volume_cm3
    elif manifold is not None:
        vol_cm3 = round(max(0.0, float(manifold.volume())) / 1000.0, 4)
    elif mesh.is_watertight:
        vol_cm3 = round(abs(float(mesh.volume)) / 1000.0, 4)
    else:
        vol_cm3 = 0.0
    meta_sub = (
        f"Project: {proj_label}  |  Iter: {iteration}  |  Material: {resolved_mat}  |  "
        f"BBox: {ext[0]:.1f}×{ext[1]:.1f}×{ext[2]:.1f} mm  |  Vol: {vol_cm3:.2f} cm³  |  "
        f"Tris: {len(tris):,}  |  Backend: {renderer_tag}"
    )

    ctx = _SheetContext(
        mesh=mesh,
        verts=verts,
        tris=tris,
        bmin=bmin,
        bmax=bmax,
        ext=ext,
        z_min_mm=z_min_mm,
        vol_cm3=vol_cm3,
        material=resolved_mat,
        profile=cal,
        qa_report=resolved_qa,
        safe_deg=safe_deg,
        warn_deg=warn_deg,
        wall_target_mm=wall_target_mm,
        wall_hard_fail_mm=wall_hard_fail_mm,
        wall_warn_mm=wall_warn_mm,
        width=w,
        height=h,
        header_h=header_h,
        inner_w=inner_w,
        inner_h=inner_h,
        boxes=boxes,
        meta_sub=meta_sub,
        pw_captures=pw_captures,
    )

    sheets_to_save: Sequence[tuple[str, Image.Image]] = (
        (IterationFiles.SHEET1_ISO, _compose_sheet1_iso(ctx)),
        (IterationFiles.SHEET2_ORTHO_DIMS, _compose_sheet2_ortho(ctx)),
        (IterationFiles.SHEET3_SECTIONS, _compose_sheet3_sections(ctx, manifold)),
        (IterationFiles.SHEET4_PRINTABILITY, _compose_sheet4_printability(ctx, manifold)),
    )

    artifacts: list[RenderSheetArtifact] = []
    for filename, sheet_img in sheets_to_save:
        out_path = renders_dir / filename
        sw, sh, digest = _save_sheet(sheet_img, out_path)
        if project_dir is not None and out_path.is_relative_to(project_dir.resolve()):
            rel_path = str(out_path.relative_to(project_dir.resolve()))
        else:
            rel_path = f"{IterationFiles.RENDERS_DIR}/{filename}"
        artifacts.append(
            RenderSheetArtifact(
                name=filename,
                rel_path=rel_path,
                sha256=digest,
                width_px=sw,
                height_px=sh,
                renderer=renderer_tag,
            )
        )

    return RenderPackManifest(iteration=iteration, sheets=artifacts)


def generate_render_pack(
    project_dir: Path | str,
    iteration: str,
    *,
    model_path: Path | str | None = None,
    material: str | None = None,
    qa_report: GeometryQAReport | None = None,
    asset_base_url: str | None = None,
    studio_html_path: Path | str | None = None,
    repo_root: Path | None = None,
    backend: Literal["auto", "playwright", "python"] = "auto",
    sheet_width_px: int = 1600,
    sheet_height_px: int = 1000,
    playwright_timeout_s: int = 45,
) -> RenderPackManifest:
    """Generate the 4 diagnostic PNG sheets for ``projects/<id>/iterations/<iteration>/``."""
    resolved_project = Path(project_dir).resolve()
    iter_dir = get_iteration_dir(resolved_project, iteration)
    return generate_render_pack_for_iteration_dir(
        iter_dir,
        iteration=iteration,
        project_id=resolved_project.name,
        project_dir=resolved_project,
        repo_root=repo_root,
        model_path=model_path,
        material=material,
        qa_report=qa_report,
        asset_base_url=asset_base_url,
        studio_html_path=studio_html_path,
        backend=backend,
        sheet_width_px=sheet_width_px,
        sheet_height_px=sheet_height_px,
        playwright_timeout_s=playwright_timeout_s,
    )


__all__ = [
    "RENDER_SHEET_NAMES",
    "generate_render_pack",
    "generate_render_pack_for_iteration_dir",
]
