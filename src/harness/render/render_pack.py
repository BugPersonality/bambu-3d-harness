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

import io
import json
import math
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import manifold3d
import numpy as np
import trimesh
from PIL import Image
from pydantic import ValidationError
from shapely.geometry.base import BaseGeometry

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
from harness.io_atomic import atomic_write_bytes, atomic_write_text, sha256_bytes, sha256_file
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
    format_mm,
    normalize_zero,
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
    RasterViewResult,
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

SHEET5_TARGETED_SLICES: Final[str] = "sheet5_targeted_slices.png"
RENDER_MANIFEST_FILENAME: Final[str] = "render_manifest.json"
_MAX_EXTRA_SLICES: Final[int] = 16

_SHEET_HEADER_H: Final[int] = 72
_SHEET_PAD: Final[int] = 16


@dataclass(frozen=True)
class ExtraSliceSpec:
    """Validated targeted cross-section plane specification for Sheet 5."""

    axis: Literal["x", "y", "z"]
    pos_mm: float
    label: str = ""


def _normalize_extra_slices(
    extra_slices: Sequence[Mapping[str, Any]] | None,
) -> list[ExtraSliceSpec]:
    """Validate and normalize optional targeted cross-section definitions."""
    if not extra_slices:
        return []
    if len(extra_slices) > _MAX_EXTRA_SLICES:
        raise ValueError(
            f"extra_slices supports at most {_MAX_EXTRA_SLICES} slices, got {len(extra_slices)}"
        )
    normalized: list[ExtraSliceSpec] = []
    for idx, item in enumerate(extra_slices):
        if not isinstance(item, Mapping):
            raise ValueError(f"extra_slices[{idx}] must be a mapping with axis and pos_mm")
        raw_axis = str(item.get("axis", "")).strip().lower()
        if raw_axis not in {"x", "y", "z"}:
            raise ValueError(
                f"extra_slices[{idx}].axis must be 'x', 'y', or 'z'; got {item.get('axis')!r}"
            )
        raw_pos = item.get("pos_mm")
        if isinstance(raw_pos, bool) or not isinstance(raw_pos, (int, float)):
            raise ValueError(
                f"extra_slices[{idx}].pos_mm must be a finite number; got {raw_pos!r}"
            )
        pos_mm = float(raw_pos)
        if not math.isfinite(pos_mm):
            raise ValueError(
                f"extra_slices[{idx}].pos_mm must be finite; got {raw_pos!r}"
            )
        pos_mm = normalize_zero(pos_mm)
        label = str(item.get("label", "") or "").strip()
        axis_lit: Literal["x", "y", "z"] = (
            "x" if raw_axis == "x" else ("y" if raw_axis == "y" else "z")
        )
        normalized.append(ExtraSliceSpec(axis=axis_lit, pos_mm=pos_mm, label=label))
    return normalized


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


def _encode_sheet_png(img: Image.Image) -> tuple[int, int, bytes, str]:
    """Encode a PIL sheet image into PNG bytes and compute its SHA-256 digest."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()
    return img.width, img.height, png_bytes, sha256_bytes(png_bytes)


def _save_sheet(img: Image.Image, path: Path) -> tuple[int, int, str]:
    width, height, png_bytes, digest = _encode_sheet_png(img)
    atomic_write_bytes(path, png_bytes)
    return width, height, digest


def _sheet_rel_path(out_path: Path, filename: str, project_dir: Path | None) -> str:
    if project_dir is not None and out_path.is_relative_to(project_dir.resolve()):
        return str(out_path.relative_to(project_dir.resolve()))
    return f"{IterationFiles.RENDERS_DIR}/{filename}"


def _try_load_reusable_base_sheets(
    renders_dir: Path,
    *,
    iteration: str,
    model_sha256: str | None,
    project_dir: Path | None,
) -> tuple[list[RenderSheetArtifact], Literal["playwright_studio", "python_fallback"]] | None:
    """Return verified existing base 4-sheet artifacts when bound to ``model_sha256``."""
    if model_sha256 is None:
        return None
    manifest_path = renders_dir / RENDER_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(disk, dict):
        return None
    if disk.get("iteration") != iteration or disk.get("model_sha256") != model_sha256:
        return None

    raw_renderer = disk.get("renderer")
    if raw_renderer not in {"playwright_studio", "python_fallback"}:
        return None
    disk_renderer: Literal["playwright_studio", "python_fallback"] = raw_renderer

    disk_sheets = disk.get("sheets")
    if not isinstance(disk_sheets, dict):
        return None

    base_artifacts: list[RenderSheetArtifact] = []
    for filename in RENDER_SHEET_NAMES:
        out_path = renders_dir / filename
        sheet_key = f"{IterationFiles.RENDERS_DIR}/{filename}"
        expected_sha = disk_sheets.get(sheet_key)
        if not isinstance(expected_sha, str) or not out_path.is_file():
            return None
        try:
            actual_sha = sha256_file(out_path)
            if actual_sha != expected_sha:
                return None
            with Image.open(out_path) as im:
                if im.format != "PNG":
                    return None
                sw, sh = im.size
                if sw <= 0 or sh <= 0:
                    return None
        except (OSError, ValueError):
            return None
        base_artifacts.append(
            RenderSheetArtifact(
                name=filename,
                rel_path=_sheet_rel_path(out_path, filename, project_dir),
                sha256=actual_sha,
                width_px=int(sw),
                height_px=int(sh),
                renderer=disk_renderer,
            )
        )
    return base_artifacts, disk_renderer


def _write_render_manifest_disk(
    renders_dir: Path,
    *,
    manifest: RenderPackManifest,
    renderer_tag: Literal["playwright_studio", "python_fallback"],
    model_sha256: str | None,
    normalized_slices: Sequence[ExtraSliceSpec],
) -> None:
    manifest_disk: dict[str, Any] = {
        "iteration": manifest.iteration,
        "generated_at": manifest.generated_at.isoformat(),
        "renderer": renderer_tag,
        "model_sha256": model_sha256,
        "sheets": {
            f"{IterationFiles.RENDERS_DIR}/{art.name}": art.sha256 for art in manifest.sheets
        },
        "extra_slices": [
            {"axis": spec.axis, "pos_mm": spec.pos_mm, "label": spec.label}
            for spec in normalized_slices
        ],
    }
    atomic_write_text(
        renders_dir / RENDER_MANIFEST_FILENAME,
        json.dumps(manifest_disk, indent=2) + "\n",
    )


def _resolve_playwright_paths(
    resolved_root: Path,
    project_dir: Path | None,
    studio_html_path: Path | str | None,
) -> tuple[Path, Path, Path]:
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
    return asset_root, studio_dir, html_path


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
            f"X-MID SECTION (YZ @ X={format_mm(x_mid, 1)} mm)",
            sec_x,
            "Y",
            "Z",
            (float(ctx.bmin[1]), float(ctx.bmin[2]), float(ctx.bmax[1]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"Y-MID SECTION (XZ @ Y={format_mm(y_mid, 1)} mm)",
            sec_y,
            "X",
            "Z",
            (float(ctx.bmin[0]), float(ctx.bmin[2]), float(ctx.bmax[0]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={format_mm(z_low, 2)} mm (25%)",
            sec_z1,
            "X",
            "Y",
            (float(ctx.bmin[0]), float(ctx.bmin[1]), float(ctx.bmax[0]), float(ctx.bmax[1])),
            "XY Wall Check",
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={format_mm(z_high, 2)} mm (55%)",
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


def _compose_sheet5_targeted_slices(
    ctx: _SheetContext,
    manifold: manifold3d.Manifold | None,
    extra_slices: Sequence[ExtraSliceSpec],
    *,
    pre_sliced_geoms: Sequence[BaseGeometry] | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> Image.Image:
    """Compose targeted cross-section panels requested for OCCLUDED / deep inspection."""
    sheet5 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
    count = len(extra_slices)
    draw_header(
        sheet5,
        title="SHEET 5 — TARGETED CROSS-SECTIONS",
        subtitle=ctx.meta_sub,
        badge_text=f"{count} TARGETED SLICE{'S' if count != 1 else ''}",
        badge_color=ACCENT_CYAN,
        header_h=ctx.header_h,
    )

    if count == 1:
        cols, rows = 1, 1
    elif count == 2:
        cols, rows = 2, 1
    elif count <= 4:
        cols, rows = 2, 2
    elif count <= 6:
        cols, rows = 3, 2
    else:
        cols = math.ceil(math.sqrt(count))
        rows = math.ceil(count / cols)

    pad = _SHEET_PAD
    col_w = (ctx.width - (cols + 1) * pad) // cols
    row_h = (ctx.height - ctx.header_h - (rows + 1) * pad) // rows
    inner_w = max(120, col_w - 4)
    inner_h = max(90, row_h - 34)
    wall_legend = f"Red <{ctx.wall_hard_fail_mm:.2f} | Amb <{ctx.wall_warn_mm:.2f}"

    # Slice sequentially via manifold3d before optional parallel 2D Shapely/Pillow rendering
    geoms: list[BaseGeometry] = (
        list(pre_sliced_geoms)
        if pre_sliced_geoms is not None
        else [
            slice_plane_to_shapely(ctx.mesh, manifold, axis=spec.axis, value=spec.pos_mm)
            for spec in extra_slices
        ]
    )

    panel_specs: list[
        tuple[
            tuple[int, int, int, int],
            str,
            BaseGeometry,
            str,
            str,
            tuple[float, float, float, float],
        ]
    ] = []
    for idx, (spec, geom) in enumerate(zip(extra_slices, geoms, strict=True)):
        row = idx // cols
        col = idx % cols
        x0 = pad + col * (col_w + pad)
        y0 = ctx.header_h + pad + row * (row_h + pad)
        box = (x0, y0, x0 + col_w, y0 + row_h)

        if spec.axis == "x":
            h_lbl, v_lbl, plane_tag = "Y", "Z", "YZ"
            bounds_hint = (
                float(ctx.bmin[1]),
                float(ctx.bmin[2]),
                float(ctx.bmax[1]),
                float(ctx.bmax[2]),
            )
        elif spec.axis == "y":
            h_lbl, v_lbl, plane_tag = "X", "Z", "XZ"
            bounds_hint = (
                float(ctx.bmin[0]),
                float(ctx.bmin[2]),
                float(ctx.bmax[0]),
                float(ctx.bmax[2]),
            )
        else:
            h_lbl, v_lbl, plane_tag = "X", "Y", "XY"
            bounds_hint = (
                float(ctx.bmin[0]),
                float(ctx.bmin[1]),
                float(ctx.bmax[0]),
                float(ctx.bmax[1]),
            )

        coord_str = f"{spec.axis.upper()}={format_mm(spec.pos_mm, 2)} mm"
        if spec.label:
            short_lbl = spec.label if len(spec.label) <= 32 else spec.label[:29] + "..."
            title = f"{short_lbl.upper()} ({plane_tag} @ {coord_str})"
        else:
            title = f"TARGETED {spec.axis.upper()}-SLICE ({plane_tag} @ {coord_str})"

        panel_specs.append((box, title, geom, h_lbl, v_lbl, bounds_hint))

    def _render_one(
        item: tuple[
            tuple[int, int, int, int],
            str,
            BaseGeometry,
            str,
            str,
            tuple[float, float, float, float],
        ],
    ) -> Image.Image:
        _, _, geom, h_lbl, v_lbl, bounds_hint = item
        return render_2d_section_panel(
            geom,
            width=inner_w,
            height=inner_h,
            axis_h_label=h_lbl,
            axis_v_label=v_lbl,
            bounds_hint=bounds_hint,
            highlight_walls=True,
            wall_target_mm=ctx.wall_target_mm,
            wall_hard_fail_mm=ctx.wall_hard_fail_mm,
            wall_warn_mm=ctx.wall_warn_mm,
        )

    if executor is not None and len(panel_specs) > 1:
        panel_futs = [executor.submit(_render_one, item) for item in panel_specs]
        rendered_panels = [fut.result() for fut in panel_futs]
    else:
        rendered_panels = [_render_one(item) for item in panel_specs]

    for (box, title, *_), panel in zip(panel_specs, rendered_panels, strict=True):
        paste_panel(sheet5, panel, box, label=title, sublabel=wall_legend)
    return sheet5


def _compose_all_sheets_parallel(
    ctx: _SheetContext,
    manifold: manifold3d.Manifold | None,
    *,
    pw_future: Future[dict[str, Image.Image] | None] | None,
    backend: Literal["auto", "playwright", "python"],
    normalized_slices: Sequence[ExtraSliceSpec],
    proj_label: str,
    iteration: str,
    pool: ThreadPoolExecutor,
) -> tuple[
    list[tuple[str, Image.Image]],
    Literal["playwright_studio", "python_fallback"],
]:
    """Compose diagnostic sheets in parallel while serializing all ``manifold3d`` slicing."""
    iso_specs: tuple[tuple[str, float, float, str | None], ...] = (
        (
            f"FRONT-RIGHT ISO ({STUDIO_FRONT_RIGHT_AZIMUTH_DEG:g}° / +35°)",
            STUDIO_FRONT_RIGHT_AZIMUTH_DEG,
            STUDIO_FRONT_RIGHT_ELEVATION_DEG,
            "iso",
        ),
        ("BACK-LEFT ISO (135° / +35°)", 135.0, 35.264, None),
        ("FRONT-LEFT ISO (225° / +30°)", 225.0, 30.0, None),
        ("UNDERSIDE ISO (-35° / -30°)", -35.0, -30.0, None),
    )
    iso_bases = [compute_camera_basis(az, el) for _, az, el, _ in iso_specs]

    max_ortho_h = max(float(ctx.ext[0]), float(ctx.ext[1]), 1.0)
    max_ortho_v = max(float(ctx.ext[1]), float(ctx.ext[2]), 1.0)
    shared_scale = min(
        (ctx.inner_w * 0.68) / max_ortho_h,
        (ctx.inner_h * 0.68) / max_ortho_v,
    )
    ortho_specs: tuple[tuple[str, np.ndarray, np.ndarray, np.ndarray, str, str], ...] = (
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
    )
    oh_top_basis = compute_camera_basis(STUDIO_OVERHANG_AZIMUTH_DEG, STUDIO_OVERHANG_ELEVATION_DEG)
    oh_bot_basis = compute_camera_basis(35.0, -32.0)

    def _raster_iso(idx: int) -> Image.Image:
        r_vec, u_vec, c_vec = iso_bases[idx]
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
        return panel

    def _raster_ortho(
        r_vec: np.ndarray, u_vec: np.ndarray, c_vec: np.ndarray, h_lbl: str, v_lbl: str
    ) -> Image.Image:
        res: RasterViewResult = rasterize_mesh_view(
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
        return panel

    def _raster_overhang(basis: tuple[np.ndarray, np.ndarray, np.ndarray]) -> Image.Image:
        r_vec, u_vec, c_vec = basis
        return rasterize_mesh_view(
            ctx.verts,
            ctx.tris,
            width=ctx.inner_w,
            height=ctx.inner_h,
            right=r_vec,
            up=u_vec,
            cam_dir=c_vec,
            color_mode="overhang",
            material=ctx.material,
            safe_angle_deg=ctx.safe_deg,
            warn_max_angle_deg=ctx.warn_deg,
            z_min_mm=ctx.z_min_mm,
        ).image

    # Submit GIL-free / C-extension panel work to the pool (overlaps with Chromium subprocess
    # if active), while running Python-loop mesh rasterizations sequentially on a single worker
    # to avoid CPython GIL convoy thrashing across large meshes.
    specs_fut = pool.submit(
        render_scale_and_specs_panel,
        ctx.mesh,
        scale_px_per_mm=shared_scale,
        material=ctx.material,
        profile=ctx.profile,
        volume_cm3=ctx.vol_cm3,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    qa_fut = pool.submit(
        render_qa_metrics_panel,
        ctx.mesh,
        ctx.qa_report,
        material=ctx.material,
        profile=ctx.profile,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )

    # Serialize ALL manifold3d slicing strictly on the calling thread (~50 ms, zero C++ races)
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
    foot_panel = render_bed_footprint_panel(
        ctx.mesh,
        manifold,
        ctx.qa_report,
        profile=ctx.profile,
        width=ctx.inner_w,
        height=ctx.inner_h,
    )
    extra_geoms: list[BaseGeometry] = [
        slice_plane_to_shapely(ctx.mesh, manifold, axis=spec.axis, value=spec.pos_mm)
        for spec in normalized_slices
    ]

    # Submit pure-Shapely/Pillow 2D section panel renders to the pool (GEOS releases the GIL)
    wall_legend = f"Red <{ctx.wall_hard_fail_mm:.2f} | Amb <{ctx.wall_warn_mm:.2f}"
    sec_specs = (
        (
            f"X-MID SECTION (YZ @ X={format_mm(x_mid, 1)} mm)",
            sec_x,
            "Y",
            "Z",
            (float(ctx.bmin[1]), float(ctx.bmin[2]), float(ctx.bmax[1]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"Y-MID SECTION (XZ @ Y={format_mm(y_mid, 1)} mm)",
            sec_y,
            "X",
            "Z",
            (float(ctx.bmin[0]), float(ctx.bmin[2]), float(ctx.bmax[0]), float(ctx.bmax[2])),
            wall_legend,
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={format_mm(z_low, 2)} mm (25%)",
            sec_z1,
            "X",
            "Y",
            (float(ctx.bmin[0]), float(ctx.bmin[1]), float(ctx.bmax[0]), float(ctx.bmax[1])),
            "XY Wall Check",
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={format_mm(z_high, 2)} mm (55%)",
            sec_z2,
            "X",
            "Y",
            (float(ctx.bmin[0]), float(ctx.bmin[1]), float(ctx.bmax[0]), float(ctx.bmax[1])),
            f"Target >= {ctx.wall_target_mm:.1f} mm",
        ),
    )
    sec_futs = [
        pool.submit(
            render_2d_section_panel,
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
        for _, geom, h_lbl, v_lbl, bounds_hint, _ in sec_specs
    ]

    # Run all non-Playwright mesh rasterizations cleanly while Chromium + GEOS threads run
    iso_panels: dict[int, Image.Image] = {idx: _raster_iso(idx) for idx in (1, 2, 3)}
    ortho_panels = [
        _raster_ortho(r_vec, u_vec, c_vec, h_lbl, v_lbl)
        for _, r_vec, u_vec, c_vec, h_lbl, v_lbl in ortho_specs
    ]
    oh_bot_img = _raster_overhang(oh_bot_basis)
    oh_top_img: Image.Image | None = None
    if pw_future is None:
        iso_panels[0] = _raster_iso(0)
        oh_top_img = _raster_overhang(oh_top_basis)

    # Resolve Playwright capture future (if launched) and render fallback views only if needed
    pw_captures: dict[str, Image.Image] | None = None
    if pw_future is not None:
        pw_captures = pw_future.result()
        if backend == "playwright" and pw_captures is None:
            raise RuntimeError(
                "Playwright render backend requested but studio/dist/index.html or "
                "Playwright Chromium capture failed."
            )
        if pw_captures is None or "iso" not in pw_captures:
            iso_panels[0] = _raster_iso(0)
        if pw_captures is None or "overhang" not in pw_captures:
            oh_top_img = _raster_overhang(oh_top_basis)

    renderer_tag: Literal["playwright_studio", "python_fallback"] = (
        "playwright_studio" if pw_captures is not None else "python_fallback"
    )
    meta_sub = (
        f"Project: {proj_label}  |  Iter: {iteration}  |  Material: {ctx.material}  |  "
        f"BBox: {ctx.ext[0]:.1f}×{ctx.ext[1]:.1f}×{ctx.ext[2]:.1f} mm  |  "
        f"Vol: {ctx.vol_cm3:.2f} cm³  |  Tris: {len(ctx.tris):,}  |  Backend: {renderer_tag}"
    )

    # Compose the 4 base sheets concurrently across threads (thread-local FreeType fonts)
    def _build_sheet1() -> Image.Image:
        sheet1 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
        draw_header(
            sheet1,
            title="SHEET 1 / 4 — ISOMETRIC HERO VIEWS",
            subtitle=meta_sub,
            badge_text=ctx.material.upper(),
            badge_color=ACCENT_CYAN,
            header_h=ctx.header_h,
        )
        for idx, (lbl, _az, _el, pw_key) in enumerate(iso_specs):
            r_vec, u_vec, _ = iso_bases[idx]
            if pw_captures is not None and pw_key and pw_key in pw_captures:
                panel = pw_captures[pw_key].copy()
                draw_axes_triad(panel, r_vec, u_vec)
                paste_panel(
                    sheet1,
                    panel,
                    ctx.boxes[idx],
                    label=f"FRONT-RIGHT ISO ({STUDIO_FRONT_RIGHT_AZIMUTH_DEG:g}° / +35° WebGL)",
                    sublabel="CAD Z-up",
                )
            else:
                paste_panel(
                    sheet1, iso_panels[idx], ctx.boxes[idx], label=lbl, sublabel="CAD Z-up"
                )
        return sheet1

    def _build_sheet2() -> Image.Image:
        sheet2 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
        draw_header(
            sheet2,
            title="SHEET 2 / 4 — ORTHOGRAPHIC PROJECTIONS & MM DIMENSIONS",
            subtitle=meta_sub,
            badge_text=f"{ctx.ext[0]:.1f}×{ctx.ext[1]:.1f}×{ctx.ext[2]:.1f} mm",
            badge_color=ACCENT_BLUE,
            header_h=ctx.header_h,
        )
        for idx, (lbl, *_rest) in enumerate(ortho_specs):
            paste_panel(sheet2, ortho_panels[idx], ctx.boxes[idx], label=lbl, sublabel="1:1 Ortho")
        paste_panel(
            sheet2,
            specs_fut.result(),
            ctx.boxes[3],
            label="SCALE BAR & COORDINATE VERIFICATION",
            sublabel="Z-up mm",
        )
        return sheet2

    def _build_sheet3() -> Image.Image:
        sheet3 = Image.new("RGB", (ctx.width, ctx.height), BG_CANVAS)
        draw_header(
            sheet3,
            title="SHEET 3 / 4 — CROSS-SECTIONS & WALL-THICKNESS HIGHLIGHTS",
            subtitle=meta_sub,
            badge_text=f"WALL TARGET >= {ctx.wall_target_mm:.1f} mm",
            badge_color=ACCENT_CYAN,
            header_h=ctx.header_h,
        )
        for idx, (lbl, _, _, _, _, sub) in enumerate(sec_specs):
            paste_panel(sheet3, sec_futs[idx].result(), ctx.boxes[idx], label=lbl, sublabel=sub)
        return sheet3

    def _build_sheet4() -> Image.Image:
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
            subtitle=meta_sub,
            badge_text=f"QA: {qa_status}",
            badge_color=qa_badge_col,
            header_h=ctx.header_h,
        )
        if pw_captures is not None and "overhang" in pw_captures:
            resolved_oh_top = pw_captures["overhang"].copy()
        else:
            assert oh_top_img is not None
            resolved_oh_top = oh_top_img
        paste_panel(
            sheet4,
            resolved_oh_top,
            ctx.boxes[0],
            label="BED-AWARE OVERHANG HEATMAP — FRONT ISO",
            sublabel=(
                f"Safe <={ctx.safe_deg:.0f}° | Warn {ctx.safe_deg:.0f}-{ctx.warn_deg:.0f}° | "
                f"Red >{ctx.warn_deg:.0f}°"
            ),
        )
        paste_panel(
            sheet4,
            oh_bot_img,
            ctx.boxes[1],
            label="BED-AWARE OVERHANG HEATMAP — UNDERSIDE ISO",
            sublabel=f"Emerald: Bed Z<={BED_FOOTPRINT_Z_MAX_MM:.2f} mm",
        )
        bx, by, _ = ctx.profile.build_volume_mm
        plate_label = ctx.profile.plate_type.replace("_", " ").title()
        paste_panel(
            sheet4,
            foot_panel,
            ctx.boxes[2],
            label="BUILD PLATE FOOTPRINT & CoM MAP",
            sublabel=f"{bx:g}×{by:g} mm {plate_label}",
        )
        paste_panel(
            sheet4,
            qa_fut.result(),
            ctx.boxes[3],
            label="TIER 1 QA METRICS & PRINTABILITY GATE",
            sublabel=f"Status: {qa_status}",
        )
        return sheet4

    s1_fut = pool.submit(_build_sheet1)
    s2_fut = pool.submit(_build_sheet2)
    s3_fut = pool.submit(_build_sheet3)
    s4_fut = pool.submit(_build_sheet4)
    sheets_to_save: list[tuple[str, Image.Image]] = [
        (IterationFiles.SHEET1_ISO, s1_fut.result()),
        (IterationFiles.SHEET2_ORTHO_DIMS, s2_fut.result()),
        (IterationFiles.SHEET3_SECTIONS, s3_fut.result()),
        (IterationFiles.SHEET4_PRINTABILITY, s4_fut.result()),
    ]
    if normalized_slices:
        ctx_with_meta = _SheetContext(
            mesh=ctx.mesh,
            verts=ctx.verts,
            tris=ctx.tris,
            bmin=ctx.bmin,
            bmax=ctx.bmax,
            ext=ctx.ext,
            z_min_mm=ctx.z_min_mm,
            vol_cm3=ctx.vol_cm3,
            material=ctx.material,
            profile=ctx.profile,
            qa_report=ctx.qa_report,
            safe_deg=ctx.safe_deg,
            warn_deg=ctx.warn_deg,
            wall_target_mm=ctx.wall_target_mm,
            wall_hard_fail_mm=ctx.wall_hard_fail_mm,
            wall_warn_mm=ctx.wall_warn_mm,
            width=ctx.width,
            height=ctx.height,
            header_h=ctx.header_h,
            inner_w=ctx.inner_w,
            inner_h=ctx.inner_h,
            boxes=ctx.boxes,
            meta_sub=meta_sub,
            pw_captures=pw_captures,
        )
        sheets_to_save.append(
            (
                SHEET5_TARGETED_SLICES,
                _compose_sheet5_targeted_slices(
                    ctx_with_meta,
                    manifold,
                    normalized_slices,
                    pre_sliced_geoms=extra_geoms,
                    executor=pool,
                ),
            )
        )
    return sheets_to_save, renderer_tag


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
    extra_slices: Sequence[Mapping[str, Any]] | None = None,
    slices_only: bool = False,
) -> RenderPackManifest:
    """Generate diagnostic PNG sheets and ``render_manifest.json`` inside ``renders/``."""
    resolved_iter = Path(iter_dir).resolve()
    if not resolved_iter.is_dir():
        raise FileNotFoundError(f"Iteration directory does not exist: {resolved_iter}")

    normalized_slices = _normalize_extra_slices(extra_slices)
    if slices_only and not normalized_slices:
        raise ValueError("slices_only=True requires a non-empty extra_slices list")

    if project_dir is not None and (project_dir / ProjectFiles.STATE).is_file():
        assert_path_unlocked(
            resolved_iter / IterationFiles.RENDERS_DIR,
            project_dir=project_dir,
        )

    resolved_root = (
        Path(repo_root).expanduser().resolve() if repo_root is not None else resolve_repo_root()
    )
    model_file = _resolve_iteration_model(resolved_iter, model_path)
    model_sha256: str | None = sha256_file(model_file) if model_file.is_file() else None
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

    renders_dir = resolved_iter / IterationFiles.RENDERS_DIR
    renders_dir.mkdir(parents=True, exist_ok=True)
    proj_label = project_id or resolved_iter.name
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

    # Incremental fast path: when extra_slices is requested and all 4 base sheets +
    # render_manifest.json already exist for this exact model_sha256, skip Playwright
    # and sheets 1-4 and render ONLY sheet5_targeted_slices.png (< 1 s).
    reusable_base = (
        _try_load_reusable_base_sheets(
            renders_dir,
            iteration=iteration,
            model_sha256=model_sha256,
            project_dir=project_dir,
        )
        if normalized_slices
        else None
    )
    use_incremental_fast_path = reusable_base is not None and (
        slices_only or backend != "playwright" or reusable_base[1] == "playwright_studio"
    )
    if use_incremental_fast_path and reusable_base is not None:
        base_artifacts, base_renderer = reusable_base
        manifold = build_manifold_safe(mesh)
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
            f"Tris: {len(tris):,}  |  Backend: {base_renderer}"
        )
        ctx_s5 = _SheetContext(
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
            pw_captures=None,
        )
        max_workers = max(2, min(4, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            sheet5_img = _compose_sheet5_targeted_slices(
                ctx_s5,
                manifold,
                normalized_slices,
                executor=pool if len(normalized_slices) > 1 else None,
            )
        out_path = renders_dir / SHEET5_TARGETED_SLICES
        sw, sh, digest = _save_sheet(sheet5_img, out_path)
        sheet5_art = RenderSheetArtifact(
            name=SHEET5_TARGETED_SLICES,
            rel_path=_sheet_rel_path(out_path, SHEET5_TARGETED_SLICES, project_dir),
            sha256=digest,
            width_px=sw,
            height_px=sh,
            renderer="python_fallback",
        )
        manifest = RenderPackManifest(iteration=iteration, sheets=[*base_artifacts, sheet5_art])
        _write_render_manifest_disk(
            renders_dir,
            manifest=manifest,
            renderer_tag=base_renderer,
            model_sha256=model_sha256,
            normalized_slices=normalized_slices,
        )
        return manifest

    if backend == "playwright" and project_id is None:
        raise RuntimeError(
            "Playwright render backend requires project_id so 3D Studio can fetch "
            "iteration artifacts from the loopback asset server."
        )

    max_workers = max(2, min(6, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pw_future: Future[dict[str, Image.Image] | None] | None = None
        if backend in {"auto", "playwright"} and project_id is not None:
            asset_root, studio_dir, html_path = _resolve_playwright_paths(
                resolved_root, project_dir, studio_html_path
            )
            pw_future = pool.submit(
                try_playwright_captures,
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

        manifold = build_manifold_safe(mesh)
        if resolved_qa is not None:
            vol_cm3 = resolved_qa.volume_cm3
        elif manifold is not None:
            vol_cm3 = round(max(0.0, float(manifold.volume())) / 1000.0, 4)
        elif mesh.is_watertight:
            vol_cm3 = round(abs(float(mesh.volume)) / 1000.0, 4)
        else:
            vol_cm3 = 0.0

        base_ctx = _SheetContext(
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
            meta_sub="",
            pw_captures=None,
        )

        sheets_to_save, renderer_tag = _compose_all_sheets_parallel(
            base_ctx,
            manifold,
            pw_future=pw_future,
            backend=backend,
            normalized_slices=normalized_slices,
            proj_label=proj_label,
            iteration=iteration,
            pool=pool,
        )

        if not normalized_slices:
            stale_sheet5 = renders_dir / SHEET5_TARGETED_SLICES
            if stale_sheet5.is_file():
                stale_sheet5.unlink(missing_ok=True)

        # Encode PNG bytes in parallel, then write atomically in deterministic sheet order
        encoded_futs = [
            (filename, pool.submit(_encode_sheet_png, sheet_img))
            for filename, sheet_img in sheets_to_save
        ]
        encoded_results = [(filename, fut.result()) for filename, fut in encoded_futs]

    artifacts: list[RenderSheetArtifact] = []
    for filename, (sw, sh, png_bytes, digest) in encoded_results:
        out_path = renders_dir / filename
        atomic_write_bytes(out_path, png_bytes)
        artifacts.append(
            RenderSheetArtifact(
                name=filename,
                rel_path=_sheet_rel_path(out_path, filename, project_dir),
                sha256=digest,
                width_px=sw,
                height_px=sh,
                renderer=renderer_tag,
            )
        )

    manifest = RenderPackManifest(iteration=iteration, sheets=artifacts)
    _write_render_manifest_disk(
        renders_dir,
        manifest=manifest,
        renderer_tag=renderer_tag,
        model_sha256=model_sha256,
        normalized_slices=normalized_slices,
    )
    return manifest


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
    extra_slices: Sequence[Mapping[str, Any]] | None = None,
    slices_only: bool = False,
) -> RenderPackManifest:
    """Generate diagnostic PNG sheets & ``render_manifest.json`` for an iteration."""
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
        extra_slices=extra_slices,
        slices_only=slices_only,
    )


__all__ = [
    "RENDER_MANIFEST_FILENAME",
    "RENDER_SHEET_NAMES",
    "SHEET5_TARGETED_SLICES",
    "ExtraSliceSpec",
    "generate_render_pack",
    "generate_render_pack_for_iteration_dir",
]
