"""4-sheet diagnostic PNG Render Pack generator (``src/harness/render/render_pack.py``).

Produces four high-contrast engineering diagnostic PNG sheets in
``iterations/vNNN/renders/`` for independent Tier 3 VLM review:
1. ``sheet1_iso.png`` — Multi-angle isometric hero views + part/material header
2. ``sheet2_ortho_dims.png`` — Top / Front / Right orthographic projections with
   pixel-calibrated Pillow mm dimension callouts and scale bar
3. ``sheet3_sections.png`` — X-mid & Y-mid planar cross-sections plus horizontal
   Z-slices with morphological wall-thickness diagnostics
4. ``sheet4_printability.png`` — Bed-aware overhang heatmap, 256×256 mm P2S build
   plate footprint/CoM/cutter-zone map, and QA status badge + metrics panel

Dual backend:
- Primary (``playwright_studio``): headless Chromium with Metal WebGL rendering
  ``http://127.0.0.1:<port>/studio?mode=render-pack&...`` via
  ``window.__HARNESS_STUDIO__.setView(...)`` + Pillow engineering overlays.
- Fallback (``python_fallback``): pure-Python exact per-pixel NumPy Z-buffer
  shaded rasterizer + ``manifold3d``/``shapely`` cross-sections + Pillow compositing
  so valid, crisp, non-blank 4-sheet PNGs are ALWAYS generated even without GPU/browser.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import manifold3d
import numpy as np
import shapely
import trimesh
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import polygonize

from harness.asset_server import LoopbackAssetServer
from harness.cad_lib.export import gltf_to_cad_points, load_mesh_file
from harness.cad_lib.profiles import (
    get_min_wall_mm,
    get_overhang_thresholds,
    load_calibration_profile,
    normalize_material_id,
)
from harness.config import (
    BED_FOOTPRINT_Z_MAX_MM,
    BUILD_VOLUME_X_MM,
    BUILD_VOLUME_Y_MM,
    BUILD_VOLUME_Z_MM,
    CUTTER_EXCLUSION_X_MM,
    CUTTER_EXCLUSION_Y_MM,
    SAFE_AMS_ENVELOPE_X_MM,
    SAFE_AMS_ENVELOPE_Y_MM,
    SAFE_AMS_ENVELOPE_Z_MM,
    WALL_HARD_FAIL_MM,
    WALL_WARN_MM,
    IterationFiles,
    ProjectFiles,
    get_studio_html_path,
    resolve_repo_root,
)
from harness.contracts import (
    GeometryQAReport,
    IterationParams,
    MaterialId,
    RenderPackManifest,
    RenderSheetArtifact,
)
from harness.guards.lock_guard import assert_path_unlocked
from harness.project import get_iteration_dir, sha256_file

RENDER_SHEET_NAMES: Final[tuple[str, str, str, str]] = (
    IterationFiles.SHEET1_ISO,
    IterationFiles.SHEET2_ORTHO_DIMS,
    IterationFiles.SHEET3_SECTIONS,
    IterationFiles.SHEET4_PRINTABILITY,
)

# Dark engineering studio color palette
_BG_CANVAS: Final[tuple[int, int, int]] = (15, 17, 23)
_BG_PANEL: Final[tuple[int, int, int]] = (22, 26, 36)
_BG_HEADER: Final[tuple[int, int, int]] = (18, 22, 31)
_BORDER_COLOR: Final[tuple[int, int, int]] = (52, 62, 82)
_GRID_COLOR: Final[tuple[int, int, int]] = (36, 43, 58)
_TEXT_PRIMARY: Final[tuple[int, int, int]] = (241, 245, 249)
_TEXT_SECONDARY: Final[tuple[int, int, int]] = (148, 163, 184)
_ACCENT_CYAN: Final[tuple[int, int, int]] = (56, 189, 248)
_ACCENT_EMERALD: Final[tuple[int, int, int]] = (16, 185, 129)
_ACCENT_AMBER: Final[tuple[int, int, int]] = (245, 158, 11)
_ACCENT_RED: Final[tuple[int, int, int]] = (239, 68, 68)
_ACCENT_BLUE: Final[tuple[int, int, int]] = (96, 165, 250)

_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)

_PLAYWRIGHT_CAPTURE_SCRIPT: Final[str] = r"""
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';

const url = process.env.HARNESS_RENDER_URL;
const outDir = process.env.HARNESS_RENDER_OUT;
const views = JSON.parse(process.env.HARNESS_RENDER_VIEWS || '[]');
const viewportW = Number.parseInt(process.env.HARNESS_VIEWPORT_W || '772', 10);
const viewportH = Number.parseInt(process.env.HARNESS_VIEWPORT_H || '406', 10);

if (!url || !outDir) {
  throw new Error('Missing HARNESS_RENDER_URL or HARNESS_RENDER_OUT');
}

const browser = await chromium.launch({
  headless: true,
  args: [
    '--use-angle=metal',
    '--enable-gpu',
    '--ignore-gpu-blocklist',
  ],
});

try {
  const page = await browser.newPage({
    viewport: { width: viewportW, height: viewportH },
    deviceScaleFactor: 1,
  });
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 20000 });
  await page.waitForFunction(() => window.__HARNESS_STUDIO_READY__ === true, { timeout: 20000 });

  for (const view of views) {
    await page.evaluate(async (v) => {
      if (window.__HARNESS_STUDIO__ && typeof window.__HARNESS_STUDIO__.setView === 'function') {
        await window.__HARNESS_STUDIO__.setView(v);
      }
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    }, view);
    const outFile = path.join(outDir, `${view}.png`);
    const canvas = page.locator('canvas').first();
    if ((await canvas.count()) > 0) {
      await canvas.screenshot({ path: outFile });
    } else {
      await page.screenshot({ path: outFile });
    }
  }
} finally {
  await browser.close();
}
"""


@dataclass(frozen=True)
class RasterViewResult:
    """Output of a single orthographic/isometric Z-buffer rasterized view."""

    image: Image.Image
    scale_px_per_mm: float
    screen_bbox_px: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    span_h_mm: float
    span_v_mm: float
    axis_right_2d: tuple[float, float]
    axis_up_2d: tuple[float, float]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if os.path.isfile(candidate):
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _material_base_rgb(material: str) -> np.ndarray:
    norm = normalize_material_id(material)
    if norm == str(MaterialId.PETG_CF):
        return np.array([50.0, 54.0, 63.0], dtype=np.float32)  # #32363F matte carbon
    if norm == str(MaterialId.TPU):
        return np.array([120.0, 185.0, 215.0], dtype=np.float32)
    return np.array([232.0, 236.0, 242.0], dtype=np.float32)  # #E8ECF2 White PLA Basic


def _compute_camera_basis(
    azimuth_deg: float,
    elevation_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(right, up, view_dir_toward_cam)`` in CAD Z-up space."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    cam_dir = np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float64,
    )
    cam_dir /= max(float(np.linalg.norm(cam_dir)), 1e-12)

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(cam_dir, world_up))) > 0.999:
        # Top or bottom orthographic view: keep +X right and +Y up
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        up = np.cross(cam_dir, right)
        up /= max(float(np.linalg.norm(up)), 1e-12)
        return right, up, cam_dir

    right = np.cross(world_up, cam_dir)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(cam_dir, right)
    up /= max(float(np.linalg.norm(up)), 1e-12)
    return right, up, cam_dir


def _rasterize_mesh_view(
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    width: int,
    height: int,
    right: np.ndarray,
    up: np.ndarray,
    cam_dir: np.ndarray,
    color_mode: Literal["material", "overhang"] = "material",
    material: str = MaterialId.PLA_BASIC,
    safe_angle_deg: float = 45.0,
    warn_max_angle_deg: float = 55.0,
    z_min_mm: float = 0.0,
    fixed_scale_px_per_mm: float | None = None,
    margin_ratio: float = 0.14,
    bg_rgb: tuple[int, int, int] = _BG_PANEL,
    clip_axis: Literal["x", "y", "z"] | None = None,
    clip_value: float | None = None,
    clip_keep_greater: bool = True,
) -> RasterViewResult:
    """Exact per-pixel NumPy Z-buffer orthographic/isometric shaded rasterizer."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        img = Image.new("RGB", (width, height), bg_rgb)
        return RasterViewResult(
            image=img,
            scale_px_per_mm=1.0,
            screen_bbox_px=(0.0, 0.0, float(width), float(height)),
            span_h_mm=0.0,
            span_v_mm=0.0,
            axis_right_2d=(1.0, 0.0),
            axis_up_2d=(0.0, -1.0),
        )

    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    center = 0.5 * (bmin + bmax)
    rel = verts - center

    u_all = rel @ right
    v_all = rel @ up
    d_all = rel @ cam_dir  # larger = closer to camera

    u_min, u_max = float(u_all.min()), float(u_all.max())
    v_min, v_max = float(v_all.min()), float(v_all.max())
    span_u = max(u_max - u_min, 1e-3)
    span_v = max(v_max - v_min, 1e-3)

    if fixed_scale_px_per_mm is not None and fixed_scale_px_per_mm > 0.0:
        scale = fixed_scale_px_per_mm
    else:
        avail_w = max(10.0, width * (1.0 - 2.0 * margin_ratio))
        avail_h = max(10.0, height * (1.0 - 2.0 * margin_ratio))
        scale = min(avail_w / span_u, avail_h / span_v)

    u_mid = 0.5 * (u_min + u_max)
    v_mid = 0.5 * (v_min + v_max)
    sx = (u_all - u_mid) * scale + width * 0.5
    sy = -(v_all - v_mid) * scale + height * 0.5

    screen_bbox = (
        (u_min - u_mid) * scale + width * 0.5,
        -(v_max - v_mid) * scale + height * 0.5,
        (u_max - u_mid) * scale + width * 0.5,
        -(v_min - v_mid) * scale + height * 0.5,
    )

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    tri_centroids = (v0 + v1 + v2) / 3.0

    # Optional planar cutaway clipping
    if clip_axis is not None and clip_value is not None:
        axis_idx = {"x": 0, "y": 1, "z": 2}[clip_axis]
        if clip_keep_greater:
            clip_mask = tri_centroids[:, axis_idx] >= clip_value
        else:
            clip_mask = tri_centroids[:, axis_idx] <= clip_value
        tris = tris[clip_mask]
        v0 = v0[clip_mask]
        v1 = v1[clip_mask]
        v2 = v2[clip_mask]
        tri_centroids = tri_centroids[clip_mask]

    img_arr = np.full((height, width, 3), bg_rgb, dtype=np.uint8)
    if len(tris) == 0:
        return RasterViewResult(
            image=Image.fromarray(img_arr, mode="RGB"),
            scale_px_per_mm=scale,
            screen_bbox_px=screen_bbox,
            span_h_mm=span_u,
            span_v_mm=span_v,
            axis_right_2d=(1.0, 0.0),
            axis_up_2d=(0.0, -1.0),
        )

    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = fl[:, 0] > 1e-10
    fn = fn[valid] / fl[valid]
    tris = tris[valid]
    tri_centroids = tri_centroids[valid]

    # Backface culling (allow double-sided during cutaway clipping)
    cam_dot = fn @ cam_dir
    if clip_axis is None:
        keep = cam_dot > 1e-6
        tris = tris[keep]
        fn = fn[keep]
        tri_centroids = tri_centroids[keep]
    else:
        flip = cam_dot < 0.0
        fn = np.where(flip[:, None], -fn, fn)

    if len(tris) == 0:
        return RasterViewResult(
            image=Image.fromarray(img_arr, mode="RGB"),
            scale_px_per_mm=scale,
            screen_bbox_px=screen_bbox,
            span_h_mm=span_u,
            span_v_mm=span_v,
            axis_right_2d=(1.0, 0.0),
            axis_up_2d=(0.0, -1.0),
        )

    # Studio three-point lighting anchored to camera direction (bright even from underneath)
    key_light = cam_dir * 0.85 + up * 0.30 + right * 0.35
    key_light /= max(float(np.linalg.norm(key_light)), 1e-9)
    fill_light = cam_dir * 0.65 - right * 0.60 + up * 0.15
    fill_light /= max(float(np.linalg.norm(fill_light)), 1e-9)
    rim_light = cam_dir * 0.40 + up * 0.70
    rim_light /= max(float(np.linalg.norm(rim_light)), 1e-9)

    if color_mode == "overhang":
        # High-visibility diagnostic headlamp shading so bed/warn/red heatmap zones pop clearly
        intensity = (
            0.52
            + 0.36 * np.clip(fn @ cam_dir, 0.0, 1.0)
            + 0.14 * np.clip(fn @ key_light, 0.0, 1.0)
        )
        intensity = np.clip(intensity, 0.48, 1.04).astype(np.float32)
    else:
        intensity = (
            0.26
            + 0.52 * np.clip(fn @ key_light, 0.0, 1.0)
            + 0.18 * np.clip(fn @ fill_light, 0.0, 1.0)
            + 0.10 * np.clip(fn @ rim_light, 0.0, 1.0)
        )
        intensity = np.clip(intensity, 0.22, 1.05).astype(np.float32)

    if color_mode == "overhang":
        base_colors = np.tile(np.array([156.0, 168.0, 188.0], dtype=np.float32), (len(tris), 1))
        bed_cutoff = min(z_min_mm, 0.0) + BED_FOOTPRINT_Z_MAX_MM
        nz = fn[:, 2]
        bed_mask = (tri_centroids[:, 2] <= bed_cutoff) & (nz < -0.5)
        above_down = (tri_centroids[:, 2] > bed_cutoff) & (nz < -1e-6)
        angles = np.zeros(len(tris), dtype=np.float64)
        if np.any(above_down):
            angles[above_down] = np.degrees(np.arcsin(np.clip(-nz[above_down], 0.0, 1.0)))
        high_mask = above_down & (angles > (warn_max_angle_deg + 0.25))
        warn_mask = above_down & (angles > (safe_angle_deg + 0.25)) & (~high_mask)

        base_colors[bed_mask] = np.array([16.0, 195.0, 136.0], dtype=np.float32)
        base_colors[warn_mask] = np.array([245.0, 166.0, 20.0], dtype=np.float32)
        base_colors[high_mask] = np.array([242.0, 68.0, 68.0], dtype=np.float32)
        tri_rgb = np.clip(base_colors * intensity[:, None], 0, 255).astype(np.uint8)
    else:
        base_rgb = _material_base_rgb(material)
        tri_rgb = np.clip(intensity[:, None] * base_rgb[None, :], 0, 255).astype(np.uint8)

    px = sx[tris]
    py = sy[tris]
    pz = d_all[tris]

    x0, x1, x2 = px[:, 0], px[:, 1], px[:, 2]
    y0, y1, y2 = py[:, 0], py[:, 1], py[:, 2]
    z0, z1, z2 = pz[:, 0], pz[:, 1], pz[:, 2]

    minx = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32), 0, width - 1)
    maxx = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32), 0, width - 1)
    miny = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32), 0, height - 1)
    maxy = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32), 0, height - 1)

    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    nondeg = np.abs(area) > 1e-6

    zbuf = np.full((height, width), -np.inf, dtype=np.float32)

    for idx in np.flatnonzero(nondeg):
        ix0, ix1 = int(minx[idx]), int(maxx[idx])
        iy0, iy1 = int(miny[idx]), int(maxy[idx])
        if ix1 == ix0 and iy1 == iy0:
            zi = float(max(z0[idx], z1[idx], z2[idx]))
            if zi > zbuf[iy0, ix0]:
                zbuf[iy0, ix0] = zi
                img_arr[iy0, ix0] = tri_rgb[idx]
            continue

        xs = np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        inv_a = 1.0 / float(area[idx])
        w0 = ((x1[idx] - gx) * (y2[idx] - gy) - (x2[idx] - gx) * (y1[idx] - gy)) * inv_a
        w1 = ((x2[idx] - gx) * (y0[idx] - gy) - (x0[idx] - gx) * (y2[idx] - gy)) * inv_a
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(mask):
            continue
        zd = w0 * z0[idx] + w1 * z1[idx] + w2 * z2[idx]
        sub_z = zbuf[iy0 : iy1 + 1, ix0 : ix1 + 1]
        hit = mask & (zd > sub_z)
        if np.any(hit):
            sub_z[hit] = zd[hit]
            img_arr[iy0 : iy1 + 1, ix0 : ix1 + 1][hit] = tri_rgb[idx]

    # Subtle silhouette / depth-discontinuity edge enhancement for CAD legibility
    valid_px = np.isfinite(zbuf)
    if np.any(valid_px):
        depth_span = max(float(d_all.max() - d_all.min()), 1.0)
        z_clean = np.where(valid_px, zbuf, float(d_all.min()) - depth_span)
        dx = np.abs(z_clean[:, 1:] - z_clean[:, :-1])
        dy = np.abs(z_clean[1:, :] - z_clean[:-1, :])
        thresh = depth_span * 0.045
        edge = np.zeros((height, width), dtype=bool)
        edge[:, :-1] |= dx > thresh
        edge[:-1, :] |= dy > thresh
        edge &= valid_px
        img_arr[edge] = (img_arr[edge].astype(np.float32) * 0.55).astype(np.uint8)

    return RasterViewResult(
        image=Image.fromarray(img_arr, mode="RGB"),
        scale_px_per_mm=scale,
        screen_bbox_px=screen_bbox,
        span_h_mm=span_u,
        span_v_mm=span_v,
        axis_right_2d=(1.0, 0.0),
        axis_up_2d=(0.0, -1.0),
    )


def _draw_header(
    canvas: Image.Image,
    *,
    title: str,
    subtitle: str,
    badge_text: str | None = None,
    badge_color: tuple[int, int, int] = _ACCENT_CYAN,
    header_h: int = 72,
) -> None:
    draw = ImageDraw.Draw(canvas)
    w = canvas.width
    draw.rectangle([0, 0, w, header_h], fill=_BG_HEADER)
    draw.line([0, header_h - 1, w, header_h - 1], fill=_BORDER_COLOR, width=2)

    font_title = _load_font(21)
    font_sub = _load_font(12)
    draw.text((24, 12), title, fill=_TEXT_PRIMARY, font=font_title)
    draw.text((24, 44), subtitle, fill=_TEXT_SECONDARY, font=font_sub)

    if badge_text:
        font_badge = _load_font(15)
        bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 14, 6
        bx1 = w - 24
        bx0 = bx1 - tw - 2 * pad_x
        by0 = 10
        by1 = by0 + th + 2 * pad_y
        draw.rounded_rectangle(
            [bx0, by0, bx1, by1],
            radius=8,
            fill=badge_color,
            outline=_TEXT_PRIMARY,
            width=1,
        )
        draw.text((bx0 + pad_x, by0 + pad_y - 1), badge_text, fill=(10, 12, 18), font=font_badge)


def _paste_panel(
    canvas: Image.Image,
    panel_img: Image.Image,
    box: tuple[int, int, int, int],
    *,
    label: str,
    sublabel: str = "",
) -> None:
    x0, y0, x1, y1 = box
    pw, ph = x1 - x0, y1 - y0
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x0, y0, x1, y1], fill=_BG_PANEL, outline=_BORDER_COLOR, width=2)

    label_h = 30
    inner_w = max(1, pw - 4)
    inner_h = max(1, ph - label_h - 4)
    if panel_img.size != (inner_w, inner_h):
        fitted = panel_img.copy()
        fitted.thumbnail((inner_w, inner_h), Image.Resampling.LANCZOS)
        paste_x = x0 + 2 + (inner_w - fitted.width) // 2
        paste_y = y0 + label_h + 2 + (inner_h - fitted.height) // 2
        canvas.paste(fitted, (paste_x, paste_y))
    else:
        canvas.paste(panel_img, (x0 + 2, y0 + label_h + 2))

    draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y0 + label_h], fill=(27, 32, 44))
    draw.line([x0 + 1, y0 + label_h, x1 - 1, y0 + label_h], fill=_BORDER_COLOR, width=1)
    font_lbl = _load_font(14)
    font_sub = _load_font(12)
    draw.text((x0 + 12, y0 + 7), label, fill=_TEXT_PRIMARY, font=font_lbl)
    if sublabel:
        sb = draw.textbbox((0, 0), sublabel, font=font_sub)
        draw.text(
            (x1 - 12 - (sb[2] - sb[0]), y0 + 8),
            sublabel,
            fill=_TEXT_SECONDARY,
            font=font_sub,
        )


def _draw_axes_triad(
    img: Image.Image,
    right: np.ndarray,
    up: np.ndarray,
    *,
    origin: tuple[int, int] = (46, 0),
    length: float = 26.0,
) -> None:
    draw = ImageDraw.Draw(img)
    ox = origin[0]
    oy = img.height - 38 if origin[1] == 0 else origin[1]
    font = _load_font(11)
    axes = [
        ("X", np.array([1.0, 0.0, 0.0]), (239, 68, 68)),
        ("Y", np.array([0.0, 1.0, 0.0]), (34, 197, 94)),
        ("Z", np.array([0.0, 0.0, 1.0]), (59, 130, 246)),
    ]
    for name, vec, color in axes:
        dx = float(np.dot(vec, right)) * length
        dy = -float(np.dot(vec, up)) * length
        ex = round(ox + dx)
        ey = round(oy + dy)
        draw.line([ox, oy, ex, ey], fill=color, width=2)
        draw.text((ex + 2, ey - 6), name, fill=color, font=font)


def _draw_dimension_callouts(
    img: Image.Image,
    screen_bbox_px: tuple[float, float, float, float],
    *,
    horiz_label: str,
    vert_label: str,
) -> None:
    """Draw engineering mm dimension arrows and text callouts outside the projected silhouette."""
    draw = ImageDraw.Draw(img)
    font = _load_font(13)
    x0, y0, x1, y1 = screen_bbox_px
    x0 = max(36.0, min(img.width - 60.0, x0))
    x1 = max(x0 + 10.0, min(img.width - 56.0, x1))
    y0 = max(36.0, min(img.height - 50.0, y0))
    y1 = max(y0 + 10.0, min(img.height - 32.0, y1))

    # Horizontal dimension line above silhouette
    dim_y = max(28.0, y0 - 18.0)
    draw.line([x0, y0 - 3, x0, dim_y - 4], fill=_ACCENT_CYAN, width=1)
    draw.line([x1, y0 - 3, x1, dim_y - 4], fill=_ACCENT_CYAN, width=1)
    draw.line([x0, dim_y, x1, dim_y], fill=_ACCENT_CYAN, width=2)
    # Arrow ticks
    draw.polygon([(x0, dim_y), (x0 + 7, dim_y - 3), (x0 + 7, dim_y + 3)], fill=_ACCENT_CYAN)
    draw.polygon([(x1, dim_y), (x1 - 7, dim_y - 3), (x1 - 7, dim_y + 3)], fill=_ACCENT_CYAN)
    hb = draw.textbbox((0, 0), horiz_label, font=font)
    hw, hh = hb[2] - hb[0], hb[3] - hb[1]
    hx = 0.5 * (x0 + x1) - hw / 2.0
    hy = max(3.0, dim_y - hh - 8.0)
    draw.rectangle([hx - 4, hy - 2, hx + hw + 4, hy + hh + 2], fill=_BG_PANEL)
    draw.text((hx, hy), horiz_label, fill=_TEXT_PRIMARY, font=font)

    # Vertical dimension line right of silhouette
    dim_x = min(img.width - 28.0, x1 + 18.0)
    draw.line([x1 + 3, y0, dim_x + 4, y0], fill=_ACCENT_CYAN, width=1)
    draw.line([x1 + 3, y1, dim_x + 4, y1], fill=_ACCENT_CYAN, width=1)
    draw.line([dim_x, y0, dim_x, y1], fill=_ACCENT_CYAN, width=2)
    draw.polygon([(dim_x, y0), (dim_x - 3, y0 + 7), (dim_x + 3, y0 + 7)], fill=_ACCENT_CYAN)
    draw.polygon([(dim_x, y1), (dim_x - 3, y1 - 7), (dim_x + 3, y1 - 7)], fill=_ACCENT_CYAN)
    vb = draw.textbbox((0, 0), vert_label, font=font)
    vw, vh = vb[2] - vb[0], vb[3] - vb[1]
    vx = min(img.width - vw - 6.0, dim_x + 6.0)
    vy = 0.5 * (y0 + y1) - vh / 2.0
    draw.rectangle([vx - 3, vy - 2, vx + vw + 3, vy + vh + 2], fill=_BG_PANEL)
    draw.text((vx, vy), vert_label, fill=_TEXT_PRIMARY, font=font)


def _iter_polygons(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 1e-9 else []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for sub in geom.geoms:
            out.extend(_iter_polygons(sub))
        return out
    return []


def _cross_section_to_shapely(cs: manifold3d.CrossSection) -> BaseGeometry:
    raw_rings = cs.to_polygons()
    if not raw_rings:
        return Polygon()
    rings: list[tuple[float, Polygon]] = []
    for ring in raw_rings:
        if len(ring) < 3:
            continue
        arr = np.asarray(ring, dtype=np.float64)
        x, y = arr[:, 0], arr[:, 1]
        area = abs(0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
        if area <= 1e-9:
            continue
        poly = Polygon(arr)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not poly.is_empty and poly.area > 1e-9:
            rings.append((area, poly))
    if not rings:
        return Polygon()
    rings.sort(key=lambda item: item[0], reverse=True)
    geom: BaseGeometry = rings[0][1]
    for _, poly in rings[1:]:
        geom = geom.symmetric_difference(poly)
    if not geom.is_valid:
        geom = geom.buffer(0)
    return geom


def _build_manifold_safe(mesh: trimesh.Trimesh) -> manifold3d.Manifold | None:
    try:
        m = manifold3d.Manifold(
            manifold3d.Mesh(
                vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
                tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
            )
        )
        if m.status() == manifold3d.Error.NoError and m.num_tri() > 0:
            return m
    except Exception:
        pass
    try:
        fixed = mesh.copy()
        fixed.merge_vertices()
        m = manifold3d.Manifold(
            manifold3d.Mesh(
                vert_properties=np.asarray(fixed.vertices, dtype=np.float32),
                tri_verts=np.asarray(fixed.faces, dtype=np.uint32),
            )
        )
        if m.status() == manifold3d.Error.NoError and m.num_tri() > 0:
            return m
    except Exception:
        return None
    return None


def _slice_plane_to_shapely(
    mesh: trimesh.Trimesh,
    manifold: manifold3d.Manifold | None,
    *,
    axis: Literal["x", "y", "z"],
    value: float,
) -> BaseGeometry:
    """Slice ``mesh`` by an axis-aligned plane via ``manifold3d`` or ``shapely.ops.polygonize``.

    Avoids ``trimesh.Path3D.discrete`` (which requires optional ``networkx``) by rotating
    meshes with proper ``det=+1`` axis permutations for C++ ``manifold3d.slice(...)`` and
    falling back to ``trimesh.intersections.mesh_plane`` + ``shapely.ops.polygonize``.
    """
    if axis == "z" and manifold is not None:
        try:
            return _cross_section_to_shapely(manifold.slice(value))
        except Exception:
            pass

    if axis in {"x", "y"}:
        # Proper right-handed axis permutations (det = +1) mapping slice axis -> +Z
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.uint32)
        if axis == "x":
            # (x, y, z) -> (y, z, x): slice(x_val) yields exact (Y, Z) 2D coordinates
            perm_verts = np.ascontiguousarray(verts[:, [1, 2, 0]])
            slice_val = value
        else:
            # (x, y, z) -> (x, z, -y): slice(-y_val) yields exact (X, Z) 2D coordinates
            perm_verts = np.ascontiguousarray(
                np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]]),
                dtype=np.float32,
            )
            slice_val = -value
        try:
            rot_mesh = trimesh.Trimesh(vertices=perm_verts, faces=faces, process=False)
            rot_manifold = _build_manifold_safe(rot_mesh)
            if rot_manifold is not None:
                return _cross_section_to_shapely(rot_manifold.slice(slice_val))
        except Exception:
            pass

    if axis == "x":
        origin = np.array([value, 0.0, 0.0], dtype=np.float64)
        normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        idx_h, idx_v = 1, 2
    elif axis == "y":
        origin = np.array([0.0, value, 0.0], dtype=np.float64)
        normal = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        idx_h, idx_v = 0, 2
    else:
        origin = np.array([0.0, 0.0, value], dtype=np.float64)
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        idx_h, idx_v = 0, 1

    try:
        segments = trimesh.intersections.mesh_plane(
            mesh, plane_normal=normal, plane_origin=origin
        )
    except Exception:
        return Polygon()
    if segments is None or len(segments) == 0:
        return Polygon()

    lines = [
        LineString(
            [
                (round(float(seg[0, idx_h]), 4), round(float(seg[0, idx_v]), 4)),
                (round(float(seg[1, idx_h]), 4), round(float(seg[1, idx_v]), 4)),
            ]
        )
        for seg in segments
    ]
    polys: list[tuple[float, Polygon]] = []
    for raw_poly in polygonize(lines):
        poly = raw_poly if raw_poly.is_valid else raw_poly.buffer(0)
        if isinstance(poly, Polygon) and not poly.is_empty and poly.area > 1e-6:
            polys.append((float(poly.area), poly))

    if not polys:
        return Polygon()
    polys.sort(key=lambda item: item[0], reverse=True)
    geom: BaseGeometry = polys[0][1]
    for _, poly in polys[1:]:
        geom = geom.symmetric_difference(poly)
    if not geom.is_valid:
        geom = geom.buffer(0)
    return geom


def _morphological_thin_overlay(geom: BaseGeometry, width_mm: float) -> BaseGeometry:
    if geom.is_empty or width_mm <= 0.02:
        return Polygon()
    half = max(0.005, (width_mm - 0.005) / 2.0)
    try:
        eroded = geom.buffer(-half, join_style="mitre", mitre_limit=2.0)
        if eroded.is_empty:
            return geom
        opened = eroded.buffer(half, join_style="mitre", mitre_limit=2.0)
        return geom.difference(opened)
    except Exception:
        return Polygon()


def _render_2d_section_panel(
    geom: BaseGeometry,
    *,
    width: int,
    height: int,
    axis_h_label: str,
    axis_v_label: str,
    bounds_hint: tuple[float, float, float, float],
    highlight_walls: bool = True,
    wall_target_mm: float = 1.2,
) -> Image.Image:
    """Render a crisp 2D cross-section panel with grid, cut polygon, and wall highlights."""
    img = Image.new("RGB", (width, height), _BG_PANEL)
    draw = ImageDraw.Draw(img)
    font_sm = _load_font(12)

    u_min, v_min, u_max, v_max = bounds_hint
    if not geom.is_empty:
        gb = geom.bounds
        u_min = min(u_min, gb[0])
        v_min = min(v_min, gb[1])
        u_max = max(u_max, gb[2])
        v_max = max(v_max, gb[3])

    span_u = max(u_max - u_min, 1.0)
    span_v = max(v_max - v_min, 1.0)
    pad = 44.0
    scale = min((width - 2 * pad) / span_u, (height - 2 * pad) / span_v)
    u_mid = 0.5 * (u_min + u_max)
    v_mid = 0.5 * (v_min + v_max)

    def to_px(u: float, v: float) -> tuple[float, float]:
        return (
            (u - u_mid) * scale + width * 0.5,
            -(v - v_mid) * scale + height * 0.5,
        )

    # Background mm grid
    grid_step = 5.0 if max(span_u, span_v) <= 80.0 else (
        10.0 if max(span_u, span_v) <= 180.0 else 20.0
    )
    gx_start = math.floor(u_min / grid_step) * grid_step
    gy_start = math.floor(v_min / grid_step) * grid_step
    g = gx_start
    while g <= u_max + grid_step:
        px_x, _ = to_px(g, v_mid)
        if 12 <= px_x <= width - 12:
            draw.line([px_x, 12, px_x, height - 18], fill=_GRID_COLOR, width=1)
        g += grid_step
    g = gy_start
    while g <= v_max + grid_step:
        _, px_y = to_px(u_mid, g)
        if 12 <= px_y <= height - 18:
            draw.line([12, px_y, width - 12, px_y], fill=_GRID_COLOR, width=1)
        g += grid_step

    def _draw_geom(
        target: BaseGeometry,
        fill_rgb: tuple[int, int, int],
        outline_rgb: tuple[int, int, int] | None,
    ) -> None:
        for poly in _iter_polygons(target):
            ext = [to_px(float(x), float(y)) for x, y in poly.exterior.coords]
            if len(ext) >= 3:
                draw.polygon(ext, fill=fill_rgb, outline=outline_rgb)
            for hole in poly.interiors:
                h_pts = [to_px(float(x), float(y)) for x, y in hole.coords]
                if len(h_pts) >= 3:
                    draw.polygon(h_pts, fill=_BG_PANEL, outline=outline_rgb)

    if geom.is_empty:
        draw.text(
            (width // 2 - 70, height // 2 - 8),
            "No solid intersection",
            fill=_TEXT_SECONDARY,
            font=font_sm,
        )
    else:
        _draw_geom(geom, fill_rgb=(36, 98, 122), outline_rgb=_ACCENT_CYAN)
        if highlight_walls:
            below_target = _morphological_thin_overlay(geom, wall_target_mm)
            warn_geom = _morphological_thin_overlay(geom, WALL_WARN_MM)
            fail_geom = _morphological_thin_overlay(geom, WALL_HARD_FAIL_MM)
            if not below_target.is_empty:
                _draw_geom(below_target, fill_rgb=(59, 130, 246), outline_rgb=None)
            if not warn_geom.is_empty:
                _draw_geom(warn_geom, fill_rgb=_ACCENT_AMBER, outline_rgb=None)
            if not fail_geom.is_empty:
                _draw_geom(fail_geom, fill_rgb=_ACCENT_RED, outline_rgb=None)
            # Re-stroke crisp outer perimeter
            for poly in _iter_polygons(geom):
                ext = [to_px(float(x), float(y)) for x, y in poly.exterior.coords]
                if len(ext) >= 3:
                    draw.line(ext, fill=_ACCENT_CYAN, width=2)
                for hole in poly.interiors:
                    h_pts = [to_px(float(x), float(y)) for x, y in hole.coords]
                    if len(h_pts) >= 3:
                        draw.line(h_pts, fill=_ACCENT_CYAN, width=1)

    draw.text(
        (12, height - 22),
        f"{axis_h_label}: {span_u:.1f} mm  |  {axis_v_label}: {span_v:.1f} mm  |  "
        f"Grid: {grid_step:.0f} mm",
        fill=_TEXT_SECONDARY,
        font=font_sm,
    )
    return img


def _render_bed_footprint_panel(
    mesh: trimesh.Trimesh,
    manifold: manifold3d.Manifold | None,
    qa_report: GeometryQAReport | None,
    *,
    width: int,
    height: int,
) -> Image.Image:
    """Render 256×256 mm P2S build plate footprint, AMS envelope, cutter zone, and CoM."""
    img = Image.new("RGB", (width, height), _BG_PANEL)
    draw = ImageDraw.Draw(img)
    font_sm = _load_font(12)

    pad = 26
    plate_px = min(width - 2 * pad, height - 42)
    ox = (width - plate_px) // 2
    oy = 12
    scale = plate_px / BUILD_VOLUME_X_MM

    # Bed-centered coordinate mapping matching geometry_qa.py default (center -> 128, 128)
    bmin = mesh.bounds[0]
    bmax = mesh.bounds[1]
    shift_x = BUILD_VOLUME_X_MM * 0.5 - 0.5 * (float(bmin[0]) + float(bmax[0]))
    shift_y = BUILD_VOLUME_Y_MM * 0.5 - 0.5 * (float(bmin[1]) + float(bmax[1]))

    def plate_to_px(px_mm: float, py_mm: float) -> tuple[float, float]:
        return (ox + px_mm * scale, oy + plate_px - py_mm * scale)

    # Full 256×256 build plate
    draw.rectangle(
        [ox, oy, ox + plate_px, oy + plate_px],
        fill=(28, 33, 45),
        outline=(110, 125, 148),
        width=2,
    )
    # 32 mm grid lines
    for mm in range(32, int(BUILD_VOLUME_X_MM), 32):
        gx, _ = plate_to_px(float(mm), 0.0)
        _, gy = plate_to_px(0.0, float(mm))
        draw.line([gx, oy, gx, oy + plate_px], fill=_GRID_COLOR, width=1)
        draw.line([ox, gy, ox + plate_px, gy], fill=_GRID_COLOR, width=1)

    # Safe AMS 245×245 envelope
    ams_margin = (BUILD_VOLUME_X_MM - SAFE_AMS_ENVELOPE_X_MM) / 2.0
    ax0, ay1 = plate_to_px(ams_margin, ams_margin)
    ax1, ay0 = plate_to_px(ams_margin + SAFE_AMS_ENVELOPE_X_MM, ams_margin + SAFE_AMS_ENVELOPE_Y_MM)
    draw.rectangle([ax0, ay0, ax1, ay1], outline=(80, 125, 190), width=1)

    # Front-left filament cutter exclusion zone (18×28 mm)
    cx0, cy1 = plate_to_px(0.0, 0.0)
    cx1, cy0 = plate_to_px(CUTTER_EXCLUSION_X_MM, CUTTER_EXCLUSION_Y_MM)
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(120, 32, 36), outline=_ACCENT_RED, width=2)

    # XY projection footprint + bed contact slice
    z_min = float(bmin[2])
    z_span = max(float(bmax[2] - z_min), 0.1)
    foot_geom = _slice_plane_to_shapely(
        mesh, manifold, axis="z", value=z_min + min(0.10, max(0.02, z_span * 0.2))
    )
    mid_geom = _slice_plane_to_shapely(mesh, manifold, axis="z", value=z_min + z_span * 0.5)
    env_geom = shapely.unary_union([g for g in (foot_geom, mid_geom) if not g.is_empty])

    def _draw_plate_poly(
        geom: BaseGeometry,
        fill_rgb: tuple[int, int, int] | None,
        outline_rgb: tuple[int, int, int],
        width_px: int = 1,
    ) -> None:
        for poly in _iter_polygons(geom):
            pts = [
                plate_to_px(float(x) + shift_x, float(y) + shift_y)
                for x, y in poly.exterior.coords
            ]
            if len(pts) >= 3:
                if fill_rgb is not None:
                    draw.polygon(pts, fill=fill_rgb, outline=outline_rgb)
                else:
                    draw.line(pts, fill=outline_rgb, width=width_px)

    if not env_geom.is_empty:
        _draw_plate_poly(env_geom, (40, 82, 132), _ACCENT_BLUE)
    if not foot_geom.is_empty:
        _draw_plate_poly(foot_geom, (20, 140, 102), _ACCENT_EMERALD)
        hull = foot_geom.convex_hull
        if not hull.is_empty:
            _draw_plate_poly(hull, None, (167, 243, 208), width_px=2)

    # Center of mass crosshair
    if qa_report is not None and qa_report.stability is not None:
        com_x, com_y, _ = qa_report.stability.com_cad_mm
        com_ok = qa_report.stability.com_inside_support_hull
    else:
        com_pt = mesh.center_mass if mesh.is_watertight else mesh.centroid
        com_x, com_y = float(com_pt[0]), float(com_pt[1])
        com_ok = True

    mx, my = plate_to_px(com_x + shift_x, com_y + shift_y)
    com_col = _ACCENT_AMBER if com_ok else _ACCENT_RED
    draw.ellipse([mx - 5, my - 5, mx + 5, my + 5], fill=com_col, outline=(10, 12, 18), width=1)
    draw.line([mx - 9, my, mx + 9, my], fill=com_col, width=1)
    draw.line([mx, my - 9, mx, my + 9], fill=com_col, width=1)

    draw.text(
        (14, height - 22),
        "Plate 256×256 | AMS 245×245 | Red: Cutter 18×28 | Green: Bed Contact | + CoM",
        fill=_TEXT_SECONDARY,
        font=font_sm,
    )
    return img


def _render_qa_metrics_panel(
    mesh: trimesh.Trimesh,
    qa_report: GeometryQAReport | None,
    *,
    material: str,
    width: int,
    height: int,
) -> Image.Image:
    """Render structured Tier 1 QA metrics & findings summary panel."""
    img = Image.new("RGB", (width, height), _BG_PANEL)
    draw = ImageDraw.Draw(img)
    font_hd = _load_font(15)
    font_row = _load_font(13)
    font_sm = _load_font(12)

    bmin, bmax = mesh.bounds[0], mesh.bounds[1]
    ext = bmax - bmin
    y = 14
    draw.text((16, y), f"P2S PRINTABILITY SUMMARY ({material})", fill=_TEXT_PRIMARY, font=font_hd)
    y += 26

    rows: list[tuple[str, str, tuple[int, int, int]]] = []
    if qa_report is not None:
        status_col = (
            _ACCENT_EMERALD
            if qa_report.status == "pass"
            else (_ACCENT_AMBER if qa_report.status == "warn" else _ACCENT_RED)
        )
        rows.append(("Tier 1 Status", qa_report.status.upper(), status_col))
        rows.append(
            (
                "Manifold / Watertight",
                f"{'YES' if qa_report.is_manifold else 'NO'} / "
                f"{'YES' if qa_report.is_watertight else 'NO'} (solids={qa_report.solid_count})",
                _ACCENT_EMERALD if qa_report.is_manifold else _ACCENT_RED,
            )
        )
        rows.append(
            (
                "BBox (W×D×H mm)",
                f"{qa_report.bbox_mm[0]:.1f} × {qa_report.bbox_mm[1]:.1f} × "
                f"{qa_report.bbox_mm[2]:.1f}  (Z_min={qa_report.z_min_mm:.2f})",
                _ACCENT_RED if qa_report.exceeds_build_volume else _TEXT_PRIMARY,
            )
        )
        ams_ok = not qa_report.exceeds_safe_ams_envelope and not qa_report.intersects_cutter_zone
        rows.append(
            (
                "P2S Envelope / Cutter",
                "SAFE AMS (<=245mm)" if ams_ok else "CHECK ENVELOPE / CUTTER ZONE",
                _ACCENT_EMERALD if ams_ok else _ACCENT_AMBER,
            )
        )
        if qa_report.walls is not None:
            mw = qa_report.walls.min_detected_mm
            mw_str = f"{mw:.2f} mm" if mw is not None else "n/a"
            w_col = (
                _ACCENT_RED
                if qa_report.walls.hard_fail_count > 0
                else (_ACCENT_AMBER if qa_report.walls.warn_count > 0 else _ACCENT_EMERALD)
            )
            rows.append(
                (
                    "Min Wall Thickness",
                    f"{mw_str} (target >= {qa_report.walls.target_mm:.1f} mm)",
                    w_col,
                )
            )
        if qa_report.overhangs is not None:
            oh = qa_report.overhangs
            oh_col = (
                _ACCENT_RED
                if oh.high_risk_area_mm2 > 0.5
                else (_ACCENT_AMBER if oh.warn_area_mm2 > 0.5 else _ACCENT_EMERALD)
            )
            rows.append(
                (
                    "Overhangs (max / risk)",
                    f"max {oh.max_overhang_angle_deg:.1f}° | warn {oh.warn_area_mm2:.1f} mm² | "
                    f"high {oh.high_risk_area_mm2:.1f} mm²",
                    oh_col,
                )
            )
        rows.append(
            (
                "Floating / Bridge / Cant.",
                f"islands={len(qa_report.floating_islands)} | "
                f"bridge={qa_report.max_bridge_span_mm:.1f} mm | "
                f"cant={qa_report.max_cantilever_mm:.1f} mm",
                _ACCENT_RED if qa_report.floating_islands else _TEXT_PRIMARY,
            )
        )
        if qa_report.stability is not None:
            st = qa_report.stability
            ratio_s = (
                f"{st.height_to_radius_ratio:.2f}"
                if st.height_to_radius_ratio is not None
                else "n/a"
            )
            com_lbl = "IN" if st.com_inside_support_hull else "OUT"
            brim_lbl = "YES" if st.auto_brim_recommended else "no"
            rows.append(
                (
                    "Bed Contact / CoM / Brim",
                    f"{st.bed_contact_area_mm2:.0f} mm² | CoM={com_lbl} | "
                    f"H/r={ratio_s} | brim={brim_lbl}",
                    _ACCENT_RED
                    if not st.com_inside_support_hull
                    else (_ACCENT_AMBER if st.auto_brim_recommended else _ACCENT_EMERALD),
                )
            )
    else:
        rows.append(("Tier 1 Status", "NOT RUN YET", _ACCENT_AMBER))
        rows.append(
            ("BBox (W×D×H mm)", f"{ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f}", _TEXT_PRIMARY)
        )
        rows.append(("Triangles", f"{len(mesh.faces):,}", _TEXT_PRIMARY))

    for label, val, color in rows:
        draw.text((16, y), f"{label}:", fill=_TEXT_SECONDARY, font=font_row)
        draw.text((246, y), val, fill=color, font=font_row)
        y += 24

    y += 8
    draw.line([16, y, width - 16, y], fill=_BORDER_COLOR, width=1)
    y += 10
    draw.text((16, y), "KEY FINDINGS:", fill=_TEXT_SECONDARY, font=font_sm)
    y += 18

    if qa_report is not None and qa_report.findings:
        for finding in qa_report.findings[:5]:
            f_col = (
                _ACCENT_RED
                if finding.severity.value in {"fail", "critical"}
                else (_ACCENT_AMBER if finding.severity.value == "warn" else _ACCENT_CYAN)
            )
            msg = f"[{finding.severity.value.upper()}] {finding.code}: {finding.message}"
            if len(msg) > 84:
                msg = msg[:81] + "..."
            draw.text((16, y), msg, fill=f_col, font=font_sm)
            y += 18
    else:
        draw.text((16, y), "No blocking findings reported.", fill=_ACCENT_EMERALD, font=font_sm)

    return img


def _render_scale_and_specs_panel(
    mesh: trimesh.Trimesh,
    *,
    scale_px_per_mm: float,
    material: str,
    width: int,
    height: int,
) -> Image.Image:
    """Render calibrated mm scale bar matching ortho views + coordinate bounds table."""
    img = Image.new("RGB", (width, height), _BG_PANEL)
    draw = ImageDraw.Draw(img)
    font_hd = _load_font(15)
    font_row = _load_font(13)
    font_sm = _load_font(12)

    bmin, bmax = mesh.bounds[0], mesh.bounds[1]
    ext = bmax - bmin
    vol_cm3 = abs(float(mesh.volume)) / 1000.0 if mesh.is_watertight else 0.0

    # Choose a round scale bar length that fits nicely inside ~240 px
    candidates = [1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0]
    bar_mm = candidates[0]
    for cand in candidates:
        if cand * scale_px_per_mm <= min(260.0, width - 80.0):
            bar_mm = cand
    bar_px = max(24.0, bar_mm * scale_px_per_mm)

    y = 18
    draw.text((20, y), "CALIBRATED ORTHO SCALE BAR", fill=_TEXT_PRIMARY, font=font_hd)
    y += 30
    bx0 = 24
    by = y + 12
    draw.rectangle([bx0, by, int(bx0 + bar_px), by + 10], fill=_ACCENT_CYAN, outline=_TEXT_PRIMARY)
    # Alternating half tick
    mid_x = int(bx0 + bar_px * 0.5)
    draw.rectangle([bx0, by, mid_x, by + 10], fill=_TEXT_PRIMARY)
    draw.line([bx0, by - 5, bx0, by + 14], fill=_TEXT_PRIMARY, width=2)
    draw.line([int(bx0 + bar_px), by - 5, int(bx0 + bar_px), by + 14], fill=_TEXT_PRIMARY, width=2)
    draw.text((bx0, by + 18), "0 mm", fill=_TEXT_SECONDARY, font=font_sm)
    draw.text((int(bx0 + bar_px) - 24, by + 18), f"{bar_mm:g} mm", fill=_TEXT_PRIMARY, font=font_sm)
    draw.text(
        (int(bx0 + bar_px) + 24, by - 2),
        f"({scale_px_per_mm:.2f} px/mm)",
        fill=_TEXT_SECONDARY,
        font=font_sm,
    )

    y = by + 52
    draw.line([20, y, width - 20, y], fill=_BORDER_COLOR, width=1)
    y += 16
    draw.text((20, y), "COORDINATE BOUNDS (CAD Z-UP, MM)", fill=_TEXT_PRIMARY, font=font_hd)
    y += 26

    fit_vol = (
        ext[0] <= BUILD_VOLUME_X_MM
        and ext[1] <= BUILD_VOLUME_Y_MM
        and ext[2] <= BUILD_VOLUME_Z_MM
    )
    fit_ams = (
        ext[0] <= SAFE_AMS_ENVELOPE_X_MM
        and ext[1] <= SAFE_AMS_ENVELOPE_Y_MM
        and ext[2] <= SAFE_AMS_ENVELOPE_Z_MM
    )

    spec_rows = [
        ("X Range (Width)", f"[{bmin[0]:.2f}, {bmax[0]:.2f}] -> {ext[0]:.2f} mm"),
        ("Y Range (Depth)", f"[{bmin[1]:.2f}, {bmax[1]:.2f}] -> {ext[1]:.2f} mm"),
        ("Z Range (Height)", f"[{bmin[2]:.2f}, {bmax[2]:.2f}] -> {ext[2]:.2f} mm"),
        ("Bed Seating (Z_min)", f"{bmin[2]:.3f} mm ({'OK' if abs(bmin[2]) <= 0.15 else 'CHECK'})"),
        ("Volume / Triangles", f"{vol_cm3:.2f} cm³  |  {len(mesh.faces):,} tris  |  {material}"),
        (
            "P2S Fit Check",
            f"Build 256³: {'PASS' if fit_vol else 'FAIL'}  |  "
            f"AMS 245×245×250: {'PASS' if fit_ams else 'WARN'}",
        ),
    ]
    for lbl, val in spec_rows:
        draw.text((20, y), f"{lbl}:", fill=_TEXT_SECONDARY, font=font_row)
        draw.text((205, y), val, fill=_TEXT_PRIMARY, font=font_row)
        y += 24

    return img


def _try_playwright_captures(
    *,
    repo_root: Path,
    studio_dir: Path,
    project_id: str,
    iteration: str,
    material: str,
    asset_base_url: str | None,
    studio_html_path: Path,
    viewport_width: int,
    viewport_height: int,
    timeout_s: int,
) -> dict[str, Image.Image] | None:
    """Capture 3D Studio WebGL views via Playwright Chromium if available, else return None."""
    if not studio_html_path.is_file() or studio_html_path.stat().st_size == 0:
        return None
    node_bin = shutil.which("node")
    if node_bin is None:
        return None
    if not (studio_dir / "node_modules" / "playwright").exists():
        return None

    # Capture only the WebGL views composited into Sheets 1 & 4 (Sheet 2 uses exact 1:1 ortho)
    views = ["iso", "overhang"]
    temp_server: LoopbackAssetServer | None = None
    effective_base = asset_base_url
    try:
        if effective_base is None:
            temp_server = LoopbackAssetServer(
                repo_root=repo_root,
                studio_html_path=studio_html_path,
            )
            effective_base = temp_server.start()

        with tempfile.TemporaryDirectory(prefix="harness_pw_render_") as tmp_dir:
            query = urllib.parse.urlencode(
                {
                    "mode": "render-pack",
                    "project": project_id,
                    "iteration": iteration,
                    "material": material,
                }
            )
            url = f"{effective_base.rstrip('/')}/studio?{query}"
            env = dict(os.environ)
            env["HARNESS_RENDER_URL"] = url
            env["HARNESS_RENDER_OUT"] = tmp_dir
            env["HARNESS_RENDER_VIEWS"] = json.dumps(views)
            env["HARNESS_VIEWPORT_W"] = str(max(320, viewport_width))
            env["HARNESS_VIEWPORT_H"] = str(max(240, viewport_height))

            proc = subprocess.run(
                [node_bin, "--input-type=module", "-e", _PLAYWRIGHT_CAPTURE_SCRIPT],
                cwd=str(studio_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                return None

            captures: dict[str, Image.Image] = {}
            for view in views:
                png_path = Path(tmp_dir) / f"{view}.png"
                if not png_path.is_file() or png_path.stat().st_size == 0:
                    return None
                with Image.open(png_path) as loaded:
                    rgb = loaded.convert("RGB")
                    if float(np.asarray(rgb, dtype=np.float32).std()) < 1.0:
                        return None
                    captures[view] = rgb
            return captures
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None
    finally:
        if temp_server is not None:
            temp_server.stop()


def _load_mesh_cad_mm(model_file: Path) -> trimesh.Trimesh:
    mesh = load_mesh_file(model_file, process=False)
    if model_file.suffix.lower() == ".glb":
        verts_cad = gltf_to_cad_points(np.asarray(mesh.vertices, dtype=np.float64))
        return trimesh.Trimesh(vertices=verts_cad, faces=np.asarray(mesh.faces), process=False)
    return mesh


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
    mesh = _load_mesh_cad_mm(model_file)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.faces, dtype=np.int64)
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
        safe_deg, warn_deg = (45.0, 55.0)
        wall_target_mm = 1.2

    header_h = 72
    pad = 16
    w = max(960, sheet_width_px)
    h = max(640, sheet_height_px)
    col_w = (w - 3 * pad) // 2
    row_h = (h - header_h - 3 * pad) // 2
    inner_w = col_w - 4
    inner_h = row_h - 34

    pw_captures: dict[str, Image.Image] | None = None
    if backend in {"auto", "playwright"} and project_id is not None:
        html_path = (
            Path(studio_html_path).expanduser().resolve()
            if studio_html_path is not None
            else get_studio_html_path(resolved_root)
        )
        asset_root = (
            project_dir.resolve().parent.parent
            if project_dir is not None and project_dir.resolve().parent.name == "projects"
            else resolved_root
        )
        pw_captures = _try_playwright_captures(
            repo_root=asset_root,
            studio_dir=resolve_repo_root() / "studio",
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

    boxes = [
        (pad, header_h + pad, pad + col_w, header_h + pad + row_h),
        (2 * pad + col_w, header_h + pad, 2 * pad + 2 * col_w, header_h + pad + row_h),
        (pad, header_h + 2 * pad + row_h, pad + col_w, header_h + 2 * pad + 2 * row_h),
        (
            2 * pad + col_w,
            header_h + 2 * pad + row_h,
            2 * pad + 2 * col_w,
            header_h + 2 * pad + 2 * row_h,
        ),
    ]

    proj_label = project_id or resolved_iter.name
    vol_cm3 = (
        resolved_qa.volume_cm3
        if resolved_qa is not None
        else (abs(float(mesh.volume)) / 1000.0 if mesh.is_watertight else 0.0)
    )
    meta_sub = (
        f"Project: {proj_label}  |  Iter: {iteration}  |  Material: {resolved_mat}  |  "
        f"BBox: {ext[0]:.1f}×{ext[1]:.1f}×{ext[2]:.1f} mm  |  Vol: {vol_cm3:.2f} cm³  |  "
        f"Tris: {len(tris):,}  |  Backend: {renderer_tag}"
    )

    # -----------------------------------------------------------------------
    # SHEET 1: Multi-Angle Isometric Hero Views
    # -----------------------------------------------------------------------
    sheet1 = Image.new("RGB", (w, h), _BG_CANVAS)
    _draw_header(
        sheet1,
        title="SHEET 1 / 4 — ISOMETRIC HERO VIEWS",
        subtitle=meta_sub,
        badge_text=resolved_mat.upper(),
        badge_color=_ACCENT_CYAN,
        header_h=header_h,
    )
    iso_specs = [
        ("FRONT-RIGHT ISO (45° / +35°)", 45.0, 35.264, "iso"),
        ("BACK-LEFT ISO (225° / +35°)", 225.0, 35.264, None),
        ("FRONT-LEFT ISO (135° / +30°)", 135.0, 30.0, None),
        ("UNDERSIDE ISO (35° / -30°)", 35.0, -30.0, None),
    ]
    for idx, (lbl, az, el, pw_key) in enumerate(iso_specs):
        if pw_captures is not None and pw_key and pw_key in pw_captures:
            panel = pw_captures[pw_key].copy()
            # Studio render-pack "iso" views from CAD (+X, -Y, +Z) -> azimuth -45 deg
            triad_r, triad_u, _ = _compute_camera_basis(-45.0, 35.264)
            _draw_axes_triad(panel, triad_r, triad_u)
            _paste_panel(
                sheet1,
                panel,
                boxes[idx],
                label="FRONT-RIGHT ISO (-45° / +35° WebGL)",
                sublabel="CAD Z-up",
            )
        else:
            r_vec, u_vec, c_vec = _compute_camera_basis(az, el)
            res = _rasterize_mesh_view(
                verts,
                tris,
                width=inner_w,
                height=inner_h,
                right=r_vec,
                up=u_vec,
                cam_dir=c_vec,
                color_mode="material",
                material=resolved_mat,
                z_min_mm=z_min_mm,
            )
            panel = res.image
            _draw_axes_triad(panel, r_vec, u_vec)
            _paste_panel(sheet1, panel, boxes[idx], label=lbl, sublabel="CAD Z-up")

    # -----------------------------------------------------------------------
    # SHEET 2: Orthographic Projections (Top / Front / Right) + mm Dimensions
    # -----------------------------------------------------------------------
    sheet2 = Image.new("RGB", (w, h), _BG_CANVAS)
    _draw_header(
        sheet2,
        title="SHEET 2 / 4 — ORTHOGRAPHIC PROJECTIONS & MM DIMENSIONS",
        subtitle=meta_sub,
        badge_text=f"{ext[0]:.1f}×{ext[1]:.1f}×{ext[2]:.1f} mm",
        badge_color=_ACCENT_BLUE,
        header_h=header_h,
    )
    # Shared uniform scale across all three orthographic views for accurate visual comparison
    max_ortho_h = max(float(ext[0]), float(ext[1]), 1.0)
    max_ortho_v = max(float(ext[1]), float(ext[2]), 1.0)
    shared_scale = min(
        (inner_w * 0.68) / max_ortho_h,
        (inner_h * 0.68) / max_ortho_v,
    )

    ortho_specs: list[
        tuple[str, np.ndarray, np.ndarray, np.ndarray, str, str]
    ] = [
        (
            "TOP VIEW (XY PLANE)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            f"X = {ext[0]:.2f} mm",
            f"Y = {ext[1]:.2f} mm",
        ),
        (
            "FRONT VIEW (XZ PLANE)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, -1.0, 0.0]),
            f"X = {ext[0]:.2f} mm",
            f"Z = {ext[2]:.2f} mm",
        ),
        (
            "RIGHT VIEW (YZ PLANE)",
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            f"Y = {ext[1]:.2f} mm",
            f"Z = {ext[2]:.2f} mm",
        ),
    ]
    # Always render Sheet 2 with the exact 1:1 calibrated orthographic rasterizer so
    # circular features are never aspect-stretched and match the calibrated mm scale bar.
    for idx, (lbl, r_vec, u_vec, c_vec, h_lbl, v_lbl) in enumerate(ortho_specs):
        res = _rasterize_mesh_view(
            verts,
            tris,
            width=inner_w,
            height=inner_h,
            right=r_vec,
            up=u_vec,
            cam_dir=c_vec,
            color_mode="material",
            material=resolved_mat,
            z_min_mm=z_min_mm,
            fixed_scale_px_per_mm=shared_scale,
        )
        panel = res.image
        _draw_dimension_callouts(panel, res.screen_bbox_px, horiz_label=h_lbl, vert_label=v_lbl)
        _paste_panel(sheet2, panel, boxes[idx], label=lbl, sublabel="1:1 Ortho")

    specs_panel = _render_scale_and_specs_panel(
        mesh,
        scale_px_per_mm=shared_scale,
        material=resolved_mat,
        width=inner_w,
        height=inner_h,
    )
    _paste_panel(
        sheet2,
        specs_panel,
        boxes[3],
        label="SCALE BAR & COORDINATE VERIFICATION",
        sublabel="Z-up mm",
    )

    # -----------------------------------------------------------------------
    # SHEET 3: Cross-Sections (X-mid, Y-mid, Z=25%, Z=55%) + Wall Highlights
    # -----------------------------------------------------------------------
    sheet3 = Image.new("RGB", (w, h), _BG_CANVAS)
    _draw_header(
        sheet3,
        title="SHEET 3 / 4 — CROSS-SECTIONS & WALL-THICKNESS HIGHLIGHTS",
        subtitle=meta_sub,
        badge_text=f"WALL TARGET >= {wall_target_mm:.1f} mm",
        badge_color=_ACCENT_CYAN,
        header_h=header_h,
    )
    manifold = _build_manifold_safe(mesh)
    x_mid = 0.5 * float(bmin[0] + bmax[0])
    y_mid = 0.5 * float(bmin[1] + bmax[1])
    z_height = max(float(ext[2]), 1e-4)
    z_max_mm = float(bmax[2])
    if z_height <= 0.6:
        z_low = z_min_mm + z_height * 0.25
        z_high = z_min_mm + z_height * 0.60
    else:
        z_low = min(z_max_mm - 0.05, z_min_mm + max(0.3, z_height * 0.25))
        z_high = min(z_max_mm - 0.05, z_min_mm + max(0.5, z_height * 0.55))

    sec_x = _slice_plane_to_shapely(mesh, manifold, axis="x", value=x_mid)
    sec_y = _slice_plane_to_shapely(mesh, manifold, axis="y", value=y_mid)
    sec_z1 = _slice_plane_to_shapely(mesh, manifold, axis="z", value=z_low)
    sec_z2 = _slice_plane_to_shapely(mesh, manifold, axis="z", value=z_high)

    sec_panels = [
        (
            f"X-MID SECTION (YZ @ X={x_mid:.1f} mm)",
            _render_2d_section_panel(
                sec_x,
                width=inner_w,
                height=inner_h,
                axis_h_label="Y",
                axis_v_label="Z",
                bounds_hint=(float(bmin[1]), float(bmin[2]), float(bmax[1]), float(bmax[2])),
                highlight_walls=True,
                wall_target_mm=wall_target_mm,
            ),
            "Red <0.45 | Amb <0.84",
        ),
        (
            f"Y-MID SECTION (XZ @ Y={y_mid:.1f} mm)",
            _render_2d_section_panel(
                sec_y,
                width=inner_w,
                height=inner_h,
                axis_h_label="X",
                axis_v_label="Z",
                bounds_hint=(float(bmin[0]), float(bmin[2]), float(bmax[0]), float(bmax[2])),
                highlight_walls=True,
                wall_target_mm=wall_target_mm,
            ),
            "Red <0.45 | Amb <0.84",
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={z_low:.2f} mm (25%)",
            _render_2d_section_panel(
                sec_z1,
                width=inner_w,
                height=inner_h,
                axis_h_label="X",
                axis_v_label="Y",
                bounds_hint=(float(bmin[0]), float(bmin[1]), float(bmax[0]), float(bmax[1])),
                highlight_walls=True,
                wall_target_mm=wall_target_mm,
            ),
            "XY Wall Check",
        ),
        (
            f"HORIZONTAL Z-SLICE @ Z={z_high:.2f} mm (55%)",
            _render_2d_section_panel(
                sec_z2,
                width=inner_w,
                height=inner_h,
                axis_h_label="X",
                axis_v_label="Y",
                bounds_hint=(float(bmin[0]), float(bmin[1]), float(bmax[0]), float(bmax[1])),
                highlight_walls=True,
                wall_target_mm=wall_target_mm,
            ),
            f"Target >= {wall_target_mm:.1f} mm",
        ),
    ]
    for idx, (lbl, panel, sub) in enumerate(sec_panels):
        _paste_panel(sheet3, panel, boxes[idx], label=lbl, sublabel=sub)

    # -----------------------------------------------------------------------
    # SHEET 4: Printability (Overhang Heatmap + Bed Footprint/CoM + QA Badge)
    # -----------------------------------------------------------------------
    qa_status = resolved_qa.status.upper() if resolved_qa is not None else "NO QA"
    qa_badge_col = (
        _ACCENT_EMERALD
        if qa_status == "PASS"
        else (_ACCENT_AMBER if qa_status in {"WARN", "NO QA"} else _ACCENT_RED)
    )
    sheet4 = Image.new("RGB", (w, h), _BG_CANVAS)
    _draw_header(
        sheet4,
        title="SHEET 4 / 4 — PRINTABILITY, OVERHANG HEATMAP & QA STATUS",
        subtitle=meta_sub,
        badge_text=f"QA: {qa_status}",
        badge_color=qa_badge_col,
        header_h=header_h,
    )

    r_oh1, u_oh1, c_oh1 = _compute_camera_basis(45.0, 28.0)
    if pw_captures is not None and "overhang" in pw_captures:
        oh_top_img = pw_captures["overhang"].copy()
    else:
        oh_top_img = _rasterize_mesh_view(
            verts,
            tris,
            width=inner_w,
            height=inner_h,
            right=r_oh1,
            up=u_oh1,
            cam_dir=c_oh1,
            color_mode="overhang",
            material=resolved_mat,
            safe_angle_deg=safe_deg,
            warn_max_angle_deg=warn_deg,
            z_min_mm=z_min_mm,
        ).image
    _paste_panel(
        sheet4,
        oh_top_img,
        boxes[0],
        label="BED-AWARE OVERHANG HEATMAP — FRONT ISO",
        sublabel=(
            f"Safe <={safe_deg:.0f}° | Warn {safe_deg:.0f}-{warn_deg:.0f}° | Red >{warn_deg:.0f}°"
        ),
    )

    r_oh2, u_oh2, c_oh2 = _compute_camera_basis(35.0, -32.0)
    oh_bot_img = _rasterize_mesh_view(
        verts,
        tris,
        width=inner_w,
        height=inner_h,
        right=r_oh2,
        up=u_oh2,
        cam_dir=c_oh2,
        color_mode="overhang",
        material=resolved_mat,
        safe_angle_deg=safe_deg,
        warn_max_angle_deg=warn_deg,
        z_min_mm=z_min_mm,
    ).image
    _paste_panel(
        sheet4,
        oh_bot_img,
        boxes[1],
        label="BED-AWARE OVERHANG HEATMAP — UNDERSIDE ISO",
        sublabel="Emerald: Bed Z<=0.15 mm",
    )

    foot_panel = _render_bed_footprint_panel(
        mesh,
        manifold,
        resolved_qa,
        width=inner_w,
        height=inner_h,
    )
    _paste_panel(
        sheet4,
        foot_panel,
        boxes[2],
        label="P2S BUILD PLATE FOOTPRINT & CoM MAP",
        sublabel="256×256 mm Textured PEI",
    )

    qa_panel = _render_qa_metrics_panel(
        mesh,
        resolved_qa,
        material=resolved_mat,
        width=inner_w,
        height=inner_h,
    )
    _paste_panel(
        sheet4,
        qa_panel,
        boxes[3],
        label="TIER 1 QA METRICS & PRINTABILITY GATE",
        sublabel=f"Status: {qa_status}",
    )

    # Save all 4 sheets and build validated RenderPackManifest
    sheets_to_save: Sequence[tuple[str, Image.Image]] = (
        (IterationFiles.SHEET1_ISO, sheet1),
        (IterationFiles.SHEET2_ORTHO_DIMS, sheet2),
        (IterationFiles.SHEET3_SECTIONS, sheet3),
        (IterationFiles.SHEET4_PRINTABILITY, sheet4),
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
    "RasterViewResult",
    "generate_render_pack",
    "generate_render_pack_for_iteration_dir",
]
