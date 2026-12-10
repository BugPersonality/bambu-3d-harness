"""Shared Pillow 2D engineering panels, chrome helpers, and bed-footprint maps."""

from __future__ import annotations

import io
import math
import os
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import manifold3d
import numpy as np
import shapely
import trimesh
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon
from shapely.geometry import box as shapely_box
from shapely.geometry.base import BaseGeometry

from harness.cad_lib.profiles import default_calibration_profile
from harness.config import BED_FOOTPRINT_Z_MAX_MM, WALL_HARD_FAIL_MM, WALL_WARN_MM
from harness.contracts import (
    CalibrationProfile,
    FloatingIsland,
    GeometryQAReport,
    OverhangSummary,
    StabilitySummary,
    Vec3,
    WallThicknessSummary,
)
from harness.io_atomic import atomic_write_bytes
from harness.mesh.slicing import (
    build_manifold_safe,
    iter_polygons,
    morphological_thin_overlay,
    slice_plane_to_shapely,
)
from harness.validators.geometry_checks import (
    OVERHANG_HIGH_RISK_MIN_AREA_MM2,
    OVERHANG_WARN_MIN_AREA_MM2,
    resolve_purge_exclusion_y_mm,
    resolve_wrapping_exclude_rect_mm,
)

# Dark engineering studio color palette
BG_CANVAS: Final[tuple[int, int, int]] = (15, 17, 23)
BG_PANEL: Final[tuple[int, int, int]] = (22, 26, 36)
BG_HEADER: Final[tuple[int, int, int]] = (18, 22, 31)
BORDER_COLOR: Final[tuple[int, int, int]] = (52, 62, 82)
GRID_COLOR: Final[tuple[int, int, int]] = (36, 43, 58)
TEXT_PRIMARY: Final[tuple[int, int, int]] = (241, 245, 249)
TEXT_SECONDARY: Final[tuple[int, int, int]] = (148, 163, 184)
ACCENT_CYAN: Final[tuple[int, int, int]] = (56, 189, 248)
ACCENT_EMERALD: Final[tuple[int, int, int]] = (16, 185, 129)
ACCENT_AMBER: Final[tuple[int, int, int]] = (245, 158, 11)
ACCENT_RED: Final[tuple[int, int, int]] = (239, 68, 68)
ACCENT_BLUE: Final[tuple[int, int, int]] = (96, 165, 250)

_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)

ColorRGB = tuple[int, int, int]
ColorRGBA = tuple[int, int, int, int]
Color = ColorRGB | ColorRGBA


@dataclass(frozen=True)
class ColoredSectionLayer:
    """Single colored body/filament 2D Shapely cross-section for multi-color Sheet 3/5."""

    geom: BaseGeometry
    rgb: ColorRGB
    label: str = ""


def _resolve_section_fill_and_outline(rgb: ColorRGB) -> tuple[ColorRGB, ColorRGB]:
    """Return ``(fill_rgb, outline_rgb)`` keeping very dark filaments legible on dark panels."""
    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    if luma < 42.0:
        return ((max(r, 44), max(g, 49), max(b, 60)), (138, 152, 174))
    return ((r, g, b), (10, 14, 22))


def _draw_section_color_legend(
    draw: ImageDraw.ImageDraw,
    entries: Sequence[tuple[ColorRGB, str]],
    *,
    width: int,
) -> None:
    """Draw a compact top color/slot legend bar inside a multi-color cross-section panel."""
    if not entries:
        return
    font_leg = load_font(11)
    max_items = 6
    shown = list(entries[:max_items])
    extra = max(0, len(entries) - len(shown))

    swatch = 10
    gap_x = 12
    pad_x = 8
    pad_y = 4
    items_measured: list[tuple[ColorRGB, str, int]] = []
    total_w = pad_x * 2
    for rgb, raw_label in shown:
        label = raw_label.strip() or f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
        if len(label) > 20:
            label = label[:17] + "..."
        tb = draw.textbbox((0, 0), label, font=font_leg)
        tw = int(tb[2] - tb[0])
        item_w = swatch + 5 + tw
        items_measured.append((rgb, label, item_w))
        total_w += item_w
    if len(items_measured) > 1:
        total_w += gap_x * (len(items_measured) - 1)
    if extra > 0:
        extra_lbl = f"+{extra}"
        eb = draw.textbbox((0, 0), extra_lbl, font=font_leg)
        total_w += gap_x + int(eb[2] - eb[0])
    else:
        extra_lbl = ""

    box_x0 = 10
    box_y0 = 6
    box_x1 = min(width - 10, box_x0 + total_w)
    box_y1 = box_y0 + swatch + 2 * pad_y + 2
    draw.rounded_rectangle(
        [box_x0, box_y0, box_x1, box_y1],
        radius=5,
        fill=(15, 19, 28),
        outline=BORDER_COLOR,
        width=1,
    )

    cx = box_x0 + pad_x
    cy = box_y0 + pad_y
    for rgb, label, item_w in items_measured:
        if cx + swatch + 16 > box_x1 - 4:
            break
        fill_rgb, _ = _resolve_section_fill_and_outline(rgb)
        draw.rectangle(
            [cx, cy + 1, cx + swatch, cy + 1 + swatch],
            fill=fill_rgb,
            outline=(226, 232, 240),
            width=1,
        )
        draw.text((cx + swatch + 5, cy - 1), label, fill=TEXT_PRIMARY, font=font_leg)
        cx += item_w + gap_x
    if extra_lbl and cx + 16 < box_x1:
        draw.text((cx, cy - 1), extra_lbl, fill=TEXT_SECONDARY, font=font_leg)


def normalize_zero(value: float, *, eps: float = 1e-9) -> float:
    """Normalize IEEE-754 negative zero and sub-epsilon noise to positive ``0.0``."""
    v = float(value)
    return 0.0 if abs(v) < eps else v


def format_mm(value: float, decimals: int = 2) -> str:
    """Format a millimeter coordinate without IEEE-754 ``-0.00`` display artifacts."""
    norm = normalize_zero(value)
    if math.isfinite(norm) and abs(norm) < 0.5 * (10.0 ** (-decimals)):
        norm = 0.0
    return f"{norm:.{decimals}f}"


_FONT_CACHE_LOCAL = threading.local()


def _load_font_uncached(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp monospace/sans font with thread-local cache (FreeType-safe)."""
    cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] | None = getattr(
        _FONT_CACHE_LOCAL, "fonts", None
    )
    if cache is None:
        cache = {}
        _FONT_CACHE_LOCAL.fonts = cache
    cached = cache.get(size)
    if cached is not None:
        return cached
    font = _load_font_uncached(size)
    cache[size] = font
    return font


def draw_shapely_geometry(
    draw: ImageDraw.ImageDraw,
    geom: BaseGeometry,
    to_px: Callable[[float, float], tuple[float, float]],
    *,
    fill: Color | None,
    outline: Color | None,
    hole_fill: Color | None = None,
    outline_width: int = 1,
) -> None:
    """Draw exterior polygons and interior holes of any Shapely geometry onto a Pillow canvas."""
    for poly in iter_polygons(geom):
        ext = [to_px(float(x), float(y)) for x, y in poly.exterior.coords]
        if len(ext) >= 3:
            if fill is not None:
                draw.polygon(ext, fill=fill, outline=outline if outline_width == 1 else None)
            if outline is not None and (fill is None or outline_width > 1):
                draw.line(ext, fill=outline, width=outline_width)
        for interior in poly.interiors:
            hole = [to_px(float(x), float(y)) for x, y in interior.coords]
            if len(hole) >= 3:
                if hole_fill is not None:
                    draw.polygon(
                        hole, fill=hole_fill, outline=outline if outline_width == 1 else None
                    )
                if outline is not None and (hole_fill is None or outline_width > 1):
                    draw.line(hole, fill=outline, width=max(1, outline_width - 1))


def _choose_grid_step(span: float, *, small_step: float = 5.0, max_lines: int = 200) -> float:
    """Choose a clean millimeter grid pitch bounded to at most ``max_lines`` lines."""
    if not math.isfinite(span) or span <= 0.0:
        return small_step
    if span <= 80.0 and small_step <= 5.0:
        step = small_step
    elif span <= 180.0:
        step = 10.0
    else:
        step = 20.0
    if span / step <= max_lines:
        return step
    raw_step = span / max_lines
    exp = math.floor(math.log10(raw_step))
    base = 10.0**exp
    for mult in (1.0, 2.0, 5.0, 10.0):
        candidate = mult * base
        if candidate >= raw_step:
            return candidate
    return raw_step


def draw_mm_grid(
    draw: ImageDraw.ImageDraw,
    to_px: Callable[[float, float], tuple[float, float]],
    *,
    u_min: float,
    u_max: float,
    v_min: float,
    v_max: float,
    grid_step: float,
    color: Color,
    clip_box: tuple[float, float, float, float] | None = None,
    max_lines_per_axis: int = 200,
) -> None:
    """Draw a millimeter reference grid over ``[u_min..u_max] x [v_min..v_max]``."""
    if not (
        math.isfinite(u_min)
        and math.isfinite(u_max)
        and math.isfinite(v_min)
        and math.isfinite(v_max)
        and math.isfinite(grid_step)
        and grid_step > 0.0
    ):
        return

    lo_u, hi_u = (u_min, u_max) if u_min <= u_max else (u_max, u_min)
    lo_v, hi_v = (v_min, v_max) if v_min <= v_max else (v_max, v_min)
    span = max(hi_u - lo_u, hi_v - lo_v)
    effective_step = grid_step
    if span > 0.0 and (span / effective_step) > max_lines_per_axis:
        effective_step = _choose_grid_step(
            span, small_step=grid_step, max_lines=max_lines_per_axis
        )

    iu_start = math.floor(lo_u / effective_step)
    iu_end = math.ceil(hi_u / effective_step)
    iv_start = math.floor(lo_v / effective_step)
    iv_end = math.ceil(hi_v / effective_step)

    for iu in range(iu_start, iu_end + 1):
        gx = iu * effective_step
        p0 = to_px(gx, lo_v)
        p1 = to_px(gx, hi_v)
        if clip_box is None:
            draw.line([p0, p1], fill=color, width=1)
        elif clip_box[0] <= p0[0] <= clip_box[2]:
            draw.line([p0[0], clip_box[1], p0[0], clip_box[3]], fill=color, width=1)

    for iv in range(iv_start, iv_end + 1):
        gy = iv * effective_step
        p0 = to_px(lo_u, gy)
        p1 = to_px(hi_u, gy)
        if clip_box is None:
            draw.line([p0, p1], fill=color, width=1)
        elif clip_box[1] <= p0[1] <= clip_box[3]:
            draw.line([clip_box[0], p0[1], clip_box[2], p0[1]], fill=color, width=1)


def draw_header(
    canvas: Image.Image,
    *,
    title: str,
    subtitle: str,
    badge_text: str | None = None,
    badge_color: ColorRGB = ACCENT_CYAN,
    header_h: int = 72,
) -> None:
    """Draw top dark-studio title bar and optional status badge on a sheet canvas."""
    draw = ImageDraw.Draw(canvas)
    w = canvas.width
    draw.rectangle([0, 0, w, header_h], fill=BG_HEADER)
    draw.line([0, header_h - 1, w, header_h - 1], fill=BORDER_COLOR, width=2)

    font_title = load_font(21)
    font_sub = load_font(12)
    draw.text((24, 12), title, fill=TEXT_PRIMARY, font=font_title)
    draw.text((24, 44), subtitle, fill=TEXT_SECONDARY, font=font_sub)

    if badge_text:
        font_badge = load_font(15)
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
            outline=TEXT_PRIMARY,
            width=1,
        )
        draw.text((bx0 + pad_x, by0 + pad_y - 1), badge_text, fill=(10, 12, 18), font=font_badge)


def paste_panel(
    canvas: Image.Image,
    panel_img: Image.Image,
    box: tuple[int, int, int, int],
    *,
    label: str,
    sublabel: str = "",
) -> None:
    """Paste ``panel_img`` in a framed studio panel box with title and right-aligned sublabel."""
    x0, y0, x1, y1 = box
    pw, ph = x1 - x0, y1 - y0
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x0, y0, x1, y1], fill=BG_PANEL, outline=BORDER_COLOR, width=2)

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
    draw.line([x0 + 1, y0 + label_h, x1 - 1, y0 + label_h], fill=BORDER_COLOR, width=1)
    font_lbl = load_font(14)
    font_sub = load_font(12)
    draw.text((x0 + 12, y0 + 7), label, fill=TEXT_PRIMARY, font=font_lbl)
    if sublabel:
        sb = draw.textbbox((0, 0), sublabel, font=font_sub)
        draw.text(
            (x1 - 12 - (sb[2] - sb[0]), y0 + 8),
            sublabel,
            fill=TEXT_SECONDARY,
            font=font_sub,
        )


def draw_axes_triad(
    img: Image.Image,
    right: np.ndarray,
    up: np.ndarray,
    *,
    origin: tuple[int, int] = (46, 0),
    length: float = 26.0,
) -> None:
    """Draw a compact CAD X/Y/Z orientation triad in the bottom-left corner of ``img``."""
    draw = ImageDraw.Draw(img)
    ox = origin[0]
    oy = img.height - 38 if origin[1] == 0 else origin[1]
    font = load_font(11)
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


def draw_dimension_callouts(
    img: Image.Image,
    screen_bbox_px: tuple[float, float, float, float],
    *,
    horiz_label: str,
    vert_label: str,
) -> None:
    """Draw engineering mm dimension arrows and text callouts outside the projected silhouette."""
    draw = ImageDraw.Draw(img)
    font = load_font(13)
    x0, y0, x1, y1 = screen_bbox_px
    x0 = max(36.0, min(img.width - 60.0, x0))
    x1 = max(x0 + 10.0, min(img.width - 56.0, x1))
    y0 = max(36.0, min(img.height - 50.0, y0))
    y1 = max(y0 + 10.0, min(img.height - 32.0, y1))

    # Horizontal dimension line above silhouette
    dim_y = max(28.0, y0 - 18.0)
    draw.line([x0, y0 - 3, x0, dim_y - 4], fill=ACCENT_CYAN, width=1)
    draw.line([x1, y0 - 3, x1, dim_y - 4], fill=ACCENT_CYAN, width=1)
    draw.line([x0, dim_y, x1, dim_y], fill=ACCENT_CYAN, width=2)
    draw.polygon([(x0, dim_y), (x0 + 7, dim_y - 3), (x0 + 7, dim_y + 3)], fill=ACCENT_CYAN)
    draw.polygon([(x1, dim_y), (x1 - 7, dim_y - 3), (x1 - 7, dim_y + 3)], fill=ACCENT_CYAN)
    hb = draw.textbbox((0, 0), horiz_label, font=font)
    hw, hh = hb[2] - hb[0], hb[3] - hb[1]
    hx = 0.5 * (x0 + x1) - hw / 2.0
    hy = max(3.0, dim_y - hh - 8.0)
    draw.rectangle([hx - 4, hy - 2, hx + hw + 4, hy + hh + 2], fill=BG_PANEL)
    draw.text((hx, hy), horiz_label, fill=TEXT_PRIMARY, font=font)

    # Vertical dimension line right of silhouette
    dim_x = min(img.width - 28.0, x1 + 18.0)
    draw.line([x1 + 3, y0, dim_x + 4, y0], fill=ACCENT_CYAN, width=1)
    draw.line([x1 + 3, y1, dim_x + 4, y1], fill=ACCENT_CYAN, width=1)
    draw.line([dim_x, y0, dim_x, y1], fill=ACCENT_CYAN, width=2)
    draw.polygon([(dim_x, y0), (dim_x - 3, y0 + 7), (dim_x + 3, y0 + 7)], fill=ACCENT_CYAN)
    draw.polygon([(dim_x, y1), (dim_x - 3, y1 - 7), (dim_x + 3, y1 - 7)], fill=ACCENT_CYAN)
    vb = draw.textbbox((0, 0), vert_label, font=font)
    vw, vh = vb[2] - vb[0], vb[3] - vb[1]
    vx = min(img.width - vw - 6.0, dim_x + 6.0)
    vy = 0.5 * (y0 + y1) - vh / 2.0
    draw.rectangle([vx - 3, vy - 2, vx + vw + 3, vy + vh + 2], fill=BG_PANEL)
    draw.text((vx, vy), vert_label, fill=TEXT_PRIMARY, font=font)


def render_2d_section_panel(
    geom: BaseGeometry,
    *,
    width: int,
    height: int,
    axis_h_label: str,
    axis_v_label: str,
    bounds_hint: tuple[float, float, float, float],
    highlight_walls: bool = True,
    wall_target_mm: float = 1.2,
    wall_hard_fail_mm: float = WALL_HARD_FAIL_MM,
    wall_warn_mm: float = WALL_WARN_MM,
    colored_layers: Sequence[ColoredSectionLayer] | None = None,
    legend_entries: Sequence[tuple[ColorRGB, str]] | None = None,
) -> Image.Image:
    """Render a crisp 2D cross-section panel with grid, cut polygon(s), and wall highlights.

    When ``colored_layers`` is provided for multi-color AMS assemblies, preserves each
    body/filament's distinct RGB fill color with crisp dark outlines and a compact top
    color/slot legend while keeping single-material styling unchanged.
    """
    img = Image.new("RGB", (width, height), BG_PANEL)
    draw = ImageDraw.Draw(img)
    font_sm = load_font(12)

    active_layers = [layer for layer in (colored_layers or ()) if not layer.geom.is_empty]
    is_multicolor = bool(colored_layers)

    u_min, v_min, u_max, v_max = bounds_hint
    if not geom.is_empty:
        gb = geom.bounds
        u_min = min(u_min, gb[0])
        v_min = min(v_min, gb[1])
        u_max = max(u_max, gb[2])
        v_max = max(v_max, gb[3])
    for layer in active_layers:
        gb = layer.geom.bounds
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

    grid_step = _choose_grid_step(max(span_u, span_v), small_step=5.0, max_lines=200)
    draw_mm_grid(
        draw,
        to_px,
        u_min=u_min,
        u_max=u_max,
        v_min=v_min,
        v_max=v_max,
        grid_step=grid_step,
        color=GRID_COLOR,
        clip_box=(12.0, 12.0, float(width - 12), float(height - 18)),
    )

    if is_multicolor:
        if not active_layers and geom.is_empty:
            draw.text(
                (width // 2 - 70, height // 2 - 8),
                "No solid intersection",
                fill=TEXT_SECONDARY,
                font=font_sm,
            )
        else:
            if active_layers:
                for layer in active_layers:
                    fill_rgb, outline_rgb = _resolve_section_fill_and_outline(layer.rgb)
                    draw_shapely_geometry(
                        draw,
                        layer.geom,
                        to_px,
                        fill=fill_rgb,
                        outline=outline_rgb,
                        hole_fill=BG_PANEL,
                        outline_width=2,
                    )
            else:
                draw_shapely_geometry(
                    draw,
                    geom,
                    to_px,
                    fill=(36, 98, 122),
                    outline=ACCENT_CYAN,
                    hole_fill=BG_PANEL,
                    outline_width=1,
                )
            if highlight_walls and not geom.is_empty:
                fail_geom = morphological_thin_overlay(geom, wall_hard_fail_mm)
                if not fail_geom.is_empty:
                    draw_shapely_geometry(
                        draw,
                        fail_geom,
                        to_px,
                        fill=None,
                        outline=ACCENT_RED,
                        outline_width=2,
                    )

        resolved_legend: list[tuple[ColorRGB, str]] = []
        if legend_entries:
            resolved_legend = list(legend_entries)
        else:
            seen_rgb: set[ColorRGB] = set()
            for layer in colored_layers or ():
                if layer.rgb not in seen_rgb:
                    seen_rgb.add(layer.rgb)
                    resolved_legend.append((layer.rgb, layer.label))
        if resolved_legend:
            _draw_section_color_legend(draw, resolved_legend, width=width)
    elif geom.is_empty:
        draw.text(
            (width // 2 - 70, height // 2 - 8),
            "No solid intersection",
            fill=TEXT_SECONDARY,
            font=font_sm,
        )
    else:
        draw_shapely_geometry(
            draw,
            geom,
            to_px,
            fill=(36, 98, 122),
            outline=ACCENT_CYAN,
            hole_fill=BG_PANEL,
            outline_width=1,
        )
        if highlight_walls:
            below_target = morphological_thin_overlay(geom, wall_target_mm)
            warn_geom = morphological_thin_overlay(geom, wall_warn_mm)
            fail_geom = morphological_thin_overlay(geom, wall_hard_fail_mm)
            if not below_target.is_empty:
                draw_shapely_geometry(
                    draw,
                    below_target,
                    to_px,
                    fill=(59, 130, 246),
                    outline=None,
                    hole_fill=BG_PANEL,
                )
            if not warn_geom.is_empty:
                draw_shapely_geometry(
                    draw, warn_geom, to_px, fill=ACCENT_AMBER, outline=None, hole_fill=BG_PANEL
                )
            if not fail_geom.is_empty:
                draw_shapely_geometry(
                    draw, fail_geom, to_px, fill=ACCENT_RED, outline=None, hole_fill=BG_PANEL
                )
            draw_shapely_geometry(
                draw, geom, to_px, fill=None, outline=ACCENT_CYAN, outline_width=2
            )

    draw.text(
        (12, height - 22),
        f"{axis_h_label}: {span_u:.1f} mm  |  {axis_v_label}: {span_v:.1f} mm  |  "
        f"Grid: {grid_step:.0f} mm",
        fill=TEXT_SECONDARY,
        font=font_sm,
    )
    return img


def _describe_plate_overhang(
    bmin_x: float,
    bmax_x: float,
    bmin_y: float,
    bmax_y: float,
    bx: float,
    by: float,
    tol: float = 0.2,
) -> tuple[bool, str]:
    """Check canonical centered XY coordinates against ``[-bx/2, +bx/2] x [-by/2, +by/2]``."""
    half_x = bx * 0.5
    half_y = by * 0.5
    over_neg_x = max(0.0, (-half_x) - bmin_x)
    over_pos_x = max(0.0, bmax_x - half_x)
    over_neg_y = max(0.0, (-half_y) - bmin_y)
    over_pos_y = max(0.0, bmax_y - half_y)
    parts: list[str] = []
    if over_pos_x > tol:
        parts.append(f"+{over_pos_x:.1f} mm +X")
    if over_neg_x > tol:
        parts.append(f"+{over_neg_x:.1f} mm -X")
    if over_pos_y > tol:
        parts.append(f"+{over_pos_y:.1f} mm +Y")
    if over_neg_y > tol:
        parts.append(f"+{over_neg_y:.1f} mm -Y")
    return (len(parts) > 0, ", ".join(parts))


def render_bed_footprint_panel(
    mesh: trimesh.Trimesh,
    manifold: manifold3d.Manifold | None,
    qa_report: GeometryQAReport | None,
    *,
    profile: CalibrationProfile | None = None,
    width: int,
    height: int,
) -> Image.Image:
    """Render build-plate footprint, safe AMS envelope, cutter keep-out zone, and CoM map.

    Maps canonical centered CAD coordinates ``[-bx/2, +bx/2] x [-by/2, +by/2]`` directly
    onto the ``[0, bx] x [0, by]`` build plate via fixed ``(+bx/2, +by/2)`` transform with
    ZERO silent per-part auto-centering; overflowing geometry is shaded bright red with an
    ``OFF-PLATE`` warning banner.
    """
    cal = profile or default_calibration_profile()
    img = Image.new("RGB", (width, height), BG_PANEL)
    draw = ImageDraw.Draw(img)
    font_sm = load_font(12)
    font_banner = load_font(13)

    bx, by, _ = cal.build_volume_mm
    sx, sy, _ = cal.safe_ams_envelope_mm
    cx, cy = cal.cutter_exclusion_zone_mm
    purge_y = resolve_purge_exclusion_y_mm(cal)
    wrap_rect = resolve_wrapping_exclude_rect_mm(cal)

    bmin = mesh.bounds[0]
    bmax = mesh.bounds[1]
    shift_x = bx * 0.5
    shift_y = by * 0.5

    is_off_plate, overhang_desc = _describe_plate_overhang(
        float(bmin[0]), float(bmax[0]), float(bmin[1]), float(bmax[1]), bx, by
    )

    plate_min_x = float(bmin[0]) + shift_x
    plate_max_x = float(bmax[0]) + shift_x
    plate_min_y = float(bmin[1]) + shift_y
    plate_max_y = float(bmax[1]) + shift_y

    pad_x = 24
    top_pad = 36 if is_off_plate else 12
    bot_pad = 30
    if is_off_plate:
        margin_mm = 10.0
        view_x0 = min(0.0, plate_min_x) - margin_mm
        view_x1 = max(bx, plate_max_x) + margin_mm
        view_y0 = min(0.0, plate_min_y) - margin_mm
        view_y1 = max(by, plate_max_y) + margin_mm
    else:
        view_x0, view_x1 = 0.0, bx
        view_y0, view_y1 = 0.0, by

    view_w = max(view_x1 - view_x0, 1.0)
    view_h = max(view_y1 - view_y0, 1.0)
    avail_w = max(40.0, float(width - 2 * pad_x))
    avail_h = max(40.0, float(height - top_pad - bot_pad))
    scale = min(avail_w / view_w, avail_h / view_h)
    used_w_px = view_w * scale
    used_h_px = view_h * scale
    ox = (width - used_w_px) * 0.5
    oy = top_pad + (avail_h - used_h_px) * 0.5

    def plate_to_px(px_mm: float, py_mm: float) -> tuple[float, float]:
        return (
            ox + (px_mm - view_x0) * scale,
            oy + used_h_px - (py_mm - view_y0) * scale,
        )

    # Full build plate [0, bx] x [0, by] (canonical CAD [-bx/2, +bx/2] x [-by/2, +by/2])
    p_x0, p_y1 = plate_to_px(0.0, 0.0)
    p_x1, p_y0 = plate_to_px(bx, by)
    draw.rectangle(
        [p_x0, p_y0, p_x1, p_y1],
        fill=(28, 33, 45),
        outline=ACCENT_RED if is_off_plate else (110, 125, 148),
        width=3 if is_off_plate else 2,
    )
    # 32 mm grid lines
    for mm in range(32, int(bx), 32):
        gx, _ = plate_to_px(float(mm), 0.0)
        draw.line([gx, p_y0, gx, p_y1], fill=GRID_COLOR, width=1)
    for mm in range(32, int(by), 32):
        _, gy = plate_to_px(0.0, float(mm))
        draw.line([p_x0, gy, p_x1, gy], fill=GRID_COLOR, width=1)

    # Safe AMS envelope
    ams_mx = (bx - sx) / 2.0
    ams_my = (by - sy) / 2.0
    ax0, ay1 = plate_to_px(ams_mx, ams_my)
    ax1, ay0 = plate_to_px(ams_mx + sx, ams_my + sy)
    draw.rectangle([ax0, ay0, ax1, ay1], outline=(80, 125, 190), width=1)

    # Front nozzle purge strip (bed Y in [0, purge_y], e.g. [0, 12] mm)
    if purge_y > 0.0:
        pz_x0, pz_y1 = plate_to_px(0.0, 0.0)
        pz_x1, pz_y0 = plate_to_px(bx, min(purge_y, by))
        draw.rectangle(
            [pz_x0, pz_y0, pz_x1, pz_y1],
            fill=(102, 68, 18),
            outline=ACCENT_AMBER,
            width=1,
        )
        if (pz_x1 - pz_x0) >= 84.0 and (pz_y1 - pz_y0) >= 9.0:
            label_x = pz_x0 + max(18.0, cx * scale + 6.0)
            draw.text(
                (label_x, pz_y0 + 1.0),
                f"PURGE Y<={purge_y:g}mm",
                fill=ACCENT_AMBER,
                font=load_font(9),
            )

    # Rear-right P2S wrapping exclude area (bed X in [153, 216], Y in [235, 256] mm)
    if wrap_rect is not None:
        wx0, wy0, wx1, wy1 = wrap_rect
        wr_x0, wr_y1 = plate_to_px(wx0, wy0)
        wr_x1, wr_y0 = plate_to_px(wx1, wy1)
        draw.rectangle(
            [wr_x0, wr_y0, wr_x1, wr_y1],
            fill=(78, 34, 118),
            outline=(192, 132, 252),
            width=2,
        )
        if (wr_x1 - wr_x0) >= 42.0 and (wr_y1 - wr_y0) >= 11.0:
            draw.text(
                (wr_x0 + 4.0, wr_y0 + 2.0),
                "WRAP EXCL",
                fill=(233, 213, 255),
                font=load_font(9),
            )

    # Front-left filament cutter exclusion zone
    if cx > 0.0 and cy > 0.0:
        cx0, cy1 = plate_to_px(0.0, 0.0)
        cx1, cy0 = plate_to_px(cx, cy)
        draw.rectangle([cx0, cy0, cx1, cy1], fill=(120, 32, 36), outline=ACCENT_RED, width=2)

    # XY projection footprint + bed contact slice (only mark bed contact when |z_min| <= 0.15 mm)
    z_min = float(bmin[2])
    z_span = max(float(bmax[2] - z_min), 0.1)
    low_geom = slice_plane_to_shapely(
        mesh, manifold, axis="z", value=z_min + min(0.10, max(0.02, z_span * 0.2))
    )
    foot_geom = low_geom if abs(z_min) <= BED_FOOTPRINT_Z_MAX_MM else Polygon()
    mid_geom = slice_plane_to_shapely(mesh, manifold, axis="z", value=z_min + z_span * 0.5)
    env_geom = shapely.unary_union([g for g in (low_geom, mid_geom) if not g.is_empty])

    def _cad_to_plate_px(x_mm: float, y_mm: float) -> tuple[float, float]:
        return plate_to_px(x_mm + shift_x, y_mm + shift_y)

    if not env_geom.is_empty:
        draw_shapely_geometry(
            draw, env_geom, _cad_to_plate_px, fill=(40, 82, 132), outline=ACCENT_BLUE
        )
    if not foot_geom.is_empty:
        draw_shapely_geometry(
            draw, foot_geom, _cad_to_plate_px, fill=(20, 140, 102), outline=ACCENT_EMERALD
        )
        hull = foot_geom.convex_hull
        if not hull.is_empty:
            draw_shapely_geometry(
                draw,
                hull,
                _cad_to_plate_px,
                fill=None,
                outline=(167, 243, 208),
                outline_width=2,
            )

    if is_off_plate:
        plate_cad_rect = shapely_box(-shift_x, -shift_y, shift_x, shift_y)
        off_parts = [
            g.difference(plate_cad_rect)
            for g in (env_geom, foot_geom)
            if not g.is_empty
        ]
        overflow_geom = shapely.unary_union([g for g in off_parts if not g.is_empty])
        if overflow_geom.is_empty:
            # Fallback to bounding-box overflow if slice planes missed a protruding feature
            overflow_geom = shapely_box(
                float(bmin[0]), float(bmin[1]), float(bmax[0]), float(bmax[1])
            ).difference(plate_cad_rect)
        if not overflow_geom.is_empty:
            draw_shapely_geometry(
                draw,
                overflow_geom,
                _cad_to_plate_px,
                fill=ACCENT_RED,
                outline=(255, 255, 255),
                outline_width=2,
            )
        # Re-stroke plate boundary on top so the overhang cut-line is unmistakable
        draw.rectangle([p_x0, p_y0, p_x1, p_y1], outline=ACCENT_RED, width=3)
        banner_msg = f"OFF-PLATE: {overhang_desc} (NOT CENTERED)"
        draw.rectangle([8, 4, width - 8, 28], fill=(153, 27, 27), outline=ACCENT_RED, width=1)
        draw.text((16, 9), banner_msg, fill=(255, 255, 255), font=font_banner)

    if qa_report is not None and qa_report.stability is not None:
        com_x, com_y, _ = qa_report.stability.com_cad_mm
        com_ok = qa_report.stability.com_inside_support_hull
    else:
        com_pt = np.asarray(
            mesh.center_mass if mesh.is_watertight else mesh.centroid,
            dtype=np.float64,
        )
        if com_pt.shape != (3,) or not np.all(np.isfinite(com_pt)):
            com_pt = np.asarray(mesh.vertices, dtype=np.float64).mean(axis=0)
        com_x, com_y = float(com_pt[0]), float(com_pt[1])
        com_ok = True

    mx, my = plate_to_px(com_x + shift_x, com_y + shift_y)
    com_col = ACCENT_AMBER if com_ok else ACCENT_RED
    draw.ellipse([mx - 5, my - 5, mx + 5, my + 5], fill=com_col, outline=(10, 12, 18), width=1)
    draw.line([mx - 9, my, mx + 9, my], fill=com_col, width=1)
    draw.line([mx, my - 9, mx, my + 9], fill=com_col, width=1)

    draw.text(
        (14, height - 22),
        f"Plate [-{shift_x:g},+{shift_x:g}]×[-{shift_y:g},+{shift_y:g}] | "
        "Red:Cutter/Off | Amber:Purge | Violet:Wrap | Green:Bed | + CoM",
        fill=TEXT_SECONDARY,
        font=font_sm,
    )
    return img


def render_qa_metrics_panel(
    mesh: trimesh.Trimesh,
    qa_report: GeometryQAReport | None,
    *,
    material: str,
    profile: CalibrationProfile | None = None,
    width: int,
    height: int,
) -> Image.Image:
    """Render structured Tier 1 QA metrics & findings summary panel."""
    cal = profile or default_calibration_profile()
    img = Image.new("RGB", (width, height), BG_PANEL)
    draw = ImageDraw.Draw(img)
    font_hd = load_font(15)
    font_row = load_font(13)
    font_sm = load_font(12)

    sx, sy, sz = cal.safe_ams_envelope_mm
    bmin, bmax = mesh.bounds[0], mesh.bounds[1]
    ext = bmax - bmin
    y = 14
    draw.text(
        (16, y),
        f"PRINTABILITY SUMMARY ({material})",
        fill=TEXT_PRIMARY,
        font=font_hd,
    )
    y += 26

    rows: list[tuple[str, str, ColorRGB]] = []
    if qa_report is not None:
        status_col = (
            ACCENT_EMERALD
            if qa_report.status == "pass"
            else (ACCENT_AMBER if qa_report.status == "warn" else ACCENT_RED)
        )
        rows.append(("Tier 1 Status", qa_report.status.upper(), status_col))
        rows.append(
            (
                "Manifold / Watertight",
                f"{'YES' if qa_report.is_manifold else 'NO'} / "
                f"{'YES' if qa_report.is_watertight else 'NO'} (solids={qa_report.solid_count})",
                ACCENT_EMERALD if qa_report.is_manifold else ACCENT_RED,
            )
        )
        rows.append(
            (
                "BBox (W×D×H mm)",
                f"{format_mm(qa_report.bbox_mm[0], 1)} × {format_mm(qa_report.bbox_mm[1], 1)} × "
                f"{format_mm(qa_report.bbox_mm[2], 1)}  "
                f"(Z_min={format_mm(qa_report.z_min_mm, 2)})",
                ACCENT_RED if qa_report.exceeds_build_volume else TEXT_PRIMARY,
            )
        )
        zone_warn = any(
            f.code in {"PURGE_EXCLUSION_ZONE", "WRAPPING_EXCLUSION_ZONE"}
            for f in qa_report.findings
        )
        ams_ok = (
            not qa_report.exceeds_safe_ams_envelope
            and not qa_report.intersects_cutter_zone
            and not zone_warn
        )
        rows.append(
            (
                "Envelope / Zones",
                f"SAFE AMS (<={sx:g}×{sy:g}×{sz:g}mm)"
                if ams_ok
                else "CHECK ENVELOPE / EXCLUDE ZONES",
                ACCENT_EMERALD if ams_ok else ACCENT_AMBER,
            )
        )
        if qa_report.walls is not None:
            mw = qa_report.walls.min_detected_mm
            mw_str = f"{mw:.2f} mm" if mw is not None else "n/a"
            w_col = (
                ACCENT_RED
                if qa_report.walls.hard_fail_count > 0
                else (ACCENT_AMBER if qa_report.walls.warn_count > 0 else ACCENT_EMERALD)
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
                ACCENT_RED
                if oh.high_risk_area_mm2 > OVERHANG_HIGH_RISK_MIN_AREA_MM2
                else (
                    ACCENT_AMBER
                    if oh.warn_area_mm2 > OVERHANG_WARN_MIN_AREA_MM2
                    else ACCENT_EMERALD
                )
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
                ACCENT_RED if qa_report.floating_islands else TEXT_PRIMARY,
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
                    ACCENT_RED
                    if not st.com_inside_support_hull
                    else (ACCENT_AMBER if st.auto_brim_recommended else ACCENT_EMERALD),
                )
            )
    else:
        rows.append(("Tier 1 Status", "NOT RUN YET", ACCENT_AMBER))
        rows.append(
            ("BBox (W×D×H mm)", f"{ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f}", TEXT_PRIMARY)
        )
        rows.append(("Triangles", f"{len(mesh.faces):,}", TEXT_PRIMARY))

    for label, val, color in rows:
        draw.text((16, y), f"{label}:", fill=TEXT_SECONDARY, font=font_row)
        draw.text((246, y), val, fill=color, font=font_row)
        y += 24

    y += 8
    draw.line([16, y, width - 16, y], fill=BORDER_COLOR, width=1)
    y += 10
    draw.text((16, y), "KEY FINDINGS:", fill=TEXT_SECONDARY, font=font_sm)
    y += 18

    if qa_report is not None and qa_report.findings:
        for finding in qa_report.findings[:5]:
            f_col = (
                ACCENT_RED
                if finding.severity.value in {"fail", "critical"}
                else (ACCENT_AMBER if finding.severity.value == "warn" else ACCENT_CYAN)
            )
            msg = f"[{finding.severity.value.upper()}] {finding.code}: {finding.message}"
            if len(msg) > 84:
                msg = msg[:81] + "..."
            draw.text((16, y), msg, fill=f_col, font=font_sm)
            y += 18
    else:
        draw.text((16, y), "No blocking findings reported.", fill=ACCENT_EMERALD, font=font_sm)

    return img


def render_scale_and_specs_panel(
    mesh: trimesh.Trimesh,
    *,
    scale_px_per_mm: float,
    material: str,
    profile: CalibrationProfile | None = None,
    volume_cm3: float | None = None,
    manifold: manifold3d.Manifold | None = None,
    width: int,
    height: int,
) -> Image.Image:
    """Render calibrated mm scale bar matching ortho views + coordinate bounds table."""
    cal = profile or default_calibration_profile()
    img = Image.new("RGB", (width, height), BG_PANEL)
    draw = ImageDraw.Draw(img)
    font_hd = load_font(15)
    font_row = load_font(13)
    font_sm = load_font(12)

    bx, by, bz = cal.build_volume_mm
    sx, sy, sz = cal.safe_ams_envelope_mm

    bmin, bmax = mesh.bounds[0], mesh.bounds[1]
    ext = bmax - bmin
    if volume_cm3 is not None and math.isfinite(volume_cm3) and volume_cm3 >= 0.0:
        vol_cm3 = float(volume_cm3)
    elif manifold is not None:
        vol_cm3 = max(0.0, float(manifold.volume())) / 1000.0
    elif mesh.is_watertight:
        vol_cm3 = abs(float(mesh.volume)) / 1000.0
    else:
        repaired_manifold = build_manifold_safe(mesh)
        vol_cm3 = (
            max(0.0, float(repaired_manifold.volume())) / 1000.0
            if repaired_manifold is not None
            else 0.0
        )

    candidates = [1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0]
    bar_mm = candidates[0]
    for cand in candidates:
        if cand * scale_px_per_mm <= min(260.0, width - 80.0):
            bar_mm = cand
    bar_px = max(24.0, bar_mm * scale_px_per_mm)

    y = 18
    draw.text((20, y), "CALIBRATED ORTHO SCALE BAR", fill=TEXT_PRIMARY, font=font_hd)
    y += 30
    bx0 = 24
    by_bar = y + 12
    draw.rectangle(
        [bx0, by_bar, int(bx0 + bar_px), by_bar + 10], fill=ACCENT_CYAN, outline=TEXT_PRIMARY
    )
    mid_x = int(bx0 + bar_px * 0.5)
    draw.rectangle([bx0, by_bar, mid_x, by_bar + 10], fill=TEXT_PRIMARY)
    draw.line([bx0, by_bar - 5, bx0, by_bar + 14], fill=TEXT_PRIMARY, width=2)
    draw.line(
        [int(bx0 + bar_px), by_bar - 5, int(bx0 + bar_px), by_bar + 14],
        fill=TEXT_PRIMARY,
        width=2,
    )
    draw.text((bx0, by_bar + 18), "0 mm", fill=TEXT_SECONDARY, font=font_sm)
    draw.text(
        (int(bx0 + bar_px) - 24, by_bar + 18), f"{bar_mm:g} mm", fill=TEXT_PRIMARY, font=font_sm
    )
    draw.text(
        (int(bx0 + bar_px) + 24, by_bar - 2),
        f"({scale_px_per_mm:.2f} px/mm)",
        fill=TEXT_SECONDARY,
        font=font_sm,
    )

    y = by_bar + 52
    draw.line([20, y, width - 20, y], fill=BORDER_COLOR, width=1)
    y += 16
    draw.text((20, y), "COORDINATE BOUNDS (CAD Z-UP, MM)", fill=TEXT_PRIMARY, font=font_hd)
    y += 26

    fit_vol = ext[0] <= bx + 1e-4 and ext[1] <= by + 1e-4 and ext[2] <= bz + 1e-4
    fit_ams = ext[0] <= sx + 1e-4 and ext[1] <= sy + 1e-4 and ext[2] <= sz + 1e-4
    vol_lbl = f"{bx:g}³" if (bx == by == bz) else f"{bx:g}×{by:g}×{bz:g}"
    is_off_plate, overhang_desc = _describe_plate_overhang(
        float(bmin[0]), float(bmax[0]), float(bmin[1]), float(bmax[1]), bx, by
    )
    half_x, half_y = bx * 0.5, by * 0.5
    plate_center_val = (
        f"PASS (inside [-{half_x:g},+{half_x:g}]×[-{half_y:g},+{half_y:g}])"
        if not is_off_plate
        else f"FAIL: {overhang_desc}"
    )
    plate_center_col = ACCENT_RED if is_off_plate else ACCENT_EMERALD

    spec_rows: list[tuple[str, str, ColorRGB]] = [
        (
            "X Range (Width)",
            f"[{format_mm(float(bmin[0]), 2)}, {format_mm(float(bmax[0]), 2)}] "
            f"-> {format_mm(float(ext[0]), 2)} mm",
            TEXT_PRIMARY,
        ),
        (
            "Y Range (Depth)",
            f"[{format_mm(float(bmin[1]), 2)}, {format_mm(float(bmax[1]), 2)}] "
            f"-> {format_mm(float(ext[1]), 2)} mm",
            TEXT_PRIMARY,
        ),
        (
            "Z Range (Height)",
            f"[{format_mm(float(bmin[2]), 2)}, {format_mm(float(bmax[2]), 2)}] "
            f"-> {format_mm(float(ext[2]), 2)} mm",
            TEXT_PRIMARY,
        ),
        (
            "Bed Seating (Z_min)",
            f"{format_mm(float(bmin[2]), 3)} mm "
            f"({'OK' if abs(float(bmin[2])) <= BED_FOOTPRINT_Z_MAX_MM else 'CHECK'})",
            TEXT_PRIMARY,
        ),
        (
            "Volume / Triangles",
            f"{vol_cm3:.2f} cm³  |  {len(mesh.faces):,} tris  |  {material}",
            TEXT_PRIMARY,
        ),
        (
            "Build Fit Check",
            f"Build {vol_lbl}: {'PASS' if fit_vol else 'FAIL'}  |  "
            f"AMS {sx:g}×{sy:g}×{sz:g}: {'PASS' if fit_ams else 'WARN'}",
            ACCENT_RED if not fit_vol else TEXT_PRIMARY,
        ),
        (
            "Plate Centering",
            plate_center_val,
            plate_center_col,
        ),
    ]
    row_step = 20 if height < 340 else 23
    for lbl, val, val_col in spec_rows:
        draw.text((20, y), f"{lbl}:", fill=TEXT_SECONDARY, font=font_row)
        draw.text((205, y), val, fill=val_col, font=font_row)
        y += row_step

    return img


def render_footprint_map(
    out_path: Path,
    *,
    footprint_geom: BaseGeometry,
    hull_geom: BaseGeometry,
    envelope_geom: BaseGeometry,
    stability: StabilitySummary,
    walls: WallThicknessSummary,
    overhangs: OverhangSummary,
    floating_islands: Sequence[FloatingIsland],
    bbox_mm: Vec3,
    status: Literal["pass", "warn", "fail"],
    is_manifold: bool,
    size_px: int = 900,
    profile: CalibrationProfile | None = None,
) -> Path:
    """Render a fast (<200 ms) Pillow 2D bed-footprint, CoM stability & defect map PNG."""
    cal = profile or default_calibration_profile()
    bx, by, _ = cal.build_volume_mm
    cut_x, cut_y = cal.cutter_exclusion_zone_mm
    purge_y = resolve_purge_exclusion_y_mm(cal)
    wrap_rect = resolve_wrapping_exclude_rect_mm(cal)
    half_x = bx * 0.5
    half_y = by * 0.5

    bg_rgba: ColorRGBA = (15, 23, 42, 255)
    img = Image.new("RGBA", (size_px, size_px), bg_rgba)
    draw = ImageDraw.Draw(img, "RGBA")

    header_h = 64
    footer_h = 64
    margin = 48
    plot_size = size_px - header_h - footer_h - 2 * margin

    part_xs: list[float] = []
    part_ys: list[float] = []
    for geom in (envelope_geom, footprint_geom, hull_geom):
        if not geom.is_empty:
            gx0, gy0, gx1, gy1 = geom.bounds
            part_xs.extend([gx0, gx1])
            part_ys.extend([gy0, gy1])

    is_off_plate = False
    overhang_desc = ""
    if part_xs and part_ys:
        is_off_plate, overhang_desc = _describe_plate_overhang(
            min(part_xs), max(part_xs), min(part_ys), max(part_ys), bx, by
        )

    xs: list[float] = [stability.com_cad_mm[0], -half_x, half_x, *part_xs]
    ys: list[float] = [stability.com_cad_mm[1], -half_y, half_y, *part_ys]
    for island in floating_islands:
        xs.append(island.centroid_cad_mm[0])
        ys.append(island.centroid_cad_mm[1])
    for pt in walls.thin_regions_cad_mm:
        xs.append(pt[0])
        ys.append(pt[1])

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 10.0) * 1.15
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    scale = plot_size / span

    def _to_px(x_mm: float, y_mm: float) -> tuple[float, float]:
        px = margin + (plot_size / 2.0) + (x_mm - cx) * scale
        py = header_h + margin + (plot_size / 2.0) - (y_mm - cy) * scale
        return (px, py)

    grid_step = _choose_grid_step(span, small_step=10.0, max_lines=200)
    draw_mm_grid(
        draw,
        _to_px,
        u_min=cx - span / 2.0,
        u_max=cx + span / 2.0,
        v_min=cy - span / 2.0,
        v_max=cy + span / 2.0,
        grid_step=grid_step,
        color=(30, 41, 59, 255),
    )

    # 0. Canonical centered build plate boundary [-bx/2, +bx/2] x [-by/2, +by/2] & keep-out zones
    pb_x0, pb_y1 = _to_px(-half_x, -half_y)
    pb_x1, pb_y0 = _to_px(half_x, half_y)
    draw.rectangle(
        [(pb_x0, pb_y0), (pb_x1, pb_y1)],
        fill=(22, 30, 46, 120),
        outline=(239, 68, 68, 255) if is_off_plate else (148, 163, 184, 210),
        width=3 if is_off_plate else 2,
    )
    if purge_y > 0.0:
        pz_x0, pz_y1 = _to_px(-half_x, -half_y)
        pz_x1, pz_y0 = _to_px(half_x, -half_y + min(purge_y, by))
        draw.rectangle(
            [(pz_x0, pz_y0), (pz_x1, pz_y1)],
            fill=(180, 110, 20, 95),
            outline=(245, 158, 11, 225),
            width=2,
        )
        draw.text(
            (pz_x0 + max(24.0, cut_x * scale + 8.0), pz_y0 + 3.0),
            f"PURGE Y<={purge_y:g}mm",
            fill=(253, 224, 71, 235),
        )
    if wrap_rect is not None:
        wx0, wy0, wx1, wy1 = wrap_rect
        wr_x0, wr_y1 = _to_px(wx0 - half_x, wy0 - half_y)
        wr_x1, wr_y0 = _to_px(wx1 - half_x, wy1 - half_y)
        draw.rectangle(
            [(wr_x0, wr_y0), (wr_x1, wr_y1)],
            fill=(126, 34, 206, 115),
            outline=(192, 132, 252, 235),
            width=2,
        )
        draw.text(
            (wr_x0 + 6.0, wr_y0 + 4.0),
            "WRAP EXCL",
            fill=(243, 232, 255, 240),
        )
    if cut_x > 0.0 and cut_y > 0.0:
        cz_x0, cz_y1 = _to_px(-half_x, -half_y)
        cz_x1, cz_y0 = _to_px(-half_x + cut_x, -half_y + cut_y)
        draw.rectangle(
            [(cz_x0, cz_y0), (cz_x1, cz_y1)],
            fill=(153, 27, 27, 130),
            outline=(239, 68, 68, 230),
            width=2,
        )

    # 1. Full XY shadow outline of part
    draw_shapely_geometry(
        draw,
        envelope_geom,
        _to_px,
        fill=(71, 85, 105, 70),
        outline=(148, 163, 184, 180),
        hole_fill=(15, 23, 42, 230),
        outline_width=1,
    )
    # 2. Convex support hull H_0
    draw_shapely_geometry(
        draw,
        hull_geom,
        _to_px,
        fill=(56, 189, 248, 35),
        outline=(56, 189, 248, 220),
        hole_fill=(15, 23, 42, 230),
        outline_width=2,
    )
    # 3. Bed-contact footprint P_0 (emerald)
    draw_shapely_geometry(
        draw,
        footprint_geom,
        _to_px,
        fill=(16, 185, 129, 170),
        outline=(52, 211, 153, 255),
        hole_fill=(15, 23, 42, 230),
        outline_width=2,
    )
    # 3b. Highlight any off-plate overflowing geometry in bright red
    if is_off_plate:
        plate_rect = shapely_box(-half_x, -half_y, half_x, half_y)
        off_geom = envelope_geom.difference(plate_rect)
        if not off_geom.is_empty:
            draw_shapely_geometry(
                draw,
                off_geom,
                _to_px,
                fill=(239, 68, 68, 210),
                outline=(255, 255, 255, 240),
                outline_width=2,
            )
        draw.rectangle([(pb_x0, pb_y0), (pb_x1, pb_y1)], outline=(239, 68, 68, 255), width=3)
        draw.rectangle(
            [(margin, header_h + 6), (size_px - margin, header_h + 32)],
            fill=(153, 27, 27, 235),
            outline=(239, 68, 68, 255),
            width=1,
        )
        draw.text(
            (margin + 10, header_h + 12),
            (
                f"OFF-PLATE: {overhang_desc} "
                f"(plate [-{half_x:g},+{half_x:g}]×[-{half_y:g},+{half_y:g}] mm)"
            ),
            fill=(255, 255, 255, 255),
        )

    # 4. Thin-wall markers (magenta)
    for tx, ty, _tz in walls.thin_regions_cad_mm:
        px, py = _to_px(tx, ty)
        r = 6
        draw.ellipse(
            [(px - r, py - r), (px + r, py + r)],
            fill=(236, 72, 153, 210),
            outline=(255, 255, 255, 220),
        )

    # 5. Floating island markers (red diamonds)
    for island in floating_islands:
        px, py = _to_px(island.centroid_cad_mm[0], island.centroid_cad_mm[1])
        r = 8
        draw.polygon(
            [(px, py - r), (px + r, py), (px, py + r), (px - r, py)],
            fill=(239, 68, 68, 230),
            outline=(255, 255, 255, 255),
        )

    # 6. Projected 3D Center of Mass crosshair
    com_px, com_py = _to_px(stability.com_cad_mm[0], stability.com_cad_mm[1])
    com_color = (34, 197, 94, 255) if stability.com_inside_support_hull else (239, 68, 68, 255)
    draw.line([(com_px - 14, com_py), (com_px + 14, com_py)], fill=com_color, width=3)
    draw.line([(com_px, com_py - 14), (com_px, com_py + 14)], fill=com_color, width=3)
    draw.ellipse([(com_px - 7, com_py - 7), (com_px + 7, com_py + 7)], outline=com_color, width=2)
    draw.text((com_px + 12, com_py - 14), "CoM", fill=com_color)

    # Header & footer status banners
    banner_color = {
        "pass": (22, 101, 52, 240),
        "warn": (133, 77, 14, 240),
        "fail": (153, 27, 27, 240),
    }[status]
    draw.rectangle([(0, 0), (size_px, header_h)], fill=banner_color)
    draw.text(
        (20, 14),
        (
            f"TIER 1 GEOMETRY QA [{status.upper()}]  |  "
            f"BBOX: {bbox_mm[0]:.1f} x {bbox_mm[1]:.1f} x {bbox_mm[2]:.1f} mm"
        ),
        fill=(248, 250, 252, 255),
    )
    draw.text(
        (20, 36),
        (
            f"Grid: {grid_step:.0f} mm  |  Emerald=Bed  "
            "Amber=Purge  Violet=Wrap  Red=Cutter/Island"
        ),
        fill=(226, 232, 240, 255),
    )

    draw.rectangle([(0, size_px - footer_h), (size_px, size_px)], fill=(30, 41, 59, 255))
    min_w_str = f"{walls.min_detected_mm:.2f}mm" if walls.min_detected_mm is not None else "n/a"
    ratio_str = (
        f"{stability.height_to_radius_ratio:.2f}"
        if stability.height_to_radius_ratio is not None
        else "UNSTABLE"
    )
    com_str = "STABLE" if stability.com_inside_support_hull else "OUTSIDE HULL!"
    brim_str = "BRIM:YES" if stability.auto_brim_recommended else "BRIM:NO"
    draw.text(
        (20, size_px - footer_h + 14),
        f"MANIFOLD:{'PASS' if is_manifold else 'FAIL'} | MIN_WALL:{min_w_str} | "
        f"OVERHANG_MAX:{overhangs.max_overhang_angle_deg:.1f}deg | ISLANDS:{len(floating_islands)}",
        fill=(248, 250, 252, 255),
    )
    draw.text(
        (20, size_px - footer_h + 36),
        (
            f"FOOTPRINT:{stability.bed_contact_area_mm2:.0f}mm2 | "
            f"CoM:{com_str} | H/r:{ratio_str} | {brim_str}"
        ),
        fill=(203, 213, 225, 255),
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    atomic_write_bytes(out_path, buf.getvalue())
    return out_path


__all__ = [
    "ACCENT_AMBER",
    "ACCENT_BLUE",
    "ACCENT_CYAN",
    "ACCENT_EMERALD",
    "ACCENT_RED",
    "BG_CANVAS",
    "BG_HEADER",
    "BG_PANEL",
    "BORDER_COLOR",
    "GRID_COLOR",
    "TEXT_PRIMARY",
    "TEXT_SECONDARY",
    "ColoredSectionLayer",
    "draw_axes_triad",
    "draw_dimension_callouts",
    "draw_header",
    "draw_mm_grid",
    "draw_shapely_geometry",
    "format_mm",
    "load_font",
    "normalize_zero",
    "paste_panel",
    "render_2d_section_panel",
    "render_bed_footprint_panel",
    "render_footprint_map",
    "render_qa_metrics_panel",
    "render_scale_and_specs_panel",
]
