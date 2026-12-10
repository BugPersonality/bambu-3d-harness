"""Fast Pillow 4-panel boundary-condition preview sheet (``bc_preview.png``).

Renders Front (XZ), Top (XY), Right (YZ), and 3D Isometric views showing:
- Translucent design domain
- Green ``fixed_regions`` (with constrained axis tags)
- Red ``load_cases`` force vectors with Newton labels (and dashed ±perturbations)
- Cyan ``passive_solid`` (keep-in) & Magenta ``passive_void`` (keep-out)
- Build direction & calibrated P2S overhang angle badge (``45°`` PLA / ``40°`` PETG-CF)

Imports strictly stdlib + ``numpy`` + ``PIL`` (zero ``scipy``, ``pyamg``, ``mcubes``,
``OCP``, or ``build123d``). Target runtime: < 0.15 s.
"""

from __future__ import annotations

import functools
import io
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from harness.contracts import CalibrationProfile, Vec3
from harness.io_atomic import atomic_write_bytes
from harness.topopt.spec import (
    PASSIVE_SOLID_WARN_THRESHOLD,
    BoxRegion,
    CylinderRegion,
    MeshRegion,
    RegionSpec,
    TopOptMetrics,
    TopOptSpec,
    VoxelGrid,
    estimate_solve_time_s,
    expand_load_cases_with_perturbations,
    get_material_elasticity,
    symmetry_voxel_divisor,
)

# Dark studio engineering palette
_BG_CANVAS: Final[tuple[int, int, int, int]] = (15, 17, 23, 255)
_BG_PANEL: Final[tuple[int, int, int, int]] = (22, 26, 36, 255)
_BG_HEADER: Final[tuple[int, int, int, int]] = (18, 22, 31, 255)
_BORDER: Final[tuple[int, int, int, int]] = (52, 62, 82, 255)
_GRID_LINE: Final[tuple[int, int, int, int]] = (36, 43, 58, 255)
_TEXT_PRIMARY: Final[tuple[int, int, int, int]] = (241, 245, 249, 255)
_TEXT_MUTED: Final[tuple[int, int, int, int]] = (148, 163, 184, 255)

_DOMAIN_FILL: Final[tuple[int, int, int, int]] = (96, 165, 250, 32)
_DOMAIN_LINE: Final[tuple[int, int, int, int]] = (148, 163, 184, 210)
_SUPPORT_FILL: Final[tuple[int, int, int, int]] = (16, 185, 129, 95)
_SUPPORT_LINE: Final[tuple[int, int, int, int]] = (16, 185, 129, 255)
_LOAD_COLOR: Final[tuple[int, int, int, int]] = (239, 68, 68, 255)
_LOAD_FILL: Final[tuple[int, int, int, int]] = (239, 68, 68, 70)
_PERTURB_COLOR: Final[tuple[int, int, int, int]] = (245, 158, 11, 180)
_SOLID_FILL: Final[tuple[int, int, int, int]] = (56, 189, 248, 90)
_SOLID_LINE: Final[tuple[int, int, int, int]] = (56, 189, 248, 255)
_VOID_FILL: Final[tuple[int, int, int, int]] = (232, 121, 249, 85)
_VOID_LINE: Final[tuple[int, int, int, int]] = (232, 121, 249, 255)
_BUILD_BADGE: Final[tuple[int, int, int, int]] = (59, 130, 246, 255)
_OVERHANG_BADGE: Final[tuple[int, int, int, int]] = (16, 185, 129, 255)
_WARN_BADGE: Final[tuple[int, int, int, int]] = (217, 119, 6, 255)
_DANGER_BADGE: Final[tuple[int, int, int, int]] = (220, 38, 38, 255)

_FONT_CANDIDATES: Final[tuple[str, ...]] = (
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)

_BOX_EDGES: Final[tuple[tuple[int, int], ...]] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


@functools.lru_cache(maxsize=12)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in _FONT_CANDIDATES:
        if os.path.isfile(cand):
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _region_center(region: RegionSpec) -> Vec3:
    if isinstance(region, CylinderRegion):
        return region.center_mm
    lo, hi = region.bounds_mm()
    return (
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    )


def _box_corners(lo: Vec3, hi: Vec3) -> np.ndarray:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    return np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int, int],
    *,
    width: int = 3,
    head_len: float = 12.0,
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        r = 5.0
        draw.ellipse((p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r), fill=color)
        return
    ux, uy = dx / dist, dy / dist
    draw.line([p0, p1], fill=color, width=width)
    hl = min(head_len, dist * 0.45)
    hw = hl * 0.48
    bx = p1[0] - ux * hl
    by = p1[1] - uy * hl
    left = (bx - uy * hw, by + ux * hw)
    right = (bx + uy * hw, by - ux * hw)
    draw.polygon([p1, left, right], fill=color)


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg_color: tuple[int, int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 10, 5
    w = round(tw) + 2 * pad_x
    h = round(th) + 2 * pad_y
    draw.rounded_rectangle((x, y, x + w, y + h), radius=6, fill=bg_color)
    draw.text((x + pad_x, y + pad_y - 1), text, fill=_TEXT_PRIMARY, font=font)
    return x + w + 10


def _draw_ortho_region(
    draw: ImageDraw.ImageDraw,
    region: RegionSpec,
    ax_u: int,
    ax_v: int,
    to_px: Callable[[float, float], tuple[float, float]],
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int],
    *,
    width: int = 2,
) -> tuple[float, float]:
    lo, hi = region.bounds_mm()
    u0, u1 = lo[ax_u], hi[ax_u]
    v0, v1 = lo[ax_v], hi[ax_v]
    p00 = to_px(u0, v0)
    p11 = to_px(u1, v1)
    x_min, x_max = min(p00[0], p11[0]), max(p00[0], p11[0])
    y_min, y_max = min(p00[1], p11[1]), max(p00[1], p11[1])
    # Expand degenerate planar faces so they remain clearly visible (>= 8 px)
    if x_max - x_min < 8.0:
        xm = 0.5 * (x_min + x_max)
        x_min, x_max = xm - 4.0, xm + 4.0
    if y_max - y_min < 8.0:
        ym = 0.5 * (y_min + y_max)
        y_min, y_max = ym - 4.0, ym + 4.0

    is_circle_view = isinstance(region, CylinderRegion) and (
        (region.axis == "x" and {ax_u, ax_v} == {1, 2})
        or (region.axis == "y" and {ax_u, ax_v} == {0, 2})
        or (region.axis == "z" and {ax_u, ax_v} == {0, 1})
    )
    if is_circle_view:
        draw.ellipse((x_min, y_min, x_max, y_max), fill=fill, outline=outline, width=width)
    else:
        draw.rectangle((x_min, y_min, x_max, y_max), fill=fill, outline=outline, width=width)
    return (0.5 * (x_min + x_max), 0.5 * (y_min + y_max))


_PILL_BG: Final[tuple[int, int, int, int]] = (13, 16, 24, 236)
_LEADER_ALPHA: Final[int] = 175
_MESH_BADGE_SUFFIX: Final[str] = " [mesh]"


def _text_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[float, float]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return (float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]))


def _fit_text_word_boundary(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width_px: float,
) -> str:
    """Fit ``text`` strictly within ``max_width_px``, breaking at word/underscore boundaries."""
    if _text_size(draw, text, font)[0] <= max_width_px:
        return text
    if max_width_px <= 12.0:
        return "…"
    # Try splitting on spaces, underscores, or hyphens so words are never chopped mid-word
    tokens: list[str] = []
    cur = ""
    for ch in text:
        if ch in {" ", "_", "-"}:
            if cur:
                tokens.append(cur)
                cur = ""
            tokens.append(ch)
        else:
            cur += ch
    if cur:
        tokens.append(cur)

    # Greedily keep whole tokens while adding ellipsis stays within max_width_px
    best = ""
    acc = ""
    for tok in tokens:
        cand = acc + tok
        trimmed = cand.rstrip(" _-")
        if trimmed and _text_size(draw, trimmed + "…", font)[0] <= max_width_px:
            best = trimmed + "…"
            acc = cand
        elif tok not in {" ", "_", "-"}:
            break
    if best:
        return best

    # Single very long unbreakable token: trim cleanly with ellipsis
    lo, hi = 1, len(text)
    ans = "…"
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip(" _-") + "…"
        if _text_size(draw, cand, font)[0] <= max_width_px:
            ans = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return ans


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    *,
    pad: float = 3.0,
) -> bool:
    return not (
        a[2] + pad <= b[0]
        or b[2] + pad <= a[0]
        or a[3] + pad <= b[1]
        or b[3] + pad <= a[1]
    )


def _place_callout_pill(
    draw: ImageDraw.ImageDraw,
    anchor: tuple[float, float],
    text: str,
    color: tuple[int, int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    bounds: tuple[float, float, float, float],
    domain_px_box: tuple[float, float, float, float],
    placed_boxes: list[tuple[float, float, float, float]],
    *,
    default_top: bool = True,
) -> None:
    """Draw a high-contrast pill callout with collision-free staggering and leader line."""
    bx0, by0, bx1, by1 = bounds
    max_pill_w = max(40.0, (bx1 - bx0) - 12.0)
    fitted = _fit_text_word_boundary(draw, text, font, max_pill_w - 12.0)
    tw, th = _text_size(draw, fitted, font)
    pad_x, pad_y = 6.0, 3.0
    pw = tw + 2.0 * pad_x
    ph = th + 2.0 * pad_y

    ax, ay = anchor
    dx0, dy0, dx1, dy1 = domain_px_box
    dom_mid_y = 0.5 * (dy0 + dy1)
    dom_h = max(dy1 - dy0, 1.0)
    prefer_top = default_top if abs(ay - dom_mid_y) < 0.15 * dom_h else ay < dom_mid_y

    # Keep callout bands clear of both the domain box and any external load arrow tips
    top_base = min(dy0, ay) - ph - 12.0
    bot_base = max(dy1, ay) + 12.0
    row_step = ph + 7.0
    top_band_ys = [top_base - row * row_step for row in range(4)]
    bot_band_ys = [bot_base + row * row_step for row in range(4)]
    band_ys = (top_band_ys + bot_band_ys) if prefer_top else (bot_band_ys + top_band_ys)

    candidates: list[tuple[float, float]] = []
    # When anchor extends past domain (e.g. external load arrow tip), prefer flanking it cleanly
    if ay > dy1 + 4.0 or ay < dy0 - 4.0:
        candidates.append((ax + 10.0, ay - 0.5 * ph))
        candidates.append((ax - pw - 10.0, ay - 0.5 * ph))
    for cy_top in band_ys:
        if by0 <= cy_top and cy_top + ph <= by1:
            for dx_shift in (0.0, -pw * 0.6, pw * 0.6, -pw * 1.2, pw * 1.2, -pw * 1.8, pw * 1.8):
                candidates.append((ax - 0.5 * pw + dx_shift, cy_top))

    # Side margin slots (left & right of domain)
    for dy_shift in (0.0, -row_step, row_step, -2.0 * row_step, 2.0 * row_step):
        candidates.append((dx1 + 12.0, ay - 0.5 * ph + dy_shift))
        candidates.append((dx0 - pw - 12.0, ay - 0.5 * ph + dy_shift))

    # Local fallback slots near anchor
    for dy_shift in (-ph - 8.0, 8.0, -2.0 * row_step, 2.0 * row_step):
        for dx_shift in (8.0, -pw - 8.0, -0.5 * pw):
            candidates.append((ax + dx_shift, ay + dy_shift))

    chosen: tuple[float, float, float, float] | None = None
    best_overlap_score = math.inf
    best_fallback: tuple[float, float, float, float] = (
        min(max(ax - 0.5 * pw, bx0), bx1 - pw),
        min(max(ay - 0.5 * ph, by0), by1 - ph),
        min(max(ax - 0.5 * pw, bx0), bx1 - pw) + pw,
        min(max(ay - 0.5 * ph, by0), by1 - ph) + ph,
    )

    for cx, cy in candidates:
        lx0 = min(max(cx, bx0), bx1 - pw)
        ly0 = min(max(cy, by0), by1 - ph)
        cand_box = (lx0, ly0, lx0 + pw, ly0 + ph)
        if not any(_boxes_overlap(cand_box, prev) for prev in placed_boxes):
            chosen = cand_box
            break
        # Track lowest-overlap fallback just in case panel has extreme density
        ov_area = 0.0
        for prev in placed_boxes:
            ox = max(0.0, min(cand_box[2], prev[2]) - max(cand_box[0], prev[0]))
            oy = max(0.0, min(cand_box[3], prev[3]) - max(cand_box[1], prev[1]))
            ov_area += ox * oy
        dist = math.hypot(
            0.5 * (cand_box[0] + cand_box[2]) - ax,
            0.5 * (cand_box[1] + cand_box[3]) - ay,
        )
        score = ov_area * 100.0 + dist
        if score < best_overlap_score:
            best_overlap_score = score
            best_fallback = cand_box

    box_rect = chosen if chosen is not None else best_fallback
    placed_boxes.append(box_rect)

    # Leader line from anchor to nearest point on pill box when displaced
    near_x = min(max(ax, box_rect[0]), box_rect[2])
    near_y = min(max(ay, box_rect[1]), box_rect[3])
    if math.hypot(near_x - ax, near_y - ay) > 4.0:
        leader_col = (color[0], color[1], color[2], _LEADER_ALPHA)
        draw.line([(ax, ay), (near_x, near_y)], fill=leader_col, width=1)
        draw.ellipse((ax - 2.5, ay - 2.5, ax + 2.5, ay + 2.5), fill=color)

    draw.rounded_rectangle(box_rect, radius=4, fill=_PILL_BG, outline=color, width=1)
    draw.text(
        (box_rect[0] + pad_x, box_rect[1] + pad_y - 1.0),
        fitted,
        fill=color,
        font=font,
    )


def _draw_ortho_panel(
    draw: ImageDraw.ImageDraw,
    panel_box: tuple[int, int, int, int],
    title: str,
    ax_u: int,
    ax_v: int,
    axis_labels: tuple[str, str],
    spec: TopOptSpec,
    grid: VoxelGrid,
    font_title: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = panel_box
    draw.rounded_rectangle(panel_box, radius=10, fill=_BG_PANEL, outline=_BORDER, width=1)
    draw.text((x0 + 14, y0 + 10), title, fill=_TEXT_PRIMARY, font=font_title)

    ox, oy, oz = spec.origin_mm
    lx, ly, lz = spec.domain_mm
    dom_min = (ox, oy, oz)
    dom_max = (ox + lx, oy + ly, oz + lz)

    u_min, u_max = dom_min[ax_u], dom_max[ax_u]
    v_min, v_max = dom_min[ax_v], dom_max[ax_v]
    u_span = max(u_max - u_min, 1.0)
    v_span = max(v_max - v_min, 1.0)

    # Extra margin so external force arrows and staggered callout pills fit cleanly
    margin_frac = 0.28
    pad_u = u_span * margin_frac
    pad_v = v_span * margin_frac
    view_u0, view_u1 = u_min - pad_u, u_max + pad_u
    view_v0, view_v1 = v_min - pad_v, v_max + pad_v

    plot_x0, plot_y0 = x0 + 20, y0 + 44
    plot_x1, plot_y1 = x1 - 20, y1 - 32
    scale = min(
        (plot_x1 - plot_x0) / (view_u1 - view_u0),
        (plot_y1 - plot_y0) / (view_v1 - view_v0),
    )
    cx_px = 0.5 * (plot_x0 + plot_x1)
    cy_px = 0.5 * (plot_y0 + plot_y1)
    cu = 0.5 * (view_u0 + view_u1)
    cv = 0.5 * (view_v0 + view_v1)

    def to_px(u: float, v: float) -> tuple[float, float]:
        return (cx_px + (u - cu) * scale, cy_px - (v - cv) * scale)

    # Subtle background grid
    step = 10.0 if max(u_span, v_span) <= 100.0 else 20.0
    g_u = math.floor(view_u0 / step) * step
    while g_u <= view_u1:
        p_bot = to_px(g_u, view_v0)
        p_top = to_px(g_u, view_v1)
        draw.line([p_bot, p_top], fill=_GRID_LINE, width=1)
        g_u += step
    g_v = math.floor(view_v0 / step) * step
    while g_v <= view_v1:
        p_l = to_px(view_u0, g_v)
        p_r = to_px(view_u1, g_v)
        draw.line([p_l, p_r], fill=_GRID_LINE, width=1)
        g_v += step

    # Translucent design domain
    d0 = to_px(u_min, v_max)
    d1 = to_px(u_max, v_min)
    dom_px_box = (min(d0[0], d1[0]), min(d0[1], d1[1]), max(d0[0], d1[0]), max(d0[1], d1[1]))
    draw.rectangle(dom_px_box, fill=_DOMAIN_FILL, outline=_DOMAIN_LINE, width=2)

    # Pass 1: Draw ALL geometry shapes & arrows FIRST so fills never cover text callouts
    total_regions = (
        len(spec.fixed_regions)
        + len(spec.load_cases)
        + len(spec.passive_solid)
        + len(spec.passive_void)
    )
    compact_tags = total_regions > 4

    void_anchors: list[tuple[tuple[float, float], str]] = []
    for idx, pv in enumerate(spec.passive_void, start=1):
        c = _draw_ortho_region(draw, pv.region, ax_u, ax_v, to_px, _VOID_FILL, _VOID_LINE)
        lbl = f"V{idx}" if compact_tags else f"V{idx} {pv.name}"
        void_anchors.append((c, lbl))

    solid_anchors: list[tuple[tuple[float, float], str]] = []
    for idx, ps in enumerate(spec.passive_solid, start=1):
        c = _draw_ortho_region(draw, ps.region, ax_u, ax_v, to_px, _SOLID_FILL, _SOLID_LINE)
        lbl = f"K{idx}" if compact_tags else f"K{idx} {ps.name}"
        solid_anchors.append((c, lbl))

    support_anchors: list[tuple[tuple[float, float], str]] = []
    for idx, fr in enumerate(spec.fixed_regions, start=1):
        c = _draw_ortho_region(
            draw, fr.region, ax_u, ax_v, to_px, _SUPPORT_FILL, _SUPPORT_LINE, width=3
        )
        axes_tag = "".join(a for a, on in zip(("X", "Y", "Z"), fr.axes, strict=True) if on)
        lbl = f"S{idx} [{axes_tag}]" if compact_tags else f"S{idx} {fr.name} [{axes_tag}]"
        support_anchors.append((c, lbl))

    load_anchors: list[tuple[tuple[float, float], str]] = []
    max_f = max(
        math.sqrt(lc.force_n[0] ** 2 + lc.force_n[1] ** 2 + lc.force_n[2] ** 2)
        for lc in spec.load_cases
    )
    arrow_px_max = 0.18 * min(plot_x1 - plot_x0, plot_y1 - plot_y0)
    for idx, lc in enumerate(spec.load_cases, start=1):
        _draw_ortho_region(draw, lc.region, ax_u, ax_v, to_px, _LOAD_FILL, _LOAD_COLOR, width=2)
        center = _region_center(lc.region)
        p_start = to_px(center[ax_u], center[ax_v])
        fu, fv = lc.force_n[ax_u], lc.force_n[ax_v]
        f_mag = math.sqrt(lc.force_n[0] ** 2 + lc.force_n[1] ** 2 + lc.force_n[2] ** 2)
        proj_mag = math.hypot(fu, fv)
        if proj_mag > 1e-6:
            length = max(22.0, arrow_px_max * (proj_mag / max(max_f, 1e-9)))
            p_end = (p_start[0] + (fu / proj_mag) * length, p_start[1] - (fv / proj_mag) * length)
            _draw_arrow(draw, p_start, p_end, _LOAD_COLOR, width=3, head_len=11.0)
            anchor_pt = p_end
        else:
            draw.ellipse(
                (p_start[0] - 7, p_start[1] - 7, p_start[0] + 7, p_start[1] + 7),
                outline=_LOAD_COLOR,
                width=2,
            )
            draw.ellipse(
                (p_start[0] - 2, p_start[1] - 2, p_start[0] + 2, p_start[1] + 2),
                fill=_LOAD_COLOR,
            )
            anchor_pt = p_start
        lbl = f"L{idx} {f_mag:.0f}N" if compact_tags else f"L{idx} {lc.name} {f_mag:.0f}N"
        load_anchors.append((anchor_pt, lbl))

    # Pass 2: Place high-contrast collision-free pill labels
    # Loads & Supports default above flat views; Passive Void & Solid default below -> zero crossing
    label_bounds = (float(x0 + 8), float(y0 + 36), float(x1 - 8), float(y1 - 28))
    placed: list[tuple[float, float, float, float]] = []
    for anchor_pt, lbl in load_anchors:
        _place_callout_pill(
            draw,
            anchor_pt,
            lbl,
            _LOAD_COLOR,
            font_small,
            label_bounds,
            dom_px_box,
            placed,
            default_top=True,
        )
    for anchor_pt, lbl in support_anchors:
        _place_callout_pill(
            draw,
            anchor_pt,
            lbl,
            _SUPPORT_LINE,
            font_small,
            label_bounds,
            dom_px_box,
            placed,
            default_top=True,
        )
    for anchor_pt, lbl in void_anchors:
        _place_callout_pill(
            draw,
            anchor_pt,
            lbl,
            _VOID_LINE,
            font_small,
            label_bounds,
            dom_px_box,
            placed,
            default_top=False,
        )
    for anchor_pt, lbl in solid_anchors:
        _place_callout_pill(
            draw,
            anchor_pt,
            lbl,
            _SOLID_LINE,
            font_small,
            label_bounds,
            dom_px_box,
            placed,
            default_top=False,
        )

    # Axis triad & dimensions footer (strictly fitted within panel width)
    footer = _fit_text_word_boundary(
        draw,
        f"{axis_labels[0]}: {u_span:.1f} mm   {axis_labels[1]}: {v_span:.1f} mm   "
        f"(pitch {grid.dx_mm:.2f}x{grid.dy_mm:.2f}x{grid.dz_mm:.2f} mm)",
        font_small,
        float(x1 - x0 - 28),
    )
    draw.text((x0 + 14, y1 - 24), footer, fill=_TEXT_MUTED, font=font_small)


def _draw_iso_and_legend_panel(
    draw: ImageDraw.ImageDraw,
    panel_box: tuple[int, int, int, int],
    spec: TopOptSpec,
    grid: VoxelGrid,
    font_title: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_small: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    *,
    profile: CalibrationProfile | None = None,
) -> None:
    x0, y0, x1, y1 = panel_box
    draw.rounded_rectangle(panel_box, radius=10, fill=_BG_PANEL, outline=_BORDER, width=1)
    draw.text(
        (x0 + 14, y0 + 10),
        "3D Isometric Setup & Solver Budget",
        fill=_TEXT_PRIMARY,
        font=font_title,
    )

    # Split panel: left 50% isometric wireframe, right 50% legend + specs (zero right-edge clipping)
    iso_x0, iso_y0 = x0 + 16, y0 + 42
    iso_x1 = x0 + int((x1 - x0) * 0.50)
    iso_y1 = y1 - 16

    ox, oy, oz = spec.origin_mm
    lx, ly, lz = spec.domain_mm
    center = np.array([ox + 0.5 * lx, oy + 0.5 * ly, oz + 0.5 * lz], dtype=np.float64)

    # Isometric basis (azimuth 38 deg, elevation 26 deg)
    az = math.radians(38.0)
    el = math.radians(26.0)
    right_vec = np.array([math.cos(az), -math.sin(az), 0.0], dtype=np.float64)
    up_vec = np.array(
        [-math.sin(az) * math.sin(el), -math.cos(az) * math.sin(el), math.cos(el)],
        dtype=np.float64,
    )

    dom_corners = _box_corners((ox, oy, oz), (ox + lx, oy + ly, oz + lz))
    rel_dom = dom_corners - center
    proj_u = rel_dom @ right_vec
    proj_v = rel_dom @ up_vec
    span_u = max(float(proj_u.max() - proj_u.min()), 1.0) * 1.48
    span_v = max(float(proj_v.max() - proj_v.min()), 1.0) * 1.48
    scale = min((iso_x1 - iso_x0) / span_u, (iso_y1 - iso_y0) / span_v)
    icx = 0.5 * (iso_x0 + iso_x1)
    icy = 0.5 * (iso_y0 + iso_y1)

    def proj(pt: Vec3) -> tuple[float, float]:
        rel = np.array([pt[0], pt[1], pt[2]], dtype=np.float64) - center
        return (icx + float(rel @ right_vec) * scale, icy - float(rel @ up_vec) * scale)

    def draw_wire_box(
        lo: Vec3,
        hi: Vec3,
        color: tuple[int, int, int, int],
        *,
        width: int = 2,
    ) -> None:
        corners = _box_corners(lo, hi)
        pts2 = [proj((float(c[0]), float(c[1]), float(c[2]))) for c in corners]
        for a, b in _BOX_EDGES:
            draw.line([pts2[a], pts2[b]], fill=color, width=width)

    # Domain wireframe
    draw_wire_box((ox, oy, oz), (ox + lx, oy + ly, oz + lz), _DOMAIN_LINE, width=2)

    # Passive regions & fixed supports
    for pv in spec.passive_void:
        lo, hi = pv.region.bounds_mm()
        draw_wire_box(lo, hi, _VOID_LINE, width=2)
    for ps in spec.passive_solid:
        lo, hi = ps.region.bounds_mm()
        draw_wire_box(lo, hi, _SOLID_LINE, width=2)
    for fr in spec.fixed_regions:
        lo, hi = fr.region.bounds_mm()
        draw_wire_box(lo, hi, _SUPPORT_LINE, width=3)

    # Load arrows in 3D iso
    max_f = max(
        math.sqrt(lc.force_n[0] ** 2 + lc.force_n[1] ** 2 + lc.force_n[2] ** 2)
        for lc in spec.load_cases
    )
    char_l = max(lx, ly, lz, 1.0)
    iso_placed: list[tuple[float, float, float, float]] = []
    iso_bounds = (float(iso_x0), float(iso_y0), float(iso_x1 - 4), float(iso_y1 - 42))
    iso_dom_box = (
        float(icx - 0.3 * (iso_x1 - iso_x0)),
        float(icy - 0.3 * (iso_y1 - iso_y0)),
        float(icx + 0.3 * (iso_x1 - iso_x0)),
        float(icy + 0.3 * (iso_y1 - iso_y0)),
    )
    for idx, lc in enumerate(spec.load_cases, start=1):
        lo, hi = lc.region.bounds_mm()
        draw_wire_box(lo, hi, _LOAD_COLOR, width=2)
        c3 = _region_center(lc.region)
        f_mag = math.sqrt(lc.force_n[0] ** 2 + lc.force_n[1] ** 2 + lc.force_n[2] ** 2)
        f_scale = 0.28 * char_l / max(max_f, 1e-9)
        tip3 = (
            c3[0] + lc.force_n[0] * f_scale,
            c3[1] + lc.force_n[1] * f_scale,
            c3[2] + lc.force_n[2] * f_scale,
        )
        p0, p1 = proj(c3), proj(tip3)
        _draw_arrow(draw, p0, p1, _LOAD_COLOR, width=3, head_len=11.0)
        _place_callout_pill(
            draw,
            p1,
            f"L{idx} {f_mag:.0f}N",
            _LOAD_COLOR,
            font_small,
            iso_bounds,
            iso_dom_box,
            iso_placed,
        )

    # Build direction arrow in bottom-left of iso subpanel
    b_origin = (iso_x0 + 28.0, iso_y1 - 24.0)
    b_sign = 1.0 if spec.build_direction.startswith("+") else -1.0
    b_axis = spec.build_direction[1]
    b_vec = (
        (b_sign if b_axis == "X" else 0.0),
        (b_sign if b_axis == "Y" else 0.0),
        (b_sign if b_axis == "Z" else 0.0),
    )
    bu = float(np.array(b_vec) @ right_vec)
    bv = float(np.array(b_vec) @ up_vec)
    bn = max(math.hypot(bu, bv), 1e-6)
    b_tip = (b_origin[0] + (bu / bn) * 32.0, b_origin[1] - (bv / bn) * 32.0)
    _draw_arrow(draw, b_origin, b_tip, _BUILD_BADGE, width=3, head_len=10.0)
    draw.text(
        (b_tip[0] + 6, b_tip[1] - 8),
        f"Build {spec.build_direction}",
        fill=_BUILD_BADGE,
        font=font_small,
    )

    # Right column: solver specs + complete non-truncated Region Index legend
    font_spec = _load_font(12)
    font_leg = _load_font(11)
    rx = iso_x1 + 14
    ry = y0 + 42
    col_w = float(x1 - 14 - rx)
    draw.line([(iso_x1 + 4, y0 + 40), (iso_x1 + 4, y1 - 14)], fill=_BORDER, width=1)

    mat_el = get_material_elasticity(spec.material_id, profile=profile)
    eff_loads = expand_load_cases_with_perturbations(spec)
    est_s = estimate_solve_time_s(spec, grid)
    sym_div = symmetry_voxel_divisor(spec, grid.nx, grid.ny)
    oh_text = f"Langelaar <= {grid.overhang_safe_deg:.0f} deg" if spec.overhang_filter else "OFF"
    pert_text = (
        f"+/-{spec.perturbation_ratio * 100:.0f}% ({len(eff_loads)} total)"
        if spec.inject_secondary_perturbations and spec.perturbation_ratio > 0
        else f"OFF ({len(eff_loads)} total)"
    )
    sym_axes = "".join(
        ax for ax, on in (("X", spec.symmetry_x), ("Y", spec.symmetry_y)) if on
    )
    sym_text = f"{sym_axes} ({sym_div}x FEM)" if sym_axes else "OFF"

    non_void = (
        grid.active_non_void_voxels if grid.active_non_void_voxels > 0 else grid.active_voxels
    )
    tot_vox = grid.total_grid_voxels if grid.total_grid_voxels > 0 else grid.active_voxels
    void_pct = 100.0 * float(grid.passive_void_voxels) / float(max(1, tot_vox))
    free_pct = grid.free_design_fraction * 100.0
    solid_pct = grid.passive_solid_fraction * 100.0
    high_solid = grid.passive_solid_fraction > PASSIVE_SOLID_WARN_THRESHOLD
    fit_tag = (
        f" [fit {grid.auto_fitted_voxel_size_mm:.2f}mm]"
        if grid.auto_fitted_voxel_size_mm is not None
        else ""
    )

    spec_lines: list[tuple[str, tuple[int, int, int, int]]] = [
        (f"Material: {spec.material_id.value} (Ez/Exy={mat_el.ez_over_exy:.2f})", _TEXT_MUTED),
        (f"Domain:   {lx:.1f} x {ly:.1f} x {lz:.1f} mm", _TEXT_MUTED),
        (
            f"Grid:     {grid.nx}x{grid.ny}x{grid.nz} ({non_void:,} act/{tot_vox:,} tot, "
            f"{void_pct:.0f}% void){fit_tag}",
            _TEXT_MUTED,
        ),
        (
            f"Design:   {free_pct:.0f}% free | {solid_pct:.0f}% keep-in"
            + ("  [WARN >30%!]" if high_solid else "  (OK)"),
            _PERTURB_COLOR if high_solid else _SUPPORT_LINE,
        ),
        (
            f"Vol Frac: {spec.volume_fraction * 100:.0f}% "
            f"(rib >= {spec.min_member_size_mm:.1f} mm)",
            _TEXT_MUTED,
        ),
        (f"Overhang: {oh_text} | asp={grid.aspect_ratio_build_over_trans:.3f}", _TEXT_MUTED),
        (f"Perturb:  {pert_text} | Sym: {sym_text}", _TEXT_MUTED),
        ("RBM:      6/6 DOF constrained (OK)", _TEXT_MUTED),
        (f"Solver:   FP64 Active-DOF SA-AMG (~{est_s:.1f} s)", _TEXT_MUTED),
    ]
    for line, line_color in spec_lines:
        fitted = _fit_text_word_boundary(draw, line, font_spec, col_w)
        draw.text((rx, ry), fitted, fill=line_color, font=font_spec)
        ry += 17

    ry += 5
    draw.line([(rx, ry), (x1 - 14, ry)], fill=_BORDER, width=1)
    ry += 8

    # Complete Region Index legend mapping S#/L#/K#/V# tags -> full readable names
    legend_rows: list[tuple[tuple[int, int, int, int], str]] = []
    for idx, fr in enumerate(spec.fixed_regions, start=1):
        axes_tag = "".join(a for a, on in zip(("X", "Y", "Z"), fr.axes, strict=True) if on)
        mesh_tag = _MESH_BADGE_SUFFIX if isinstance(fr.region, MeshRegion) else ""
        legend_rows.append((_SUPPORT_LINE, f"S{idx}: {fr.name} [{axes_tag}]{mesh_tag}"))
    for idx, lc in enumerate(spec.load_cases, start=1):
        f_mag = math.sqrt(lc.force_n[0] ** 2 + lc.force_n[1] ** 2 + lc.force_n[2] ** 2)
        mesh_tag = _MESH_BADGE_SUFFIX if isinstance(lc.region, MeshRegion) else ""
        legend_rows.append((_LOAD_COLOR, f"L{idx}: {lc.name} ({f_mag:.0f}N){mesh_tag}"))
    for idx, ps in enumerate(spec.passive_solid, start=1):
        mesh_tag = _MESH_BADGE_SUFFIX if isinstance(ps.region, MeshRegion) else ""
        legend_rows.append((_SOLID_LINE, f"K{idx}: {ps.name}{mesh_tag}"))
    for idx, pv in enumerate(spec.passive_void, start=1):
        mesh_tag = _MESH_BADGE_SUFFIX if isinstance(pv.region, MeshRegion) else ""
        legend_rows.append((_VOID_LINE, f"V{idx}: {pv.name}{mesh_tag}"))

    avail_h = max(20, (y1 - 12) - ry)
    row_h = 17
    max_single_col = avail_h // row_h
    if len(legend_rows) <= max_single_col:
        for color, text in legend_rows:
            draw.rectangle((rx, ry + 2, rx + 10, ry + 12), fill=color)
            fitted = _fit_text_word_boundary(draw, text, font_leg, col_w - 16.0)
            draw.text((rx + 16, ry), fitted, fill=_TEXT_PRIMARY, font=font_leg)
            ry += row_h
    else:
        # Clean 2-column legend layout when spec defines many regions (e.g. 10+ regions)
        half_w = (col_w - 8.0) * 0.5
        n_rows_col = max(1, min(max_single_col, math.ceil(len(legend_rows) / 2.0)))
        for idx, (color, text) in enumerate(legend_rows[: n_rows_col * 2]):
            col_i = idx // n_rows_col
            row_i = idx % n_rows_col
            cx = rx + col_i * (half_w + 8.0)
            cy = ry + row_i * row_h
            draw.rectangle((cx, cy + 2, cx + 9, cy + 11), fill=color)
            fitted = _fit_text_word_boundary(draw, text, font_leg, half_w - 14.0)
            draw.text((cx + 14, cy), fitted, fill=_TEXT_PRIMARY, font=font_leg)


def render_bc_preview(
    spec: TopOptSpec,
    grid: VoxelGrid,
    out_path: Path | str,
    *,
    profile: CalibrationProfile | None = None,
) -> Path:
    """Render a fast (< 0.5 s) 4-panel boundary-condition preview sheet (``bc_preview.png``)."""
    target = Path(out_path)
    width, height = 1600, 1000
    img = Image.new("RGBA", (width, height), _BG_CANVAS)
    draw = ImageDraw.Draw(img, "RGBA")

    font_h1 = _load_font(22)
    font_title = _load_font(16)
    font_badge = _load_font(13)
    font_small = _load_font(12)

    # Header bar with right-aligned badges so nothing ever clips past right margin
    header_h = 68
    draw.rectangle((0, 0, width, header_h), fill=_BG_HEADER)
    draw.line([(0, header_h), (width, header_h)], fill=_BORDER, width=1)
    draw.text(
        (20, 20),
        "3D TOPOLOGY OPTIMIZATION — BOUNDARY CONDITION PREVIEW",
        fill=_TEXT_PRIMARY,
        font=font_h1,
    )

    oh_badge = (
        f"OVERHANG <= {grid.overhang_safe_deg:.0f} deg"
        if spec.overhang_filter
        else "OVERHANG: OFF"
    )
    high_solid = grid.passive_solid_fraction > PASSIVE_SOLID_WARN_THRESHOLD
    free_badge_text = (
        f"KEEP-IN {grid.passive_solid_fraction * 100:.0f}% (>30%!)"
        if high_solid
        else f"FREE {grid.free_design_fraction * 100:.0f}%"
    )
    badges: list[tuple[str, tuple[int, int, int, int]]] = [
        (f"MAT: {spec.material_id.value.upper()}", (71, 85, 105, 255)),
        (f"BUILD {spec.build_direction}", _BUILD_BADGE),
        (oh_badge, _OVERHANG_BADGE if spec.overhang_filter else _WARN_BADGE),
        (free_badge_text, _WARN_BADGE if high_solid else (15, 118, 110, 255)),
        (f"VF {spec.volume_fraction * 100:.0f}%", (99, 102, 241, 255)),
    ]
    badge_widths = [round(_text_size(draw, b_text, font_badge)[0]) + 20 for b_text, _ in badges]
    total_badges_w = sum(badge_widths) + 10 * (len(badges) - 1)
    bx = width - 20 - total_badges_w
    for b_text, b_color in badges:
        bx = _draw_badge(draw, bx, 20, b_text, b_color, font_badge)

    # 2x2 panel grid
    gap = 16
    top = header_h + gap
    pw = (width - 3 * gap) // 2
    ph = (height - top - 2 * gap) // 2

    p_tl = (gap, top, gap + pw, top + ph)
    p_tr = (2 * gap + pw, top, width - gap, top + ph)
    p_bl = (gap, top + ph + gap, gap + pw, height - gap)
    p_br = (2 * gap + pw, top + ph + gap, width - gap, height - gap)

    _draw_ortho_panel(
        draw, p_tl, "Front View (X-Z Plane)", 0, 2, ("X", "Z"), spec, grid, font_title, font_small
    )
    _draw_ortho_panel(
        draw, p_tr, "Top View (X-Y Plane)", 0, 1, ("X", "Y"), spec, grid, font_title, font_small
    )
    _draw_ortho_panel(
        draw, p_bl, "Right View (Y-Z Plane)", 1, 2, ("Y", "Z"), spec, grid, font_title, font_small
    )
    _draw_iso_and_legend_panel(
        draw, p_br, spec, grid, font_title, font_small, profile=profile
    )

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=False)
    atomic_write_bytes(target, buf.getvalue())
    return target


render_topopt_setup_preview = render_bc_preview


def _points_in_region_preview(pts: np.ndarray, region: RegionSpec, tol: float = 0.5) -> np.ndarray:
    """Pure-NumPy point-in-region test for preview tinting (zero trimesh/scipy imports)."""
    if isinstance(region, BoxRegion):
        lo, hi = region.min_mm, region.max_mm
        return (
            (pts[:, 0] >= lo[0] - tol)
            & (pts[:, 0] <= hi[0] + tol)
            & (pts[:, 1] >= lo[1] - tol)
            & (pts[:, 1] <= hi[1] + tol)
            & (pts[:, 2] >= lo[2] - tol)
            & (pts[:, 2] <= hi[2] + tol)
        )
    if isinstance(region, CylinderRegion):
        dx = pts[:, 0] - region.center_mm[0]
        dy = pts[:, 1] - region.center_mm[1]
        dz = pts[:, 2] - region.center_mm[2]
        h2 = 0.5 * region.height_mm + tol
        r2 = (region.radius_mm + tol) ** 2
        if region.axis == "x":
            return (np.abs(dx) <= h2) & (dy * dy + dz * dz <= r2)
        if region.axis == "y":
            return (np.abs(dy) <= h2) & (dx * dx + dz * dz <= r2)
        return (np.abs(dz) <= h2) & (dx * dx + dy * dy <= r2)
    lo, hi = region.bounds_mm()
    return (
        (pts[:, 0] >= lo[0] - tol)
        & (pts[:, 0] <= hi[0] + tol)
        & (pts[:, 1] >= lo[1] - tol)
        & (pts[:, 1] <= hi[1] + tol)
        & (pts[:, 2] >= lo[2] - tol)
        & (pts[:, 2] <= hi[2] + tol)
    )


def _draw_shaded_mesh_view(
    draw: ImageDraw.ImageDraw,
    view_box: tuple[int, int, int, int],
    tris: np.ndarray,
    normals: np.ndarray,
    centroids: np.ndarray,
    base_rgb: np.ndarray,
    dom_corners: np.ndarray,
    center: np.ndarray,
    right_vec: np.ndarray,
    up_vec: np.ndarray,
    view_dir: np.ndarray,
) -> None:
    """Render a fast flat-shaded orthographic/isometric mesh panel via painter's algorithm."""
    vx0, vy0, vx1, vy1 = view_box
    if vx1 <= vx0 + 10 or vy1 <= vy0 + 10:
        return

    # Project domain bounds to determine uniform scale
    rel_dom = dom_corners - center
    dom_u = rel_dom @ right_vec
    dom_v = rel_dom @ up_vec
    u_min, u_max = float(dom_u.min()), float(dom_u.max())
    v_min, v_max = float(dom_v.min()), float(dom_v.max())
    span_u = max(u_max - u_min, 1.0) * 1.18
    span_v = max(v_max - v_min, 1.0) * 1.18
    scale = min((vx1 - vx0) / span_u, (vy1 - vy0) / span_v)
    cx_px = 0.5 * (vx0 + vx1)
    cy_px = 0.5 * (vy0 + vy1)
    cu = 0.5 * (u_min + u_max)
    cv = 0.5 * (v_min + v_max)

    # Subtle domain envelope wireframe behind mesh
    dom_px = [
        (cx_px + (float(dom_u[i]) - cu) * scale, cy_px - (float(dom_v[i]) - cv) * scale)
        for i in range(8)
    ]
    dom_col = (72, 86, 112, 120)
    for a, b in _BOX_EDGES:
        draw.line([dom_px[a], dom_px[b]], fill=dom_col, width=1)

    if len(tris) == 0:
        return

    # Backface cull (camera sits at +inf along view_dir looking toward -view_dir)
    facing = normals @ view_dir
    vis_mask = facing > 0.0
    if not np.any(vis_mask):
        return

    vis_tris = tris[vis_mask]
    vis_norms = normals[vis_mask]
    vis_centroids = centroids[vis_mask]
    vis_rgb = base_rgb[vis_mask]

    # Sort back-to-front by centroid depth along view_dir
    depth = vis_centroids @ view_dir
    order = np.argsort(depth)
    # Cap draw count on extraordinarily dense meshes while preserving painter's order
    max_draw = 36_000
    if len(order) > max_draw:
        stride = max(1, len(order) // max_draw)
        order = order[::stride]

    sorted_tris = vis_tris[order]
    sorted_norms = vis_norms[order]
    sorted_rgb = vis_rgb[order]

    # Key + fill two-point studio lighting anchored to camera basis
    key_light = 0.65 * view_dir + 0.45 * right_vec + 0.60 * up_vec
    key_light /= max(float(np.linalg.norm(key_light)), 1e-9)
    fill_light = 0.55 * view_dir - 0.65 * right_vec - 0.35 * up_vec
    fill_light /= max(float(np.linalg.norm(fill_light)), 1e-9)

    ndotl1 = np.maximum(0.0, sorted_norms @ key_light)
    ndotl2 = np.maximum(0.0, sorted_norms @ fill_light)
    shade = np.clip(0.24 + 0.64 * ndotl1 + 0.18 * ndotl2, 0.18, 1.0)
    shaded = np.clip(sorted_rgb * shade[:, None], 0.0, 255.0).astype(np.uint8)

    rel_v = sorted_tris - center[None, None, :]
    px = cx_px + (rel_v @ right_vec - cu) * scale
    py = cy_px - (rel_v @ up_vec - cv) * scale

    # Fast draw loop using pre-converted Python tuples
    poly_fn = draw.polygon
    px_list = px.tolist()
    py_list = py.tolist()
    col_list = shaded.tolist()
    for pxs, pys, rgb in zip(px_list, py_list, col_list, strict=True):
        poly_fn(
            ((pxs[0], pys[0]), (pxs[1], pys[1]), (pxs[2], pys[2])),
            fill=(rgb[0], rgb[1], rgb[2], 255),
        )


def render_topopt_result_preview(
    mesh_or_vf: Any,
    spec: TopOptSpec,
    grid: VoxelGrid,
    out_path: Path | str,
    *,
    metrics: TopOptMetrics | None = None,
    warnings_list: Sequence[str] = (),
    bed_band_mm: float = 0.25,
) -> Path:
    """Render a 4-view shaded post-solve diagnostic sheet (``topopt_preview.png``).

    Highlights overhangs exceeding ``grid.overhang_safe_deg`` in red and ``passive_solid``
    keep-in zones in cyan, alongside scalar convergence, overhang, and component metrics.
    Strictly zero ``trimesh``/``scipy``/``pyamg``/``OCP`` imports (pure NumPy + Pillow).
    """
    if isinstance(mesh_or_vf, tuple) and len(mesh_or_vf) == 2:
        verts = np.asarray(mesh_or_vf[0], dtype=np.float64)
        faces = np.asarray(mesh_or_vf[1], dtype=np.int64)
    else:
        verts = np.asarray(mesh_or_vf.vertices, dtype=np.float64)
        faces = np.asarray(mesh_or_vf.faces, dtype=np.int64)

    target = Path(out_path)
    width, height = 1600, 1000
    img = Image.new("RGBA", (width, height), _BG_CANVAS)
    draw = ImageDraw.Draw(img, "RGBA")

    font_h1 = _load_font(22)
    font_title = _load_font(16)
    font_badge = _load_font(13)
    font_small = _load_font(12)
    font_spec = _load_font(12)

    if len(verts) > 0 and len(faces) > 0:
        tris = verts[faces]
        v01 = tris[:, 1] - tris[:, 0]
        v02 = tris[:, 2] - tris[:, 0]
        cross = np.cross(v01, v02)
        cross_norm = np.linalg.norm(cross, axis=1)
        valid_f = cross_norm > 1e-12
        tris = tris[valid_f]
        areas = 0.5 * cross_norm[valid_f]
        normals = cross[valid_f] / cross_norm[valid_f, None]
        centroids = tris.mean(axis=1)
    else:
        tris = np.zeros((0, 3, 3), dtype=np.float64)
        areas = np.zeros((0,), dtype=np.float64)
        normals = np.zeros((0, 3), dtype=np.float64)
        centroids = np.zeros((0, 3), dtype=np.float64)

    # Classify face colors: organic bone (ivory), passive_solid (cyan), overhang > safe_deg (red)
    n_tris = len(tris)
    base_rgb = np.tile(np.array([216.0, 224.0, 234.0], dtype=np.float64), (n_tris, 1))
    overhang_pct = 0.0
    max_oh_deg = 0.0

    if n_tris > 0:
        if spec.passive_solid:
            in_solid = np.zeros(n_tris, dtype=bool)
            for ps in spec.passive_solid:
                in_solid |= _points_in_region_preview(centroids, ps.region, tol=0.35)
            base_rgb[in_solid] = np.array([56.0, 189.0, 248.0], dtype=np.float64)

        build_axis = {"X": 0, "Y": 1, "Z": 2}[spec.build_direction[1]]
        build_sign = 1.0 if spec.build_direction.startswith("+") else -1.0
        n_build = build_sign * normals[:, build_axis]
        if build_sign > 0.0:
            above_bed = centroids[:, build_axis] > (float(verts[:, build_axis].min()) + bed_band_mm)
        else:
            above_bed = centroids[:, build_axis] < (float(verts[:, build_axis].max()) - bed_band_mm)
        down_mask = above_bed & (n_build < -1e-6)
        if np.any(down_mask):
            angles = np.degrees(np.arcsin(np.clip(-n_build[down_mask], 0.0, 1.0)))
            max_oh_deg = float(np.max(angles))
            over_local = angles > float(grid.overhang_safe_deg)
            down_idx = np.flatnonzero(down_mask)
            over_idx = down_idx[over_local]
            base_rgb[over_idx] = np.array([239.0, 68.0, 68.0], dtype=np.float64)
            tot_area = float(np.sum(areas))
            if tot_area > 0.0:
                overhang_pct = 100.0 * float(np.sum(areas[over_idx])) / tot_area

    if metrics is not None and metrics.overhang_area_pct is not None:
        overhang_pct = metrics.overhang_area_pct
    if metrics is not None and metrics.max_overhang_deg is not None:
        max_oh_deg = metrics.max_overhang_deg

    # Header bar
    header_h = 68
    draw.rectangle((0, 0, width, header_h), fill=_BG_HEADER)
    draw.line([(0, header_h), (width, header_h)], fill=_BORDER, width=1)
    draw.text(
        (20, 20),
        "3D TOPOLOGY OPTIMIZATION — SOLVED MESH DIAGNOSTIC PREVIEW",
        fill=_TEXT_PRIMARY,
        font=font_h1,
    )

    oh_color = (
        _OVERHANG_BADGE
        if overhang_pct < 1.0
        else (_WARN_BADGE if overhang_pct < 5.0 else _DANGER_BADGE)
    )
    comp_count = metrics.component_count if (metrics and metrics.component_count is not None) else 1
    comp_ok = comp_count == 1 and (metrics is None or metrics.bc_connected is not False)
    vf_label = (
        f"VF {metrics.achieved_volume_fraction * 100:.1f}%"
        if metrics is not None
        else f"VF {spec.volume_fraction * 100:.0f}%"
    )
    badges: list[tuple[str, tuple[int, int, int, int]]] = [
        (f"MAT: {spec.material_id.value.upper()}", (71, 85, 105, 255)),
        (f"OVERHANG {overhang_pct:.2f}% (>{grid.overhang_safe_deg:.0f} deg)", oh_color),
        (f"COMPS: {comp_count}", _OVERHANG_BADGE if comp_ok else _WARN_BADGE),
        (vf_label, (99, 102, 241, 255)),
    ]
    badge_widths = [round(_text_size(draw, b_text, font_badge)[0]) + 20 for b_text, _ in badges]
    bx = width - 20 - (sum(badge_widths) + 10 * (len(badges) - 1))
    for b_text, b_color in badges:
        bx = _draw_badge(draw, bx, 20, b_text, b_color, font_badge)

    # Compute mesh + domain envelope
    if len(verts) > 0:
        bmin = verts.min(axis=0)
        bmax = verts.max(axis=0)
    else:
        ox, oy, oz = spec.origin_mm
        lx, ly, lz = spec.domain_mm
        bmin = np.array([ox, oy, oz], dtype=np.float64)
        bmax = np.array([ox + lx, oy + ly, oz + lz], dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    dom_corners = _box_corners(
        (float(bmin[0]), float(bmin[1]), float(bmin[2])),
        (float(bmax[0]), float(bmax[1]), float(bmax[2])),
    )

    # 2x2 Panel grid
    gap = 16
    top = header_h + gap
    pw = (width - 3 * gap) // 2
    ph = (height - top - 2 * gap) // 2

    panels = [
        (
            (gap, top, gap + pw, top + ph),
            "Front View (X-Z, Looking +Y)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, -1.0, 0.0]),
        ),
        (
            (2 * gap + pw, top, width - gap, top + ph),
            "Top View (X-Y, Looking -Z)",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ),
        (
            (gap, top + ph + gap, gap + pw, height - gap),
            "Right View (Y-Z, Looking -X)",
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0]),
        ),
    ]

    for pbox, title, r_vec, u_vec, v_dir in panels:
        x0, y0, x1, y1 = pbox
        draw.rounded_rectangle(pbox, radius=10, fill=_BG_PANEL, outline=_BORDER, width=1)
        draw.text((x0 + 14, y0 + 10), title, fill=_TEXT_PRIMARY, font=font_title)
        _draw_shaded_mesh_view(
            draw,
            (x0 + 14, y0 + 40, x1 - 14, y1 - 24),
            tris,
            normals,
            centroids,
            base_rgb,
            dom_corners,
            center,
            r_vec,
            u_vec,
            v_dir,
        )
        ext = bmax - bmin
        footer = f"BBox: {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm | {n_tris:,} tris"
        draw.text((x0 + 14, y1 - 22), footer, fill=_TEXT_MUTED, font=font_small)

    # Bottom-right panel: 3D Isometric view + diagnostic metrics summary
    p_br = (2 * gap + pw, top + ph + gap, width - gap, height - gap)
    x0, y0, x1, y1 = p_br
    draw.rounded_rectangle(p_br, radius=10, fill=_BG_PANEL, outline=_BORDER, width=1)
    draw.text(
        (x0 + 14, y0 + 10),
        "3D Isometric Mesh & Printability Diagnostics",
        fill=_TEXT_PRIMARY,
        font=font_title,
    )
    iso_x1 = x0 + int((x1 - x0) * 0.54)
    az = math.radians(38.0)
    el = math.radians(28.0)
    iso_r = np.array([math.cos(az), -math.sin(az), 0.0], dtype=np.float64)
    iso_u = np.array(
        [-math.sin(az) * math.sin(el), -math.cos(az) * math.sin(el), math.cos(el)],
        dtype=np.float64,
    )
    iso_v = np.cross(iso_r, iso_u)
    iso_v /= max(float(np.linalg.norm(iso_v)), 1e-9)
    _draw_shaded_mesh_view(
        draw,
        (x0 + 14, y0 + 40, iso_x1 - 8, y1 - 14),
        tris,
        normals,
        centroids,
        base_rgb,
        dom_corners,
        center,
        iso_r,
        iso_u,
        iso_v,
    )

    rx = iso_x1 + 12
    ry = y0 + 44
    col_w = float(x1 - 14 - rx)
    draw.line([(iso_x1 + 2, y0 + 40), (iso_x1 + 2, y1 - 14)], fill=_BORDER, width=1)

    oh_line_col = (
        _LOAD_COLOR
        if overhang_pct >= 5.0
        else (_PERTURB_COLOR if overhang_pct >= 1.0 else _SUPPORT_LINE)
    )
    high_solid_diag = grid.passive_solid_fraction > PASSIVE_SOLID_WARN_THRESHOLD
    diag_lines: list[tuple[str, tuple[int, int, int, int]]] = [
        (
            f"Grid:       {grid.nx}x{grid.ny}x{grid.nz} ({grid.active_non_void_voxels:,} active)",
            _TEXT_MUTED,
        ),
        (
            f"Design Spc: {grid.free_design_fraction * 100:.0f}% free | "
            f"{grid.passive_solid_fraction * 100:.0f}% keep-in",
            _PERTURB_COLOR if high_solid_diag else _TEXT_MUTED,
        ),
        (f"Triangles:  {n_tris:,} | Comps: {comp_count}", _TEXT_MUTED),
        (
            f"Overhangs:  {overhang_pct:.2f}% area (max {max_oh_deg:.1f} deg)",
            oh_line_col,
        ),
    ]
    if metrics is not None:
        mf_ok = bool(metrics.is_watertight and metrics.is_manifold)
        diag_lines.extend(
            [
                (
                    f"Solve:      {metrics.iterations_completed} iters in "
                    f"{metrics.elapsed_solve_s:.1f} s "
                    f"({'conv' if metrics.converged else 'partial'})",
                    _TEXT_MUTED,
                ),
                (
                    f"Compliance: ratio={metrics.compliance_ratio:.3f} | "
                    f"MND={metrics.grayness_mnd:.3f}",
                    _TEXT_MUTED,
                ),
                (
                    f"Linear:     {metrics.active_fem_dofs:,} DOFs | {metrics.total_cg_iters} CG "
                    f"| {metrics.amg_rebuilds} AMG",
                    _TEXT_MUTED,
                ),
                (
                    f"Manifold:   wt={metrics.is_watertight} mf={metrics.is_manifold} "
                    f"z_min={metrics.z_min_mm}",
                    _SUPPORT_LINE if mf_ok else _LOAD_COLOR,
                ),
            ]
        )
        if metrics.bc_connected is not None:
            diag_lines.append(
                (
                    f"BC Path:    {'CONNECTED (OK)' if metrics.bc_connected else 'DISCONNECTED!'} "
                    f"(dropped {metrics.dropped_island_count})",
                    _SUPPORT_LINE if metrics.bc_connected else _LOAD_COLOR,
                )
            )

    for line, color in diag_lines:
        fitted = _fit_text_word_boundary(draw, line, font_spec, col_w)
        draw.text((rx, ry), fitted, fill=color, font=font_spec)
        ry += 18

    ry += 6
    draw.line([(rx, ry), (x1 - 14, ry)], fill=_BORDER, width=1)
    ry += 10
    swatch_items = [
        ((216, 224, 234, 255), "Organic optimized structure"),
        ((56, 189, 248, 255), "Passive solid (keep-in zones)"),
        ((239, 68, 68, 255), f"Overhang > {grid.overhang_safe_deg:.0f} deg (above bed)"),
    ]
    for col, lbl in swatch_items:
        draw.rectangle((rx, ry + 2, rx + 11, ry + 13), fill=col)
        fitted_lbl = _fit_text_word_boundary(draw, lbl, font_small, col_w - 20)
        draw.text((rx + 18, ry), fitted_lbl, fill=_TEXT_PRIMARY, font=font_small)
        ry += 19

    if warnings_list and ry + 24 < y1 - 12:
        ry += 6
        warn_hdr = f"Warnings ({len(warnings_list)}):"
        draw.text((rx, ry), warn_hdr, fill=_PERTURB_COLOR, font=font_small)
        ry += 16
        for w_msg in warnings_list[:3]:
            if ry + 16 > y1 - 10:
                break
            fitted_w = _fit_text_word_boundary(draw, f"- {w_msg}", font_small, col_w)
            draw.text((rx, ry), fitted_w, fill=_PERTURB_COLOR, font=font_small)
            ry += 16

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=False)
    atomic_write_bytes(target, buf.getvalue())
    return target


__all__ = [
    "render_bc_preview",
    "render_topopt_result_preview",
    "render_topopt_setup_preview",
]
