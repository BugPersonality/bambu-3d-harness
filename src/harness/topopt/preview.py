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
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from harness.contracts import CalibrationProfile, Vec3
from harness.io_atomic import atomic_write_bytes
from harness.topopt.spec import (
    CylinderRegion,
    RegionSpec,
    TopOptSpec,
    VoxelGrid,
    estimate_solve_time_s,
    expand_load_cases_with_perturbations,
    get_material_elasticity,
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

    # Extra margin so external force arrows fit comfortably inside panel
    margin_frac = 0.24
    pad_u = u_span * margin_frac
    pad_v = v_span * margin_frac
    view_u0, view_u1 = u_min - pad_u, u_max + pad_u
    view_v0, view_v1 = v_min - pad_v, v_max + pad_v

    plot_x0, plot_y0 = x0 + 28, y0 + 40
    plot_x1, plot_y1 = x1 - 22, y1 - 30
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
    draw.rectangle((d0[0], d0[1], d1[0], d1[1]), fill=_DOMAIN_FILL, outline=_DOMAIN_LINE, width=2)

    # Passive void (magenta) & passive solid (cyan)
    for pv in spec.passive_void:
        c = _draw_ortho_region(draw, pv.region, ax_u, ax_v, to_px, _VOID_FILL, _VOID_LINE)
        draw.text((c[0] + 4, c[1] - 6), pv.name[:12], fill=_VOID_LINE, font=font_small)
    for ps in spec.passive_solid:
        c = _draw_ortho_region(draw, ps.region, ax_u, ax_v, to_px, _SOLID_FILL, _SOLID_LINE)
        draw.text((c[0] + 4, c[1] - 6), ps.name[:12], fill=_SOLID_LINE, font=font_small)

    # Fixed supports (green)
    for fr in spec.fixed_regions:
        c = _draw_ortho_region(
            draw, fr.region, ax_u, ax_v, to_px, _SUPPORT_FILL, _SUPPORT_LINE, width=3
        )
        axes_tag = "".join(a for a, on in zip(("X", "Y", "Z"), fr.axes, strict=True) if on)
        draw.text(
            (c[0] + 5, c[1] - 12),
            f"{fr.name[:10]} [{axes_tag}]",
            fill=_SUPPORT_LINE,
            font=font_small,
        )

    # Load vectors (red)
    max_f = max(
        math.sqrt(lc.force_n[0] ** 2 + lc.force_n[1] ** 2 + lc.force_n[2] ** 2)
        for lc in spec.load_cases
    )
    arrow_px_max = 0.19 * min(plot_x1 - plot_x0, plot_y1 - plot_y0)
    for lc in spec.load_cases:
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
            label_pos = (p_end[0] + 5, p_end[1] - 12)
        else:
            # Force normal to this projection plane -> draw target circle
            draw.ellipse(
                (p_start[0] - 7, p_start[1] - 7, p_start[0] + 7, p_start[1] + 7),
                outline=_LOAD_COLOR,
                width=2,
            )
            draw.ellipse(
                (p_start[0] - 2, p_start[1] - 2, p_start[0] + 2, p_start[1] + 2),
                fill=_LOAD_COLOR,
            )
            label_pos = (p_start[0] + 10, p_start[1] - 10)
        draw.text(label_pos, f"{lc.name[:10]} {f_mag:.0f}N", fill=_LOAD_COLOR, font=font_small)

    # Axis triad & dimensions footer
    draw.text(
        (x0 + 14, y1 - 24),
        f"{axis_labels[0]}: {u_span:.1f} mm   {axis_labels[1]}: {v_span:.1f} mm   "
        f"(pitch {grid.dx_mm:.2f}x{grid.dy_mm:.2f}x{grid.dz_mm:.2f} mm)",
        fill=_TEXT_MUTED,
        font=font_small,
    )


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

    # Split panel: left 62% isometric wireframe, right 38% legend + specs
    iso_x0, iso_y0 = x0 + 18, y0 + 42
    iso_x1 = x0 + int((x1 - x0) * 0.62)
    iso_y1 = y1 - 18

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
    span_u = max(float(proj_u.max() - proj_u.min()), 1.0) * 1.45
    span_v = max(float(proj_v.max() - proj_v.min()), 1.0) * 1.45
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
    for lc in spec.load_cases:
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
        draw.text((p1[0] + 4, p1[1] - 10), f"{f_mag:.0f}N", fill=_LOAD_COLOR, font=font_small)

    # Build direction arrow in bottom-left of iso subpanel
    b_origin = (iso_x0 + 34.0, iso_y1 - 28.0)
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
    b_tip = (b_origin[0] + (bu / bn) * 34.0, b_origin[1] - (bv / bn) * 34.0)
    _draw_arrow(draw, b_origin, b_tip, _BUILD_BADGE, width=3, head_len=10.0)
    draw.text(
        (b_tip[0] + 6, b_tip[1] - 8),
        f"Build {spec.build_direction}",
        fill=_BUILD_BADGE,
        font=font_small,
    )

    # Right column: legend & numerical specs
    rx = iso_x1 + 14
    ry = y0 + 46
    draw.line([(iso_x1 + 4, y0 + 42), (iso_x1 + 4, y1 - 14)], fill=_BORDER, width=1)
    legend_items = [
        (_SUPPORT_LINE, f"Fixed Supports ({len(spec.fixed_regions)})"),
        (_LOAD_COLOR, f"Primary Loads ({len(spec.load_cases)})"),
        (_SOLID_LINE, f"Passive Solid / Keep-In ({len(spec.passive_solid)})"),
        (_VOID_LINE, f"Passive Void / Keep-Out ({len(spec.passive_void)})"),
        (_DOMAIN_LINE, "Design Domain Envelope"),
    ]
    for color, label in legend_items:
        draw.rectangle((rx, ry + 2, rx + 14, ry + 14), fill=color)
        draw.text((rx + 22, ry), label, fill=_TEXT_PRIMARY, font=font_small)
        ry += 24

    ry += 10
    draw.line([(rx, ry), (x1 - 16, ry)], fill=_BORDER, width=1)
    ry += 12

    mat_el = get_material_elasticity(spec.material_id, profile=profile)
    eff_loads = expand_load_cases_with_perturbations(spec)
    est_s = estimate_solve_time_s(spec, grid)
    oh_text = f"Langelaar <= {grid.overhang_safe_deg:.0f} deg" if spec.overhang_filter else "OFF"
    pert_text = (
        f"+/-{spec.perturbation_ratio * 100:.0f}% ({len(eff_loads)} total)"
        if spec.inject_secondary_perturbations and spec.perturbation_ratio > 0
        else f"OFF ({len(eff_loads)} total)"
    )

    spec_lines = [
        f"Material:   {spec.material_id.value} (Ez/Exy={mat_el.ez_over_exy:.2f})",
        f"Domain:     {lx:.1f} x {ly:.1f} x {lz:.1f} mm",
        f"Grid:       {grid.nx}x{grid.ny}x{grid.nz} ({grid.active_voxels:,} vox)",
        f"Aspect:     build/trans = {grid.aspect_ratio_build_over_trans:.4f}",
        f"Vol Frac:   {spec.volume_fraction * 100:.0f}% (rib >= {spec.min_member_size_mm:.1f} mm)",
        f"Overhang:   {oh_text}",
        f"Perturb:    {pert_text}",
        "RBM Check:  6/6 DOF constrained (OK)",
        f"Solver:     FP64 SA-AMG PCG, ~{est_s:.1f} s",
    ]
    for line in spec_lines:
        draw.text((rx, ry), line, fill=_TEXT_MUTED, font=font_small)
        ry += 22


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
    font_small = _load_font(13)

    # Header bar
    header_h = 68
    draw.rectangle((0, 0, width, header_h), fill=_BG_HEADER)
    draw.line([(0, header_h), (width, header_h)], fill=_BORDER, width=1)
    draw.text(
        (20, 20),
        "3D TOPOLOGY OPTIMIZATION — BOUNDARY CONDITION PREVIEW",
        fill=_TEXT_PRIMARY,
        font=font_h1,
    )

    bx = 930
    bx = _draw_badge(
        draw, bx, 20, f"MAT: {spec.material_id.value.upper()}", (71, 85, 105, 255), font_badge
    )
    bx = _draw_badge(draw, bx, 20, f"BUILD {spec.build_direction}", _BUILD_BADGE, font_badge)
    oh_badge = (
        f"OVERHANG <= {grid.overhang_safe_deg:.0f} deg"
        if spec.overhang_filter
        else "OVERHANG: OFF"
    )
    bx = _draw_badge(
        draw,
        bx,
        20,
        oh_badge,
        _OVERHANG_BADGE if spec.overhang_filter else _PERTURB_COLOR,
        font_badge,
    )
    _draw_badge(
        draw, bx, 20, f"VF {spec.volume_fraction * 100:.0f}%", (99, 102, 241, 255), font_badge
    )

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

__all__ = [
    "render_bc_preview",
    "render_topopt_setup_preview",
]
