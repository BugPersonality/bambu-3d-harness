"""Pure-NumPy orthographic/isometric Z-buffer mesh rasterizer & overhang shader."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from PIL import Image

from harness.cad_lib.profiles import normalize_material_id
from harness.config import BED_FOOTPRINT_Z_MAX_MM
from harness.contracts import MaterialId

DEFAULT_BG_PANEL_RGB: Final[tuple[int, int, int]] = (22, 26, 36)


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


def material_base_rgb(material: str) -> np.ndarray:
    """Return studio base RGB color vector for ``material``."""
    norm = normalize_material_id(material)
    if norm == str(MaterialId.PETG_CF):
        return np.array([50.0, 54.0, 63.0], dtype=np.float32)  # #32363F matte carbon
    if norm == str(MaterialId.TPU):
        return np.array([120.0, 185.0, 215.0], dtype=np.float32)
    return np.array([232.0, 236.0, 242.0], dtype=np.float32)  # #E8ECF2 White PLA Basic


def compute_camera_basis(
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


def rasterize_mesh_view(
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
    bg_rgb: tuple[int, int, int] = DEFAULT_BG_PANEL_RGB,
) -> RasterViewResult:
    """Exact per-pixel NumPy Z-buffer orthographic/isometric shaded rasterizer."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Raster dimensions must be positive, got ({width}, {height})")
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
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.all(np.isfinite(verts)):
        raise ValueError("Rasterizer requires finite (N, 3) vertex coordinates")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"Rasterizer requires (M, 3) triangle indices, got shape {tris.shape}")
    if int(tris.min()) < 0 or int(tris.max()) >= len(verts):
        raise ValueError("Rasterizer triangle indices out of vertex array bounds")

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

    if (
        fixed_scale_px_per_mm is not None
        and math.isfinite(fixed_scale_px_per_mm)
        and fixed_scale_px_per_mm > 0.0
    ):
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

    img_arr = np.full((height, width, 3), bg_rgb, dtype=np.uint8)
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = fl[:, 0] > 1e-10
    fn = fn[valid] / fl[valid]
    tris = tris[valid]
    tri_centroids = tri_centroids[valid]

    # Backface culling
    cam_dot = fn @ cam_dir
    keep = cam_dot > 1e-6
    tris = tris[keep]
    fn = fn[keep]
    tri_centroids = tri_centroids[keep]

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
        intensity = (
            0.52
            + 0.36 * np.clip(fn @ cam_dir, 0.0, 1.0)
            + 0.14 * np.clip(fn @ key_light, 0.0, 1.0)
        )
        intensity = np.clip(intensity, 0.48, 1.04).astype(np.float32)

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
        intensity = (
            0.26
            + 0.52 * np.clip(fn @ key_light, 0.0, 1.0)
            + 0.18 * np.clip(fn @ fill_light, 0.0, 1.0)
            + 0.10 * np.clip(fn @ rim_light, 0.0, 1.0)
        )
        intensity = np.clip(intensity, 0.22, 1.05).astype(np.float32)
        base_rgb = material_base_rgb(material)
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


__all__ = [
    "DEFAULT_BG_PANEL_RGB",
    "RasterViewResult",
    "compute_camera_basis",
    "material_base_rgb",
    "rasterize_mesh_view",
]
