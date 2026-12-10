"""Pure-NumPy orthographic/isometric Z-buffer mesh rasterizer & overhang shader."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final, Literal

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
        # Studio-lit matte graphite carbon: clearly dark yet legible against #161A24
        return np.array([92.0, 99.0, 112.0], dtype=np.float32)
    if norm == str(MaterialId.TPU):
        return np.array([120.0, 185.0, 215.0], dtype=np.float32)
    return np.array([232.0, 236.0, 242.0], dtype=np.float32)  # #E8ECF2 White PLA Basic


def _is_dark_material_rgb(base_rgb: np.ndarray) -> bool:
    """Return True when ``base_rgb`` has low relative luminance needing contrast lift."""
    luma = float(0.2126 * base_rgb[0] + 0.7152 * base_rgb[1] + 0.0722 * base_rgb[2])
    return luma < 130.0


def extract_mesh_face_colors_rgb(mesh: Any) -> np.ndarray | None:
    """Extract per-face ``(F, 3) uint8`` RGB colors when ``mesh`` has multi-color visuals.

    Returns ``None`` for uniform/uncolored meshes so single-material parts keep the
    studio material base palette; preserves distinct RGB colors whenever ``>= 2``
    colors exist across face or vertex color channels (e.g. multi-color AMS meshes).
    """
    faces = getattr(mesh, "faces", None)
    visual = getattr(mesh, "visual", None)
    if faces is None or visual is None or len(faces) == 0:
        return None
    n_faces = len(faces)

    kind = getattr(visual, "kind", None)
    raw_face_rgb: np.ndarray | None = None
    if kind == "face":
        fc = getattr(visual, "face_colors", None)
        if fc is not None and len(fc) == n_faces:
            arr = np.asarray(fc)
            if arr.ndim == 2 and arr.shape[1] >= 3:
                raw_face_rgb = arr[:, :3]
    elif kind == "vertex":
        vc = getattr(visual, "vertex_colors", None)
        verts = getattr(mesh, "vertices", None)
        if vc is not None and verts is not None and len(vc) == len(verts):
            arr = np.asarray(vc)
            if arr.ndim == 2 and arr.shape[1] >= 3:
                faces_arr = np.asarray(faces, dtype=np.int64)
                tri_vc = arr[faces_arr, :3].astype(np.float32)
                raw_face_rgb = np.round(tri_vc.mean(axis=1))
    else:
        to_color = getattr(visual, "to_color", None)
        if callable(to_color):
            try:
                converted = to_color()
                vc = getattr(converted, "vertex_colors", None)
                fc = getattr(converted, "face_colors", None)
                if fc is not None and len(fc) == n_faces:
                    arr = np.asarray(fc)
                    if arr.ndim == 2 and arr.shape[1] >= 3:
                        raw_face_rgb = arr[:, :3]
                elif vc is not None and len(vc) == len(getattr(mesh, "vertices", ())):
                    arr = np.asarray(vc)
                    if arr.ndim == 2 and arr.shape[1] >= 3:
                        faces_arr = np.asarray(faces, dtype=np.int64)
                        raw_face_rgb = np.round(arr[faces_arr, :3].astype(np.float32).mean(axis=1))
            except Exception:
                return None

    if raw_face_rgb is None or len(raw_face_rgb) != n_faces:
        return None

    rgb_f = np.asarray(raw_face_rgb, dtype=np.float32)
    if rgb_f.size == 0 or not np.all(np.isfinite(rgb_f)):
        return None
    if float(rgb_f.max()) <= 1.0 + 1e-4:
        rgb_u8 = np.clip(np.round(rgb_f * 255.0), 0, 255).astype(np.uint8)
    else:
        rgb_u8 = np.clip(np.round(rgb_f), 0, 255).astype(np.uint8)

    # Require >= 2 distinct colors so single-color STL/3MF meshes retain studio material tint
    sample = rgb_u8[:: max(1, len(rgb_u8) // 4096)]
    if len(np.unique(sample, axis=0)) < 2 and len(np.unique(rgb_u8, axis=0)) < 2:
        return None
    return rgb_u8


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
    face_colors_rgb: np.ndarray | None = None,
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

    per_face_rgb: np.ndarray | None = None
    if face_colors_rgb is not None:
        fc_arr = np.asarray(face_colors_rgb, dtype=np.float32)
        if fc_arr.ndim == 2 and fc_arr.shape[0] == len(tris) and fc_arr.shape[1] >= 3:
            fc_rgb = fc_arr[:, :3]
            if np.all(np.isfinite(fc_rgb)):
                if float(fc_rgb.max()) <= 1.0 + 1e-4:
                    fc_rgb = fc_rgb * 255.0
                per_face_rgb = np.clip(fc_rgb, 0.0, 255.0).astype(np.float32)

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
    if per_face_rgb is not None:
        per_face_rgb = per_face_rgb[valid]

    # Backface culling
    cam_dot = fn @ cam_dir
    keep = cam_dot > 1e-6
    tris = tris[keep]
    fn = fn[keep]
    tri_centroids = tri_centroids[keep]
    if per_face_rgb is not None:
        per_face_rgb = per_face_rgb[keep]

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

    is_dark_material = False
    use_per_face_colors = color_mode == "material" and per_face_rgb is not None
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
    elif use_per_face_colors and per_face_rgb is not None:
        luma = (
            0.2126 * per_face_rgb[:, 0]
            + 0.7152 * per_face_rgb[:, 1]
            + 0.0722 * per_face_rgb[:, 2]
        )
        dark_mask = luma < 130.0
        is_dark_material = bool(np.any(dark_mask))

        light_intensity = np.clip(
            0.26
            + 0.52 * np.clip(fn @ key_light, 0.0, 1.0)
            + 0.18 * np.clip(fn @ fill_light, 0.0, 1.0)
            + 0.10 * np.clip(fn @ rim_light, 0.0, 1.0),
            0.22,
            1.05,
        ).astype(np.float32)
        lit = light_intensity[:, None] * per_face_rgb

        if np.any(dark_mask):
            dark_intensity = np.clip(
                0.40
                + 0.48 * np.clip(fn[dark_mask] @ key_light, 0.0, 1.0)
                + 0.22 * np.clip(fn[dark_mask] @ fill_light, 0.0, 1.0)
                + 0.14 * np.clip(fn[dark_mask] @ rim_light, 0.0, 1.0),
                0.38,
                1.18,
            ).astype(np.float32)
            half_vec = key_light + cam_dir
            half_vec /= max(float(np.linalg.norm(half_vec)), 1e-9)
            spec = np.power(np.clip(fn[dark_mask] @ half_vec, 0.0, 1.0), 12.0).astype(np.float32)
            grazing = np.power(
                np.clip(1.0 - np.abs(fn[dark_mask] @ cam_dir), 0.0, 1.0), 2.0
            ).astype(np.float32)
            rim_tint = np.array([0.88, 0.94, 1.0], dtype=np.float32)
            lifted_dark_base = np.maximum(
                per_face_rgb[dark_mask], np.array([52.0, 56.0, 64.0], dtype=np.float32)
            )
            lit[dark_mask] = (
                dark_intensity[:, None] * lifted_dark_base
                + (22.0 * grazing + 26.0 * spec)[:, None] * rim_tint[None, :]
            )
        tri_rgb = np.clip(lit, 0, 255).astype(np.uint8)
    else:
        base_rgb = material_base_rgb(material)
        is_dark_material = _is_dark_material_rgb(base_rgb)
        if is_dark_material:
            # Lifted 3-point + grazing rim + soft carbon specular for dark filaments on #161A24
            intensity = (
                0.40
                + 0.48 * np.clip(fn @ key_light, 0.0, 1.0)
                + 0.22 * np.clip(fn @ fill_light, 0.0, 1.0)
                + 0.14 * np.clip(fn @ rim_light, 0.0, 1.0)
            )
            intensity = np.clip(intensity, 0.38, 1.18).astype(np.float32)
            half_vec = key_light + cam_dir
            half_vec /= max(float(np.linalg.norm(half_vec)), 1e-9)
            spec = np.power(np.clip(fn @ half_vec, 0.0, 1.0), 12.0).astype(np.float32)
            grazing = np.power(np.clip(1.0 - np.abs(fn @ cam_dir), 0.0, 1.0), 2.0).astype(
                np.float32
            )
            rim_tint = np.array([0.88, 0.94, 1.0], dtype=np.float32)
            lit = (
                intensity[:, None] * base_rgb[None, :]
                + (26.0 * grazing + 32.0 * spec)[:, None] * rim_tint[None, :]
            )
            tri_rgb = np.clip(lit, 0, 255).astype(np.uint8)
        else:
            intensity = (
                0.26
                + 0.52 * np.clip(fn @ key_light, 0.0, 1.0)
                + 0.18 * np.clip(fn @ fill_light, 0.0, 1.0)
                + 0.10 * np.clip(fn @ rim_light, 0.0, 1.0)
            )
            intensity = np.clip(intensity, 0.22, 1.05).astype(np.float32)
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
    tri_idx_buf = np.full((height, width), -1, dtype=np.int32)

    is_single = nondeg & (minx == maxx) & (miny == maxy)
    single_idx = np.flatnonzero(is_single)
    if len(single_idx) > 0:
        # Reverse before stable argsort so exact depth ties keep the earliest triangle index
        rev_idx = single_idx[::-1]
        sz = np.maximum(np.maximum(z0[rev_idx], z1[rev_idx]), z2[rev_idx]).astype(
            np.float32, copy=False
        )
        order = np.argsort(sz, kind="stable")
        s_ord = rev_idx[order]
        sx_i = minx[s_ord]
        sy_i = miny[s_ord]
        zbuf[sy_i, sx_i] = sz[order]
        tri_idx_buf[sy_i, sx_i] = s_ord.astype(np.int32)
        img_arr[sy_i, sx_i] = tri_rgb[s_ord]

    multi_idx = np.flatnonzero(nondeg & (~is_single))
    if len(multi_idx) > 0:
        xs_grid = np.arange(width, dtype=np.float32) + 0.5
        ys_grid = np.arange(height, dtype=np.float32) + 0.5
        inv_area_arr = (1.0 / area[multi_idx]).astype(np.float32)
        minx_m = minx[multi_idx].tolist()
        maxx_m = maxx[multi_idx].tolist()
        miny_m = miny[multi_idx].tolist()
        maxy_m = maxy[multi_idx].tolist()
        x0_m = x0[multi_idx].astype(np.float32).tolist()
        x1_m = x1[multi_idx].astype(np.float32).tolist()
        x2_m = x2[multi_idx].astype(np.float32).tolist()
        y0_m = y0[multi_idx].astype(np.float32).tolist()
        y1_m = y1[multi_idx].astype(np.float32).tolist()
        y2_m = y2[multi_idx].astype(np.float32).tolist()
        z0_m = z0[multi_idx].astype(np.float32).tolist()
        z1_m = z1[multi_idx].astype(np.float32).tolist()
        z2_m = z2[multi_idx].astype(np.float32).tolist()
        inv_m = inv_area_arr.tolist()
        idx_m = multi_idx.tolist()

        for k in range(len(idx_m)):
            ix0 = minx_m[k]
            ix1 = maxx_m[k]
            iy0 = miny_m[k]
            iy1 = maxy_m[k]
            gx = xs_grid[None, ix0 : ix1 + 1]
            gy = ys_grid[iy0 : iy1 + 1, None]
            inv_a = inv_m[k]
            w0 = ((x1_m[k] - gx) * (y2_m[k] - gy) - (x2_m[k] - gx) * (y1_m[k] - gy)) * inv_a
            w1 = ((x2_m[k] - gx) * (y0_m[k] - gy) - (x0_m[k] - gx) * (y2_m[k] - gy)) * inv_a
            w2 = 1.0 - w0 - w1
            mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(mask):
                continue
            zd = w0 * z0_m[k] + w1 * z1_m[k] + w2 * z2_m[k]
            sub_z = zbuf[iy0 : iy1 + 1, ix0 : ix1 + 1]
            hit = mask & (zd > sub_z)
            if np.any(hit):
                tri_id = idx_m[k]
                sub_z[hit] = zd[hit]
                tri_idx_buf[iy0 : iy1 + 1, ix0 : ix1 + 1][hit] = tri_id
                img_arr[iy0 : iy1 + 1, ix0 : ix1 + 1][hit] = tri_rgb[tri_id]

    # Silhouette / depth-discontinuity and normal-crease edge enhancement for CAD legibility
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
        if is_dark_material:
            # Also catch outer silhouette boundaries next to background on all four sides
            edge[:, 1:] |= (~valid_px[:, :-1]) & valid_px[:, 1:]
            edge[1:, :] |= (~valid_px[:-1, :]) & valid_px[1:, :]
        edge &= valid_px

        crease = np.zeros((height, width), dtype=bool)
        if color_mode == "material":
            # Detect dihedral creases (> ~28 deg) so embossed text & steps stay sharp
            both_h = valid_px[:, :-1] & valid_px[:, 1:]
            if np.any(both_h):
                n_left = fn[tri_idx_buf[:, :-1][both_h]]
                n_right = fn[tri_idx_buf[:, 1:][both_h]]
                diff_h = np.einsum("ij,ij->i", n_left, n_right) < 0.88
                if np.any(diff_h):
                    rows_h, cols_h = np.nonzero(both_h)
                    crease[rows_h[diff_h], cols_h[diff_h]] = True
            both_v = valid_px[:-1, :] & valid_px[1:, :]
            if np.any(both_v):
                n_top = fn[tri_idx_buf[:-1, :][both_v]]
                n_bot = fn[tri_idx_buf[1:, :][both_v]]
                diff_v = np.einsum("ij,ij->i", n_top, n_bot) < 0.88
                if np.any(diff_v):
                    rows_v, cols_v = np.nonzero(both_v)
                    crease[rows_v[diff_v], cols_v[diff_v]] = True

        if use_per_face_colors:
            px_luma = (
                0.2126 * img_arr[:, :, 0].astype(np.float32)
                + 0.7152 * img_arr[:, :, 1].astype(np.float32)
                + 0.0722 * img_arr[:, :, 2].astype(np.float32)
            )
            dark_px = px_luma < 110.0
            crease_only = crease & (~edge)
            if np.any(crease_only & dark_px):
                m = crease_only & dark_px
                img_arr[m] = np.clip(img_arr[m].astype(np.float32) * 1.30 + 22.0, 0, 255).astype(
                    np.uint8
                )
            if np.any(crease_only & (~dark_px)):
                m = crease_only & (~dark_px)
                img_arr[m] = (img_arr[m].astype(np.float32) * 0.80).astype(np.uint8)
            if np.any(edge & dark_px):
                m = edge & dark_px
                img_arr[m] = np.clip(img_arr[m].astype(np.float32) * 1.42 + 28.0, 0, 255).astype(
                    np.uint8
                )
            if np.any(edge & (~dark_px)):
                m = edge & (~dark_px)
                img_arr[m] = (img_arr[m].astype(np.float32) * 0.55).astype(np.uint8)
        elif is_dark_material:
            crease_only = crease & (~edge)
            if np.any(crease_only):
                boosted = img_arr[crease_only].astype(np.float32) * 1.30 + 22.0
                img_arr[crease_only] = np.clip(boosted, 0, 255).astype(np.uint8)
            if np.any(edge):
                rim_boost = img_arr[edge].astype(np.float32) * 1.42 + 28.0
                img_arr[edge] = np.clip(rim_boost, 0, 255).astype(np.uint8)
        else:
            crease_only = crease & (~edge)
            if np.any(crease_only):
                img_arr[crease_only] = (img_arr[crease_only].astype(np.float32) * 0.80).astype(
                    np.uint8
                )
            if np.any(edge):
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
    "extract_mesh_face_colors_rgb",
    "material_base_rgb",
    "rasterize_mesh_view",
]
