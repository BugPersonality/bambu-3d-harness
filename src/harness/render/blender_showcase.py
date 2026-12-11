"""Optional clean-room Blender 5.x Cycles + AgX showcase & exploded-view renderer.

Strictly **post-QA presentation-only** writing exclusively into
``<iter_dir>/renders/showcase/``. Never substitutes for the diagnostic Tier 3
Render Pack (``renders/sheet_*.png``).

When Blender is not installed on the host, :func:`render_blender_showcase` degrades
softly and returns ``BlenderShowcaseResult(ok=False, status="blender_unavailable", ...)``
without raising an exception.

Clean-room invariants verified by pure-Python unit tests:
1. CLI > manifest > default precedence via explicit ``None`` sentinels.
2. Unified ``explode.enabled`` boolean controlling all explosion behavior.
3. Single ``Path.resolve()`` pass for output/config/mesh paths with showcase containment.
4. Structured JSON part specifications (no fragile delimiter-parsed CLI strings).
5. Coaxial AABB-clearance auto-explode (:func:`compute_auto_explode_offsets`) separating
   stacked coaxial assemblies (e.g. bolt + washer + lid) with zero collisions.
6. Explicit 4x4 TRS transform matrix composition (:func:`compose_transform_matrix`).
7. Dual-axis (horizontal AND vertical FOV) camera framing (:func:`compute_camera_framing`)
   guaranteeing zero clipping for both landscape (1920x1080) and portrait (1080x1920) frames.
8. Scene-linear Shadow Catcher compositing before AgX tonemapping (linearized backdrop RGB).
9. ``preserve_coords=True`` default — parts are never silently recentered or re-grounded.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final, Literal

import numpy as np
from pydantic import Field, field_validator

from harness.config import resolve_repo_root
from harness.contracts import HarnessModel, Vec3
from harness.io_atomic import atomic_write_text

BLENDER_BIN_ENV: Final[str] = "HARNESS_BLENDER_BIN"
MACOS_BLENDER_APP_BIN: Final[Path] = Path("/Applications/Blender.app/Contents/MacOS/Blender")
SHOWCASE_SUBDIR_REL: Final[Path] = Path("renders") / "showcase"
SHOWCASE_CONFIG_FILENAME: Final[str] = "showcase_config.json"
DEFAULT_RENDER_FILENAME: Final[str] = "showcase.png"
DEFAULT_BLENDER_TIMEOUT_S: Final[float] = 300.0

MaterialPreset = Literal[
    "pla_satin",
    "petg_cf_matte",
    "metal_brushed",
    "rubber_dark",
    "glass_clear",
]
RenderDevice = Literal["AUTO", "CPU", "METAL", "CUDA", "OPTIX"]
ShowcaseStatus = Literal["rendered", "blender_unavailable", "render_failed"]


def srgb_channel_to_linear(channel: float) -> float:
    """Convert a single IEC 61966-2-1 sRGB channel in ``[0, 1]`` to scene-linear."""
    c = max(0.0, min(1.0, float(channel)))
    if c <= 0.04045:
        return c / 12.92
    return float(((c + 0.055) / 1.055) ** 2.4)


def srgb_hex_to_linear_rgb(hex_color: str) -> Vec3:
    """Convert ``#RRGGBB`` (or ``#RRGGBBAA``) sRGB hex string to scene-linear RGB tuple."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) not in (6, 8) or not all(ch in "0123456789abcdefABCDEF" for ch in cleaned):
        raise ValueError(f"Invalid hex color {hex_color!r}; expected #RRGGBB")
    r = int(cleaned[0:2], 16) / 255.0
    g = int(cleaned[2:4], 16) / 255.0
    b = int(cleaned[4:6], 16) / 255.0
    return (
        round(srgb_channel_to_linear(r), 6),
        round(srgb_channel_to_linear(g), 6),
        round(srgb_channel_to_linear(b), 6),
    )


class ExplodeConfig(HarnessModel):
    """Unified explosion configuration with a single authoritative ``enabled`` switch."""

    enabled: bool = False
    mode: Literal["auto", "manual"] = "auto"
    axis: Vec3 = (0.0, 0.0, 1.0)
    gap_mm: float = Field(default=15.0, ge=0.0)
    min_clearance_mm: float = Field(default=5.0, ge=0.0)
    anchor_part: str | None = None

    @field_validator("axis")
    @classmethod
    def _validate_axis(cls, value: Vec3) -> Vec3:
        norm = math.sqrt(value[0] ** 2 + value[1] ** 2 + value[2] ** 2)
        if norm <= 1e-9:
            raise ValueError("ExplodeConfig.axis must be a non-zero 3D vector")
        return (value[0] / norm, value[1] / norm, value[2] / norm)


class ShowcasePartSpec(HarnessModel):
    """Structured JSON part specification for showcase rendering."""

    name: str = Field(min_length=1)
    mesh_path: str = Field(min_length=1)
    color_hex: str = Field(default="#D9DEE6", pattern=r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$")
    material_preset: MaterialPreset = "pla_satin"
    bbox_min_mm: Vec3 | None = None
    bbox_max_mm: Vec3 | None = None
    translation_mm: Vec3 = (0.0, 0.0, 0.0)
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)
    explode_vector_mm: Vec3 | None = None
    explode_order: int | None = None
    preserve_coords: bool = True

    @field_validator("scale")
    @classmethod
    def _validate_scale(cls, value: Vec3) -> Vec3:
        if any(abs(s) <= 1e-9 for s in value):
            raise ValueError(f"ShowcasePartSpec.scale components must be non-zero, got {value}")
        return value


class ShowcaseManifest(HarnessModel):
    """Optional project/iteration showcase manifest (all fields optional for clean layering)."""

    parts: list[ShowcasePartSpec] = Field(default_factory=list)
    width: int | None = Field(default=None, ge=64, le=8192)
    height: int | None = Field(default=None, ge=64, le=8192)
    samples: int | None = Field(default=None, ge=1, le=4096)
    camera_azimuth_deg: float | None = None
    camera_elevation_deg: float | None = Field(default=None, ge=-85.0, le=85.0)
    focal_length_mm: float | None = Field(default=None, gt=5.0, le=500.0)
    sensor_width_mm: float | None = Field(default=None, gt=1.0, le=200.0)
    framing_margin: float | None = Field(default=None, ge=1.01, le=3.0)
    background_hex: str | None = Field(
        default=None, pattern=r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$"
    )
    preserve_coords: bool | None = None
    explode: ExplodeConfig | None = None
    output_filename: str | None = None
    device: RenderDevice | None = None


class ShowcaseCliOverrides(HarnessModel):
    """CLI override layer using explicit ``None`` sentinels so omitted flags never mask manifest."""

    width: int | None = Field(default=None, ge=64, le=8192)
    height: int | None = Field(default=None, ge=64, le=8192)
    samples: int | None = Field(default=None, ge=1, le=4096)
    camera_azimuth_deg: float | None = None
    camera_elevation_deg: float | None = Field(default=None, ge=-85.0, le=85.0)
    focal_length_mm: float | None = Field(default=None, gt=5.0, le=500.0)
    sensor_width_mm: float | None = Field(default=None, gt=1.0, le=200.0)
    framing_margin: float | None = Field(default=None, ge=1.01, le=3.0)
    background_hex: str | None = Field(
        default=None, pattern=r"^#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?$"
    )
    preserve_coords: bool | None = None
    explode_enabled: bool | None = None
    explode_mode: Literal["auto", "manual"] | None = None
    explode_axis: Vec3 | None = None
    explode_gap_mm: float | None = Field(default=None, ge=0.0)
    explode_min_clearance_mm: float | None = Field(default=None, ge=0.0)
    explode_anchor_part: str | None = None
    output_filename: str | None = None
    device: RenderDevice | None = None


class CameraFraming(HarnessModel):
    """Pure-Python dual-axis perspective camera placement guaranteeing zero clipping."""

    location_mm: Vec3
    target_mm: Vec3
    up_vector: Vec3 = (0.0, 0.0, 1.0)
    distance_mm: float = Field(gt=0.0)
    width_px: int = Field(ge=64)
    height_px: int = Field(ge=64)
    focal_length_mm: float = Field(gt=0.0)
    sensor_width_mm: float = Field(gt=0.0)
    sensor_fit: Literal["HORIZONTAL", "VERTICAL"]
    hfov_deg: float = Field(gt=0.0, lt=180.0)
    vfov_deg: float = Field(gt=0.0, lt=180.0)
    clip_start_mm: float = Field(gt=0.0)
    clip_end_mm: float = Field(gt=0.0)


class ResolvedShowcasePart(HarnessModel):
    """Fully resolved part record written into ``showcase_config.json`` for the Blender worker."""

    name: str
    mesh_path: str
    color_hex: str
    color_linear_rgb: Vec3
    material_preset: MaterialPreset
    translation_mm: Vec3
    rotation_deg: Vec3
    scale: Vec3
    explode_offset_mm: Vec3
    matrix_4x4_mm: list[list[float]]
    world_bbox_min_mm: Vec3
    world_bbox_max_mm: Vec3
    preserve_coords: bool = True


class ResolvedShowcaseConfig(HarnessModel):
    """Single resolved JSON configuration passed to ``scripts/blender_showcase_worker.py``."""

    schema_version: int = 1
    output_dir: str
    output_image_path: str
    width: int = Field(ge=64, le=8192)
    height: int = Field(ge=64, le=8192)
    samples: int = Field(ge=1, le=4096)
    device: RenderDevice = "AUTO"
    background_hex: str
    background_linear_rgb: Vec3
    preserve_coords: bool = True
    shadow_catcher_z_mm: float
    shadow_catcher_linear_compositing: bool = True
    view_transform: str = "AgX"
    explode: ExplodeConfig
    camera: CameraFraming
    scene_bbox_min_mm: Vec3
    scene_bbox_max_mm: Vec3
    parts: list[ResolvedShowcasePart]


class BlenderShowcaseResult(HarnessModel):
    """Structured outcome returned by :func:`render_blender_showcase`."""

    ok: bool
    status: ShowcaseStatus
    blender_path: str | None = None
    output_dir: str
    config_path: str
    rendered_images: list[str] = Field(default_factory=list)
    scene_path: str | None = None
    message: str = ""
    returncode: int | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""


class PartBounds(HarnessModel):
    """Minimal geometry descriptor for pure-Python coaxial auto-explode calculations."""

    name: str = Field(min_length=1)
    bbox_min_mm: Vec3
    bbox_max_mm: Vec3
    explode_order: int | None = None
    manual_offset_mm: Vec3 | None = None


def _pick[T](cli_val: T | None, manifest_val: T | None, default_val: T) -> T:
    """Resolve CLI > manifest > default precedence strictly using ``None`` sentinels."""
    if cli_val is not None:
        return cli_val
    if manifest_val is not None:
        return manifest_val
    return default_val


def compose_transform_matrix_np(
    translation_mm: Vec3 = (0.0, 0.0, 0.0),
    rotation_deg: Vec3 = (0.0, 0.0, 0.0),
    scale: Vec3 = (1.0, 1.0, 1.0),
    *,
    extra_translation_mm: Vec3 = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Compose an exact 4x4 homogeneous TRS matrix ``T_total @ R_z @ R_y @ R_x @ S``.

    ``extra_translation_mm`` (e.g., an explode offset) is added in world space after
    rotation and scaling so exploded parts translate strictly along the world explode axis.
    """
    rx, ry, rz = (math.radians(float(a)) for a in rotation_deg)
    cx, sx_r = math.cos(rx), math.sin(rx)
    cy, sy_r = math.cos(ry), math.sin(ry)
    cz, sz_r = math.cos(rz), math.sin(rz)

    rot_x = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, cx, -sx_r, 0.0],
            [0.0, sx_r, cx, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rot_y = np.array(
        [
            [cy, 0.0, sy_r, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-sy_r, 0.0, cy, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rot_z = np.array(
        [
            [cz, -sz_r, 0.0, 0.0],
            [sz_r, cz, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scale_m = np.diag([float(scale[0]), float(scale[1]), float(scale[2]), 1.0]).astype(np.float64)

    tx = float(translation_mm[0]) + float(extra_translation_mm[0])
    ty = float(translation_mm[1]) + float(extra_translation_mm[1])
    tz = float(translation_mm[2]) + float(extra_translation_mm[2])
    trans_m = np.eye(4, dtype=np.float64)
    trans_m[0, 3] = tx
    trans_m[1, 3] = ty
    trans_m[2, 3] = tz

    return trans_m @ rot_z @ rot_y @ rot_x @ scale_m


def compose_transform_matrix(
    translation_mm: Vec3 = (0.0, 0.0, 0.0),
    rotation_deg: Vec3 = (0.0, 0.0, 0.0),
    scale: Vec3 = (1.0, 1.0, 1.0),
    *,
    extra_translation_mm: Vec3 = (0.0, 0.0, 0.0),
) -> list[list[float]]:
    """Compose a JSON-serializable 4x4 homogeneous TRS matrix."""
    mat = compose_transform_matrix_np(
        translation_mm=translation_mm,
        rotation_deg=rotation_deg,
        scale=scale,
        extra_translation_mm=extra_translation_mm,
    )
    return [[round(float(val), 8) for val in row] for row in mat.tolist()]


def transform_aabb(
    bbox_min_mm: Vec3,
    bbox_max_mm: Vec3,
    matrix_4x4: np.ndarray | Sequence[Sequence[float]],
) -> tuple[Vec3, Vec3]:
    """Transform all 8 corners of an AABB by ``matrix_4x4`` and return the tight world AABB."""
    mat = np.asarray(matrix_4x4, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform matrix, got shape {mat.shape}")
    xs = (float(bbox_min_mm[0]), float(bbox_max_mm[0]))
    ys = (float(bbox_min_mm[1]), float(bbox_max_mm[1]))
    zs = (float(bbox_min_mm[2]), float(bbox_max_mm[2]))
    corners = np.array(
        [[x, y, z, 1.0] for x in xs for y in ys for z in zs],
        dtype=np.float64,
    )
    world = (mat @ corners.T).T[:, :3]
    wmin = world.min(axis=0)
    wmax = world.max(axis=0)
    return (
        (float(wmin[0]), float(wmin[1]), float(wmin[2])),
        (float(wmax[0]), float(wmax[1]), float(wmax[2])),
    )


def _orthonormal_basis_from_axis(axis: Vec3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build right-handed orthonormal basis ``(u, v1, v2)`` with ``u`` along ``axis``."""
    u = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(u))
    if norm <= 1e-9:
        raise ValueError("Explode axis must be non-zero")
    u = u / norm
    helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(u, helper))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    v1 = np.cross(u, helper)
    v1 /= float(np.linalg.norm(v1))
    v2 = np.cross(u, v1)
    v2 /= float(np.linalg.norm(v2))
    return u, v1, v2


def _project_aabb_to_axis(
    bmin: Vec3, bmax: Vec3, direction: np.ndarray
) -> tuple[float, float]:
    """Project an AABB onto unit vector ``direction``, returning ``(min_proj, max_proj)``."""
    xs = (float(bmin[0]), float(bmax[0]))
    ys = (float(bmin[1]), float(bmax[1]))
    zs = (float(bmin[2]), float(bmax[2]))
    projs = [
        x * float(direction[0]) + y * float(direction[1]) + z * float(direction[2])
        for x in xs
        for y in ys
        for z in zs
    ]
    return min(projs), max(projs)


def _intervals_overlap(a_min: float, a_max: float, b_min: float, b_max: float, tol: float) -> bool:
    """Return True if 1D intervals ``[a_min, a_max]`` and ``[b_min, b_max]`` overlap within tol."""
    return (a_max > b_min - tol) and (b_max > a_min - tol)


def compute_aabb_min_separation_mm(
    a_min: Vec3, a_max: Vec3, b_min: Vec3, b_max: Vec3
) -> float:
    """Return signed 3D AABB separation in mm (positive = air gap, negative = penetration)."""
    gaps = [
        max(b_min[i] - a_max[i], a_min[i] - b_max[i])
        for i in range(3)
    ]
    return float(max(gaps))


def compute_auto_explode_offsets(
    parts: Sequence[PartBounds],
    explode: ExplodeConfig,
) -> dict[str, Vec3]:
    """Compute collision-free coaxial AABB-clearance explode offsets in mm.

    Avoids radial centroid collapse on stacked coaxial assemblies (such as bolt + washer + lid
    sharing identical XY centers and overlapping Z shanks) by projecting every part's AABB onto
    an orthonormal basis aligned with ``explode.axis`` and monotonically sweeping layers away
    from the anchor part so every transversely overlapping pair maintains at least
    ``max(explode.gap_mm, explode.min_clearance_mm)`` clear separation.
    """
    if not parts:
        return {}
    if not explode.enabled:
        return {p.name: (0.0, 0.0, 0.0) for p in parts}
    if explode.mode == "manual":
        return {
            p.name: (p.manual_offset_mm if p.manual_offset_mm is not None else (0.0, 0.0, 0.0))
            for p in parts
        }

    u, v1, v2 = _orthonormal_basis_from_axis(explode.axis)
    required_gap = max(float(explode.gap_mm), float(explode.min_clearance_mm))
    transverse_tol = 1e-3

    # Precompute projections along primary axis u and transverse axes (v1, v2)
    proj_u: dict[str, tuple[float, float]] = {}
    proj_v1: dict[str, tuple[float, float]] = {}
    proj_v2: dict[str, tuple[float, float]] = {}
    volumes: dict[str, float] = {}
    part_by_name: dict[str, PartBounds] = {}

    for p in parts:
        part_by_name[p.name] = p
        proj_u[p.name] = _project_aabb_to_axis(p.bbox_min_mm, p.bbox_max_mm, u)
        proj_v1[p.name] = _project_aabb_to_axis(p.bbox_min_mm, p.bbox_max_mm, v1)
        proj_v2[p.name] = _project_aabb_to_axis(p.bbox_min_mm, p.bbox_max_mm, v2)
        dx = max(0.0, float(p.bbox_max_mm[0] - p.bbox_min_mm[0]))
        dy = max(0.0, float(p.bbox_max_mm[1] - p.bbox_min_mm[1]))
        dz = max(0.0, float(p.bbox_max_mm[2] - p.bbox_min_mm[2]))
        volumes[p.name] = dx * dy * dz

    def _sort_key(idx_part: tuple[int, PartBounds]) -> tuple[int, float, float, float, int]:
        idx, p = idx_part
        umin, umax = proj_u[p.name]
        umid = 0.5 * (umin + umax)
        has_order = 0 if p.explode_order is not None else 1
        order_val = float(p.explode_order) if p.explode_order is not None else umid
        return (has_order, order_val, umid, umax, idx)

    ordered = [p for _, p in sorted(enumerate(parts), key=_sort_key)]

    # Select anchor part: explicit anchor_part, else largest-volume part (ties -> lowest u_min)
    if explode.anchor_part and explode.anchor_part in part_by_name:
        anchor_name = explode.anchor_part
    else:
        anchor_name = max(
            ordered,
            key=lambda p: (round(volumes[p.name], 6), -proj_u[p.name][0]),
        ).name
    anchor_idx = next(i for i, p in enumerate(ordered) if p.name == anchor_name)

    # Track placed intervals along u and transverse projections for collision-free placement
    placed_u: dict[str, tuple[float, float]] = {}
    offsets: dict[str, Vec3] = {}

    def _transversely_overlaps(name_a: str, name_b: str) -> bool:
        return _intervals_overlap(
            proj_v1[name_a][0], proj_v1[name_a][1],
            proj_v1[name_b][0], proj_v1[name_b][1],
            transverse_tol,
        ) and _intervals_overlap(
            proj_v2[name_a][0], proj_v2[name_a][1],
            proj_v2[name_b][0], proj_v2[name_b][1],
            transverse_tol,
        )

    # 1. Anchor stays stationary unless a manual override was explicitly supplied on it
    anchor_part = ordered[anchor_idx]
    anchor_off = anchor_part.manual_offset_mm or (0.0, 0.0, 0.0)
    anchor_shift_u = float(np.dot(np.asarray(anchor_off, dtype=np.float64), u))
    placed_u[anchor_name] = (
        proj_u[anchor_name][0] + anchor_shift_u,
        proj_u[anchor_name][1] + anchor_shift_u,
    )
    offsets[anchor_name] = anchor_off

    # 2. Sweep upward (+u) for parts ordered above the anchor
    for p in ordered[anchor_idx + 1 :]:
        if p.manual_offset_mm is not None:
            off_vec = np.asarray(p.manual_offset_mm, dtype=np.float64)
            shift_u = float(np.dot(off_vec, u))
            placed_u[p.name] = (proj_u[p.name][0] + shift_u, proj_u[p.name][1] + shift_u)
            offsets[p.name] = p.manual_offset_mm
            continue

        umin, umax = proj_u[p.name]
        overlapping_maxes = [
            placed_u[other_name][1]
            for other_name in placed_u
            if _transversely_overlaps(p.name, other_name)
        ]
        if overlapping_maxes:
            target_min = max(overlapping_maxes) + required_gap
            shift_u = max(0.0, target_min - umin)
        else:
            shift_u = 0.0
        placed_u[p.name] = (umin + shift_u, umax + shift_u)
        offsets[p.name] = (
            round(float(u[0] * shift_u), 6),
            round(float(u[1] * shift_u), 6),
            round(float(u[2] * shift_u), 6),
        )

    # 3. Sweep downward (-u) for parts ordered below the anchor
    for p in reversed(ordered[:anchor_idx]):
        if p.manual_offset_mm is not None:
            off_vec = np.asarray(p.manual_offset_mm, dtype=np.float64)
            shift_u = float(np.dot(off_vec, u))
            placed_u[p.name] = (proj_u[p.name][0] + shift_u, proj_u[p.name][1] + shift_u)
            offsets[p.name] = p.manual_offset_mm
            continue

        umin, umax = proj_u[p.name]
        overlapping_mins = [
            placed_u[other_name][0]
            for other_name in placed_u
            if _transversely_overlaps(p.name, other_name)
        ]
        if overlapping_mins:
            target_max = min(overlapping_mins) - required_gap
            shift_u = min(0.0, target_max - umax)
        else:
            shift_u = 0.0
        placed_u[p.name] = (umin + shift_u, umax + shift_u)
        offsets[p.name] = (
            round(float(u[0] * shift_u), 6),
            round(float(u[1] * shift_u), 6),
            round(float(u[2] * shift_u), 6),
        )

    return offsets


def compute_camera_framing(
    bbox_min_mm: Vec3,
    bbox_max_mm: Vec3,
    *,
    width_px: int = 1920,
    height_px: int = 1080,
    focal_length_mm: float = 50.0,
    sensor_width_mm: float = 36.0,
    azimuth_deg: float = 38.0,
    elevation_deg: float = 24.0,
    margin: float = 1.18,
) -> CameraFraming:
    """Compute perspective camera placement fitting ALL 8 AABB corners on BOTH X and Y axes.

    Uses exact Blender ``AUTO`` sensor-fit geometry (``HORIZONTAL`` when ``width >= height``,
    ``VERTICAL`` when ``height > width``) so tall assemblies in portrait ``1080x1920`` and
    wide assemblies in landscape ``1920x1080`` are guaranteed zero frustum clipping.
    """
    if width_px < 64 or height_px < 64:
        raise ValueError(f"Resolution must be >= 64x64, got {width_px}x{height_px}")
    if focal_length_mm <= 0.0 or sensor_width_mm <= 0.0:
        raise ValueError("focal_length_mm and sensor_width_mm must be positive")
    if margin < 1.01:
        raise ValueError(f"margin must be >= 1.01, got {margin}")

    aspect = float(width_px) / float(height_px)
    if aspect >= 1.0:
        sensor_fit: Literal["HORIZONTAL", "VERTICAL"] = "HORIZONTAL"
        sensor_w = float(sensor_width_mm)
        sensor_h = sensor_w / aspect
    else:
        sensor_fit = "VERTICAL"
        sensor_h = float(sensor_width_mm)
        sensor_w = sensor_h * aspect

    half_fov_x = math.atan(sensor_w / (2.0 * float(focal_length_mm)))
    half_fov_y = math.atan(sensor_h / (2.0 * float(focal_length_mm)))
    tan_x = math.tan(half_fov_x)
    tan_y = math.tan(half_fov_y)

    bmin = np.asarray(bbox_min_mm, dtype=np.float64)
    bmax = np.asarray(bbox_max_mm, dtype=np.float64)
    target = 0.5 * (bmin + bmax)

    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    # Direction from target toward camera
    view_dir = np.array(
        [
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        ],
        dtype=np.float64,
    )
    view_dir /= float(np.linalg.norm(view_dir))

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(view_dir, world_up))) > 0.99:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    cam_right = np.cross(world_up, view_dir)
    cam_right /= float(np.linalg.norm(cam_right))
    cam_up = np.cross(view_dir, cam_right)
    cam_up /= float(np.linalg.norm(cam_up))

    # Project all 8 AABB corners into camera frame relative to target
    xs = (float(bmin[0]), float(bmax[0]))
    ys = (float(bmin[1]), float(bmax[1]))
    zs = (float(bmin[2]), float(bmax[2]))
    corners = [np.array([x, y, z], dtype=np.float64) - target for x in xs for y in ys for z in zs]

    min_distance = 10.0
    max_depth_back = 1.0
    for c in corners:
        rx = float(np.dot(c, cam_right))
        ry = float(np.dot(c, cam_up))
        rz = float(np.dot(c, view_dir))  # positive toward camera
        req_x = rz + (abs(rx) * margin) / tan_x
        req_y = rz + (abs(ry) * margin) / tan_y
        min_distance = max(min_distance, req_x, req_y, rz + 10.0)
        max_depth_back = max(max_depth_back, -rz)

    cam_loc = target + view_dir * min_distance
    clip_start = max(0.1, min(10.0, min_distance * 0.01))
    clip_end = max(1000.0, (min_distance + max_depth_back) * 4.0)

    return CameraFraming(
        location_mm=(
            round(float(cam_loc[0]), 6),
            round(float(cam_loc[1]), 6),
            round(float(cam_loc[2]), 6),
        ),
        target_mm=(
            round(float(target[0]), 6),
            round(float(target[1]), 6),
            round(float(target[2]), 6),
        ),
        up_vector=(
            round(float(cam_up[0]), 6),
            round(float(cam_up[1]), 6),
            round(float(cam_up[2]), 6),
        ),
        distance_mm=round(float(min_distance), 6),
        width_px=int(width_px),
        height_px=int(height_px),
        focal_length_mm=float(focal_length_mm),
        sensor_width_mm=float(sensor_width_mm),
        sensor_fit=sensor_fit,
        hfov_deg=round(math.degrees(2.0 * half_fov_x), 6),
        vfov_deg=round(math.degrees(2.0 * half_fov_y), 6),
        clip_start_mm=round(float(clip_start), 4),
        clip_end_mm=round(float(clip_end), 4),
    )


def project_point_to_ndc(point_mm: Vec3, framing: CameraFraming) -> tuple[float, float]:
    """Project a 3D world point (mm) to normalized device coordinates ``(ndc_x, ndc_y)``.

    Points inside the camera frustum satisfy ``-1.0 <= ndc_x <= 1.0`` and ``-1.0 <= ndc_y <= 1.0``.
    """
    cam_pos = np.asarray(framing.location_mm, dtype=np.float64)
    target = np.asarray(framing.target_mm, dtype=np.float64)
    cam_up_hint = np.asarray(framing.up_vector, dtype=np.float64)

    forward = target - cam_pos
    forward /= float(np.linalg.norm(forward))
    right = np.cross(forward, cam_up_hint)
    right /= float(np.linalg.norm(right))
    up = np.cross(right, forward)
    up /= float(np.linalg.norm(up))

    rel = np.asarray(point_mm, dtype=np.float64) - cam_pos
    depth = float(np.dot(rel, forward))
    if depth <= 1e-9:
        raise ValueError("Point is behind or on camera plane")
    x_cam = float(np.dot(rel, right))
    y_cam = float(np.dot(rel, up))

    tan_half_x = math.tan(math.radians(framing.hfov_deg) * 0.5)
    tan_half_y = math.tan(math.radians(framing.vfov_deg) * 0.5)
    ndc_x = x_cam / (depth * tan_half_x)
    ndc_y = y_cam / (depth * tan_half_y)
    return (ndc_x, ndc_y)


def detect_blender_executable(blender_bin: Path | str | None = None) -> Path | None:
    """Detect an executable Blender binary without raising when Blender is absent."""
    candidates: list[Path] = []
    if blender_bin is not None and str(blender_bin).strip():
        candidates.append(Path(blender_bin).expanduser())
    env_bin = os.environ.get(BLENDER_BIN_ENV, "").strip()
    if env_bin:
        candidates.append(Path(env_bin).expanduser())
    candidates.append(MACOS_BLENDER_APP_BIN)
    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return resolved
    return None


def _probe_mesh_bounds_mm(mesh_path: Path) -> tuple[Vec3, Vec3]:
    """Read a mesh file's AABB in CAD millimeters using ``trimesh`` (fallback unit cube)."""
    import trimesh

    loaded = trimesh.load(str(mesh_path), force="mesh")
    bounds = loaded.bounds
    if bounds is None or len(bounds) != 2:
        raise ValueError(f"Unable to extract bounding box from mesh: {mesh_path}")
    bmin = np.asarray(bounds[0], dtype=np.float64)
    bmax = np.asarray(bounds[1], dtype=np.float64)
    # glTF/GLB assets follow harness Y-up meters -> convert back to CAD Z-up mm
    if mesh_path.suffix.lower() in {".glb", ".gltf"}:
        cad_min = np.array(
            [bmin[0] * 1000.0, -bmax[2] * 1000.0, bmin[1] * 1000.0], dtype=np.float64
        )
        cad_max = np.array(
            [bmax[0] * 1000.0, -bmin[2] * 1000.0, bmax[1] * 1000.0], dtype=np.float64
        )
        return (
            (float(cad_min[0]), float(cad_min[1]), float(cad_min[2])),
            (float(cad_max[0]), float(cad_max[1]), float(cad_max[2])),
        )
    return (
        (float(bmin[0]), float(bmin[1]), float(bmin[2])),
        (float(bmax[0]), float(bmax[1]), float(bmax[2])),
    )


def resolve_showcase_output_dir(
    *,
    iter_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> Path:
    """Resolve the showcase output directory ONCE and enforce ``renders/showcase/`` containment."""
    if iter_dir is not None:
        showcase_root = (Path(iter_dir).expanduser() / SHOWCASE_SUBDIR_REL).resolve()
        if output_dir is None:
            return showcase_root
        candidate = Path(output_dir).expanduser().resolve()
        if candidate != showcase_root and showcase_root not in candidate.parents:
            raise ValueError(
                f"Showcase output_dir ({candidate}) must remain strictly inside "
                f"{showcase_root} to avoid overwriting Render Pack artifacts"
            )
        return candidate
    if output_dir is None:
        raise ValueError("Either iter_dir or output_dir must be provided")
    return Path(output_dir).expanduser().resolve()


def load_showcase_manifest(manifest_path: Path | str) -> ShowcaseManifest:
    """Load a showcase manifest with mesh paths relative to its directory."""
    resolved = Path(manifest_path).expanduser().resolve()
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    manifest = ShowcaseManifest.model_validate(raw)
    for part in manifest.parts:
        part.mesh_path = str((resolved.parent / Path(part.mesh_path).expanduser()).resolve())
    return manifest


def resolve_showcase_config(
    *,
    parts: Sequence[ShowcasePartSpec] | None = None,
    manifest: ShowcaseManifest | None = None,
    cli_overrides: ShowcaseCliOverrides | None = None,
    iter_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> ResolvedShowcaseConfig:
    """Resolve manifest + CLI overrides + geometry into one authoritative JSON config."""
    m = manifest or ShowcaseManifest()
    cli = cli_overrides or ShowcaseCliOverrides()

    resolved_out_dir = resolve_showcase_output_dir(iter_dir=iter_dir, output_dir=output_dir)
    raw_parts = list(parts) if parts is not None else list(m.parts)
    if not raw_parts:
        raise ValueError("At least one ShowcasePartSpec is required for showcase rendering")

    width = _pick(cli.width, m.width, 1920)
    height = _pick(cli.height, m.height, 1080)
    samples = _pick(cli.samples, m.samples, 64)
    azimuth = _pick(cli.camera_azimuth_deg, m.camera_azimuth_deg, 38.0)
    elevation = _pick(cli.camera_elevation_deg, m.camera_elevation_deg, 24.0)
    focal_length = _pick(cli.focal_length_mm, m.focal_length_mm, 50.0)
    sensor_width = _pick(cli.sensor_width_mm, m.sensor_width_mm, 36.0)
    margin = _pick(cli.framing_margin, m.framing_margin, 1.18)
    bg_hex = _pick(cli.background_hex, m.background_hex, "#F3F4F6")
    preserve_coords = _pick(cli.preserve_coords, m.preserve_coords, True)
    device = _pick(cli.device, m.device, "AUTO")
    raw_filename = _pick(cli.output_filename, m.output_filename, DEFAULT_RENDER_FILENAME)
    safe_filename = Path(raw_filename).name
    if not safe_filename.lower().endswith(".png"):
        safe_filename = f"{safe_filename}.png"
    output_image_path = resolved_out_dir / safe_filename
    if output_image_path.is_symlink():
        raise ValueError("Showcase output image must not be a symbolic link")

    # Resolve unified ExplodeConfig with CLI > manifest > default precedence
    m_exp = m.explode
    explode_cfg = ExplodeConfig(
        enabled=_pick(cli.explode_enabled, m_exp.enabled if m_exp else None, False),
        mode=_pick(cli.explode_mode, m_exp.mode if m_exp else None, "auto"),
        axis=_pick(cli.explode_axis, m_exp.axis if m_exp else None, (0.0, 0.0, 1.0)),
        gap_mm=_pick(cli.explode_gap_mm, m_exp.gap_mm if m_exp else None, 15.0),
        min_clearance_mm=_pick(
            cli.explode_min_clearance_mm, m_exp.min_clearance_mm if m_exp else None, 5.0
        ),
        anchor_part=_pick(
            cli.explode_anchor_part, m_exp.anchor_part if m_exp else None, None
        ),
    )

    # Compute base (pre-explode) world AABB for each part
    base_bounds: list[PartBounds] = []
    base_mesh_bounds: dict[str, tuple[Vec3, Vec3]] = {}
    resolved_mesh_paths: dict[str, str] = {}
    seen_names: set[str] = set()

    for spec in raw_parts:
        if spec.name in seen_names:
            raise ValueError(f"Duplicate ShowcasePartSpec name: {spec.name!r}")
        seen_names.add(spec.name)
        mpath = Path(spec.mesh_path).expanduser().resolve()
        resolved_mesh_paths[spec.name] = str(mpath)

        if spec.bbox_min_mm is not None and spec.bbox_max_mm is not None:
            local_min, local_max = spec.bbox_min_mm, spec.bbox_max_mm
        elif mpath.is_file():
            local_min, local_max = _probe_mesh_bounds_mm(mpath)
        else:
            raise ValueError(
                f"Part {spec.name!r} has no explicit bbox_min_mm/bbox_max_mm and mesh file does "
                f"not exist: {mpath}"
            )
        base_mesh_bounds[spec.name] = (local_min, local_max)

        base_mat = compose_transform_matrix_np(
            translation_mm=spec.translation_mm,
            rotation_deg=spec.rotation_deg,
            scale=spec.scale,
        )
        world_min, world_max = transform_aabb(local_min, local_max, base_mat)
        base_bounds.append(
            PartBounds(
                name=spec.name,
                bbox_min_mm=world_min,
                bbox_max_mm=world_max,
                explode_order=spec.explode_order,
                manual_offset_mm=spec.explode_vector_mm,
            )
        )

    explode_offsets = compute_auto_explode_offsets(base_bounds, explode_cfg)

    resolved_parts: list[ResolvedShowcasePart] = []
    scene_min = np.array([float("inf"), float("inf"), float("inf")], dtype=np.float64)
    scene_max = np.array([float("-inf"), float("-inf"), float("-inf")], dtype=np.float64)

    for spec in raw_parts:
        off = explode_offsets.get(spec.name, (0.0, 0.0, 0.0))
        local_min, local_max = base_mesh_bounds[spec.name]
        mat_np = compose_transform_matrix_np(
            translation_mm=spec.translation_mm,
            rotation_deg=spec.rotation_deg,
            scale=spec.scale,
            extra_translation_mm=off,
        )
        wmin, wmax = transform_aabb(local_min, local_max, mat_np)
        scene_min = np.minimum(scene_min, np.asarray(wmin, dtype=np.float64))
        scene_max = np.maximum(scene_max, np.asarray(wmax, dtype=np.float64))

        part_preserve = spec.preserve_coords and preserve_coords
        resolved_parts.append(
            ResolvedShowcasePart(
                name=spec.name,
                mesh_path=resolved_mesh_paths[spec.name],
                color_hex=spec.color_hex,
                color_linear_rgb=srgb_hex_to_linear_rgb(spec.color_hex),
                material_preset=spec.material_preset,
                translation_mm=spec.translation_mm,
                rotation_deg=spec.rotation_deg,
                scale=spec.scale,
                explode_offset_mm=off,
                matrix_4x4_mm=[[round(float(v), 8) for v in row] for row in mat_np.tolist()],
                world_bbox_min_mm=wmin,
                world_bbox_max_mm=wmax,
                preserve_coords=part_preserve,
            )
        )

    scene_min_t: Vec3 = (float(scene_min[0]), float(scene_min[1]), float(scene_min[2]))
    scene_max_t: Vec3 = (float(scene_max[0]), float(scene_max[1]), float(scene_max[2]))

    camera = compute_camera_framing(
        scene_min_t,
        scene_max_t,
        width_px=width,
        height_px=height,
        focal_length_mm=focal_length,
        sensor_width_mm=sensor_width,
        azimuth_deg=azimuth,
        elevation_deg=elevation,
        margin=margin,
    )

    return ResolvedShowcaseConfig(
        output_dir=str(resolved_out_dir),
        output_image_path=str(output_image_path),
        width=width,
        height=height,
        samples=samples,
        device=device,
        background_hex=bg_hex,
        background_linear_rgb=srgb_hex_to_linear_rgb(bg_hex),
        preserve_coords=preserve_coords,
        shadow_catcher_z_mm=scene_min_t[2],
        shadow_catcher_linear_compositing=True,
        view_transform="AgX",
        explode=explode_cfg,
        camera=camera,
        scene_bbox_min_mm=scene_min_t,
        scene_bbox_max_mm=scene_max_t,
        parts=resolved_parts,
    )


def default_blender_worker_script_path() -> Path:
    """Return the resolved path to ``scripts/blender_showcase_worker.py``."""
    return (resolve_repo_root() / "scripts" / "blender_showcase_worker.py").resolve()


SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


def render_blender_showcase(
    *,
    parts: Sequence[ShowcasePartSpec] | None = None,
    manifest: ShowcaseManifest | None = None,
    cli_overrides: ShowcaseCliOverrides | None = None,
    iter_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
    blender_bin: Path | str | None = None,
    worker_script: Path | str | None = None,
    save_scene: bool = False,
    timeout_s: float = DEFAULT_BLENDER_TIMEOUT_S,
    subprocess_runner: SubprocessRunner | None = None,
) -> BlenderShowcaseResult:
    """Resolve showcase config and invoke Blender Cycles + AgX worker if installed.

    Never raises when Blender is absent — writes ``showcase_config.json`` and returns
    ``BlenderShowcaseResult(ok=False, status="blender_unavailable", ...)``.
    """
    resolved_cfg = resolve_showcase_config(
        parts=parts,
        manifest=manifest,
        cli_overrides=cli_overrides,
        iter_dir=iter_dir,
        output_dir=output_dir,
    )
    out_dir_path = Path(resolved_cfg.output_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)
    scene_path = out_dir_path / "showcase.blend" if save_scene else None
    config_path = out_dir_path / SHOWCASE_CONFIG_FILENAME
    out_img = Path(resolved_cfg.output_image_path)
    if scene_path is not None:
        for target in (scene_path, out_img, config_path):
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Keep the existing {target}. Choose a new output directory.")
    atomic_write_text(config_path, resolved_cfg.model_dump_json(indent=2) + "\n")

    detected_blender = detect_blender_executable(blender_bin)
    if detected_blender is None:
        return BlenderShowcaseResult(
            ok=False,
            status="blender_unavailable",
            blender_path=None,
            output_dir=str(out_dir_path),
            config_path=str(config_path),
            rendered_images=[],
            message=(
                "Blender executable not found (checked HARNESS_BLENDER_BIN, "
                f"{MACOS_BLENDER_APP_BIN}, and PATH). Resolved config written to {config_path}."
            ),
        )

    worker_path = (
        Path(worker_script).expanduser().resolve()
        if worker_script is not None
        else default_blender_worker_script_path()
    )
    if not worker_path.is_file():
        return BlenderShowcaseResult(
            ok=False,
            status="render_failed",
            blender_path=str(detected_blender),
            output_dir=str(out_dir_path),
            config_path=str(config_path),
            rendered_images=[],
            message=f"Blender showcase worker script not found: {worker_path}",
        )

    cmd = [
        str(detected_blender),
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(worker_path),
        "--",
        "--config",
        str(config_path),
    ]
    if scene_path is not None:
        cmd.extend(["--scene", str(scene_path)])
    previous_image = out_img.stat() if out_img.is_file() else None
    runner = subprocess_runner or subprocess.run
    try:
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return BlenderShowcaseResult(
            ok=False,
            status="render_failed",
            blender_path=str(detected_blender),
            output_dir=str(out_dir_path),
            config_path=str(config_path),
            rendered_images=[],
            message=f"Blender showcase render timed out after {timeout_s:.1f}s: {exc}",
        )
    except OSError as exc:
        return BlenderShowcaseResult(
            ok=False,
            status="render_failed",
            blender_path=str(detected_blender),
            output_dir=str(out_dir_path),
            config_path=str(config_path),
            rendered_images=[],
            message=f"Failed launching Blender process: {exc}",
        )

    stdout_tail = (proc.stdout or "")[-2000:]
    stderr_tail = (proc.stderr or "")[-2000:]

    if proc.returncode != 0:
        return BlenderShowcaseResult(
            ok=False,
            status="render_failed",
            blender_path=str(detected_blender),
            output_dir=str(out_dir_path),
            config_path=str(config_path),
            rendered_images=[],
            message=f"Blender exited with code {proc.returncode}",
            returncode=proc.returncode,
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
        )

    current_image = out_img.stat() if out_img.is_file() else None
    if current_image is None or current_image.st_size == 0 or (
        previous_image is not None
        and current_image.st_ino == previous_image.st_ino
        and current_image.st_mtime_ns == previous_image.st_mtime_ns
        and current_image.st_ctime_ns == previous_image.st_ctime_ns
        and current_image.st_size == previous_image.st_size
    ):
        return BlenderShowcaseResult(
            ok=False,
            status="render_failed",
            blender_path=str(detected_blender),
            output_dir=str(out_dir_path),
            config_path=str(config_path),
            rendered_images=[],
            message=f"Blender exited 0 but no new showcase image was written: {out_img}",
            returncode=0,
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
        )

    if scene_path is not None and (
        scene_path.is_symlink() or not scene_path.is_file() or scene_path.stat().st_size == 0
    ):
        return BlenderShowcaseResult(
            ok=False, status="render_failed", blender_path=str(detected_blender),
            output_dir=str(out_dir_path), config_path=str(config_path),
            message=f"Blender did not save the requested scene: {scene_path}",
        )

    return BlenderShowcaseResult(
        ok=True,
        status="rendered",
        scene_path=str(scene_path) if scene_path is not None else None,
        blender_path=str(detected_blender),
        output_dir=str(out_dir_path),
        config_path=str(config_path),
        rendered_images=[str(out_img)],
        message=f"Rendered showcase image to {out_img}",
        returncode=0,
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
    )


__all__ = [
    "BLENDER_BIN_ENV",
    "DEFAULT_BLENDER_TIMEOUT_S",
    "DEFAULT_RENDER_FILENAME",
    "MACOS_BLENDER_APP_BIN",
    "SHOWCASE_CONFIG_FILENAME",
    "SHOWCASE_SUBDIR_REL",
    "BlenderShowcaseResult",
    "CameraFraming",
    "ExplodeConfig",
    "PartBounds",
    "ResolvedShowcaseConfig",
    "ResolvedShowcasePart",
    "ShowcaseCliOverrides",
    "ShowcaseManifest",
    "ShowcasePartSpec",
    "compose_transform_matrix",
    "compose_transform_matrix_np",
    "compute_aabb_min_separation_mm",
    "compute_auto_explode_offsets",
    "compute_camera_framing",
    "default_blender_worker_script_path",
    "detect_blender_executable",
    "load_showcase_manifest",
    "project_point_to_ndc",
    "render_blender_showcase",
    "resolve_showcase_config",
    "resolve_showcase_output_dir",
    "srgb_channel_to_linear",
    "srgb_hex_to_linear_rgb",
    "transform_aabb",
]
