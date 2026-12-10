"""Deterministic kinematic assembly/disassembly escape-sweep QA on ``manifold3d``.

Verifies whether a moving component can be extracted from (or assembled into) an
obstacle body without geometric interpenetration along:
- All 6 canonical Cartesian axes (``+X``, ``-X``, ``+Y``, ``-Y``, ``+Z``, ``-Z``)
  with exact bounding-box escape detection.
- Composite ``twist_then_pull`` paths (e.g., bayonet caps and twist-lock clips):
  incremental rotation about an arbitrary axis/pivot followed by axial extraction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import manifold3d
import numpy as np
import trimesh

from harness.contracts import QAFinding, Severity, Vec3
from harness.mesh.io import load_mesh_cad_mm
from harness.mesh.slicing import build_manifold_with_repair

AxisDirection = Literal["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
ALL_SIX_AXES: tuple[AxisDirection, ...] = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")

DEFAULT_STEP_MM: float = 1.0
DEFAULT_TWIST_STEP_DEG: float = 5.0
DEFAULT_COLLISION_VOLUME_TOL_MM3: float = 1e-3

type GeometryInput = manifold3d.Manifold | trimesh.Trimesh | Path | str | Any

_AXIS_VECTORS: dict[AxisDirection, Vec3] = {
    "+X": (1.0, 0.0, 0.0),
    "-X": (-1.0, 0.0, 0.0),
    "+Y": (0.0, 1.0, 0.0),
    "-Y": (0.0, -1.0, 0.0),
    "+Z": (0.0, 0.0, 1.0),
    "-Z": (0.0, 0.0, -1.0),
}

_AABB_EPS: float = 1e-5


@dataclass(frozen=True)
class CollisionEvent:
    """Single detected interpenetration sample along an extraction trajectory."""

    phase: Literal["initial", "linear", "twist", "pull"]
    axis_or_path: str
    step_value: float
    unit: Literal["mm", "deg"]
    volume_mm3: float
    position_cad_mm: Vec3


@dataclass(frozen=True)
class AxisSweepResult:
    """Linear extraction sweep result along one canonical Cartesian axis."""

    axis: AxisDirection
    clear: bool
    bbox_escaped: bool
    travel_tested_mm: float
    required_escape_mm: float
    steps_evaluated: int
    first_collision_mm: float | None = None
    max_collision_volume_mm3: float = 0.0
    collision_position_mm: Vec3 | None = None
    collisions: list[CollisionEvent] = field(default_factory=list)


@dataclass(frozen=True)
class TwistThenPullSpec:
    """Configuration for a composite rotate-then-extract bayonet/twist-lock sweep."""

    twist_angle_deg: float
    twist_axis: AxisDirection | Vec3 = "+Z"
    pull_axis: AxisDirection | Vec3 | None = None
    pivot_cad_mm: Vec3 | None = None
    twist_step_deg: float = DEFAULT_TWIST_STEP_DEG
    pull_step_mm: float | None = None
    pull_travel_mm: float | None = None


@dataclass(frozen=True)
class TwistThenPullResult:
    """Outcome of a composite twist-then-pull kinematic extraction sweep."""

    clear: bool
    twist_clear: bool
    pull_clear: bool
    bbox_escaped: bool
    twist_angle_deg: float
    twist_axis: Vec3
    pull_axis: Vec3
    pivot_cad_mm: Vec3
    twist_steps_evaluated: int
    pull_steps_evaluated: int
    pull_travel_tested_mm: float
    pull_required_escape_mm: float
    first_collision_phase: Literal["initial", "twist", "pull"] | None = None
    first_collision_value: float | None = None
    max_collision_volume_mm3: float = 0.0
    collision_position_mm: Vec3 | None = None
    collisions: list[CollisionEvent] = field(default_factory=list)


@dataclass(frozen=True)
class EscapeSweepReport:
    """Structured kinematic assembly/disassembly escape-sweep QA report."""

    escaped: bool
    clear_axes: list[AxisDirection]
    blocked_axes: list[AxisDirection]
    twist_then_pull_clear: bool | None
    initial_collision_volume_mm3: float
    initial_collision_position_mm: Vec3 | None
    axis_results: dict[AxisDirection, AxisSweepResult]
    twist_then_pull_result: TwistThenPullResult | None
    diagnosis: str
    findings: list[QAFinding] = field(default_factory=list)


def _coerce_to_manifold(geom: GeometryInput, *, label: str) -> manifold3d.Manifold:
    """Convert ``Manifold``, ``Trimesh``, mesh file path, or tessellatable CAD shape to Manifold."""
    if isinstance(geom, manifold3d.Manifold):
        if geom.status() != manifold3d.Error.NoError or geom.is_empty():
            raise ValueError(f"{label} manifold3d.Manifold is invalid or empty: {geom.status()}")
        return geom

    mesh: trimesh.Trimesh
    if isinstance(geom, trimesh.Trimesh):
        mesh = geom
    elif isinstance(geom, (Path, str)):
        mesh = load_mesh_cad_mm(Path(geom), process=True)
    elif callable(getattr(geom, "tessellate", None)):
        raw_verts, raw_tris = geom.tessellate(0.02)
        if not raw_verts or not raw_tris:
            raise ValueError(f"{label} CAD shape tessellated to an empty mesh")
        verts_arr = np.asarray(
            [
                (float(v.X), float(v.Y), float(v.Z))
                if hasattr(v, "X")
                else (float(v[0]), float(v[1]), float(v[2]))
                for v in raw_verts
            ],
            dtype=np.float64,
        )
        faces_arr = np.asarray(raw_tris, dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=verts_arr, faces=faces_arr, process=True)
    else:
        raise TypeError(
            f"{label} must be a manifold3d.Manifold, trimesh.Trimesh, mesh path, or "
            f"tessellatable CAD shape; got {type(geom).__name__}"
        )

    _, mf, _, is_mf, _ = build_manifold_with_repair(mesh)
    if mf is None or not is_mf or mf.is_empty():
        raise ValueError(f"Failed to build valid watertight manifold3d.Manifold for {label}")
    return mf


def _resolve_direction(axis: AxisDirection | Vec3) -> tuple[str, np.ndarray]:
    """Resolve a canonical axis label or 3D vector into ``(label, unit_vector)``."""
    if isinstance(axis, str):
        key = axis.strip().upper()
        if key not in _AXIS_VECTORS:
            raise ValueError(f"Unsupported axis {axis!r}; expected one of {list(_AXIS_VECTORS)}")
        vec = np.asarray(_AXIS_VECTORS[key], dtype=np.float64)
        return (key, vec)

    if len(axis) != 3:
        raise ValueError(f"Direction vector must have length 3, got {axis!r}")
    vec = np.asarray([float(axis[0]), float(axis[1]), float(axis[2])], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"Direction vector contains non-finite values: {axis!r}")
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        raise ValueError("Direction vector must be non-zero")
    unit = vec / norm
    label = f"({unit[0]:.3f},{unit[1]:.3f},{unit[2]:.3f})"
    return (label, unit)


def _bbox_tuple(mf: manifold3d.Manifold) -> tuple[float, float, float, float, float, float]:
    bb = mf.bounding_box()
    return (
        float(bb[0]),
        float(bb[1]),
        float(bb[2]),
        float(bb[3]),
        float(bb[4]),
        float(bb[5]),
    )


def _bbox_center(bb: tuple[float, float, float, float, float, float]) -> Vec3:
    return (
        round(0.5 * (bb[0] + bb[3]), 4),
        round(0.5 * (bb[1] + bb[4]), 4),
        round(0.5 * (bb[2] + bb[5]), 4),
    )


def _aabb_overlaps(
    a: tuple[float, float, float, float, float, float],
    b: tuple[float, float, float, float, float, float],
    *,
    eps: float = _AABB_EPS,
) -> bool:
    return (
        a[0] < b[3] - eps
        and a[3] > b[0] + eps
        and a[1] < b[4] - eps
        and a[4] > b[1] + eps
        and a[2] < b[5] - eps
        and a[5] > b[2] + eps
    )


def _aabb_corners(bb: tuple[float, float, float, float, float, float]) -> np.ndarray:
    xs = (bb[0], bb[3])
    ys = (bb[1], bb[4])
    zs = (bb[2], bb[5])
    return np.asarray([(x, y, z) for x in xs for y in ys for z in zs], dtype=np.float64)


def _required_escape_distance(
    moving_bb: tuple[float, float, float, float, float, float],
    obstacle_bb: tuple[float, float, float, float, float, float],
    direction_unit: np.ndarray,
) -> float:
    """Return minimum travel distance along ``direction_unit`` to separate AABBs strictly."""
    # Check exact orthogonal-plane separation for axis-aligned sweeps
    abs_u = np.abs(direction_unit)
    dominant = int(np.argmax(abs_u))
    if abs_u[dominant] > 1.0 - 1e-9:
        for ortho in range(3):
            if ortho == dominant:
                continue
            if (
                moving_bb[ortho] >= obstacle_bb[ortho + 3] - _AABB_EPS
                or moving_bb[ortho + 3] <= obstacle_bb[ortho] + _AABB_EPS
            ):
                return 0.0
        if direction_unit[dominant] > 0.0:
            return max(0.0, obstacle_bb[dominant + 3] - moving_bb[dominant])
        return max(0.0, moving_bb[dominant + 3] - obstacle_bb[dominant])

    m_proj = _aabb_corners(moving_bb) @ direction_unit
    o_proj = _aabb_corners(obstacle_bb) @ direction_unit
    return max(0.0, float(o_proj.max() - m_proj.min()))


def _is_bbox_escaped(
    moved_bb: tuple[float, float, float, float, float, float],
    obstacle_bb: tuple[float, float, float, float, float, float],
    direction_unit: np.ndarray,
) -> bool:
    """Return True if ``moved_bb`` can never hit ``obstacle_bb`` on further motion along ``u``."""
    return _required_escape_distance(moved_bb, obstacle_bb, direction_unit) <= _AABB_EPS


def _rodrigues_affine(
    axis_unit: np.ndarray,
    angle_deg: float,
    pivot: np.ndarray,
) -> np.ndarray:
    """Return 3x4 row-major affine matrix rotating by ``angle_deg`` about ``(pivot, axis_unit)``."""
    rad = math.radians(angle_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    kx, ky, kz = float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2])
    k_mat = np.array(
        [
            [0.0, -kz, ky],
            [kz, 0.0, -kx],
            [-ky, kx, 0.0],
        ],
        dtype=np.float64,
    )
    rot = np.eye(3, dtype=np.float64) + s * k_mat + (1.0 - c) * (k_mat @ k_mat)
    trans = pivot - rot @ pivot
    affine = np.empty((3, 4), dtype=np.float64)
    affine[:, :3] = rot
    affine[:, 3] = trans
    return affine


def _build_linear_steps(travel_mm: float, step_mm: float) -> list[float]:
    """Generate deterministic positive step distances ending strictly at ``travel_mm``."""
    if travel_mm <= 1e-9:
        return []
    n_full = math.floor(travel_mm / step_mm)
    steps = [round(k * step_mm, 6) for k in range(1, n_full + 1) if k * step_mm < travel_mm - 1e-7]
    steps.append(round(float(travel_mm), 6))
    return steps


def _build_angle_steps(twist_angle_deg: float, twist_step_deg: float) -> list[float]:
    """Generate deterministic signed rotation angles ending strictly at ``twist_angle_deg``."""
    abs_ang = abs(twist_angle_deg)
    if abs_ang <= 1e-9:
        return []
    sign = 1.0 if twist_angle_deg >= 0.0 else -1.0
    n_full = math.floor(abs_ang / twist_step_deg)
    steps = [
        round(sign * k * twist_step_deg, 6)
        for k in range(1, n_full + 1)
        if k * twist_step_deg < abs_ang - 1e-7
    ]
    steps.append(round(float(twist_angle_deg), 6))
    return steps


def _measure_collision(
    moved: manifold3d.Manifold,
    obstacle: manifold3d.Manifold,
    obs_bb: tuple[float, float, float, float, float, float],
    *,
    tol_mm3: float,
) -> tuple[float, Vec3 | None]:
    """Return ``(volume_mm3, centroid_cad_mm)`` of boolean intersection, or ``(0.0, None)``."""
    moved_bb = _bbox_tuple(moved)
    if not _aabb_overlaps(moved_bb, obs_bb):
        return (0.0, None)
    inter = moved ^ obstacle
    if inter.status() != manifold3d.Error.NoError or inter.is_empty():
        return (0.0, None)
    vol = float(inter.volume())
    if not math.isfinite(vol) or vol <= tol_mm3:
        return (0.0, None)
    ibb = _bbox_tuple(inter)
    pos: Vec3 = (
        round(0.5 * (ibb[0] + ibb[3]), 3),
        round(0.5 * (ibb[1] + ibb[4]), 3),
        round(0.5 * (ibb[2] + ibb[5]), 3),
    )
    return (vol, pos)


def _sweep_linear_direction(
    start_part: manifold3d.Manifold,
    obstacle: manifold3d.Manifold,
    obs_bb: tuple[float, float, float, float, float, float],
    *,
    direction_unit: np.ndarray,
    path_label: str,
    phase: Literal["linear", "pull"],
    step_mm: float,
    travel_distance_mm: float | None,
    tol_mm3: float,
    stop_on_first_collision: bool,
    initial_collision: CollisionEvent | None,
) -> tuple[bool, bool, float, float, int, float | None, float, Vec3 | None, list[CollisionEvent]]:
    """Run deterministic linear extraction sweep along ``direction_unit``."""
    start_bb = _bbox_tuple(start_part)
    req_escape = _required_escape_distance(start_bb, obs_bb, direction_unit)
    margin = max(step_mm, 1.0)
    if travel_distance_mm is None:
        travel = req_escape + margin if req_escape > _AABB_EPS else 0.0
    else:
        travel = float(travel_distance_mm)

    collisions: list[CollisionEvent] = []
    first_dist: float | None = None
    max_vol = 0.0
    worst_pos: Vec3 | None = None

    if initial_collision is not None:
        collisions.append(initial_collision)
        first_dist = 0.0
        max_vol = initial_collision.volume_mm3
        worst_pos = initial_collision.position_cad_mm
        if stop_on_first_collision:
            return (
                False,
                req_escape <= _AABB_EPS,
                0.0,
                round(req_escape, 4),
                0,
                first_dist,
                round(max_vol, 4),
                worst_pos,
                collisions,
            )

    if req_escape <= _AABB_EPS:
        return (
            not collisions,
            True,
            0.0,
            0.0,
            0,
            first_dist,
            round(max_vol, 4),
            worst_pos,
            collisions,
        )

    steps = _build_linear_steps(travel, step_mm)
    steps_eval = 0
    last_dist = 0.0
    escaped_bbox = False

    for dist in steps:
        steps_eval += 1
        last_dist = dist
        delta = direction_unit * dist
        moved = start_part.translate((float(delta[0]), float(delta[1]), float(delta[2])))
        moved_bb = _bbox_tuple(moved)
        if _is_bbox_escaped(moved_bb, obs_bb, direction_unit):
            escaped_bbox = True
            break
        vol, pos = _measure_collision(moved, obstacle, obs_bb, tol_mm3=tol_mm3)
        if vol > tol_mm3 and pos is not None:
            evt = CollisionEvent(
                phase=phase,
                axis_or_path=path_label,
                step_value=round(dist, 4),
                unit="mm",
                volume_mm3=round(vol, 4),
                position_cad_mm=pos,
            )
            collisions.append(evt)
            if first_dist is None:
                first_dist = dist
            if vol > max_vol:
                max_vol = vol
                worst_pos = pos
            if stop_on_first_collision:
                break

    clear = (not collisions) and escaped_bbox
    return (
        clear,
        escaped_bbox,
        round(last_dist, 4),
        round(req_escape, 4),
        steps_eval,
        round(first_dist, 4) if first_dist is not None else None,
        round(max_vol, 4),
        worst_pos,
        collisions,
    )


def check_escape_sweep(
    moving_part: GeometryInput,
    obstacle_part: GeometryInput,
    *,
    step_mm: float = DEFAULT_STEP_MM,
    travel_distance_mm: float | None = None,
    axes: Sequence[AxisDirection] = ALL_SIX_AXES,
    twist_then_pull: TwistThenPullSpec | None = None,
    twist_angle_deg: float | None = None,
    twist_axis: AxisDirection | Vec3 = "+Z",
    pull_axis: AxisDirection | Vec3 | None = None,
    pivot_cad_mm: Vec3 | None = None,
    twist_step_deg: float = DEFAULT_TWIST_STEP_DEG,
    collision_volume_tol_mm3: float = DEFAULT_COLLISION_VOLUME_TOL_MM3,
    stop_on_first_collision: bool = True,
) -> EscapeSweepReport:
    """Verify kinematic extraction clearance via 6-axis linear and ``twist_then_pull`` sweeps.

    Tests whether ``moving_part`` can escape ``obstacle_part`` without boolean intersection
    (``volume > collision_volume_tol_mm3``) along all requested Cartesian axes, and
    optionally along a composite bayonet/twist-lock ``twist_then_pull`` trajectory.
    """
    if not math.isfinite(step_mm) or step_mm <= 0.0:
        raise ValueError(f"step_mm must be strictly positive and finite, got {step_mm}")
    if travel_distance_mm is not None and (
        not math.isfinite(travel_distance_mm) or travel_distance_mm <= 0.0
    ):
        raise ValueError(
            f"travel_distance_mm must be strictly positive and finite, got {travel_distance_mm}"
        )
    if not math.isfinite(collision_volume_tol_mm3) or collision_volume_tol_mm3 < 0.0:
        raise ValueError(
            "collision_volume_tol_mm3 must be non-negative and finite, "
            f"got {collision_volume_tol_mm3}"
        )
    if twist_then_pull is not None and twist_angle_deg is not None:
        raise ValueError("Pass either twist_then_pull or twist_angle_deg, not both")

    resolved_twist_spec: TwistThenPullSpec | None = twist_then_pull
    if resolved_twist_spec is None and twist_angle_deg is not None:
        resolved_twist_spec = TwistThenPullSpec(
            twist_angle_deg=twist_angle_deg,
            twist_axis=twist_axis,
            pull_axis=pull_axis,
            pivot_cad_mm=pivot_cad_mm,
            twist_step_deg=twist_step_deg,
            pull_step_mm=step_mm,
            pull_travel_mm=travel_distance_mm,
        )

    if resolved_twist_spec is not None:
        if not math.isfinite(resolved_twist_spec.twist_angle_deg):
            raise ValueError("twist_angle_deg must be finite")
        if (
            not math.isfinite(resolved_twist_spec.twist_step_deg)
            or resolved_twist_spec.twist_step_deg <= 0.0
        ):
            raise ValueError(
                "twist_step_deg must be strictly positive and finite, "
                f"got {resolved_twist_spec.twist_step_deg}"
            )
        if resolved_twist_spec.pull_step_mm is not None and (
            not math.isfinite(resolved_twist_spec.pull_step_mm)
            or resolved_twist_spec.pull_step_mm <= 0.0
        ):
            raise ValueError(
                "pull_step_mm must be strictly positive and finite, "
                f"got {resolved_twist_spec.pull_step_mm}"
            )
        if resolved_twist_spec.pull_travel_mm is not None and (
            not math.isfinite(resolved_twist_spec.pull_travel_mm)
            or resolved_twist_spec.pull_travel_mm <= 0.0
        ):
            raise ValueError(
                "pull_travel_mm must be strictly positive and finite, "
                f"got {resolved_twist_spec.pull_travel_mm}"
            )

    moving = _coerce_to_manifold(moving_part, label="moving_part")
    obstacle = _coerce_to_manifold(obstacle_part, label="obstacle_part")

    moving_bb = _bbox_tuple(moving)
    obs_bb = _bbox_tuple(obstacle)

    # Check initial assembled pose (t = 0)
    init_vol, init_pos = _measure_collision(
        moving, obstacle, obs_bb, tol_mm3=collision_volume_tol_mm3
    )
    init_event = (
        CollisionEvent(
            phase="initial",
            axis_or_path="initial_pose",
            step_value=0.0,
            unit="mm",
            volume_mm3=round(init_vol, 4),
            position_cad_mm=init_pos,
        )
        if (init_vol > collision_volume_tol_mm3 and init_pos is not None)
        else None
    )

    # 1. Canonical linear axes sweep
    axis_results: dict[AxisDirection, AxisSweepResult] = {}
    clear_axes: list[AxisDirection] = []
    blocked_axes: list[AxisDirection] = []

    for axis_name in axes:
        _, unit_vec = _resolve_direction(axis_name)
        (
            ax_clear,
            ax_escaped,
            ax_travel,
            ax_req,
            ax_steps,
            ax_first_col,
            ax_max_vol,
            ax_pos,
            ax_cols,
        ) = _sweep_linear_direction(
            moving,
            obstacle,
            obs_bb,
            direction_unit=unit_vec,
            path_label=axis_name,
            phase="linear",
            step_mm=step_mm,
            travel_distance_mm=travel_distance_mm,
            tol_mm3=collision_volume_tol_mm3,
            stop_on_first_collision=stop_on_first_collision,
            initial_collision=init_event,
        )
        axis_results[axis_name] = AxisSweepResult(
            axis=axis_name,
            clear=ax_clear,
            bbox_escaped=ax_escaped,
            travel_tested_mm=ax_travel,
            required_escape_mm=ax_req,
            steps_evaluated=ax_steps,
            first_collision_mm=ax_first_col,
            max_collision_volume_mm3=ax_max_vol,
            collision_position_mm=ax_pos,
            collisions=ax_cols,
        )
        if ax_clear:
            clear_axes.append(axis_name)
        else:
            blocked_axes.append(axis_name)

    # 2. Optional composite twist_then_pull sweep (bayonet / twist-lock)
    ttp_result: TwistThenPullResult | None = None
    ttp_clear: bool | None = None
    if resolved_twist_spec is not None:
        _, twist_unit = _resolve_direction(resolved_twist_spec.twist_axis)
        raw_pull = (
            resolved_twist_spec.pull_axis
            if resolved_twist_spec.pull_axis is not None
            else resolved_twist_spec.twist_axis
        )
        _, pull_unit = _resolve_direction(raw_pull)
        pivot_tuple = (
            resolved_twist_spec.pivot_cad_mm
            if resolved_twist_spec.pivot_cad_mm is not None
            else _bbox_center(moving_bb)
        )
        pivot_arr = np.asarray(pivot_tuple, dtype=np.float64)
        if pivot_arr.shape != (3,) or not np.all(np.isfinite(pivot_arr)):
            raise ValueError(f"pivot_cad_mm must be 3 finite floats, got {pivot_tuple!r}")

        ttp_collisions: list[CollisionEvent] = []
        first_phase: Literal["initial", "twist", "pull"] | None = None
        first_val: float | None = None
        ttp_max_vol = 0.0
        ttp_worst_pos: Vec3 | None = None

        if init_event is not None:
            ttp_collisions.append(init_event)
            first_phase = "initial"
            first_val = 0.0
            ttp_max_vol = init_event.volume_mm3
            ttp_worst_pos = init_event.position_cad_mm

        angle_steps = _build_angle_steps(
            resolved_twist_spec.twist_angle_deg, resolved_twist_spec.twist_step_deg
        )
        twist_steps_eval = 0
        twist_blocked = init_event is not None
        rotated_final = moving

        if not (twist_blocked and stop_on_first_collision):
            for ang in angle_steps:
                twist_steps_eval += 1
                affine = _rodrigues_affine(twist_unit, ang, pivot_arr)
                rotated = moving.transform(affine)
                rotated_final = rotated
                vol, pos = _measure_collision(
                    rotated, obstacle, obs_bb, tol_mm3=collision_volume_tol_mm3
                )
                if vol > collision_volume_tol_mm3 and pos is not None:
                    twist_blocked = True
                    evt = CollisionEvent(
                        phase="twist",
                        axis_or_path="twist_then_pull",
                        step_value=round(ang, 4),
                        unit="deg",
                        volume_mm3=round(vol, 4),
                        position_cad_mm=pos,
                    )
                    ttp_collisions.append(evt)
                    if first_phase is None:
                        first_phase = "twist"
                        first_val = round(ang, 4)
                    if vol > ttp_max_vol:
                        ttp_max_vol = vol
                        ttp_worst_pos = pos
                    if stop_on_first_collision:
                        break

        twist_clear = not twist_blocked
        pull_step = (
            resolved_twist_spec.pull_step_mm
            if resolved_twist_spec.pull_step_mm is not None
            else step_mm
        )
        pull_travel_arg = (
            resolved_twist_spec.pull_travel_mm
            if resolved_twist_spec.pull_travel_mm is not None
            else travel_distance_mm
        )

        if twist_blocked and stop_on_first_collision:
            # Skip pull after twist collision when stopping on first collision
            rot_bb = _bbox_tuple(rotated_final)
            req_pull = _required_escape_distance(rot_bb, obs_bb, pull_unit)
            pull_clear = False
            pull_escaped = False
            pull_travel_tested = 0.0
            pull_steps_eval = 0
        else:
            if not angle_steps:
                rotated_final = moving
            else:
                # Ensure exact final rotation pose before axial pull
                rotated_final = moving.transform(
                    _rodrigues_affine(twist_unit, resolved_twist_spec.twist_angle_deg, pivot_arr)
                )
            (
                pull_clear,
                pull_escaped,
                pull_travel_tested,
                req_pull,
                pull_steps_eval,
                pull_first_dist,
                pull_max_vol,
                pull_worst_pos,
                pull_cols,
            ) = _sweep_linear_direction(
                rotated_final,
                obstacle,
                obs_bb,
                direction_unit=pull_unit,
                path_label="twist_then_pull",
                phase="pull",
                step_mm=pull_step,
                travel_distance_mm=pull_travel_arg,
                tol_mm3=collision_volume_tol_mm3,
                stop_on_first_collision=stop_on_first_collision,
                initial_collision=None,
            )
            ttp_collisions.extend(pull_cols)
            if first_phase is None and pull_first_dist is not None:
                first_phase = "pull"
                first_val = pull_first_dist
            if pull_max_vol > ttp_max_vol:
                ttp_max_vol = pull_max_vol
                ttp_worst_pos = pull_worst_pos

        ttp_clear = bool(init_event is None and twist_clear and pull_clear and pull_escaped)
        ttp_result = TwistThenPullResult(
            clear=ttp_clear,
            twist_clear=twist_clear,
            pull_clear=pull_clear,
            bbox_escaped=pull_escaped,
            twist_angle_deg=round(float(resolved_twist_spec.twist_angle_deg), 4),
            twist_axis=(
                round(float(twist_unit[0]), 4),
                round(float(twist_unit[1]), 4),
                round(float(twist_unit[2]), 4),
            ),
            pull_axis=(
                round(float(pull_unit[0]), 4),
                round(float(pull_unit[1]), 4),
                round(float(pull_unit[2]), 4),
            ),
            pivot_cad_mm=(
                round(float(pivot_arr[0]), 4),
                round(float(pivot_arr[1]), 4),
                round(float(pivot_arr[2]), 4),
            ),
            twist_steps_evaluated=twist_steps_eval,
            pull_steps_evaluated=pull_steps_eval,
            pull_travel_tested_mm=pull_travel_tested,
            pull_required_escape_mm=round(req_pull, 4),
            first_collision_phase=first_phase,
            first_collision_value=first_val,
            max_collision_volume_mm3=round(ttp_max_vol, 4),
            collision_position_mm=ttp_worst_pos,
            collisions=ttp_collisions,
        )

    escaped = bool(clear_axes) or bool(ttp_clear)

    # 3. Actionable diagnosis & findings
    findings: list[QAFinding] = []
    if init_event is not None:
        diagnosis = (
            f"Initial assembled pose already interferes with obstacle "
            f"({init_event.volume_mm3:.3f} mm^3 at {init_event.position_cad_mm}); "
            "add calibrated clearance before kinematic extraction."
        )
        findings.append(
            QAFinding(
                code="KINEMATIC_INITIAL_INTERFERENCE",
                severity=Severity.FAIL,
                message=diagnosis,
                location_cad_mm=init_event.position_cad_mm,
                metric_value=init_event.volume_mm3,
                threshold_value=collision_volume_tol_mm3,
                suggestion=(
                    "Increase mating clearance between moving and obstacle bodies so initial "
                    "boolean intersection volume is zero."
                ),
            )
        )
    elif escaped:
        if clear_axes and ttp_clear:
            diagnosis = (
                f"Part escapes cleanly along linear axes {', '.join(clear_axes)} "
                f"and via twist_then_pull ({ttp_result.twist_angle_deg:g} deg)."
                if ttp_result is not None
                else f"Part escapes cleanly along {', '.join(clear_axes)}."
            )
        elif clear_axes:
            diagnosis = f"Part escapes cleanly along linear axes: {', '.join(clear_axes)}."
        else:
            assert ttp_result is not None
            diagnosis = (
                f"Pure linear extraction is blocked on all {len(blocked_axes)} tested axes, "
                f"but bayonet/twist_then_pull ({ttp_result.twist_angle_deg:g} deg twist then "
                "axial pull) escapes cleanly with zero collision."
            )
            findings.append(
                QAFinding(
                    code="KINEMATIC_ESCAPE_TWIST_ONLY",
                    severity=Severity.INFO,
                    message=diagnosis,
                    metric_value=ttp_result.twist_angle_deg,
                )
            )
    else:
        details: list[str] = []
        worst_loc: Vec3 | None = None
        worst_vol = 0.0
        for ax_name, ax_res in axis_results.items():
            if ax_res.first_collision_mm is not None:
                details.append(f"{ax_name} collides at {ax_res.first_collision_mm:.1f} mm")
                if ax_res.max_collision_volume_mm3 > worst_vol:
                    worst_vol = ax_res.max_collision_volume_mm3
                    worst_loc = ax_res.collision_position_mm
            elif not ax_res.bbox_escaped:
                details.append(
                    f"{ax_name} did not clear obstacle AABB within "
                    f"{ax_res.travel_tested_mm:.1f}/{ax_res.required_escape_mm:.1f} mm"
                )
        if ttp_result is not None and not ttp_result.clear:
            if (
                ttp_result.first_collision_phase == "twist"
                and ttp_result.first_collision_value is not None
            ):
                details.append(
                    f"twist_then_pull collides during twist at "
                    f"{ttp_result.first_collision_value:.1f} deg"
                )
            elif (
                ttp_result.first_collision_phase == "pull"
                and ttp_result.first_collision_value is not None
            ):
                details.append(
                    f"twist_then_pull collides during pull at "
                    f"{ttp_result.first_collision_value:.1f} mm"
                )
            elif not ttp_result.bbox_escaped:
                details.append("twist_then_pull pull travel insufficient to escape obstacle AABB")
            if ttp_result.max_collision_volume_mm3 > worst_vol:
                worst_vol = ttp_result.max_collision_volume_mm3
                worst_loc = ttp_result.collision_position_mm
        summary_tail = "; ".join(details[:4]) if details else "no clear extraction path found"
        diagnosis = (
            f"Moving part is trapped inside obstacle on all tested paths ({summary_tail}). "
            "Add an open assembly channel, split the housing, or widen clearance."
        )
        findings.append(
            QAFinding(
                code="KINEMATIC_PART_TRAPPED",
                severity=Severity.FAIL,
                message=diagnosis,
                location_cad_mm=worst_loc,
                metric_value=round(worst_vol, 4) if worst_vol > 0.0 else None,
                threshold_value=collision_volume_tol_mm3,
                suggestion=(
                    "Open a linear extraction slot, adjust bayonet lug angle/clearance, or split "
                    "the enclosure into assembleable halves."
                ),
            )
        )

    return EscapeSweepReport(
        escaped=escaped,
        clear_axes=clear_axes,
        blocked_axes=blocked_axes,
        twist_then_pull_clear=ttp_clear,
        initial_collision_volume_mm3=round(init_vol, 4),
        initial_collision_position_mm=init_pos,
        axis_results=axis_results,
        twist_then_pull_result=ttp_result,
        diagnosis=diagnosis,
        findings=findings,
    )


__all__ = [
    "ALL_SIX_AXES",
    "DEFAULT_COLLISION_VOLUME_TOL_MM3",
    "DEFAULT_STEP_MM",
    "DEFAULT_TWIST_STEP_DEG",
    "AxisDirection",
    "AxisSweepResult",
    "CollisionEvent",
    "EscapeSweepReport",
    "TwistThenPullResult",
    "TwistThenPullSpec",
    "check_escape_sweep",
]
