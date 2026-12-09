"""Lightweight ``manifold3d``-only boolean composition for Track C hybrid assemblies.

Provides :func:`boolean_merge_with_interfaces` with exact parity to
``harness.topopt.postprocess.boolean_merge_with_interfaces`` while keeping
``scipy``, ``pyamg``, ``mcubes``, ``trimesh``, ``PIL``, ``OCP``, and
``build123d`` strictly out of module-level imports so CAD sandbox scripts can
cleanly run ``from harness.mesh import boolean_merge_with_interfaces``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import manifold3d
import numpy as np

if TYPE_CHECKING:
    import trimesh


def _to_manifold(item: trimesh.Trimesh | manifold3d.Manifold) -> manifold3d.Manifold:
    """Convert a ``manifold3d.Manifold`` or ``trimesh.Trimesh`` into a valid watertight manifold."""
    if isinstance(item, manifold3d.Manifold):
        if item.status() != manifold3d.Error.NoError or item.is_empty():
            raise ValueError(f"Invalid manifold3d.Manifold input: status={item.status()}")
        return item

    # Lazy import only when a Trimesh needs repair; avoids pulling scipy/PIL for Manifold paths.
    from harness.mesh.slicing import build_manifold_with_repair

    _, mf, _, is_mf, _ = build_manifold_with_repair(item)
    if mf is None or not is_mf:
        raise ValueError("Failed to repair Trimesh into a valid watertight manifold3d.Manifold")
    return mf


def boolean_merge_with_interfaces(
    organic_manifold: manifold3d.Manifold | trimesh.Trimesh,
    *,
    keep_in_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold] = (),
    keep_out_meshes: Sequence[trimesh.Trimesh | manifold3d.Manifold] = (),
    seat_on_bed: bool = True,
    trim_sub_zero: bool = True,
    trim_z_plane_mm: float = 0.0,
) -> manifold3d.Manifold:
    """Union ``keep_in_meshes``, subtract ``keep_out_meshes``, trim below base plane, seat Z=0."""
    result = _to_manifold(organic_manifold)

    for item in keep_in_meshes:
        result = result + _to_manifold(item)

    for item in keep_out_meshes:
        result = result - _to_manifold(item)

    if result.status() != manifold3d.Error.NoError or result.is_empty():
        raise ValueError(
            "Hybrid manifold boolean merge produced empty or invalid solid "
            f"(status={result.status()})"
        )

    bb = result.bounding_box()  # (min_x, min_y, min_z, max_x, max_y, max_z)
    z_min = float(bb[2])
    z_max = float(bb[5])

    # Trim any droop protrusion below the build base plane when solid spans across it
    trim_plane = float(trim_z_plane_mm)
    if trim_sub_zero and z_min < (trim_plane - 1e-5) and z_max > (trim_plane + 1e-4):
        result = result.trim_by_plane(np.array([0.0, 0.0, 1.0], dtype=np.float64), trim_plane)
        if result.status() != manifold3d.Error.NoError or result.is_empty():
            raise ValueError(
                f"Trimming sub-base geometry at Z = {trim_plane:g} produced an empty manifold"
            )
        bb = result.bounding_box()
        z_min = float(bb[2])

    if seat_on_bed and abs(z_min) > 1e-6:
        result = result.translate((0.0, 0.0, -z_min))

    return result


__all__ = ["boolean_merge_with_interfaces"]
