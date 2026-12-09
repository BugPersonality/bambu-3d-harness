"""Tier 1 deterministic geometry QA and Tier 2 Bambu Studio slicer QA validators.

Uses PEP 562 lazy attribute loading so importing lightweight submodules such as
``harness.validators.instruction_qa`` or ``harness.validators.slicer_qa`` does not
pull in native ``build123d`` / ``OCP`` / ``manifold3d`` / ``shapely`` / ``PIL``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from harness.validators.geometry_qa import (
        render_footprint_map,
        run_geometry_qa,
    )
    from harness.validators.slicer_qa import (
        detect_bambu_studio_cli,
        parse_sliced_3mf,
        run_slicer_qa,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "render_footprint_map": ("harness.validators.geometry_qa", "render_footprint_map"),
    "run_geometry_qa": ("harness.validators.geometry_qa", "run_geometry_qa"),
    "detect_bambu_studio_cli": ("harness.validators.slicer_qa", "detect_bambu_studio_cli"),
    "parse_sliced_3mf": ("harness.validators.slicer_qa", "parse_sliced_3mf"),
    "run_slicer_qa": ("harness.validators.slicer_qa", "run_slicer_qa"),
}

__all__ = [
    "detect_bambu_studio_cli",
    "parse_sliced_3mf",
    "render_footprint_map",
    "run_geometry_qa",
    "run_slicer_qa",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
