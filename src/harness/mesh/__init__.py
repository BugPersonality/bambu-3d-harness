"""Shared mesh I/O, coordinate transforms, planar slicing, and 3MF utilities.

Strictly free of ``build123d``, ``OCP``, and ``PIL`` so lightweight consumers
(slicer QA, asset server, CLI) never pay C++ CAD startup overhead.
Uses PEP 562 lazy exports so importing ``harness.mesh.threemf`` does not
pull in ``trimesh``/``manifold3d``/``shapely`` unless actually needed.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from harness.mesh.io import (
        cad_to_gltf_normals,
        cad_to_gltf_points,
        gltf_to_cad_points,
        load_mesh_cad_mm,
        load_mesh_file,
    )
    from harness.mesh.slicing import (
        build_manifold_safe,
        build_manifold_with_repair,
        cross_section_to_shapely,
        fill_triangular_pinholes,
        iter_polygons,
        morphological_thin_overlay,
        morphological_thin_regions,
        slice_plane_to_shapely,
    )
    from harness.mesh.threemf import (
        MAX_XML_BYTES,
        THREEMF_CORE_NS,
        build_model_settings_xml,
        inject_bambu_3mf_metadata,
        inject_model_into_template,
        is_safe_zip_member,
        safe_xml_fromstring,
        stl_to_3mf_model_xml,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "cad_to_gltf_normals": ("harness.mesh.io", "cad_to_gltf_normals"),
    "cad_to_gltf_points": ("harness.mesh.io", "cad_to_gltf_points"),
    "gltf_to_cad_points": ("harness.mesh.io", "gltf_to_cad_points"),
    "load_mesh_cad_mm": ("harness.mesh.io", "load_mesh_cad_mm"),
    "load_mesh_file": ("harness.mesh.io", "load_mesh_file"),
    "build_manifold_safe": ("harness.mesh.slicing", "build_manifold_safe"),
    "build_manifold_with_repair": ("harness.mesh.slicing", "build_manifold_with_repair"),
    "cross_section_to_shapely": ("harness.mesh.slicing", "cross_section_to_shapely"),
    "fill_triangular_pinholes": ("harness.mesh.slicing", "fill_triangular_pinholes"),
    "iter_polygons": ("harness.mesh.slicing", "iter_polygons"),
    "morphological_thin_overlay": ("harness.mesh.slicing", "morphological_thin_overlay"),
    "morphological_thin_regions": ("harness.mesh.slicing", "morphological_thin_regions"),
    "slice_plane_to_shapely": ("harness.mesh.slicing", "slice_plane_to_shapely"),
    "MAX_XML_BYTES": ("harness.mesh.threemf", "MAX_XML_BYTES"),
    "THREEMF_CORE_NS": ("harness.mesh.threemf", "THREEMF_CORE_NS"),
    "build_model_settings_xml": ("harness.mesh.threemf", "build_model_settings_xml"),
    "inject_bambu_3mf_metadata": ("harness.mesh.threemf", "inject_bambu_3mf_metadata"),
    "inject_model_into_template": ("harness.mesh.threemf", "inject_model_into_template"),
    "is_safe_zip_member": ("harness.mesh.threemf", "is_safe_zip_member"),
    "safe_xml_fromstring": ("harness.mesh.threemf", "safe_xml_fromstring"),
    "stl_to_3mf_model_xml": ("harness.mesh.threemf", "stl_to_3mf_model_xml"),
}

__all__ = [
    "MAX_XML_BYTES",
    "THREEMF_CORE_NS",
    "build_manifold_safe",
    "build_manifold_with_repair",
    "build_model_settings_xml",
    "cad_to_gltf_normals",
    "cad_to_gltf_points",
    "cross_section_to_shapely",
    "fill_triangular_pinholes",
    "gltf_to_cad_points",
    "inject_bambu_3mf_metadata",
    "inject_model_into_template",
    "is_safe_zip_member",
    "iter_polygons",
    "load_mesh_cad_mm",
    "load_mesh_file",
    "morphological_thin_overlay",
    "morphological_thin_regions",
    "safe_xml_fromstring",
    "slice_plane_to_shapely",
    "stl_to_3mf_model_xml",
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
