"""Shared mesh I/O, coordinate transforms, planar slicing, and 3MF utilities.

Strictly free of ``build123d``, ``OCP``, and ``PIL`` at import time so lightweight
consumers (slicer QA, asset server, CLI) never pay C++ CAD startup overhead.
Uses PEP 562 lazy exports so importing ``harness.mesh.threemf`` does not
pull in ``trimesh``/``manifold3d``/``shapely`` unless actually needed.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from harness.cad_lib.export import brep_to_manifold
    from harness.mesh.booleans import boolean_merge_with_interfaces
    from harness.mesh.export import (
        NON_DESIGN_STEP_FILENAME,
        MeshExportResult,
        export_mesh_iteration_artifacts,
        manifold_to_trimesh,
    )
    from harness.mesh.glb import (
        CHUNK_TYPE_BIN,
        CHUNK_TYPE_JSON,
        GLB_MAGIC,
        GLB_VERSION,
        apply_z_band_colors_to_mesh,
        compute_creased_vertices_and_normals,
        compute_vertex_normals_from_tris,
        hex_to_rgba_float,
        normalize_glb,
        read_glb_extras,
        read_glb_json,
        write_glb_from_cad_arrays,
    )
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
        HARNESS_AMS_OVERRIDES_ENTRY,
        MAX_XML_BYTES,
        THREEMF_BAMBU_NS,
        THREEMF_CORE_NS,
        THREEMF_PRODUCTION_NS,
        AmsSlotOverride,
        IterationExportBundle,
        PlateSpec,
        ThreeMFObjectSpec,
        ThreeMFPartSpec,
        ZColorBand,
        build_model_settings_xml,
        inject_bambu_3mf_metadata,
        inject_model_into_template,
        is_safe_zip_member,
        safe_xml_fromstring,
        stl_to_3mf_model_xml,
        translate_3mf_to_plate_frame,
        write_bambu_3mf,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "brep_to_manifold": ("harness.cad_lib.export", "brep_to_manifold"),
    "boolean_merge_with_interfaces": ("harness.mesh.booleans", "boolean_merge_with_interfaces"),
    "NON_DESIGN_STEP_FILENAME": ("harness.mesh.export", "NON_DESIGN_STEP_FILENAME"),
    "MeshExportResult": ("harness.mesh.export", "MeshExportResult"),
    "export_mesh_iteration_artifacts": ("harness.mesh.export", "export_mesh_iteration_artifacts"),
    "manifold_to_trimesh": ("harness.mesh.export", "manifold_to_trimesh"),
    "CHUNK_TYPE_BIN": ("harness.mesh.glb", "CHUNK_TYPE_BIN"),
    "CHUNK_TYPE_JSON": ("harness.mesh.glb", "CHUNK_TYPE_JSON"),
    "GLB_MAGIC": ("harness.mesh.glb", "GLB_MAGIC"),
    "GLB_VERSION": ("harness.mesh.glb", "GLB_VERSION"),
    "apply_z_band_colors_to_mesh": ("harness.mesh.glb", "apply_z_band_colors_to_mesh"),
    "compute_creased_vertices_and_normals": (
        "harness.mesh.glb",
        "compute_creased_vertices_and_normals",
    ),
    "compute_vertex_normals_from_tris": ("harness.mesh.glb", "compute_vertex_normals_from_tris"),
    "hex_to_rgba_float": ("harness.mesh.glb", "hex_to_rgba_float"),
    "normalize_glb": ("harness.mesh.glb", "normalize_glb"),
    "read_glb_extras": ("harness.mesh.glb", "read_glb_extras"),
    "read_glb_json": ("harness.mesh.glb", "read_glb_json"),
    "write_glb_from_cad_arrays": ("harness.mesh.glb", "write_glb_from_cad_arrays"),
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
    "HARNESS_AMS_OVERRIDES_ENTRY": ("harness.mesh.threemf", "HARNESS_AMS_OVERRIDES_ENTRY"),
    "MAX_XML_BYTES": ("harness.mesh.threemf", "MAX_XML_BYTES"),
    "THREEMF_BAMBU_NS": ("harness.mesh.threemf", "THREEMF_BAMBU_NS"),
    "THREEMF_CORE_NS": ("harness.mesh.threemf", "THREEMF_CORE_NS"),
    "THREEMF_PRODUCTION_NS": ("harness.mesh.threemf", "THREEMF_PRODUCTION_NS"),
    "AmsSlotOverride": ("harness.mesh.threemf", "AmsSlotOverride"),
    "IterationExportBundle": ("harness.mesh.threemf", "IterationExportBundle"),
    "PlateSpec": ("harness.mesh.threemf", "PlateSpec"),
    "ThreeMFObjectSpec": ("harness.mesh.threemf", "ThreeMFObjectSpec"),
    "ThreeMFPartSpec": ("harness.mesh.threemf", "ThreeMFPartSpec"),
    "ZColorBand": ("harness.mesh.threemf", "ZColorBand"),
    "build_model_settings_xml": ("harness.mesh.threemf", "build_model_settings_xml"),
    "inject_bambu_3mf_metadata": ("harness.mesh.threemf", "inject_bambu_3mf_metadata"),
    "inject_model_into_template": ("harness.mesh.threemf", "inject_model_into_template"),
    "is_safe_zip_member": ("harness.mesh.threemf", "is_safe_zip_member"),
    "safe_xml_fromstring": ("harness.mesh.threemf", "safe_xml_fromstring"),
    "stl_to_3mf_model_xml": ("harness.mesh.threemf", "stl_to_3mf_model_xml"),
    "translate_3mf_to_plate_frame": ("harness.mesh.threemf", "translate_3mf_to_plate_frame"),
    "write_bambu_3mf": ("harness.mesh.threemf", "write_bambu_3mf"),
}

__all__ = [
    "CHUNK_TYPE_BIN",
    "CHUNK_TYPE_JSON",
    "GLB_MAGIC",
    "GLB_VERSION",
    "HARNESS_AMS_OVERRIDES_ENTRY",
    "MAX_XML_BYTES",
    "NON_DESIGN_STEP_FILENAME",
    "THREEMF_BAMBU_NS",
    "THREEMF_CORE_NS",
    "THREEMF_PRODUCTION_NS",
    "AmsSlotOverride",
    "IterationExportBundle",
    "MeshExportResult",
    "PlateSpec",
    "ThreeMFObjectSpec",
    "ThreeMFPartSpec",
    "ZColorBand",
    "apply_z_band_colors_to_mesh",
    "boolean_merge_with_interfaces",
    "brep_to_manifold",
    "build_manifold_safe",
    "build_manifold_with_repair",
    "build_model_settings_xml",
    "cad_to_gltf_normals",
    "cad_to_gltf_points",
    "compute_creased_vertices_and_normals",
    "compute_vertex_normals_from_tris",
    "cross_section_to_shapely",
    "export_mesh_iteration_artifacts",
    "fill_triangular_pinholes",
    "gltf_to_cad_points",
    "hex_to_rgba_float",
    "inject_bambu_3mf_metadata",
    "inject_model_into_template",
    "is_safe_zip_member",
    "iter_polygons",
    "load_mesh_cad_mm",
    "load_mesh_file",
    "manifold_to_trimesh",
    "morphological_thin_overlay",
    "morphological_thin_regions",
    "normalize_glb",
    "read_glb_extras",
    "read_glb_json",
    "safe_xml_fromstring",
    "slice_plane_to_shapely",
    "stl_to_3mf_model_xml",
    "translate_3mf_to_plate_frame",
    "write_bambu_3mf",
    "write_glb_from_cad_arrays",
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
