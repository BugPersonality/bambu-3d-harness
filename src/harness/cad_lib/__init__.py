"""Track A parametric CAD library and deterministic artifact exporters for 3d-harness.

Uses PEP 562 lazy attribute loading so importing lightweight submodules such as
``harness.cad_lib.profiles`` never pulls in native ``build123d`` / ``OCP`` / ``trimesh``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from harness.cad_lib.coupons import (
        P2S_CLEARANCE_STEPS_MM,
        P2S_GAUGE_PIN_DIAMETER_MM,
        P2S_NOMINAL_HOLES_MM,
        P2S_WALL_STEPS_MM,
        build_fit_test_coupon,
        build_p2s_calibration_coupon,
    )
    from harness.cad_lib.export import (
        BRepTessellation,
        ExportResult,
        cad_to_gltf_normals,
        cad_to_gltf_points,
        compute_file_sha256,
        export_iteration_artifacts,
        gltf_to_cad_points,
        load_mesh_file,
        normalize_glb,
        read_glb_extras,
        read_glb_json,
        tessellate_brep_shape,
        write_glb_from_cad_arrays,
    )
    from harness.cad_lib.inserts import (
        HeatSetInsertSpec,
        InsertSize,
        get_insert_spec,
        heat_set_insert_boss,
        heat_set_insert_pocket,
    )
    from harness.cad_lib.joints import (
        SnapFitResult,
        alignment_pin,
        alignment_socket,
        alignment_socket_diameter,
        apply_bottom_chamfer,
        cantilever_snap_fit,
        dovetail_slot,
        dovetail_tenon,
    )
    from harness.cad_lib.magnets import (
        CaptiveMagnetPocket,
        magnet_bar_pocket,
        magnet_pocket_captive,
        magnet_pocket_press_fit,
    )
    from harness.cad_lib.profiles import (
        BUILD_VOLUME_MM,
        CUTTER_EXCLUSION_ZONE_MM,
        MESH_DEFLECTION_MM,
        NOZZLE_DIAMETER_MM,
        SAFE_AMS_ENVELOPE_MM,
        default_calibration_profile,
        get_ams_slot_config,
        get_bridge_limit_mm,
        get_clearance,
        get_default_ams_slot,
        get_material_calibration,
        get_min_wall_mm,
        get_overhang_thresholds,
        has_incompatible_monolithic_materials,
        load_calibration_profile,
        normalize_material_id,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # coupons
    "P2S_CLEARANCE_STEPS_MM": ("harness.cad_lib.coupons", "P2S_CLEARANCE_STEPS_MM"),
    "P2S_GAUGE_PIN_DIAMETER_MM": ("harness.cad_lib.coupons", "P2S_GAUGE_PIN_DIAMETER_MM"),
    "P2S_NOMINAL_HOLES_MM": ("harness.cad_lib.coupons", "P2S_NOMINAL_HOLES_MM"),
    "P2S_WALL_STEPS_MM": ("harness.cad_lib.coupons", "P2S_WALL_STEPS_MM"),
    "build_fit_test_coupon": ("harness.cad_lib.coupons", "build_fit_test_coupon"),
    "build_p2s_calibration_coupon": ("harness.cad_lib.coupons", "build_p2s_calibration_coupon"),
    # export
    "BRepTessellation": ("harness.cad_lib.export", "BRepTessellation"),
    "ExportResult": ("harness.cad_lib.export", "ExportResult"),
    "cad_to_gltf_normals": ("harness.cad_lib.export", "cad_to_gltf_normals"),
    "cad_to_gltf_points": ("harness.cad_lib.export", "cad_to_gltf_points"),
    "compute_file_sha256": ("harness.cad_lib.export", "compute_file_sha256"),
    "export_iteration_artifacts": ("harness.cad_lib.export", "export_iteration_artifacts"),
    "gltf_to_cad_points": ("harness.cad_lib.export", "gltf_to_cad_points"),
    "load_mesh_file": ("harness.cad_lib.export", "load_mesh_file"),
    "normalize_glb": ("harness.cad_lib.export", "normalize_glb"),
    "read_glb_extras": ("harness.cad_lib.export", "read_glb_extras"),
    "read_glb_json": ("harness.cad_lib.export", "read_glb_json"),
    "tessellate_brep_shape": ("harness.cad_lib.export", "tessellate_brep_shape"),
    "write_glb_from_cad_arrays": ("harness.cad_lib.export", "write_glb_from_cad_arrays"),
    # inserts
    "HeatSetInsertSpec": ("harness.cad_lib.inserts", "HeatSetInsertSpec"),
    "InsertSize": ("harness.cad_lib.inserts", "InsertSize"),
    "get_insert_spec": ("harness.cad_lib.inserts", "get_insert_spec"),
    "heat_set_insert_boss": ("harness.cad_lib.inserts", "heat_set_insert_boss"),
    "heat_set_insert_pocket": ("harness.cad_lib.inserts", "heat_set_insert_pocket"),
    # joints
    "SnapFitResult": ("harness.cad_lib.joints", "SnapFitResult"),
    "alignment_pin": ("harness.cad_lib.joints", "alignment_pin"),
    "alignment_socket": ("harness.cad_lib.joints", "alignment_socket"),
    "alignment_socket_diameter": ("harness.cad_lib.joints", "alignment_socket_diameter"),
    "apply_bottom_chamfer": ("harness.cad_lib.joints", "apply_bottom_chamfer"),
    "cantilever_snap_fit": ("harness.cad_lib.joints", "cantilever_snap_fit"),
    "dovetail_slot": ("harness.cad_lib.joints", "dovetail_slot"),
    "dovetail_tenon": ("harness.cad_lib.joints", "dovetail_tenon"),
    # magnets
    "CaptiveMagnetPocket": ("harness.cad_lib.magnets", "CaptiveMagnetPocket"),
    "magnet_bar_pocket": ("harness.cad_lib.magnets", "magnet_bar_pocket"),
    "magnet_pocket_captive": ("harness.cad_lib.magnets", "magnet_pocket_captive"),
    "magnet_pocket_press_fit": ("harness.cad_lib.magnets", "magnet_pocket_press_fit"),
    # profiles
    "BUILD_VOLUME_MM": ("harness.cad_lib.profiles", "BUILD_VOLUME_MM"),
    "CUTTER_EXCLUSION_ZONE_MM": ("harness.cad_lib.profiles", "CUTTER_EXCLUSION_ZONE_MM"),
    "MESH_DEFLECTION_MM": ("harness.cad_lib.profiles", "MESH_DEFLECTION_MM"),
    "NOZZLE_DIAMETER_MM": ("harness.cad_lib.profiles", "NOZZLE_DIAMETER_MM"),
    "SAFE_AMS_ENVELOPE_MM": ("harness.cad_lib.profiles", "SAFE_AMS_ENVELOPE_MM"),
    "default_calibration_profile": ("harness.cad_lib.profiles", "default_calibration_profile"),
    "get_ams_slot_config": ("harness.cad_lib.profiles", "get_ams_slot_config"),
    "get_bridge_limit_mm": ("harness.cad_lib.profiles", "get_bridge_limit_mm"),
    "get_clearance": ("harness.cad_lib.profiles", "get_clearance"),
    "get_default_ams_slot": ("harness.cad_lib.profiles", "get_default_ams_slot"),
    "get_material_calibration": ("harness.cad_lib.profiles", "get_material_calibration"),
    "get_min_wall_mm": ("harness.cad_lib.profiles", "get_min_wall_mm"),
    "get_overhang_thresholds": ("harness.cad_lib.profiles", "get_overhang_thresholds"),
    "has_incompatible_monolithic_materials": (
        "harness.cad_lib.profiles",
        "has_incompatible_monolithic_materials",
    ),
    "load_calibration_profile": ("harness.cad_lib.profiles", "load_calibration_profile"),
    "normalize_material_id": ("harness.cad_lib.profiles", "normalize_material_id"),
}

__all__ = [
    "BUILD_VOLUME_MM",
    "CUTTER_EXCLUSION_ZONE_MM",
    "MESH_DEFLECTION_MM",
    "NOZZLE_DIAMETER_MM",
    "P2S_CLEARANCE_STEPS_MM",
    "P2S_GAUGE_PIN_DIAMETER_MM",
    "P2S_NOMINAL_HOLES_MM",
    "P2S_WALL_STEPS_MM",
    "SAFE_AMS_ENVELOPE_MM",
    "BRepTessellation",
    "CaptiveMagnetPocket",
    "ExportResult",
    "HeatSetInsertSpec",
    "InsertSize",
    "SnapFitResult",
    "alignment_pin",
    "alignment_socket",
    "alignment_socket_diameter",
    "apply_bottom_chamfer",
    "build_fit_test_coupon",
    "build_p2s_calibration_coupon",
    "cad_to_gltf_normals",
    "cad_to_gltf_points",
    "cantilever_snap_fit",
    "compute_file_sha256",
    "default_calibration_profile",
    "dovetail_slot",
    "dovetail_tenon",
    "export_iteration_artifacts",
    "get_ams_slot_config",
    "get_bridge_limit_mm",
    "get_clearance",
    "get_default_ams_slot",
    "get_insert_spec",
    "get_material_calibration",
    "get_min_wall_mm",
    "get_overhang_thresholds",
    "gltf_to_cad_points",
    "has_incompatible_monolithic_materials",
    "heat_set_insert_boss",
    "heat_set_insert_pocket",
    "load_calibration_profile",
    "load_mesh_file",
    "magnet_bar_pocket",
    "magnet_pocket_captive",
    "magnet_pocket_press_fit",
    "normalize_glb",
    "normalize_material_id",
    "read_glb_extras",
    "read_glb_json",
    "tessellate_brep_shape",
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
