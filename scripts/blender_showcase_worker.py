#!/usr/bin/env python3
"""Clean-room Blender 4.x/5.x Cycles + AgX showcase & exploded-view worker script.

Invoked strictly by :func:`harness.render.blender_showcase.render_blender_showcase` via:

    blender --background --factory-startup --python-exit-code 1 \\
        --python scripts/blender_showcase_worker.py -- --config <showcase_config.json>

Design invariants:
- Reads one pre-resolved ``showcase_config.json`` (zero CLI string parsing for parts).
- Preserves exact CAD coordinates (``preserve_coords=True``): never silently centers or
  re-grounds parts; applies only the resolved 4x4 transform matrix (scaled mm -> m).
- Applies dual-axis camera framing directly from ``config["camera"]`` with matching
  ``sensor_fit`` (``HORIZONTAL`` or ``VERTICAL``).
- Composites the Cycles Shadow Catcher pass in **scene-linear** space before ``AgX``
  display tonemapping so shadows stay clean without double-gamma washout.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

MM_TO_M: float = 0.001

_MATERIAL_PRESETS: dict[str, dict[str, float]] = {
    "pla_satin": {"roughness": 0.36, "metallic": 0.0, "coat_weight": 0.15, "ior": 1.46},
    "petg_cf_matte": {"roughness": 0.62, "metallic": 0.05, "coat_weight": 0.02, "ior": 1.50},
    "metal_brushed": {"roughness": 0.28, "metallic": 0.92, "coat_weight": 0.0, "ior": 1.50},
    "rubber_dark": {"roughness": 0.78, "metallic": 0.0, "coat_weight": 0.0, "ior": 1.52},
    "glass_clear": {"roughness": 0.06, "metallic": 0.0, "coat_weight": 0.2, "ior": 1.49},
}


def parse_worker_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments appearing after Blender's ``--`` separator."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        raw = raw[raw.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="Clean-room Blender Cycles+AgX showcase worker")
    parser.add_argument("--config", required=True, help="Path to resolved showcase_config.json")
    parser.add_argument("--scene", type=Path, help="Save an editable scene beside the render")
    return parser.parse_args(raw)


def _clear_scene(bpy: Any) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _configure_cycles_and_agx(bpy: Any, cfg: dict[str, Any]) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(cfg["samples"])
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4

    requested_device = str(cfg.get("device", "AUTO")).upper()
    if requested_device == "CPU":
        scene.cycles.device = "CPU"
    else:
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            backend_order = (
                [requested_device]
                if requested_device in {"METAL", "CUDA", "OPTIX"}
                else ["METAL", "OPTIX", "CUDA"]
            )
            enabled_gpu = False
            for backend in backend_order:
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                    gpu_devs = [d for d in prefs.devices if d.type == backend]
                    if gpu_devs:
                        for d in prefs.devices:
                            d.use = d.type == backend
                        scene.cycles.device = "GPU"
                        enabled_gpu = True
                        break
                except Exception:
                    continue
            if not enabled_gpu:
                scene.cycles.device = "CPU"
        except Exception:
            scene.cycles.device = "CPU"

    scene.render.resolution_x = int(cfg["width"])
    scene.render.resolution_y = int(cfg["height"])
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    # AgX color management (with safe fallback to Filmic if host Blender build lacks AgX)
    scene.view_settings.view_transform = "AgX"
    if scene.view_settings.view_transform != "AgX":
        for fallback in ("Filmic", "Standard"):
            try:
                scene.view_settings.view_transform = fallback
                break
            except Exception:
                continue
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


def _build_principled_material(
    bpy: Any,
    name: str,
    linear_rgb: list[float],
    preset: str,
) -> Any:
    mat = bpy.data.materials.new(name=f"mat_{name}")
    if mat.node_tree is None:
        mat.use_nodes = True
    mat.diffuse_color = (*linear_rgb, 1.0)
    nodes = mat.node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")

    params = _MATERIAL_PRESETS.get(preset, _MATERIAL_PRESETS["pla_satin"])
    bsdf.inputs["Base Color"].default_value = (
        float(linear_rgb[0]),
        float(linear_rgb[1]),
        float(linear_rgb[2]),
        1.0,
    )
    bsdf.inputs["Roughness"].default_value = float(params["roughness"])
    bsdf.inputs["Metallic"].default_value = float(params["metallic"])
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = float(params["ior"])
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(params["coat_weight"])
    if preset == "glass_clear" and "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.92
    return mat


def _import_mesh_objects(bpy: Any, mesh_path: Path) -> list[Any]:
    before = set(bpy.data.objects)
    suffix = mesh_path.suffix.lower()
    if suffix == ".stl":
        if hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=str(mesh_path))
        else:
            bpy.ops.import_mesh.stl(filepath=str(mesh_path))
    elif suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(mesh_path))
    elif suffix == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(mesh_path))
        else:
            bpy.ops.import_scene.obj(filepath=str(mesh_path))
    else:
        raise ValueError(f"Unsupported showcase mesh format: {mesh_path.suffix}")
    after = [obj for obj in bpy.data.objects if obj not in before]
    return [obj for obj in after if obj.type == "MESH"]


def _matrix_mm_to_blender(
    mathutils: Any, matrix_4x4_mm: list[list[float]], *, from_mm: bool
) -> Any:
    """Convert resolved CAD mm 4x4 matrix to Blender meter-space Matrix."""
    mat = mathutils.Matrix(matrix_4x4_mm)
    # Translation column is always converted from CAD mm to Blender meters
    mat[0][3] *= MM_TO_M
    mat[1][3] *= MM_TO_M
    mat[2][3] *= MM_TO_M
    if from_mm:
        # Imported STL/OBJ vertices are in mm -> apply uniform 0.001 scale on right
        unit_scale = mathutils.Matrix.Scale(MM_TO_M, 4)
        return mat @ unit_scale
    return mat


def _add_parts(bpy: Any, mathutils: Any, cfg: dict[str, Any]) -> None:
    for part in cfg["parts"]:
        mesh_path = Path(part["mesh_path"])
        if not mesh_path.is_file():
            raise FileNotFoundError(f"Showcase mesh file not found: {mesh_path}")
        imported = _import_mesh_objects(bpy, mesh_path)
        if not imported:
            raise RuntimeError(f"Blender imported zero mesh objects from {mesh_path}")

        from_mm = mesh_path.suffix.lower() not in {".glb", ".gltf"}
        world_mat = _matrix_mm_to_blender(mathutils, part["matrix_4x4_mm"], from_mm=from_mm)
        material = _build_principled_material(
            bpy,
            str(part["name"]),
            list(part["color_linear_rgb"]),
            str(part.get("material_preset", "pla_satin")),
        )

        for idx, obj in enumerate(imported):
            obj.name = str(part["name"]) if idx == 0 else f"{part['name']}_{idx}"
            # Preserve exact CAD coordinates: never auto-ground or recenter!
            if bool(part.get("preserve_coords", True)):
                obj.matrix_world = world_mat @ obj.matrix_world
            else:
                obj.matrix_world = world_mat
            if obj.data.materials:
                obj.data.materials[0] = material
            else:
                obj.data.materials.append(material)


def _setup_studio_lighting_and_shadow_catcher(
    bpy: Any, mathutils: Any, cfg: dict[str, Any]
) -> None:
    scene = bpy.context.scene
    bmin = [float(v) * MM_TO_M for v in cfg["scene_bbox_min_mm"]]
    bmax = [float(v) * MM_TO_M for v in cfg["scene_bbox_max_mm"]]
    center = mathutils.Vector(
        (0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2]))
    )
    span = max(
        0.05,
        math.sqrt((bmax[0] - bmin[0]) ** 2 + (bmax[1] - bmin[1]) ** 2 + (bmax[2] - bmin[2]) ** 2),
    )

    # Shadow catcher studio floor at exact scene_min_z (never repositions parts)
    floor_z = float(cfg["shadow_catcher_z_mm"]) * MM_TO_M
    bpy.ops.mesh.primitive_plane_add(size=span * 12.0, location=(center.x, center.y, floor_z))
    floor = bpy.context.active_object
    floor.name = "showcase_shadow_catcher"
    floor.is_shadow_catcher = True

    # Soft neutral world ambient fill
    world = bpy.data.worlds.new("showcase_world")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg_node = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg_node is not None:
        bg_node.inputs[0].default_value = (0.75, 0.78, 0.82, 1.0)
        bg_node.inputs[1].default_value = 0.35

    # 3-point Cycles studio area lights scaled proportionally to scene span
    lights = [
        (
            "key_light",
            (center.x + span * 1.4, center.y - span * 1.2, center.z + span * 1.6),
            34.0 * span * span,
            span * 0.9,
            (1.0, 0.98, 0.95),
        ),
        (
            "fill_light",
            (center.x - span * 1.5, center.y - span * 0.8, center.z + span * 0.9),
            14.0 * span * span,
            span * 1.3,
            (0.90, 0.95, 1.0),
        ),
        (
            "rim_light",
            (center.x - span * 0.6, center.y + span * 1.6, center.z + span * 1.4),
            16.0 * span * span,
            span * 0.8,
            (1.0, 1.0, 1.0),
        ),
    ]
    for name, loc, energy, size, color in lights:
        light_data = bpy.data.lights.new(name=name, type="AREA")
        # Power follows distance squared, including for small parts such as clips.
        light_data.energy = float(energy)
        light_data.shape = "DISK"
        light_data.size = float(size)
        light_data.color = color
        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        # Keep the rim light from reflecting across the face of shallow reliefs.
        light_obj.visible_glossy = name != "rim_light"
        scene.collection.objects.link(light_obj)
        light_obj.location = mathutils.Vector(loc)
        direction = center - light_obj.location
        light_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _setup_linear_shadow_catcher_compositor(bpy: Any, cfg: dict[str, Any]) -> None:
    """Composite Shadow Catcher in scene-linear space before AgX display tonemapping."""
    scene = bpy.context.scene
    bpy.context.view_layer.cycles.use_pass_shadow_catcher = True
    # In 5.x the compositor is a node group and needs an explicit image output.
    grouped = hasattr(scene, "compositing_node_group")
    if grouped:
        tree = bpy.data.node_groups.new("ShowcaseCompositor", "CompositorNodeTree")
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        scene.compositing_node_group = tree
    else:
        scene.use_nodes = True
        tree = scene.node_tree

    nodes, links = tree.nodes, tree.links
    nodes.clear()
    layers = nodes.new("CompositorNodeRLayers")
    over = nodes.new("CompositorNodeAlphaOver")
    if grouped:
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.inputs["Factor"].default_value = 1.0
        base, ratio = mix.inputs["A"], mix.inputs["B"]
        shaded = mix.outputs["Result"]
        output = nodes.new("NodeGroupOutput")
    else:
        mix = nodes.new("CompositorNodeMixRGB")
        mix.inputs[0].default_value = 1.0
        base, ratio = mix.inputs[1], mix.inputs[2]
        shaded = mix.outputs[0]
        output = nodes.new("CompositorNodeComposite")

    mix.blend_type = "MULTIPLY"
    base.default_value = (*cfg["background_linear_rgb"], 1.0)
    links.new(layers.outputs["Shadow Catcher"], ratio)
    # Older Alpha Over versions expose two identically named Image sockets.
    background, foreground = (s for s in over.inputs if s.type == "RGBA" and s.enabled)
    links.new(shaded, background)
    links.new(layers.outputs["Image"], foreground)
    links.new(over.outputs[0], output.inputs[0])


def _setup_camera(bpy: Any, mathutils: Any, cfg: dict[str, Any]) -> None:
    scene = bpy.context.scene
    cam_cfg = cfg["camera"]
    cam_data = bpy.data.cameras.new(name="showcase_camera")
    cam_data.lens = float(cam_cfg["focal_length_mm"])
    cam_data.sensor_width = float(cam_cfg["sensor_width_mm"])
    cam_data.sensor_height = float(cam_cfg["sensor_width_mm"])
    cam_data.sensor_fit = str(cam_cfg["sensor_fit"])
    cam_data.clip_start = float(cam_cfg["clip_start_mm"]) * MM_TO_M
    cam_data.clip_end = float(cam_cfg["clip_end_mm"]) * MM_TO_M

    cam_obj = bpy.data.objects.new(name="showcase_camera", object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    loc = mathutils.Vector([float(v) * MM_TO_M for v in cam_cfg["location_mm"]])
    target = mathutils.Vector([float(v) * MM_TO_M for v in cam_cfg["target_mm"]])
    cam_obj.location = loc
    direction = target - loc
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj


def _save_scene(bpy: Any, path: Path, image: Path) -> None:
    """Keep parts editable in millimeters, with render helpers out of the way."""
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "MILLIMETERS"
    scene.render.filepath = "//" + image.name
    bpy.ops.object.select_all(action="DESELECT")
    for obj in scene.objects:
        if obj.type == "LIGHT" or obj.is_shadow_catcher:
            obj.hide_set(True)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_perspective = "CAMERA"
    # Never overwrite a scene that the owner may have edited since the render began.
    with TemporaryDirectory(dir=path.parent) as tmp:
        saved = Path(tmp) / path.name
        bpy.ops.wm.save_as_mainfile(filepath=str(saved), copy=True, relative_remap=False)
        path.hardlink_to(saved)


def run_worker(config_path: Path, scene_path: Path | None = None) -> Path:
    """Execute the Cycles + AgX showcase render inside Blender's Python interpreter."""
    import bpy  # type: ignore[import-not-found]
    import mathutils  # type: ignore[import-not-found]

    cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    out_image = Path(cfg["output_image_path"]).resolve()
    out_image.parent.mkdir(parents=True, exist_ok=True)

    _clear_scene(bpy)
    _configure_cycles_and_agx(bpy, cfg)
    _add_parts(bpy, mathutils, cfg)
    _setup_studio_lighting_and_shadow_catcher(bpy, mathutils, cfg)
    if bool(cfg.get("shadow_catcher_linear_compositing", True)):
        _setup_linear_shadow_catcher_compositor(bpy, cfg)
    _setup_camera(bpy, mathutils, cfg)

    bpy.context.scene.render.filepath = str(out_image)
    bpy.ops.render.render(write_still=True)
    if scene_path is not None:
        _save_scene(bpy, scene_path, out_image)
    return out_image


def main(argv: list[str] | None = None) -> int:
    args = parse_worker_args(argv)
    run_worker(Path(args.config).expanduser().resolve(), args.scene)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
