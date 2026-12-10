# Hybrid `manifold3d` & Color-Split Pipeline Reference

## 1. EU-Compliant Track B External Provider Matrix

| Stage | External / Host Tool | EU Status | Notes |
| :--- | :--- | :---: | :--- |
| 2D Concept + 4-View | `generate_image` / `FLUX.2` / `FLUX Kontext` | Allowed | Neutral gray background, flat lighting, orthographic Front/Back/Left/Right |
| Image-to-3D Primary | `fal.ai` **Rodin v2.5** | Allowed | Clean sculpted silhouette |
| Image-to-3D Open | `fal.ai` **TRELLIS.2** | Allowed (MIT) | Fast permissive open-weights option |
| Optional Repair/Split | **Meshy API v2** | Allowed | Optional print-repair / auto-split |
| Heavy Mesh Remesh | Headless **Blender CLI** | Allowed | Voxel Remesh (`0.15–0.25 mm`) if raw mesh fails manifold repair |
| Tencent Hunyuan3D 2.0/2.1 | **PROHIBITED** | **FORBIDDEN** | Community License bans EU, UK, and South Korea |

## 2. Built-In `harness.mesh` Bridge (No Manual Boilerplate)

Instead of hand-coding Y-up rotation matrices or raw `trimesh`/`manifold3d` glue, use the sandbox-allowlisted helpers in `src/harness/mesh/`:

- `load_mesh_cad_mm` (`harness.mesh.io`): loads mesh files in CAD Z-up millimeters (`cad_to_gltf_points` / `gltf_to_cad_points` handle Y-up ↔ Z-up transforms).
- `build_manifold_with_repair` (`harness.mesh.slicing`): pinhole-fills and converts meshes into verified `manifold3d.Manifold` solids.
- `brep_to_manifold` & `boolean_merge_with_interfaces` (`harness.mesh`): tessellates precision `build123d` pads/pockets/closures cleanly and executes guaranteed-`watertight` booleans onto an organic or TopOpt `manifold3d.Manifold` — never import dense organic STLs into OCCT.
- `write_bambu_3mf` & `export_mesh_iteration_artifacts` / `normalize_glb`: export XY-centered Z-up mm `model.stl`, multi-part/multi-extruder Bambu `model.3mf` (with Z-band color swaps), and creased-normal (`35°`) Y-up m `preview.glb`. `build_cad_iteration` natively accepts a `manifold3d.Manifold` from `build_part()` or multi-plate `build_bundle()`.

## 3. Keyed Color-Split Bar (AMS Flush Saver)

When multi-color swaps would breach `ams_flush_warn_ratio` in `workshop/printer-calibration.json`:

- **Split along natural planar color boundaries** (horizontal, vertical, or feature plane via `split_by_plane`) so each body holds a single clean color or low-swap Z-band.
- **Orient every cut face flat at `Z_min = 0.0`** (XY-centered on `(0, 0)`) so pieces print support-free with crisp mating seams.
- **Key halves poke-yoke:** Place at least 2 asymmetric `alignment_pin` / `alignment_socket` joints (`harness.cad_lib.joints`, `fit="snug"`) inside thick core walls via `manifold3d` booleans so halves align unambiguously and cannot assemble backward.
- **Export unified preview:** Emit multi-body `model.3mf` (per-part AMS slots via `write_bambu_3mf`) and an assembled `assembly.glb` via `build_bundle()` so the user inspects the finished multicolor look in `3D Studio`.
