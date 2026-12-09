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
- `boolean_merge_with_interfaces` (`harness.mesh`): merges precision `build123d` mounting pads/pockets (tessellated at `0.015 mm` deflection) onto an organic or TopOpt `manifold3d.Manifold` with guaranteed-`watertight` booleans — never import dense organic STLs into OCCT.
- `build_cad_iteration` natively accepts a `manifold3d.Manifold` returned directly from `build_part()` (and `export_mesh_iteration_artifacts` / `normalize_glb` export Z-up mm `model.stl`, Bambu `model.3mf`, and Y-up m `preview.glb`).

## 3. Keyed Color-Split Pin Recipe (AMS Flush Saver)

When multi-color swaps exceed `ams_flush_warn_ratio` in `workshop/printer-calibration.json`:

1. Split along a clean planar cut via `organic_solid.split_by_plane((0, 0, 1), z_split)`.
2. Place 2 asymmetric alignment pin coordinates inside thick core regions (`>= 3.0 mm` radial wall around each `Ø4.0–6.0 mm` socket) so halves cannot assemble backward.
3. Build `alignment_pin` and `alignment_socket` (`fit="snug"`) from `harness.cad_lib.joints`, tessellate at `0.015 mm` deflection, and apply `manifold3d` booleans (subtract sockets from both halves with separate printed pins, or union pins onto one half and subtract sockets from the other).
4. Seat each split half flat on its cut face (`Z_min = 0.0`) so neither requires underside supports, then export multi-body `model.3mf` (per-part AMS slot metadata) and `preview.glb`.
