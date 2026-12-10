# `harness.cad_lib` & `harness.mesh` Conventions, Gotchas & Sandbox Allowlist

Inspect exact Python signatures and defaults directly in `src/harness/cad_lib/*.py` and `src/harness/mesh/*.py`; numeric tolerances live solely in `workshop/printer-calibration.json`.

## 1. Module Map

- **`harness.cad_lib.profiles`:** `load_calibration_profile`, `get_clearance`, `get_min_wall_mm`, `get_overhang_thresholds`, `get_bridge_limit_mm`, `has_incompatible_monolithic_materials`.
- **`harness.cad_lib.joints`:** `alignment_pin`, `alignment_socket`, `alignment_socket_diameter`, `dovetail_tenon`, `dovetail_slot`, `cantilever_snap_fit`, `apply_bottom_chamfer`, `safe_edge_radius`.
- **`harness.cad_lib.closures`:** `bayonet_cap`, `bayonet_housing_cutters` (self-supporting `<= 43°` ramps, clipped tactile detents, grip flutes, calibrated clearances), `cantilever_snap_fit_catch` (mating undercut catch pairing with `joints.cantilever_snap_fit`).
- **`harness.cad_lib.mounts`:** `keyhole_mount_cutter` (`43°` blind roof, zero horizontal bridge fail), `teardrop_bore`, `gothic_vault_profile`.
- **`harness.cad_lib.plate`:** `pack_plate_2d` (packs multi-part plates centered on `(0, 0)` within P2S bounds, clear of the front-left cutter zone), `validate_print_by_object_clearance` (checks real P2S `72 mm` toolhead clearance radius and `32.5 mm` rod height).
- **`harness.cad_lib.inserts`:** `get_insert_spec`, `heat_set_insert_pocket`, `heat_set_insert_boss` (CNC Kitchen / Ruthex M2–M5; raises `ValueError` below safe radial wall floor).
- **`harness.cad_lib.magnets`:** `magnet_pocket_press_fit`, `magnet_pocket_captive`, `magnet_bar_pocket`.
- **`harness.cad_lib.coupons`:** `build_p2s_calibration_coupon`, `build_fit_test_coupon`.
- **`harness.cad_lib.export`:** `export_iteration_artifacts` (defaults `center_xy=True` to `[-128, +128] mm`, Z-up mm `.step`/`.stl`/`.3mf` + Y-up m `preview.glb` with `asset.extras.brep_faces`), `PlateSpec`, `IterationExportBundle`, and `build_bundle()` hook (exports `model.*`, `preview.glb`, `assembly.*`, and `plates/<name>/*` without clobbering custom multi-color GLBs).
- **`harness.mesh`:** `boolean_merge_with_interfaces`, `brep_to_manifold`, `write_bambu_3mf` (multi-part / composite multi-extruder OPC 3MF + Z-band color swaps; fails closed on monolithic PLA + PETG-CF), `load_mesh_cad_mm`, `build_manifold_with_repair`, `export_mesh_iteration_artifacts` (creased normals `35°` by default), `normalize_glb`.

## 2. Non-Obvious Geometric Conventions & Gotchas

- **Canonical XY Centering (`center_xy=True`):** Exporters default to centering geometry at `(0, 0)` inside `[-128, +128] mm` with `Z_min = 0.0` (matching `3D Studio` and `geometry_checks.py`); `run_slicer_qa` shifts temporary slicing inputs by `(+128, +128, 0)` into Bambu Studio's `[0, 256]` frame automatically.
- **Subtractive Cutter Origin (`Z = 0.0` mouth + `0.5 mm` overshoot):** `alignment_socket`, `heat_set_insert_pocket`, `magnet_pocket_press_fit`, and `magnet_bar_pocket` place their mating mouth at **`Z = 0.0`**, extend downward into `-Z`, and overshoot **`+0.5 mm`** above `Z = 0.0` to avoid coplanar OCCT boolean failures. Place them directly on a top face with `bd.Pos(x, y, face_z) * cutter`.
- **Dovetail Orientation:** `dovetail_tenon` and `dovetail_slot` slide along **Y** (centered in XY, base at `Z = 0.0`), with perpendicular flank clearance and bottom/end overshoot built into `dovetail_slot`.
- **`apply_bottom_chamfer` Argument Name:** Pass the chamfer length via keyword **`chamfer_mm=`**. Automatically clamps to safe height and retries scaled radii if tight corners reject OCCT chamfer. Use `safe_edge_radius(edge)` before applying tight fillets.
- **`build_fit_test_coupon` Argument Name:** Accepts **`crop_bbox_mm=(xmin, ymin, zmin, xmax, ymax, zmax)`**; raises `ValueError` if the crop box does not intersect geometry.
- **`cantilever_snap_fit` Orientation & Material:** Always keep `orientation="xy"` so tensile bending stress runs along continuous XY extrusions instead of weak Z layer lines; pair with `cantilever_snap_fit_catch`. Inspect returned `SnapFitResult` (`.part`, `.estimated_strain_pct`, `.xy_oriented`, `.warnings`); avoid thin snap-fits in brittle PETG-CF.
- **`magnet_pocket_captive` Return Shape:** Returns `CaptiveMagnetPocket` (`.cutter`, `.pause_z_offset_from_top_mm`); requires `top_skin_mm >= 0.4` for `M400 U1` pause-print magnet drops using snug XY clearance.

## 3. CAD Sandbox Allowlist (`src/harness/cad_sandbox.py`)

`build_cad_iteration` runs static AST allowlisting + runtime `sys.addaudithook` isolation before committing `model.py`:
- **Permitted `harness` submodules:** strictly `harness.cad_lib`, `harness.config`, `harness.contracts`, and `harness.mesh`. Never import `harness.topopt` in `model.py` — import `boolean_merge_with_interfaces` from `harness.mesh`.
- **Shared Project Helpers & Cross-Project Copy:** Place reusable project modules in `projects/<id>/shared/` (auto-added to `PYTHONPATH` after AST validation — never hack `import sys`), and use `copy_script_from` in `build_cad_iteration` to clone an existing iteration cleanly.
- **Permitted third-party roots:** `build123d`, `bd_warehouse`, `manifold3d`, `trimesh`, `shapely`, `numpy`, `scipy` (except `scipy.io`), `OCP`, `PIL`, `pygltflib`, `ezdxf`, `svgpathtools`, `library` (plus pure stdlib math/collections/dataclasses/json/pathlib/re/typing).
- **Blocked fail-closed:** `eval`/`exec`/`compile`, reflection dunders, wildcard imports outside `build123d`/`math`, relative imports, and `os`/`sys`/`subprocess`/`socket`/`open`/`shutil`/network/keyring modules.
