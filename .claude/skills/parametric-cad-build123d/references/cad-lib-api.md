# `harness.cad_lib` & `harness.mesh` Conventions, Gotchas & Sandbox Allowlist

Inspect exact Python signatures and defaults directly in `src/harness/cad_lib/*.py` and `src/harness/mesh/*.py`; numeric tolerances live solely in `workshop/printer-calibration.json`.

## 1. Module Map

- **`harness.cad_lib.profiles`:** `load_calibration_profile`, `get_clearance`, `get_min_wall_mm`, `get_overhang_thresholds`, `get_bridge_limit_mm`, `has_incompatible_monolithic_materials`.
- **`harness.cad_lib.joints`:** `alignment_pin`, `alignment_socket`, `alignment_socket_diameter`, `dovetail_tenon`, `dovetail_slot`, `cantilever_snap_fit`, `apply_bottom_chamfer`.
- **`harness.cad_lib.inserts`:** `get_insert_spec`, `heat_set_insert_pocket`, `heat_set_insert_boss` (CNC Kitchen / Ruthex M2–M5; raises `ValueError` if radial wall is below safe floor).
- **`harness.cad_lib.magnets`:** `magnet_pocket_press_fit`, `magnet_pocket_captive`, `magnet_bar_pocket`.
- **`harness.cad_lib.coupons`:** `build_p2s_calibration_coupon`, `build_fit_test_coupon`.
- **`harness.cad_lib.export`:** `export_iteration_artifacts` (Z-up mm `.step`/`.stl`/`.3mf` + Y-up m `preview.glb` with `asset.extras.brep_faces`).
- **`harness.mesh`:** `boolean_merge_with_interfaces`, `load_mesh_cad_mm`, `build_manifold_with_repair`, `export_mesh_iteration_artifacts`, `normalize_glb` (lightweight mesh/manifold pipeline with zero OCCT/scipy/TopOpt solver overhead).

## 2. Non-Obvious Geometric Conventions & Gotchas

- **Subtractive Cutter Origin (`Z = 0.0` mouth + `0.5 mm` overshoot):** `alignment_socket`, `heat_set_insert_pocket`, `magnet_pocket_press_fit`, and `magnet_bar_pocket` place their mating mouth at **`Z = 0.0`**, extend downward into `-Z`, and overshoot **`+0.5 mm`** above `Z = 0.0` to avoid coplanar OCCT boolean failures. Place them directly on a top face with `bd.Pos(x, y, face_z) * cutter`.
- **Dovetail Orientation:** `dovetail_tenon` and `dovetail_slot` slide along **Y** (centered in XY, base at `Z = 0.0`), with perpendicular flank clearance and bottom/end overshoot built into `dovetail_slot`.
- **`apply_bottom_chamfer` Argument Name:** Pass the chamfer length via keyword **`chamfer_mm=`**. Automatically clamps to safe height and retries scaled radii if tight corners reject OCCT chamfer.
- **`build_fit_test_coupon` Argument Name:** Accepts **`crop_bbox_mm=(xmin, ymin, zmin, xmax, ymax, zmax)`**; raises `ValueError` if the crop box does not intersect geometry.
- **`cantilever_snap_fit` Orientation & Material:** Always keep `orientation="xy"` so tensile bending stress runs along continuous XY extrusions instead of weak Z layer lines. Inspect returned `SnapFitResult` (`.part`, `.estimated_strain_pct`, `.xy_oriented`, `.warnings`); avoid thin snap-fits in brittle PETG-CF.
- **`magnet_pocket_captive` Return Shape:** Returns `CaptiveMagnetPocket` (`.cutter`, `.pause_z_offset_from_top_mm`); requires `top_skin_mm >= 0.4` for `M400 U1` pause-print magnet drops using snug XY clearance.

## 3. CAD Sandbox Allowlist (`src/harness/cad_sandbox.py`)

`build_cad_iteration` runs static AST allowlisting + runtime `sys.addaudithook` isolation before committing `model.py`:
- **Permitted `harness` submodules:** strictly `harness.cad_lib`, `harness.config`, `harness.contracts`, and `harness.mesh`. Never import `harness.topopt` in `model.py` — import `boolean_merge_with_interfaces` from `harness.mesh`.
- **Permitted third-party roots:** `build123d`, `bd_warehouse`, `manifold3d`, `trimesh`, `shapely`, `numpy`, `scipy` (except `scipy.io`), `OCP`, `PIL`, `pygltflib`, `ezdxf`, `svgpathtools`, `library` (plus pure stdlib math/collections/dataclasses/json/pathlib/re/typing).
- **Blocked fail-closed:** `eval`/`exec`/`compile`, reflection dunders, wildcard imports outside `build123d`/`math`, relative imports, and `os`/`sys`/`subprocess`/`socket`/`open`/`shutil`/network/keyring modules.
