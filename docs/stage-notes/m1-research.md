# Stage M1 — Deep Stage Research & Engineering Decisions

> **Date:** 2026-12-09  
> **Role:** `cad-qa-worker` (Stage M1: Track A CAD, Native OCCT→GLB, Tier 1 Geometry QA, Tier 2 Bambu Slicer CLI)  
> **Host:** macOS 26.6.2, Apple M5 Pro (`arm64`), Python `3.12.12` (`.venv` via `uv`)

---

## 1. Live OCCT Triangulation & `brep_faces` Mapping (`build123d==0.14.0` / `OCP==8.0.1.1.0`)

Empirically verified on multi-face `build123d` solids containing planar faces, cylindrical through-holes, conical chamfers, and toroidal fillets:

1. **Tessellation & Analytical Normals:**
   - `BRepMesh_IncrementalMesh(shape.wrapped, linear_deflection=0.015, isRelative=False, angular_deflection=0.05, isInParallel=True).Perform()` tessellates each topological face in native C++.
   - Calling `BRepLib.EnsureNormalConsistency_s(shape.wrapped)` immediately after meshing populates per-node analytical surface normals on `Poly_Triangulation` (`tri.HasNormals() == True`), already oriented outward for both `TopAbs_FORWARD` and `TopAbs_REVERSED` faces (verified `dot = +1.000` on all 8 faces including reversed inner holes and planar bottom faces).
   - For triangle winding order, extract `(n1, n2, n3) = tri.Triangle(j).Get()` (1-based OCCT node indices) and swap `(n2, n3)` whenever `flip = (face.wrapped.Orientation() == TopAbs_REVERSED) ^ trsf.IsNegative()`. Verified `0` inverted planar faces and exact signed mesh volume matching `part.volume` (`5714.80` vs `5714.77 mm³`).
   - Apply `trsf` rotation to `tri.Normal(k)` and perform a defensive dot-product alignment check against the face triangle normal to handle arbitrary OCCT `TopLoc_Location` transforms.
2. **Per-Face Metadata (`BRepFaceMeta`):**
   - Keep vertices un-welded across topological face seams (preserving crisp crease normals and exact 0-based inclusive triangle ranges `[first_tri, last_tri]`).
   - `geom_type`: `face.geom_type.name` (`"PLANE"`, `"CYLINDER"`, `"CONE"`, `"TORUS"`, `"SPHERE"`, `"BSPLINE"`, etc.).
   - `center_cad_mm`: `face.center()`, with `normal_cad` queried at `face.position_at(0.5, 0.5)` (falling back to `face.normal_at()` / area-weighted triangle normal if degenerate) so annular/cylindrical faces always resolve an on-surface normal.
3. **Multi-Body `build123d.Mesher` `.3mf` Structure:**
   - `Mesher().add_shape([b1, b2], linear_deflection=0.015, angular_deflection=0.05)` writes `3D/3dmodel.model` (unit=`millimeter`), `[Content_Types].xml`, and `_rels/.rels`.
   - Build items `<build><item objectid="..."/></build>` reference `<object id="..." name="..." type="model">` nodes directly. Injecting Bambu `Metadata/model_settings.config` (mapping each build-item `object id` to `<metadata key="extruder" value="1..4"/>`) and `Metadata/project_settings.config` into the `.3mf` ZIP keeps it 100% compliant with both standard 3MF and Bambu Studio multi-slot AMS assignment.

---

## 2. Deterministic glTF 2.0 Binary (`preview.glb`) & Coordinate Contract

1. **Transform Proof (CAD Z-up mm → glTF 2.0 Y-up meters):**
   - Linear transform $M = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & -1 & 0 \end{bmatrix}$ scaled by $0.001$: $(x, y, z)_{\text{mm}} \mapsto (0.001 x,\; 0.001 z,\; -0.001 y)_{\text{m}}$.
   - $\det(M) = +1.0$ (proper rotation $-90^\circ$ around $+X$), so triangle winding order is preserved without inversion and unit normals transform identically via $(n_x, n_z, -n_y)$.
2. **Why Direct glTF 2.0 GLB Serialization Beats Raw `trimesh` Export for `brep_faces`:**
   - Live probe of `trimesh==5.2.2` (`scene.export(file_type="glb")`) showed two subtle risks: (a) normals are omitted by default unless explicitly injected, and (b) `trimesh` mesh processing can weld/drop triangles, shifting triangle indices out of sync with `BRepFaceMeta[first_tri..last_tri]`.
   - Implementing a deterministic glTF 2.0 binary serializer in `normalize_glb()` writes:
     - Single indexed mesh primitive (`POSITION`, `NORMAL`, optional `COLOR_0`, `indices` as `UNSIGNED_INT` `5125`) preserving **exact 1:1 triangle order** `0 .. triangle_count-1`.
     - Exact `min`/`max` bounds on `POSITION` accessor (mandatory per glTF 2.0 §3.7.2.1).
     - `asset.extras` populated verbatim from `GlbAssetExtras.model_dump(mode="json")`.
     - Strict 4-byte chunk padding: `0x20` (ASCII space) on JSON chunk (`0x4E4F534A`), `0x00` on BIN chunk (`0x004E4942`).
   - Verified round-trip loading with `trimesh.load(..., file_type="glb")` and direct binary chunk inspection.

---

## 3. Tier 1 Geometry QA — Verified Algorithms & Benchmarks

### 3.1 Overhang Normal Sign Proof (Empirically Verified on 60° Chamfer)
- Built a CAD solid with a face flared outward at $60^\circ$ from vertical ($30^\circ$ from horizontal, $dx = 5 \tan 60^\circ = 8.660\text{ mm}$ over $dz = 5\text{ mm}$).
- Verified outward unit normal: $\mathbf{n} = (+0.500, 0.000, -0.866)$, so $n_z = -\sin(60^\circ) = -0.8660$.
- Exact overhang angle from vertical for downward-facing triangles ($n_z < 0$):
  $$\theta_{\text{overhang}} = \arcsin(\text{clamp}(-n_z, 0, 1))$$
  - Vertical wall ($n_z = 0$): $0^\circ$ (safe).
  - $45^\circ$ chamfer ($n_z = -0.7071$): $45^\circ$ (PLA safe $\le 45^\circ$; PETG-CF warn $> 40^\circ$).
  - $60^\circ$ overhang ($n_z = -0.8660$): $60^\circ$ (PLA high-risk $> 55^\circ$; PETG-CF high-risk $> 50^\circ$).
  - Flat ceiling ($n_z = -1.0$): $90^\circ$ (high-risk unless in bed contact band).
- **Bed-aware exclusion:** Exclude triangles with $z_{\text{centroid}} \le z_{\min} + 0.15\text{ mm}$ (matching `BED_FOOTPRINT_Z_MAX_MM` and the 3D Studio emerald bed-footprint shader). Using centroid Z excludes flat bottom faces while still catching steep overhanging faces whose bottom edge touches $z_{\min}$.

### 3.2 2D Z-Slice `manifold3d` + `shapely` Wall-Thickness & Island Analyzer
- **Nested Contour Reconstruction (`CrossSection.to_polygons()`):**
  - `manifold3d` outputs CCW outer loops (`signed_area > 0`) and CW hole loops (`signed_area < 0`). Sorting all loops by `abs(signed_area)` descending and applying iterative `symmetric_difference` reconstructs arbitrary nested holes and islands-inside-holes to `2.27e-13 mm²` accuracy against `CrossSection.area()`.
- **Corner-Artifact Discovery (`join_style="mitre"` vs `"round"`):**
  - Live test revealed that `shapely`'s default `join_style="round"` rounds off 90° corners of a plain `40×40 mm` solid cube, creating **`0.3108 mm²` false-positive lost area** at `w = 1.2 mm`!
  - Switching to **`join_style="mitre", mitre_limit=2.0`** with `half = (w - 0.005) / 2.0` yields:
    - `box_40x40` & `circle_r10`: **`0.000 mm²` lost area** across `0.45 / 0.84 / 1.2 / 1.6 mm`.
    - `thin_0.3x10`: `3.000 mm²` lost at `0.45 mm` (FAIL).
    - `thin_0.6x10`: `0.000` at `0.45 mm`, `6.000 mm²` at `0.84 mm` (WARN).
    - `thin_1.0x10`: `0.000` at `0.45 / 0.84 mm`, `10.000 mm²` at `1.2 mm` (below PLA target).
    - `wall_1.2x10`: `0.000` at `0.45 / 0.84 / 1.2 mm`, `12.000 mm²` at `1.6 mm` (below PETG-CF target).
    - Filtering eroded core area (`lost.buffer(-0.02).area >= 0.05 mm²` and `lost.area >= 0.10 mm²`) suppresses sub-millimeter acute-tip noise (e.g., 45° triangle corner `core=0.003 mm²`) while reliably detecting genuine thin walls.
- **Performance Benchmarks (Apple M5 Pro, `.venv`):**
  - `102,152`-triangle sphere, 60 Z-slices × 3 morphological thresholds: **`335.0 ms`**.
  - Native `lib3mf` `.3mf` loader (avoiding `trimesh`'s optional `networkx` dependency which is not installed in `.venv`): **`74.7 ms`** for the 37k-triangle calibration coupon (`watertight=True`).
  - Full Tier 1 `run_geometry_qa` on the 2-solid P2S calibration coupon (`37k` tris, STEP `BRepCheck_Analyzer` + `lib3mf` + `manifold3d` + 41 Z-slices with `0.005 mm` topology-preserving simplification + overhangs + stability + Pillow PNG): **`466.1 ms`**.
  - Pillow `900×900` RGBA `sheet4_footprint.png` render + PNG encode: **`30.7 ms`** (target `< 200 ms`).
  - `build123d.Text` debossing on macOS: **`~960 ms`** (standalone probe; **`~408 ms`** full coupon build), valid B-Rep. *(Engineering decision: for `build_p2s_calibration_coupon`, use debossed markings `0.35 mm` deep and tactile bar slots so no raised `<0.45 mm` letter strokes cause false-positive thin-wall hard fails in `geometry_qa`.)*

---

## 4. Tier 2 Bambu Studio CLI & `.gcode.3mf` Schema

- **Host check:** `/Applications/BambuStudio.app/Contents/MacOS/BambuStudio` is currently **not installed** on this Mac (`False`), matching M0 expectations. `run_slicer_qa()` must return honest `SlicerQAReport(ok=False, status="slicer_unavailable", message=...)` when the binary (or `HARNESS_BAMBU_STUDIO_CLI` override) is absent, and never emit a fake `ok=True`.
- **Template Injection & CLI Pattern (when installed):**
  - Copy `workshop/p2s_base_template.3mf`, replace/inject geometry from `model.3mf` (or convert `model.stl` into `3D/3dmodel.model`) and merge `Metadata/model_settings.config`, then invoke:
    `BambuStudio --slice 0 --arrange 0 --ensure-on-bed --export-3mf <plate.gcode.3mf> <working.3mf>`.
- **Post-Slice Parser (`parse_sliced_3mf`):**
  - Reads `Metadata/slice_info.config` (supporting both `<metadata key="prediction" value="..."/>` / `<filament id="..." used_g="..." flush_g="..."/>` / `<warning code="..." message="..."/>` AND Bambu variants `error_code`/`msg`) and `Metadata/plate_1.gcode` (extracting `; total layer number:`, fallback flush/weight comments, and `M620 S<n>A` AMS toolchanges).
  - Computes archive SHA-256 (`plate_sha256`), `flush_ratio = total_flush_g / total_weight_g`, flags `flush_warning = flush_ratio > 0.25`, and hard-fails (`ok=False, status="fail", has_floating_region_warning=True`) on any floating-region/cantilever slicer warning.
