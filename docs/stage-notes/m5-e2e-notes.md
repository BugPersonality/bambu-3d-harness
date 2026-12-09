# Stage M5 (Part 1) — Full Lifecycle E2E & Playwright 3D Studio Visual Verification Notes

> **Date:** 2026-12-09  
> **Role:** `e2e-demo-worker` (Wave 5 / Stage M5 Part 1)  
> **Host:** macOS 26.6.2 (Apple M5 Pro, `arm64`), Python `3.12.12` (`.venv` via `uv`), Node `v26.5.0`, Playwright `1.65.2` (Chromium Metal WebGL2)  
> **Test Suite:** `tests/test_e2e_full_lifecycle.py` (`1` comprehensive async lifecycle test covering all 11 stages in isolated `tmp_path` — zero repo pollution)

---

## 1. Demo Parts Exercised

1. **25 mm Desk-Edge C-Clamp Cable Organizer Clip (PLA Basic, White, AMS Slot 2):**
   - **Design Strategy (FDM DfAM):** Oriented **side-lying** with the C-clamp & dual cable-cradle profile in `XY` and extruded `22.0 mm` along `Z` so all walls are `0°` vertical (zero supports required) and continuous `XY` extrusion loops carry desk-clamping flexural load without weak `Z`-layer delamination.
   - **Parametric Clearances (`harness.cad_lib.profiles`):** Inner jaw gap = `25.0 + 2 × 0.18 = 25.36 mm` (PLA Basic snug fit); cable pockets use `FitClass.SLIDING` (`0.28 mm` per side); wall thickness `≥ 5.0 mm` (min detected wall `1.56 mm >= 1.2 mm` PLA target); spine includes a `Ø 4.0 mm` nominal zip-tie / strain-relief anchor through-hole.
   - **Post-Boolean Dressing:** 3D vertical corner/throat fillets (`R = 2.0 mm` body/inner stress relief, `R = 0.8 mm` snap-in throat entry lips) + `apply_bottom_chamfer(part, chamfer_mm=0.5)` (`45°` elephant-foot relief on `Z = 0.0`).
   - **Iteration Evolution:**
     - `v001` (frozen `LOCKED`): `38.40 × 46.86 × 22.00 mm`, `14,416` tris, `68` B-Rep faces, `5.5 mm` dual USB-C cable slots.
     - `v002` (refined after 3D Spatial Feedback Pin `#1`): `38.40 × 48.36 × 22.00 mm`, `14,404` tris, `68` B-Rep faces, `21.00 cm³`, widened `7.2 mm` dual braided power-cord slots.
2. **10-Minute Day-1 Bambu P2S Calibration Coupon (`build_p2s_calibration_coupon("pla_basic")`):**
   - Built with `include_pin=True, engrave_labels=True`, exported to STEP/STL/3MF/GLB (`> 50` B-Rep faces), and verified via Tier 1 `run_geometry_qa` (`ok=True`, `Z_min = 0.0 mm`, `0` thin-wall hard fails, `0` floating islands).

---

## 2. All 11 Lifecycle Steps Verified (`tests/test_e2e_full_lifecycle.py`)

| Step | Subsystem & Contract Verified | Result |
| :---: | :--- | :--- |
| **1** | Wire-level MCP `tools/list` (`8` app-only tools strictly `_meta.ui.visibility == ["app"]`) + `create_project` scaffolding (`brief.md`, `state.json`, `design-log.md`, `design-active.md`, `decisions.jsonl`, `ledger.jsonl`) | **PASS** |
| **2** | Zero-token `compile_design_log` resolving `DL-02` `Supersedes: DL-01`, `verify_design_active_sync == (True, "in_sync")`, `state.design_active_source_hash` sync, and SQLite `FTS5` BM25 `search_memory` retrieval | **PASS** |
| **3** | Track A `build_cad_iteration` (`v001`) exporting `model.step`, `model.3mf`, `model.stl`, `preview.glb` (`harness_up_axis="Y"`, `harness_units="m"`, `68` `brep_faces`, `Z_min=0.0`, bbox within `±0.1 mm`) + 10-min P2S coupon export & QA | **PASS** |
| **4** | Tier 1 `run_geometry_qa` (`ok=True`, `status="pass"`, `is_watertight=True`, `brep_valid=True`, `0` thin walls, `0` floating islands, `CoM` inside support hull, `renders/sheet4_footprint.png` valid non-blank PNG) | **PASS** |
| **5** | 4-Sheet Diagnostic Render Pack (`generate_render_pack`, `backend="auto"` using `playwright_studio` Metal WebGL + Pillow overlays): all 4 `1600×1000` PNGs verified for non-zero size, Pillow decode, pixel variance, and SHA-256 match with `RenderPackManifest` | **PASS** |
| **6** | Tier 2 `run_slicer_qa` returns honest `ok=False, status="slicer_unavailable"` when `BambuStudio.app` is absent; realistic 44-layer C-clamp `.gcode.3mf` with Bambu `M620 S1A` / `M620 S0A` swaps parses cleanly via `parse_sliced_3mf` (`ok=True, status="pass", toolchange_count=2, flush_warning=False`) | **PASS** |
| **7** | `log_decision` Mini-ADR cards with `focus` CAD coordinates + fail-closed `log_critic_review`: rejects `PASS` on mismatched `model_sha256` and empty `render_sha256`; persists verified `PASS` review bound to real SHA-256 hashes | **PASS** |
| **8** | App-only `app_save_feedback_pin` writes `interventions/feedback_<id>.json` + validated PNG; `lock_iteration("v001")` blocks writes across **all 3 layers** (`lock_guard`, MCP `build_cad_iteration`, and `plugin/hooks/pre_tool_guard.py` returning `{"decision": "deny"}`); `next_iteration -> v002` builds, passes QA/Render/Review while `v001` SHA-256 stays byte-identical | **PASS** |
| **9** | `stage_print_job` writes `prints/p001/staged.json` (`plate_sha256` + `15 m²` air-safety advisory); 1-byte tamper in `plate.gcode.3mf` causes `app_start_print` SHA-256 hard reject; restored file succeeds with 4/4 `PrintChecklistAck`; `app_start_ams_drying` hard-blocks `65 °C` while PLA is loaded, allows `45 °C` on `IDLE`, still blocks `65 °C` after PLA removal when `human_pla_removed_confirmed=False`, and allows `65 °C` only when PLA removed AND confirmed `True` | **PASS** |
| **10** | Real Playwright Chromium (`--use-angle=metal --enable-gpu --ignore-gpu-blocklist`) against `LoopbackAssetServer` serving built `studio/dist/index.html` (`1.78 MiB < 8 MiB`) and real `v002`/`v001` project: **0 console errors, 0 page errors, 0 WebGL errors, 0 external network requests**, P2S build plate active, Overhang Heatmap toggle, `v001` vs `v002` Diff view, 44-layer `M620` G-code Scrubber, Decision Cards, and Pre-Flight `65 °C` AMS dry button hard-disabled while PLA is loaded | **PASS** |
| **11** | P6 `harvest_retro` on mock caliper postmortem (`spine_anchor_hole_4mm`: `4.00 mm` nominal -> `3.85 mm` measured, `too_tight`) generates structured `materials.pla_basic.clearances.snug_mm` patch (`0.18 -> >0.18 mm`, preserving `xy_hole_compensation_mm=0.0`) and `[CAL-04]` ACE update while leaving all `workshop/` files byte-for-byte untouched | **PASS** |

---

## 3. Timing Summary

- Single full 11-step E2E test execution (`tests/test_e2e_full_lifecycle.py`, including 2 CAD subprocess builds, coupon build, 3 Tier 1 QA runs, 2 Playwright-backed 4-sheet Render Packs, `pre_tool_guard.py` subprocess check, and full interactive Playwright Chromium Metal WebGL inspection): **`14.09 s`** (`15.02 s` total pytest wall time).
- Individual CAD/QA benchmarks on the desk-edge cable clip:
  - `build123d` solid build: `~0.05 s`
  - OCCT tessellation + STEP/STL/3MF/GLB export (`14,404` tris, `649 KB` GLB): `~0.30 s`
  - Tier 1 `run_geometry_qa`: `~0.51 s`
  - 4-sheet `generate_render_pack` (pure-Python fallback `~1.0 s`; primary `playwright_studio` WebGL `~3.2 s`).

---

## 4. Visual Verification Inspection (Verified via `read_file`)

All 9 generated PNG verification artifacts were saved strictly inside the worker's artifact directory (`/Users/danildubov/.gemini/antigravity/brain/0ac449c9-e847-4f97-92c2-391d93597c7c/`) — keeping the git working tree free of untracked images — and visually inspected via `read_file`:

1. **`e2e_studio_overview.png`** (`1280×800`) — White PLA Basic 25 mm desk-edge cable clip seated cleanly on the dark 256×256 mm P2S Textured PEI build plate; crisp CAD crease edges, dual cable cradles, `Ø 4.0 mm` spine anchor hole, Dimension HUD (`38.4 × 48.4 × 22.0 mm · 14,404 tris · 68 B-Rep faces`), top telemetry bar (`P2S IDLE · 220°C`, 4 AMS spool dots), and both Decision Cards (`D-001`, `D-002`) rendered cleanly with zero overlap.
2. **`e2e_studio_overhang.png`** (`1280×800`) — Bed-Aware Overhang Heatmap toggled active with legend (`Bed ≤0.15mm | Safe ≤45° | Warn 45–55° | Risk >55°`), displaying uniform safe blue-grey across all vertical walls confirming support-free printability.
3. **`e2e_studio_diff.png`** (`1280×800`) — Synchronized side-by-side `<View>` comparing `v001` (`38.4×46.9×22.0 mm`, `5.5 mm` slots) against `v002 (Active)` (`38.4×48.4×22.0 mm`, `7.2 mm` slots); slot widening is immediately distinguishable.
4. **`e2e_studio_gcode.png`** (`1280×800`) — 44-layer 3D C-clamp extrusion toolpaths rendered in `gcode-preview` on the 256×256 mm grid showing White PLA Basic body (layers 1–36) + Yellow PLA Basic top accent stripe (layers 37–44), HUD (`44 layers · M620 swaps: 2 · Est 23m · 16.4 g`), and dual Bottom/Top Layer scrubber.
5. **`e2e_studio_preflight.png`** (`1280×800`) — Pre-Flight panel showing disabled `Complete 4/4 Checks to Start` button alongside the red `AMS 2 Pro Dry` `>48 °C PLA-Melt Hardware Interlock` (`S1..S3: PLA Basic MELT!`, `S4: PETG-CF`, `HARD BLOCK (>48 °C)` notice, and hard-disabled `Start AMS 2 Pro Drying (65 °C / 8 h)` button even after checking the confirmation box).
6. **`e2e_sheet1_iso.png`** (`1600×1000`) — Sheet 1/4 Isometric Hero Views (`Backend: playwright_studio` WebGL front-right iso + back-left, front-left, underside views with CAD Z-up triads).
7. **`e2e_sheet2_ortho_dims.png`** (`1600×1000`) — Sheet 2/4 1:1 Orthographic Top/Front/Right projections with exact mm callouts (`38.40 × 48.36 × 22.00 mm`), calibrated `25 mm` scale bar (`5.71 px/mm`), and `Z_min: 0.000 mm (OK)`.
8. **`e2e_sheet3_sections.png`** (`1600×1000`) — Sheet 3/4 X-mid, Y-mid, `Z=5.50 mm`, and `Z=12.10 mm` cross-sections clearly showing the `45°` bottom chamfer and zero thin-wall red/amber highlights.
9. **`e2e_sheet4_printability.png`** (`1600×1000`) — Sheet 4/4 Front & Underside Bed-Aware Overhang Heatmaps (crisp emerald bed contact at `Z ≤ 0.15 mm`, zero steep overhang risk), P2S 256×256 mm build plate footprint/CoM/cutter-zone map, and Tier 1 QA `PASS` summary (`Min Wall: 1.56 mm`, `Bed Contact: 846 mm²`, `CoM=IN`, `No blocking findings reported.`).
