---
name: dfam-bambu-p2s
description: >-
  Bambu P2S + AMS 2 Pro. Use for DfAM, filament estimates and stock,
  Print-by-Object, Bambu Studio CLI slicing, Pre-Flight, dry staging and monitoring.
---

# Bambu Lab P2S + AMS 2 Pro DfAM, Slicing & Live Print Safety

Enforce P2S hardware limits, plate/AMS optimization, `15 m²` home-office air safety, `stage-only` Pre-Flight handoffs, and Phase P5 live print monitoring.

- P2S hardware quirks (RTSPS port `322`, eMMC FTPS paths, `Print by Object` toolhead clearance, NPU AI), Phase 0 → Phase 1 network modes, and HMS severity map: read [p2s-hardware-specs.md](./references/p2s-hardware-specs.md).

## Material estimates and stock

For cost or availability, use the local `uv run harness production` commands in the repository's `docs/production.md`. A quote is read-only. Report the material cost across all verified plates, the per-item amount and any shortage by spool. Separate the cost of a new pack from the amount used. Flag incomplete slicing, uncertain stock or missing prices. Ask for a measurement only when it changes the decision. Reserve or record material only when requested, using the same attempt identifier for a retry of the same event.

## 1. Calibration SSOT & Headless Slicing

- **Numeric SSOT:** Read build volume, safe AMS envelope, front-left cutter exclusion zone, wall/overhang/bridge/flush thresholds, temperatures, and AMS slot assignments from `workshop/printer-calibration.json` and `[CAL-01..10]` in `workshop/printer-profile.md` rather than caching values.
- **Single-Source Clearances (`[CAL-04]`):** Keep slicer **`xy_hole_compensation_mm = 0.0`** and `xy_contour_compensation_mm = 0.0`; apply all clearances in CAD via `harness.cad_lib.profiles`.
- **Infill & Bed Edges (`[CAL-05]`, `[CAL-10]`):** Use **Gyroid** infill (never Grid — crossing paths cause CoreXY nozzle strikes) and `45°` bottom chamfers on Textured PEI (instead of bottom fillets that curl).
- **Headless Slicing (`[CAL-09]`):** Slice high-res `.3mf`/`.stl` strictly through `run_slicer_qa` (never pass raw `.step` to Bambu Studio CLI and never invoke ad-hoc raw CLI commands in repo root). `run_slicer_qa` auto-resolves bundled Bambu Lab P2S profiles (or `workshop/p2s_base_template.3mf` when present), isolates `--outputdir` in a temp directory, and auto-translates canonical XY-centered `[-128, +128] mm` geometry into Bambu Studio's `[0, 256] mm` bed frame.

## 2. Plate Consolidation & AMS Swap-Minimization Hierarchy

- **Minimum-Plate Default:** Plan plate count and AMS strategy upfront at P0/DfAM before modeling. Consolidate onto **1 build plate** whenever geometry, material compatibility, load-bearing orientation, toolhead clearance, and the calibrated AMS flush cap (`workshop/printer-calibration.json`) allow. Split onto extra plates only for a concrete physical constraint and explain that trade-off plainly upfront.
- **AMS Swap-Minimization Hierarchy:**
  1. **Z-band height swap (Light bottom → Dark top):** Dark filament covers light in 1 swap with minimal waste; dark-to-light requires 2–3× extra purging.
  2. **`Print by Object` color sequencing:** Print a low-profile 2-color object first ending in the color shared by subsequent single-color objects for zero extra swaps. Always verify against real P2S toolhead clearance (**`~72 mm` clearance radius**, `~32.5 mm` rod height) via `validate_print_by_object_clearance` and `run_slicer_qa(..., print_sequence="by object")` rather than guessing spacing.
  3. **Keyed per-color multi-plate split:** When `Print by Layer` swaps would breach the calibrated flush ratio or parts cannot fit `Print by Object` spacing, split into clean per-color plates and always export a unified `assembly.glb` alongside `plates/<name>/` via `build_bundle()` so the user inspects the complete assembly in `3D Studio`.

## 3. Material Mixing & AMS 2 Pro Drying Interlocks

- **No Monolithic PLA + PETG-CF (`[CAL-06]`):** Hard-fail monolithic parts mixing PLA Basic and PETG-CF; keep cross-material support interfaces off by default and separate mixed materials mechanically with joints.
- **AMS 2 Pro drying (`[CAL-01]`):** Stay at or below **65 °C**. All four slots share one chamber. Block drying above 48 °C while any PLA, TPU or unknown spool is loaded. At the human start in `3D Studio`, require explicit confirmation that the PLA spools were physically removed into sealed bags with silica gel before drying above 48 °C.
- **Idle-Only Drying (`[CAL-02]`):** While `has_external_24v_adapter = false`, run drying strictly when P2S is `IDLE`/`FINISH`; never enable `rotate_tray` during active printing.

## 4. 15 m² Home Office Air Quality & Carbon-Fiber Hygiene

- Default to **PLA Basic**; choose PETG-CF only when heat resistance, stiffness, or matte-carbon aesthetics justify drying and ventilation overhead.
- Keep the **HEPA H13 + granular carbon** purifier running beside P2S, enable post-print air purification, and crack the window for micro-ventilation on every PETG-CF print and any PLA print `> 2 h`.
- **PETG-CF Hygiene (`[CAL-07]`):** Wet-sand outdoors or over water only (**never dry-sand indoors**); wear nitrile gloves on sharp supports; wash hands; avoid untreated food contact.
- **Textured PEI (`[CAL-08]`):** Wash with warm water and plain dish soap; cool PETG-CF **`< 35 °C`** before flexing off.

## 5. CAD-Only Preview vs No-Printer Pre-Flight Ready & Stage-Only Handoff

- **CAD-only preview (`slicer_unavailable`):** Available for visual review. Say that print time, filament weight, purge and `Print by Object` clearances are still unverified.
- **No-Printer Pre-Flight Ready:** Requires:
  1. Passing Tier 1 geometry QA (`ok=true`, XY-centered, `Z_min = 0.0`),
  2. **Real Tier 2 Bambu Studio CLI slicing via `run_slicer_qa`** emitting `plate.gcode.3mf` with verified print time, filament weight, AMS swap count, flush waste, and zero `Print by Object` collisions,
  3. Complete Render Pack + `fresh-context` `critic-reviewer` `PASS` matching live `qa_slice_sha256` and `plate_sha256`, and
  4. The coordinator stages a verified single plate with `stage_print_job` and hands it off via `open_studio`. For multi-plate builds, verify each `view_id` (for example `plate:plate_b`) and show its own evidence. The assembly and sibling plates cannot supply missing proof. Where direct start is unavailable, the owner can inspect the selected plate in Bambu Studio. Drying has its own checklist and `stage_ams_dry` handoff. Only the owner starts printing or drying (`app_start_print` / `app_start_ams_drying`).
- Route all LAN printer writes through `3D Studio`; never invoke direct MQTT (`:8883`) or FTPS (`:990`) shell commands.

## 6. Phase P5 Live Print Monitoring

- Inspect live or persisted progress via read-only `get_print_monitor_status(project_id, print_id=...)` / `get_printer_telemetry`, or run the zero-token CLI watchdog:
  `uv run harness print watch --project <project_id> [--print-id pNNN]`
- **Safety intervention:** The coordinator may use `pause_print` only while monitoring an authorized run and with two distinct, valid snapshot frames for a visual fault or verified critical HMS/thermal evidence. This pauses the machine immediately. Manual pause belongs to the owner in `3D Studio` (`app_pause_print`).
- Track `15 m²` air reminders (HEPA + window micro-ventilation for PETG-CF / `> 2 h` PLA, post-print purification cycle) and wait for `< 35 °C` bed cooldown before removing PETG-CF. Preserve `prints/pNNN/telemetry.json` and `prints/pNNN/snapshots/` for `print-postmortem-retro`.

## Done when

- **CAD-Only Preview branch:** `qa-geometry.json` (`ok=true`, centered, `Z_min = 0.0`) exists and the user is explicitly informed that Tier 2 slicing (`slicer_unavailable`) is still pending before Pre-Flight.
- **No-Printer Pre-Flight or dry staging:** The coordinator shows which plate is verified, any gap in its evidence, and the next action available to the owner. A staged ticket is a proposal awaiting human action.
- **P5 Live Monitoring branch:** Print tracked via `get_print_monitor_status` / `harness print watch`, any `pause_print` backed by verified evidence, `15 m²` air and `< 35 °C` PETG-CF cooldown communicated, and `prints/pNNN/telemetry.json` + `snapshots/` preserved for P6.
