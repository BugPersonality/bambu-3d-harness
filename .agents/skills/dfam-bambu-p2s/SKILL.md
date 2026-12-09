---
name: dfam-bambu-p2s
description: >-
  Bambu P2S + AMS 2 Pro DfAM and safety. Use for printability, slicing,
  Pre-Flight/dry staging, and P5 print watch.
---

# Bambu Lab P2S + AMS 2 Pro DfAM, Slicing & Live Print Safety

Enforce P2S hardware limits, `15 m²` home-office air safety, `stage-only` Pre-Flight handoffs, and Phase P5 live print monitoring.

- P2S hardware quirks (RTSPS port `322`, eMMC FTPS paths, NPU AI), Phase 0 → Phase 1 network modes, and HMS severity map: read [p2s-hardware-specs.md](./references/p2s-hardware-specs.md).

## 1. Calibration SSOT & Printability Rules

- **Numeric SSOT:** Read build volume, safe AMS envelope, front-left cutter exclusion zone, wall/overhang/bridge/flush thresholds, temperatures, and AMS slot assignments from `workshop/printer-calibration.json` and `[CAL-01..10]` in `workshop/printer-profile.md` rather than caching values.
- **Single-Source Clearances (`[CAL-04]`):** Keep slicer **`xy_hole_compensation_mm = 0.0`** and `xy_contour_compensation_mm = 0.0`; apply all clearances in CAD via `harness.cad_lib.profiles`.
- **Infill & Bed Edges (`[CAL-05]`, `[CAL-10]`):** Use **Gyroid** infill (never Grid — crossing paths cause CoreXY nozzle strikes) and `45°` bottom chamfers on Textured PEI (instead of bottom fillets that curl).
- **Headless Slicing (`[CAL-09]`):** Instead of passing raw `.step` to Bambu Studio CLI (`calc_exclude_triangles` crash) → slice high-res `.3mf`/`.stl` through `run_slicer_qa`. `workshop/p2s_base_template.3mf` is **optional** and applied automatically when present.

## 2. Material Mixing & AMS 2 Pro Drying Interlocks

- **No Monolithic PLA + PETG-CF (`[CAL-06]`):** Hard-fail monolithic parts mixing PLA Basic and PETG-CF; keep cross-material support interfaces off by default and separate mixed materials mechanically with joints.
- **AMS Flush Waste:** Keep flush within the calibrated warning ratio in `workshop/printer-calibration.json`; when exceeded, use Z-band color changes or keyed split parts.
- **AMS 2 Pro `> 48 °C` PLA-Melt Hard Interlock (`[CAL-01]`):** All 4 AMS slots share one heated chamber. Hard-block drying `> 48 °C` whenever any PLA/TPU or unknown spool is loaded OR without explicit human confirmation in `3D Studio` that all PLA spools were physically removed into sealed bags with silica gel.
- **Idle-Only Drying (`[CAL-02]`):** While `has_external_24v_adapter = false`, run drying strictly when P2S is `IDLE`/`FINISH`; never enable `rotate_tray` during active printing.

## 3. 15 m² Home Office Air Quality & Carbon-Fiber Hygiene

- Default to **PLA Basic**; choose PETG-CF only when heat resistance, stiffness, or matte-carbon aesthetics justify drying and ventilation overhead.
- Keep the **HEPA H13 + granular carbon** purifier running beside P2S, enable post-print air purification, and crack the window for micro-ventilation on every PETG-CF print and any PLA print `> 2 h`.
- **PETG-CF Hygiene (`[CAL-07]`):** Wet-sand outdoors or over water only (**never dry-sand indoors**); wear nitrile gloves on sharp supports; wash hands; avoid untreated food contact.
- **Textured PEI (`[CAL-08]`):** Wash with warm water and plain dish soap; cool PETG-CF **`< 35 °C`** before flexing off.

## 4. Stage-Only Pre-Flight & AMS Dry Handoff

1. Confirm `qa-geometry.json` (`ok=true`), `qa-slice.json` (`ok=true`), and `review.json` (`PASS`) all match `plate.gcode.3mf` SHA-256.
2. Call `stage-only` `stage_print_job` or `stage_ams_dry`, then `open_studio` so the human completes the live checklist and triggers `human-only` `app_start_print` / `app_start_ams_drying`.
3. Route all LAN printer writes through `3D Studio`; never invoke direct MQTT (`:8883`) or FTPS (`:990`) shell commands.

## 5. Phase P5 Live Print Monitoring

- Inspect live or persisted progress via read-only `get_print_monitor_status(project_id, print_id=...)` / `get_printer_telemetry`, or run the zero-token CLI watchdog:
  `uv run harness print watch --project <project_id> [--print-id pNNN]`
- **Fail-Closed `pause_print`:** Agents may invoke reversible `pause_print` ONLY with verified on-disk evidence (valid project snapshot frames or active watchdog/HMS alert) or explicit `human_requested=True`. `resume`, `stop`, and `skip_objects` stay strictly `human-only` in `3D Studio`.
- Track `15 m²` air reminders (HEPA + window micro-ventilation for PETG-CF / `> 2 h` PLA, post-print purification cycle) and wait for `< 35 °C` bed cooldown before removing PETG-CF. Preserve `prints/pNNN/telemetry.json` and `prints/pNNN/snapshots/` for `print-postmortem-retro`.

## Done when

- **Design / Slice branch:** `qa-geometry.json` (`ok=true`) and `qa-slice.json` (`ok=true`, zero floating regions, `xy_hole_compensation_mm = 0.0`, flush within calibrated ratio or trade-off accepted) exist on disk.
- **Pre-Flight / AMS Dry Staging branch:** Verified ticket is staged via `stage_print_job` or `stage_ams_dry` (enforcing `> 48 °C` PLA-melt and idle-only interlocks) and handed off via `open_studio` for `human-only` actuation.
- **P5 Live Monitoring branch:** Print tracked via `get_print_monitor_status` / `harness print watch`, any `pause_print` backed by verified evidence, `15 m²` air and `< 35 °C` PETG-CF cooldown communicated, and `prints/pNNN/telemetry.json` + `snapshots/` preserved for P6.
