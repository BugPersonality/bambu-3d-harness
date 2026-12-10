# Bambu Lab P2S Combo (EU) + AMS 2 Pro Hardware Specifications

## 1. Live AMS Slots & Numeric Calibration SSOT

Never cache AMS spool slots or dimensional thresholds in docs. Read current `ams_slots`, build envelope, clearances, overhangs, temperatures, and flush ratios directly from `workshop/printer-calibration.json` (and live spool telemetry from `get_printer_telemetry`).

## 2. P2S-Specific Hardware Quirks (Distinct from P1S / X1C)

- **Firmware Target:** `01.03.00.00+` (Z-axis noise reduction for `15 m²` office, `1000 mm/s` travel, post-print air purification, Print-While-Drying only when external `24V/4A` adapter is installed).
- **Extruder & Hotend:** PMSM DynaSense servo extruder (hardened gears), quick-swap `0.4 mm` hardened steel nozzle (30 s latch; `0.2 mm` and High-Flow nozzles are prohibited for CF), and eddy-current flow sensor (works on Textured PEI). Inspect PTFE tubes every 3–5 kg of PETG-CF; consider `0.6 mm` hardened nozzle if PETG-CF exceeds 20% of print volume.
- **`Print by Object` Toolhead Clearance:** Real P2S extruder clearance radius is **`~72 mm`** with **`~32.5 mm`** height to gantry rod (`~36.5 mm` distance to rod). Validate all sequential-object plate layouts via `validate_print_by_object_clearance` and real Bambu Studio CLI slicing (`run_slicer_qa(..., print_sequence="by object")`) rather than estimating tight corridors.
- **Storage:** 8 GB internal eMMC + USB port (no microSD slot). In Phase 1 LAN-Only FTPS (`:990`), `BambuP2SLanAdapter` auto-probes `/cache`, `/model`, and `/` rather than hardcoding `/sdcard/`.
- **Camera & Local NPU AI:** 1080p 30 fps **RTSPS on port `322`** (NOT port `6000`). Local NPU spaghetti/bed-object AI works in LAN-Only mode when chamber light is ON; set sensitivity to *Low* for matte black PETG-CF.

## 3. Rollout Modes & Network Boundaries

| Mode | Capabilities | Credentials |
| :--- | :--- | :--- |
| **Phase 0 (Cloud Mode)** | Local CAD, Tier 1/2/3 QA, headless Bambu Studio CLI slicing, 1-click GUI open (`app_open_in_bambu_studio`) | None stored locally |
| **Phase 1 (LAN-Only + Dev Mode + LAN Liveview)** | Local TLS MQTT (`:8883`), implicit FTPS (`:990`), RTSPS (`:322`) strictly via `BambuP2SLanAdapter` + `3D Studio` | macOS Keychain (`com.3d-harness.bambu-p2s`) ONLY — never in repo or project files |

## 4. HMS Alert Severity & Action Map

- **Subsystems:** `03xx` (Motion / Heatbed / AI), `05xx` (AP / Mainboard), `07xx` (AMS), `08xx` (Toolhead), `0Cxx` (XCAM / Camera).
- **Group 3 Severity:** `0001` = `CRITICAL` (blocks print launch; triggers immediate pause/inspection), `0002` = `WARN` (pause/check), `0003` = `INFO`.
- **Authority Boundary:** Agents may call read-only `get_printer_telemetry` / `get_print_monitor_status` and fail-closed `pause_print`; `app_start_print`, `app_start_ams_drying`, `app_resume_print`, `app_stop_print`, and `app_skip_objects` stay strictly `human-only`.
