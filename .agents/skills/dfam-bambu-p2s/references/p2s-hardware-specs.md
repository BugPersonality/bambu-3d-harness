# Bambu Lab P2S Combo (EU) + AMS 2 Pro Hardware Specifications

## 1. Loaded AMS 2 Pro Slot Baseline (`workshop/printer-calibration.json`)

| Slot | Material ID | Filament | Color | Finish |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `pla_basic` | Bambu Lab PLA Basic | Yellow (`#F4D03F`) | Satin |
| 2 | `pla_basic` | Bambu Lab PLA Basic | White (`#F8F9FA`) | Satin |
| 3 | `pla_basic` | Bambu Lab PLA Basic | Red (`#DC2626`) | Satin |
| 4 | `petg_cf` | Bambu Lab PETG-CF | Black (`#1F2937`) | Matte carbon |

## 2. P2S-Specific Hardware Facts (Do Not Confuse with P1S / X1C)

- **Firmware Target:** `01.03.00.00+` (Z-axis noise reduction for 15 m² office, 1000 mm/s travel, post-print air purification, Print-While-Drying support when external 24V/4A adapter is added).
- **Extruder & Hotend:** PMSM DynaSense servo extruder (hardened gears) + quick-swap 0.4 mm hardened steel nozzle (30 s latch) + eddy-current flow sensor (works reliably on Textured PEI). Inspect PTFE tubes every 3–5 kg of PETG-CF; consider 0.6 mm hardened nozzle if PETG-CF exceeds 20% of total print volume.
- **Storage:** 8 GB internal eMMC + USB port (no microSD slot). In Phase 1 LAN-Only FTPS (`:990`), `BambuP2SLanAdapter` auto-probes `/cache`, `/model`, and `/` rather than hardcoding `/sdcard/`.
- **Camera & Local NPU AI:** 1080p 30 fps **RTSPS on port `322`** (NOT port 6000!). Local NPU spaghetti/bed-object detection works in LAN-Only mode when chamber light is ON; set sensitivity to *Low* for matte black PETG-CF.

## 3. Rollout Modes & Network Boundaries

| Mode | Capabilities | Credentials |
| :--- | :--- | :--- |
| **Phase 0 (Cloud Mode)** | Local CAD, Tier 1/2/3 QA, headless Bambu Studio CLI slicing, 1-click GUI open (`app_open_in_bambu_studio`) | None stored locally |
| **Phase 1 (LAN-Only + Dev Mode + LAN Liveview)** | Local TLS MQTT (`:8883`), implicit FTPS (`:990`), RTSPS (`:322`) strictly via `BambuP2SLanAdapter` + `3D Studio` | macOS Keychain (`com.3d-harness.bambu-p2s`) ONLY — never in repo or project files |

## 4. HMS Alert Severity & Action Map

- `03xx` (Motion / Heatbed / AI), `05xx` (AP / Mainboard), `07xx` (AMS), `08xx` (Toolhead), `0Cxx` (XCAM/Camera).
- Group 3 severity: `0001` = `CRITICAL` (blocks print launch; triggers immediate pause/inspection), `0002` = `WARN` (pause/check), `0003` = `INFO`.
- Agents may call read-only `get_printer_telemetry` and safety `pause_print`, NEVER `app_start_print` or `app_start_ams_drying`.
