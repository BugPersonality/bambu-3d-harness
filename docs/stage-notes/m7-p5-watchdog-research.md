# Stage M7 (Slice 2) — Phase P5 Live Print Watchdog, Edge CV & 3D Studio Monitor Research

> **Date:** 2026-12-09  
> **Role:** `p5-scout` (Stage 0 Researcher — Slice 2: Phase P5 Live Print Watchdog + Edge CV + 3D Studio Monitor)  
> **Target Hardware:** Bambu Lab P2S Combo (EU) + AMS 2 Pro (`0.4 mm` hardened steel nozzle, Textured PEI Plate, firmware `01.03.00.00+`, 3× PLA Basic + 1× PETG-CF, 15 m² home office)  
> **Scope:** Live web verification of Bambu P2S LAN-Only MQTT/HMS/Skip-Objects/Camera/PrintGuard protocols, codebase integration audit, and frozen engineering contracts for P5 implementation & P6 handoff.

---

## 1. Verified Bambu Lab P2S LAN-Only Protocol (Phase P5)

### 1.1 HMS & `print_error` Wire Encoding + Verified Code Table

Bambu Lab P2S exposes **two distinct error channels** inside `payload["print"]` over LAN TLS MQTT (`:8883`, topic `device/<SERIAL>/report`):

1. **16-Hex HMS Array (`print.hms`):** list of `{"attr": int, "code": int}` (two unsigned 32-bit integers).
   - **Canonical format:** `f"{attr & 0xFFFFFFFF:08X}{code & 0xFFFFFFFF:08X}"` → split into 4 groups `G1_G2_G3_G4`:
     - `G1` (`attr >> 16`): Module ID — `0300` (MC / Motion / Heatbed / Hotend / Clumping), `0500` (AP / Mainboard), `0700`..`0703` (AMS units A..D), `0800` (Toolhead), `0C00` (XCAM / NPU AI / Chamber Camera).
     - `G2` (`attr & 0xFFFF`): Submodule / slot / sensor — e.g., in `0700`: `2000`/`2100`/`2200`/`2300` = AMS Slots 1..4, `4000` = Filament Buffer/Hub, `4500` = Filament Cutter, `0100` = Assist Motor HW, `8010` = Assist Motor Overload; in `0C00`: `0100` = Live View Camera, `0300` = NPU AI Print Monitor; in `0300`: `0100` = Heatbed, `0200` = Hotend/Nozzle.
     - `G3` (`code >> 16`): Bambu Alert Level — `0001` = **Fatal (Stop)**, `0002` = **Serious (Pause)**, `0003` = **Common (Warning / No auto-pause)**, `0004` = **Info / Extended**.
     - `G4` (`code & 0xFFFF`): Specific fault subcode.
   - **Backward-Compatibility Note (`src/harness/printer/telemetry.py`):** Existing `decode_hms_code()` maps `G3`: `0001 -> Severity.CRITICAL`, `0002 -> Severity.WARN`, `0003 -> Severity.INFO`, unknown `-> Severity.WARN` (asserted in `tests/test_p2s_adapter.py:239`). Keep `decode_hms_code()` severity mapping backward-compatible, and let the **Watchdog classifier** map explicit `code` patterns (e.g., `0C00_0300_0002_001C`, `0C00_0300_0002_000E`, `0C00_0300_0003_0008`, `0700_*`) directly to Watchdog action tiers (`auto_pause` vs `verify` vs `warn`).
2. **8-Hex Print Error (`print.print_error` & `print.mc_print_error_code`):**
   - `print_error` is a **32-bit unsigned integer** (`0` when healthy). Format as `f"{val & 0xFFFFFFFF:08X}"` → `XXXX_XXXX` (e.g. `50348044` → `0x0300400C` → `0300_400C`; `50348053` → `0x03004015` → `0300_4015`).
   - `mc_print_error_code` is a string/int (`"0"` when healthy; non-zero MC fault code).
   - **Critical P5 distinction:** When `gcode_state == "FAILED"`, `print_error == 0x0300400C` (`0300_400C`) means **user cancelled the print**, NOT a hardware/print defect!

#### Verified P2S HMS & `print_error` Lookup Table

| Code (`HMS` 16-hex or `print_error` 8-hex) | Channel / Hex `(attr, code)` | Subsystem | Official Bambu Meaning | Bambu Level | Watchdog P5 Action Tier |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`0C00_0300_0003_0008`** | HMS `(0x0C000300, 0x00030008)` | `xcam` (NPU AI) | Possible spaghetti defects detected (does NOT auto-pause on printer) | `0003` Common | **`VERIFYING`**: Force chamber LED ON, capture verify frame, run Edge CV; auto-pause if CV confirms or persistent across 2 cycles; else surface photo + Pause/Skip/Dismiss to human (guards `[CAL-09]` black PETG-CF false positives) |
| **`0C00_0300_0002_001C`** | HMS `(0x0C000300, 0x0002001C)` | `xcam` (NPU AI) | Potential hotend clumping / blob detected ("Blob of Death") | `0002` Serious | **`AUTO_PAUSE` (Immediate)**: Capture verify snapshot, pause immediately if still `RUNNING`, escalate hotend inspection |
| **`0C00_0300_0002_000E`** | HMS `(0x0C000300, 0x0002000E)` | `xcam` (NPU AI) | Nozzle covered with jammed/clogged material (clumping/clog) | `0002` Serious | **`AUTO_PAUSE` (Immediate)**: Capture verify snapshot, pause immediately if still `RUNNING`, map defect `nozzle_clog` / `nozzle_clumping` |
| **`0C00_0300_0002_000C`** | HMS `(0x0C000300, 0x0002000C)` | `xcam` (NPU AI) | Build plate localization marker (ArUco/QR) not detected | `0002` Serious | **`YELLOW` Advisory**: Warn plate misalignment / dirty marker / 3rd-party plate; do NOT auto-pause mid-print |
| **`0C00_0100_0002_0008`** | HMS `(0x0C000100, 0x00020008)` | `xcam` (Camera) | Failed to get image from Live View Camera (onboard AI temporarily disabled) | `0002` Serious | **`YELLOW` Degraded**: Mark `camera_degraded=True`; do NOT trigger false spaghetti pause; rely on thermal/HMS + notify user |
| **`0300_4015`** | `print_error` (`0x03004015` = `50348053`) | `mc` (Probe) | Nozzle clumping detection / nozzle offset calibration failed (rear bed hole probe blocked by blob or unseated hotend) | MC Fault | **`VERIFYING` / `AUTO_PAUSE`**: Printer halts prep; log `nozzle_clumping` defect for P6 & alert user to clean nozzle/rear pad |
| **`0300_400C`** | `print_error` (`0x0300400C` = `50348044`) | `mc` (Cancel) | Printing was cancelled by user | User Cancel | **Terminal `CANCELLED`**: Distinguish clean user cancel from hardware crash in `telemetry.json` and `ledger.jsonl` |
| **`0500_4003`** | `print_error` (`0x05004003`) | `ap` (File) | Print file parsing error (corrupt `.gcode.3mf` / eMMC transfer) | AP Fault | **Terminal `FAILED`**: Surface file-retransfer advisory |
| **`0300_0100_0001_0001..0008`** | HMS `0300_0100_0001_*` | `mc` (Heatbed) | Heatbed heater/sensor short (`0001`/`0006`), open (`0002`/`0007`), over-temp (`0003`), heating abnormality (`0008`) | `0001` Fatal | **`AUTO_PAUSE` (Critical Thermal)**: Immediate safety pause + critical alert + log `thermal_anomaly` |
| **`0300_0200_0001_0001..0009`** | HMS `0300_0200_0001_*` | `mc` (Hotend) | Nozzle heater/sensor short (`0001`/`0006`), open (`0002`/`0007`), over-temp (`0003`), unseated hotend (`0009`) | `0001` Fatal | **`AUTO_PAUSE` (Critical Thermal)**: Immediate safety pause + critical alert + log `thermal_anomaly` |
| **`0700_2[0-3]00_0002_0001`** | HMS `0700_2{slot-1}00_0002_0001` | `ams` (Slot 1–4) | AMS Slot `1..4` filament has run out | `0002` Serious | **`PAUSED_BY_PRINTER` / `YELLOW`**: Prompt user to load replacement spool & resume via 3D Studio |
| **`0700_2[0-3]00_0002_0002`** | HMS `0700_2{slot-1}00_0002_0002` | `ams` (Slot 1–4) | AMS Slot `1..4` is empty | `0002` Serious | **`YELLOW`**: Slot empty advisory |
| **`0700_2[0-3]00_0002_0003` / `0004`** | HMS `0700_2{slot-1}00_0002_0003/4` | `ams` (Slot 1–4) | Filament broken inside AMS (`0003`) or inside toolhead (`0004`) | `0002` Serious | **`PAUSED_BY_PRINTER` / `YELLOW`**: Inspect PTFE path / toolhead sensor (`ams_feed_fault`) |
| **`0700_2[0-3]00_0002_0009`** | HMS `0700_2{slot-1}00_0002_0009` | `ams` (Slot 1–4) | Failed to extrude filament from Slot `1..4` (clog/slip) | `0002` Serious | **`YELLOW` / `VERIFYING`**: Surface extruder/nozzle clog check (`nozzle_clog`) |
| **`0700_4000_0002_0001` / `0003` / `0004`** | HMS `0700_4000_0002_*` | `ams` (Buffer) | Filament buffer signal lost (`0001`), Hub comm abnormal (`0003`), buffer spring/tangle abnormal (`0004`) | `0002` Serious | **`YELLOW` / `PAUSED_BY_PRINTER`**: Check 6-pin cable, PTFE bend, spool tangle (`ams_tangle`) |
| **`0700_4500_0002_0001` / `0003`** | HMS `0700_4500_0002_*` | `ams` (Cutter) | Filament cutter sensor fault (`0001`) / cutter handle not released (`0003`) | `0002` Serious | **`PAUSED_BY_PRINTER`**: Inspect toolhead cutter blade/lever |
| **`0700_8010_*` & `0700_0100_*`** | HMS `0700_8010_*`, `0700_0100_*` | `ams` (Motor) | AMS assist motor overloaded (spool tangle / PTFE friction / motor fault) | `0001`/`0002` | **`YELLOW` / `PAUSED_BY_PRINTER`**: Check spool tangle / PTFE routing (`ams_tangle`) |

> **Audit Correction Needed in `src/harness/printer/telemetry.py`:** Line 39 currently labels `"0700_2000_0002_0001"` as `"AMS filament moisture / drying advised"`. Verified Bambu Wiki confirms `0700-2000-0002-0001` is **AMS Slot 1 filament runout** (and `2100`/`2200`/`2300` are Slots 2/3/4). Update `_HMS_KNOWN_MESSAGES` + add slot-pattern decoding (`070x_2[0-3]00_*`) and all verified `0C00_*` / `0300_*` codes while preserving existing `0300_1200_0002_0001`, `0300_1300_0002_0001`, and `0700_8010_0001_0002` test compatibility.

---

### 1.2 Verified MQTT Telemetry Fields (`payload["print"]`)

#### `stg_cur` Stage ID Classification (Critical for Edge CV False-Positive Suppression)

| Category | `stg_cur` IDs | Verified Stage Meanings | Watchdog Behavior |
| :--- | :--- | :--- | :--- |
| **Idle / None** | `-1`, `255` | Idle / no active stage | Watchdog `IDLE` (unless `gcode_state == RUNNING` with `layer_num >= 1` on firmware omitting `stg_cur`) |
| **Active Printing** | **`0`** | Active G-code extrusion (no prep/maintenance overlay) | **ONLY stage where Edge CV + steady-state thermal excursion monitoring are armed** (additionally gated on `layer_num >= 1`) |
| **Prep / Cal / Swap (Mask CV!)** | `1` (Auto bed leveling), `2` (Preheating heatbed), `3` (Vibration comp), `4` (Changing filament), `7` (Heating hotend), `8` (Calibrating extrusion), `9` (Scanning bed surface), `10` (Inspecting first layer), `11` (Identifying build plate), `12`/`18` (Calibrating lidar), `13` (Homing toolhead), `14` (Cleaning nozzle tip), `15` (Checking extruder temp), `19` (Calibrating extrusion flow), `22` (Filament unloading), `24` (Filament loading), `25`/`31` (Motor noise cal), `29` (Cooling chamber), `49` (Prepare) | Toolhead parked, wiping, purging, or changing AMS spool | **Mask Edge CV scoring & reset streak counter** (prevents false positives during purge/swap/leveling). Keep fatal thermal HMS & `0300_4015` active. |
| **User / G-Code Pause** | `5` (M400 pause), `16` (Paused by user), `30` (Paused by G-code) | Intentional pause | Watchdog `PAUSED_BY_USER` (no fault alert) |
| **Printer Fault Pause** | `6` (Filament runout), `17` (Front cover falling), `20` (Nozzle temp malfunction), `21` (Heatbed temp malfunction), `23` (Skipped step), `26` (AMS lost), `27` (Low fan speed), `28` (Chamber temp error), `32` (Nozzle filament covered / clumping), `33` (Cutter error), `34` (First layer error), `35` (Nozzle clog) | Firmware-initiated fault pause | Watchdog `PAUSED_BY_PRINTER` — capture diagnostic snapshot, log defect tag, alert human |

#### Additional P5 MQTT Telemetry Fields to Parse in `telemetry.py`

| Raw MQTT Field | Type / Wire Format | Normalized `PrinterTelemetrySnapshot` Field | Notes |
| :--- | :--- | :--- | :--- |
| `stg_cur` | `int` (`-1`, `0..49`, `255`) | `stage_id: int | None = None`, `stage_label: str | None = None` | Lookup table maps integer → plain-language label (`"Printing"`, `"Auto bed leveling"`, `"Changing filament"`, etc.) |
| `print_error` | `int` (`0` = ok; e.g. `50348044`) | `print_error_code: str | None = None` | `None` when `0`; else formatted `XXXX_XXXX` (e.g. `"0300_400C"`, `"0300_4015"`) |
| `mc_print_error_code` | `str \| int` (`"0"` = ok) | `mc_print_error_code: str | None = None` | `None` when `"0"` / `0` / empty; else normalized non-zero string |
| `spd_lvl` | `int` (`1..4`) | `speed_level: int | None = None` | `1=Silent`, `2=Standard`, `3=Sport`, `4=Ludicrous` (clamp/validate `1..4`) |
| `s_obj` | `list[int]` (defensively `list[dict]`) | `skipped_object_ids: list[int] = []` | Sorted deduplicated `identify_id`s currently skipped by firmware |
| `xcam` | `dict[str, Any]` | `xcam_spaghetti_detector: bool | None`, `xcam_first_layer_inspector: bool | None`, `xcam_buildplate_marker_detector: bool | None`, `xcam_print_halt: bool | None`, `xcam_halt_sensitivity: str | None` | Surfaces onboard NPU AI config (especially `[CAL-09]` low sensitivity reminder for black PETG-CF) |
| `ams.tray_now` | `str \| int` (`"0".."15"`, `"254"`, `"255"`) | `active_ams_tray: int | None = None` | `0..15` = `(ams_id * 4) + tray_id`, `254` = external spool (`vt_tray`), `255` = unloaded (`None` or explicit `255` normalized cleanly; store `int` `0..255` or `active_ams_slot: int | None` helper) |

> **Deep-Merge Note (`deep_merge_bambu_state`):** `s_obj` and `hms` are full-snapshot arrays (already replaced wholesale by the `else: result[key] = list(val)` branch in `telemetry.py:234`). `xcam` is a nested dict and deep-merges cleanly.

---

### 1.3 Verified LAN MQTT Command Payloads (`device/<SERIAL>/request`)

All commands increment `self._next_seq()` (`sequence_id: str`) and publish over TLS `:8883` via `BambuP2SLanAdapter._publish()`:

1. **Resume Print (`app_resume_print` — Human-Only):**
   ```json
   {
     "print": {
       "sequence_id": "42",
       "command": "resume"
     }
   }
   ```
2. **Stop / Cancel Print (`app_stop_print` — Human-Only):**
   ```json
   {
     "print": {
       "sequence_id": "43",
       "command": "stop"
     }
   }
   ```
3. **Skip Objects (`app_skip_objects` — Human-Only):**
   ```json
   {
     "print": {
       "sequence_id": "44",
       "command": "skip_objects",
       "obj_list": [52, 652]
     }
   }
   ```
   - **Critical Skip-Objects Safety Rules:**
     - `obj_list` MUST contain integer `identify_id` values from `Metadata/slice_info.config` / `Metadata/plate_1.json`.
     - Send the **cumulative union** `sorted(set(telemetry.skipped_object_ids) | set(requested_ids))` so previously skipped objects remain skipped across firmware revisions.
     - Require `plate_objects` catalog length `>= 2` and `<= 64`, `label_object_enabled is True`, every requested ID present in `plate_objects`, printer in `{RUNNING, PAUSE}`, and **forbid skipping all remaining unskipped objects** (if user selects the last surviving object, return structured block advising `app_stop_print` instead).
4. **Chamber Light (`ledctrl` — Already Implemented in `lan_adapter.py:227-240`):**
   ```json
   {
     "system": {
       "sequence_id": "45",
       "command": "ledctrl",
       "led_node": "chamber_light",
       "led_mode": "on",
       "led_on_time": 500,
       "led_off_time": 500,
       "loop_times": 0,
       "interval_time": 0
     }
   }
   ```

---

### 1.4 `.gcode.3mf` Object Catalog Schema (`slice_info.config` + `plate_1.json`)

Inside sliced `iterations/vNNN/plate.gcode.3mf` (ZIP archive):

1. **`Metadata/slice_info.config` (XML):**
   ```xml
   <plate>
     <metadata key="index" value="1"/>
     <metadata key="label_object_enabled" value="true"/>
     <object identify_id="1610" name="Clock Housing" skipped="false" />
     <object identify_id="1611" name="Bracket Lid" skipped="false" />
   </plate>
   ```
2. **`Metadata/plate_1.json` (JSON sidecar per plate):**
   ```json
   {
     "bbox_objects": [
       {
         "area": 11486.56,
         "bbox": [5.0, 41.2, 175.0, 138.8],
         "id": 1610,
         "layer_height": 0.2,
         "name": "Clock Housing"
       }
     ],
     "bed_type": "textured_plate",
     "nozzle_diameter": 0.4,
     "version": 2
   }
   ```
- **Parsing Strategy (`src/harness/validators/slicer_qa.py`):**
  - Extend `_parse_slice_info_xml()` to extract `label_object_enabled: bool` and `<object identify_id="..." name="..." skipped="..."/>` entries.
  - Read optional `Metadata/plate_1.json` (bounded by `_MAX_XML_BYTES`, strict JSON dict validation) and join `bbox_objects` by `id == identify_id` to attach `bbox_mm: tuple[float, float, float, float]` (`[min_x, min_y, max_x, max_y]` in bed mm, `0..256`) and `area_mm2: float`.
  - Populate `SlicerQAReport.label_object_enabled: bool = False` and `SlicerQAReport.plate_objects: list[PlateObjectInfo] = []`, and carry `plate_objects` + `label_object_enabled` into `StagedPrintTicket` during `stage_print_job()` so 3D Studio's Live Print Monitor can render an interactive **2D Textured PEI Plate Skip-Object Map** immediately without re-unzipping `plate.gcode.3mf`!

---

## 2. Local Edge CV (PrintGuard) & `go2rtc` Snapshot Architecture

### 2.1 Zero-Contention Camera Capture (`go2rtc` + `BambuP2SLanAdapter`)

- **Hardware Bottleneck:** P2S 1080p RTSPS (`rtsps://bblp:<ACCESS_CODE>@<IP>:322/streaming/live/1`) drops/stalls when multiple clients pull simultaneously (e.g., Bambu Studio + Watchdog + Pre-Flight button).
- **Recommended Local Multiplexer (`go2rtc`):**
  ```yaml
  # Local go2rtc.yaml (runs on host loopback 127.0.0.1:1984)
  streams:
    p2s:
      - rtsps://bblp:<ACCESS_CODE>@<P2S_IP>:322/streaming/live/1
  ```
  - Snapshot URL stored inside macOS Keychain `PrinterCredentials.go2rtc_frame_url`:
    `http://127.0.0.1:1984/api/frame.jpeg?src=p2s` (optionally `&cache=2s` to throttle repeated pulls).
- **Existing Code Status (`lan_adapter.py:527-652`):** `BambuP2SLanAdapter.capture_bed_snapshot()` ALREADY implements:
  1. `self._camera_lock` serialization.
  2. `go2rtc` streaming HTTP download with 10 MiB hard cap + Pillow decode/verify + atomic write + secret redaction.
  3. Fallback `ffmpeg` RTSPS capture passing URL over stdin `ffconcat` (zero `access_code` in `argv` or logs).
- **Security Boundary:** `go2rtc_frame_url` NEVER enters `StudioStatePayload`, CSP `connectDomains`, or browser JS. The Watchdog saves snapshots into `projects/<pid>/prints/<pNNN>/snapshots/<ts>.jpg`, and 3D Studio fetches them read-only through `LoopbackAssetServer` (`/projects/<pid>/prints/<pNNN>/snapshots/<ts>.jpg`, already allowlisted in `asset_server.py:50-51` and validated by `sanitize_bed_snapshot_url()`).

### 2.2 Pluggable PrintGuard Edge CV Engine (`src/harness/watchdog/cv_engine.py`)

Verified facts on **PrintGuard** (`oliverbravery/PrintGuard`):
- Self-hosted local FastAPI server (default `http://127.0.0.1:8000`) + lightweight **ShuffleNetV2 Prototypical Network** vision models (`Standard` / `Light` ~10–13 MB) exported for **ONNX Runtime** (auto-selecting CoreML EP on macOS arm64 / Apple M5 Pro, or CPU EP) and LiteRT.
- Exposes unauthenticated `GET /api/health` and scoped Bearer-token REST endpoints under `/api/v1/` (live OpenAPI spec at `/api/v1/openapi.json`) producing continuous defect confidence scores `score ∈ [0.0, 1.0]` with EWMA smoothing and consecutive-frame streak gating.

**Three-Mode Pluggable Architecture (Zero Hard Dependencies, Fail-Safe No-Op Fallback):**

| Backend Mode | Activation | Behavior & Constraints |
| :--- | :--- | :--- |
| **`http` (PrintGuard Sidecar)** | `HARNESS_PRINTGUARD_URL` (e.g. `http://127.0.0.1:8000`), optional `HARNESS_PRINTGUARD_TOKEN` + `HARNESS_PRINTGUARD_SCORE_PATH` (default `/api/v1/score` or `/api/v1/detect`) | **Loopback-only SSRF guard** (rejects non-loopback hosts unless explicit `HARNESS_PRINTGUARD_ALLOW_LAN=1` for local RFC1918). Probes `GET /api/health` with short `2.0 s` timeout. POSTs JPEG frame (`multipart/form-data`, `file`), tolerantly parses `score` / `prediction.score` / `failure_probability` ∈ `[0.0, 1.0]` + optional `defect_class`. On connection error/timeout → degrades cleanly to `available=False` (never crashes Watchdog!). |
| **`onnx` (Direct Local ONNX Runtime)** | `HARNESS_PRINTGUARD_ONNX_MODEL=/path/to/model.onnx` (+ optional `HARNESS_PRINTGUARD_PROTOTYPES=/path/to/prototypes.npz`) | **Strictly lazy import** of `onnxruntime` and `PIL` inside `score_image()` — NEVER added as required dependency in `pyproject.toml` and NEVER imported at module import time! Prefers `CoreMLExecutionProvider` → `CPUExecutionProvider`. Resizes RGB image to `224×224`, ImageNet normalizes `(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])` NCHW `float32`. Supports both binary/2-class logits (`softmax[1]`/`sigmoid`) and prototypical embeddings (`L2` distance softmax against `[ok_centroid, defect_centroid]`). |
| **`none` (Graceful No-Op Fallback)** | Default when neither env var is configured or backend unreachable | Returns `EdgeCvReading(available=False, backend="none", status_note="Edge CV not configured — P2S onboard NPU + thermal watchdog active")`. Zero crashes, zero fake scores. |

#### Harness-Side EWMA Smoothing & Material-Aware Thresholds

Regardless of backend, the Watchdog owns deterministic EWMA smoothing (`alpha = 0.30`):
$$s_t = \alpha \cdot p_t + (1 - \alpha) \cdot s_{t-1}, \qquad s_0 = 0.0$$

| Material Profile | `yellow_threshold` | `verify_threshold` | Consecutive Frames `K` | Default Poll Interval | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **PLA Basic** (default) | `0.55` | `0.75` | `3` frames (~45 s) | `15 s` | Good contrast on Textured PEI |
| **PETG-CF (Black Matte)** | `0.65` | `0.85` | `4` frames (~60 s) | `15 s` | Higher threshold honors `[CAL-09]` low-sensitivity rule for dark matte CF |

- **EWMA Reset Rules:** Reset `ewma_score = 0.0` and `consecutive_defect_frames = 0` whenever: (a) `stg_cur != 0` (filament change / wipe / leveling), (b) printer transitions `PAUSE -> RUNNING` (resume), or (c) a new `print_id` begins.

---

## 3. Codebase Integration Audit & P5 → P6 Handoff Gaps

### 3.1 Audited Files & Concrete Integration Points

| File | Current Status | P5 Integration Requirement |
| :--- | :--- | :--- |
| `src/harness/contracts.py` | Strict `extra="forbid"`, synced 1:1 to TS via `scripts/sync_studio_types.py` | Add P5 enums/models (`PlateObjectInfo`, `WatchdogHealth`, `EdgeCvReading`, `WatchdogAlert`, `AirQualityTimerState`, `WatchdogStatusSnapshot`, `PrintTelemetryLog`) + backward-compatible optional fields on `PrinterTelemetrySnapshot`, `SlicerQAReport`, `StagedPrintTicket`, `StudioStatePayload` + new `LedgerEntry.event_type` literals (`print_resumed`, `print_stopped`, `objects_skipped`, `watchdog_alert`, `watchdog_auto_paused`, `chamber_light_toggled`). |
| `src/harness/printer/telemetry.py` | Pure stdlib+contracts (zero `PIL`/`paho`/`httpx`). Missing `stg_cur`, `print_error`, `spd_lvl`, `s_obj`, `xcam`, `tray_now`, P2S `0C00_*` HMS codes; `0700_2000_0002_0001` mislabeled. | Add verified HMS lookup + `070x_2[0-3]00_*` slot decoder, `decode_print_error()`, `CURRENT_STAGE_LABELS`, and parse all P5 MQTT fields in `parse_p2s_telemetry_payload()`. Maintain 0 network/PIL imports! |
| `src/harness/printer/base.py` | Abstract `PrinterAdapter` with `@final` `start_print`, `start_ams_drying`, plus `pause_print`, `set_chamber_light`, `capture_bed_snapshot`. | Add abstract methods `resume_print() -> bool`, `stop_print() -> bool`, `skip_objects(obj_ids: Sequence[int]) -> bool`. |
| `src/harness/printer/lan_adapter.py` | TLS MQTT `:8883`, implicit FTPS `:990`, `go2rtc`/RTSPS `:322` snapshots, `build_chamber_light_command`. | Add `build_resume_command()`, `build_stop_command()`, `build_skip_objects_command(obj_ids)` and implement `resume_print()`, `stop_print()`, `skip_objects()` with state validation + cumulative `s_obj` merge. |
| `src/harness/printer/mock_adapter.py` | Offline P2S simulator with full safety gates. | Implement `resume_print()`, `stop_print()`, `skip_objects()`, plus test helpers `set_stage(stg_cur)`, `set_print_error(code)`, `set_speed_level(lvl)`, `set_xcam(...)`, `inject_thermal_fault(...)`. |
| `src/harness/guards/print_guard.py` | Stages `prints/pNNN/staged.json`, enforces SHA-256 & AMS drying gates. | Propagate `plate_objects` and `label_object_enabled` from `SlicerQAReport` into `StagedPrintTicket`. Add `verify_pause_evidence(...)`, `verify_resume_print(...)`, `verify_skip_objects(...)` pure fail-closed gate functions. |
| `src/harness/mcp/runtime.py` & `tools_printer.py` | 14 model-visible tools + 8 `APP_ONLY_META` (`visibility: ["app"]`) tools. `test_mcp_protocol.py` enforces exact set parity against `MODEL_VISIBLE_TOOL_NAMES` and `APP_ONLY_TOOL_NAMES`. | Own optional `PrintWatchdogService` on `HarnessFastMCP` (stopped cleanly in `server.close()`!). Add model-visible read-only `get_print_watchdog_status`, upgrade `pause_print` with fail-closed evidence gate, and add **human-only `APP_ONLY_META` tools**: `app_resume_print`, `app_stop_print`, `app_skip_objects`, `app_set_chamber_light`, `app_acknowledge_watchdog_alert`. |
| `src/harness/validators/slicer_qa.py` | Parses `Metadata/slice_info.config` (time, weight, filaments, warnings) and `plate_*.gcode`. | Extend to parse `<object identify_id name skipped>`, `label_object_enabled`, and `Metadata/plate_1.json` `bbox_objects` → `SlicerQAReport.plate_objects`. |
| `src/harness/memory/retro_harvest.py` | **GAP FOUND:** Currently reads ONLY `ledger.jsonl`, `review.json`, and `postmortem/*.json` — does NOT read `prints/pNNN/telemetry.json` or `prints/pNNN/snapshots/`! | Upgrade `retro_harvest.py` to ingest `prints/*/telemetry.json` (`PrintTelemetryLog` or legacy `PrinterTelemetrySnapshot`), fold Watchdog anomalies (`spaghetti`, `nozzle_clumping`, `nozzle_clog`, `thermal_anomaly`, `ams_tangle`, `bed_adhesion`, `camera_degraded`) into `recurring_defects` & `_DEFECT_TO_CAL_RULE` (`[CAL-07..10]`), and list saved `snapshots/` evidence paths in `RetroHarvestPacket`. |
| `src/harness/studio_state.py` & `asset_server.py` | `asset_server.py` ALREADY allowlists `.jpg`/`.png`/`.json` under `/projects/`. `studio_state.py` sanitizes `bed_snapshot_path`. | Add `watchdog: WatchdogStatusSnapshot | None = None` to `StudioStatePayload` (sanitizing all snapshot URLs via `sanitize_bed_snapshot_url()`). |
| `src/harness/cli.py` | `project`, `memory`, `check-lock`. | Add optional read-only `harness print status <project> [--json]` (or `harness watchdog status`) if helpful; strictly NO physical start/resume/stop CLI flags that agents could invoke via Bash! |
| `studio/src/` | 4 tabs (`Decisions`, `QA`, `Pins`, `Pre-Flight`), manual Refresh only, `1.78 MiB` bundle (`< 8 MiB` cap). | Add 5th `Monitor` tab (`LivePrintMonitorTab.tsx` + `SkipObjectsPlateMap.tsx`), Watchdog pill in `TopHeader.tsx`, visibility-aware 5 s auto-poll in `useStudioBridge.ts` during active print, and bridge methods for `app_resume_print`, `app_stop_print`, `app_skip_objects`, `app_set_chamber_light`, `app_acknowledge_watchdog_alert`. |

### 3.2 Critical Backward-Compatibility Gotchas Found During Audit

1. **`pause_print` Existing Tests:** `tests/test_mcp_print_and_ams_gates.py:162` and `tests/test_mcp_tools_unit.py:320` call `pause_print({"project_id": pid})` with no evidence/reason on a healthy `MockP2SAdapter` in `RUNNING` state. When enabling fail-closed evidence rules on `pause_print`, update those test calls to pass `human_requested=True` (or inject an active HMS/Watchdog alert) AND add dedicated adversarial tests verifying unbacked autonomous `pause_print` on a healthy `GREEN` print is rejected (`error="pause_evidence_required"`).
2. **`sync_studio_types.py` Parity Gate:** `make check` runs `scripts/sync_studio_types.py --check` and `tests/test_studio_types_sync.py`. Every new Pydantic model/enum in `contracts.py` MUST be listed in `__all__`, use only TS-mappable annotations, and immediately regenerate `studio/src/types/contracts.generated.ts`.
3. **`instruction_qa.py` & `AGENTS.md` Budget:** `AGENTS.md` is capped at `100` lines (currently `62` lines). Any new human-only `app_*` tools added to `AGENTS.md` keep it well under 100 lines, and `make sync-adapters` must mirror skill updates across `.agents/`, `.claude/`, and `plugin/`.
4. **No Bash Bypass Surface:** Never add `resume`/`stop`/`skip-objects` commands to `harness` CLI (`src/harness/cli.py`), because `PreToolUse` / agent Bash access could otherwise invoke them bypassing `APP_ONLY_META`!

---

## 4. Exact Pydantic Contracts & `StudioStatePayload` Additions (`src/harness/contracts.py`)

All new models inherit from `HarnessModel` (`extra="forbid"`) and are exported in `contracts.__all__` for automatic TypeScript generation:

```python
class WatchdogHealth(StrEnum):
    """High-level Phase P5 Live Print Watchdog state machine status."""
    IDLE = "idle"
    PREPARING = "preparing"
    GREEN = "green"
    YELLOW = "yellow"
    VERIFYING = "verifying"
    PAUSED_BY_WATCHDOG = "paused_by_watchdog"
    PAUSED_BY_PRINTER = "paused_by_printer"
    PAUSED_BY_USER = "paused_by_user"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    OFFLINE = "offline"


class PlateObjectInfo(HarnessModel):
    """Single sliced object instance from Metadata/slice_info.config + plate_1.json."""
    identify_id: int = Field(ge=0)
    name: str = Field(min_length=1)
    bbox_mm: tuple[float, float, float, float] | None = None  # [min_x, min_y, max_x, max_y]
    area_mm2: float | None = Field(default=None, ge=0.0)
    skipped: bool = False


class EdgeCvReading(HarnessModel):
    """Latest local PrintGuard ONNX/HTTP edge CV inference + harness EWMA state."""
    available: bool = False
    backend: Literal["none", "http", "onnx"] = "none"
    evaluated_at: datetime | None = None
    raw_score: float | None = Field(default=None, ge=0.0, le=1.0)
    ewma_score: float | None = Field(default=None, ge=0.0, le=1.0)
    ewma_alpha: float = Field(default=0.30, gt=0.0, le=1.0)
    yellow_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    verify_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    consecutive_defect_frames: int = Field(default=0, ge=0)
    required_consecutive_frames: int = Field(default=3, ge=1)
    defect_class: str | None = None
    masked_by_stage: bool = False
    status_note: str = ""


class WatchdogAlert(HarnessModel):
    """Structured anomaly or operational advisory raised by the P5 Watchdog."""
    alert_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=utc_now)
    severity: Severity
    category: Literal[
        "spaghetti",
        "nozzle_clumping",
        "nozzle_clog",
        "thermal_anomaly",
        "ams_fault",
        "build_plate_marker",
        "camera_degraded",
        "air_quality_2h_pla",
        "air_quality_post_print",
        "petg_cf_cooldown",
        "printer_paused_fault",
        "other",
    ]
    title: str = Field(min_length=1)
    message: str = Field(min_length=1)
    hms_codes: list[str] = Field(default_factory=list)
    print_error_code: str | None = None
    cv_raw_score: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_ewma_score: float | None = Field(default=None, ge=0.0, le=1.0)
    snapshot_rel_url: str | None = None
    snapshot_sha256: Sha256Hex | None = None
    recommended_action: Literal["monitor", "inspect", "pause", "skip_object", "ventilate", "wait_cooldown"] = "inspect"
    auto_paused: bool = False
    acknowledged: bool = False


class AirQualityTimerState(HarnessModel):
    """15 m² home-office air quality & PETG-CF plate cooldown timer state."""
    material_profile: Literal["pla_basic", "petg_cf", "other"] = "pla_basic"
    window_ventilation_required: bool = False
    pla_2h_threshold_reached: bool = False
    elapsed_print_s: int = Field(default=0, ge=0)
    post_print_purify_active: bool = False
    post_print_purify_remaining_s: int = Field(default=0, ge=0)
    post_print_purify_target_s: int = Field(default=1200, ge=0)  # 20 min HEPA+carbon
    petg_cf_cooldown_active: bool = False
    bed_temp_c: float = 0.0
    bed_safe_to_remove: bool = True  # True unless PETG-CF finished & bed_temp_c > 35.0 C
    advisory_text: str = ""


class WatchdogStatusSnapshot(HarnessModel):
    """Live P5 Watchdog snapshot embedded in StudioStatePayload & get_print_watchdog_status."""
    active: bool = False
    project_id: str | None = None
    print_id: str | None = None
    iteration: VersionTag | None = None
    health: WatchdogHealth = WatchdogHealth.IDLE
    updated_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    camera_degraded: bool = False
    latest_snapshot_url: str | None = None
    latest_snapshot_sha256: Sha256Hex | None = None
    latest_snapshot_at: datetime | None = None
    edge_cv: EdgeCvReading = Field(default_factory=EdgeCvReading)
    air_timers: AirQualityTimerState = Field(default_factory=AirQualityTimerState)
    active_alerts: list[WatchdogAlert] = Field(default_factory=list)
    plate_objects: list[PlateObjectInfo] = Field(default_factory=list)
    label_object_enabled: bool = False
    skipped_object_ids: list[int] = Field(default_factory=list)
    can_resume: bool = False
    can_stop: bool = False
    can_skip_objects: bool = False
    temp_history: list[tuple[int, float, float, float, float]] = Field(default_factory=list)
    # Compact bounded ring (<= 60 points): (elapsed_s, nozzle_c, nozzle_tgt_c, bed_c, bed_tgt_c)


class PrintTelemetrySample(HarnessModel):
    """Downsampled time-series telemetry sample persisted for P6 postmortem."""
    timestamp: datetime = Field(default_factory=utc_now)
    elapsed_s: int = Field(default=0, ge=0)
    state: PrinterRunState
    stage_id: int | None = None
    layer_num: int = Field(default=0, ge=0)
    progress_pct: int = Field(default=0, ge=0, le=100)
    nozzle_temp_c: float = 0.0
    nozzle_target_c: float = 0.0
    bed_temp_c: float = 0.0
    bed_target_c: float = 0.0
    chamber_temp_c: float | None = None
    ams_humidity_pct: int | None = None
    cv_ewma_score: float | None = Field(default=None, ge=0.0, le=1.0)


class PrintTelemetryLog(HarnessModel):
    """Durable P5 -> P6 telemetry handoff persisted to prints/pNNN/telemetry.json."""
    schema_version: str = "1.0"
    project_id: str = Field(min_length=1)
    print_id: str = Field(min_length=1)
    iteration: VersionTag
    material_ids: list[str] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None
    duration_s: int = Field(default=0, ge=0)
    final_health: WatchdogHealth = WatchdogHealth.IDLE
    final_printer_state: PrinterRunState = PrinterRunState.UNKNOWN
    max_layer_reached: int = Field(default=0, ge=0)
    total_layers: int = Field(default=0, ge=0)
    peak_nozzle_temp_c: float = 0.0
    peak_bed_temp_c: float = 0.0
    peak_chamber_temp_c: float | None = None
    max_ams_humidity_pct: int | None = None
    pause_count: int = Field(default=0, ge=0)
    auto_pause_count: int = Field(default=0, ge=0)
    skipped_object_ids: list[int] = Field(default_factory=list)
    hms_codes_seen: list[str] = Field(default_factory=list)
    print_errors_seen: list[str] = Field(default_factory=list)
    inferred_defects: list[str] = Field(default_factory=list)  # Canonical tags matching retro_harvest._DEFECT_TO_CAL_RULE
    alerts: list[WatchdogAlert] = Field(default_factory=list)
    snapshot_rel_paths: list[str] = Field(default_factory=list)
    samples: list[PrintTelemetrySample] = Field(default_factory=list)  # Capped <= 360 points
```

**Backward-Compatible Additions to Existing Models:**
- `PrinterTelemetrySnapshot`: add `stage_id: int | None = None`, `stage_label: str | None = None`, `print_error_code: str | None = None`, `mc_print_error_code: str | None = None`, `speed_level: int | None = Field(default=None, ge=1, le=4)`, `skipped_object_ids: list[int] = Field(default_factory=list)`, `active_ams_tray: int | None = Field(default=None, ge=0, le=255)`, `xcam_spaghetti_detector: bool | None = None`, `xcam_first_layer_inspector: bool | None = None`, `xcam_buildplate_marker_detector: bool | None = None`, `xcam_print_halt: bool | None = None`, `xcam_halt_sensitivity: str | None = None`.
- `SlicerQAReport` & `StagedPrintTicket`: add `label_object_enabled: bool = False`, `plate_objects: list[PlateObjectInfo] = Field(default_factory=list)`.
- `StudioStatePayload`: add `watchdog: WatchdogStatusSnapshot | None = None`.
- `PrintFiles` (`src/harness/config.py`): add `SNAPSHOTS_DIR: Final[str] = "snapshots"`.

---

## 5. Watchdog State Machine, Safety Thresholds & Tool Boundaries

### 5.1 State Transitions & False-Positive Gating

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> PREPARING : app_start_print / PREPARE
    PREPARING --> GREEN : state=RUNNING && stg_cur==0 && layer>=1
    PREPARING --> VERIFYING : HMS 0300_4015 / clumping / critical thermal
    GREEN --> PREPARING : stg_cur != 0 (AMS swap / wipe)
    GREEN --> YELLOW : CV EWMA >= yellow OR camera degraded OR 2h PLA air
    GREEN --> VERIFYING : NPU spaghetti / clumping / thermal drop / CV streak >= K
    YELLOW --> GREEN : EWMA < yellow && alerts cleared
    YELLOW --> VERIFYING : CV EWMA >= verify for K frames OR clumping HMS
    VERIFYING --> PAUSED_BY_WATCHDOG : Tier A confirmed (thermal / clumping / dual-signal CV)
    VERIFYING --> GREEN : Verification clean & human dismissed
    GREEN --> PAUSED_BY_USER : state=PAUSE && stg_cur in {5,16,30}
    GREEN --> PAUSED_BY_PRINTER : state=PAUSE && fault stg_cur / AMS HMS
    PAUSED_BY_WATCHDOG --> GREEN : app_resume_print (human confirmed)
    PAUSED_BY_PRINTER --> GREEN : app_resume_print (human confirmed)
    PAUSED_BY_USER --> GREEN : app_resume_print
    GREEN --> COMPLETED : state=FINISH (starts 20m air + PETG-CF <35C timers)
    PAUSED_BY_WATCHDOG --> CANCELLED : app_stop_print / print_error=0300_400C
    GREEN --> FAILED : state=FAILED && print_error != 0300_400C
```

### 5.2 Thermal Failure & Hardware Thresholds

Evaluated ONLY when `online is True` and `state is PrinterRunState.RUNNING` and `stage_id == 0` (steady-state printing):
- **Hotend drop / runaway:** `nozzle_target_c >= 170.0` AND `abs(nozzle_temp_c - nozzle_target_c) > 15.0` sustained for **`>= 45 s`** → `thermal_anomaly` → **Immediate Tier A Auto-Pause**.
- **Hotend sensor rail fault (instant):** `nozzle_temp_c < 5.0` (open thermistor) OR `nozzle_temp_c > 310.0` (over-temp) → **Immediate Tier A Auto-Pause**.
- **Heatbed drop / runaway:** `bed_target_c >= 40.0` AND `abs(bed_temp_c - bed_target_c) > 10.0` sustained for **`>= 90 s`** → `thermal_anomaly` → **Immediate Tier A Auto-Pause**.
- **HMS Critical Thermal:** any `0300_0100_0001_*` or `0300_0200_0001_*` → **Immediate Tier A Auto-Pause** (even during `PREPARE`).

### 5.3 Snapshot Capture Cadence & Disk Retention (`prints/pNNN/snapshots/`)

- **Automatic captures:** print start (`start.jpg`), first-layer completion (`layer_001.jpg`), periodic keyframes every `300 s` (5 min), every `VERIFYING` / `AUTO_PAUSE` / `PAUSED_BY_PRINTER` trigger (`verify_<ts>.jpg`), and job completion (`finish.jpg`).
- **Chamber LED Rule:** Before any `VERIFYING` capture, if `telemetry.chamber_light_on is False`, Watchdog turns LED ON (`set_chamber_light(True)`), waits `<= 1.0 s`, then captures.
- **Bounded Disk Cap:** Keep all `start`/`layer_001`/`verify_*`/`finish` snapshots, and cap periodic keyframes at **24 most recent** (FIFO prune older periodic frames) so a 12-hour print stays `< 15 MiB`.

### 5.4 Fail-Closed `pause_print` Evidence Rules (Model-Visible)

`pause_print(project_id=None, reason="", evidence_kind=None, snapshot_sha256=None, human_requested=False)`:
- **Allowed when ANY of:**
  1. `human_requested is True` (explicit operator request in chat), **OR**
  2. Live printer/watchdog has **verifiable anomaly evidence**:
     - Active `Severity.CRITICAL`/`FAIL` HMS alert, OR
     - Clumping/spaghetti HMS (`0C00_0300_0003_0008`, `0C00_0300_0002_001C`, `0C00_0300_0002_000E`), OR
     - Non-zero `print_error_code` / `mc_print_error_code` / fault `stage_id` (`{6, 17, 20, 21, 23, 26, 27, 28, 32, 33, 34, 35}`), OR
     - Active Watchdog `health in {YELLOW, VERIFYING}` with an unacknowledged defect alert (if `snapshot_sha256` supplied, verify constant-time match against on-disk snapshot file!).
  3. Printer is NOT in `{RUNNING, PREPARE}` (safe no-op returning `paused=False`).
- **Blocked fail-closed (`error="pause_evidence_required"`, `paused=False`, logged to `ledger.jsonl`)** if printer is actively `RUNNING` in healthy `GREEN` state with `human_requested=False` and zero verifiable anomaly evidence.

### 5.5 Human-Only App Tools (`meta=APP_ONLY_META`, `visibility: ["app"]`)

All physical recovery and destructive print controls remain strictly **invisible to the LLM** and callable ONLY by human button clicks inside 3D Studio:

| Tool (`APP_ONLY_TOOL_NAMES`) | Required Human Confirmation & Fail-Closed Interlocks |
| :--- | :--- |
| **`app_resume_print`** `(project_id, print_id, human_issue_resolved_confirmed=False)` | Requires `human_issue_resolved_confirmed is True`, `telemetry.online is True`, `telemetry.state is PAUSE`, **zero `Severity.CRITICAL` HMS alerts**, zero active hotend-clumping HMS (`0C00_0300_0002_001C`/`000E`). Resets Watchdog EWMA streak & logs `print_resumed`. |
| **`app_stop_print`** `(project_id, print_id, human_cancel_confirmed=False, reason="")` | Requires `human_cancel_confirmed is True`, `telemetry.online is True`, `telemetry.state in {PREPARE, RUNNING, PAUSE}`. Sends MQTT `stop`, marks `staged.json` `status="cancelled"`, finalizes `prints/pNNN/telemetry.json`, starts 20-min post-print air timer, logs `print_stopped`. |
| **`app_skip_objects`** `(project_id, print_id, object_ids: list[int], human_skip_confirmed=False)` | Requires `human_skip_confirmed is True`, `telemetry.online is True`, `telemetry.state in {RUNNING, PAUSE}`, `label_object_enabled is True`, `len(plate_objects) >= 2`, non-empty `object_ids` all valid in `plate_objects`, and `len(all_ids - (existing_s_obj | new_ids)) >= 1` (never skip last remaining object — direct to `app_stop_print`). Publishes cumulative `obj_list`, logs `objects_skipped`. |
| **`app_set_chamber_light`** `(on: bool, project_id=None)` | Calls `adapter.set_chamber_light(on)`, logs `chamber_light_toggled`. |
| **`app_acknowledge_watchdog_alert`** `(project_id, print_id, alert_id, dismiss=True)` | Marks `WatchdogAlert.acknowledged = True`, clears `VERIFYING`/`YELLOW` back to `GREEN` if no other active alerts remain. |

**Model-Visible Read-Only Companion (`MODEL_VISIBLE_TOOL_NAMES`):**
- **`get_print_watchdog_status`** `(project_id=None)`: Returns `WatchdogStatusSnapshot` (sanitized loopback snapshot URLs, EWMA scores, active alerts, 15 m² air timers, skippable objects) — strictly read-only, `< 950 KiB`.

---

## 6. 3D Studio Live Print Monitor UI Specification (`studio/src/`)

### 6.1 Navigation, Polling & Zero-Bloat Constraints

1. **5th Inspector Tab (`InspectorDrawer.tsx` & `studio/src/types/studio.ts`):**
   - Extend `InspectorTab = "decisions" | "qa" | "pins" | "preflight" | "monitor"`.
   - Switch tab strip from `grid-cols-4` to `grid-cols-5`; `"Monitor"` tab displays a pulsing dot (`emerald` = GREEN, `amber` = YELLOW, `red` = VERIFYING/PAUSED_BY_WATCHDOG) whenever a print is active.
   - Auto-select `"monitor"` tab when `payload.state.phase === "print"` and `telemetry.state in {"PREPARE", "RUNNING", "PAUSE"}` (unless user manually clicked another tab during the same print).
2. **Top Header Watchdog Pill (`TopHeader.tsx`):**
   - Show compact Watchdog status badge (`GREEN`, `VERIFYING`, `PAUSED`, `AIR 18m`, `COOL 48°C`) alongside the existing P2S status pill; clicking it focuses the `Monitor` tab.
3. **Visibility-Aware Live Polling (`useStudioBridge.ts`):**
   - When `telemetry.state in {"PREPARE", "RUNNING", "PAUSE"}` OR `watchdog.active === true` OR `watchdog.air_timers.post_print_purify_active === true`: poll `fetchStudioState` every **`5000 ms`** while `!document.hidden` (abort-safe on unmount/project switch; does NOT trigger `useModelAssets` GLB reload because `preview_glb_url` is unchanged).
4. **Zero New npm Dependencies:** Pure React + Tailwind + `lucide-react` + inline SVG (`< 8 KiB` gzipped impact on the `1.78 MiB` single-file bundle; zero external network requests; zero `localStorage` dependency).

### 6.2 `LivePrintMonitorTab.tsx` Card Layout

1. **Print Progress & Telemetry Strip:**
   - Watchdog Health badge (`GREEN` / `YELLOW` / `VERIFYING` / `PAUSED` / `COMPLETED`) + stage label (`stage_label`, e.g., `"Printing"` vs `"Changing filament"` — clearly noting `"Edge CV masked during filament swap"` when `masked_by_stage === true`).
   - Progress bar (`progress_pct%`), `Layer layer_num / total_layer_num`, ETA (`remaining_time_min`), speed profile (`Silent`/`Standard`/`Sport`/`Ludicrous`), active AMS tray highlight (`active_ams_tray`).
   - Nozzle (`actual / target °C`), Bed (`actual / target °C`), Chamber (`°C`), AMS RH (`%`) + lightweight inline SVG dual-trace sparkline from `watchdog.temp_history`.
2. **Live Bed Camera Feed & Edge CV Readout:**
   - Displays `watchdog.latest_snapshot_url` (or `telemetry.bed_snapshot_path`) with cache-busted timestamp, Chamber LED ON/OFF toggle (`app_set_chamber_light`), and manual Refresh Photo button (`app_capture_bed_snapshot`).
   - Edge CV bar: when `edge_cv.available === true`, shows raw score, EWMA score, streak `k / K`, and material threshold (`PLA` vs `PETG-CF Low`); when `available === false`, shows honest `"Edge CV: Not Configured (P2S Onboard NPU + Thermal Active)"`.
3. **Active Watchdog Alerts Banner (when `active_alerts.length > 0`):**
   - Renders each `WatchdogAlert` with plain-language explanation, HMS/`print_error` badge, verification thumbnail, and `[Dismiss / False Alarm]` (`app_acknowledge_watchdog_alert`) button.
4. **15 m² Office Air Quality & PETG-CF Cooldown Card:**
   - Active print: shows HEPA H13 + carbon reminder, live elapsed timer, and amber banner if PETG-CF or PLA `>= 2 h` (`window_ventilation_required`).
   - Post-print: live `20:00` purification countdown + PETG-CF Textured PEI cooldown gate (`"Wait: Bed 58 °C → < 35 °C before flexing"`).
5. **Interactive 2D Skip-Objects Plate Map (`SkipObjectsPlateMap.tsx`):**
   - Shown whenever `plate_objects.length >= 2` and `state in {"RUNNING", "PAUSE"}`.
   - `256 × 256 mm` SVG bed grid (with `18 × 28 mm` front-left cutter keep-out zone) drawing each `PlateObjectInfo.bbox_mm` as clickable bounding boxes (emerald = active, slate-strikethrough = skipped, amber = selected to skip).
   - Confirm bar requires explicit human checkbox + `[Skip Selected Object(s)]` button calling `app_skip_objects` (disabled if all remaining objects are selected, showing `"Use Stop Print to cancel all objects"`).
6. **Human-Only Print Control Bar (Strictly `APP_ONLY_META`):**
   - `[Pause]` (during `RUNNING`/`PREPARE` — calls `pause_print` with `human_requested=True` or app handler).
   - `[Confirm Issue Resolved & Resume]` (during `PAUSE` — gated behind human confirmation checkbox + zero critical HMS; calls `app_resume_print`).
   - `[Stop / Cancel Print]` (two-step inline confirmation guard to prevent misclicks; calls `app_stop_print`).
   - On `COMPLETED` / `FAILED` / `CANCELLED`: prominent `[Start P6 Physical Retro]` summary badge showing `prints/pNNN/telemetry.json` saved + snapshot count ready for `uv run harness memory retro <project>`.

---

## 7. Implementation Checklist & Verification Plan (For Downstream Workers)

1. **Backend / Contracts / Telemetry / Watchdog:**
   - Update `src/harness/contracts.py` → run `uv run python scripts/sync_studio_types.py` immediately.
   - Update `src/harness/printer/{telemetry,base,lan_adapter,mock_adapter}.py` (preserve cold-import purity — zero `PIL`/`paho`/`httpx`/`onnxruntime` in `telemetry.py` and `contracts.py`).
   - Extend `src/harness/validators/slicer_qa.py` (`slice_info.config` `<object>` + `plate_1.json` `bbox_objects`).
   - Implement `src/harness/watchdog/{__init__,cv_engine,state_machine,service}.py` with pure deterministic `evaluate_watchdog_tick()` + optional background daemon service.
   - Extend `src/harness/guards/print_guard.py`, `src/harness/mcp/{runtime,tools_printer}.py`, `src/harness/studio_state.py`, and `src/harness/memory/retro_harvest.py`.
2. **3D Studio Frontend (`studio/src/`):**
   - Extend `studio/src/lib/mcpBridge.ts`, `studio/src/state/{useStudioBridge,useViewportState,StudioContext}.tsx`, `InspectorDrawer.tsx`, `TopHeader.tsx`, and add `LivePrintMonitorTab.tsx` + `SkipObjectsPlateMap.tsx`.
3. **Verification Gates (`make check`):**
   - Unit + adversarial tests: HMS/print_error decoding, `stg_cur` masking, PrintGuard HTTP/ONNX/no-op fallback + EWMA hysteresis, thermal auto-pause, 15 m² air/cooldown timers, fail-closed `pause_print` evidence rejection, `APP_ONLY_META` enforcement on `app_resume_print`/`app_stop_print`/`app_skip_objects`, `skip_objects` cumulative union & last-object block, P5→P6 `telemetry.json` harvest in `retro_harvest.py`, and Studio Vitest/Node unit tests + `studio-build` (`< 8 MiB`).

---

## 8. Frozen Naming & Implementation Contract Alignment

To guarantee 1:1 alignment with the task specification:
- **Canonical module paths & CLI:**
  - `src/harness/printer/watchdog.py` (event-driven P5 Watchdog + auto-start on `app_start_print`, auto-finalize on `FINISH`/`FAILED`/`IDLE` -> `prints/pNNN/telemetry.json` & `prints/pNNN/snapshots/`).
  - `src/harness/printer/edge_cv.py` (`EdgeDefectDetector` protocol + local PrintGuard ONNX / HTTP provider with EWMA smoothing and 100% safe no-op fallback).
  - CLI subcommand: `uv run harness print watch` (read/monitor + reversible watchdog auto-pause only; zero `start`/`resume`/`stop`/`skip` CLI flags).
- **Canonical telemetry & adapter fields/methods:**
  - `PrinterTelemetrySnapshot`: `stage_code` (`stg_cur`), `stage_label`, `print_error_code`, `mc_print_error_code`, `speed_level` (`spd_lvl`), `skipped_object_ids` (`s_obj`), `active_ams_tray` (`ams.tray_now`), `xcam_enabled` (plus detailed `xcam_*` fields).
  - `PrinterAdapter` / `BambuP2SLanAdapter` / `MockP2SAdapter`: `add_telemetry_listener(cb)` / `remove_telemetry_listener(cb)` (0 polling, 0 LLM tokens), `resume_print()`, `stop_print()`, `skip_objects(obj_ids)` (all under `_actuation_lock()` with state checks).
- **Canonical Watchdog milestones, thresholds & multi-frame verification:**
  - Milestone snapshots: `L001`, `L003`, `P25`, `P50`, `P75`, `FINAL` (plus HMS/thermal anomaly snapshots; briefly enables `chamber_light`, prefers `go2rtc` frame).
  - Thermal failure auto-pause thresholds: `> 15 °C` nozzle sustained `> 30 s`, `> 10 °C` bed sustained `> 45 s`.
  - Multi-frame `VERIFYING` state machine: captures 2–3 confirming frames at 20–45 s intervals (configurable for tests); never pauses on 1 frame.
- **Canonical MCP tool signatures:**
  - Model-visible `pause_print(project_id, reason, evidence_frames=...)` (fail-closed: only when `state == RUNNING`, visual reasons require `>= 2` valid existing distinct evidence frames; also allows verified live `hms_critical`/thermal anomaly or explicit `human_requested=True`).
  - Model-visible read-only `get_print_monitor_status(project_id, print_id=None)`.
  - Human-only (`APP_ONLY_META`, `visibility: ["app"]`): `app_resume_print`, `app_stop_print(confirm_cancel=True)`, `app_skip_objects` (validated against `slice_info.config` `identify_id`s).
