# Stage M2 — Deep Stage Research & Engineering Decisions

> **Date:** 2026-12-09  
> **Role:** `core-guards-worker` (Wave 2 / Stage M2, parallel with M1)  
> **Runtime Verified:** Python `3.12.12` (`uv`), OpenSSL `3.5.4`, `paho-mqtt==2.2.0`, `keyring==25.7.0` (`keyring.backends.macOS.Keyring`), stdlib `sqlite3` with `FTS5` + `bm25()`, stdlib `ftplib.FTP_TLS`, stdlib `fcntl.flock`

---

## 1. Bambu Lab P2S + AMS 2 Pro Local Protocol Findings

### 1.1 MQTT over TLS (`:8883`) — `paho-mqtt==2.2.0`
- **Connection parameters:** LAN-Only + Developer Mode; TLS port `8883`; username `bblp`, password = 8-character LAN access code (stored **exclusively** in macOS Keychain via `CredentialStore`). Self-signed printer certificate requires `ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)` with `check_hostname = False` and `verify_mode = ssl.CERT_NONE` on trusted local LAN (`client.tls_set_context(ctx)`).
- **`paho-mqtt` 2.x API:** Must instantiate `mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)` so callbacks use the v2 signatures (`on_connect(client, userdata, flags, reason_code, properties)` and `on_message(client, userdata, msg)`).
- **Topics:**
  - Telemetry subscribe: `device/<SERIAL>/report`
  - Command publish: `device/<SERIAL>/request`
- **State Synchronization (`pushall` + deep delta merge):**
  - On connect, publish `{"pushing": {"sequence_id": "<n>", "command": "pushall"}}`.
  - Subsequent `report` payloads are **partial deltas** (often only a few changed keys inside `"print"`). The adapter MUST maintain a thread-safe deep-merged state cache (`dict`), replacing list entries cleanly by `id` (e.g., `ams.ams` by `id`, `tray` by `id`, `lights_report` by `node`) rather than blindly overwriting the entire `"print"` object with a sparse delta.
- **Verified P2S + AMS 2 Pro Telemetry Fields (`payload["print"]`):**
  - Core state: `gcode_state` (`IDLE`, `PREPARE`, `RUNNING`, `PAUSE`, `FINISH`, `FAILED`), `subtask_name` / `gcode_file`, `mc_percent`, `mc_remaining_time`, `layer_num`, `total_layer_num`.
  - Hardware & temps: `nozzle_diameter` (string or float, e.g. `"0.4"`), `nozzle_temper`, `nozzle_target_temper`, `bed_temper`, `bed_target_temper`, `chamber_temper`, `lights_report` (`[{"node": "chamber_light", "mode": "on"|"off"}]`), `plate_type` / `bed_type` (when present; normalized to canonical names like `textured_pei`, `smooth_pei`, `cool_plate`).
  - AMS 2 Pro (`ams.ams[0]`): `humidity` (1–5 level), `humidity_raw` (integer % RH), `temp` (°C string/float), `dry_time` (remaining minutes), and `tray[]` (`id` `"0".."3"` -> `slot = id + 1`, `tray_type`, `tray_sub_brands`, `tray_color` as `RRGGBBAA` hex -> normalized `#RRGGBB`, `remain`, `nozzle_temp_min`, `nozzle_temp_max`, `drying_temp`, `drying_time`, `tag_uid`). Note: Bambu reports an empty slot via empty `tray_type` AND empty `tray_color`/`tag_uid` (or `remain == -1` / `tray_info_idx == ""`), whereas a non-RFID spool loaded manually may have `present=True` with blank/unknown material — our parser treats ambiguous loaded spools as `is_unknown_material() == True` (fail-closed for `>48 °C` drying!).
- **HMS Error Decoding (`hms: [{"attr": int, "code": int}, ...]`):**
  - Convert both 32-bit integers to 8-char uppercase hex (`f"{attr:08X}"`, `f"{code:08X}"`), split into four 4-hex groups: `XXXX_XXXX_XXXX_XXXX`.
  - Group 1 (`03xx` = MC/Motion/Heatbed/AI, `05xx` = AP/Mainboard, `07xx` = AMS, `08xx` = Toolhead, `0Cxx` = XCAM/Camera).
  - Group 3 severity: `0001` -> `Severity.CRITICAL` (fatal/stop), `0002` -> `Severity.WARN` (pause/warning), `0003` -> `Severity.INFO` (notification), unknown -> `Severity.WARN` (fail-safe).
  - Include lookup table for common P2S/AMS/spaghetti/clog/filament-tangle/thermal HMS codes with structured fallback message including the canonical `HMS_XXXX_XXXX_XXXX_XXXX` code.
- **Command Payloads (`device/<SERIAL>/request`):**
  - `project_file`: `{"print": {"sequence_id": ..., "command": "project_file", "param": "Metadata/plate_1.gcode", "url": "<probed_uri>", "subtask_name": ..., "use_ams": True, "ams_mapping": [...], "bed_leveling": True, "flow_cali": False, "vibration_cali": False, "timelapse": False}}`
  - `pause`: `{"print": {"sequence_id": ..., "command": "pause"}}`
  - `ams_filament_drying`: `{"print": {"sequence_id": ..., "ams_id": 0, "command": "ams_filament_drying", "mode": 1, "temp": <int>, "cooling_temp": <int>, "duration": <int_hours>, "humidity": 0, "rotate_tray": <bool>}}`
  - `ledctrl`: `{"system": {"sequence_id": ..., "command": "ledctrl", "led_node": "chamber_light", "led_mode": "on"|"off", "led_on_time": 500, "led_off_time": 500, "loop_times": 0, "interval_time": 0}}`

### 1.2 Python 3.12 Implicit-TLS FTPS (`:990`) & P2S eMMC Directory Probe
Live inspection of Python `3.12.12` `ftplib.FTP_TLS` source revealed **two critical subtleties**:
1. **Implicit TLS on connect:** Standard `FTP_TLS.connect()` creates a plain TCP socket and calls `self.getresp()` before any TLS handshake. On port `990` (implicit FTPS), we MUST override `connect()` to wrap `self.sock` with `self.context.wrap_socket(raw_sock, server_hostname=self.host)` *before* `self.sock.makefile()` and `self.getresp()`. Because `FTP_TLS.login()` checks `if secure and not isinstance(self.sock, ssl.SSLSocket): self.auth()`, wrapping in `connect()` prevents sending an illegal `AUTH TLS` command.
2. **Avoid double-wrapping in `ntransfercmd()`:** `ftplib.FTP_TLS.ntransfercmd()` ALREADY calls `self.context.wrap_socket(conn, server_hostname=self.host)` WITHOUT `session=`. Therefore, a subclass MUST call **`ftplib.FTP.ntransfercmd(self, cmd, rest)`** directly (bypassing `FTP_TLS.ntransfercmd`) and wrap the raw data socket ONCE with `session=getattr(self.sock, "session", None)`.
3. **`storbinary()` TLS shutdown quirk:** Bambu's embedded FTPS daemon frequently closes the data socket without sending a TLS `close_notify`, causing `conn.unwrap()` in Python's `FTP_TLS.storbinary()` to raise `TimeoutError` or `ssl.SSLError`. Overriding `storbinary()` to tolerate `ssl.SSLError`/`TimeoutError`/`OSError` during `conn.unwrap()` while still requiring a valid `226` response from `self.voidresp()` prevents false upload failures while verifying server completion.
4. **P2S 8 GB eMMC Directory Auto-Probe:** Because P2S lacks a microSD slot and firmware may expose `/cache/`, `/model/`, or `/` (rejecting hardcoded `/sdcard/` with `550 Failed to open file`), the adapter probes `["/cache", "/model", "/"]` via `cwd()`/`nlst()` on upload and derives the matching `project_file` URI (`ftp:///<path>` or `file:///sdcard/<path>` configurable/probed).

### 1.3 Camera Snapshots (`RTSPS :322` / `go2rtc`)
- Single-client P2S RTSPS stream (`rtsps://bblp:<CODE>@<IP>:322/streaming/live/1`) dislikes concurrent connections.
- Serialize captures with a `threading.Lock`. Support optional local `go2rtc` HTTP frame URL (`http://127.0.0.1:1984/api/frame.jpeg?src=p2s`) first if configured, else invoke `ffmpeg -rtsp_transport tcp -y -i <url> -frames:v 1 -q:v 2 <out.jpg>` with a bounded timeout.
- **Secret redaction invariant:** NEVER log or include the raw `rtsps://bblp:<CODE>@...` URL or access code in exceptions, logs, or `ledger.jsonl`.

### 1.4 macOS Keychain & Credential Isolation (`src/harness/printer/keychain.py`)
- Live check confirmed `keyring==25.7.0` selects `keyring.backends.macOS.Keyring` (priority 5).
- In non-interactive/CI/test runs, invoking macOS login Keychain can prompt UI dialogs or touch host state.
- **Design:** Define `PrinterCredentials` (with custom `__repr__` that **redacts** `access_code` as `"***"`) and `CredentialStore` `Protocol`:
  - `MacOSKeychainStore(service_name="com.3d-harness.bambu-p2s")`: stores JSON or separate keys (`ip`, `serial`, `access_code`) exclusively in macOS Keychain via `keyring`; NEVER writes any file inside the repo or `projects/`.
  - `InMemoryCredentialStore`: pure-memory implementation for unit/integration tests and `MockP2SAdapter`.

---

## 2. Durable Project Ledger & 5-Layer Memory Architecture

### 2.1 Project Ledger (`src/harness/project.py`)
- Project directory layout matches frozen `config.ProjectFiles`: `projects/<YYYY-MM-DD>-<slug>/` containing `brief.md`, `state.json`, `design-log.md`, `design-active.md`, `decisions.jsonl`, `ledger.jsonl`, `concepts/`, `interventions/`, `iterations/`, `prints/`.
- **Concurrency:**
  - `append_decision()` and `append_ledger()` acquire an exclusive `fcntl.flock(LOCK_EX)` lock on the append file (or sibling `.lock` file) before seeking to EOF, writing a single UTF-8 JSON line + `\n`, flushing, and `os.fsync()`.
  - `state.json` mutations (`next_iteration`, `lock_iteration`, `update_project_state`) acquire an exclusive `.state.lock` via `fcntl.flock`, validate through `ProjectState`, write to a temp file in the same directory, `fsync()`, and atomically `os.replace()`.
- **Immutability:** `next_iteration()` always allocates `v{max+1:03d}` (`v001`, `v002`, ...) and never modifies previous iterations. `lock_iteration()` marks `IterationRef.is_locked = True` and appends a `LockedItem(kind="iteration", target=version, rel_path=f"iterations/{version}", ...)`. **There is NO `--force-unlock` CLI flag or unlock API.**

### 2.2 Zero-Token `design-log.md` -> `design-active.md` Compiler (`src/harness/memory/design_compile.py`)
- Deterministic, zero-LLM-token parser/compiler inspired by `higgsfield-video-harness`'s `memory_compile.py`:
  - Parses entries headed by `## [DL-NN]` (or `### [DL-NN]`) with structured metadata lines:
    - `Category:` (e.g., `Approved / LOCKED`, `More of`, `Change / Steer`, `Never`, `Constraint`, or custom)
    - `Date:` (optional ISO date)
    - `Supersedes:` (optional comma-separated list of `DL-NN` IDs, e.g., `DL-01, DL-02`)
    - Body bullet points / rules.
  - Validation checks:
    - Duplicate `DL-NN` IDs -> raises `DesignCompileError`.
    - Orphan/dangling `Supersedes: DL-99` (target does not exist) -> raises `DesignCompileError` (or surfaces in `DesignCompileDiagnostics` when validating).
    - Self-supersede or cycle (`DL-01 -> DL-02 -> DL-01`) -> raises `DesignCompileError` via DFS cycle detection.
  - Computes `source_hash = sha256(design_log_bytes)` and embeds `<!-- source_hash: sha256:<hex> -->` in `design-active.md` (and optionally updates `ProjectState.design_active_source_hash`).
  - `verify_design_active_sync(project_dir)` checks that `design-active.md` exists and its embedded `source_hash` matches current `design-log.md` SHA-256 (detects manual drift or stale snapshots in O(1)).

### 2.3 Zero-Dependency SQLite `FTS5` BM25 Search (`src/harness/memory/fts_search.py`)
- Uses stdlib `sqlite3` with `CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, source_type UNINDEXED, project_id UNINDEXED, path UNINDEXED, title, body, tokenize='unicode61')`.
- Indexes:
  1. `workshop/*.md`
  2. `projects/*/brief.md`
  3. `projects/*/design-active.md`
  4. `projects/*/decisions.jsonl` (each DecisionCard indexed by `id`, `category`, `title`, `rationale`, `alternatives`)
- Query sanitization: converts user free-text (e.g., `"PETG-CF 0.4mm clearance"`) into safe FTS5 token queries (quoting tokens with `-`/`.`/special chars) so hyphens are never misparsed as FTS5 `NOT` operators. Ranks with SQLite `bm25(docs_fts, 2.0, 1.0)` (ascending; more negative = better match) and returns snippet previews.

### 2.4 `P6` Physical Retro Harvester (`src/harness/memory/retro_harvest.py`)
- Reads `ledger.jsonl`, `iterations/*/review.json`, `prints/*/telemetry.json`, and `prints/*/postmortem/*.json` (supporting caliper measurements, fit verdicts `too_tight`/`too_loose`/`perfect`, defect tags, and photos).
- Aggregates quantitative tolerance deltas (e.g., measured hole undersize or tight fit -> proposed adjustment to `workshop/printer-calibration.json` `clearances` while keeping `xy_hole_compensation_mm == 0.0`) and qualitative defect/success signals -> structured ACE delta proposals (`ADD`, `BUMP_HELPFUL`, `BUMP_HARMFUL`, `SUPERSEDE`) targeting `workshop/printer-profile.md` with `verified=YYYY-MM-DD`.
- Strictly **read-only proposal generation** (never auto-mutates `workshop/` without explicit human approval).

---

## 3. Security & Safety Guards Threat Model (`src/harness/guards/`)

| Guard Module | Threat / Bypass Vector | Mechanical Countermeasure |
| :--- | :--- | :--- |
| **`lock_guard.py`** | Path traversal (`iterations/v002/../v001/model.py`), symlinks pointing into a locked iteration (`tmp_link -> iterations/v001/model.py`), symlinks inside project dir, non-existent child targets inside locked dirs, corrupt `state.json`. | Canonicalize both target path (resolving symlinks via `Path.resolve(strict=False)` AND checking parent symlink targets) and every `LockedItem.rel_path` against resolved `project_dir`. Block exact match OR any descendant (`is_relative_to`). Fail-closed if `state.json` exists and is corrupt/unparseable. Provide both Python API (`check_path_lock`, `assert_path_unlocked`) and CLI exit code (`harness check-lock <path>` exits `2` on locked). |
| **`review_guard.py`** | Agent rubber-stamping `PASS` without QA, with failed `qa-geometry.json`, with mutated model/QA/render files after QA ran, with missing/empty/fake PNGs, or bypassing available slicer QA. | `log_review()` fails closed on `PASS`: (1) `qa-geometry.json` must exist, parse as `GeometryQAReport`, have `ok is True`, and match on-disk SHA-256 of the model file; (2) `review.evidence.model_sha256` & `qa_geometry_sha256` must match actual on-disk hashes; (3) every listed render PNG (and at least one valid PNG in `renders/`) must exist on disk, start with `\x89PNG\r\n\x1a\n`, and match `evidence.render_sha256`; (4) if `slicer_available=True` (or `qa-slice.json` exists with `status != "slicer_unavailable"`), `qa-slice.json` must parse as `SlicerQAReport` with `ok is True`, matching `model_sha256` and `plate_sha256` (if present); if `slicer_unavailable`, `PASS` requires `slicer_unavailable_acknowledged=True`. `FAIL`/`CONCERNS` remain loggable even with incomplete artifacts so failures are always recorded. |
| **`circuit_breaker.py`** | Infinite repair loops, `A -> B -> A` oscillation, repeated identical error signatures, or edits making defects progressively worse. | Tracks attempts per `(project_id, milestone)`: (1) trips at `attempts >= 3` (`max_attempts_exceeded`); (2) computes canonical SHA-256 over `(canonical_params, sorted(defect_classes), rounded_metrics)` -> trips immediately on any repeated hash (`oscillation_detected`); (3) tracks scalar defect severity score -> trips if 2 consecutive edits strictly worsen severity (`monotonic_degradation`) and identifies `best_iteration` for rollback. Always emits a valid `EscalationPacket` with concrete `A / B` options. |
| **`print_guard.py`** | Tampering with `plate.gcode.3mf` between staging and execution; partial checklist bypass; starting print while printer busy/nozzle/plate mismatched; **melting 3 PLA spools inside AMS 2 Pro at 65 °C**; drying while printing without 24V/4A adapter; rotating active spool. | `stage_print_job()` hashes `plate.gcode.3mf` & model, enforces Tier 1+2+3 proofs (`qa-geometry.json`, `qa-slice.json`, `review.json` `PASS` matching hashes), generates 15 m² air-quality advisory (PLA vs PETG-CF), writes `prints/pNNN/staged.json`. `verify_print_execution()` re-hashes `plate_path` on disk and compares against `staged_ticket.plate_sha256` (constant-time `hmac.compare_digest`), requires `checklist_ack.all_confirmed`, `telemetry.online`, `state in {IDLE, FINISH}`, zero `CRITICAL` HMS alerts, nozzle diameter match (`±0.01 mm`), and plate type match. **`validate_ams_drying()`** enforces ALL hard interlocks: (a) `temp_c > 48.0` -> HARD BLOCK if ANY loaded tray `is_pla_or_tpu()` OR `is_unknown_material()`, OR `human_pla_removed_confirmed is not True`; (b) `printer_state == RUNNING` and `not has_external_24v_adapter` -> HARD BLOCK; (c) `rotate_tray is True` and `printer_state in {RUNNING, PREPARE, PAUSE}` -> HARD BLOCK; (d) out-of-range `temp_c` (`< 30` or `> 85`, or `< 45` firmware min warning) / `duration_h` (`<= 0` or `> 24`). |

---

## 4. Engineering Decisions Recorded (Autonomous Overnight Mode)

1. **`MockP2SAdapter` defaults:** Initializes with `online=True`, `state=PrinterRunState.IDLE`, `firmware_version="01.03.00.00"`, `nozzle_diameter_mm=0.4`, `plate_type="textured_pei"`, `has_external_24v_adapter=False`, `ams_humidity_pct=24`, `ams_humidity_level=2`, `ams_temp_c=23.5`, and the exact 4 AMS 2 Pro slots from `workshop/printer-calibration.json` (Slots 1–3: PLA Basic Yellow/White/Red; Slot 4: PETG-CF Black). Every physical actuation method (`start_print`, `start_ams_drying`) inside BOTH `MockP2SAdapter` and `BambuP2SLanAdapter` runs `verify_print_execution` / `validate_ams_drying` as defense-in-depth so the hardware adapter itself refuses unsafe commands even if called directly.
2. **CLI Structure (`src/harness/cli.py`):** Uses stdlib `argparse` (zero extra dependencies) with JSON output flag `--json` for machine consumption alongside clean human-readable output:
   - `harness project create <slug> --goal ... [--track ...] [--tier ...] [--title ...]`
   - `harness project list`
   - `harness project status <project_id_or_path>`
   - `harness memory compile <project_id_or_path>`
   - `harness memory search <query> [--limit N]`
   - `harness check-lock <path> [--project <project_dir>]` (returns exit code `0` if writable, `2` if locked or corrupt state — matching Antigravity/Claude/Codex `PreToolUse` convention!).
3. **No secrets ever persisted:** `PrinterCredentials.__repr__` and `__str__` redact `access_code`; `BambuP2SLanAdapter` error messages sanitize `rtsps://` credentials; tests explicitly verify zero occurrences of any test access code in workspace files or logs.
