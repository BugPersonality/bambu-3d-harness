# Stage M3 (Track 3B) — Loopback Asset Server, Unified MCP Server & Diagnostic Render Pack Research

> **Date:** 2026-12-09  
> **Host:** macOS 26.6.2, Apple M5 Pro (arm64), Python `3.12.12` (`.venv` via `uv`), `mcp==1.30.0`, `Pillow==13.0.0`, `trimesh==5.2.2`, `manifold3d==3.5.5`, `shapely==2.2.0`  
> **Scope:** Track 3B (`asset_server.py`, `mcp_server.py`, `render/render_pack.py`) in parallel with Track 3A (`studio/*`).

---

## 1. Live `mcp==1.30.0` Wire JSON-RPC Verification

Verified live via `mcp.shared.memory.create_connected_server_and_client_session(app._mcp_server)`:

1. **Server Capabilities (`initialize`):**
   - `FastMCP` registers `resources` (`subscribe: false, listChanged: false`) and `tools` (`listChanged: false`) capabilities automatically once `@app.resource(...)` and `@app.tool(...)` are attached (`protocolVersion: "2025-11-25"`).
   - `FastMCP` cleanly supports typed subclassing (`HarnessFastMCP(FastMCP)`), allowing `.asset_server`, `.adapter`, `.repo_root`, `.close()`, and context-manager cleanup without mutating private SDK internals.
2. **`tools/list` Metadata (`_meta`):**
   - `open_studio` with `meta={"ui": {"resourceUri": "ui://3d-harness/studio.html"}, "com.google.antigravity/ui": {"entrypoints": [{"type": "aux_pane", "title": "3D Studio"}, {"type": "global", "title": "3D Studio"}]}}` emits exact `_meta` on the wire. All arguments are optional (`{}` opens the most recent active project or welcome view).
   - All 8 app-only tools (`app_get_studio_state`, `app_get_artifact_b64`, `app_save_feedback_pin`, `app_open_in_bambu_studio`, `app_start_print`, `app_start_ams_drying`, `app_capture_bed_snapshot`, `app_select_concept`) declare `meta={"ui": {"visibility": ["app"]}}`, which emits `_meta.ui.visibility == ["app"]` on the wire (invisible to the LLM, callable only by the `3D Studio` iframe via `app.callServerTool`).
3. **`resources/list` and `resources/read` (`ui://3d-harness/studio.html`):**
   - `@app.resource("ui://3d-harness/studio.html", name="3D Studio", mime_type="text/html;profile=mcp-app", meta={"ui": {"prefersBorder": False, "csp": {"connectDomains": [origin], "resourceDomains": [origin]}}})` emits `mimeType: "text/html;profile=mcp-app"` AND `_meta.ui.prefersBorder` + `_meta.ui.csp` on **both** `resources/list` AND `resources/read` (`TextResourceContents._meta`).
   - CSP entries strictly use the bare loopback origin `http://127.0.0.1:<port>` (no trailing slash, no path) per Antigravity's `mcp-app-development/SKILL.md`.
   - The HTML bundle is read dynamically on every `resources/read` from `HARNESS_STUDIO_HTML` or `studio/dist/index.html` (supporting instant UI reloads without restarting the MCP server) and enforced `< 10 MiB`.
4. **`tools/call` Result Format (`CallToolResult`):**
   - Returning `mcp.types.CallToolResult(content=[TextContent(...)], structuredContent={...}, isError=...)` passes through verbatim on the wire.
   - Model-visible results are kept strictly under Antigravity's 1 MiB trajectory cap (`< 950 KiB`); binary assets stream over the loopback HTTP server or via the app-only `app_get_artifact_b64` fallback (`<= 6 MiB` raw).
5. **Stdio Hygiene:**
   - Verified `build123d` emits diagnostic logs via Python `logging` (`0` stdout bytes). `build_cad_iteration` still executes CAD scripts in an isolated subprocess with `capture_output=True` and timeout, and `mcp_server.main()` routes Python logging strictly to `sys.stderr` so stdout remains 100% pure JSON-RPC.

---

## 2. Loopback Asset Server Strategy (`src/harness/asset_server.py`)

Evaluated `http.server.ThreadingHTTPServer` vs `uvicorn.Server`:

- **Chosen: `ThreadingHTTPServer(("127.0.0.1", port), Handler)`** with `daemon_threads = True`, `protocol_version = "HTTP/1.1"`, and `Connection: close`:
  - **Measured lifecycle:** `start()` in `4.2 ms`, `stop()` (`shutdown()` + `server_close()` + `thread.join()`) in `52.2 ms` with zero thread/socket leaks and zero asyncio event-loop conflicts under `pytest-asyncio` / AnyIO / `FastMCP`.
  - **Raw wire-path access:** `BaseHTTPRequestHandler.path` exposes the un-normalized request target before URL normalization, enabling strict fail-closed rejection of `..`, `%2e%2e`, `%252e`, `\`, `%5c`, `%00`, hidden dotfiles/dotdirs, and symlink escapes before touching the filesystem.
  - **Strict Loopback & Read-Only:** Refuses any bind host other than `127.0.0.1`; permits only `GET`, `HEAD`, `OPTIONS` (`405` otherwise); emits `X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, `Referrer-Policy: no-referrer`, and origin-validated CORS (`null` opaque iframe origin + `127.0.0.1` / `localhost` / `*.localhost` / `[::1]` / `vscode-webview://` only; external origins receive no `Access-Control-Allow-Origin`, and `Access-Control-Allow-Credentials` / `Access-Control-Allow-Private-Network` are never sent).
  - **Shared Containment Helper:** `resolve_safe_project_artifact()` enforces identical extension allowlisting (`.glb`, `.stl`, `.3mf`, `.step`, `.gcode`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.json`, `.jsonl`, `.md`), hidden-file blocking, and symlink containment for both HTTP `/projects/<project_id>/<rel_path>` and MCP `app_get_artifact_b64`.

---

## 3. Cross-Track JSON Contract Synchronized with `studio-ui-worker` (Board #24–#25)

1. **`StudioStatePayload`** (returned by `open_studio`, `app_get_studio_state`, and `GET /api/studio-state?project=<id>&iteration=<vNNN>`):
   - `asset_base_url`: bare origin `http://127.0.0.1:<port>` (no trailing slash).
   - `artifacts.*_url` & `artifacts.renders[*].url`: relative paths `"/projects/<project_id>/..."`.
   - `projects`: `[{project_id, slug, title, phase, active_iteration, updated_at}]`.
   - `feedback_pins`: flattened `FeedbackPin[]` for the active iteration loaded from `interventions/feedback_*.json`.
   - `decisions`: `DecisionCard[]` (canonical `focus` field per `contracts.py`).
2. **Defensive Alias Normalization on App-Only Write Tools:**
   - `app_start_print.checklist_ack`: accepts canonical `PrintChecklistAck` fields (`bed_clear_confirmed`, `plate_clean_and_correct`, `material_and_ventilation_ok`, `nozzle_and_preview_verified`) AND brief #22 aliases (`plate_verified`, `nozzle_verified`, `ventilation_noted`), strictly requiring boolean `True` and failing closed if `confirmed_by_human` is explicitly `False`.
   - `app_save_feedback_pin.pin`: accepts canonical `FeedbackPin` fields (`pin_number`, `comment`, `camera_position_cad_mm`, `camera_target_cad_mm`) AND brief #22 aliases (`number`, `note`, `camera_position_mm`, `camera_target_mm`).

---

## 4. Diagnostic Render Pack Strategy (`src/harness/render/render_pack.py`)

- **Dual Backend (`auto` / `playwright` / `python`):**
  1. **Primary (`playwright_studio`):** When `studio/dist/index.html` exists and `node` + Playwright Chromium are installed in `studio/`, launches headless Chromium with `--use-angle=metal --enable-gpu --ignore-gpu-blocklist` against `http://127.0.0.1:<port>/studio?mode=render-pack&project=...&iteration=...`, waits for `window.__HARNESS_STUDIO_READY__ === true`, captures views via `window.__HARNESS_STUDIO__.setView("iso"|"front"|"top"|"right"|"section_x"|"section_y"|"overhang")`, and composites Pillow mm rulers, cross-section thickness highlights, footprint map, and QA badges into all 4 PNG sheets.
  2. **Pure-Python Fallback (`python_fallback`):** Exact per-pixel NumPy Z-buffer shaded rasterizer (`trimesh` + `manifold3d` + `shapely` + `Pillow 13.0.0` FreeType fonts `Menlo.ttc` / `SFNSMono.ttf` / `ImageFont.load_default(size=...)`).
     - **Measured speed on M1 P2S calibration coupon (`37,396` tris, `18,473` visible):** `276.9 ms` for a `720×420` exact Z-buffer view (~1.5 s for all 4 high-res `1600×1000` diagnostic sheets) with crisp Phong shading, exact bed-aware overhang heatmap (`Z <= 0.15 mm` emerald, PLA `45°/55°`, PETG-CF `40°/50°`), 2D X/Y/Z cross-sections with morphological thin-wall highlights, and calibrated mm dimension callouts + scale bar.
- **Output Contract:** Always produces 4 valid Pillow PNGs (`sheet1_iso.png`, `sheet2_ortho_dims.png`, `sheet3_sections.png`, `sheet4_printability.png`) in `iterations/vNNN/renders/` and returns a validated `RenderPackManifest` whose SHA-256 digests plug directly into `review_guard.log_review`.
