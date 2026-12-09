# Stage M3 (Track 3A) — 3D Studio Deep Stage Research & Engineering Decisions

> **Date:** 2026-12-09  
> **Role:** `studio-ui-worker` (Track 3A: Antigravity MCP App `3D Studio`)  
> **Host:** macOS 26.6.2, Apple M5 Pro (`arm64`), Node `v26.5.0`, `pnpm 10.23.0`

---

## 1. Live npm Compatibility Matrix (React 19 + Node 26.5 + pnpm 10.23)

Verified via live `pnpm install` and `pnpm list` in `studio/`:

| Package | Resolved Version | Notes / Peer Compatibility |
| :--- | :--- | :--- |
| `react` / `react-dom` | `19.3.1` | React 19 stable baseline |
| `@react-three/fiber` | `9.8.2` | Peer `react >=19 <19.4`, `three >=0.156` — 0 conflicts |
| `@react-three/drei` | `10.7.9` | Peer `react ^19`, `@react-three/fiber ^9.0.0`, `three >=0.159` — 0 conflicts |
| `three` / `@types/three` | `0.187.0` | Single deduplicated instance across all 3D packages |
| `three-mesh-bvh` | `0.10.0` | Peer `three >=0.159.0`; exports `computeBoundsTree`, `disposeBoundsTree`, `acceleratedRaycast` |
| `gcode-preview` | `2.18.0` | Declared `"three": "^0.159.0"` in `dependencies`; overridden via `pnpm.overrides` (`gcode-preview>three: ^0.187.0`) + Vite `resolve.dedupe` to prevent duplicate `three` bundling! Uses `LineSegments` path (`renderTubes: false`), 100% compatible with `three@0.187.0`. |
| `fflate` | `0.8.4` | Zero-dep in-memory `.gcode.3mf` ZIP extraction |
| `@modelcontextprotocol/ext-apps` | `2.0.4` | Peer `zod ^4.2.0`, `@modelcontextprotocol/core ^2.5.0`, `@modelcontextprotocol/client ^2.5.0`. Sets `z.config({ jitless: true })` by default (`allowUnsafeEval: false`) for strict Antigravity CSP without `unsafe-eval`. |
| `vite` | `8.4.2` | Rolldown-powered bundler with built-in OXC minifier (`minify: true`) |
| `vite-plugin-singlefile` | `2.3.4` | Supports `vite ^8.0.0`; emits self-contained `studio/dist/index.html` |
| `tailwindcss` / `@tailwindcss/vite` | `4.3.5` | Supports `vite ^8`; zero external font/CSS requests |
| `lucide-react` | `1.89.0` | Tree-shakable icon set |
| `typescript` | `7.0.2` | Fast `tsc --noEmit` strict checking |
| `playwright` | `1.65.2` | Chromium `159.0.8154.6` (`mac-arm64`) installed without `sudo` / `--with-deps` |

---

## 2. Antigravity MCP Apps Protocol & CSP Findings (`mcp-app-development/SKILL.md` + `ext-apps@2.0.4`)

1. **Handler Registration Ordering:** `app.ontoolinput`, `app.ontoolresult`, `app.ontoolcancelled`, and `app.onhostcontextchanged` MUST be registered **before** `await app.connect()`, otherwise one-shot initial notifications from the host are missed (and `ext-apps@2.0.4` explicitly warns on late registration).
2. **Host Context & Theming:** After `connect()`, immediately call `applyDocumentTheme(ctx.theme)` and `applyHostStyleVariables(ctx.styles.variables)` (and repeat in `onhostcontextchanged`), with full CSS variable fallbacks for standalone/Playwright rendering.
3. **Surface Capability Gating (`aux_pane` vs `global`):**
   - Inspect `app.getHostCapabilities()` after handshake.
   - In Antigravity `global` full-page sidebar views, `message` and `updateModelContext` are absent; conversation-targeted buttons (`[Override]` in chat, `Send Pin to Chat`) must be hidden or clearly marked unavailable so no dead buttons appear.
4. **CSP & Storage Discipline:**
   - Default CSP is `default-src 'none'` with inline scripts/styles and `data:`/`blob:` permitted; loopback `asset_base_url` is opened via server `_meta.ui.csp.{connectDomains, resourceDomains}`.
   - **Zero external CDN requests:** use Drei `<Environment resolution={256} frames={1}>` with procedural `<Lightformer>` panels instead of remote HDR presets!
   - **Zero browser storage reliance:** never depend on `localStorage`/`IndexedDB` (ephemeral/blocked in opaque sandboxed iframes); persist pins & actions eagerly via app-only `app.callServerTool(...)`.
   - If direct HTTP `fetch` to `asset_base_url` fails (e.g., restricted origin), fall back automatically to `app.callServerTool({ name: "app_get_artifact_b64", arguments: { project_id, rel_path } })`.
5. **Bundle Size Strategy (`< 8 MiB` hard target vs 10 MiB Antigravity limit):**
   - Deduplicate `three` (`pnpm.overrides` + `resolve.dedupe`) so only one copy (`three@0.187.0`) is bundled.
   - Avoid wildcard `@react-three/drei` helpers that pull heavy optional deps (e.g. `@mediapipe/tasks-vision`, `hls.js`); import only lightweight primitives (`OrbitControls`, `Environment`, `Lightformer`, `Edges`, `Html`, `Line`, `View`, `GizmoHelper`, `GizmoViewport`, `ContactShadows`).
   - Avoid bundling fonts or `occt-import-js` WASM (OCCT tessellation + `brep_faces` already run natively in Python M1 `export.py`).

---

## 3. Playwright Chromium WebGL2 Verification (Apple M5 Pro)

Empirically verified via `playwright@1.65.2` Chromium 159 with `--use-angle=metal --enable-gpu --ignore-gpu-blocklist`:
- `version`: `WebGL 2.0 (OpenGL ES 3.0 Chromium)`
- `vendor`: `Google Inc. (Apple)`
- `renderer`: `ANGLE (Apple, ANGLE Metal Renderer: Apple M5 Pro, Unspecified Version)`
- `maxTextureSize`: `16384`
- **Critical Stencil Buffer Discovery:** Default WebGL2 context returned `stencilBits: 0`! Therefore `<Canvas gl={{ antialias: true, stencil: true, preserveDrawingBuffer: true }}>` is mandatory so our custom two-pass stencil solid section cap has an active 8-bit stencil buffer AND canvas PNG snapshots (`toDataURL`) work reliably.

---

## 4. Coordinate Math & Cross-Track Contract (Locked with `mcp-render-worker`, board #24–#25)

1. **Coordinate Mapping (`src/harness/cad_lib/export.py`):**
   - `preview.glb` is strictly glTF 2.0 **Y-up, meters**: $(x, y, z)_{\text{CAD mm}} \mapsto (0.001x,\; 0.001z,\; -0.001y)_{\text{glTF m}}$.
   - Studio renders the scene in **Three.js Y-up millimeters** (`1 world unit = 1 mm`):
     - `preview.glb`: rendered at `scale={[1000, 1000, 1000]}`, `rotation={[0, 0, 0]}` (honoring `asset.extras.harness_up_axis` / `harness_units` if explicitly set to `Z`/`mm`, and verifying rendered bounding box matches `qa_geometry.bbox_mm` within `±0.5 mm`).
     - Fallback `.stl` / `.3mf` (CAD Z-up mm): rendered at `scale={[1, 1, 1]}`, `rotation={[-Math.PI / 2, 0, 0]}`.
   - Inverse mapping from Three.js world mm $(X, Y, Z)$ back to canonical CAD Z-up mm:
     $$(x_{\text{CAD}}, y_{\text{CAD}}, z_{\text{CAD}}) = (X,\; -Z,\; Y), \qquad \mathbf{n}_{\text{CAD}} = (N_x,\; -N_z,\; N_y)$$
   - `brep_faces`: inclusive 0-based triangle range `[first_tri, last_tri]` matching Three.js raycast `intersection.faceIndex` directly against the single indexed OCCT primitive in `preview.glb`.
2. **Agreed App-Only Tool Schemas (Canonical `contracts.py`):**
   - `app_start_print`: `{ project_id, print_id, checklist_ack: { bed_clear_confirmed, plate_clean_and_correct, material_and_ventilation_ok, nozzle_and_preview_verified } }`
   - `app_save_feedback_pin`: `{ project_id, iteration, pin: { pin_number, cad_mm, normal_cad, brep_face_index, comment, severity, camera_position_cad_mm?, camera_target_cad_mm? }, screenshot_png_b64?, summary? }`
   - `DecisionCard`: uses `focus: { position_cad_mm, target_cad_mm?, overlay, brep_face_index? }` (Studio also accepts `camera_focus` defensively).
3. **Standalone & `/render-pack` Bridge Contract:**
   - Query params: `?assetBase=...&project=...&iteration=...&mode=render-pack&view=iso&material=pla_basic` (`assetBase` defaults to `window.location.origin` when served via loopback `/studio`).
   - In `mode=render-pack`: full-bleed 3D viewport only; exposes `window.__HARNESS_STUDIO__ = { setView(view), getMetrics() }` and sets `window.__HARNESS_STUDIO_READY__ = true` after model load + ≥2 animation frames.

---

## 5. Implementation Findings & Verified Smoke Results

1. **`three-mesh-bvh` Index Preservation (`indirect: true`):**
   - Calling `geometry.computeBoundsTree()` with defaults reorders `geometry.index` in-place, which breaks 1:1 triangle mapping against `brep_faces[k].[first_tri, last_tri]`. Passing `{ indirect: true }` keeps `geometry.index` untouched so hover/click face highlight and pin `brep_face_index` stay exact.
2. **React 19 + Drei `<Html>` Teardown Fix:**
   - When unmounting `<Canvas>` during `3D -> Diff -> G-code` view switches, Drei `<Html>` portals mounted inside R3F's internal canvas wrapper can throw `NotFoundError: removeChild`. Mounting all `<Html>` labels through a persistent sibling `htmlPortalRef` in `App.tsx` eliminates DOM teardown races completely (0 page errors across full view transitions).
3. **Production Build & Playwright Chromium Metal Smoke (`studio/scripts/smoke.mjs`):**
   - `pnpm --dir studio exec tsc --noEmit`: **0 errors** (`typescript@7.0.2`, `strict: true`).
   - `pnpm --dir studio build`: **0 errors**, `studio/dist/index.html` = **`1,871,352` bytes (`1.78 MiB`, gzip `519.65 kB`)** — well under the `8 MiB` cap.
   - Real M1 P2S calibration coupon (`37,350` triangles, `201` B-Rep faces, `94.0 × 46.0 × 14.0 mm`): loaded with **0 console errors**, **0 page errors**, **0 WebGL errors**, **0 external network requests**.
   - Verified visually & programmatically: Bed-Aware Overhang GLSL shader, 55-LOC custom two-pass stencil Section X/Y/Z solid cap, €1 coin scale prop, Decision Card `[Focus]`, Pre-Flight 4/4 checklist gate, AMS 2 Pro `>48 °C` PLA-melt UI hard-disable interlock, synchronized Drei `<View>` Diff, Bambu `M620 -> T<n>` `.gcode.3mf` G-code Scrubber, USDZ AR export helper, and all 7 full-bleed `?mode=render-pack` views.
