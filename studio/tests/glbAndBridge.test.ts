import test from "node:test";
import assert from "node:assert/strict";
import { parseGlbAssetExtras } from "../src/lib/modelLoader.ts";
import {
  extractStructuredPayload,
  extractTextFromToolResult,
  McpIframeTransport,
  parseQueryConfig,
  StandaloneHttpTransport,
  StudioMcpBridge,
} from "../src/lib/mcpBridge.ts";
import {
  createInitialViewportState,
  viewportReducer,
} from "../src/state/useViewportState.ts";

function buildMockGlb(jsonObj: unknown): ArrayBuffer {
  const jsonText = JSON.stringify(jsonObj);
  const rawJson = new TextEncoder().encode(jsonText);
  const paddedLen = (rawJson.byteLength + 3) & ~3;
  const buf = new ArrayBuffer(20 + paddedLen);
  const view = new DataView(buf);
  view.setUint32(0, 0x46546c67, true); // "glTF"
  view.setUint32(4, 2, true); // version 2
  view.setUint32(8, 20 + paddedLen, true);
  view.setUint32(12, paddedLen, true);
  view.setUint32(16, 0x4e4f534a, true); // "JSON"
  const out = new Uint8Array(buf, 20, paddedLen);
  out.fill(0x20);
  out.set(rawJson);
  return buf;
}

test("parseGlbAssetExtras extracts glTF 2.0 asset.extras and rejects invalid buffers", () => {
  const glb = buildMockGlb({
    asset: {
      version: "2.0",
      extras: {
        harness_up_axis: "Y",
        harness_units: "m",
        source_bbox_mm: [40, 30, 20],
        brep_faces: [
          {
            face_id: 0,
            first_tri: 0,
            last_tri: 11,
            geom_type: "plane",
            area_mm2: 1200,
            center_cad_mm: [0, 0, 0],
            normal_cad: [0, 0, -1],
          },
        ],
      },
    },
  });
  const extras = parseGlbAssetExtras(glb);
  assert.ok(extras);
  assert.equal(extras.harness_up_axis, "Y");
  assert.equal(extras.harness_units, "m");
  assert.equal(extras.brep_faces?.length, 1);

  assert.equal(parseGlbAssetExtras(new ArrayBuffer(8)), null);
  const badMagic = new ArrayBuffer(32);
  assert.equal(parseGlbAssetExtras(badMagic), null);

  // Truncated JSON chunk length (declared chunk0Len exceeds buffer length) -> null
  const truncBuf = new ArrayBuffer(28);
  const truncView = new DataView(truncBuf);
  truncView.setUint32(0, 0x46546c67, true); // "glTF"
  truncView.setUint32(4, 2, true);
  truncView.setUint32(8, 120, true);
  truncView.setUint32(12, 100, true); // > 8 bytes remaining
  truncView.setUint32(16, 0x4e4f534a, true); // "JSON"
  assert.equal(parseGlbAssetExtras(truncBuf), null);

  // Non-JSON chunk0 type ("BIN\0") -> null
  const binChunk0Buf = new ArrayBuffer(28);
  const binView = new DataView(binChunk0Buf);
  binView.setUint32(0, 0x46546c67, true);
  binView.setUint32(4, 2, true);
  binView.setUint32(8, 28, true);
  binView.setUint32(12, 8, true);
  binView.setUint32(16, 0x004e4942, true); // "BIN\0" instead of "JSON"
  assert.equal(parseGlbAssetExtras(binChunk0Buf), null);

  // Invalid JSON syntax inside JSON chunk -> null
  const badJsonBytes = new TextEncoder().encode("{not-json");
  const paddedBadLen = (badJsonBytes.byteLength + 3) & ~3;
  const badJsonBuf = new ArrayBuffer(20 + paddedBadLen);
  const badJsonView = new DataView(badJsonBuf);
  badJsonView.setUint32(0, 0x46546c67, true);
  badJsonView.setUint32(4, 2, true);
  badJsonView.setUint32(8, 20 + paddedBadLen, true);
  badJsonView.setUint32(12, paddedBadLen, true);
  badJsonView.setUint32(16, 0x4e4f534a, true);
  new Uint8Array(badJsonBuf, 20, paddedBadLen).set(badJsonBytes);
  assert.equal(parseGlbAssetExtras(badJsonBuf), null);

  // Valid JSON without asset.extras -> null
  assert.equal(parseGlbAssetExtras(buildMockGlb({ asset: { version: "2.0" } })), null);
});

test("extractStructuredPayload reads structuredContent and text JSON fallback", () => {
  const payload = {
    asset_base_url: "http://127.0.0.1:9999",
    projects: [],
    active_project_id: "p1",
    active_iteration: "v001",
    prev_iteration: null,
    state: null,
    artifacts: {
      preview_glb_url: "/projects/p1/iterations/v001/preview.glb",
      prev_preview_glb_url: null,
      model_stl_url: null,
      model_3mf_url: null,
      plate_gcode_3mf_url: null,
      renders: [],
    },
  };

  assert.equal(
    extractStructuredPayload({ structuredContent: payload })?.active_project_id,
    "p1"
  );
  assert.equal(
    extractStructuredPayload({
      content: [{ type: "text", text: JSON.stringify(payload) }],
    })?.active_iteration,
    "v001"
  );
  assert.equal(extractStructuredPayload({ content: [{ type: "text", text: "plain" }] }), null);
  assert.equal(extractStructuredPayload(null), null);
});

test("extractTextFromToolResult and parseQueryConfig handle edge cases", () => {
  assert.equal(
    extractTextFromToolResult({
      content: [
        { type: "text", text: "Line A" },
        { type: "image" },
        { type: "text", text: "Line B" },
      ],
    }),
    "Line A Line B"
  );

  const cfg = parseQueryConfig(
    "?mode=render-pack&assetBase=http://127.0.0.1:4321///&project=demo&iteration=v002&view=section_x&material=petg_cf"
  );
  assert.equal(cfg.mode, "render-pack");
  assert.equal(cfg.assetBase, "http://127.0.0.1:4321");
  assert.equal(cfg.project, "demo");
  assert.equal(cfg.iteration, "v002");
  assert.equal(cfg.view, "section_x");
  assert.equal(cfg.material, "petg_cf");

  const fallback = parseQueryConfig("?view=invalid_view", "http://127.0.0.1:8080/");
  assert.equal(fallback.mode, "studio");
  assert.equal(fallback.view, "iso");
  assert.equal(fallback.assetBase, "http://127.0.0.1:8080");
});

test("StudioMcpBridge fails closed for hardware actions when disconnected and disposes cleanly", async () => {
  const bridge = new StudioMcpBridge();
  assert.equal(bridge.resolveAssetUrl("/projects/p1/a.glb", "http://127.0.0.1:5000/"), "http://127.0.0.1:5000/projects/p1/a.glb");
  assert.equal(bridge.resolveAssetUrl("data:image/png;base64,AAA"), "data:image/png;base64,AAA");
  assert.equal(bridge.resolveAssetUrl(null), null);

  const startPrintRes = await bridge.startPrint({
    project_id: "p1", iteration: "v001", view_id: "default", view_revision: "a".repeat(64),
  }, "t1", "b".repeat(64), {
    bed_clear_confirmed: true,
    plate_clean_and_correct: true,
    material_and_ventilation_ok: true,
    nozzle_and_preview_verified: true,
  });
  assert.equal(startPrintRes.ok, false);

  const dryRes = await bridge.startAmsDrying({
    project_id: "p1", ticket_id: "d001",
    temp_c: 45,
    duration_h: 4,
    human_pla_removed_confirmed: false,
    has_external_24v_adapter: false,
    rotate_tray: false,
  });
  assert.equal(dryRes.ok, false);

  await bridge.dispose();
  assert.equal(bridge.getCapabilities().connected, false);
  assert.equal(bridge.getCapabilities().standalone, true);
});

test("viewportReducer handles caliper, escape, spool override, and render-pack view transitions", () => {
  const baseCfg = parseQueryConfig("?project=demo");
  let state = createInitialViewportState(baseCfg);
  assert.equal(state.showPlate, true);

  // Caliper two-point pick + reset on third pick
  state = viewportReducer(state, { type: "TOGGLE_CALIPER" });
  assert.equal(state.caliper.active, true);
  state = viewportReducer(state, { type: "PICK_CALIPER_POINT", cadPoint: [0, 0, 0] });
  state = viewportReducer(state, { type: "PICK_CALIPER_POINT", cadPoint: [10, 0, 0] });
  assert.deepEqual(state.caliper.pointBCad, [10, 0, 0]);
  state = viewportReducer(state, { type: "HANDLE_ESCAPE" });
  assert.equal(state.caliper.active, false);
  assert.equal(state.caliper.pointACad, null);

  // Manual filament preset override is preserved across subsequent payload material syncs
  state = viewportReducer(state, { type: "SET_FILAMENT_PRESET", preset: "pla_white" });
  state = viewportReducer(state, { type: "SYNC_MATERIAL_PRESET", materialId: "petg_cf" });
  assert.equal(state.filamentPreset, "pla_white");

  // Render-pack section_x centers on model center X
  state = viewportReducer(state, {
    type: "APPLY_RENDER_PACK_VIEW",
    view: "section_x",
    centerCadMm: [12.5, -4, 8],
  });
  assert.deepEqual(state.section, { axis: "x", offsetMm: 12.5, invert: false });
  assert.equal(state.showOverhang, false);
});

test("McpIframeTransport reads harness-ui-token into private closure, removes DOM meta, and attaches token on app_* calls", async () => {
  let removed = false;
  const fakeMeta = {
    getAttribute(name: string) {
      return name === "content" ? "tok-256bit-secret-value" : null;
    },
    remove() {
      removed = true;
    },
  };
  const fakeDoc = {
    querySelector(sel: string) {
      return sel === 'meta[name="harness-ui-token"]' ? fakeMeta : null;
    },
  };

  const transport = new McpIframeTransport({ doc: fakeDoc });
  assert.equal(removed, true);
  assert.equal(transport.hasSessionToken(), true);
  // Raw token must never leak via enumerable properties or JSON serialization
  assert.equal(JSON.stringify(transport).includes("tok-256bit-secret-value"), false);

  const appParams = transport.buildToolCallParams("app_start_print", {
    project_id: "p1",
    print_id: "p001",
  });
  assert.equal(appParams.arguments._ui_token, "tok-256bit-secret-value");
  assert.equal(appParams._meta?.harness_ui_token, "tok-256bit-secret-value");

  // Non-app tools never receive the UI token
  const nonAppParams = transport.buildToolCallParams("get_printer_telemetry", {});
  assert.equal("_ui_token" in nonAppParams.arguments, false);
  assert.equal(nonAppParams._meta, undefined);
});

test("StandaloneHttpTransport enforces loopback origin, Touch ID unlock, intent header, and 401 relock", async () => {
  assert.throws(
    () => new StandaloneHttpTransport("https://evil.example.com"),
    /loopback http origin/
  );

  const requests: Array<{ url: string; init: RequestInit | undefined }> = [];
  let serverUnlocked = false;

  const fakeFetch: typeof fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();
    requests.push({ url, init });

    if (url.endsWith("/api/ui-auth/status")) {
      return new Response(
        JSON.stringify({
          ok: true,
          standalone_auth_available: true,
          unlocked: serverUnlocked,
          expires_in_s: serverUnlocked ? 900 : 0,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (url.endsWith("/api/ui-auth/unlock")) {
      serverUnlocked = true;
      return new Response(
        JSON.stringify({ ok: true, unlocked: true, expires_in_s: 900, message: "Unlocked" }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (url.endsWith("/api/ui-actions/app_pause_print")) {
      if (!serverUnlocked) {
        return new Response(
          JSON.stringify({
            ok: false,
            isError: true,
            error: "ui_session_locked",
            message: "Locked",
          }),
          { status: 401, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response(
        JSON.stringify({
          ok: true,
          isError: false,
          content: [{ type: "text", text: "Paused via Touch ID" }],
          structuredContent: { ok: true, paused: true, submission_status: "simulated" },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    return new Response(JSON.stringify({ ok: true, unlocked: false }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  }) as typeof fetch;

  const bridge = new StudioMcpBridge({
    querySearch: "",
    locationOrigin: "http://127.0.0.1:8765",
    fetchImpl: fakeFetch,
  });

  const caps0 = await bridge.initialize({ onStatePayload: () => {} });
  assert.equal(caps0.standalone, true);
  assert.equal(caps0.transportMode, "standalone-http");
  assert.equal(caps0.standaloneAuthAvailable, true);
  assert.equal(caps0.standaloneUnlocked, false);

  // Calling pausePrint while locked fails closed locally without firing POST /api/ui-actions/*
  const lockedPause = await bridge.pausePrint("proj-1", "test");
  assert.equal(lockedPause.ok, false);
  assert.equal(requests.some((r) => r.url.includes("/api/ui-actions/")), false);

  // Unlock sends POST /api/ui-auth/unlock with credentials=same-origin & X-Harness-UI-Intent=1
  const unlockRes = await bridge.unlockStandalone();
  assert.equal(unlockRes.ok, true);
  assert.equal(bridge.getCapabilities().standaloneUnlocked, true);
  const unlockReq = requests.find((r) => r.url.endsWith("/api/ui-auth/unlock"));
  assert.ok(unlockReq);
  assert.equal(unlockReq.init?.credentials, "same-origin");
  assert.equal(
    (unlockReq.init?.headers as Record<string, string>)["X-Harness-UI-Intent"],
    "1"
  );

  // Unlocked pausePrint calls POST /api/ui-actions/app_pause_print without human_requested
  const pauseOk = await bridge.pausePrint("proj-1", "User pause");
  assert.equal(pauseOk.ok, true);
  const pauseReq = requests.find((r) => r.url.endsWith("/api/ui-actions/app_pause_print"));
  assert.ok(pauseReq);
  assert.equal(pauseReq.init?.credentials, "same-origin");
  assert.equal(
    (pauseReq.init?.headers as Record<string, string>)["X-Harness-UI-Intent"],
    "1"
  );
  const pauseBody = JSON.parse(String(pauseReq.init?.body));
  assert.deepEqual(pauseBody, { project_id: "proj-1", reason: "User pause" });
  assert.equal("human_requested" in pauseBody, false);

  // Simulated server session expiry (401 ui_session_locked) flips standaloneUnlocked back to false
  serverUnlocked = false;
  const expiredPause = await bridge.pausePrint("proj-1", "Expired");
  assert.equal(expiredPause.ok, false);
  assert.equal(bridge.getCapabilities().standaloneUnlocked, false);
});
