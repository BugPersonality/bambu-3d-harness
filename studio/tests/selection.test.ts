import test from "node:test";
import assert from "node:assert/strict";
import { StudioMcpBridge } from "../src/lib/mcpBridge.ts";
import { selectView, verifyArtifact } from "../src/state/selection.ts";
import type { StudioStatePayload, StudioViewAsset } from "../src/types/studio.ts";

const target = { project_id: "clip", iteration: "v011", view_id: "default", view_revision: "a".repeat(64) };
const plateHash = "b".repeat(64);
const modelHash = "c".repeat(64);
const ticket = { ...target, ticket_id: "p001", evidence_sha256: modelHash, plate_sha256: plateHash, model_sha256: modelHash };
const report = {
  source: "bambu_cli", ok: true, status: "pass", plate_sha256: plateHash,
  model_sha256: modelHash, total_weight_g: 52.3,
};
const state = {
  active_project_id: "clip", active_iteration: "v011", state: { phase: "preflight" },
  artifacts: {
    view_revision: target.view_revision, preview_sha256: modelHash,
    slice_verified: true, preflight_ready: true, material_cost_rub: 612, renders: ["iso.png"],
    model_3mf_url: "model.3mf", plate_gcode_3mf_url: "plate.gcode.3mf", view_assets: [],
  },
  qa_slice: report, qa_geometry: { ok: true, model_sha256: modelHash },
  review: { iteration: "v011", verdict: "PASS", view_revision: target.view_revision },
  staged_print: ticket,
} as unknown as StudioStatePayload;

test("v011 cannot inherit a different ticket or unverified slice from preflight phase", () => {
  assert.equal(selectView(state, null)!.payload.staged_print, ticket);
  for (const change of [
    { iteration: "v001" }, { project_id: "other" }, { view_id: "plate:A" }, { view_revision: null },
    { view_revision: modelHash }, { plate_sha256: modelHash }, { model_sha256: plateHash },
  ]) {
    const next = { ...state, staged_print: { ...state.staged_print!, ...change } };
    assert.equal(selectView(next, null)!.payload.staged_print, null);
  }
  for (const qa_slice of [
    null, { ...report, status: "slicer_unavailable" }, { ...report, source: "synthetic" },
    { ...report, ok: false }, { ...report, plate_sha256: null },
  ]) {
    const next = selectView({ ...state, qa_slice } as StudioStatePayload, null)!.payload;
    assert.equal(next.staged_print, null);
    assert.equal(next.artifacts.slice_verified, false);
    assert.equal(next.artifacts.preflight_ready, false);
    assert.equal(next.artifacts.material_cost_rub, null);
    assert.equal(next.artifacts.plate_gcode_3mf_url, null);
  }
});

test("assembly and individual plates never inherit root files, costs or QA", () => {
  const b = {
    id: "plate:B", kind: "plate", view_revision: plateHash, preview_sha256: modelHash,
    glb_url: "B.glb", model_3mf_url: "B.3mf", qa_slice: null, slice_verified: false,
  } as StudioViewAsset;
  const assembly = { ...b, id: "assembly", kind: "assembly" } as StudioViewAsset;
  const multi = { ...state, artifacts: { ...state.artifacts, view_assets: [b, assembly] } };
  for (const view of [assembly, b]) {
    const selected = selectView(multi, view)!.payload;
    assert.equal(selected.artifacts.model_3mf_url, view === b ? "B.3mf" : null);
    assert.deepEqual(selected.artifacts.renders, []);
    assert.equal(selected.qa_geometry, null);
    assert.equal(selected.review, null);
    assert.equal(selected.qa_slice, null);
    assert.equal(selected.staged_print, null);
    assert.equal(selected.artifacts.material_cost_rub, null);
    assert.equal(selected.artifacts.plate_gcode_3mf_url, null);
  }
  const sliced = selectView(multi, {
    ...b, qa_slice: { ...state.qa_slice!, total_weight_g: 9.1 }, slice_verified: true,
    material_cost_rub: 17, plate_gcode_3mf_url: "B.gcode.3mf",
  })!.payload;
  assert.equal(sliced.qa_slice?.total_weight_g, 9.1);
  assert.equal(sliced.artifacts.material_cost_rub, 17);
  assert.equal(sliced.artifacts.plate_gcode_3mf_url, "B.gcode.3mf");
  assert.equal(sliced.staged_print, null);
});

test("artifact replaced between loading state and receiving bytes is rejected", async () => {
  const empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
  await verifyArtifact(new ArrayBuffer(0), empty);
  await assert.rejects(verifyArtifact(new ArrayBuffer(1), empty), /File changed/);
});

const checklist = {
  bed_clear_confirmed: true, plate_clean_and_correct: true,
  material_and_ventilation_ok: true, nozzle_and_preview_verified: true,
};
const dry = {
  project_id: "clip", ticket_id: "d001", temp_c: 45, duration_h: 4,
  human_pla_removed_confirmed: false, has_external_24v_adapter: false, rotate_tray: false,
};

test("a submitted ticket needs an exact receipt and is never replayed", async () => {
  for (const receipt of [
    undefined, {}, { ok: true }, { ...ticket, ok: true, started: true },
    ...[{ ticket_id: "p002" }, { iteration: "v001" }, { view_id: "plate:B" },
      { view_revision: modelHash }, { plate_sha256: modelHash }, { submission_status: "unknown" }]
      .map((change) => ({ ...ticket, ok: true, allowed: true, submission_status: "submitted", ...change })),
  ]) {
    const calls: unknown[] = [];
    const bridge = new StudioMcpBridge({ serverToolCaller: async ({ name, arguments: args }) => {
      calls.push({ name, args });
      return { structuredContent: receipt, content: [{ type: "text", text: "Print started" }] };
    } });
    const submit = () => bridge.startPrint(target, ticket.ticket_id, plateHash, checklist);
    for (const result of [...await Promise.all([submit(), submit()]), await submit()]) {
      assert.equal(result.ok, false);
      assert.doesNotMatch(result.message, /started/i);
    }
    assert.deepEqual(calls, [{
      name: "app_start_print",
      args: { ...target, print_id: ticket.ticket_id, plate_sha256: plateHash, checklist_ack: checklist },
    }]);
  }
});

test("pre-dispatch errors allow correction, transport loss blocks replay", async () => {
  let count = 0;
  const bridge = new StudioMcpBridge({ serverToolCaller: async () => {
    if (++count === 1) return { isError: true, structuredContent: { ok: false, allowed: false } };
    throw new Error("Connection interrupted");
  } });
  assert.equal((await bridge.startAmsDrying({ ...dry, temp_c: 66 })).ok, false);
  assert.equal(count, 0);
  assert.equal((await bridge.startAmsDrying(dry)).ok, false);
  assert.match((await bridge.startAmsDrying(dry)).message, /unconfirmed/);
  assert.match((await bridge.startAmsDrying(dry)).message, /Already requested/);
  assert.equal(count, 2);
});

test("wrong plate receipts and missing server pin numbers never confirm success", async () => {
  const view = { ...target, view_id: "plate:B" };
  const bridge = new StudioMcpBridge({ serverToolCaller: async () => ({
    structuredContent: { ...target, opened: true, ok: true },
  }) });
  assert.equal((await bridge.openInBambuStudio(view)).ok, false);
  const pin = await bridge.saveFeedbackPin({
    project_id: target.project_id, iteration: target.iteration,
    pin: {
      view_id: target.view_id, view_revision: target.view_revision, severity: "note",
      cad_mm: [1, 2, 3], normal_cad: [0, 0, 1], brep_face_index: null, comment: "Shift",
      camera_position_cad_mm: null, camera_target_cad_mm: null,
    },
  });
  assert.equal(pin.pinNumber, null);
});

test("submitted and simulated differ from physical start. Drying also needs a ticket receipt", async () => {
  for (const submission_status of ["submitted", "simulated"]) {
    const bridge = new StudioMcpBridge({ serverToolCaller: async ({ name, arguments: args }) => {
      const isDrying = name === "app_start_ams_drying";
      if (isDrying) assert.deepEqual(args, dry);
      return { structuredContent: {
        ...ticket, ticket_id: isDrying ? dry.ticket_id : ticket.ticket_id, ok: true, allowed: true, submission_status,
      } };
    } });
    for (const res of [
      await bridge.startPrint(target, ticket.ticket_id, plateHash, checklist),
      await bridge.startAmsDrying(dry),
    ]) {
      assert.equal(res.ok, true);
      assert.match(res.message, new RegExp(submission_status));
      assert.doesNotMatch(res.message, /started/i);
    }
  }
  const empty = new StudioMcpBridge({ serverToolCaller: async () => ({}) });
  assert.equal((await empty.startAmsDrying(dry)).ok, false);
  assert.equal((await empty.openInBambuStudio(target)).ok, false);
  assert.equal((await empty.pausePrint("clip")).ok, false);
});
