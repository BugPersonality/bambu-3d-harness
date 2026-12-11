import test from "node:test";
import assert from "node:assert/strict";
import type {
  AirQualityTimerState,
  PlateObjectInfo,
  PrinterTelemetrySnapshot,
  PrintMonitorStatus,
  StudioStatePayload,
} from "../src/types/studio.ts";
import {
  buildTempSparklinePaths,
  computeMonitorSessionKey,
  evaluateAirQualityCardState,
  evaluatePrintControlGuards,
  evaluateSkipObjectsState,
  formatActiveAmsTray,
  formatCountdownMmSs,
  formatElapsedDuration,
  formatEtaMinutes,
  formatSpeedLevel,
  formatStageDisplay,
  getMonitorTabIndicator,
  getTopHeaderWatchdogPill,
  getWatchdogHealthPresentation,
  plateBboxToSvgRect,
  resolveEffectiveHealth,
  resolveSafeSnapshotUrl,
  shouldAutoPollMonitor,
  shouldAutoSelectMonitorTab,
} from "../src/lib/printMonitor.ts";
import { parseQueryConfig, StudioMcpBridge } from "../src/lib/mcpBridge.ts";
import {
  createInitialViewportState,
  viewportReducer,
} from "../src/state/useViewportState.ts";

function makeTelemetry(
  overrides: Partial<PrinterTelemetrySnapshot> = {}
): PrinterTelemetrySnapshot {
  return {
    captured_at: "2026-12-09T12:00:00Z",
    mode: "phase1_lan_dev",
    online: true,
    printer_model: "Bambu Lab P2S",
    firmware_version: "01.03.00.00",
    state: "RUNNING",
    nozzle_diameter_mm: 0.4,
    nozzle_temp_c: 220,
    nozzle_target_c: 220,
    bed_temp_c: 60,
    bed_target_c: 60,
    chamber_temp_c: 34,
    plate_type: "textured_pei",
    chamber_light_on: true,
    active_job_name: "bracket_v002.gcode.3mf",
    progress_pct: 42,
    layer_num: 35,
    total_layer_num: 100,
    remaining_time_min: 75,
    ams_humidity_pct: 22,
    ams_humidity_level: 1,
    ams_temp_c: 25,
    ams_dry_time_remaining_min: 0,
    primary_ams_id: 0,
    ams_trays: [
      {
        ams_id: 0,
        slot: 1,
        tray_id: 0,
        present: true,
        material_type: "PLA",
        tray_sub_brands: "PLA Basic Yellow",
        color_hex: "#F4D03F",
        remain_pct: 80,
        nozzle_temp_min_c: 190,
        nozzle_temp_max_c: 230,
        drying_temp_c: 45,
        drying_time_h: 6,
        tag_uid: null,
        tray_uuid: null,
      },
      {
        ams_id: 0,
        slot: 4,
        tray_id: 3,
        present: true,
        material_type: "PETG-CF",
        tray_sub_brands: "PETG-CF Black",
        color_hex: "#1F2937",
        remain_pct: 65,
        nozzle_temp_min_c: 240,
        nozzle_temp_max_c: 270,
        drying_temp_c: 65,
        drying_time_h: 8,
        tag_uid: null,
        tray_uuid: null,
      },
    ],
    vt_tray: null,
    hms_alerts: [],
    has_external_24v_adapter: false,
    bed_snapshot_path: "/projects/p1/prints/p001/snapshots/L001.jpg",
    bed_snapshot_at: "2026-12-09T12:00:00Z",
    stage_code: 0,
    stage_label: "Printing",
    print_error_code: null,
    mc_print_error_code: null,
    speed_level: 2,
    skipped_object_ids: [],
    active_ams_tray: 0,
    xcam_enabled: true,
    xcam_spaghetti_detector: true,
    xcam_first_layer_inspector: true,
    xcam_buildplate_marker_detector: true,
    xcam_print_halt: true,
    xcam_halt_sensitivity: "medium",
    ...overrides,
  };
}

function makeAirTimers(
  overrides: Partial<AirQualityTimerState> = {}
): AirQualityTimerState {
  return {
    material_profile: "pla_basic",
    window_ventilation_required: false,
    hepa_carbon_required: true,
    pla_2h_threshold_reached: false,
    elapsed_print_s: 1800,
    post_print_purify_active: false,
    post_print_purify_remaining_s: 0,
    post_print_purify_target_s: 1200,
    petg_cf_cooldown_active: false,
    bed_temp_c: 60,
    bed_safe_to_remove: true,
    advisory_text: "",
    ...overrides,
  };
}

function makeMonitor(
  overrides: Partial<PrintMonitorStatus> = {}
): PrintMonitorStatus {
  return {
    active: true,
    advisory_only: true,
    project_id: "p1",
    print_id: "p001",
    iteration: "v002",
    health: "green",
    updated_at: "2026-12-09T12:05:00Z",
    started_at: "2026-12-09T11:35:00Z",
    finished_at: null,
    camera_degraded: false,
    verifying_frames_collected: 0,
    verifying_frames_required: 3,
    latest_snapshot_url: "/projects/p1/prints/p001/snapshots/P25.jpg",
    latest_snapshot_sha256: "a".repeat(64),
    latest_snapshot_at: "2026-12-09T12:04:00Z",
    milestones: [
      {
        milestone: "L001",
        captured_at: "2026-12-09T11:38:00Z",
        layer_num: 1,
        progress_pct: 1,
        rel_path: "prints/p001/snapshots/L001.jpg",
        url: "/projects/p1/prints/p001/snapshots/L001.jpg",
        sha256: "b".repeat(64),
        cv_raw_score: 0.05,
        cv_ewma_score: 0.02,
        note: "First layer clean",
      },
      {
        milestone: "P25",
        captured_at: "2026-12-09T11:55:00Z",
        layer_num: 25,
        progress_pct: 25,
        rel_path: "prints/p001/snapshots/P25.jpg",
        url: "/projects/p1/prints/p001/snapshots/P25.jpg",
        sha256: "c".repeat(64),
        cv_raw_score: 0.08,
        cv_ewma_score: 0.04,
        note: "25% milestone",
      },
    ],
    edge_cv: {
      available: false,
      backend: "none",
      evaluated_at: null,
      raw_score: null,
      ewma_score: null,
      ewma_alpha: 0.3,
      yellow_threshold: 0.55,
      verify_threshold: 0.75,
      consecutive_defect_frames: 0,
      required_consecutive_frames: 3,
      defect_class: null,
      masked_by_stage: false,
      status_note: "Edge CV not configured — P2S onboard NPU + thermal watchdog active",
    },
    air_timers: makeAirTimers(),
    events: [],
    active_alerts: [],
    plate_objects: [],
    label_object_enabled: true,
    skipped_object_ids: [],
    can_pause: true,
    can_resume: false,
    can_stop: true,
    can_skip_objects: false,
    temp_history: [
      [0, 25, 220, 24, 60],
      [60, 220, 220, 60, 60],
      [120, 219.5, 220, 60.2, 60],
    ],
    telemetry_log_rel_path: null,
    ...overrides,
  };
}

function makePayload(
  overrides: Partial<StudioStatePayload> = {}
): StudioStatePayload {
  return {
    asset_base_url: "http://127.0.0.1:9999",
    projects: [],
    active_project_id: "p1",
    active_iteration: "v002",
    prev_iteration: "v001",
    state: {
      schema_version: "1.0",
      project_id: "p1",
      slug: "bracket",
      title: "Bracket",
      goal: "Mount",
      track: "parametric_cad",
      tier: "T2_studio",
      phase: "print",
      active_version: "v002",
      active_agent: null,
      created_at: "2026-12-09T10:00:00Z",
      updated_at: "2026-12-09T12:00:00Z",
      iterations: [],
      locked: [],
      selected_concept_id: null,
      design_active_source_hash: null,
      metadata: {},
    },
    artifacts: {
      preview_glb_url: "/projects/p1/iterations/v002/preview.glb",
      prev_preview_glb_url: null,
      model_stl_url: null,
      model_3mf_url: null,
      plate_gcode_3mf_url: null,
      renders: [],
    },
    qa_geometry: null,
    qa_slice: null,
    review: null,
    decisions: [],
    feedback_pins: [],
    staged_print: null,
    staged_ams_dry: null,
    telemetry: makeTelemetry(),
    print_monitor: makeMonitor(),
    calibration: null,
    bambu_studio_available: false,
    studio_mode: "phase1_lan",
    ...overrides,
  };
}

test("shouldAutoPollMonitor and shouldAutoSelectMonitorTab activate only for active print / post-print timers", () => {
  const idlePayload = makePayload({
    state: { ...makePayload().state!, phase: "preflight" },
    telemetry: makeTelemetry({ state: "IDLE" }),
    print_monitor: null,
  });
  assert.equal(shouldAutoPollMonitor(idlePayload), false);
  assert.equal(shouldAutoSelectMonitorTab(idlePayload), false);
  assert.equal(computeMonitorSessionKey(idlePayload), null);

  const runningPayload = makePayload();
  assert.equal(shouldAutoPollMonitor(runningPayload), true);
  assert.equal(shouldAutoSelectMonitorTab(runningPayload), true);
  assert.equal(computeMonitorSessionKey(runningPayload), "p1::p001");

  const purifyOnlyPayload = makePayload({
    state: { ...makePayload().state!, phase: "retro" },
    telemetry: makeTelemetry({ state: "FINISH" }),
    print_monitor: makeMonitor({
      active: false,
      health: "completed",
      air_timers: makeAirTimers({
        post_print_purify_active: true,
        post_print_purify_remaining_s: 900,
      }),
    }),
  });
  assert.equal(shouldAutoPollMonitor(purifyOnlyPayload), true);
  assert.equal(shouldAutoSelectMonitorTab(purifyOnlyPayload), false);
});

test("viewportReducer auto-selects Monitor tab once per print session and respects user tab switches", () => {
  let state = createInitialViewportState(parseQueryConfig("?project=p1"));
  assert.equal(state.inspectorTab, "decisions");

  // Starting print p001 auto-selects monitor tab
  state = viewportReducer(state, {
    type: "SYNC_PRINT_MONITOR_SESSION",
    sessionKey: "p1::p001",
  });
  assert.equal(state.inspectorTab, "monitor");
  assert.equal(state.lastAutoMonitorSessionKey, "p1::p001");

  // User explicitly clicks QA tab during p001
  state = viewportReducer(state, { type: "SET_INSPECTOR_TAB", tab: "qa" });
  assert.equal(state.inspectorTab, "qa");

  // Subsequent 5s polls during the SAME print p001 must NOT yank the user back to monitor
  state = viewportReducer(state, {
    type: "SYNC_PRINT_MONITOR_SESSION",
    sessionKey: "p1::p001",
  });
  assert.equal(state.inspectorTab, "qa");

  // A new print p002 starts -> auto-selects monitor again
  state = viewportReducer(state, {
    type: "SYNC_PRINT_MONITOR_SESSION",
    sessionKey: "p1::p002",
  });
  assert.equal(state.inspectorTab, "monitor");

  // Clicking top header Watchdog pill opens collapsed drawer and focuses monitor
  state = viewportReducer(state, { type: "TOGGLE_INSPECTOR_OPEN" });
  state = viewportReducer(state, { type: "SET_INSPECTOR_TAB", tab: "decisions" });
  assert.equal(state.inspectorOpen, false);
  state = viewportReducer(state, { type: "OPEN_INSPECTOR_TAB", tab: "monitor" });
  assert.equal(state.inspectorOpen, true);
  assert.equal(state.inspectorTab, "monitor");
});

test("Watchdog health, Monitor tab dot color, and TopHeader Watchdog pill map all states accurately", () => {
  // Green active print
  const greenPayload = makePayload();
  assert.equal(resolveEffectiveHealth(greenPayload.print_monitor, greenPayload.telemetry), "green");
  assert.equal(getMonitorTabIndicator(greenPayload).dotColor, "emerald");
  assert.equal(getTopHeaderWatchdogPill(greenPayload).label, "GREEN");

  // Yellow advisory
  const yellowPayload = makePayload({
    print_monitor: makeMonitor({ health: "yellow" }),
  });
  assert.equal(getMonitorTabIndicator(yellowPayload).dotColor, "amber");
  assert.equal(getTopHeaderWatchdogPill(yellowPayload).label, "YELLOW");

  // Verifying & Watchdog auto-paused -> red
  for (const h of ["verifying", "paused_by_watchdog", "failed"] as const) {
    const p = makePayload({ print_monitor: makeMonitor({ health: h }) });
    assert.equal(getMonitorTabIndicator(p).dotColor, "red");
    assert.equal(getWatchdogHealthPresentation(h).dotColor, "red");
  }

  // FAILED + 0300_400C without monitor -> cancelled (user cancel, not crash)
  const userCancelTel = makeTelemetry({ state: "FAILED", print_error_code: "0300_400C" });
  assert.equal(resolveEffectiveHealth(null, userCancelTel), "cancelled");

  // Post-print HEPA purification countdown pill -> AIR 18m
  const airPayload = makePayload({
    telemetry: makeTelemetry({ state: "FINISH" }),
    print_monitor: makeMonitor({
      active: false,
      health: "completed",
      air_timers: makeAirTimers({
        post_print_purify_active: true,
        post_print_purify_remaining_s: 1050, // 17.5m -> ceil 18m
      }),
    }),
  });
  assert.equal(getTopHeaderWatchdogPill(airPayload).label, "AIR 18m");

  // PETG-CF cooldown gate pill -> COOL 48°C
  const coolPayload = makePayload({
    telemetry: makeTelemetry({ state: "FINISH", bed_temp_c: 48 }),
    print_monitor: makeMonitor({
      active: false,
      health: "completed",
      air_timers: makeAirTimers({
        material_profile: "petg_cf",
        petg_cf_cooldown_active: true,
        bed_temp_c: 48,
        bed_safe_to_remove: false,
      }),
    }),
  });
  assert.equal(getTopHeaderWatchdogPill(coolPayload).label, "COOL 48°C");
});

test("Stage, speed level, active AMS tray, countdown, and temperature sparkline format cleanly", () => {
  assert.equal(formatSpeedLevel(1).label, "Silent");
  assert.equal(formatSpeedLevel(2).label, "Standard");
  assert.equal(formatSpeedLevel(3).label, "Sport");
  assert.equal(formatSpeedLevel(4).label, "Ludicrous");
  assert.equal(formatSpeedLevel(null).label, "—");

  const tel = makeTelemetry();
  const tray0 = formatActiveAmsTray(0, tel.ams_trays);
  assert.match(tray0.label, /Slot 1.*PLA Basic Yellow/);
  assert.equal(tray0.colorHex, "#F4D03F");
  assert.equal(formatActiveAmsTray(254, tel.ams_trays).label, "External Spool");
  assert.equal(formatActiveAmsTray(255, tel.ams_trays).label, "Unloaded");
  assert.match(formatActiveAmsTray(4, tel.ams_trays).label, /AMS 2 · Slot 1/);

  assert.deepEqual(
    formatStageDisplay({ stage_code: 4, stage_label: null, state: "RUNNING" }),
    { code: 4, label: "Changing filament", isPrinting: false }
  );
  assert.deepEqual(
    formatStageDisplay({ stage_code: 0, stage_label: "Printing", state: "RUNNING" }),
    { code: 0, label: "Printing", isPrinting: true }
  );

  assert.equal(formatEtaMinutes(75), "1h 15m");
  assert.equal(formatEtaMinutes(0), "—");
  assert.equal(formatCountdownMmSs(1200), "20:00");
  assert.equal(formatCountdownMmSs(65), "01:05");
  assert.equal(formatElapsedDuration(7500), "2h 05m");

  assert.equal(buildTempSparklinePaths([]), null);
  const single = buildTempSparklinePaths([[0, 220, 220, 60, 60]]);
  assert.ok(single);
  assert.match(single.nozzlePath, /^M /);
  const multi = buildTempSparklinePaths([
    [0, 30, 220, 25, 60],
    [30, 150, 220, 50, 60],
    [60, 220, 220, 60, 60],
  ]);
  assert.ok(multi);
  assert.equal(multi.latestNozzleC, 220);
  assert.equal(multi.latestBedC, 60);
  assert.ok(multi.maxTempC >= 220);

  // Safe snapshot URL guard blocks external CDNs while cache-busting loopback project URLs
  const resolver = (u: string | null | undefined) =>
    u?.startsWith("/projects/") ? `http://127.0.0.1:8080${u}` : (u ?? null);
  assert.equal(
    resolveSafeSnapshotUrl("/projects/p1/prints/p001/snapshots/L001.jpg", "t1", resolver),
    "http://127.0.0.1:8080/projects/p1/prints/p001/snapshots/L001.jpg?t=t1"
  );
  assert.equal(
    resolveSafeSnapshotUrl("https://cdn.example.com/leak.jpg", "t1", resolver),
    null
  );
  assert.equal(resolveSafeSnapshotUrl("data:image/png;base64,AAA", "t1", resolver), "data:image/png;base64,AAA");
});

test("evaluateSkipObjectsState enforces last-remaining-object guard and maps bed coordinates top-down", () => {
  const objs: PlateObjectInfo[] = [
    { identify_id: 101, name: "Bracket A", bbox_mm: [20, 30, 100, 110], area_mm2: 6400, skipped: false },
    { identify_id: 102, name: "Bracket B", bbox_mm: [140, 150, 220, 230], area_mm2: 6400, skipped: false },
    { identify_id: 103, name: "Cap C", bbox_mm: [140, 30, 190, 80], area_mm2: 2500, skipped: false },
  ];

  // Top-down SVG inversion: Y=0 is front (bottom y=256), Y=256 is rear (top y=0)
  const rectA = plateBboxToSvgRect([20, 30, 100, 110], 256);
  assert.deepEqual(rectA, { x: 20, y: 146, width: 80, height: 80 });

  // Valid skip of 1 out of 3 with confirmation -> allowed
  const okSkip = evaluateSkipObjectsState({
    plateObjects: objs,
    selectedIds: [102],
    labelObjectEnabled: true,
    printerState: "RUNNING",
    humanSkipConfirmed: true,
  });
  assert.equal(okSkip.canSubmit, true);
  assert.equal(okSkip.wouldSkipAllRemaining, false);
  assert.equal(okSkip.remainingAfterSkipCount, 2);

  // Selecting ALL remaining objects (1 already skipped in telemetry + selecting remaining 2) -> BLOCKED
  const skipAll = evaluateSkipObjectsState({
    plateObjects: objs,
    telemetrySkippedIds: [103],
    selectedIds: [101, 102],
    labelObjectEnabled: true,
    printerState: "RUNNING",
    humanSkipConfirmed: true,
  });
  assert.equal(skipAll.canSubmit, false);
  assert.equal(skipAll.wouldSkipAllRemaining, true);
  assert.match(skipAll.blockReason ?? "", /Stop Print/);

  // Missing human confirmation -> blocked
  const noConfirm = evaluateSkipObjectsState({
    plateObjects: objs,
    selectedIds: [101],
    labelObjectEnabled: true,
    printerState: "PAUSE",
    humanSkipConfirmed: false,
  });
  assert.equal(noConfirm.canSubmit, false);

  // label_object_enabled = false -> blocked
  const noLabels = evaluateSkipObjectsState({
    plateObjects: objs,
    selectedIds: [101],
    labelObjectEnabled: false,
    printerState: "RUNNING",
    humanSkipConfirmed: true,
  });
  assert.equal(noLabels.canSubmit, false);
});

test("evaluatePrintControlGuards blocks Resume on unconfirmed or critical/clumping HMS", () => {
  const pausedMonitor = makeMonitor({
    health: "paused_by_watchdog",
    can_pause: false,
    can_resume: true,
    can_stop: true,
  });

  // Paused + unconfirmed -> blocked
  const unconfirmed = evaluatePrintControlGuards({
    monitor: pausedMonitor,
    telemetry: makeTelemetry({ state: "PAUSE", hms_alerts: [] }),
    humanIssueResolvedConfirmed: false,
  });
  assert.equal(unconfirmed.canResumeRaw, true);
  assert.equal(unconfirmed.canResumeSubmit, false);

  // Paused + confirmed + clean HMS -> allowed
  const confirmed = evaluatePrintControlGuards({
    monitor: pausedMonitor,
    telemetry: makeTelemetry({ state: "PAUSE", hms_alerts: [] }),
    humanIssueResolvedConfirmed: true,
  });
  assert.equal(confirmed.canResumeSubmit, true);

  // Paused + confirmed + hotend clumping HMS 0C00_0300_0002_001C -> BLOCKED
  const clumpingBlocked = evaluatePrintControlGuards({
    monitor: pausedMonitor,
    telemetry: makeTelemetry({
      state: "PAUSE",
      hms_alerts: [
        {
          code: "0C00_0300_0002_001C",
          module: "xcam",
          severity: "warn",
          message: "Hotend clumping detected",
        },
      ],
    }),
    humanIssueResolvedConfirmed: true,
  });
  assert.equal(clumpingBlocked.canResumeSubmit, false);
  assert.match(clumpingBlocked.resumeBlockedReason ?? "", /0C00_0300_0002_001C/);
});

test("evaluateAirQualityCardState surfaces 2h PLA ventilation, 20m post-print timer, and PETG-CF <35 °C gate", () => {
  const pla2h = evaluateAirQualityCardState(
    makeAirTimers({
      material_profile: "pla_basic",
      elapsed_print_s: 7500,
      pla_2h_threshold_reached: true,
      window_ventilation_required: true,
    }),
    makeTelemetry()
  );
  assert.equal(pla2h.windowVentilationRequired, true);
  assert.equal(pla2h.elapsedPrintLabel, "2h 05m");

  const petgCooldown = evaluateAirQualityCardState(
    makeAirTimers({
      material_profile: "petg_cf",
      window_ventilation_required: true,
      post_print_purify_active: true,
      post_print_purify_remaining_s: 900,
      post_print_purify_target_s: 1200,
      petg_cf_cooldown_active: true,
      bed_temp_c: 54,
      bed_safe_to_remove: false,
    }),
    makeTelemetry({ state: "FINISH", bed_temp_c: 54 })
  );
  assert.equal(petgCooldown.isPetgCf, true);
  assert.equal(petgCooldown.postPrintPurifyCountdown, "15:00");
  assert.equal(petgCooldown.postPrintPurifyProgressPct, 25);
  assert.equal(petgCooldown.bedSafeToRemove, false);
  assert.match(petgCooldown.bedCooldownText, /54 °C → < 35 °C/);
});

test("Unbound or stale jobs leave emergency pause available without resume or stop", () => {
  for (const monitor of [null, makeMonitor({ active: false, can_stop: true, can_resume: true })]) {
    const controls = evaluatePrintControlGuards({
      monitor, telemetry: makeTelemetry({ state: "RUNNING" }), humanIssueResolvedConfirmed: true,
    });
    assert.equal(controls.canPause, true);
    assert.equal(controls.canStop, false);
    assert.equal(evaluatePrintControlGuards({
      monitor, telemetry: makeTelemetry({ state: "PAUSE" }), humanIssueResolvedConfirmed: true,
    }).canResumeSubmit, false);
  }
  assert.equal(evaluatePrintControlGuards({
    monitor: makeMonitor({ can_stop: true }),
    telemetry: makeTelemetry({ state: "RUNNING", active_job_name: null }),
    humanIssueResolvedConfirmed: true,
  }).canStop, false);
});

test("Safe removal needs a confirmed finish and a measured cool bed", () => {
  const air = makeAirTimers({ material_profile: "petg_cf", bed_temp_c: 25, bed_safe_to_remove: true });
  for (const telemetry of [
    null,
    makeTelemetry({ state: "RUNNING", bed_temp_c: 70 }),
    makeTelemetry({ state: "RUNNING", bed_temp_c: 25 }),
    makeTelemetry({ state: "FINISH", bed_temp_c: 35 }),
    makeTelemetry({ state: "FINISH", bed_temp_c: 0 }),
    makeTelemetry({ state: "FINISH", bed_temp_c: 25, online: false }),
  ]) {
    const card = evaluateAirQualityCardState(air, telemetry);
    assert.equal(card.bedSafeToRemove, false);
    assert.doesNotMatch(card.bedCooldownText, /safe to flex/);
  }
  const finish = makeTelemetry({ state: "FINISH", bed_temp_c: 25 });
  assert.equal(evaluateAirQualityCardState(air, finish).bedSafeToRemove, true);
  assert.equal(evaluateAirQualityCardState(null, finish, ["petg_cf"]).bedSafeToRemove, false);
});

test("LAN control responses only acknowledge submission for the selected ticket", async () => {
  const result = {
    ok: true, allowed: true, submission_status: "submitted", ticket_id: "p001",
    paused: false, stopped: false, resumed: false, skipped: false,
  };
  const bridge = new StudioMcpBridge({
    querySearch: "",
    serverToolCaller: async () => ({
      isError: false, content: [{ type: "text", text: "Cancelled" }], structuredContent: result,
    }),
  });
  for (const response of [
    await bridge.pausePrint("proj-1"),
    await bridge.stopPrint("proj-1", "p001", true),
    await bridge.resumePrint("proj-1", "p001", true),
    await bridge.skipObjects("proj-1", "p001", [10], true),
  ]) {
    assert.equal(response.ok, true);
    assert.match(response.message, /waiting for printer confirmation/i);
  }
  assert.equal((await bridge.stopPrint("proj-1", "p002", true)).ok, false);
  result.stopped = true;
  assert.equal((await bridge.stopPrint("proj-1", "p001", true)).ok, false);
});

test("StudioMcpBridge sends exact P5 MCP payloads and fails closed on missing confirmations or disconnect", async () => {
  // 1. Disconnected bridge fails closed for all P5 actions
  const disconnected = new StudioMcpBridge({ querySearch: "" });
  assert.equal((await disconnected.pausePrint("p1")).ok, false);
  assert.equal((await disconnected.resumePrint("p1", "p001", true)).ok, false);
  assert.equal((await disconnected.stopPrint("p1", "p001", true, "cancel")).ok, false);
  assert.equal((await disconnected.skipObjects("p1", "p001", [10], true)).ok, false);
  assert.equal((await disconnected.setChamberLight(true, "p1")).ok, false);
  assert.equal((await disconnected.acknowledgeWatchdogAlert("p1", "p001", "evt_1")).ok, false);

  // 2. Connected mock caller verifies exact tool names & arguments
  const calls: Array<{ name: string; arguments?: Record<string, unknown> }> = [];
  const bridge = new StudioMcpBridge({
    querySearch: "",
    serverToolCaller: async (req) => {
      calls.push(req);
      return {
        isError: false,
        content: [{ type: "text", text: `OK ${req.name}` }],
        structuredContent: {
          ok: true,
          allowed: true,
          ticket_id: "p001",
          submission_status: "simulated",
          paused: true,
          resumed: true,
          stopped: true,
          skipped: true,
          acknowledged: true,
          chamber_light_on: true,
        },
      };
    },
  });

  // Pause MUST invoke human-only app_pause_print (never model-visible pause_print bypass)
  const pauseRes = await bridge.pausePrint("proj-1", "Inspecting layer 3");
  assert.equal(pauseRes.ok, true);
  assert.deepEqual(calls.at(-1), {
    name: "app_pause_print",
    arguments: {
      project_id: "proj-1",
      reason: "Inspecting layer 3",
    },
  });

  // Resume fails closed locally when human_issue_resolved_confirmed !== true
  const resumeBlocked = await bridge.resumePrint("proj-1", "p001", false);
  assert.equal(resumeBlocked.ok, false);
  assert.equal(calls.length, 1);

  const resumeRes = await bridge.resumePrint("proj-1", "p001", true);
  assert.equal(resumeRes.ok, true);
  assert.deepEqual(calls.at(-1), {
    name: "app_resume_print",
    arguments: {
      project_id: "proj-1",
      print_id: "p001",
      human_issue_resolved_confirmed: true,
    },
  });

  // Stop fails closed locally when confirm_cancel !== true; double-confirmed passes confirm_cancel: true
  const stopBlocked = await bridge.stopPrint("proj-1", "p001", false, "User stop");
  assert.equal(stopBlocked.ok, false);
  assert.equal(calls.length, 2);

  const stopRes = await bridge.stopPrint("proj-1", "p001", true, "User stop");
  assert.equal(stopRes.ok, true);
  assert.deepEqual(calls.at(-1), {
    name: "app_stop_print",
    arguments: {
      project_id: "proj-1",
      print_id: "p001",
      confirm_cancel: true,
      reason: "User stop",
    },
  });

  // Skip objects fails closed without human confirmation or valid IDs, deduplicates & sorts IDs
  assert.equal((await bridge.skipObjects("proj-1", "p001", [50], false)).ok, false);
  assert.equal((await bridge.skipObjects("proj-1", "p001", [], true)).ok, false);
  assert.equal(calls.length, 3);

  const skipRes = await bridge.skipObjects("proj-1", "p001", [652, 52, 52], true);
  assert.equal(skipRes.ok, true);
  assert.deepEqual(calls.at(-1), {
    name: "app_skip_objects",
    arguments: {
      project_id: "proj-1",
      print_id: "p001",
      object_ids: [52, 652],
      human_skip_confirmed: true,
    },
  });

  // Chamber light toggle
  const lightRes = await bridge.setChamberLight(true, "proj-1");
  assert.equal(lightRes.ok, true);
  assert.deepEqual(calls.at(-1), {
    name: "app_set_chamber_light",
    arguments: {
      on: true,
      project_id: "proj-1",
    },
  });

  // Watchdog alert dismissal
  const ackRes = await bridge.acknowledgeWatchdogAlert("proj-1", "p001", "evt_007", true);
  assert.equal(ackRes.ok, true);
  assert.deepEqual(calls.at(-1), {
    name: "app_acknowledge_watchdog_alert",
    arguments: {
      project_id: "proj-1",
      print_id: "p001",
      event_id: "evt_007",
      dismiss: true,
    },
  });
});
