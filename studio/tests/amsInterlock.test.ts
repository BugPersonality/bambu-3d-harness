import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_AMS_FLUSH_WARN_RATIO,
  DEFAULT_AMS_PLA_MAX_TEMP_C,
  evaluateAmsDryingInterlock,
  evaluatePrintNozzleStatus,
  evaluatePrintPlateStatus,
  formatPlateTypeLabel,
  isTrayPlaSensitiveOrUnknown,
  normalizePlateType,
  resolveAmsPlaMaxTempC,
  resolveFlushWarnRatio,
  resolvePrimaryAmsId,
  resolveTraysToCheck,
} from "../src/lib/amsInterlock.ts";
import type { CalibrationProfile, PrinterTelemetrySnapshot } from "../src/types/studio.ts";

function makeIdleTelemetry(
  overrides: Partial<PrinterTelemetrySnapshot> = {}
): PrinterTelemetrySnapshot {
  return {
    mode: "mock",
    online: true,
    state: "IDLE",
    nozzle_diameter_mm: 0.4,
    nozzle_temp_c: 26,
    nozzle_target_c: 0,
    bed_temp_c: 24,
    bed_target_c: 0,
    ams_trays: [
      { slot: 1, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic Yellow" },
      { slot: 2, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic White" },
      { slot: 3, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic Red" },
      { slot: 4, present: true, material_type: "PETG-CF", tray_sub_brands: "PETG-CF Black" },
    ],
    hms_alerts: [],
    has_external_24v_adapter: false,
    ...overrides,
  };
}

test("resolveAmsPlaMaxTempC reads calibration and clamps fail-closed at <= 48 °C", () => {
  assert.equal(resolveAmsPlaMaxTempC(null), DEFAULT_AMS_PLA_MAX_TEMP_C);
  assert.equal(resolveAmsPlaMaxTempC({ ams_pla_max_dry_temp_c: 46 }), 46);
  // Never weakens the 48 °C PLA Vicat softening ceiling even if bad calibration passes > 48
  assert.equal(resolveAmsPlaMaxTempC({ ams_pla_max_dry_temp_c: 60 }), 48);
  assert.equal(resolveAmsPlaMaxTempC({ ams_pla_max_dry_temp_c: Number.NaN }), 48);
});

test("resolveFlushWarnRatio reads calibration with 0.25 fallback", () => {
  assert.equal(resolveFlushWarnRatio(null), DEFAULT_AMS_FLUSH_WARN_RATIO);
  assert.equal(resolveFlushWarnRatio({ ams_flush_warn_ratio: 0.2 }), 0.2);
  assert.equal(resolveFlushWarnRatio({ ams_flush_warn_ratio: 0 }), 0.25);
});

test("isTrayPlaSensitiveOrUnknown detects low-temp polymers and unknown/generic spools", () => {
  assert.deepEqual(isTrayPlaSensitiveOrUnknown({ present: false, material_type: "PLA" }), {
    sensitive: false,
    unknown: false,
    label: "Empty",
  });

  for (const mat of ["PLA", "PLA Basic", "PLA+", "TPU", "PVA", "BVOH"]) {
    const res = isTrayPlaSensitiveOrUnknown({ present: true, material_type: mat });
    assert.equal(res.sensitive, true, `Expected ${mat} to be sensitive`);
    assert.equal(res.unknown, false);
  }

  for (const unk of ["", "unknown", "NONE", "?", "n/a", "Generic", "custom", "other", "Mystery", "PETG-ish", "ABS", "PET"]) {
    const res = isTrayPlaSensitiveOrUnknown({
      present: true,
      material_type: unk,
      tray_sub_brands: unk,
    });
    assert.equal(res.sensitive, true, `Expected ${JSON.stringify(unk)} to fail closed`);
    assert.equal(res.unknown, true);
  }

  // Generic PETG identifies as PETG (not unknown)
  assert.equal(
    isTrayPlaSensitiveOrUnknown({
      present: true,
      material_type: "PETG",
      tray_sub_brands: "Generic PETG",
    }).sensitive,
    false
  );
  assert.equal(
    isTrayPlaSensitiveOrUnknown({
      present: true,
      material_type: "PETG-CF",
      tray_sub_brands: "PETG-CF Black",
    }).sensitive,
    false
  );
});

test("resolveTraysToCheck prefers live telemetry and falls back to calibration slots", () => {
  const cal: CalibrationProfile = {
    ams_slots: [
      { slot: 1, material_id: "pla_basic", color_name: "Yellow", color_hex: "#F4D03F", finish: "satin" },
    ],
  };
  const fromCal = resolveTraysToCheck(makeIdleTelemetry({ ams_trays: [] }), cal);
  assert.equal(fromCal.length, 1);
  assert.equal(fromCal[0].material_type, "pla_basic");

  const fromTel = resolveTraysToCheck(makeIdleTelemetry(), cal);
  assert.equal(fromTel.length, 4);
});

test("evaluateAmsDryingInterlock enforces >48 °C PLA-melt, NaN, offline, 24V, and rotation interlocks", () => {
  const defaultTel = makeIdleTelemetry();
  const petgOnlyTel = makeIdleTelemetry({
    ams_trays: [
      { slot: 1, present: false, material_type: "" },
      { slot: 2, present: false, material_type: "" },
      { slot: 3, present: false, material_type: "" },
      { slot: 4, present: true, material_type: "PETG-CF", tray_sub_brands: "PETG-CF Black" },
    ],
  });

  // 1. Offline printer -> HARD BLOCK
  const offline = evaluateAmsDryingInterlock({
    tempC: 45,
    durationH: 6,
    plaRemovedConfirmed: false,
    rotateTray: false,
    telemetry: makeIdleTelemetry({ online: false, state: "OFFLINE" }),
    calibration: null,
  });
  assert.match(offline.hardBlockedReason ?? "", /OFFLINE/);

  // 2. NaN / empty / out-of-bounds temp or duration -> HARD BLOCK
  for (const badTemp of [Number.NaN, 29, 45.5, 66, 85, 86]) {
    const r = evaluateAmsDryingInterlock({
      tempC: badTemp,
      durationH: 6,
      plaRemovedConfirmed: true,
      rotateTray: false,
      telemetry: petgOnlyTel,
      calibration: null,
    });
    assert.ok(r.hardBlockedReason, `Expected temp ${badTemp} to block`);
  }
  const badDur = evaluateAmsDryingInterlock({
    tempC: 45,
    durationH: Number.NaN,
    plaRemovedConfirmed: false,
    rotateTray: false,
    telemetry: defaultTel,
    calibration: null,
  });
  assert.ok(badDur.hardBlockedReason);

  // 3. 45 °C & 48 °C PLA-safe on IDLE -> ALLOWED
  assert.equal(
    evaluateAmsDryingInterlock({
      tempC: 45,
      durationH: 6,
      plaRemovedConfirmed: false,
      rotateTray: false,
      telemetry: defaultTel,
      calibration: null,
    }).hardBlockedReason,
    null
  );
  assert.equal(
    evaluateAmsDryingInterlock({
      tempC: 48,
      durationH: 6,
      plaRemovedConfirmed: false,
      rotateTray: false,
      telemetry: defaultTel,
      calibration: null,
    }).hardBlockedReason,
    null
  );

  // 4. 65 °C with PLA spools loaded -> HARD BLOCK even when human checkbox checked
  const plaBlocked = evaluateAmsDryingInterlock({
    tempC: 65,
    durationH: 8,
    plaRemovedConfirmed: true,
    rotateTray: false,
    telemetry: defaultTel,
    calibration: null,
  });
  assert.match(plaBlocked.hardBlockedReason ?? "", /HARD BLOCK.*Slot 1/);

  // 5. 65 °C with PETG-CF only, unconfirmed -> HARD BLOCK
  const unconfirmed = evaluateAmsDryingInterlock({
    tempC: 65,
    durationH: 8,
    plaRemovedConfirmed: false,
    rotateTray: false,
    telemetry: petgOnlyTel,
    calibration: null,
  });
  assert.match(unconfirmed.hardBlockedReason ?? "", /Explicit human confirmation/);

  // 6. 65 °C with PETG-CF only AND confirmed on IDLE -> ALLOWED
  assert.equal(
    evaluateAmsDryingInterlock({
      tempC: 65,
      durationH: 8,
      plaRemovedConfirmed: true,
      rotateTray: true,
      telemetry: petgOnlyTel,
      calibration: null,
    }).hardBlockedReason,
    null
  );

  // 7. Calibration tightening cap to 46 °C blocks 47 °C when PLA is present
  const tightened = evaluateAmsDryingInterlock({
    tempC: 47,
    durationH: 4,
    plaRemovedConfirmed: true,
    rotateTray: false,
    telemetry: defaultTel,
    calibration: { ams_pla_max_dry_temp_c: 46 },
  });
  assert.match(tightened.hardBlockedReason ?? "", />46 °C/);

  // 8. Active print without 24V adapter -> HARD BLOCK; with 24V + rotate -> HARD BLOCK; with 24V + no rotate -> ALLOWED
  const runningNo24v = evaluateAmsDryingInterlock({
    tempC: 45,
    durationH: 4,
    plaRemovedConfirmed: false,
    rotateTray: false,
    telemetry: makeIdleTelemetry({ state: "RUNNING", has_external_24v_adapter: false }),
    calibration: null,
  });
  assert.match(runningNo24v.hardBlockedReason ?? "", /24V\/4A/);

  const runningRotate = evaluateAmsDryingInterlock({
    tempC: 45,
    durationH: 4,
    plaRemovedConfirmed: false,
    rotateTray: true,
    telemetry: makeIdleTelemetry({ state: "RUNNING", has_external_24v_adapter: true }),
    calibration: null,
  });
  assert.match(runningRotate.hardBlockedReason ?? "", /rotate/i);

  assert.equal(
    evaluateAmsDryingInterlock({
      tempC: 45,
      durationH: 4,
      plaRemovedConfirmed: false,
      rotateTray: false,
      telemetry: makeIdleTelemetry({ state: "RUNNING", has_external_24v_adapter: true }),
      calibration: null,
    }).hardBlockedReason,
    null
  );
});

test("evaluateAmsDryingInterlock fails closed on null telemetry, UNKNOWN state, sub-1h duration, and non-finite inputs", () => {
  // 1. null / undefined telemetry MUST fail closed even for 45 °C
  for (const tel of [null, undefined] as const) {
    const res = evaluateAmsDryingInterlock({
      tempC: 45,
      durationH: 6,
      plaRemovedConfirmed: true,
      rotateTray: false,
      telemetry: tel,
      calibration: null,
    });
    assert.match(res.hardBlockedReason ?? "", /HARD BLOCK.*telemetry unavailable/i);
  }

  // 2. UNKNOWN printer state -> HARD BLOCK
  const unknownState = evaluateAmsDryingInterlock({
    tempC: 45,
    durationH: 6,
    plaRemovedConfirmed: false,
    rotateTray: false,
    telemetry: makeIdleTelemetry({ state: "UNKNOWN" }),
    calibration: null,
  });
  assert.match(unknownState.hardBlockedReason ?? "", /UNKNOWN/);

  // 3. Duration < AMS_DRY_MIN_DURATION_H (e.g. 0.5 h, 0, -1), > 24 h, Infinity, -Infinity -> HARD BLOCK
  for (const badDur of [0.5, 0, -1, 2.5, 24.5, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NaN]) {
    const res = evaluateAmsDryingInterlock({
      tempC: 45,
      durationH: badDur,
      plaRemovedConfirmed: false,
      rotateTray: false,
      telemetry: makeIdleTelemetry(),
      calibration: null,
    });
    assert.equal(res.durationValid, false, `Expected duration ${badDur} to be invalid`);
    assert.match(res.hardBlockedReason ?? "", /Duration outside 1–24 h/i);
  }

  // 4. Non-finite temperature (Infinity / -Infinity / NaN) -> HARD BLOCK + requiresPlaRemoval fail-closed
  for (const badTemp of [Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, Number.NaN]) {
    const res = evaluateAmsDryingInterlock({
      tempC: badTemp,
      durationH: 6,
      plaRemovedConfirmed: true,
      rotateTray: false,
      telemetry: makeIdleTelemetry({ ams_trays: [] }),
      calibration: null,
    });
    assert.equal(res.tempValid, false);
    assert.equal(res.requiresPlaRemoval, true);
    assert.match(res.hardBlockedReason ?? "", /Temperature outside 30–65/i);
  }
});

test("evaluateAmsDryingInterlock scopes trays by ams_id while staying fail-closed when ams_id is omitted", () => {
  const multiAmsTel = makeIdleTelemetry({
    ams_trays: [
      { ams_id: 0, slot: 1, present: true, material_type: "PLA", tray_sub_brands: "PLA Basic Yellow" },
      { ams_id: 1, slot: 1, present: true, material_type: "PETG-CF", tray_sub_brands: "PETG-CF Black" },
      { ams_id: 1, slot: 2, present: false, material_type: "" },
      { ams_id: 1, slot: 3, present: false, material_type: "" },
      { ams_id: 1, slot: 4, present: false, material_type: "" },
    ],
  });

  // Drying AMS 0 at 65 °C is blocked by AMS 0's PLA spool
  const ams0 = evaluateAmsDryingInterlock({
    tempC: 65,
    durationH: 8,
    plaRemovedConfirmed: true,
    rotateTray: false,
    telemetry: multiAmsTel,
    calibration: null,
    amsId: 0,
  });
  assert.match(ams0.hardBlockedReason ?? "", /HARD BLOCK.*Slot 1/);

  // Drying AMS 1 at 65 °C (PETG-CF only) is allowed when confirmed
  const ams1 = evaluateAmsDryingInterlock({
    tempC: 65,
    durationH: 8,
    plaRemovedConfirmed: true,
    rotateTray: false,
    telemetry: multiAmsTel,
    calibration: null,
    amsId: 1,
  });
  assert.equal(ams1.hardBlockedReason, null);
  assert.equal(ams1.traysToCheck.length, 4);

  // Omitted target resolves to the primary AMS, including its loaded PLA tray.
  const unscoped = evaluateAmsDryingInterlock({
    tempC: 65,
    durationH: 8,
    plaRemovedConfirmed: true,
    rotateTray: false,
    telemetry: multiAmsTel,
    calibration: null,
  });
  assert.match(unscoped.hardBlockedReason ?? "", /HARD BLOCK.*Slot 1/);

  // Trays omitting ams_id remain included even when amsId is specified (fail-closed)
  const mixedOmitted = makeIdleTelemetry({
    ams_trays: [
      { slot: 1, present: true, material_type: "PVA", tray_sub_brands: "Support PVA" },
      { ams_id: 1, slot: 2, present: true, material_type: "PETG-CF", tray_sub_brands: "PETG-CF" },
    ],
  });
  const scopedWithOmitted = evaluateAmsDryingInterlock({
    tempC: 65,
    durationH: 8,
    plaRemovedConfirmed: true,
    rotateTray: false,
    telemetry: mixedOmitted,
    calibration: null,
    amsId: 1,
  });
  assert.match(scopedWithOmitted.hardBlockedReason ?? "", /HARD BLOCK.*PVA/);
});

test("AMS needs live trays, reported material limits and idle state without 24V", () => {
  const assess = (overrides: Partial<PrinterTelemetrySnapshot>) =>
    evaluateAmsDryingInterlock({
      tempC: 65, durationH: 6, rotateTray: false, plaRemovedConfirmed: true, amsId: 0,
      telemetry: makeIdleTelemetry(overrides),
      calibration: { ams_slots: [{ material_id: "petg_cf", slot: 1 }] },
    }).hardBlockedReason;
  const petg = { slot: 1, present: true, material_type: "Bambu PETG-HF", ams_id: 0 };
  const empty = [2, 3, 4].map((slot) => ({ ams_id: 0, slot, present: false, material_type: "" }));
  assert.equal(assess({ ams_trays: [petg, ...empty] }), null);
  assert.match(assess({ ams_trays: [petg] })!, /four slots/);
  assert.match(assess({ ams_trays: [] })!, /live tray/);
  assert.match(assess({ ams_trays: [{ ...petg, ams_id: 1 }] })!, /live tray/);
  assert.match(assess({ ams_trays: [{ ...petg, drying_temp_c: 55 }] })!, /55 °C/);
  assert.match(assess({ ams_trays: [petg, ...empty], state: "FINISH" })!, /IDLE/);
  assert.match(assess({ state: "FAILED", has_external_24v_adapter: true })!, /FAILED/);
  assert.match(assess({ ams_trays: [{ ...petg, material_type: "?", tray_sub_brands: "PETG" }] })!, /Unknown/);
});

test("hot drying requires four distinct physical trays from the chosen AMS", () => {
  const full = [5, 6, 7, 8].map((slot) => ({
    ams_id: 1, slot, tray_id: slot - 5, present: slot === 5, material_type: slot === 5 ? "PETG" : "",
  }));
  const assess = (ams_trays: typeof full) => evaluateAmsDryingInterlock({
    tempC: 49, durationH: 5, rotateTray: false, plaRemovedConfirmed: true, amsId: 1,
    telemetry: makeIdleTelemetry({ ams_trays }), calibration: null,
  }).hardBlockedReason;
  assert.equal(assess(full), null);
  const external = { ...full[3], slot: 254, tray_id: 254 };
  assert.equal(assess([...full, external]), null);
  for (const other of [
    full[0], { ...full[0], slot: 1 }, { ...full[3], tray_id: 2 },
    { ...full[3], ams_id: 0 }, external,
  ]) {
    assert.match(assess([...full.slice(0, 3), other])!, /four slots/);
  }
  assert.match(assess([...full, full[0]])!, /four slots/);
});

test("reported spool temperature applies even at and below the PLA ceiling", () => {
  const telemetry = makeIdleTelemetry();
  telemetry.ams_trays[0].drying_temp_c = 45;
  const assess = (tempC: number) => evaluateAmsDryingInterlock({
    tempC, durationH: 4, rotateTray: false, plaRemovedConfirmed: true,
    telemetry, calibration: null,
  }).hardBlockedReason;
  assert.equal(assess(45), null);
  for (const request of [46, 48, 65]) assert.match(assess(request)!, /Slot 1.*PLA.*45 °C/);
  telemetry.ams_trays[0].present = false;
  assert.equal(assess(48), null);
});

test("evaluatePrintNozzleStatus handles null/non-finite/mismatched telemetry.nozzle_diameter_mm safely", () => {
  const unknownNozzle = evaluatePrintNozzleStatus(
    makeIdleTelemetry({ nozzle_diameter_mm: null }),
    { expected_nozzle_mm: 0.4 },
    null
  );
  assert.equal(unknownNozzle.reportedMm, null);
  assert.equal(unknownNozzle.reportedLabel, "Unknown");
  assert.equal(unknownNozzle.unknown, true);
  assert.equal(unknownNozzle.mismatch, false);
  assert.match(unknownNozzle.blockedReason ?? "", /Unknown/);

  const nanNozzle = evaluatePrintNozzleStatus(
    makeIdleTelemetry({ nozzle_diameter_mm: Number.NaN }),
    { expected_nozzle_mm: 0.4 },
    null
  );
  assert.equal(nanNozzle.reportedLabel, "Unknown");
  assert.equal(nanNozzle.unknown, true);
  assert.ok(nanNozzle.blockedReason);

  const mismatchNozzle = evaluatePrintNozzleStatus(
    makeIdleTelemetry({ nozzle_diameter_mm: 0.6 }),
    { expected_nozzle_mm: 0.4 },
    null
  );
  assert.equal(mismatchNozzle.reportedLabel, "0.6 mm");
  assert.equal(mismatchNozzle.mismatch, true);
  assert.match(mismatchNozzle.blockedReason ?? "", /mismatch/i);

  const matched = evaluatePrintNozzleStatus(
    makeIdleTelemetry({ nozzle_diameter_mm: 0.4 }),
    { expected_nozzle_mm: 0.4 },
    null
  );
  assert.equal(matched.reportedLabel, "0.4 mm");
  assert.equal(matched.blockedReason, null);

  const noTel = evaluatePrintNozzleStatus(null, { expected_nozzle_mm: 0.4 }, null);
  assert.equal(noTel.reportedLabel, "Unknown");
  assert.equal(noTel.unknown, false);
  assert.equal(noTel.blockedReason, null);
});

test("evaluatePrintPlateStatus warns (amber) when unreported in IDLE and blocks (red) only on explicit mismatch", () => {
  assert.equal(normalizePlateType("textured_plate"), "textured_pei");
  assert.equal(normalizePlateType("hot_plate"), "smooth_pei");
  assert.equal(normalizePlateType("eng_plate"), "engineering_plate");
  assert.equal(normalizePlateType("auto"), "");
  assert.equal(normalizePlateType(null), "");
  assert.equal(formatPlateTypeLabel("textured_plate"), "Textured PEI");
  assert.equal(formatPlateTypeLabel("hot_plate"), "Smooth PEI");
  assert.equal(formatPlateTypeLabel("eng_plate"), "Engineering Plate");
  assert.equal(formatPlateTypeLabel(null), "Unreported (IDLE)");

  // 1. Unreported in IDLE (null / "" / "auto") -> amber warning, NOT hard-blocked!
  for (const unreported of [null, "", "auto"]) {
    const res = evaluatePrintPlateStatus(
      makeIdleTelemetry({ plate_type: unreported }),
      { expected_plate_type: "textured_pei" },
      null
    );
    assert.equal(res.unreported, true);
    assert.equal(res.mismatch, false);
    assert.equal(res.blockedReason, null);
    assert.match(res.warningReason ?? "", /unreported/i);
    assert.equal(res.reportedLabel, "Unreported (IDLE)");
    assert.equal(res.expectedLabel, "Textured PEI");
  }

  // 2. Explicit mismatch (hot_plate -> smooth_pei vs expected textured_pei) -> RED hard-block!
  const mismatch = evaluatePrintPlateStatus(
    makeIdleTelemetry({ plate_type: "hot_plate" }),
    { expected_plate_type: "textured_pei" },
    null
  );
  assert.equal(mismatch.unreported, false);
  assert.equal(mismatch.mismatch, true);
  assert.equal(mismatch.warningReason, null);
  assert.match(mismatch.blockedReason ?? "", /Build plate mismatch/i);
  assert.equal(mismatch.reportedLabel, "Smooth PEI");

  // 3. Matching wire alias (textured_plate vs textured_pei) -> clean emerald match
  const matched = evaluatePrintPlateStatus(
    makeIdleTelemetry({ plate_type: "textured_plate" }),
    { expected_plate_type: "textured_pei" },
    null
  );
  assert.equal(matched.unreported, false);
  assert.equal(matched.mismatch, false);
  assert.equal(matched.warningReason, null);
  assert.equal(matched.blockedReason, null);
});

test("resolvePrimaryAmsId prefers telemetry.primary_ams_id then falls back cleanly", () => {
  assert.equal(resolvePrimaryAmsId(null), 0);
  assert.equal(resolvePrimaryAmsId(makeIdleTelemetry({ primary_ams_id: 1 })), 1);
  assert.equal(
    resolvePrimaryAmsId(
      makeIdleTelemetry({
        primary_ams_id: null,
        ams_trays: [{ ams_id: 2, slot: 1, present: true, material_type: "PETG-CF" }],
      })
    ),
    2
  );
  assert.equal(
    resolvePrimaryAmsId(
      makeIdleTelemetry({
        primary_ams_id: null,
        ams_trays: [
          { ams_id: 1, slot: 1, present: true, material_type: "PETG-CF" },
          { ams_id: 0, slot: 1, present: true, material_type: "PLA" },
        ],
      })
    ),
    0
  );
});
