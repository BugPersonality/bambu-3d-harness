import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Camera,
  ExternalLink,
  Flame,
  Play,
  ShieldAlert,
  ShieldCheck,
  Wind,
} from "lucide-react";
import type {
  PrintChecklistAck,
  StudioStatePayload,
} from "../../types/studio";
import { formatDuration, isTrayPlaSensitiveOrUnknown } from "../../lib/coords";

interface PreFlightTabProps {
  payload: StudioStatePayload | null;
  resolveAssetUrl: (relUrl: string | null | undefined) => string | null;
  onOpenBambuStudio: () => Promise<void>;
  onStartPrint: (checklist: PrintChecklistAck) => Promise<void>;
  onStartAmsDrying: (params: {
    temp_c: number;
    duration_h: number;
    human_pla_removed_confirmed: boolean;
    has_external_24v_adapter: boolean;
    rotate_tray: boolean;
  }) => Promise<void>;
  onCaptureBedSnapshot: () => Promise<void>;
}

const AMS_PLA_MAX_TEMP_C = 48;

export function PreFlightTab({
  payload,
  resolveAssetUrl,
  onOpenBambuStudio,
  onStartPrint,
  onStartAmsDrying,
  onCaptureBedSnapshot,
}: PreFlightTabProps) {
  const stagedPrint = payload?.staged_print ?? null;
  const stagedDry = payload?.staged_ams_dry ?? null;
  const qaSlice = payload?.qa_slice ?? null;
  const telemetry = payload?.telemetry ?? null;
  const calibration = payload?.calibration ?? null;

  // 4 mandatory human physical Pre-Flight checkboxes (canonical PrintChecklistAck)
  const [checklist, setChecklist] = useState<PrintChecklistAck>({
    bed_clear_confirmed: false,
    plate_clean_and_correct: false,
    material_and_ventilation_ok: false,
    nozzle_and_preview_verified: false,
  });

  // AMS 2 Pro Drying state (re-syncs whenever a new staged drying ticket arrives)
  const [dryTempC, setDryTempC] = useState<number>(stagedDry?.temp_c ?? 45);
  const [dryDurationH, setDryDurationH] = useState<number>(stagedDry?.duration_h ?? 6);
  const [plaRemovedConfirmed, setPlaRemovedConfirmed] = useState(false);
  const [rotateTray, setRotateTray] = useState(stagedDry?.rotate_tray ?? false);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  useEffect(() => {
    setChecklist({
      bed_clear_confirmed: false,
      plate_clean_and_correct: false,
      material_and_ventilation_ok: false,
      nozzle_and_preview_verified: false,
    });
  }, [stagedPrint?.ticket_id, payload?.active_project_id, payload?.active_iteration]);

  useEffect(() => {
    if (!stagedDry) return;
    setDryTempC(stagedDry.temp_c);
    setDryDurationH(stagedDry.duration_h);
    setRotateTray(Boolean(stagedDry.rotate_tray));
    setPlaRemovedConfirmed(false);
  }, [stagedDry?.ticket_id, stagedDry?.temp_c, stagedDry?.duration_h, stagedDry?.rotate_tray]);

  const allChecklistChecked =
    checklist.bed_clear_confirmed &&
    checklist.plate_clean_and_correct &&
    checklist.material_and_ventilation_ok &&
    checklist.nozzle_and_preview_verified;

  // Derive material & economics from staged ticket or slicer QA
  const materialIds = stagedPrint?.material_ids ??
    payload?.qa_geometry?.part_materials ?? [payload?.qa_geometry?.material ?? "pla_basic"];
  const isPetgCf = materialIds.some((m) => /petg|cf/i.test(m));

  const estimatedTimeS = stagedPrint?.estimated_time_s ?? qaSlice?.estimated_time_s ?? 0;
  const totalWeightG = stagedPrint?.total_weight_g ?? qaSlice?.total_weight_g ?? 0;
  const flushRatio = stagedPrint?.flush_ratio ?? qaSlice?.flush_ratio ?? 0;
  const flushWarning = flushRatio > 0.25 || Boolean(qaSlice?.flush_warning);
  const filamentUsage = stagedPrint?.filament_usage?.length
    ? stagedPrint.filament_usage
    : (qaSlice?.filament_usage ?? []);

  // AMS 2 Pro tray safety analysis (mirrors print_guard.py validate_ams_drying)
  const traysToCheck = useMemo(() => {
    if (telemetry && telemetry.ams_trays.length > 0) {
      return telemetry.ams_trays;
    }
    if (calibration?.ams_slots && calibration.ams_slots.length > 0) {
      return calibration.ams_slots.map((s) => ({
        slot: s.slot,
        present: true,
        material_type: s.material_id,
        tray_sub_brands: `${s.color_name} ${s.material_id}`,
        color_hex: s.color_hex,
      }));
    }
    return [];
  }, [telemetry, calibration]);

  const blockingPlaTrays = useMemo(() => {
    return traysToCheck
      .map((t) => ({ slot: t.slot, ...isTrayPlaSensitiveOrUnknown(t) }))
      .filter((t) => t.sensitive);
  }, [traysToCheck]);

  const tempValid = Number.isFinite(dryTempC);
  const durationValid = Number.isFinite(dryDurationH);
  const requiresPlaRemoval = !tempValid || dryTempC > AMS_PLA_MAX_TEMP_C;
  const hasExternal24v = Boolean(
    telemetry?.has_external_24v_adapter ?? calibration?.has_external_24v_adapter ?? false
  );
  const printerActive =
    telemetry?.state === "RUNNING" ||
    telemetry?.state === "PREPARE" ||
    telemetry?.state === "PAUSE";

  // HARD UI INTERLOCK: disable AMS Dry button on offline/unknown printer, NaN/out-of-bounds, OR >48°C with PLA/TPU/unknown tray OR unconfirmed removal
  const amsDryHardBlockedReason = (() => {
    if (
      telemetry?.online === false ||
      telemetry?.state === "OFFLINE" ||
      telemetry?.state === "UNKNOWN"
    ) {
      const stateLabel = telemetry?.online === false ? "OFFLINE" : (telemetry?.state ?? "OFFLINE");
      return `HARD BLOCK: Printer is ${stateLabel} — reconnect P2S before starting AMS drying.`;
    }
    if (!tempValid || dryTempC < 30 || dryTempC > 85) {
      return "Temperature outside 30–85 °C bounds";
    }
    if (!durationValid || dryDurationH <= 0 || dryDurationH > 24) {
      return "Duration outside 1–24 h bounds";
    }
    if (requiresPlaRemoval && blockingPlaTrays.length > 0) {
      const slots = blockingPlaTrays.map((t) => `Slot ${t.slot} (${t.label})`).join(", ");
      return `HARD BLOCK (>48 °C): Remove PLA/TPU/unknown spools first — detected in ${slots}.`;
    }
    if (requiresPlaRemoval && !plaRemovedConfirmed) {
      return "HARD BLOCK (>48 °C): Explicit human confirmation of physical PLA removal required.";
    }
    if (printerActive && !hasExternal24v) {
      return "HARD BLOCK: P2S Combo requires external 24V/4A adapter to dry while printing.";
    }
    if (printerActive && rotateTray) {
      return "HARD BLOCK: Cannot rotate AMS tray during active print.";
    }
    return null;
  })();

  const rawBedSnapshot = telemetry?.bed_snapshot_path ?? null;
  const isSafeWebSnapshot =
    typeof rawBedSnapshot === "string" &&
    (rawBedSnapshot.startsWith("/projects/") ||
      /^https?:\/\//i.test(rawBedSnapshot) ||
      rawBedSnapshot.startsWith("data:"));
  const resolvedBedSnapshot = isSafeWebSnapshot ? resolveAssetUrl(rawBedSnapshot) : null;
  const bedSnapshotUrl =
    resolvedBedSnapshot && telemetry?.bed_snapshot_at && !resolvedBedSnapshot.startsWith("data:")
      ? `${resolvedBedSnapshot}${resolvedBedSnapshot.includes("?") ? "&" : "?"}t=${encodeURIComponent(telemetry.bed_snapshot_at)}`
      : resolvedBedSnapshot;

  return (
    <div className="p-3 space-y-3 text-xs" data-testid="preflight-panel">
      {/* 1. Pre-Flight Safety Gate Card */}
      <section className="rounded-xl bg-slate-900/90 border border-slate-700/80 p-3 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 font-semibold text-slate-100">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            <span>Pre-Flight Safety Gate</span>
          </div>
          <span className="rounded-md bg-slate-950 border border-slate-700 px-1.5 py-0.5 text-[10px] font-mono text-slate-300">
            {stagedPrint ? stagedPrint.ticket_id : "Not Staged"}
          </span>
        </div>

        {/* Print Economics Summary */}
        <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px]">
          <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800">
            <div className="text-[10px] text-slate-500">Est. Time</div>
            <div className="text-slate-100">{formatDuration(estimatedTimeS)}</div>
          </div>
          <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800">
            <div className="text-[10px] text-slate-500">Total Mass</div>
            <div className="text-slate-100">
              {totalWeightG > 0 ? `${totalWeightG.toFixed(1)} g` : "—"}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800">
            <div className="text-[10px] text-slate-500">AMS Flush</div>
            <div className={flushWarning ? "text-amber-300 font-bold" : "text-emerald-300"}>
              {(flushRatio * 100).toFixed(1)}%
            </div>
          </div>
        </div>

        {/* Per-Slot Grams */}
        {filamentUsage.length > 0 && (
          <div className="space-y-1">
            <div className="text-[10px] uppercase tracking-wider text-slate-500">
              AMS Slot Consumption
            </div>
            {filamentUsage.map((u) => (
              <div
                key={`slot-use-${u.slot}`}
                className="flex items-center justify-between rounded-md bg-slate-950/70 border border-slate-800 px-2 py-1 text-[11px] font-mono"
              >
                <div className="flex items-center gap-1.5">
                  <span
                    className="w-2.5 h-2.5 rounded-full border border-white/30"
                    style={{ backgroundColor: u.color_hex || "#94A3B8" }}
                  />
                  <span className="text-slate-200">
                    Slot {u.slot} · {u.material || "Filament"}
                  </span>
                </div>
                <span className="text-slate-300">
                  {u.used_g.toFixed(1)} g
                  {u.flush_g ? ` (+${u.flush_g.toFixed(1)}g flush)` : ""}
                </span>
              </div>
            ))}
          </div>
        )}

        {/* AMS Flush > 25% Warning Banner */}
        {flushWarning && (
          <div
            data-testid="flush-warning-banner"
            className="rounded-lg bg-amber-950/60 border border-amber-500/60 p-2.5 flex items-start gap-2 text-[11px] text-amber-200"
          >
            <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400 mt-0.5" />
            <div>
              <div className="font-semibold text-amber-300">
                High AMS Flush Waste ({(flushRatio * 100).toFixed(1)}% &gt; 25%)
              </div>
              <p className="text-amber-200/90 mt-0.5">
                Consider splitting parts by color or grouping filament swaps by Z-height to cut purge
                waste.
              </p>
            </div>
          </div>
        )}

        {/* 15 m² Home Office Air Quality Banner (PLA vs PETG-CF) */}
        <div
          data-testid="air-quality-banner"
          className={`rounded-lg border p-2.5 flex items-start gap-2 text-[11px] ${
            isPetgCf
              ? "bg-amber-950/55 border-amber-500/60 text-amber-100"
              : "bg-sky-950/45 border-sky-500/40 text-sky-100"
          }`}
        >
          <Wind
            className={`w-4 h-4 shrink-0 mt-0.5 ${isPetgCf ? "text-amber-400" : "text-sky-400"}`}
          />
          <div>
            <div className="font-semibold">
              {isPetgCf
                ? "15 m² Office Air Quality · PETG-CF Discipline"
                : "15 m² Office Air Quality · PLA Basic (Low-Emission)"}
            </div>
            <p className="opacity-90 mt-0.5 leading-relaxed">
              {stagedPrint?.air_quality_advisory ||
                (isPetgCf
                  ? "Crack window for micro-ventilation, run HEPA H13 + granular carbon purifier on High during print + 20 min after. Verify 0.4 mm hardened steel nozzle & 65 °C dried PETG-CF. NEVER dry-sand carbon fiber indoors."
                  : "Run HEPA H13 + granular carbon purifier beside P2S, enable post-print purification, and crack window for sessions > 2 h.")}
            </p>
          </div>
        </div>

        {/* Live P2S Bed Camera Snapshot (Phase 1 LAN vs Phase 0 Graceful Notice) */}
        <div className="rounded-lg bg-slate-950/75 border border-slate-800 p-2.5 space-y-2">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 font-medium text-slate-200 text-[11px]">
              <Camera className="w-3.5 h-3.5 text-sky-400" />
              P2S Bed Snapshot
            </span>
            <button
              type="button"
              disabled={busyAction === "snapshot"}
              onClick={async () => {
                setBusyAction("snapshot");
                try {
                  await onCaptureBedSnapshot();
                } finally {
                  setBusyAction(null);
                }
              }}
              className="rounded px-2 py-0.5 text-[10px] bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 cursor-pointer disabled:opacity-50"
            >
              {busyAction === "snapshot" ? "Capturing…" : "Refresh Bed Photo"}
            </button>
          </div>

          {bedSnapshotUrl ? (
            <img
              src={bedSnapshotUrl}
              alt="Bambu Lab P2S bed snapshot"
              className="w-full h-32 object-cover rounded-md border border-slate-700"
            />
          ) : (
            <div className="rounded-md bg-slate-900/80 border border-dashed border-slate-700 p-2.5 text-[11px] text-slate-400">
              {payload?.studio_mode === "phase1_lan"
                ? "No fresh bed snapshot captured yet. Click Refresh Bed Photo to grab an RTSPS frame."
                : "Phase 0 Offline Mode: RTSPS live bed camera activates in Phase 1 LAN + Developer Mode. Visually inspect the physical P2S Textured PEI plate before confirming."}
            </div>
          )}
        </div>

        {/* 4 Mandatory Physical Human Checklist Checkboxes */}
        <div className="space-y-1.5 pt-1">
          <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
            Mandatory Human Pre-Flight Checklist (4/4)
          </div>
          {(
            [
              {
                key: "bed_clear_confirmed",
                label: "Build plate is clean, dry, and physically clear of previous prints",
              },
              {
                key: "plate_clean_and_correct",
                label: "Installed plate matches sliced profile (Textured PEI)",
              },
              {
                key: "material_and_ventilation_ok",
                label: "Correct AMS spools loaded & 15 m² ventilation / HEPA+carbon active",
              },
              {
                key: "nozzle_and_preview_verified",
                label: "0.4 mm hardened steel nozzle & layer preview verified",
              },
            ] as const
          ).map((item) => (
            <label
              key={item.key}
              className="flex items-start gap-2 rounded-lg bg-slate-950/70 border border-slate-800 px-2.5 py-1.5 cursor-pointer hover:border-slate-700"
            >
              <input
                type="checkbox"
                checked={checklist[item.key]}
                onChange={(e) =>
                  setChecklist((prev) => ({ ...prev, [item.key]: e.target.checked }))
                }
                className="mt-0.5 accent-emerald-400"
              />
              <span className="text-[11px] text-slate-200 leading-snug">{item.label}</span>
            </label>
          ))}
        </div>

        {/* App-Only Hardware Buttons */}
        <div className="flex flex-col gap-2 pt-1">
          <button
            type="button"
            disabled={busyAction === "bambu"}
            onClick={async () => {
              setBusyAction("bambu");
              try {
                await onOpenBambuStudio();
              } finally {
                setBusyAction(null);
              }
            }}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 py-2 text-xs font-medium text-slate-100 cursor-pointer transition disabled:opacity-50"
          >
            <ExternalLink className="w-3.5 h-3.5 text-sky-400" />
            <span>
              Open in Bambu Studio
              {payload && !payload.bambu_studio_available ? " (not installed)" : ""}
            </span>
          </button>

          <button
            type="button"
            data-testid="confirm-start-print-btn"
            disabled={
              !stagedPrint ||
              stagedPrint.status !== "staged" ||
              !allChecklistChecked ||
              busyAction === "start_print"
            }
            onClick={async () => {
              setBusyAction("start_print");
              try {
                await onStartPrint(checklist);
              } finally {
                setBusyAction(null);
              }
            }}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:bg-slate-800 disabled:text-slate-500 disabled:border disabled:border-slate-700 py-2 text-xs font-semibold text-slate-950 cursor-pointer disabled:cursor-not-allowed transition"
          >
            <Play className="w-3.5 h-3.5" />
            <span>
              {busyAction === "start_print"
                ? "Verifying SHA-256 & Starting…"
                : !stagedPrint
                  ? "Stage Print Job First"
                  : stagedPrint.status !== "staged"
                    ? `Print Ticket ${stagedPrint.status}`
                    : !allChecklistChecked
                      ? "Complete 4/4 Checks to Start"
                      : "Confirm & Start Print"}
            </span>
          </button>
        </div>
      </section>

      {/* 2. AMS 2 Pro Active Drying Card (Hard >48 °C PLA-Melt Interlock) */}
      <section
        data-testid="ams-drying-card"
        className="rounded-xl bg-slate-900/90 border border-slate-700/80 p-3 space-y-2.5"
      >
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 font-semibold text-slate-100">
            <Flame className="w-4 h-4 text-orange-400" />
            <span>AMS 2 Pro Dry</span>
          </div>
          <span className="text-[10px] font-mono text-slate-400">
            PLA cap: ≤{AMS_PLA_MAX_TEMP_C} °C
          </span>
        </div>

        {/* Presets */}
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={() => {
              setDryTempC(45);
              setDryDurationH(6);
            }}
            className={`rounded-lg border px-2 py-1.5 text-[11px] font-medium cursor-pointer ${
              dryTempC <= 48
                ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-200"
                : "bg-slate-950 border-slate-800 text-slate-300"
            }`}
          >
            PLA Safe · 45 °C / 6 h
          </button>
          <button
            type="button"
            data-testid="preset-petg-dry-65"
            onClick={() => {
              setDryTempC(65);
              setDryDurationH(8);
            }}
            className={`rounded-lg border px-2 py-1.5 text-[11px] font-medium cursor-pointer ${
              dryTempC > 48
                ? "bg-orange-500/20 border-orange-400/60 text-orange-200"
                : "bg-slate-950 border-slate-800 text-slate-300"
            }`}
          >
            PETG-CF · 65 °C / 8 h
          </button>
        </div>

        <div className="grid grid-cols-2 gap-2 text-[11px]">
          <label className="flex flex-col gap-1">
            <span className="text-slate-400">Target Temp (°C)</span>
            <input
              aria-label="AMS drying temperature Celsius"
              type="number"
              min={30}
              max={85}
              value={Number.isFinite(dryTempC) ? dryTempC : ""}
              onChange={(e) =>
                setDryTempC(e.target.value === "" ? Number.NaN : Number(e.target.value))
              }
              className="rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 font-mono text-slate-100"
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-slate-400">Duration (hours)</span>
            <input
              aria-label="AMS drying duration hours"
              type="number"
              min={1}
              max={24}
              value={Number.isFinite(dryDurationH) ? dryDurationH : ""}
              onChange={(e) =>
                setDryDurationH(e.target.value === "" ? Number.NaN : Number(e.target.value))
              }
              className="rounded-lg bg-slate-950 border border-slate-700 px-2 py-1 font-mono text-slate-100"
            />
          </label>
        </div>

        {/* Active AMS Trays Inventory */}
        {traysToCheck.length > 0 && (
          <div className="grid grid-cols-2 gap-1 text-[10px] font-mono">
            {traysToCheck.map((t) => {
              const check = isTrayPlaSensitiveOrUnknown(t);
              const hazard = requiresPlaRemoval && check.sensitive;
              return (
                <div
                  key={`dry-tray-${t.slot}`}
                  className={`rounded px-2 py-1 border flex items-center justify-between ${
                    hazard
                      ? "bg-red-950/60 border-red-500/70 text-red-200"
                      : "bg-slate-950/70 border-slate-800 text-slate-300"
                  }`}
                >
                  <span>S{t.slot}: {check.label}</span>
                  {hazard && <span className="text-red-400 font-bold">MELT!</span>}
                </div>
              );
            })}
          </div>
        )}

        <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={rotateTray}
            onChange={(e) => setRotateTray(e.target.checked)}
            className="accent-sky-400"
          />
          <span>Rotate spool tray during idle drying (prohibited during print)</span>
        </label>

        {/* Mandatory >48 °C Human PLA Removal Checkbox */}
        {requiresPlaRemoval && (
          <div className="rounded-lg bg-red-950/55 border border-red-500/65 p-2.5 space-y-2 text-[11px]">
            <div className="flex items-start gap-2 text-red-200">
              <ShieldAlert className="w-4 h-4 shrink-0 text-red-400 mt-0.5" />
              <div>
                <div className="font-semibold text-red-300">
                  &gt;48 °C PLA-Melt Hardware Interlock
                </div>
                <p className="text-red-200/90 mt-0.5">
                  AMS 2 Pro heats one shared chamber. Bambu PLA softens at 57 °C Vicat — physically
                  remove ALL PLA / PLA+ / TPU spools into sealed desiccant bags before drying at{" "}
                  {dryTempC} °C.
                </p>
              </div>
            </div>
            <label className="flex items-start gap-2 cursor-pointer text-red-100">
              <input
                data-testid="confirm-pla-removed-checkbox"
                type="checkbox"
                checked={plaRemovedConfirmed}
                onChange={(e) => setPlaRemovedConfirmed(e.target.checked)}
                className="mt-0.5 accent-red-400"
              />
              <span>
                I have physically removed ALL PLA / PLA+ / TPU spools from the AMS 2 Pro chamber
              </span>
            </label>
          </div>
        )}

        {amsDryHardBlockedReason && (
          <div
            data-testid="ams-dry-block-reason"
            className="rounded-lg bg-red-950/40 border border-red-500/40 px-2.5 py-1.5 text-[11px] text-red-300"
          >
            {amsDryHardBlockedReason}
          </div>
        )}

        <button
          type="button"
          data-testid="start-ams-drying-btn"
          disabled={Boolean(amsDryHardBlockedReason) || busyAction === "ams_dry"}
          onClick={async () => {
            setBusyAction("ams_dry");
            try {
              await onStartAmsDrying({
                temp_c: dryTempC,
                duration_h: dryDurationH,
                human_pla_removed_confirmed: plaRemovedConfirmed,
                has_external_24v_adapter: hasExternal24v,
                rotate_tray: rotateTray,
              });
            } finally {
              setBusyAction(null);
            }
          }}
          className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-orange-500 hover:bg-orange-400 disabled:bg-slate-800 disabled:text-slate-500 disabled:border disabled:border-slate-700 py-2 text-xs font-semibold text-slate-950 cursor-pointer disabled:cursor-not-allowed transition"
        >
          <Flame className="w-3.5 h-3.5" />
          <span>
            {busyAction === "ams_dry"
              ? "Validating Interlock…"
              : `Start AMS 2 Pro Drying (${dryTempC} °C / ${dryDurationH} h)`}
          </span>
        </button>
      </section>
    </div>
  );
}
