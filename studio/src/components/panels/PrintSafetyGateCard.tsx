import { useState } from "react";
import {
  AlertTriangle,
  Camera,
  ExternalLink,
  Play,
  ShieldCheck,
  Wind,
} from "lucide-react";
import type { PrintChecklistAck, StudioStatePayload } from "../../types/studio";
import { formatDuration } from "../../lib/coords";
import {
  evaluatePrintNozzleStatus,
  evaluatePrintPlateStatus,
  resolveFlushWarnRatio,
} from "../../lib/amsInterlock";

export interface PrintSafetyGateCardProps {
  viewReady: boolean;
  payload: StudioStatePayload | null;
  resolveAssetUrl: (relUrl: string | null | undefined) => string | null;
  onOpenBambuStudio: () => Promise<void>;
  onStartPrint: (checklist: PrintChecklistAck) => Promise<void>;
  onCaptureBedSnapshot: () => Promise<void>;
}

const EMPTY_CHECKLIST: PrintChecklistAck = {
  bed_clear_confirmed: false,
  plate_clean_and_correct: false,
  material_and_ventilation_ok: false,
  nozzle_and_preview_verified: false,
};

const CHECKLIST_ITEMS = [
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
] as const;

export function PrintSafetyGateCard({
  viewReady,
  payload,
  resolveAssetUrl,
  onOpenBambuStudio,
  onStartPrint,
  onCaptureBedSnapshot,
}: PrintSafetyGateCardProps) {
  const stagedPrint = payload?.staged_print ?? null;
  const qaSlice = payload?.artifacts.slice_verified ? payload.qa_slice : null;
  const price = payload?.artifacts.material_cost_rub;
  const canOpen = viewReady && payload?.bambu_studio_available && payload.artifacts.model_3mf_url;
  const telemetry = payload?.telemetry ?? null;
  const calibration = payload?.calibration ?? null;

  const [checklist, setChecklist] = useState<PrintChecklistAck>(EMPTY_CHECKLIST);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const blocked = !payload?.artifacts.preflight_ready
    ? "Pre-flight incomplete"
    : !stagedPrint ? "Stage this version first"
      : stagedPrint.status !== "staged" ? `Ticket · ${stagedPrint.status}`
        : !viewReady ? "Check preview and unlock Studio"
          : !telemetry?.online || !["IDLE", "FINISH"].includes(telemetry.state)
            ? "Wait for P2S to be idle" : null;

  const runBusy = async (key: string, fn: () => Promise<void>) => {
    setBusyAction(key);
    try {
      await fn();
    } finally {
      setBusyAction(null);
    }
  };

  const allChecklistChecked =
    checklist.bed_clear_confirmed &&
    checklist.plate_clean_and_correct &&
    checklist.material_and_ventilation_ok &&
    checklist.nozzle_and_preview_verified;

  const materialIds = stagedPrint?.material_ids ?? payload?.qa_geometry?.part_materials ??
    qaSlice?.filament_usage.map((u) => u.material) ?? [];
  const isPetgCf = materialIds.some((m) => /petg|cf/i.test(m));
  const isPla = materialIds.length > 0 && materialIds.every((m) => /pla/i.test(m));
  const estimatedTimeS = qaSlice?.estimated_time_s;
  const totalWeightG = qaSlice?.total_weight_g;
  const flushRatio = qaSlice?.flush_ratio ?? 0;
  const flushWarnRatio = resolveFlushWarnRatio(calibration);
  const flushWarning = flushRatio > flushWarnRatio || Boolean(qaSlice?.flush_warning);
  const nozzleStatus = evaluatePrintNozzleStatus(telemetry, stagedPrint, calibration);
  const plateStatus = evaluatePrintPlateStatus(telemetry, stagedPrint, calibration);
  const startBlocked = blocked || nozzleStatus.blockedReason || plateStatus.blockedReason;
  const filamentUsage = qaSlice?.filament_usage ?? [];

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
    <section className="rounded-xl bg-slate-900/90 border border-slate-700/80 p-3 space-y-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 font-semibold text-slate-100">
          <ShieldCheck className="w-4 h-4 text-slate-400" />
          <span>Pre-Flight Safety Gate</span>
        </div>
        <span className="rounded-md bg-slate-950 border border-slate-700 px-1.5 py-0.5 text-[10px] font-mono text-slate-300">
          {stagedPrint ? stagedPrint.ticket_id : "Not Staged"}
        </span>
      </div>

      <p className="text-[11px] leading-relaxed text-slate-300">
        {payload?.artifacts.readiness_note || "Refresh this version to check the selected plate."}
      </p>
      <button
        type="button"
        disabled={!canOpen || !!busyAction}
        onClick={() => void runBusy("bambu", onOpenBambuStudio)}
        className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 py-2 text-xs font-medium text-slate-100 cursor-pointer transition disabled:opacity-50"
      >
        <ExternalLink className="w-3.5 h-3.5 text-sky-400" />
        {!payload?.artifacts.model_3mf_url ? "Select a plate with a 3MF"
          : !payload.bambu_studio_available ? "Bambu Studio unavailable"
            : !viewReady ? "Check preview and unlock Studio" : "Open in Bambu Studio"}
      </button>

      {/* Print Economics Summary */}
      <div className="grid grid-cols-4 gap-1.5 font-mono text-[11px]">
        <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800">
          <div className="text-[10px] text-slate-500">Est. Time</div>
          <div className="text-slate-100">{estimatedTimeS ? formatDuration(estimatedTimeS) : "—"}</div>
        </div>
        <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800">
          <div className="text-[10px] text-slate-500">Total Mass</div>
          <div className="text-slate-100">
            {totalWeightG && totalWeightG > 0 ? `${totalWeightG.toFixed(1)} g` : "—"}
          </div>
        </div>
        <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800">
          <div className="text-[10px] text-slate-500">AMS Flush</div>
          <div className={flushWarning ? "text-amber-300 font-bold" : "text-emerald-300"}>
            {qaSlice ? `${(flushRatio * 100).toFixed(1)}%` : "—"}
          </div>
        </div>
        <div className="rounded-lg bg-slate-950/80 p-2 border border-slate-800">
          <div className="text-[10px] text-slate-500">Material</div>
          <div className="text-slate-100">{price != null ? `${price.toFixed(2)} ₽` : "Unknown"}
          </div>
        </div>
      </div>

      {/* Installed Nozzle Telemetry Readout & Safety Warning */}
      {telemetry && (
        <div className="flex items-center justify-between rounded-md bg-slate-950/70 border border-slate-800 px-2 py-1 text-[11px] font-mono">
          <span className="text-slate-400">Installed Nozzle</span>
          <span
            data-testid="telemetry-nozzle-label"
            className={
              nozzleStatus.blockedReason ? "text-red-300 font-semibold" : "text-emerald-300"
            }
          >
            {nozzleStatus.reportedLabel}
            <span className="text-slate-500">
              {" "}
              (exp. {nozzleStatus.expectedMm.toFixed(1)} mm)
            </span>
          </span>
        </div>
      )}

      {nozzleStatus.blockedReason && (
        <div
          data-testid="nozzle-warning-banner"
          className="rounded-lg bg-red-950/55 border border-red-500/60 p-2.5 flex items-start gap-2 text-[11px] text-red-200"
        >
          <AlertTriangle className="w-4 h-4 shrink-0 text-red-400 mt-0.5" />
          <div>
            <div className="font-semibold text-red-300">
              {nozzleStatus.unknown ? "Unknown Installed Nozzle" : "Nozzle Diameter Mismatch"}
            </div>
            <p className="text-red-200/90 mt-0.5">{nozzleStatus.blockedReason}</p>
          </div>
        </div>
      )}

      {/* Installed Build Plate Telemetry Readout & Warning/Mismatch Banner */}
      {telemetry && (
        <div className="flex items-center justify-between rounded-md bg-slate-950/70 border border-slate-800 px-2 py-1 text-[11px] font-mono">
          <span className="text-slate-400">Build Plate</span>
          <span
            data-testid="telemetry-plate-label"
            className={
              plateStatus.blockedReason
                ? "text-red-300 font-semibold"
                : plateStatus.warningReason
                  ? "text-amber-300 font-semibold"
                  : "text-emerald-300"
            }
          >
            {plateStatus.reportedLabel}
            <span className="text-slate-500"> (exp. {plateStatus.expectedLabel})</span>
          </span>
        </div>
      )}

      {plateStatus.blockedReason && (
        <div
          data-testid="plate-mismatch-banner"
          className="rounded-lg bg-red-950/55 border border-red-500/60 p-2.5 flex items-start gap-2 text-[11px] text-red-200"
        >
          <AlertTriangle className="w-4 h-4 shrink-0 text-red-400 mt-0.5" />
          <div>
            <div className="font-semibold text-red-300">Build Plate Mismatch</div>
            <p className="text-red-200/90 mt-0.5">{plateStatus.blockedReason}</p>
          </div>
        </div>
      )}

      {plateStatus.warningReason && !plateStatus.blockedReason && (
        <div
          data-testid="plate-warning-banner"
          className="rounded-lg bg-amber-950/55 border border-amber-500/60 p-2.5 flex items-start gap-2 text-[11px] text-amber-200"
        >
          <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400 mt-0.5" />
          <div>
            <div className="font-semibold text-amber-300">Build Plate Unreported in IDLE</div>
            <p className="text-amber-200/90 mt-0.5">{plateStatus.warningReason}</p>
          </div>
        </div>
      )}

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

      {/* AMS Flush Warning Banner */}
      {flushWarning && (
        <div
          data-testid="flush-warning-banner"
          className="rounded-lg bg-amber-950/60 border border-amber-500/60 p-2.5 flex items-start gap-2 text-[11px] text-amber-200"
        >
          <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400 mt-0.5" />
          <div>
            <div className="font-semibold text-amber-300">
              High AMS Flush Waste ({(flushRatio * 100).toFixed(1)}% &gt;{" "}
              {Math.round(flushWarnRatio * 100)}%)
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
              : isPla ? "15 m² Office Air Quality · PLA" : "15 m² Office Air Quality"}
          </div>
          <p className="opacity-90 mt-0.5 leading-relaxed">
            {stagedPrint?.air_quality_advisory ||
              (isPetgCf
                ? "Crack window for micro-ventilation, run HEPA H13 + granular carbon purifier on High during print + 20 min after. Verify 0.4 mm hardened steel nozzle & 65 °C dried PETG-CF. NEVER dry-sand carbon fiber indoors."
                : !isPla ? "Verify material and ventilation requirements before printing."
                : "Run HEPA H13 + granular carbon purifier beside P2S, enable post-print purification, and crack window for sessions > 2 h.")}
          </p>
        </div>
      </div>

      {/* Live P2S Bed Camera Snapshot */}
      <div className="rounded-lg bg-slate-950/75 border border-slate-800 p-2.5 space-y-2">
        <div className="flex items-center justify-between">
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-200 text-[11px]">
            <Camera className="w-3.5 h-3.5 text-sky-400" />
            P2S Bed Snapshot
          </span>
          <button
            type="button"
            disabled={!!busyAction}
            onClick={() => void runBusy("snapshot", onCaptureBedSnapshot)}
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
          Mandatory Human Pre-Flight Checklist ({Object.values(checklist).filter(Boolean).length}/4)
        </div>
        {CHECKLIST_ITEMS.map((item) => (
          <label
            key={item.key}
            className="flex items-start gap-2 rounded-lg bg-slate-950/70 border border-slate-800 px-2.5 py-1.5 cursor-pointer hover:border-slate-700"
          >
            <input
              type="checkbox"
              disabled={!!startBlocked || !!busyAction}
              checked={checklist[item.key]}
              onChange={(e) =>
                setChecklist((prev) => ({ ...prev, [item.key]: e.target.checked }))
              }
              className="mt-0.5 accent-emerald-400"
            />
            <span className="text-[11px] text-slate-200 leading-snug">
              {item.key === "nozzle_and_preview_verified"
                ? `${nozzleStatus.expectedMm.toFixed(1)} mm hardened steel nozzle & layer preview verified`
                : item.key === "plate_clean_and_correct"
                  ? `Installed plate matches sliced profile (${plateStatus.expectedLabel})`
                  : item.label}
            </span>
          </label>
        ))}
      </div>

      <div className="flex flex-col gap-2 pt-1">
        <button
          type="button"
          data-testid="confirm-start-print-btn"
          disabled={!!startBlocked || !allChecklistChecked || !!busyAction}
          onClick={() => void runBusy("start_print", () => onStartPrint(checklist))}
          className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:bg-slate-800 disabled:text-slate-500 disabled:border disabled:border-slate-700 py-2 text-xs font-semibold text-slate-950 cursor-pointer disabled:cursor-not-allowed transition"
        >
          <Play className="w-3.5 h-3.5" />
          <span>
            {busyAction === "start_print" ? "Submitting…"
              : blocked || (startBlocked ? "Resolve hardware mismatch first"
                : allChecklistChecked ? "Confirm & Start Print" : "Complete all four checks")}
          </span>
        </button>
      </div>
    </section>
  );
}
