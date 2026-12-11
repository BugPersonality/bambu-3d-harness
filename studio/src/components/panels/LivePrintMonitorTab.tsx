import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  Camera,
  CheckCircle2,
  ClipboardList,
  Eye,
  Lightbulb,
  LightbulbOff,
  Pause,
  Play,
  ShieldAlert,
  Square,
  Thermometer,
  Wind,
  X,
} from "lucide-react";
import type {
  StudioStatePayload,
  WatchdogMilestoneSnapshot,
} from "../../types/studio";
import {
  buildTempSparklinePaths,
  CANONICAL_MILESTONES,
  evaluateAirQualityCardState,
  evaluatePrintControlGuards,
  formatActiveAmsTray,
  formatEtaMinutes,
  formatSpeedLevel,
  formatStageDisplay,
  getWatchdogHealthPresentation,
  isPrinterStateActive,
  resolveEffectiveHealth,
  resolveSafeSnapshotUrl,
} from "../../lib/printMonitor";
import { SkipObjectsPlateMap } from "./SkipObjectsPlateMap";

export interface LivePrintMonitorTabProps {
  payload: StudioStatePayload | null;
  autoPollingActive: boolean;
  resolveAssetUrl: (relUrl: string | null | undefined) => string | null;
  onCaptureBedSnapshot: () => Promise<void>;
  onPausePrint: (reason?: string) => Promise<boolean>;
  onResumePrint: (humanIssueResolvedConfirmed: boolean) => Promise<boolean>;
  onStopPrint: (confirmCancel: boolean, reason?: string) => Promise<boolean>;
  onSkipObjects: (objectIds: number[], humanSkipConfirmed: boolean) => Promise<boolean>;
  onSetChamberLight: (on: boolean) => Promise<boolean>;
  onAcknowledgeAlert: (eventId: string, dismiss?: boolean) => Promise<boolean>;
}

function severityPillClass(severity: string): string {
  switch (severity) {
    case "critical":
    case "fail":
      return "bg-red-500/20 border-red-500/60 text-red-200";
    case "warn":
      return "bg-amber-500/20 border-amber-500/60 text-amber-200";
    default:
      return "bg-sky-500/15 border-sky-500/40 text-sky-200";
  }
}

export function LivePrintMonitorTab({
  payload,
  autoPollingActive,
  resolveAssetUrl,
  onCaptureBedSnapshot,
  onPausePrint,
  onResumePrint,
  onStopPrint,
  onSkipObjects,
  onSetChamberLight,
  onAcknowledgeAlert,
}: LivePrintMonitorTabProps) {
  const telemetry = payload?.telemetry ?? null;
  const history = payload?.print_monitor;
  const unbound = Boolean(telemetry?.online &&
    isPrinterStateActive(telemetry.state) &&
    (!history?.active || !telemetry.active_job_name || history.project_id !== payload?.active_project_id));
  const monitor = unbound ? null : history ?? null;
  const stagedPrint = monitor?.print_id && monitor.print_id === payload?.staged_print?.ticket_id
    ? payload.staged_print : null;

  const activePrintId = monitor?.print_id ?? null;

  const [selectedMilestoneIdx, setSelectedMilestoneIdx] = useState<number | null>(null);
  const [resumeConfirmed, setResumeConfirmed] = useState(false);
  const [stopConfirmArmed, setStopConfirmArmed] = useState(false);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  useEffect(() => {
    setSelectedMilestoneIdx(null);
    setResumeConfirmed(false);
    setStopConfirmArmed(false);
  }, [activePrintId, payload?.active_project_id, telemetry?.active_job_name]);

  const effectiveHealth = useMemo(
    () => resolveEffectiveHealth(monitor, telemetry),
    [monitor, telemetry]
  );
  const healthPres = useMemo(
    () => getWatchdogHealthPresentation(effectiveHealth),
    [effectiveHealth]
  );

  const stageDisplay = useMemo(() => formatStageDisplay(telemetry), [telemetry]);
  const speedDisplay = useMemo(
    () => formatSpeedLevel(telemetry?.speed_level),
    [telemetry?.speed_level]
  );
  const activeTray = useMemo(
    () => formatActiveAmsTray(telemetry?.active_ams_tray, telemetry?.ams_trays),
    [telemetry?.active_ams_tray, telemetry?.ams_trays]
  );

  const sparkline = useMemo(
    () => buildTempSparklinePaths(monitor?.temp_history ?? []),
    [monitor?.temp_history]
  );

  const controls = useMemo(
    () =>
      evaluatePrintControlGuards({
        monitor,
        telemetry,
        humanIssueResolvedConfirmed: resumeConfirmed,
      }),
    [monitor, telemetry, resumeConfirmed]
  );

  useEffect(() => {
    if (!controls.canStop) {
      setStopConfirmArmed(false);
    }
    if (!controls.canResumeRaw) {
      setResumeConfirmed(false);
    }
  }, [controls.canStop, controls.canResumeRaw]);

  const airCard = useMemo(
    () =>
      evaluateAirQualityCardState(
        monitor?.air_timers,
        telemetry,
        stagedPrint?.material_ids
      ),
    [monitor?.air_timers, telemetry, stagedPrint?.material_ids]
  );

  const milestones: WatchdogMilestoneSnapshot[] = monitor?.milestones ?? [];
  const selectedMilestone =
    selectedMilestoneIdx != null && milestones[selectedMilestoneIdx]
      ? milestones[selectedMilestoneIdx]
      : null;

  const latestSnapshotUrl = useMemo(() => {
    const raw = monitor?.latest_snapshot_url ?? telemetry?.bed_snapshot_path ?? null;
    const token = monitor?.latest_snapshot_at ?? telemetry?.bed_snapshot_at ?? null;
    return resolveSafeSnapshotUrl(raw, token, resolveAssetUrl);
  }, [
    monitor?.latest_snapshot_url,
    monitor?.latest_snapshot_at,
    telemetry?.bed_snapshot_path,
    telemetry?.bed_snapshot_at,
    resolveAssetUrl,
  ]);

  const displayedSnapshotUrl = useMemo(() => {
    if (selectedMilestone) {
      return resolveSafeSnapshotUrl(
        selectedMilestone.url,
        selectedMilestone.captured_at,
        resolveAssetUrl
      );
    }
    return latestSnapshotUrl;
  }, [selectedMilestone, latestSnapshotUrl, resolveAssetUrl]);

  const capturedMilestoneTags = useMemo(
    () => new Set(milestones.map((m) => m.milestone)),
    [milestones]
  );

  const plateObjects = useMemo(() => {
    if (monitor?.plate_objects && monitor.plate_objects.length > 0) {
      return monitor.plate_objects;
    }
    if (stagedPrint?.plate_objects && stagedPrint.plate_objects.length > 0) {
      return stagedPrint.plate_objects;
    }
    return [];
  }, [monitor?.plate_objects, stagedPrint?.plate_objects]);

  const labelObjectEnabled = Boolean(
    monitor?.label_object_enabled ?? stagedPrint?.label_object_enabled
  );

  const edgeCv = monitor?.edge_cv ?? null;
  const hmsAlerts = telemetry?.hms_alerts ?? [];
  const activeAlerts = monitor?.active_alerts ?? [];
  const printErrorCode = telemetry?.print_error_code ?? null;
  const mcPrintErrorCode = telemetry?.mc_print_error_code ?? null;
  const hasAnyAlert =
    hmsAlerts.length > 0 ||
    activeAlerts.length > 0 ||
    Boolean(printErrorCode) ||
    Boolean(mcPrintErrorCode);

  const progressPct = Math.min(100, Math.max(0, telemetry?.progress_pct ?? 0));
  const layerNum = telemetry?.layer_num ?? 0;
  const totalLayers = telemetry?.total_layer_num ?? 0;
  const chamberLightOn = Boolean(telemetry?.chamber_light_on);

  const isTerminal =
    effectiveHealth === "completed" ||
    effectiveHealth === "cancelled" ||
    effectiveHealth === "failed";

  const runBusy = async (key: string, fn: () => Promise<unknown>) => {
    setBusyAction(key);
    try {
      await fn();
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <div className="p-3 space-y-3 text-xs" data-testid="live-print-monitor-panel">
      {/* Top Status Bar */}
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Activity className="w-4 h-4 text-sky-400 shrink-0" />
          <span className="font-semibold text-slate-100 truncate">Live Print Monitor</span>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          {autoPollingActive && (
            <span
              data-testid="monitor-autopolling-badge"
              className="inline-flex items-center gap-1 rounded-full bg-sky-500/10 border border-sky-500/40 px-1.5 py-0.5 text-[9px] font-mono text-sky-300"
              title="Visibility-aware 5 s auto-polling active"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-sky-400 animate-pulse" />
              5s
            </span>
          )}
          <span
            data-testid="monitor-health-badge"
            className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-mono font-semibold ${healthPres.badgeClass}`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                healthPres.dotColor === "emerald"
                  ? "bg-emerald-400"
                  : healthPres.dotColor === "amber"
                    ? "bg-amber-400"
                    : healthPres.dotColor === "red"
                      ? "bg-red-500"
                      : "bg-slate-500"
              } ${healthPres.pulse ? "animate-pulse" : ""}`}
            />
            <span>{healthPres.shortLabel}</span>
            {effectiveHealth === "verifying" && monitor && (
              <span>
                ({monitor.verifying_frames_collected}/{monitor.verifying_frames_required})
              </span>
            )}
          </span>
        </div>
      </div>

      {unbound && (
        <p role="status" className="text-amber-200">
          This printer job is unverified for the selected project. Pause applies to the printer.
        </p>
      )}
      {activePrintId && (
        <div className="text-[11px] text-sky-200">
          Monitored job · {monitor?.iteration ?? "Unknown version"} · {activePrintId}
        </div>
      )}

      {/* P6 Postmortem Ready Summary on Terminal State */}
      {isTerminal && monitor?.telemetry_log_rel_path && (
        <div
          data-testid="p6-retro-handoff-banner"
          className="rounded-xl bg-sky-950/45 border border-sky-500/45 p-2.5 flex items-start gap-2 text-[11px] text-sky-100"
        >
          <ClipboardList className="w-4 h-4 shrink-0 text-sky-400 mt-0.5" />
          <div className="min-w-0">
            <div className="font-semibold text-sky-200">
              P6 Physical Retro Ready ({activePrintId ?? "Print"})
            </div>
            <p className="text-sky-100/85 mt-0.5 leading-snug">
              Saved{" "}
              <code className="text-[10px] text-sky-300">
                {monitor.telemetry_log_rel_path}
              </code>{" "}
              and {milestones.length} snapshot{milestones.length === 1 ? "" : "s"}. Inspect the
              part with calipers and run{" "}
              <code className="text-[10px] text-sky-300">
                uv run harness memory retro {payload?.active_project_id ?? "<project>"}
              </code>
              .
            </p>
          </div>
        </div>
      )}

      {/* 1. Progress & Telemetry Card */}
      <section
        data-testid="monitor-telemetry-card"
        className="rounded-xl bg-slate-900/90 border border-slate-700/80 p-3 space-y-2.5"
      >
        <div className="flex items-center justify-between gap-2 text-[11px]">
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="font-mono text-slate-200 font-semibold">
              {progressPct}%
            </span>
            <span className="text-slate-500">·</span>
            <span className="font-mono text-slate-300 truncate">
              Layer {totalLayers > 0 ? `${layerNum} / ${totalLayers}` : "—"}
            </span>
          </div>
          <span className="font-mono text-slate-300 shrink-0">
            ETA {formatEtaMinutes(telemetry?.remaining_time_min)}
          </span>
        </div>

        {/* Progress Bar */}
        <div className="w-full h-2 rounded-full bg-slate-950 border border-slate-800 overflow-hidden">
          <div
            className={`h-full transition-all duration-500 ${
              healthPres.dotColor === "red"
                ? "bg-red-500"
                : healthPres.dotColor === "amber"
                  ? "bg-amber-400"
                  : "bg-emerald-400"
            }`}
            style={{ width: `${progressPct}%` }}
          />
        </div>

        {/* Stage Badge + Masked Edge CV Note */}
        <div className="flex flex-wrap items-center justify-between gap-1.5 text-[11px]">
          <div className="inline-flex items-center gap-1.5 rounded-md bg-slate-950/80 border border-slate-800 px-2 py-1 font-mono text-slate-200">
            <span className="text-slate-400">Stage</span>
            <span data-testid="monitor-stage-label" className="text-slate-100">
              {stageDisplay.label}
            </span>
            {stageDisplay.code != null && (
              <span className="text-[10px] text-slate-500">(#{stageDisplay.code})</span>
            )}
          </div>
          <div className="inline-flex items-center gap-1 rounded-md bg-slate-950/80 border border-slate-800 px-2 py-1 font-mono text-slate-200">
            <span className="text-slate-400">Speed</span>
            <span data-testid="monitor-speed-label">{speedDisplay.label}</span>
          </div>
        </div>

        {edgeCv?.masked_by_stage && (
          <div
            data-testid="edge-cv-masked-note"
            className="rounded-md bg-amber-950/40 border border-amber-500/40 px-2 py-1 text-[10px] text-amber-200 font-mono"
          >
            Edge CV masked during prep/swap (suppressing false positives while toolhead is not
            actively extruding).
          </div>
        )}

        {/* Active AMS Tray + XCAM Readout */}
        <div className="flex flex-wrap items-center justify-between gap-1.5 text-[11px] font-mono">
          <div className="inline-flex items-center gap-1.5 rounded-md bg-slate-950/75 border border-slate-800 px-2 py-1 text-slate-200">
            <span className="text-slate-400">AMS</span>
            {activeTray.colorHex && (
              <span
                className="w-2.5 h-2.5 rounded-full border border-white/30 inline-block"
                style={{ backgroundColor: activeTray.colorHex }}
              />
            )}
            <span data-testid="monitor-active-tray">{activeTray.label}</span>
          </div>
          {telemetry?.xcam_enabled != null && (
            <div className="inline-flex items-center gap-1 rounded-md bg-slate-950/75 border border-slate-800 px-2 py-1 text-[10px] text-slate-300">
              <span>NPU AI:</span>
              <span className={telemetry.xcam_enabled ? "text-emerald-300" : "text-slate-400"}>
                {telemetry.xcam_enabled ? "ON" : "OFF"}
              </span>
              {telemetry.xcam_halt_sensitivity && (
                <span className="text-slate-500">({telemetry.xcam_halt_sensitivity})</span>
              )}
            </div>
          )}
        </div>

        {/* Thermal & AMS Humidity Grid */}
        <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
          <div className="rounded-lg bg-slate-950/80 border border-slate-800 px-2 py-1.5">
            <div className="text-[10px] text-slate-500 flex items-center gap-1">
              <Thermometer className="w-3 h-3 text-orange-400" />
              Nozzle
            </div>
            <div className="text-slate-100">
              {telemetry ? `${Math.round(telemetry.nozzle_temp_c)}° / ${Math.round(telemetry.nozzle_target_c)}°C` : "—"}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/80 border border-slate-800 px-2 py-1.5">
            <div className="text-[10px] text-slate-500 flex items-center gap-1">
              <Thermometer className="w-3 h-3 text-sky-400" />
              Bed
            </div>
            <div className="text-slate-100">
              {telemetry ? `${Math.round(telemetry.bed_temp_c)}° / ${Math.round(telemetry.bed_target_c)}°C` : "—"}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/80 border border-slate-800 px-2 py-1.5">
            <div className="text-[10px] text-slate-500">Chamber</div>
            <div className="text-slate-100">
              {telemetry?.chamber_temp_c != null ? `${Math.round(telemetry.chamber_temp_c)} °C` : "—"}
            </div>
          </div>
          <div className="rounded-lg bg-slate-950/80 border border-slate-800 px-2 py-1.5">
            <div className="text-[10px] text-slate-500">AMS Humidity</div>
            <div className="text-slate-100">
              {telemetry?.ams_humidity_pct != null ? `${telemetry.ams_humidity_pct}%` : "—"}
            </div>
          </div>
        </div>

        {/* Inline SVG Temperature Sparkline */}
        {sparkline && (
          <div className="rounded-lg bg-slate-950/85 border border-slate-800 p-2 space-y-1">
            <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
              <span>Thermal History ({sparkline.minTempC}–{sparkline.maxTempC} °C)</span>
              <div className="flex items-center gap-2">
                <span className="text-orange-400">● Nozzle</span>
                <span className="text-sky-400">● Bed</span>
              </div>
            </div>
            <svg
              data-testid="temp-sparkline-svg"
              viewBox="0 0 280 56"
              className="w-full h-14 block"
              role="img"
              aria-label="Nozzle and bed temperature sparkline"
            >
              <path
                d={sparkline.nozzleTargetPath}
                fill="none"
                stroke="rgba(251, 146, 60, 0.35)"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
              <path
                d={sparkline.bedTargetPath}
                fill="none"
                stroke="rgba(56, 189, 248, 0.35)"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
              <path
                d={sparkline.nozzlePath}
                fill="none"
                stroke="#FB923C"
                strokeWidth={1.6}
                strokeLinejoin="round"
              />
              <path
                d={sparkline.bedPath}
                fill="none"
                stroke="#38BDF8"
                strokeWidth={1.6}
                strokeLinejoin="round"
              />
            </svg>
          </div>
        )}
      </section>

      {/* 2. Camera & Milestone Snapshot Filmstrip + Edge CV */}
      <section
        data-testid="monitor-camera-card"
        className="rounded-xl bg-slate-900/90 border border-slate-700/80 p-3 space-y-2.5"
      >
        <div className="flex items-center justify-between gap-1.5">
          <div className="flex items-center gap-1.5 font-semibold text-slate-100">
            <Camera className="w-4 h-4 text-sky-400" />
            <span>Bed Camera &amp; Milestones</span>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              data-testid="chamber-light-toggle-btn"
              disabled={busyAction === "led"}
              onClick={() => void runBusy("led", () => onSetChamberLight(!chamberLightOn))}
              title={chamberLightOn ? "Turn chamber LED OFF" : "Turn chamber LED ON"}
              className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] border cursor-pointer disabled:opacity-50 transition ${
                chamberLightOn
                  ? "bg-amber-500/20 border-amber-400/60 text-amber-200 hover:bg-amber-500/30"
                  : "bg-slate-800 border-slate-700 text-slate-300 hover:bg-slate-700"
              }`}
            >
              {chamberLightOn ? (
                <Lightbulb className="w-3 h-3 text-amber-300" />
              ) : (
                <LightbulbOff className="w-3 h-3 text-slate-400" />
              )}
              <span>LED {chamberLightOn ? "ON" : "OFF"}</span>
            </button>
            <button
              type="button"
              data-testid="monitor-refresh-photo-btn"
              disabled={busyAction === "snapshot"}
              onClick={() => void runBusy("snapshot", onCaptureBedSnapshot)}
              className="rounded px-2 py-0.5 text-[10px] bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 cursor-pointer disabled:opacity-50"
            >
              {busyAction === "snapshot" ? "Capturing…" : "Refresh Photo"}
            </button>
          </div>
        </div>

        {monitor?.camera_degraded && (
          <div className="rounded-lg bg-amber-950/50 border border-amber-500/50 px-2.5 py-1.5 text-[11px] text-amber-200 flex items-start gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-400 mt-0.5" />
            <span>
              Camera feed degraded (HMS 0C00_0100_0002_0008). Relying on thermal &amp; HMS
              monitoring until camera recovers.
            </span>
          </div>
        )}

        {/* Active Snapshot Preview */}
        <div className="space-y-1">
          {selectedMilestone && (
            <div className="flex items-center justify-between text-[10px] font-mono text-sky-300">
              <span>
                Viewing {selectedMilestone.milestone} · L{selectedMilestone.layer_num} (
                {selectedMilestone.progress_pct}%)
              </span>
              <button
                type="button"
                onClick={() => setSelectedMilestoneIdx(null)}
                className="underline hover:text-white cursor-pointer"
              >
                Back to Latest
              </button>
            </div>
          )}

          {displayedSnapshotUrl ? (
            <img
              data-testid="monitor-camera-preview"
              src={displayedSnapshotUrl}
              alt={
                selectedMilestone
                  ? `Milestone ${selectedMilestone.milestone} snapshot`
                  : "Latest Bambu Lab P2S bed camera snapshot"
              }
              className="w-full h-36 object-cover rounded-md border border-slate-700 bg-slate-950"
            />
          ) : (
            <div className="rounded-md bg-slate-950/80 border border-dashed border-slate-700 p-3 text-[11px] text-slate-400 text-center">
              No camera frame captured yet. Click <strong>Refresh Photo</strong> or wait for the
              first milestone snapshot (<code>L001</code>).
            </div>
          )}
        </div>

        {/* Canonical Milestone Progress Pills */}
        <div className="flex flex-wrap items-center gap-1 text-[9px] font-mono">
          {CANONICAL_MILESTONES.map((tag) => {
            const done = capturedMilestoneTags.has(tag);
            return (
              <span
                key={`canon-ms-${tag}`}
                className={`rounded px-1.5 py-0.5 border ${
                  done
                    ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                    : "bg-slate-950/70 border-slate-800 text-slate-500"
                }`}
              >
                {tag}
              </span>
            );
          })}
        </div>

        {/* Horizontal Clickable Milestone Filmstrip */}
        {milestones.length > 0 && (
          <div
            data-testid="milestone-filmstrip"
            className="flex items-stretch gap-1.5 overflow-x-auto pb-1"
          >
            {milestones.map((ms, idx) => {
              const thumbUrl = resolveSafeSnapshotUrl(
                ms.url,
                ms.captured_at,
                resolveAssetUrl
              );
              const isSelected = selectedMilestoneIdx === idx;
              return (
                <button
                  key={`ms-${ms.milestone}-${ms.captured_at}-${idx}`}
                  type="button"
                  data-testid={`milestone-thumb-${ms.milestone}-${idx}`}
                  onClick={() => setSelectedMilestoneIdx(isSelected ? null : idx)}
                  className={`shrink-0 w-20 rounded-md border p-1 text-left cursor-pointer transition ${
                    isSelected
                      ? "border-sky-400 bg-sky-500/15"
                      : "border-slate-800 bg-slate-950/80 hover:border-slate-600"
                  }`}
                >
                  {thumbUrl ? (
                    <img
                      src={thumbUrl}
                      alt={`${ms.milestone} layer ${ms.layer_num}`}
                      className="w-full h-10 object-cover rounded-xs mb-1"
                    />
                  ) : (
                    <div className="w-full h-10 rounded-xs mb-1 bg-slate-900 flex items-center justify-center text-[9px] font-mono text-slate-500">
                      {ms.milestone}
                    </div>
                  )}
                  <div className="flex items-center justify-between text-[9px] font-mono">
                    <span className="text-sky-300 font-semibold">{ms.milestone}</span>
                    <span className="text-slate-400">L{ms.layer_num}</span>
                  </div>
                </button>
              );
            })}
          </div>
        )}

        {/* Edge CV Readout */}
        <div
          data-testid="edge-cv-readout"
          className="rounded-lg bg-slate-950/80 border border-slate-800 p-2 space-y-1 text-[11px]"
        >
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1 font-medium text-slate-200">
              <Eye className="w-3.5 h-3.5 text-sky-400" />
              Edge CV
            </span>
            <span className="font-mono text-[10px] uppercase text-slate-400">
              {edgeCv?.available ? `Backend: ${edgeCv.backend}` : "Unconfigured"}
            </span>
          </div>

          {edgeCv?.available ? (
            <div className="space-y-1 font-mono text-[10px]">
              <div className="flex items-center justify-between text-slate-300">
                <span>
                  Raw:{" "}
                  {edgeCv.raw_score != null ? `${(edgeCv.raw_score * 100).toFixed(0)}%` : "—"}
                </span>
                <span>
                  EWMA:{" "}
                  <strong
                    className={
                      edgeCv.ewma_score != null && edgeCv.ewma_score >= edgeCv.verify_threshold
                        ? "text-red-300"
                        : edgeCv.ewma_score != null && edgeCv.ewma_score >= edgeCv.yellow_threshold
                          ? "text-amber-300"
                          : "text-emerald-300"
                    }
                  >
                    {edgeCv.ewma_score != null ? `${(edgeCv.ewma_score * 100).toFixed(0)}%` : "—"}
                  </strong>
                </span>
                <span>
                  Streak: {edgeCv.consecutive_defect_frames}/{edgeCv.required_consecutive_frames}
                </span>
              </div>
              {edgeCv.defect_class && (
                <div className="text-amber-300">Detected class: {edgeCv.defect_class}</div>
              )}
              {edgeCv.status_note && <div className="text-slate-400">{edgeCv.status_note}</div>}
            </div>
          ) : (
            <div className="text-[11px] text-slate-400 leading-snug">
              {edgeCv?.status_note ||
                "Edge CV not configured — Bambu P2S onboard NPU + thermal watchdog active."}
            </div>
          )}
        </div>
      </section>

      {/* 3. HMS & Watchdog Alerts Card */}
      <section
        data-testid="monitor-alerts-card"
        className="rounded-xl bg-slate-900/90 border border-slate-700/80 p-3 space-y-2"
      >
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 font-semibold text-slate-100">
            <ShieldAlert
              className={`w-4 h-4 ${hasAnyAlert ? "text-amber-400" : "text-emerald-400"}`}
            />
            <span>HMS &amp; Watchdog Alerts</span>
          </div>
          <span className="font-mono text-[10px] text-slate-400">
            {activeAlerts.length + hmsAlerts.length} active
          </span>
        </div>

        {!hasAnyAlert && (
          <div className="rounded-lg bg-emerald-950/30 border border-emerald-500/30 px-2.5 py-2 flex items-center gap-2 text-[11px] text-emerald-200">
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0 text-emerald-400" />
            <span>No active HMS faults, print errors, or Watchdog alerts.</span>
          </div>
        )}

        {/* Print Error Code */}
        {(printErrorCode || mcPrintErrorCode) && (
          <div
            data-testid="print-error-alert"
            className={`rounded-lg border p-2 text-[11px] ${
              printErrorCode?.toUpperCase() === "0300_400C"
                ? "bg-slate-950/80 border-slate-700 text-slate-200"
                : "bg-red-950/50 border-red-500/60 text-red-200"
            }`}
          >
            <div className="flex items-center justify-between font-mono text-[10px]">
              <span className="font-semibold">
                Print Error: {printErrorCode ?? mcPrintErrorCode}
              </span>
              {mcPrintErrorCode && printErrorCode && (
                <span className="text-slate-400">MC: {mcPrintErrorCode}</span>
              )}
            </div>
            <p className="mt-0.5 text-[11px] opacity-90">
              {printErrorCode?.toUpperCase() === "0300_400C"
                ? "Print was cancelled by the user (not a hardware defect)."
                : printErrorCode?.toUpperCase() === "0300_4015"
                  ? "Nozzle clumping detection / offset probe failed — inspect nozzle & rear bed pad."
                  : "Printer reported an active error code — inspect the P2S before resuming."}
            </p>
          </div>
        )}

        {/* Watchdog Active Alerts with Dismiss */}
        {activeAlerts.map((evt) => {
          const thumb = resolveSafeSnapshotUrl(
            evt.snapshot_rel_url,
            evt.created_at,
            resolveAssetUrl
          );
          return (
            <div
              key={evt.event_id}
              data-testid={`watchdog-alert-${evt.event_id}`}
              className="rounded-lg bg-slate-950/85 border border-slate-700 p-2.5 space-y-1.5"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                  <span
                    className={`rounded border px-1.5 py-0.5 text-[9px] font-mono uppercase ${severityPillClass(evt.severity)}`}
                  >
                    {evt.severity}
                  </span>
                  <span className="font-semibold text-slate-100 text-[11px]">{evt.title}</span>
                </div>
                <button
                  type="button"
                  data-testid={`dismiss-alert-${evt.event_id}`}
                  disabled={busyAction === `dismiss-${evt.event_id}`}
                  onClick={() =>
                    void runBusy(`dismiss-${evt.event_id}`, () =>
                      onAcknowledgeAlert(evt.event_id, true)
                    )
                  }
                  className="shrink-0 inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] bg-slate-800 hover:bg-slate-700 border border-slate-600 text-slate-200 cursor-pointer disabled:opacity-50"
                >
                  <X className="w-3 h-3" />
                  <span>Dismiss</span>
                </button>
              </div>
              <p className="text-[11px] text-slate-300 leading-snug">{evt.message}</p>
              <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono text-slate-400">
                {evt.hms_codes.map((code) => (
                  <span
                    key={`${evt.event_id}-${code}`}
                    className="rounded bg-slate-900 border border-slate-800 px-1 py-0.5"
                  >
                    HMS {code}
                  </span>
                ))}
                {evt.cv_ewma_score != null && (
                  <span>EWMA {(evt.cv_ewma_score * 100).toFixed(0)}%</span>
                )}
                {evt.auto_paused && (
                  <span className="text-red-300 font-semibold">Auto-Paused</span>
                )}
              </div>
              {thumb && (
                <img
                  src={thumb}
                  alt={`Verification frame for ${evt.title}`}
                  className="w-full h-24 object-cover rounded border border-slate-700"
                />
              )}
            </div>
          );
        })}

        {/* Live Telemetry HMS Alerts */}
        {hmsAlerts.map((hms, idx) => (
          <div
            key={`hms-${hms.code}-${idx}`}
            data-testid={`hms-alert-${hms.code}`}
            className="rounded-lg bg-slate-950/75 border border-slate-800 p-2 space-y-1"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-[10px] text-slate-200">{hms.code}</span>
              <span
                className={`rounded border px-1.5 py-0.5 text-[9px] font-mono uppercase ${severityPillClass(hms.severity)}`}
              >
                {hms.severity} · {hms.module}
              </span>
            </div>
            <p className="text-[11px] text-slate-300 leading-snug">{hms.message}</p>
          </div>
        ))}
      </section>

      {/* 4. 15 m² Home Office Air Quality & PETG-CF Cooldown Card */}
      <section
        data-testid="monitor-air-card"
        className={`rounded-xl border p-3 space-y-2 ${
          airCard.windowVentilationRequired || airCard.petgCooldownActive
            ? "bg-amber-950/35 border-amber-500/50"
            : "bg-slate-900/90 border-slate-700/80"
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 font-semibold text-slate-100">
            <Wind
              className={`w-4 h-4 ${
                airCard.windowVentilationRequired ? "text-amber-400" : "text-sky-400"
              }`}
            />
            <span>15 m² Office Air &amp; Cooldown</span>
          </div>
          <span className="font-mono text-[10px] rounded bg-slate-950 border border-slate-700 px-1.5 py-0.5 text-slate-200">
            {airCard.materialLabel} · {airCard.elapsedPrintLabel}
          </span>
        </div>

        {/* Amber Window Micro-Ventilation Alert */}
        {airCard.windowVentilationRequired && (
          <div
            data-testid="air-window-vent-alert"
            className="rounded-lg bg-amber-500/15 border border-amber-400/60 px-2.5 py-1.5 flex items-start gap-2 text-[11px] text-amber-100"
          >
            <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-400 mt-0.5" />
            <span>
              {airCard.isPetgCf
                ? "PETG-CF active: crack window for micro-ventilation + run HEPA H13 & carbon purifier on High. Never dry-sand PETG-CF indoors."
                : "PLA session reached ≥ 2 h in 15 m² office: crack window for micro-ventilation alongside HEPA H13 + carbon purifier."}
            </span>
          </div>
        )}

        {/* 20-Min Post-Print HEPA H13 + Carbon Countdown */}
        {airCard.postPrintPurifyActive && (
          <div
            data-testid="post-print-purify-countdown"
            className="rounded-lg bg-slate-950/80 border border-sky-500/40 p-2 space-y-1"
          >
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-sky-200">Post-Print HEPA H13 + Carbon</span>
              <span className="text-sky-300 font-semibold">
                {airCard.postPrintPurifyCountdown} left
              </span>
            </div>
            <div className="w-full h-1.5 rounded-full bg-slate-900 overflow-hidden">
              <div
                className="h-full bg-sky-400 transition-all duration-500"
                style={{ width: `${airCard.postPrintPurifyProgressPct}%` }}
              />
            </div>
          </div>
        )}

        {/* PETG-CF < 35 °C Bed Removal Gate */}
        {(airCard.petgCooldownActive || airCard.isPetgCf) && (
          <div
            data-testid="petg-cf-cooldown-gate"
            className={`rounded-lg border px-2.5 py-1.5 text-[11px] font-mono ${
              airCard.bedSafeToRemove
                ? "bg-emerald-950/35 border-emerald-500/40 text-emerald-200"
                : "bg-red-950/45 border-red-500/55 text-red-200"
            }`}
          >
            {airCard.bedCooldownText}
          </div>
        )}

        <p className="text-[11px] text-slate-300 leading-relaxed">{airCard.advisoryText}</p>
      </section>

      {/* 5. Interactive Skip Objects Plate Map (when >= 2 sliced objects) */}
      {monitor?.active && monitor.can_skip_objects && plateObjects.length >= 2 && (
        <SkipObjectsPlateMap
          key={telemetry?.active_job_name}
          plateObjects={plateObjects}
          telemetrySkippedIds={telemetry?.skipped_object_ids ?? []}
          monitorSkippedIds={monitor?.skipped_object_ids ?? []}
          labelObjectEnabled={labelObjectEnabled}
          printerState={telemetry?.state}
          printId={activePrintId}
          onSkipObjects={onSkipObjects}
        />
      )}

      {/* 6. Strictly Human-Only Print Controls Bar */}
      <section
        data-testid="print-controls-bar"
        className="rounded-xl bg-slate-900/95 border border-slate-700/90 p-3 space-y-2.5"
      >
        <div className="flex items-center justify-between">
          <span className="font-semibold text-slate-100 text-xs">
            Human-Only Print Controls
          </span>
          <span className="text-[10px] font-mono text-slate-400">
            {activePrintId ?? "No active job"}
          </span>
        </div>

        {/* Resume Section (Shown when PAUSED / can_resume) */}
        {controls.canResumeRaw && (
          <div className="rounded-lg bg-slate-950/80 border border-slate-700 p-2.5 space-y-2">
            {controls.blockingResumeHms.length > 0 && (
              <div
                data-testid="resume-hms-block-banner"
                className="rounded-md bg-red-950/60 border border-red-500/60 p-2 flex items-start gap-1.5 text-[11px] text-red-200"
              >
                <AlertOctagon className="w-3.5 h-3.5 shrink-0 text-red-400 mt-0.5" />
                <span>{controls.resumeBlockedReason}</span>
              </div>
            )}

            <label className="flex items-start gap-2 cursor-pointer text-[11px] text-slate-200">
              <input
                data-testid="confirm-resume-resolved-checkbox"
                type="checkbox"
                checked={resumeConfirmed}
                onChange={(e) => setResumeConfirmed(e.target.checked)}
                className="mt-0.5 accent-emerald-400"
              />
              <span className="leading-snug">
                I physically inspected the bed &amp; nozzle and confirmed the issue is resolved
              </span>
            </label>

            <button
              type="button"
              data-testid="monitor-resume-btn"
              disabled={!controls.canResumeSubmit || busyAction !== null}
              onClick={() =>
                void runBusy("resume", async () => {
                  const ok = await onResumePrint(true);
                  if (ok) setResumeConfirmed(false);
                })
              }
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:bg-slate-800 disabled:text-slate-500 disabled:border disabled:border-slate-700 py-2 text-xs font-semibold text-slate-950 cursor-pointer disabled:cursor-not-allowed transition"
            >
              <Play className="w-3.5 h-3.5" />
              <span>
                {busyAction === "resume" ? "Resuming Print…" : "Confirm Issue Resolved & Resume"}
              </span>
            </button>
          </div>
        )}

        {/* Pause & Stop Buttons */}
        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            data-testid="monitor-pause-btn"
            disabled={!controls.canPause || busyAction !== null}
            onClick={() =>
              void runBusy("pause", () => onPausePrint("Paused by user in 3D Studio"))
            }
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 disabled:bg-slate-800 disabled:text-slate-500 disabled:border disabled:border-slate-700 py-2 text-xs font-semibold text-slate-950 cursor-pointer disabled:cursor-not-allowed transition"
          >
            <Pause className="w-3.5 h-3.5" />
            <span>{busyAction === "pause" ? "Pausing…" : "Pause"}</span>
          </button>

          <button
            type="button"
            data-testid="monitor-stop-btn"
            disabled={!controls.canStop || busyAction !== null}
            onClick={() => setStopConfirmArmed(true)}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-red-600 hover:bg-red-500 disabled:bg-slate-800 disabled:text-slate-500 disabled:border disabled:border-slate-700 py-2 text-xs font-semibold text-white cursor-pointer disabled:cursor-not-allowed transition"
          >
            <Square className="w-3.5 h-3.5" />
            <span>Stop</span>
          </button>
        </div>

        {/* Two-Step Inline Double-Confirm Banner for Destructive Stop */}
        {stopConfirmArmed && controls.canStop && (
          <div
            data-testid="stop-confirm-banner"
            className="rounded-lg bg-red-950/75 border border-red-500/75 p-2.5 space-y-2 text-[11px]"
          >
            <div className="flex items-start gap-2 text-red-100">
              <AlertOctagon className="w-4 h-4 shrink-0 text-red-400 mt-0.5" />
              <div>
                <div className="font-semibold text-red-200">
                  Are you sure? Cancelling cannot be undone.
                </div>
                <p className="text-red-200/85 mt-0.5">
                  The P2S will immediately abort the print and finalize the P5 telemetry log.
                </p>
              </div>
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                data-testid="stop-abort-confirm-btn"
                disabled={busyAction !== null}
                onClick={() => setStopConfirmArmed(false)}
                className="rounded-md bg-slate-800 hover:bg-slate-700 border border-slate-600 py-1.5 text-[11px] font-medium text-slate-200 cursor-pointer"
              >
                Keep Printing
              </button>
              <button
                type="button"
                data-testid="confirm-stop-print-btn"
                disabled={busyAction !== null}
                onClick={() =>
                  void runBusy("stop", async () => {
                    const ok = await onStopPrint(true, "Cancelled by user in 3D Studio");
                    if (ok) setStopConfirmArmed(false);
                  })
                }
                className="rounded-md bg-red-500 hover:bg-red-400 py-1.5 text-[11px] font-semibold text-slate-950 cursor-pointer disabled:opacity-50"
              >
                {busyAction === "stop" ? "Stopping…" : "Confirm Stop Print"}
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
