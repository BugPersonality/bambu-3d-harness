import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  Compass,
  MapPin,
  ShieldCheck,
} from "lucide-react";
import { useStudio } from "../state/StudioContext";
import { getMonitorTabIndicator, type MonitorDotColor } from "../lib/printMonitor";
import { DecisionsTab } from "./panels/DecisionsTab";
import { QaReviewTab } from "./panels/QaReviewTab";
import { PinsTab } from "./panels/PinsTab";
import { PreFlightTab } from "./panels/PreFlightTab";
import { LivePrintMonitorTab } from "./panels/LivePrintMonitorTab";

function dotBgClass(color: MonitorDotColor): string {
  switch (color) {
    case "emerald":
      return "bg-emerald-400";
    case "amber":
      return "bg-amber-400";
    case "red":
      return "bg-red-500";
    default:
      return "bg-slate-500";
  }
}

export function InspectorDrawer() {
  const {
    payload,
    autoPollingActive,
    capabilities,
    localPins,
    nextPinNumber,
    statusBanner,
    viewport,
    dispatch,
    resolveAssetUrl,
    clearToast,
    focusTarget,
    focusPin,
    saveDraftPin,
    overrideDecision,
    selectConcept,
    openInBambuStudio,
    startPrint,
    startAmsDrying,
    captureBedSnapshot,
    pausePrint,
    resumePrint,
    stopPrint,
    skipObjects,
    setChamberLight,
    acknowledgeWatchdogAlert,
  } = useStudio();

  const { inspectorOpen, inspectorTab, draftPin } = viewport;

  if (!inspectorOpen) return null;

  const monitorIndicator = getMonitorTabIndicator(payload);

  const tabs = [
    {
      id: "decisions",
      label: "Decisions",
      count: payload?.decisions?.length ?? 0,
      icon: Compass,
    },
    {
      id: "qa",
      label: "QA",
      count: null,
      icon: ClipboardCheck,
    },
    {
      id: "pins",
      label: "Pins",
      count: localPins.length,
      icon: MapPin,
    },
    {
      id: "preflight",
      label: "Pre-Flight",
      count: null,
      icon: ShieldCheck,
    },
    {
      id: "monitor",
      label: "Monitor",
      count: null,
      icon: Activity,
    },
  ] as const;

  return (
    <aside className="w-[360px] lg:w-[400px] shrink-0 border-l border-slate-800/90 bg-[#0D1017] flex flex-col min-h-0">
      {/* Inspector Tabs */}
      <div className="shrink-0 grid grid-cols-5 border-b border-slate-800/90 text-[10.5px] font-medium">
        {tabs.map((tab) => {
          const Icon = tab.icon;
          const active = inspectorTab === tab.id;
          const showMonitorDot = tab.id === "monitor" && monitorIndicator.showDot;
          return (
            <button
              key={tab.id}
              type="button"
              data-testid={`tab-${tab.id}`}
              onClick={() => dispatch({ type: "SET_INSPECTOR_TAB", tab: tab.id })}
              className={`flex items-center justify-center gap-1 px-1 py-2.5 border-b-2 whitespace-nowrap cursor-pointer transition ${
                active
                  ? "border-sky-400 text-sky-300 bg-sky-500/5"
                  : "border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-900/60"
              }`}
            >
              <Icon className="w-3.5 h-3.5 shrink-0" />
              <span>{tab.label}</span>
              {tab.count != null && tab.count > 0 && (
                <span className="rounded-full bg-slate-800 px-1 text-[9.5px] font-mono text-slate-300">
                  {tab.count}
                </span>
              )}
              {showMonitorDot && (
                <span
                  data-testid="monitor-tab-dot"
                  data-status-color={monitorIndicator.dotColor}
                  className={`w-2 h-2 rounded-full shrink-0 ${dotBgClass(monitorIndicator.dotColor)} ${
                    monitorIndicator.pulse ? "animate-pulse" : ""
                  }`}
                />
              )}
            </button>
          );
        })}
      </div>

      {/* Scrollable Tab Body */}
      <div className="flex-1 min-h-0 overflow-y-auto">
        {inspectorTab === "decisions" && (
          <DecisionsTab
            decisions={payload?.decisions ?? []}
            capabilities={capabilities}
            onFocusTarget={focusTarget}
            onOverrideDecision={overrideDecision}
          />
        )}

        {inspectorTab === "qa" && (
          <QaReviewTab
            payload={payload}
            qaGeometry={payload?.qa_geometry ?? null}
            qaSlice={payload?.qa_slice ?? null}
            review={payload?.review ?? null}
            resolveAssetUrl={resolveAssetUrl}
            onFocusTarget={focusTarget}
            onSelectConcept={selectConcept}
          />
        )}

        {inspectorTab === "pins" && (
          <PinsTab
            pins={localPins}
            draftPin={draftPin}
            nextPinNumber={nextPinNumber}
            capabilities={capabilities}
            onDiscardDraft={() => dispatch({ type: "DISCARD_DRAFT_PIN" })}
            onSaveDraft={saveDraftPin}
            onFocusPin={focusPin}
          />
        )}

        {inspectorTab === "preflight" && (
          <PreFlightTab
            payload={payload}
            resolveAssetUrl={resolveAssetUrl}
            onOpenBambuStudio={openInBambuStudio}
            onStartPrint={startPrint}
            onStartAmsDrying={startAmsDrying}
            onCaptureBedSnapshot={captureBedSnapshot}
          />
        )}

        {inspectorTab === "monitor" && (
          <LivePrintMonitorTab
            payload={payload}
            autoPollingActive={autoPollingActive}
            resolveAssetUrl={resolveAssetUrl}
            onCaptureBedSnapshot={captureBedSnapshot}
            onPausePrint={pausePrint}
            onResumePrint={resumePrint}
            onStopPrint={stopPrint}
            onSkipObjects={skipObjects}
            onSetChamberLight={setChamberLight}
            onAcknowledgeAlert={acknowledgeWatchdogAlert}
          />
        )}
      </div>

      {/* Bottom Status / Toast Strip */}
      {statusBanner && (
        <div
          className={`shrink-0 border-t px-3 py-2 text-[11px] flex items-center justify-between gap-2 ${
            statusBanner.kind === "error"
              ? "bg-red-950/70 border-red-500/40 text-red-200"
              : statusBanner.kind === "ok"
                ? "bg-emerald-950/70 border-emerald-500/40 text-emerald-200"
                : "bg-slate-900 border-slate-800 text-slate-300"
          }`}
        >
          <div className="flex items-center gap-1.5 min-w-0">
            {statusBanner.kind === "ok" ? (
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0 text-emerald-400" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-400" />
            )}
            <span className="truncate">{statusBanner.text}</span>
          </div>
          <button
            type="button"
            onClick={clearToast}
            className="text-slate-400 hover:text-white text-[10px] cursor-pointer"
          >
            ✕
          </button>
        </div>
      )}
    </aside>
  );
}
