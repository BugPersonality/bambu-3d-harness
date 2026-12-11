import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  CalibrationProfile,
  HostCapabilitiesSummary,
  StudioStatePayload,
} from "../types/studio";
import { StudioMcpBridge, type StandaloneQueryConfig } from "../lib/mcpBridge";
import { MONITOR_POLL_INTERVAL_MS, shouldAutoPollMonitor } from "../lib/printMonitor";

export interface StatusBannerState {
  kind: "info" | "ok" | "error";
  text: string;
}

export interface UseStudioBridgeOptions {
  onHostThemeChange?: (theme: "dark" | "light") => void;
  onPayloadMaterial?: (
    materialId: string,
    calibration?: Partial<CalibrationProfile> | null
  ) => void;
}

export interface UseStudioBridgeResult {
  bridge: StudioMcpBridge;
  queryConfig: StandaloneQueryConfig;
  renderPackMode: boolean;
  capabilities: HostCapabilitiesSummary;
  payload: StudioStatePayload | null;
  loadingState: boolean;
  autoPollingActive: boolean;
  statusBanner: StatusBannerState | null;
  showToast: (kind: "info" | "ok" | "error", text: string) => void;
  clearToast: () => void;
  refreshCurrent: () => Promise<void>;
  refreshState: (projectId?: string | null, iteration?: string | null) => Promise<void>;
  resolveAssetUrl: (relUrl: string | null | undefined) => string | null;
  unlockStandalone: () => Promise<boolean>;
  lockStandalone: () => Promise<void>;
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

// The timeout is a provisional selection. Only user navigation takes priority over MCP.
export function createStudioStartup(
  config: StandaloneQueryConfig,
  refresh: UseStudioBridgeResult["refreshState"],
  accept: (payload: StudioStatePayload) => void,
) {
  let project = config.project;
  let iteration = config.iteration;
  let fallbackStarted = false;
  let receivedResult = false;
  let navigated = false;
  // The renderer may already hold the project lock. A direct GLB needs no state lookup.
  const directPreview = config.glbUrl && (config.mode === "render-pack" || !config.assetBase);
  return {
    fallback() {
      fallbackStarted = true;
      if (navigated || receivedResult || directPreview) return;
      return refresh(project, iteration);
    },
    onToolInput(args: Record<string, unknown>) {
      if (navigated || directPreview) return;
      const nextProject = typeof args.project_id === "string" ? args.project_id : project;
      const nextIteration = typeof args.iteration === "string" ? args.iteration
        : nextProject === project ? iteration : null;
      if (project === nextProject && iteration === nextIteration) return;
      project = nextProject;
      iteration = nextIteration;
      receivedResult = false;
      if (fallbackStarted) return refresh(project, iteration);
    },
    onStatePayload(next: StudioStatePayload) {
      if (navigated || receivedResult ||
          (project && next.active_project_id !== project) ||
          (iteration && next.active_iteration !== iteration)) return;
      receivedResult = true;
      accept(next);
    },
    navigate(projectId?: string | null, version?: string | null) {
      navigated = true;
      return refresh(projectId, version);
    },
  };
}

export function useStudioBridge(options: UseStudioBridgeOptions = {}): UseStudioBridgeResult {
  const bridgeRef = useRef<StudioMcpBridge | null>(null);
  if (!bridgeRef.current) {
    bridgeRef.current = new StudioMcpBridge();
  }
  const bridge = bridgeRef.current;
  const queryConfig = useMemo(() => bridge.getQueryConfig(), [bridge]);
  const renderPackMode = queryConfig.mode === "render-pack";

  const onHostThemeChangeRef = useRef(options.onHostThemeChange);
  const onPayloadMaterialRef = useRef(options.onPayloadMaterial);
  onHostThemeChangeRef.current = options.onHostThemeChange;
  onPayloadMaterialRef.current = options.onPayloadMaterial;

  const [capabilities, setCapabilities] = useState<HostCapabilitiesSummary>(() =>
    bridge.getCapabilities()
  );
  const [payload, setPayload] = useState<StudioStatePayload | null>(null);
  const [loadingState, setLoadingState] = useState(false);
  const [statusBanner, setStatusBanner] = useState<StatusBannerState | null>(null);
  const current = useRef<StudioStatePayload | null>(null);

  const refreshAbortRef = useRef<AbortController | null>(null);
  const pollAbortRef = useRef<AbortController | null>(null);
  const pollInFlightRef = useRef(false);
  const manualRefreshInFlightRef = useRef(false);

  const showToast = useCallback((kind: "info" | "ok" | "error", text: string) => {
    setStatusBanner({ kind, text });
  }, []);

  const clearToast = useCallback(() => {
    setStatusBanner(null);
  }, []);

  const applyPayload = useCallback(
    (next: StudioStatePayload) => {
      bridge.acceptAssetBase(next);
      setPayload(next);
      current.current = next;
      setLoadingState(false);
      const activeIterMat =
        next.state?.iterations?.find((it) => it.version === next.active_iteration)?.material ??
        null;
      const resolvedMaterial =
        queryConfig.material || next.qa_geometry?.material || activeIterMat;
      if (resolvedMaterial) {
        onPayloadMaterialRef.current?.(resolvedMaterial, next.calibration);
      }
    },
    [bridge, queryConfig.material]
  );

  const refreshState = useCallback(
    async (projectId?: string | null, iteration?: string | null) => {
      pollAbortRef.current?.abort();
      refreshAbortRef.current?.abort();
      const controller = new AbortController();
      refreshAbortRef.current = controller;
      manualRefreshInFlightRef.current = true;

      setLoadingState(true);
      try {
        const next = await bridge.fetchStudioState(projectId, iteration, controller.signal);
        if (controller.signal.aborted) return;
        if (!next || (projectId && next.active_project_id !== projectId) ||
            (iteration && next.active_iteration !== iteration)) {
          throw new Error("Requested version unavailable. Refresh or select another version.");
        }
        applyPayload(next);
      } catch (err) {
        if (!controller.signal.aborted && !isAbortError(err)) {
          // Invalidate stale files and actions after a failed manual refresh.
          current.current = null;
          setPayload(null);
          showToast(
            "error",
            err instanceof Error ? err.message : "Failed to load studio state"
          );
        }
      } finally {
        if (refreshAbortRef.current === controller) {
          manualRefreshInFlightRef.current = false;
          setLoadingState(false);
        }
      }
    },
    [bridge, applyPayload, showToast]
  );

  // A slow action must never navigate back to the version that submitted it.
  const refreshCurrent = useCallback(async () => {
    if (manualRefreshInFlightRef.current || !current.current) return;
    await refreshState(current.current.active_project_id, current.current.active_iteration);
  }, [refreshState]);

  const pollProjectId = payload?.active_project_id ?? queryConfig.project;
  const pollIteration = payload?.active_iteration ?? queryConfig.iteration;
  const autoPollingActive = !renderPackMode && shouldAutoPollMonitor(payload);

  // Visibility-aware 5 s live polling while print or post-print purification is active.
  // useModelAssets only reloads when the source or revision changes.
  useEffect(() => {
    if (!autoPollingActive) {
      pollAbortRef.current?.abort();
      pollAbortRef.current = null;
      pollInFlightRef.current = false;
      return;
    }

    let disposed = false;

    const runSilentPoll = async () => {
      if (disposed || manualRefreshInFlightRef.current || pollInFlightRef.current) {
        return;
      }
      if (typeof document !== "undefined" && document.hidden) {
        return;
      }
      pollAbortRef.current?.abort();
      const controller = new AbortController();
      pollAbortRef.current = controller;
      pollInFlightRef.current = true;

      try {
        const next = await bridge.fetchStudioState(
          pollProjectId,
          pollIteration,
          controller.signal
        );
        if (!disposed && !controller.signal.aborted && next &&
            next.active_project_id === pollProjectId && next.active_iteration === pollIteration) {
          applyPayload(next);
        }
      } catch {
        // Silent background poll: avoid spamming toasts on transient hiccups
      } finally {
        if (pollAbortRef.current === controller) {
          pollInFlightRef.current = false;
        }
      }
    };

    const intervalId = window.setInterval(() => {
      void runSilentPoll();
    }, MONITOR_POLL_INTERVAL_MS);

    const onVisibilityChange = () => {
      if (typeof document !== "undefined" && !document.hidden) {
        void runSilentPoll();
      }
    };

    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisibilityChange);
    }

    return () => {
      disposed = true;
      window.clearInterval(intervalId);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibilityChange);
      }
      pollAbortRef.current?.abort();
      pollAbortRef.current = null;
      pollInFlightRef.current = false;
    };
  }, [autoPollingActive, pollProjectId, pollIteration, bridge, applyPayload]);

  const startup = useMemo(() => createStudioStartup(queryConfig, refreshState, (next) => {
    pollAbortRef.current?.abort();
    refreshAbortRef.current?.abort();
    manualRefreshInFlightRef.current = false;
    applyPayload(next);
  }), [queryConfig, refreshState, applyPayload]);

  const navigate = useCallback((projectId?: string | null, iteration?: string | null) => {
    const same = current.current && current.current.active_project_id === projectId &&
      current.current.active_iteration === iteration;
    return same ? refreshState(projectId, iteration) : startup.navigate(projectId, iteration);
  }, [refreshState, startup]);

  // StrictMode-safe Antigravity MCP App bridge initialization with full teardown on unmount
  useEffect(() => {
    let active = true;
    let fallbackTimer: number | undefined;

    void (async () => {
      const caps = await bridge.initialize({
        onStatePayload: (next) => {
          if (active) startup.onStatePayload(next);
        },
        onToolInput: (args) => {
          if (active) void startup.onToolInput(args);
        },
        onHostThemeChange: (theme) => {
          if (!active) return;
          onHostThemeChangeRef.current?.(theme);
        },
        onStatusMessage: (msg) => {
          if (!active) return;
          showToast("info", msg);
        },
        onCapabilitiesChange: (nextCaps) => {
          if (!active) return;
          setCapabilities(nextCaps);
        },
      });
      if (!active) return;
      setCapabilities(caps);

      if (caps.standalone) {
        await startup.fallback();
      } else {
        fallbackTimer = window.setTimeout(() => {
          if (active) void startup.fallback();
        }, 250);
      }
    })();

    return () => {
      active = false;
      if (fallbackTimer !== undefined) {
        window.clearTimeout(fallbackTimer);
      }
      pollAbortRef.current?.abort();
      refreshAbortRef.current?.abort();
      void bridge.dispose();
    };
  }, [bridge, startup, showToast]);

  const resolveAssetUrl = useCallback(
    (relUrl: string | null | undefined) =>
      bridge.resolveAssetUrl(relUrl, payload?.asset_base_url),
    [bridge, payload?.asset_base_url]
  );

  const unlockStandalone = useCallback(async (): Promise<boolean> => {
    const res = await bridge.unlockStandalone();
    showToast(res.ok ? "ok" : "error", res.message);
    return res.ok;
  }, [bridge, showToast]);

  const lockStandalone = useCallback(async (): Promise<void> => {
    const res = await bridge.lockStandalone();
    showToast("info", res.message);
  }, [bridge, showToast]);

  return {
    bridge,
    queryConfig,
    renderPackMode,
    capabilities,
    payload,
    loadingState,
    autoPollingActive,
    statusBanner,
    showToast,
    clearToast,
    refreshCurrent,
    refreshState: navigate,
    resolveAssetUrl,
    unlockStandalone,
    lockStandalone,
  };
}
