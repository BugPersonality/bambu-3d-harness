import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  CalibrationProfile,
  FeedbackPin,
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
  localPins: FeedbackPin[];
  showToast: (kind: "info" | "ok" | "error", text: string) => void;
  clearToast: () => void;
  appendLocalPin: (pin: FeedbackPin) => void;
  refreshState: (projectId?: string | null, iteration?: string | null) => Promise<void>;
  resolveAssetUrl: (relUrl: string | null | undefined) => string | null;
  unlockStandalone: () => Promise<boolean>;
  lockStandalone: () => Promise<void>;
}

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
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
  const [localPins, setLocalPins] = useState<FeedbackPin[]>([]);

  const receivedToolResultRef = useRef(false);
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

  const appendLocalPin = useCallback((pin: FeedbackPin) => {
    setLocalPins((prev) => [...prev, pin]);
  }, []);

  const applyPayload = useCallback(
    (next: StudioStatePayload) => {
      setPayload(next);
      setLocalPins(Array.isArray(next.feedback_pins) ? next.feedback_pins : []);
      const activeIterMat =
        next.state?.iterations?.find((it) => it.version === next.active_iteration)?.material ??
        null;
      const resolvedMaterial =
        queryConfig.material || next.qa_geometry?.material || activeIterMat;
      if (resolvedMaterial) {
        onPayloadMaterialRef.current?.(resolvedMaterial, next.calibration);
      }
    },
    [queryConfig.material]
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
        if (!controller.signal.aborted && next) {
          applyPayload(next);
        }
      } catch (err) {
        if (!controller.signal.aborted && !isAbortError(err)) {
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

  const pollProjectId = payload?.active_project_id ?? queryConfig.project;
  const pollIteration = payload?.active_iteration ?? queryConfig.iteration;
  const autoPollingActive = !renderPackMode && shouldAutoPollMonitor(payload);

  // Visibility-aware 5 s live polling while print or post-print purification is active.
  // Never reloads the 3D GLB (useModelAssets keys strictly on primitive artifact URLs).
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
        if (!disposed && !controller.signal.aborted && next) {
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

  // StrictMode-safe Antigravity MCP App bridge initialization with full teardown on unmount
  useEffect(() => {
    let active = true;
    let fallbackTimer: number | undefined;
    receivedToolResultRef.current = false;

    void (async () => {
      const caps = await bridge.initialize({
        onStatePayload: (next) => {
          if (!active) return;
          receivedToolResultRef.current = true;
          applyPayload(next);
        },
        onToolInput: () => {
          if (!active) return;
          setLoadingState(true);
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

      // In standalone/render-pack mode, or if host did not push initial result within 250ms,
      // fetch state via app_get_studio_state or GET /api/studio-state.
      if (caps.standalone) {
        if (!queryConfig.glbUrl || queryConfig.assetBase) {
          await refreshState(queryConfig.project, queryConfig.iteration);
        }
      } else {
        fallbackTimer = window.setTimeout(() => {
          if (active && !receivedToolResultRef.current) {
            void refreshState(queryConfig.project, queryConfig.iteration);
          }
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
  }, [bridge, applyPayload, refreshState, queryConfig, showToast]);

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
    localPins,
    showToast,
    clearToast,
    appendLocalPin,
    refreshState,
    resolveAssetUrl,
    unlockStandalone,
    lockStandalone,
  };
}
