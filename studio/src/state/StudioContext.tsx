import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  type ReactNode,
} from "react";
import type {
  CalibrationProfile,
  CameraFocusTarget,
  DecisionCard,
  FeedbackPin,
  HostCapabilitiesSummary,
  LoadedModelData,
  PrintChecklistAck,
  RenderPackView,
  StudioStatePayload,
  StudioViewAsset,
} from "../types/studio";
import type { StandaloneQueryConfig } from "../lib/mcpBridge";
import { resolveBuildVolumeMm } from "../lib/coords";
import {
  buildFilamentPresets,
  resolveFilamentPreset,
  type FilamentPresetSpec,
} from "../lib/materials";
import { computeMonitorSessionKey } from "../lib/printMonitor";
import { exportModelToUsdz } from "../lib/usdzExporter";
import {
  useStudioBridge,
  type StatusBannerState,
} from "./useStudioBridge";
import { selectView } from "./selection";
import { resolveActiveViewAsset, useModelAssets } from "./useModelAssets";
import {
  useViewportState,
  type ViewportAction,
  type ViewportState,
} from "./useViewportState";
import { evaluatePlateBounds, type PlateBoundsAssessment } from "./plateBounds";

export { evaluatePlateBounds, type PlateBoundsAssessment } from "./plateBounds";

export interface StartAmsDryingInput {
  temp_c: number;
  duration_h: number;
  human_pla_removed_confirmed: boolean;
  has_external_24v_adapter: boolean;
  rotate_tray: boolean;
  ams_id?: number;
}

export interface StudioContextValue {
  // Bridge & Project state
  queryConfig: StandaloneQueryConfig;
  renderPackMode: boolean;
  capabilities: HostCapabilitiesSummary;
  payload: StudioStatePayload | null;
  loadingState: boolean;
  autoPollingActive: boolean;
  statusBanner: StatusBannerState | null;
  localPins: FeedbackPin[];
  viewReady: boolean;
  refreshState: (projectId?: string | null, iteration?: string | null) => Promise<void>;
  resolveAssetUrl: (relUrl: string | null | undefined) => string | null;
  clearToast: () => void;
  unlockStandalone: () => Promise<boolean>;
  lockStandalone: () => Promise<void>;

  // Loaded 3D & G-code assets
  model: LoadedModelData | null;
  prevModel: LoadedModelData | null;
  modelLoading: boolean;
  modelError: string | null;
  prevModelError: string | null;
  gcodeBuffer: ArrayBuffer | null;
  gcodeLoading: boolean;
  gcodeError: string | null;
  hasPrevIteration: boolean;
  hasGcode: boolean;
  viewAssets: StudioViewAsset[];
  activeViewAsset: StudioViewAsset | null;
  filamentPresets: FilamentPresetSpec[];
  activeFilamentSpec: FilamentPresetSpec;
  outOfBounds: boolean;
  plateBounds: PlateBoundsAssessment;
  cutterWarning: boolean;

  // Viewport state & dispatcher
  viewport: ViewportState;
  dispatch: React.Dispatch<ViewportAction>;
  htmlPortalRef: React.RefObject<HTMLDivElement | null>;

  // Domain actions
  focusTarget: (focus: CameraFocusTarget) => void;
  focusPin: (pin: FeedbackPin) => void;
  resetCamera: () => void;
  applyRenderPackView: (view: RenderPackView) => void;
  exportUsdz: () => Promise<void>;
  saveDraftPin: (
    comment: string,
    severity: "note" | "change" | "blocker",
    sendToChat: boolean
  ) => Promise<boolean>;
  overrideDecision: (card: DecisionCard, reason: string) => Promise<void>;
  selectConcept: (conceptId: string) => Promise<void>;
  openInBambuStudio: () => Promise<void>;
  startPrint: (checklist: PrintChecklistAck) => Promise<void>;
  startAmsDrying: (params: StartAmsDryingInput) => Promise<void>;
  captureBedSnapshot: () => Promise<void>;
  pausePrint: (reason?: string) => Promise<boolean>;
  resumePrint: (humanIssueResolvedConfirmed: boolean) => Promise<boolean>;
  stopPrint: (confirmCancel: boolean, reason?: string) => Promise<boolean>;
  skipObjects: (objectIds: number[], humanSkipConfirmed: boolean) => Promise<boolean>;
  setChamberLight: (on: boolean) => Promise<boolean>;
  acknowledgeWatchdogAlert: (eventId: string, dismiss?: boolean) => Promise<boolean>;
}

const StudioContext = createContext<StudioContextValue | null>(null);

export function StudioProvider({ children }: { children: ReactNode }) {
  const htmlPortalRef = useRef<HTMLDivElement>(null);

  const setDarkRef = useRef<(dark: boolean) => void>(() => {});
  const syncMaterialRef = useRef<
    (materialId: string, calibration?: Partial<CalibrationProfile> | null) => void
  >(() => {});

  const bridgeState = useStudioBridge({
    onHostThemeChange: (theme) => setDarkRef.current(theme === "dark"),
    onPayloadMaterial: (materialId, calibration) =>
      syncMaterialRef.current(materialId, calibration),
  });

  const {
    bridge,
    queryConfig,
    renderPackMode,
    capabilities,
    payload: rawPayload,
    loadingState,
    autoPollingActive,
    statusBanner,
    showToast,
    clearToast,
    refreshCurrent: refreshState,
    refreshState: navigate,
    resolveAssetUrl,
    unlockStandalone,
    lockStandalone,
  } = bridgeState;

  const { viewport, dispatch, setDarkViewport, syncMaterialPreset } =
    useViewportState(queryConfig);
  setDarkRef.current = setDarkViewport;
  syncMaterialRef.current = syncMaterialPreset;

  const state = queryConfig.glbUrl ? null : rawPayload;
  const viewAssets = useMemo(() => renderPackMode ? [] : state?.artifacts.view_assets ?? [],
    [renderPackMode, state?.artifacts.view_assets]);
  const activeContextKey = JSON.stringify([state?.active_project_id, state?.active_iteration]);
  useEffect(() => {
    dispatch({ type: "SET_VIEW_ASSET", assetId: null });
  }, [activeContextKey, dispatch]);

  const activeViewAsset = resolveActiveViewAsset(viewAssets, viewport.activeViewAssetId);
  useEffect(() => {
    if (viewport.activeViewAssetId && viewport.activeViewAssetId !== activeViewAsset?.id) {
      dispatch({ type: "SET_VIEW_ASSET", assetId: null });
    }
  }, [viewport.activeViewAssetId, activeViewAsset?.id, dispatch]);
  const selected = useMemo(() => selectView(state, activeViewAsset), [state, activeViewAsset]);
  const handleModelSourceChange = useCallback(() => {
    dispatch({ type: "CLEAR_FACE_SELECTION" });
    dispatch({ type: "DISCARD_DRAFT_PIN" });
    dispatch({ type: "CLEAR_CALIPER" });
  }, [dispatch]);

  const handlePrimaryModelLoaded = useCallback((loaded: LoadedModelData) => {
    if (renderPackMode && (queryConfig.view === "section_x" || queryConfig.view === "section_y")) {
      const axis = queryConfig.view === "section_x" ? "x" : "y";
      const offsetMm = axis === "x" ? loaded.centerCadMm[0] : loaded.centerCadMm[1];
      dispatch({ type: "SET_SECTION", section: { axis, offsetMm, invert: false } });
    }
  }, [renderPackMode, queryConfig.view, dispatch]);

  const assets = useModelAssets({
    bridge,
    queryConfig,
    payload: selected?.payload ?? null,
    viewMode: viewport.viewMode,
    renderPackMode,
    selectedViewAsset: activeViewAsset,
    onModelSourceChange: handleModelSourceChange,
    onPrimaryModelLoaded: handlePrimaryModelLoaded,
  });

  const { model } = assets;
  const issue = assets.modelError || model?.bboxWarning || assets.gcodeError;
  const payload = useMemo(() => {
    const current = selected?.payload;
    if (!current || !issue) return current ?? null;
    return {
      ...current, staged_print: null, review: null, qa_slice: null, feedback_pins: [],
      artifacts: {
        ...current.artifacts, slice_verified: false, preflight_ready: false,
        material_cost_rub: null, readiness_note: issue,
      },
    };
  }, [selected, issue]);
  const revision = payload?.artifacts.view_revision;
  useEffect(() => {
    if (revision) clearToast();
  }, [revision, clearToast]);
  const localPins = payload?.feedback_pins ?? [];

  const monitorSessionKey = useMemo(
    () => (renderPackMode ? null : computeMonitorSessionKey(payload)),
    [renderPackMode, payload]
  );

  useEffect(() => {
    if (renderPackMode) return;
    dispatch({ type: "SYNC_PRINT_MONITOR_SESSION", sessionKey: monitorSessionKey });
  }, [renderPackMode, monitorSessionKey, dispatch]);

  const filamentPresets = useMemo(
    () => buildFilamentPresets(payload?.calibration),
    [payload?.calibration]
  );

  const activeFilamentSpec = useMemo(
    () => resolveFilamentPreset(viewport.filamentPreset, payload?.calibration),
    [viewport.filamentPreset, payload?.calibration]
  );

  const selection = !loadingState && model && !issue && !assets.gcodeLoading ? selected?.selection : null;
  const viewReady = !!selection;
  const currentDraft = useRef(viewport.draftPin);
  currentDraft.current = viewport.draftPin;

  const buildVol = resolveBuildVolumeMm(payload?.calibration);
  const plateBounds = useMemo(
    () => evaluatePlateBounds(model, buildVol, payload?.qa_geometry),
    [model, buildVol[0], buildVol[1], buildVol[2], payload?.qa_geometry]
  );
  const outOfBounds = plateBounds.outOfBounds;
  const cutterWarning = Boolean(payload?.qa_geometry?.intersects_cutter_zone);

  const focusTarget = useCallback(
    (focus: CameraFocusTarget) => {
      dispatch({ type: "FOCUS_TARGET", focus, model });
    },
    [dispatch, model]
  );

  const focusPin = useCallback(
    (pin: FeedbackPin) => {
      dispatch({ type: "FOCUS_PIN", pin });
    },
    [dispatch]
  );

  const resetCamera = useCallback(() => {
    dispatch({ type: "RESET_CAMERA", model });
  }, [dispatch, model]);

  const applyRenderPackView = useCallback(
    (view: RenderPackView) => {
      dispatch({
        type: "APPLY_RENDER_PACK_VIEW",
        view,
        centerCadMm: model?.centerCadMm ?? null,
      });
    },
    [dispatch, model?.centerCadMm]
  );

  const exportUsdz = useCallback(async () => {
    if (!model) return;
    dispatch({ type: "SET_EXPORTING_USDZ", exporting: true });
    try {
      const slug = payload?.state?.slug ?? "model";
      const iter = payload?.active_iteration ?? "v001";
      const res = await exportModelToUsdz(
        model,
        activeFilamentSpec.colorHex,
        `${slug}-${iter}.usdz`
      );
      showToast(
        "ok",
        `Exported AR Quick Look ${res.filename} (${(res.bytes / 1024).toFixed(1)} KiB)`
      );
    } catch (err) {
      showToast("error", err instanceof Error ? err.message : "USDZ export failed");
    } finally {
      dispatch({ type: "SET_EXPORTING_USDZ", exporting: false });
    }
  }, [
    model,
    payload?.state?.slug,
    payload?.active_iteration,
    activeFilamentSpec.colorHex,
    dispatch,
    showToast,
  ]);

  const saveDraftPin = useCallback(
    async (
      comment: string,
      severity: "note" | "change" | "blocker",
      sendToChat: boolean
    ) => {
      const draft = viewport.draftPin;
      if (!draft || !selection) {
        showToast("error", "Refresh and select a verified preview before saving a pin.");
        return false;
      }
      const { project_id: projectId, iteration, view_id, view_revision } = selection;
      const newPin: Omit<FeedbackPin, "pin_number"> = {
        view_id,
        view_revision,
        cad_mm: draft.cad_mm,
        normal_cad: draft.normal_cad,
        brep_face_index: draft.brep_face_index,
        comment,
        severity,
        camera_position_cad_mm: draft.camera_position_cad_mm,
        camera_target_cad_mm: draft.camera_target_cad_mm,
      };

      const result = await bridge.saveFeedbackPin({
        project_id: projectId,
        iteration,
        pin: newPin,
        screenshot_png_b64: draft.screenshot_png_b64,
        summary: comment,
      });

      if (result.pinNumber !== null) {
        if (currentDraft.current === draft) dispatch({ type: "DISCARD_DRAFT_PIN" });
        await refreshState();
        showToast("ok", result.message);

        const coordsStr = newPin.cad_mm.map((v) => v.toFixed(1)).join(", ");
        const faceStr =
          newPin.brep_face_index != null ? ` (B-Rep Face #${newPin.brep_face_index})` : "";
        const contextNote =
          `3D Studio Feedback Pin #${result.pinNumber} on ${projectId}/${iteration}/${view_id} ` +
          `[${newPin.severity.toUpperCase()}] at CAD [${coordsStr}] mm${faceStr}: ${newPin.comment}`;

        if (capabilities.canUpdateModelContext) {
          await bridge.updateModelContext(contextNote);
        }
        if (sendToChat && capabilities.canMessage) {
          const msgRes = await bridge.sendMessage(contextNote);
          showToast(msgRes.ok ? "ok" : "error", msgRes.message);
        }
        return true;
      }
      showToast("error", result.message);
      return false;
    },
    [
      viewport.draftPin,
      selection,
      bridge,
      refreshState,
      dispatch,
      capabilities.canMessage,
      capabilities.canUpdateModelContext,
      showToast,
    ]
  );

  const overrideDecision = useCallback(
    async (card: DecisionCard, reason: string) => {
      const msg = `Override Decision ${card.id} ("${card.title}"): ${reason}`;
      if (capabilities.canUpdateModelContext) {
        await bridge.updateModelContext(msg);
      }
      const res = await bridge.sendMessage(msg);
      showToast(res.ok ? "ok" : "error", res.message);
    },
    [bridge, capabilities.canUpdateModelContext, showToast]
  );

  const selectConcept = useCallback(
    async (conceptId: string) => {
      const projectId = payload?.active_project_id;
      if (!projectId) return;
      const res = await bridge.selectConcept(projectId, conceptId);
      showToast(res.ok ? "ok" : "error", res.message);
      if (res.ok) {
        await refreshState();
      }
    },
    [bridge, payload?.active_project_id, payload?.active_iteration, showToast, refreshState]
  );

  const openInBambuStudio = useCallback(async () => {
    if (!selection || !payload?.artifacts.model_3mf_url || !payload.bambu_studio_available) {
      showToast("error", "Select a plate with a matching 3MF and refresh Studio.");
      return;
    }
    const res = await bridge.openInBambuStudio(selection);
    showToast(res.ok ? "ok" : "error", res.message);
  }, [bridge, selection, payload, showToast]);

  const startPrint = useCallback(async (checklist: PrintChecklistAck) => {
    const ticket = payload?.staged_print;
    if (!selection || ticket?.status !== "staged") {
      showToast("error", "Refresh and stage this version before confirming.");
      return;
    }
    const res = await bridge.startPrint(selection, ticket.ticket_id, ticket.plate_sha256, checklist);
    showToast(res.ok ? "info" : "error", res.message);
    await refreshState();
  }, [bridge, selection, payload, showToast, refreshState]);

  const startAmsDrying = useCallback(async (params: StartAmsDryingInput) => {
    const ticket = payload?.staged_ams_dry;
    if (loadingState || ticket?.status !== "staged" ||
        ticket.project_id !== payload?.active_project_id) {
      showToast("error", "Stage drying for this project first.");
      return;
    }
    const res = await bridge.startAmsDrying({
      ...params, ticket_id: ticket.ticket_id, project_id: ticket.project_id,
    });
    showToast(res.ok ? "info" : "error", res.message);
    await refreshState();
  }, [bridge, payload, loadingState, showToast, refreshState]);

  const captureBedSnapshot = useCallback(async () => {
    const activePrintId =
      payload?.print_monitor?.print_id ?? payload?.staged_print?.ticket_id ?? null;
    const res = await bridge.captureBedSnapshot(
      payload?.active_project_id,
      activePrintId
    );
    showToast(res.ok ? "ok" : "error", res.message);
    if (res.ok && payload?.active_project_id) {
      await refreshState();
    }
  }, [
    bridge,
    payload?.active_project_id,
    payload?.active_iteration,
    payload?.print_monitor?.print_id,
    payload?.staged_print?.ticket_id,
    showToast,
    refreshState,
  ]);

  const pausePrint = useCallback(
    async (reason = "Paused by user in 3D Studio"): Promise<boolean> => {
      const res = await bridge.pausePrint(payload?.active_project_id, reason);
      showToast(res.ok ? "ok" : "error", res.message);
      if (res.ok && payload?.active_project_id) {
        await refreshState();
      }
      return res.ok;
    },
    [bridge, payload?.active_project_id, payload?.active_iteration, showToast, refreshState]
  );

  const resumePrint = useCallback(
    async (humanIssueResolvedConfirmed: boolean): Promise<boolean> => {
      const projectId = payload?.active_project_id;
      const printId = payload?.print_monitor?.print_id;
      if (!projectId || !printId) {
        showToast("error", "No active print job available to resume.");
        return false;
      }
      const res = await bridge.resumePrint(projectId, printId, humanIssueResolvedConfirmed);
      showToast(res.ok ? "ok" : "error", res.message);
      if (res.ok) {
        await refreshState();
      }
      return res.ok;
    },
    [
      bridge,
      payload?.active_project_id,
      payload?.active_iteration,
      payload?.print_monitor?.print_id,

      showToast,
      refreshState,
    ]
  );

  const stopPrint = useCallback(
    async (confirmCancel: boolean, reason = "Cancelled by user in 3D Studio"): Promise<boolean> => {
      const projectId = payload?.active_project_id;
      const printId = payload?.print_monitor?.print_id;
      if (!projectId || !printId) {
        showToast("error", "No active print job available to stop.");
        return false;
      }
      const res = await bridge.stopPrint(projectId, printId, confirmCancel, reason);
      showToast(res.ok ? "ok" : "error", res.message);
      if (res.ok) {
        await refreshState();
      }
      return res.ok;
    },
    [
      bridge,
      payload?.active_project_id,
      payload?.active_iteration,
      payload?.print_monitor?.print_id,

      showToast,
      refreshState,
    ]
  );

  const skipObjects = useCallback(
    async (objectIds: number[], humanSkipConfirmed: boolean): Promise<boolean> => {
      const projectId = payload?.active_project_id;
      const printId = payload?.print_monitor?.print_id;
      if (!projectId || !printId) {
        showToast("error", "No active print job available for Skip Objects.");
        return false;
      }
      const res = await bridge.skipObjects(projectId, printId, objectIds, humanSkipConfirmed);
      showToast(res.ok ? "ok" : "error", res.message);
      if (res.ok) {
        await refreshState();
      }
      return res.ok;
    },
    [
      bridge,
      payload?.active_project_id,
      payload?.active_iteration,
      payload?.print_monitor?.print_id,

      showToast,
      refreshState,
    ]
  );

  const setChamberLight = useCallback(
    async (on: boolean): Promise<boolean> => {
      const res = await bridge.setChamberLight(on, payload?.active_project_id);
      showToast(res.ok ? "ok" : "error", res.message);
      if (res.ok && payload?.active_project_id) {
        await refreshState();
      }
      return res.ok;
    },
    [bridge, payload?.active_project_id, payload?.active_iteration, showToast, refreshState]
  );

  const acknowledgeWatchdogAlert = useCallback(
    async (eventId: string, dismiss = true): Promise<boolean> => {
      const projectId = payload?.active_project_id;
      const printId = payload?.print_monitor?.print_id;
      if (!projectId || !printId) {
        showToast("error", "No active print monitor available to dismiss alerts.");
        return false;
      }
      const res = await bridge.acknowledgeWatchdogAlert(projectId, printId, eventId, dismiss);
      showToast(res.ok ? "ok" : "error", res.message);
      if (res.ok) {
        await refreshState();
      }
      return res.ok;
    },
    [
      bridge,
      payload?.active_project_id,
      payload?.active_iteration,
      payload?.print_monitor?.print_id,

      showToast,
      refreshState,
    ]
  );

  const value = useMemo<StudioContextValue>(
    () => ({
      queryConfig,
      renderPackMode,
      capabilities,
      payload,
      loadingState,
      autoPollingActive,
      statusBanner,
      localPins,
      viewReady,
      refreshState: navigate,
      resolveAssetUrl,
      clearToast,
      unlockStandalone,
      lockStandalone,
      ...assets,
      viewAssets,
      activeViewAsset,
      filamentPresets,
      activeFilamentSpec,
      outOfBounds,
      plateBounds,
      cutterWarning,
      viewport,
      dispatch,
      htmlPortalRef,
      focusTarget,
      focusPin,
      resetCamera,
      applyRenderPackView,
      exportUsdz,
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
    }),
    [
      queryConfig,
      renderPackMode,
      capabilities,
      payload,
      loadingState,
      autoPollingActive,
      statusBanner,
      localPins,
      viewReady,
      navigate,
      resolveAssetUrl,
      clearToast,
      unlockStandalone,
      lockStandalone,
      assets,
      viewAssets,
      activeViewAsset,
      filamentPresets,
      activeFilamentSpec,
      outOfBounds,
      plateBounds,
      cutterWarning,
      viewport,
      dispatch,
      focusTarget,
      focusPin,
      resetCamera,
      applyRenderPackView,
      exportUsdz,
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
    ]
  );

  return <StudioContext.Provider value={value}>{children}</StudioContext.Provider>;
}

export function useStudio(): StudioContextValue {
  const ctx = useContext(StudioContext);
  if (!ctx) {
    throw new Error("useStudio() must be used inside <StudioProvider>");
  }
  return ctx;
}
