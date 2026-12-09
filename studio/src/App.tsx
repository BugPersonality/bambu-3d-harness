import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  Compass,
  MapPin,
  PanelRightClose,
  PanelRightOpen,
  ShieldCheck,
} from "lucide-react";
import type {
  BRepFaceMeta,
  CaliperState,
  CameraCommand,
  CameraFocusTarget,
  DecisionCard,
  DraftPinState,
  FeedbackPin,
  FilamentPresetId,
  HostCapabilitiesSummary,
  InspectorTab,
  LoadedModelData,
  RenderPackView,
  ScalePropId,
  SectionState,
  StudioStatePayload,
  StudioViewMode,
  Vec3,
} from "./types/studio";
import { cadToThreeMm } from "./lib/coords";
import { FILAMENT_PRESETS, presetFromMaterialId } from "./lib/materials";
import { StudioMcpBridge } from "./lib/mcpBridge";
import { exportModelToUsdz, loadModelFromBuffer } from "./lib/modelLoader";
import { StudioViewport } from "./components/viewport/StudioViewport";
import { DiffViewport } from "./components/viewport/DiffViewport";
import { GcodeScrubber } from "./components/viewport/GcodeScrubber";
import { TopHeader } from "./components/panels/TopHeader";
import { ViewportToolbar } from "./components/panels/ViewportToolbar";
import { DecisionsTab } from "./components/panels/DecisionsTab";
import { QaReviewTab } from "./components/panels/QaReviewTab";
import { PinsTab } from "./components/panels/PinsTab";
import { PreFlightTab } from "./components/panels/PreFlightTab";

function disposeLoadedModel(m: LoadedModelData | null): void {
  if (!m) return;
  try {
    m.geometry.disposeBoundsTree?.();
    m.geometry.dispose();
    m.geometries?.forEach((part) => {
      part.geometry.disposeBoundsTree?.();
      part.geometry.dispose();
    });
  } catch {
    // ignore disposal errors
  }
}

export default function App() {
  const bridgeRef = useRef<StudioMcpBridge | null>(null);
  if (!bridgeRef.current) {
    bridgeRef.current = new StudioMcpBridge();
  }
  const bridge = bridgeRef.current;
  const queryConfig = useMemo(() => bridge.getQueryConfig(), [bridge]);
  const renderPackMode = queryConfig.mode === "render-pack";

  const [capabilities, setCapabilities] = useState<HostCapabilitiesSummary>(() =>
    bridge.getCapabilities()
  );
  const [payload, setPayload] = useState<StudioStatePayload | null>(null);
  const [loadingState, setLoadingState] = useState(false);
  const [statusBanner, setStatusBanner] = useState<{
    kind: "info" | "ok" | "error";
    text: string;
  } | null>(null);

  // Loaded 3D assets
  const [model, setModel] = useState<LoadedModelData | null>(null);
  const [prevModel, setPrevModel] = useState<LoadedModelData | null>(null);
  const modelRef = useRef<LoadedModelData | null>(null);
  const prevModelRef = useRef<LoadedModelData | null>(null);
  modelRef.current = model;
  prevModelRef.current = prevModel;
  const [modelLoading, setModelLoading] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);

  // Dispose GPU geometries & BVH trees on App unmount
  useEffect(() => {
    return () => {
      disposeLoadedModel(modelRef.current);
      disposeLoadedModel(prevModelRef.current);
      modelRef.current = null;
      prevModelRef.current = null;
    };
  }, []);

  const [gcodeBuffer, setGcodeBuffer] = useState<ArrayBuffer | null>(null);
  const [gcodeLoading, setGcodeLoading] = useState(false);
  const [gcodeError, setGcodeError] = useState<string | null>(null);

  // Viewport & inspection state
  const [darkViewport, setDarkViewport] = useState(true);
  const [viewMode, setViewMode] = useState<StudioViewMode>("inspect");
  const [showPlate, setShowPlate] = useState(!renderPackMode);
  const [scaleProp, setScaleProp] = useState<ScalePropId>("none");
  const [showOverhang, setShowOverhang] = useState(
    renderPackMode && queryConfig.view === "overhang"
  );
  const [showEdges, setShowEdges] = useState(true);
  const [filamentPreset, setFilamentPreset] = useState<FilamentPresetId>(() =>
    presetFromMaterialId(queryConfig.material)
  );
  const [overrideSpoolColor, setOverrideSpoolColor] = useState(false);
  const htmlPortalRef = useRef<HTMLDivElement>(null);
  const [section, setSection] = useState<SectionState>({
    axis:
      renderPackMode && queryConfig.view === "section_x"
        ? "x"
        : renderPackMode && queryConfig.view === "section_y"
          ? "y"
          : "none",
    offsetMm: 0,
    invert: false,
  });
  const [caliper, setCaliper] = useState<CaliperState>({
    active: false,
    pointACad: null,
    pointBCad: null,
  });
  const [pinMode, setPinMode] = useState(false);
  const [localPins, setLocalPins] = useState<FeedbackPin[]>([]);
  const [draftPin, setDraftPin] = useState<DraftPinState | null>(null);
  const [hoveredFace, setHoveredFace] = useState<BRepFaceMeta | null>(null);
  const [selectedFace, setSelectedFace] = useState<BRepFaceMeta | null>(null);
  const [cameraCommand, setCameraCommand] = useState<CameraCommand | null>(null);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("decisions");
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [exportingUsdz, setExportingUsdz] = useState(false);

  const camSeqRef = useRef(0);
  const receivedToolResultRef = useRef(false);

  const showToast = useCallback((kind: "info" | "ok" | "error", text: string) => {
    setStatusBanner({ kind, text });
  }, []);

  const applyPayload = useCallback(
    (next: StudioStatePayload) => {
      setPayload(next);
      setLocalPins(Array.isArray(next.feedback_pins) ? next.feedback_pins : []);
      if (!queryConfig.material && next.qa_geometry?.material) {
        setFilamentPreset(presetFromMaterialId(next.qa_geometry.material));
      }
    },
    [queryConfig.material]
  );

  const refreshState = useCallback(
    async (projectId?: string | null, iteration?: string | null) => {
      setLoadingState(true);
      try {
        const next = await bridge.fetchStudioState(projectId, iteration);
        if (next) {
          applyPayload(next);
        }
      } catch (err) {
        showToast(
          "error",
          err instanceof Error ? err.message : "Failed to load studio state"
        );
      } finally {
        setLoadingState(false);
      }
    },
    [bridge, applyPayload, showToast]
  );

  // Initialize Antigravity MCP App bridge (handlers registered before connect!)
  useEffect(() => {
    let active = true;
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
          setDarkViewport(theme === "dark");
        },
        onStatusMessage: (msg) => {
          if (!active) return;
          showToast("info", msg);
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
        window.setTimeout(() => {
          if (active && !receivedToolResultRef.current) {
            void refreshState(queryConfig.project, queryConfig.iteration);
          }
        }, 250);
      }
    })();

    return () => {
      active = false;
    };
  }, [bridge, applyPayload, refreshState, queryConfig, showToast]);

  // Load primary 3D model (preview.glb -> model.stl -> model.3mf fallback)
  const primaryModelSource = useMemo<{
    url: string;
    format: "glb" | "stl" | "3mf";
  } | null>(() => {
    if (queryConfig.glbUrl) {
      const lower = queryConfig.glbUrl.toLowerCase();
      const format = lower.endsWith(".stl")
        ? "stl"
        : lower.endsWith(".3mf")
          ? "3mf"
          : "glb";
      return { url: queryConfig.glbUrl, format };
    }
    const art = payload?.artifacts;
    if (!art) return null;
    if (art.preview_glb_url) return { url: art.preview_glb_url, format: "glb" };
    if (art.model_stl_url) return { url: art.model_stl_url, format: "stl" };
    if (art.model_3mf_url) return { url: art.model_3mf_url, format: "3mf" };
    return null;
  }, [queryConfig.glbUrl, payload?.artifacts]);

  useEffect(() => {
    let cancelled = false;
    if (!primaryModelSource) {
      setModel((prev) => {
        disposeLoadedModel(prev);
        return null;
      });
      setModelError(null);
      return;
    }

    setModelLoading(true);
    setModelError(null);
    setHoveredFace(null);
    setSelectedFace(null);

    void (async () => {
      try {
        const buffer = await bridge.fetchArtifactBuffer(
          primaryModelSource.url,
          payload?.active_project_id ?? queryConfig.project,
          payload?.asset_base_url
        );
        const loaded = await loadModelFromBuffer(
          buffer,
          primaryModelSource.format,
          primaryModelSource.url,
          payload?.qa_geometry
        );
        if (cancelled) {
          disposeLoadedModel(loaded);
          return;
        }
        setModel((prev) => {
          disposeLoadedModel(prev);
          return loaded;
        });

        // If render-pack started directly on section_x / section_y, center the cut on the model
        if (renderPackMode && (queryConfig.view === "section_x" || queryConfig.view === "section_y")) {
          const axis = queryConfig.view === "section_x" ? "x" : "y";
          const offsetMm = axis === "x" ? loaded.centerCadMm[0] : loaded.centerCadMm[1];
          setSection({ axis, offsetMm, invert: false });
        }
      } catch (err) {
        if (!cancelled) {
          setModelError(err instanceof Error ? err.message : "Failed to load 3D model");
        }
      } finally {
        if (!cancelled) {
          setModelLoading(false);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [
    primaryModelSource?.url,
    primaryModelSource?.format,
    payload?.active_project_id,
    payload?.asset_base_url,
    payload?.qa_geometry,
    bridge,
    queryConfig.project,
    queryConfig.view,
    renderPackMode,
  ]);

  // Lazy-load previous iteration model for synchronized Diff view (always clear stale prevModel when absent)
  const prevGlbUrl = payload?.artifacts?.prev_preview_glb_url ?? null;
  useEffect(() => {
    if (!prevGlbUrl) {
      setPrevModel((prev) => {
        disposeLoadedModel(prev);
        return null;
      });
      return;
    }
    if (viewMode !== "diff") return;
    let cancelled = false;
    void (async () => {
      try {
        const buf = await bridge.fetchArtifactBuffer(
          prevGlbUrl,
          payload?.active_project_id ?? null,
          payload?.asset_base_url
        );
        const loaded = await loadModelFromBuffer(buf, "glb", prevGlbUrl, null);
        if (cancelled) {
          disposeLoadedModel(loaded);
          return;
        }
        setPrevModel((prev) => {
          disposeLoadedModel(prev);
          return loaded;
        });
      } catch {
        if (!cancelled) {
          setPrevModel((prev) => {
            disposeLoadedModel(prev);
            return null;
          });
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [viewMode, prevGlbUrl, payload?.active_project_id, payload?.asset_base_url, bridge]);

  // Lazy-load sliced .gcode.3mf when G-code scrubber mode is opened
  const plateGcodeUrl = payload?.artifacts?.plate_gcode_3mf_url ?? null;
  useEffect(() => {
    if (viewMode !== "gcode") return;
    if (!plateGcodeUrl) {
      setGcodeBuffer(null);
      setGcodeError(null);
      return;
    }
    let cancelled = false;
    setGcodeLoading(true);
    setGcodeError(null);
    void (async () => {
      try {
        const buf = await bridge.fetchArtifactBuffer(
          plateGcodeUrl,
          payload?.active_project_id ?? null,
          payload?.asset_base_url
        );
        if (!cancelled) {
          setGcodeBuffer(buf);
        }
      } catch (err) {
        if (!cancelled) {
          setGcodeError(err instanceof Error ? err.message : "Failed to fetch plate.gcode.3mf");
        }
      } finally {
        if (!cancelled) {
          setGcodeLoading(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [viewMode, plateGcodeUrl, payload?.active_project_id, payload?.asset_base_url, bridge]);

  // Keyboard shortcuts (M = Caliper, Escape = cancel tool)
  useEffect(() => {
    if (renderPackMode) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT")
      ) {
        return;
      }
      if (e.key === "m" || e.key === "M") {
        setPinMode(false);
        setCaliper((prev) => ({
          active: !prev.active,
          pointACad: prev.active ? null : prev.pointACad,
          pointBCad: prev.active ? null : prev.pointBCad,
        }));
      } else if (e.key === "Escape") {
        setPinMode(false);
        setDraftPin(null);
        setCaliper({ active: false, pointACad: null, pointBCad: null });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [renderPackMode]);

  const sendCameraCommand = useCallback(
    (positionThree: Vec3, targetThree: Vec3, instant = false) => {
      camSeqRef.current += 1;
      setCameraCommand({ id: camSeqRef.current, positionThree, targetThree, instant });
    },
    []
  );

  const handleResetCamera = useCallback(() => {
    const centerThree = model ? cadToThreeMm(model.centerCadMm) : ([0, 10, 0] as Vec3);
    const maxDim = model ? Math.max(30, ...model.bboxSizeCadMm) : 80;
    const dist = maxDim * 1.9;
    sendCameraCommand(
      [
        centerThree[0] + dist * 0.72,
        centerThree[1] + dist * 0.62,
        centerThree[2] + dist * 0.72,
      ],
      centerThree
    );
  }, [model, sendCameraCommand]);

  const handleFocusTarget = useCallback(
    (focus: CameraFocusTarget) => {
      setViewMode("inspect");
      const posThree = cadToThreeMm(focus.position_cad_mm);
      const tgtThree = focus.target_cad_mm
        ? cadToThreeMm(focus.target_cad_mm)
        : model
          ? cadToThreeMm(model.centerCadMm)
          : ([0, 10, 0] as Vec3);

      if (focus.overlay === "overhang") {
        setShowOverhang(true);
        setSection({ axis: "none", offsetMm: 0, invert: false });
      } else if (
        focus.overlay === "section_x" ||
        focus.overlay === "section_y" ||
        focus.overlay === "section_z"
      ) {
        const axis = focus.overlay.slice(-1) as "x" | "y" | "z";
        const idx = axis === "x" ? 0 : axis === "y" ? 1 : 2;
        const offset = focus.target_cad_mm
          ? focus.target_cad_mm[idx]
          : (model?.centerCadMm[idx] ?? 0);
        setShowOverhang(false);
        setSection({ axis, offsetMm: offset, invert: false });
      } else if (focus.overlay === "gcode") {
        setViewMode("gcode");
      } else if (focus.overlay === "diff") {
        setViewMode("diff");
      }

      if (focus.brep_face_index != null && model) {
        const matched =
          model.brepFaces.find((f) => f.face_id === focus.brep_face_index) ?? null;
        setSelectedFace(matched);
      }

      sendCameraCommand(posThree, tgtThree);
    },
    [model, sendCameraCommand]
  );

  const handleCaliperPick = useCallback((cadPoint: Vec3) => {
    setCaliper((prev) => {
      if (!prev.pointACad || (prev.pointACad && prev.pointBCad)) {
        return { active: true, pointACad: cadPoint, pointBCad: null };
      }
      return { active: true, pointACad: prev.pointACad, pointBCad: cadPoint };
    });
  }, []);

  const handlePinDrop = useCallback((draft: DraftPinState) => {
    setDraftPin(draft);
    setPinMode(false);
    setInspectorOpen(true);
    setInspectorTab("pins");
  }, []);

  const nextPinNumber = useMemo(() => {
    return localPins.reduce((acc, p) => Math.max(acc, p.pin_number), 0) + 1;
  }, [localPins]);

  const handleSaveDraftPin = useCallback(
    async (
      comment: string,
      severity: "note" | "change" | "blocker",
      sendToChat: boolean
    ) => {
      if (!draftPin) return;
      const newPin: FeedbackPin = {
        pin_number: nextPinNumber,
        cad_mm: draftPin.cad_mm,
        normal_cad: draftPin.normal_cad,
        brep_face_index: draftPin.brep_face_index,
        comment,
        severity,
        camera_position_cad_mm: draftPin.camera_position_cad_mm,
        camera_target_cad_mm: draftPin.camera_target_cad_mm,
      };

      const projectId = payload?.active_project_id ?? queryConfig.project ?? "active";
      const iteration = payload?.active_iteration ?? queryConfig.iteration ?? "v001";

      const result = await bridge.saveFeedbackPin({
        project_id: projectId,
        iteration,
        pin: newPin,
        screenshot_png_b64: draftPin.screenshot_png_b64,
        summary: comment,
      });

      if (result.ok) {
        setLocalPins((prev) => [...prev, newPin]);
        setDraftPin(null);
        showToast("ok", result.message);

        const coordsStr = newPin.cad_mm.map((v) => v.toFixed(1)).join(", ");
        const faceStr =
          newPin.brep_face_index != null ? ` (B-Rep Face #${newPin.brep_face_index})` : "";
        const contextNote =
          `3D Studio Feedback Pin #${newPin.pin_number} on ${projectId}/${iteration} ` +
          `[${newPin.severity.toUpperCase()}] at CAD [${coordsStr}] mm${faceStr}: ${newPin.comment}`;

        if (capabilities.canUpdateModelContext) {
          await bridge.updateModelContext(contextNote);
        }
        if (sendToChat && capabilities.canMessage) {
          const msgRes = await bridge.sendMessage(contextNote);
          showToast(msgRes.ok ? "ok" : "error", msgRes.message);
        }
      } else {
        showToast("error", result.message);
      }
    },
    [
      draftPin,
      nextPinNumber,
      payload?.active_project_id,
      payload?.active_iteration,
      queryConfig.project,
      queryConfig.iteration,
      bridge,
      capabilities.canMessage,
      capabilities.canUpdateModelContext,
      showToast,
    ]
  );

  const handleOverrideDecision = useCallback(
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

  const handleFocusPin = useCallback(
    (pin: FeedbackPin) => {
      const tgt = cadToThreeMm(pin.cad_mm);
      const pos = pin.camera_position_cad_mm
        ? cadToThreeMm(pin.camera_position_cad_mm)
        : ([tgt[0] + 45, tgt[1] + 35, tgt[2] + 45] as Vec3);
      setViewMode("inspect");
      sendCameraCommand(pos, tgt);
    },
    [sendCameraCommand]
  );

  const handleExportUsdz = useCallback(async () => {
    if (!model) return;
    setExportingUsdz(true);
    try {
      const slug = payload?.state?.slug ?? "model";
      const iter = payload?.active_iteration ?? "v001";
      const preset = FILAMENT_PRESETS[filamentPreset];
      const res = await exportModelToUsdz(model, preset.colorHex, `${slug}-${iter}.usdz`);
      showToast(
        "ok",
        `Exported AR Quick Look ${res.filename} (${(res.bytes / 1024).toFixed(1)} KiB)`
      );
    } catch (err) {
      showToast("error", err instanceof Error ? err.message : "USDZ export failed");
    } finally {
      setExportingUsdz(false);
    }
  }, [model, payload?.state?.slug, payload?.active_iteration, filamentPreset, showToast]);

  const handleRenderPackViewChange = useCallback(
    (view: RenderPackView) => {
      if (view === "overhang") {
        setShowOverhang(true);
        setSection({ axis: "none", offsetMm: 0, invert: false });
      } else if (view === "section_x") {
        setShowOverhang(false);
        setSection({ axis: "x", offsetMm: model?.centerCadMm[0] ?? 0, invert: false });
      } else if (view === "section_y") {
        setShowOverhang(false);
        setSection({ axis: "y", offsetMm: model?.centerCadMm[1] ?? 0, invert: false });
      } else {
        setShowOverhang(false);
        setSection({ axis: "none", offsetMm: 0, invert: false });
      }
    },
    [model?.centerCadMm]
  );

  const outOfBounds = Boolean(
    payload?.qa_geometry?.exceeds_build_volume ||
      (model &&
        (model.bboxSizeCadMm[0] > 256 ||
          model.bboxSizeCadMm[1] > 256 ||
          model.bboxSizeCadMm[2] > 256))
  );
  const cutterWarning = Boolean(payload?.qa_geometry?.intersects_cutter_zone);

  // Full-bleed Render Pack mode for Playwright (`render_pack.py`)
  if (renderPackMode) {
    return (
      <div className="w-screen h-screen overflow-hidden bg-[#0F1117]">
        <StudioViewport
          model={model}
          filamentPreset={filamentPreset}
          darkViewport={darkViewport}
          showPlate={false}
          scaleProp="none"
          showOverhang={showOverhang}
          showEdges={true}
          section={section}
          caliper={{ active: false, pointACad: null, pointBCad: null }}
          pinMode={false}
          pins={[]}
          draftPin={null}
          nextPinNumber={1}
          hoveredFace={null}
          selectedFace={null}
          cameraCommand={cameraCommand}
          outOfBounds={outOfBounds}
          cutterWarning={cutterWarning}
          renderPackMode={true}
          initialRenderPackView={queryConfig.view}
          onHoverFace={() => {}}
          onSelectFace={() => {}}
          onCaliperPick={() => {}}
          onPinDrop={() => {}}
          onSelectPin={() => {}}
          onRenderPackViewChange={handleRenderPackViewChange}
        />
      </div>
    );
  }

  const activeFaceInfo = selectedFace ?? hoveredFace;
  const activePresetSpec = FILAMENT_PRESETS[filamentPreset];

  return (
    <div className="w-screen h-screen flex flex-col overflow-hidden bg-[#0B0D12] text-slate-100">
      <TopHeader
        payload={payload}
        selectedProjectId={payload?.active_project_id ?? queryConfig.project}
        selectedIteration={payload?.active_iteration ?? queryConfig.iteration}
        darkViewport={darkViewport}
        loading={loadingState || modelLoading}
        onSelectProject={(projectId) => void refreshState(projectId, null)}
        onSelectIteration={(iteration) =>
          void refreshState(payload?.active_project_id ?? queryConfig.project, iteration)
        }
        onRefresh={() =>
          void refreshState(
            payload?.active_project_id ?? queryConfig.project,
            payload?.active_iteration ?? queryConfig.iteration
          )
        }
        onToggleDarkViewport={() => setDarkViewport((v) => !v)}
      />

      <main className="flex-1 min-h-0 flex relative overflow-hidden">
        {/* Main 3D / Diff / G-Code Viewport Area */}
        <div className="flex-1 min-w-0 relative overflow-hidden">
          {/* Persistent portal host for Drei <Html> overlays so Canvas view-switches never race DOM teardown */}
          <div
            ref={htmlPortalRef}
            className="pointer-events-none absolute inset-0 z-10 overflow-hidden"
          />

          {viewMode === "inspect" && (
            <StudioViewport
              model={model}
              filamentPreset={filamentPreset}
              overrideSpoolColor={overrideSpoolColor}
              darkViewport={darkViewport}
              showPlate={showPlate}
              scaleProp={scaleProp}
              showOverhang={showOverhang}
              showEdges={showEdges}
              section={section}
              caliper={caliper}
              pinMode={pinMode}
              pins={localPins}
              draftPin={draftPin}
              nextPinNumber={nextPinNumber}
              hoveredFace={hoveredFace}
              selectedFace={selectedFace}
              cameraCommand={cameraCommand}
              outOfBounds={outOfBounds}
              cutterWarning={cutterWarning}
              renderPackMode={false}
              htmlPortal={htmlPortalRef}
              onHoverFace={setHoveredFace}
              onSelectFace={setSelectedFace}
              onCaliperPick={handleCaliperPick}
              onPinDrop={handlePinDrop}
              onSelectPin={handleFocusPin}
            />
          )}

          {viewMode === "diff" && (
            <DiffViewport
              prevModel={prevModel}
              currModel={model}
              prevLabel={payload?.prev_iteration ?? "v(n-1)"}
              currLabel={payload?.active_iteration ?? "v(n)"}
              filamentPreset={filamentPreset}
              overrideSpoolColor={overrideSpoolColor}
              darkViewport={darkViewport}
              showPlate={showPlate}
              showOverhang={showOverhang}
            />
          )}

          {viewMode === "gcode" && (
            <GcodeScrubber
              gcodeBuffer={gcodeBuffer}
              loading={gcodeLoading}
              error={gcodeError}
              darkViewport={darkViewport}
            />
          )}

          {/* Top-Left Dimension & B-Rep Face HUD Pill */}
          {viewMode === "inspect" && (
            <div className="pointer-events-none absolute top-3 left-3 z-10 flex flex-col gap-1.5 max-w-[75%]">
              {model && (
                <div
                  data-testid="dimension-hud-pill"
                  className="inline-flex flex-wrap items-center gap-2 rounded-lg bg-slate-950/88 border border-slate-700/80 px-2.5 py-1 text-[11px] font-mono text-slate-200 backdrop-blur shadow"
                >
                  <span className="text-sky-300 font-semibold">
                    {model.bboxSizeCadMm.map((v) => v.toFixed(1)).join(" × ")} mm
                  </span>
                  <span className="text-slate-600">·</span>
                  <span>{model.triangleCount.toLocaleString()} tris</span>
                  {model.brepFaces.length > 0 && (
                    <>
                      <span className="text-slate-600">·</span>
                      <span>{model.brepFaces.length} B-Rep faces</span>
                    </>
                  )}
                </div>
              )}

              {activeFaceInfo && (
                <div className="inline-flex items-center gap-2 rounded-lg bg-sky-950/90 border border-sky-400/60 px-2.5 py-1 text-[11px] font-mono text-sky-100 backdrop-blur shadow">
                  <span className="font-semibold text-sky-300">
                    Face #{activeFaceInfo.face_id}
                  </span>
                  <span>{activeFaceInfo.geom_type}</span>
                  <span className="text-sky-400/70">·</span>
                  <span>{activeFaceInfo.area_mm2.toFixed(1)} mm²</span>
                  <span className="text-sky-400/70">·</span>
                  <span>
                    N=[{activeFaceInfo.normal_cad.map((v) => v.toFixed(2)).join(",")}]
                  </span>
                </div>
              )}

              {showOverhang && (
                <div
                  data-testid="overhang-legend"
                  className="inline-flex flex-wrap items-center gap-2 rounded-lg bg-slate-950/90 border border-amber-500/40 px-2.5 py-1 text-[10px] font-mono text-slate-200 backdrop-blur"
                >
                  <span className="text-emerald-400">■ Bed ≤0.15mm</span>
                  <span className="text-slate-400">
                    ■ Safe ≤{activePresetSpec.materialId === "petg_cf" ? 40 : 45}°
                  </span>
                  <span className="text-amber-400">
                    ■ Warn {activePresetSpec.materialId === "petg_cf" ? "40–50°" : "45–55°"}
                  </span>
                  <span className="text-red-400">
                    ■ Risk &gt;{activePresetSpec.materialId === "petg_cf" ? 50 : 55}°
                  </span>
                </div>
              )}

              {model?.bboxWarning && (
                <div className="inline-flex items-center gap-1.5 rounded-lg bg-amber-950/90 border border-amber-500/60 px-2.5 py-1 text-[11px] text-amber-200">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-400" />
                  <span>{model.bboxWarning}</span>
                </div>
              )}

              {modelError && (
                <div className="inline-flex items-center gap-1.5 rounded-lg bg-red-950/90 border border-red-500/60 px-2.5 py-1 text-[11px] text-red-200">
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-red-400" />
                  <span>{modelError}</span>
                </div>
              )}
            </div>
          )}

          {/* Inspector Drawer Toggle Button */}
          <button
            type="button"
            onClick={() => setInspectorOpen((v) => !v)}
            title={inspectorOpen ? "Collapse inspector panel" : "Expand inspector panel"}
            className="absolute top-3 right-3 z-20 p-1.5 rounded-lg bg-slate-950/88 border border-slate-700/80 text-slate-300 hover:text-white hover:bg-slate-800 cursor-pointer transition"
          >
            {inspectorOpen ? (
              <PanelRightClose className="w-4 h-4" />
            ) : (
              <PanelRightOpen className="w-4 h-4" />
            )}
          </button>

          {/* Empty state notice when no model loaded */}
          {!model && !modelLoading && viewMode === "inspect" && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
              <div className="rounded-xl bg-slate-950/85 border border-slate-800 px-5 py-4 text-center max-w-sm backdrop-blur">
                <div className="text-sm font-semibold text-slate-200 mb-1">
                  3D Harness Studio Ready
                </div>
                <p className="text-xs text-slate-400">
                  Select a project iteration with <code>preview.glb</code>, <code>model.stl</code>,
                  or <code>model.3mf</code> to inspect geometry on the virtual Bambu Lab P2S plate.
                </p>
              </div>
            </div>
          )}

          {/* Floating Bottom Inspection Toolbar */}
          <ViewportToolbar
            viewMode={viewMode}
            showPlate={showPlate}
            scaleProp={scaleProp}
            showOverhang={showOverhang}
            showEdges={showEdges}
            filamentPreset={filamentPreset}
            section={section}
            caliper={caliper}
            pinMode={pinMode}
            hasPrevIteration={Boolean(prevGlbUrl)}
            hasGcode={Boolean(plateGcodeUrl)}
            model={model}
            exportingUsdz={exportingUsdz}
            onSetViewMode={setViewMode}
            onTogglePlate={() => setShowPlate((v) => !v)}
            onSetScaleProp={setScaleProp}
            onToggleOverhang={() => setShowOverhang((v) => !v)}
            onToggleEdges={() => setShowEdges((v) => !v)}
            onSetFilamentPreset={(preset) => {
              setFilamentPreset(preset);
              setOverrideSpoolColor(true);
            }}
            onSetSection={setSection}
            onToggleCaliper={() => {
              setPinMode(false);
              setCaliper((prev) => ({
                active: !prev.active,
                pointACad: prev.active ? null : prev.pointACad,
                pointBCad: prev.active ? null : prev.pointBCad,
              }));
            }}
            onClearCaliper={() =>
              setCaliper({ active: false, pointACad: null, pointBCad: null })
            }
            onTogglePinMode={() => {
              setCaliper((prev) => ({ ...prev, active: false }));
              setPinMode((v) => !v);
            }}
            onExportUsdz={() => void handleExportUsdz()}
            onResetCamera={handleResetCamera}
          />
        </div>

        {/* Right Inspector & Human-in-the-Loop Sidebar */}
        {inspectorOpen && (
          <aside className="w-[340px] lg:w-[370px] shrink-0 border-l border-slate-800/90 bg-[#0D1017] flex flex-col min-h-0">
            {/* Inspector Tabs */}
            <div className="shrink-0 grid grid-cols-4 border-b border-slate-800/90 text-[11px] font-medium">
              {(
                [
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
                ] as const
              ).map((tab) => {
                const Icon = tab.icon;
                const active = inspectorTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    data-testid={`tab-${tab.id}`}
                    onClick={() => setInspectorTab(tab.id)}
                    className={`flex items-center justify-center gap-1 py-2.5 border-b-2 cursor-pointer transition ${
                      active
                        ? "border-sky-400 text-sky-300 bg-sky-500/5"
                        : "border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-900/60"
                    }`}
                  >
                    <Icon className="w-3.5 h-3.5" />
                    <span>{tab.label}</span>
                    {tab.count != null && tab.count > 0 && (
                      <span className="rounded-full bg-slate-800 px-1.5 text-[10px] font-mono text-slate-300">
                        {tab.count}
                      </span>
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
                  onFocusTarget={handleFocusTarget}
                  onOverrideDecision={handleOverrideDecision}
                />
              )}

              {inspectorTab === "qa" && (
                <QaReviewTab
                  payload={payload}
                  qaGeometry={payload?.qa_geometry ?? null}
                  qaSlice={payload?.qa_slice ?? null}
                  review={payload?.review ?? null}
                  resolveAssetUrl={(rel) => bridge.resolveAssetUrl(rel, payload?.asset_base_url)}
                  onFocusTarget={handleFocusTarget}
                  onSelectConcept={async (conceptId) => {
                    const projectId = payload?.active_project_id;
                    if (!projectId) return;
                    const res = await bridge.selectConcept(projectId, conceptId);
                    showToast(res.ok ? "ok" : "error", res.message);
                    if (res.ok) {
                      await refreshState(projectId, payload?.active_iteration);
                    }
                  }}
                />
              )}

              {inspectorTab === "pins" && (
                <PinsTab
                  pins={localPins}
                  draftPin={draftPin}
                  nextPinNumber={nextPinNumber}
                  capabilities={capabilities}
                  onDiscardDraft={() => setDraftPin(null)}
                  onSaveDraft={handleSaveDraftPin}
                  onFocusPin={handleFocusPin}
                />
              )}

              {inspectorTab === "preflight" && (
                <PreFlightTab
                  payload={payload}
                  resolveAssetUrl={(rel) => bridge.resolveAssetUrl(rel, payload?.asset_base_url)}
                  onOpenBambuStudio={async () => {
                    const projectId = payload?.active_project_id;
                    const iteration = payload?.active_iteration;
                    if (!projectId || !iteration) {
                      showToast("error", "No active project iteration to open.");
                      return;
                    }
                    const res = await bridge.openInBambuStudio(projectId, iteration);
                    showToast(res.ok ? "ok" : "error", res.message);
                  }}
                  onStartPrint={async (checklist) => {
                    const projectId = payload?.active_project_id;
                    const ticketId = payload?.staged_print?.ticket_id;
                    if (!projectId || !ticketId) {
                      showToast("error", "No staged print ticket available.");
                      return;
                    }
                    const res = await bridge.startPrint(projectId, ticketId, checklist);
                    showToast(res.ok ? "ok" : "error", res.message);
                    if (res.ok) {
                      await refreshState(projectId, payload?.active_iteration);
                    }
                  }}
                  onStartAmsDrying={async (params) => {
                    const res = await bridge.startAmsDrying({
                      ...params,
                      project_id: payload?.active_project_id,
                    });
                    showToast(res.ok ? "ok" : "error", res.message);
                    if (res.ok && payload?.active_project_id) {
                      await refreshState(payload.active_project_id, payload.active_iteration);
                    }
                  }}
                  onCaptureBedSnapshot={async () => {
                    const res = await bridge.captureBedSnapshot(
                      payload?.active_project_id,
                      payload?.staged_print?.ticket_id
                    );
                    showToast(res.ok ? "ok" : "error", res.message);
                    if (res.ok && payload?.active_project_id) {
                      await refreshState(payload.active_project_id, payload.active_iteration);
                    }
                  }}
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
                  onClick={() => setStatusBanner(null)}
                  className="text-slate-400 hover:text-white text-[10px] cursor-pointer"
                >
                  ✕
                </button>
              </div>
            )}
          </aside>
        )}
      </main>
    </div>
  );
}
