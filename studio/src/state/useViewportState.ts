import { useCallback, useEffect, useReducer } from "react";
import type {
  BRepFaceMeta,
  CalibrationProfile,
  CaliperState,
  CameraCommand,
  CameraFocusTarget,
  DraftPinState,
  FeedbackPin,
  FilamentPresetId,
  InspectorTab,
  LoadedModelData,
  RenderPackView,
  ScalePropId,
  SectionState,
  StudioViewMode,
  Vec3,
} from "../types/studio";
import type { StandaloneQueryConfig } from "../lib/mcpBridge";
import {
  cadToThreeMm,
  computePresetCameraPose,
  type CameraFramingOptions,
} from "../lib/coords";
import { presetFromMaterialId } from "../lib/materials";

export interface ViewportState {
  darkViewport: boolean;
  viewMode: StudioViewMode;
  activeViewAssetId: string | null;
  showPlate: boolean;
  scaleProp: ScalePropId;
  showOverhang: boolean;
  showEdges: boolean;
  filamentPreset: FilamentPresetId;
  overrideSpoolColor: boolean;
  section: SectionState;
  caliper: CaliperState;
  pinMode: boolean;
  draftPin: DraftPinState | null;
  hoveredFace: BRepFaceMeta | null;
  selectedFace: BRepFaceMeta | null;
  cameraCommand: CameraCommand | null;
  camSeq: number;
  inspectorTab: InspectorTab;
  inspectorOpen: boolean;
  lastAutoMonitorSessionKey: string | null;
  exportingUsdz: boolean;
}

export type ViewportAction =
  | { type: "SET_DARK_VIEWPORT"; dark: boolean }
  | { type: "TOGGLE_DARK_VIEWPORT" }
  | { type: "SET_VIEW_MODE"; mode: StudioViewMode }
  | { type: "SET_VIEW_ASSET"; assetId: string | null }
  | { type: "TOGGLE_PLATE" }
  | { type: "SET_SCALE_PROP"; prop: ScalePropId }
  | { type: "TOGGLE_OVERHANG" }
  | { type: "TOGGLE_EDGES" }
  | { type: "SET_FILAMENT_PRESET"; preset: FilamentPresetId }
  | {
      type: "SYNC_MATERIAL_PRESET";
      materialId: string;
      calibration?: Partial<CalibrationProfile> | null;
    }
  | { type: "SET_SECTION"; section: SectionState }
  | { type: "TOGGLE_CALIPER" }
  | { type: "CLEAR_CALIPER" }
  | { type: "PICK_CALIPER_POINT"; cadPoint: Vec3 }
  | { type: "TOGGLE_PIN_MODE" }
  | { type: "DROP_DRAFT_PIN"; draft: DraftPinState }
  | { type: "DISCARD_DRAFT_PIN" }
  | { type: "SET_HOVERED_FACE"; face: BRepFaceMeta | null }
  | { type: "SET_SELECTED_FACE"; face: BRepFaceMeta | null }
  | { type: "CLEAR_FACE_SELECTION" }
  | { type: "SET_INSPECTOR_TAB"; tab: InspectorTab }
  | { type: "OPEN_INSPECTOR_TAB"; tab: InspectorTab }
  | { type: "SYNC_PRINT_MONITOR_SESSION"; sessionKey: string | null }
  | { type: "TOGGLE_INSPECTOR_OPEN" }
  | { type: "SET_EXPORTING_USDZ"; exporting: boolean }
  | { type: "SEND_CAMERA_COMMAND"; positionThree: Vec3; targetThree: Vec3; instant?: boolean }
  | {
      type: "RESET_CAMERA";
      model: Pick<LoadedModelData, "centerCadMm" | "bboxSizeCadMm"> | null;
      framing?: CameraFramingOptions;
    }
  | { type: "FOCUS_TARGET"; focus: CameraFocusTarget; model: LoadedModelData | null }
  | { type: "FOCUS_PIN"; pin: FeedbackPin }
  | { type: "APPLY_RENDER_PACK_VIEW"; view: RenderPackView; centerCadMm: Vec3 | null }
  | { type: "HANDLE_ESCAPE" };

export function createInitialViewportState(queryConfig: StandaloneQueryConfig): ViewportState {
  const renderPackMode = queryConfig.mode === "render-pack";
  return {
    darkViewport: true,
    viewMode: "inspect",
    activeViewAssetId: null,
    showPlate: !renderPackMode,
    scaleProp: "none",
    showOverhang: renderPackMode && queryConfig.view === "overhang",
    showEdges: true,
    filamentPreset: presetFromMaterialId(queryConfig.material),
    overrideSpoolColor: false,
    section: {
      axis:
        renderPackMode && queryConfig.view === "section_x"
          ? "x"
          : renderPackMode && queryConfig.view === "section_y"
            ? "y"
            : "none",
      offsetMm: 0,
      invert: false,
    },
    caliper: { active: false, pointACad: null, pointBCad: null },
    pinMode: false,
    draftPin: null,
    hoveredFace: null,
    selectedFace: null,
    cameraCommand: null,
    camSeq: 0,
    inspectorTab: "decisions",
    inspectorOpen: true,
    lastAutoMonitorSessionKey: null,
    exportingUsdz: false,
  };
}

export function viewportReducer(state: ViewportState, action: ViewportAction): ViewportState {
  switch (action.type) {
    case "SET_DARK_VIEWPORT":
      return { ...state, darkViewport: action.dark };
    case "TOGGLE_DARK_VIEWPORT":
      return { ...state, darkViewport: !state.darkViewport };
    case "SET_VIEW_MODE":
      return { ...state, viewMode: action.mode };
    case "SET_VIEW_ASSET":
      return { ...state, activeViewAssetId: action.assetId, draftPin: null, viewMode: "inspect" };
    case "TOGGLE_PLATE":
      return { ...state, showPlate: !state.showPlate };
    case "SET_SCALE_PROP":
      return { ...state, scaleProp: action.prop };
    case "TOGGLE_OVERHANG":
      return { ...state, showOverhang: !state.showOverhang };
    case "TOGGLE_EDGES":
      return { ...state, showEdges: !state.showEdges };
    case "SET_FILAMENT_PRESET":
      return { ...state, filamentPreset: action.preset, overrideSpoolColor: true };
    case "SYNC_MATERIAL_PRESET":
      if (state.overrideSpoolColor) return state;
      return {
        ...state,
        filamentPreset: presetFromMaterialId(action.materialId, action.calibration),
      };
    case "SET_SECTION":
      return { ...state, section: action.section };
    case "TOGGLE_CALIPER":
      return {
        ...state,
        pinMode: false,
        caliper: {
          active: !state.caliper.active,
          pointACad: state.caliper.active ? null : state.caliper.pointACad,
          pointBCad: state.caliper.active ? null : state.caliper.pointBCad,
        },
      };
    case "CLEAR_CALIPER":
      return { ...state, caliper: { active: false, pointACad: null, pointBCad: null } };
    case "PICK_CALIPER_POINT":
      if (!state.caliper.pointACad || (state.caliper.pointACad && state.caliper.pointBCad)) {
        return {
          ...state,
          caliper: { active: true, pointACad: action.cadPoint, pointBCad: null },
        };
      }
      return {
        ...state,
        caliper: { active: true, pointACad: state.caliper.pointACad, pointBCad: action.cadPoint },
      };
    case "TOGGLE_PIN_MODE":
      return {
        ...state,
        caliper: { ...state.caliper, active: false },
        pinMode: !state.pinMode,
      };
    case "DROP_DRAFT_PIN":
      return {
        ...state,
        draftPin: action.draft,
        pinMode: false,
        inspectorOpen: true,
        inspectorTab: "pins",
      };
    case "DISCARD_DRAFT_PIN":
      return { ...state, draftPin: null };
    case "SET_HOVERED_FACE":
      return { ...state, hoveredFace: action.face };
    case "SET_SELECTED_FACE":
      return { ...state, selectedFace: action.face };
    case "CLEAR_FACE_SELECTION":
      return { ...state, hoveredFace: null, selectedFace: null };
    case "SET_INSPECTOR_TAB":
      return { ...state, inspectorTab: action.tab };
    case "OPEN_INSPECTOR_TAB":
      return { ...state, inspectorOpen: true, inspectorTab: action.tab };
    case "SYNC_PRINT_MONITOR_SESSION":
      if (action.sessionKey === null) {
        if (state.lastAutoMonitorSessionKey === null) return state;
        return { ...state, lastAutoMonitorSessionKey: null };
      }
      if (action.sessionKey === state.lastAutoMonitorSessionKey) {
        return state;
      }
      return {
        ...state,
        inspectorTab: "monitor",
        lastAutoMonitorSessionKey: action.sessionKey,
      };
    case "TOGGLE_INSPECTOR_OPEN":
      return { ...state, inspectorOpen: !state.inspectorOpen };
    case "SET_EXPORTING_USDZ":
      return { ...state, exportingUsdz: action.exporting };
    case "SEND_CAMERA_COMMAND": {
      const nextSeq = state.camSeq + 1;
      return {
        ...state,
        camSeq: nextSeq,
        cameraCommand: {
          id: nextSeq,
          positionThree: action.positionThree,
          targetThree: action.targetThree,
          instant: Boolean(action.instant),
        },
      };
    }
    case "RESET_CAMERA": {
      const pose = computePresetCameraPose("iso", action.model, action.framing);
      const nextSeq = state.camSeq + 1;
      return {
        ...state,
        camSeq: nextSeq,
        cameraCommand: {
          id: nextSeq,
          positionThree: pose.position,
          targetThree: pose.target,
          instant: false,
        },
      };
    }
    case "FOCUS_TARGET": {
      const { focus, model } = action;
      const posThree = cadToThreeMm(focus.position_cad_mm);
      const tgtThree = focus.target_cad_mm
        ? cadToThreeMm(focus.target_cad_mm)
        : model
          ? cadToThreeMm(model.centerCadMm)
          : ([0, 10, 0] as Vec3);

      let viewMode: StudioViewMode = "inspect";
      let showOverhang = state.showOverhang;
      let section = state.section;

      if (focus.overlay === "overhang") {
        showOverhang = true;
        section = { axis: "none", offsetMm: 0, invert: false };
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
        showOverhang = false;
        section = { axis, offsetMm: offset, invert: false };
      } else if (focus.overlay === "gcode") {
        viewMode = "gcode";
      } else if (focus.overlay === "diff") {
        viewMode = "diff";
      }

      let selectedFace = state.selectedFace;
      if (focus.brep_face_index != null && model) {
        selectedFace = model.brepFaces.find((f) => f.face_id === focus.brep_face_index) ?? null;
      }

      const nextSeq = state.camSeq + 1;
      return {
        ...state,
        viewMode,
        showOverhang,
        section,
        selectedFace,
        camSeq: nextSeq,
        cameraCommand: {
          id: nextSeq,
          positionThree: posThree,
          targetThree: tgtThree,
          instant: false,
        },
      };
    }
    case "FOCUS_PIN": {
      const tgt = cadToThreeMm(action.pin.cad_mm);
      const pos = action.pin.camera_position_cad_mm
        ? cadToThreeMm(action.pin.camera_position_cad_mm)
        : ([tgt[0] + 45, tgt[1] + 35, tgt[2] + 45] as Vec3);
      const nextSeq = state.camSeq + 1;
      return {
        ...state,
        viewMode: "inspect",
        camSeq: nextSeq,
        cameraCommand: {
          id: nextSeq,
          positionThree: pos,
          targetThree: tgt,
          instant: false,
        },
      };
    }
    case "APPLY_RENDER_PACK_VIEW": {
      const center = action.centerCadMm;
      if (action.view === "overhang") {
        return {
          ...state,
          showOverhang: true,
          section: { axis: "none", offsetMm: 0, invert: false },
        };
      }
      if (action.view === "section_x") {
        return {
          ...state,
          showOverhang: false,
          section: { axis: "x", offsetMm: center ? center[0] : 0, invert: false },
        };
      }
      if (action.view === "section_y") {
        return {
          ...state,
          showOverhang: false,
          section: { axis: "y", offsetMm: center ? center[1] : 0, invert: false },
        };
      }
      return {
        ...state,
        showOverhang: false,
        section: { axis: "none", offsetMm: 0, invert: false },
      };
    }
    case "HANDLE_ESCAPE":
      return {
        ...state,
        pinMode: false,
        draftPin: null,
        caliper: { active: false, pointACad: null, pointBCad: null },
      };
    default:
      return state;
  }
}

export function useViewportState(queryConfig: StandaloneQueryConfig) {
  const renderPackMode = queryConfig.mode === "render-pack";
  const [viewport, dispatch] = useReducer(
    viewportReducer,
    queryConfig,
    createInitialViewportState
  );

  // Keyboard shortcuts (M = Caliper, Escape = cancel active tool)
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
        dispatch({ type: "TOGGLE_CALIPER" });
      } else if (e.key === "Escape") {
        dispatch({ type: "HANDLE_ESCAPE" });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [renderPackMode]);

  const setDarkViewport = useCallback((dark: boolean) => {
    dispatch({ type: "SET_DARK_VIEWPORT", dark });
  }, []);

  const syncMaterialPreset = useCallback(
    (materialId: string, calibration?: Partial<CalibrationProfile> | null) => {
      dispatch({ type: "SYNC_MATERIAL_PRESET", materialId, calibration });
    },
    []
  );

  return {
    viewport,
    dispatch,
    setDarkViewport,
    syncMaterialPreset,
  };
}
