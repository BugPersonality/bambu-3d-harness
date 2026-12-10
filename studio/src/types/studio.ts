import type * as THREE from "three";
import type {
  BRepFaceMeta,
  GlbAssetExtras,
  StudioProjectSummary,
  Vec3,
} from "./contracts.generated";

export type * from "./contracts.generated";

/** Backward-compatible alias for the canonical Pydantic ``StudioProjectSummary`` contract. */
export type ProjectSummary = StudioProjectSummary;

export type BuiltinFilamentPresetId =
  | "pla_yellow"
  | "pla_white"
  | "pla_red"
  | "petg_cf_black";

export type FilamentPresetId = BuiltinFilamentPresetId | (string & {});

export type ScalePropId = "none" | "coin_eur1" | "credit_card" | "aa_battery";

export type SectionAxis = "none" | "x" | "y" | "z";

export type StudioViewMode = "inspect" | "diff" | "gcode";

export type InspectorTab = "decisions" | "qa" | "pins" | "preflight" | "monitor";

export type RenderPackView =
  | "iso"
  | "front"
  | "top"
  | "right"
  | "section_x"
  | "section_y"
  | "overhang";

export interface SectionState {
  axis: SectionAxis;
  offsetMm: number;
  invert: boolean;
}

export interface CaliperState {
  active: boolean;
  pointACad: Vec3 | null;
  pointBCad: Vec3 | null;
}

export interface DraftPinState {
  cad_mm: Vec3;
  normal_cad: Vec3;
  brep_face_index: number | null;
  camera_position_cad_mm: Vec3;
  camera_target_cad_mm: Vec3;
  screenshot_png_b64: string | null;
}

export interface CameraCommand {
  id: number;
  positionThree: Vec3;
  targetThree: Vec3;
  instant?: boolean;
}

export interface LoadedModelData {
  format: "glb" | "stl" | "3mf";
  geometry: THREE.BufferGeometry;
  extras: GlbAssetExtras | null;
  brepFaces: BRepFaceMeta[];
  scale: number;
  rotation: Vec3;
  bboxMinCadMm: Vec3;
  bboxMaxCadMm: Vec3;
  bboxSizeCadMm: Vec3;
  centerCadMm: Vec3;
  triangleCount: number;
  bboxWarning: string | null;
  sourceUrl: string;
}

export interface HostCapabilitiesSummary {
  connected: boolean;
  standalone: boolean;
  canCallServerTool: boolean;
  canMessage: boolean;
  canUpdateModelContext: boolean;
  canOpenLinks: boolean;
  transportMode?: "mcp-iframe" | "standalone-http" | "disconnected";
  standaloneAuthAvailable?: boolean;
  standaloneUnlocked?: boolean;
}
