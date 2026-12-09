import type * as THREE from "three";

export type Vec3 = [number, number, number];

export interface ProjectSummary {
  project_id: string;
  slug: string;
  title?: string;
  phase: string;
  active_iteration: string | null;
  updated_at: string;
}

export interface IterationRef {
  version: string;
  created_at?: string;
  parent_version?: string | null;
  summary?: string;
  material?: string;
  is_locked?: boolean;
  qa_geometry_ok?: boolean | null;
  qa_slice_ok?: boolean | null;
  review_verdict?: "PASS" | "CONCERNS" | "FAIL" | null;
}

export interface ProjectState {
  schema_version?: string;
  project_id: string;
  slug: string;
  title: string;
  goal?: string;
  track?: string;
  tier?: string;
  phase: string;
  active_version?: string | null;
  active_agent?: string | null;
  updated_at?: string;
  iterations?: IterationRef[];
  selected_concept_id?: string | null;
  metadata?: Record<string, unknown>;
}

export interface BRepFaceMeta {
  face_id: number;
  first_tri: number;
  last_tri: number;
  geom_type: string;
  area_mm2: number;
  center_cad_mm: Vec3;
  normal_cad: Vec3;
  part_index?: number;
  material_id?: string | null;
}

export interface GlbAssetExtras {
  harness_up_axis?: "Y" | "Z";
  harness_units?: "m" | "mm";
  source_bbox_mm?: Vec3;
  source_min_cad_mm?: Vec3;
  source_max_cad_mm?: Vec3 | null;
  brep_faces?: BRepFaceMeta[];
  triangle_count?: number;
  source_format?: string;
}

export interface QAFinding {
  code: string;
  severity: "info" | "warn" | "fail" | "critical";
  message: string;
  location_cad_mm?: Vec3 | null;
  metric_value?: number | null;
  threshold_value?: number | null;
  suggestion?: string;
}

export interface WallThicknessSummary {
  min_detected_mm: number | null;
  hard_fail_count: number;
  warn_count: number;
  below_target_count: number;
  target_mm: number;
  sample_layers_checked: number;
  thin_regions_cad_mm?: Vec3[];
}

export interface OverhangSummary {
  material: string;
  safe_angle_deg: number;
  warn_max_angle_deg: number;
  bed_band_z_mm: number;
  max_overhang_angle_deg: number;
  warn_area_mm2: number;
  high_risk_area_mm2: number;
  warn_triangle_ratio: number;
  high_risk_triangle_ratio: number;
}

export interface StabilitySummary {
  bed_contact_area_mm2: number;
  com_cad_mm: Vec3;
  com_inside_support_hull: boolean;
  min_hull_radius_mm: number;
  height_to_radius_ratio: number | null;
  auto_brim_recommended: boolean;
}

export interface GeometryQAReport {
  ok: boolean;
  status: "pass" | "warn" | "fail";
  material: string;
  part_materials?: string[];
  bbox_mm: Vec3;
  bbox_min_mm?: Vec3;
  bbox_max_mm?: Vec3 | null;
  z_min_mm?: number;
  volume_cm3: number;
  triangle_count: number;
  brep_valid?: boolean | null;
  solid_count?: number;
  mixed_incompatible_materials?: boolean;
  exceeds_build_volume?: boolean;
  exceeds_safe_ams_envelope?: boolean;
  intersects_cutter_zone?: boolean;
  is_watertight?: boolean;
  is_manifold?: boolean;
  walls?: WallThicknessSummary | null;
  overhangs?: OverhangSummary | null;
  max_bridge_span_mm?: number;
  max_cantilever_mm?: number;
  stability?: StabilitySummary | null;
  findings?: QAFinding[];
}

export interface FilamentUsage {
  slot: number;
  material: string;
  color_hex?: string | null;
  used_g: number;
  used_m?: number;
  flush_g?: number;
}

export interface SlicerWarning {
  code: string;
  message: string;
  severity: "info" | "warn" | "fail" | "critical";
  is_hard_fail?: boolean;
}

export interface SlicerQAReport {
  ok: boolean;
  status: "pass" | "warn" | "fail" | "slicer_unavailable";
  slicer_version?: string | null;
  plate_path?: string | null;
  plate_sha256?: string | null;
  estimated_time_s: number;
  layer_count: number;
  total_weight_g: number;
  total_flush_g: number;
  flush_ratio: number;
  flush_warning: boolean;
  filament_usage: FilamentUsage[];
  toolchange_count?: number;
  has_floating_region_warning?: boolean;
  warnings?: SlicerWarning[];
  message?: string;
}

export interface VqaCheckItem {
  question: string;
  expected: string;
  observed: string;
  status: "PASS" | "FAIL" | "OCCLUDED";
  evidence_sheet?: string | null;
}

export interface CriticReviewRecord {
  iteration: string;
  reviewed_at?: string;
  reviewer_role?: string;
  verdict: "PASS" | "CONCERNS" | "FAIL";
  summary: string;
  blind_read_description?: string;
  vqa_checks?: VqaCheckItem[];
  defect_classes?: string[];
  recommended_actions?: string[];
}

export interface CameraFocusTarget {
  position_cad_mm: Vec3;
  target_cad_mm?: Vec3 | null;
  overlay?: "none" | "overhang" | "section_x" | "section_y" | "section_z" | "gcode" | "diff";
  brep_face_index?: number | null;
}

export interface DecisionCard {
  id: string;
  created_at?: string;
  iteration?: string | null;
  category: string;
  title: string;
  rationale: string;
  alternatives?: string[];
  status?: "active" | "superseded" | "overridden";
  supersedes?: string | null;
  focus?: CameraFocusTarget | null;
  camera_focus?: CameraFocusTarget | null; // Defensive alias
  metrics?: Record<string, unknown>;
}

export interface FeedbackPin {
  pin_number: number;
  cad_mm: Vec3;
  normal_cad: Vec3;
  brep_face_index: number | null;
  comment: string;
  severity: "note" | "change" | "blocker";
  camera_position_cad_mm?: Vec3 | null;
  camera_target_cad_mm?: Vec3 | null;
}

export interface AmsTrayInfo {
  ams_id?: number;
  slot: number;
  tray_id?: number | null;
  present: boolean;
  material_type: string;
  tray_sub_brands?: string;
  color_hex?: string | null;
  remain_pct?: number | null;
  drying_temp_c?: number | null;
  drying_time_h?: number | null;
}

export interface HmsAlert {
  code: string;
  module?: string;
  severity: "info" | "warn" | "fail" | "critical";
  message?: string;
}

export interface PrinterTelemetrySnapshot {
  captured_at?: string;
  mode: "phase0_cloud" | "phase1_lan_dev" | "mock";
  online: boolean;
  printer_model?: string;
  firmware_version?: string | null;
  state: "IDLE" | "PREPARE" | "RUNNING" | "PAUSE" | "FINISH" | "FAILED" | "OFFLINE" | "UNKNOWN";
  nozzle_diameter_mm: number;
  nozzle_temp_c: number;
  nozzle_target_c: number;
  bed_temp_c: number;
  bed_target_c: number;
  chamber_temp_c?: number | null;
  plate_type?: string | null;
  chamber_light_on?: boolean | null;
  active_job_name?: string | null;
  progress_pct?: number;
  layer_num?: number;
  total_layer_num?: number;
  remaining_time_min?: number;
  ams_humidity_pct?: number | null;
  ams_humidity_level?: number | null;
  ams_temp_c?: number | null;
  ams_dry_time_remaining_min?: number;
  ams_trays: AmsTrayInfo[];
  hms_alerts: HmsAlert[];
  has_external_24v_adapter?: boolean;
  bed_snapshot_path?: string | null;
  bed_snapshot_at?: string | null;
}

export interface PrintChecklistAck {
  bed_clear_confirmed: boolean;
  plate_clean_and_correct: boolean;
  material_and_ventilation_ok: boolean;
  nozzle_and_preview_verified: boolean;
}

export interface StagedPrintTicket {
  ticket_id: string;
  project_id: string;
  iteration: string;
  created_at?: string;
  plate_rel_path: string;
  plate_sha256: string;
  model_sha256: string;
  material_ids: string[];
  required_ams_slots: number[];
  expected_nozzle_mm: number;
  expected_plate_type: string;
  estimated_time_s: number;
  total_weight_g: number;
  flush_ratio: number;
  filament_usage: FilamentUsage[];
  tier1_qa_ok: boolean;
  tier2_slice_ok: boolean;
  tier3_review_verdict?: "PASS" | "CONCERNS" | "FAIL" | null;
  air_quality_advisory: string;
  warnings: string[];
  status: "staged" | "started" | "completed" | "cancelled" | "rejected";
}

export interface StagedAmsDryTicket {
  ticket_id: string;
  ams_id?: number;
  project_id?: string | null;
  target_material: string;
  temp_c: number;
  duration_h: number;
  rotate_tray: boolean;
  requires_pla_removal: boolean;
  human_pla_removed_confirmed: boolean;
  has_external_24v_adapter: boolean;
  warnings: string[];
  status: "staged" | "started" | "blocked" | "completed" | "cancelled";
}

export interface AmsSpoolSlotConfig {
  slot: number;
  material_id: string;
  color_name: string;
  color_hex: string;
  finish: "satin" | "matte_carbon" | "gloss" | "matte";
}

export interface CalibrationProfile {
  printer_model?: string;
  ams_model?: string;
  nozzle_diameter_mm?: number;
  plate_type?: string;
  build_volume_mm?: Vec3;
  safe_ams_envelope_mm?: Vec3;
  cutter_exclusion_zone_mm?: [number, number];
  ams_flush_warn_ratio?: number;
  ams_pla_max_dry_temp_c?: number;
  has_external_24v_adapter?: boolean;
  ams_slots?: AmsSpoolSlotConfig[];
}

export interface StudioArtifacts {
  preview_glb_url: string | null;
  prev_preview_glb_url: string | null;
  model_stl_url: string | null;
  model_3mf_url: string | null;
  plate_gcode_3mf_url: string | null;
  renders: Array<{ name: string; url: string }>;
}

export interface StudioStatePayload {
  asset_base_url: string;
  projects: ProjectSummary[];
  active_project_id: string | null;
  active_iteration: string | null;
  prev_iteration: string | null;
  state: ProjectState | null;
  artifacts: StudioArtifacts;
  qa_geometry: GeometryQAReport | null;
  qa_slice: SlicerQAReport | null;
  review: CriticReviewRecord | null;
  decisions: DecisionCard[];
  feedback_pins: FeedbackPin[];
  staged_print: StagedPrintTicket | null;
  staged_ams_dry: StagedAmsDryTicket | null;
  telemetry: PrinterTelemetrySnapshot | null;
  calibration: CalibrationProfile | null;
  bambu_studio_available: boolean;
  studio_mode: "phase0_offline" | "phase1_lan";
}

export type FilamentPresetId = "pla_yellow" | "pla_white" | "pla_red" | "petg_cf_black";

export type ScalePropId = "none" | "coin_eur1" | "credit_card" | "aa_battery";

export type SectionAxis = "none" | "x" | "y" | "z";

export type StudioViewMode = "inspect" | "diff" | "gcode";

export type InspectorTab = "decisions" | "qa" | "pins" | "preflight";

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
  geometries?: Array<{ geometry: THREE.BufferGeometry; colorHex?: string }>;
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
}
