import type { StudioStatePayload, StudioViewAsset } from "../types/studio";

export interface ViewSelection {
  project_id: string;
  iteration: string;
  view_id: string;
  view_revision: string;
}

export function isDigest(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
}

export async function verifyArtifact(bytes: ArrayBuffer, expected: string) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if (Array.from(hash, (x) => x.toString(16).padStart(2, "0")).join("") !== expected) {
    throw new Error("File changed during loading. Refresh project state before continuing.");
  }
}

/** All panels and commands consume the same view. Never inherit root QA for a sub-plate. */
export function selectView(
  state: StudioStatePayload | null,
  view: StudioViewAsset | null,
) {
  if (!state) return null;
  const { active_project_id, active_iteration, artifacts: root, staged_print: ticket } = state;
  const view_id = view?.id ?? "default";
  const isRoot = view_id === "default";
  const source = view && !isRoot ? view : root;
  const { view_revision, preview_sha256, plate_gcode_3mf_url } = source;
  const selection: ViewSelection | null =
    active_project_id && active_iteration && isDigest(view_revision) && isDigest(preview_sha256)
      ? { project_id: active_project_id, iteration: active_iteration, view_id, view_revision }
      : null;
  const hasPlates = root.view_assets?.some((v) => v.kind === "plate");
  const printable = isRoot ? !hasPlates : view?.kind === "plate";
  const report = isRoot ? state.qa_slice : view?.qa_slice;
  const verified = !!(selection && printable && source.model_3mf_url && source.slice_verified === true &&
    plate_gcode_3mf_url && report?.source === "bambu_cli" && report.ok === true &&
    (report.status === "pass" || report.status === "warn") &&
    isDigest(report.model_sha256) && isDigest(report.plate_sha256));
  const review = isRoot && state.review?.iteration === active_iteration &&
    state.review.view_revision === view_revision ? state.review : null;
  const ready = verified && source.preflight_ready === true && state.qa_geometry?.ok === true &&
    state.qa_geometry.model_sha256 === report?.model_sha256 && review?.verdict === "PASS";
  const matchesTicket = ready && isRoot && ticket &&
    ticket.project_id === active_project_id && ticket.iteration === active_iteration &&
    ticket.view_id === view_id && ticket.view_revision === view_revision && isDigest(ticket.evidence_sha256) &&
    ticket.plate_sha256 === report?.plate_sha256 && ticket.model_sha256 === report?.model_sha256;
  const payload: StudioStatePayload = {
    ...state,
    artifacts: {
      ...root,
      view_revision,
      preview_sha256,
      preview_glb_url: isRoot ? root.preview_glb_url : view!.glb_url,
      model_stl_url: isRoot ? root.model_stl_url : view!.stl_url,
      model_3mf_url: printable ? source.model_3mf_url : null,
      prev_preview_glb_url: isRoot ? root.prev_preview_glb_url : null,
      renders: isRoot ? root.renders : [],
      slice_verified: verified,
      preflight_ready: ready,
      material_cost_rub: verified ? source.material_cost_rub : null,
      readiness_note: source.readiness_note,
      plate_gcode_3mf_url: verified ? plate_gcode_3mf_url : null,
    },
    qa_geometry: isRoot ? state.qa_geometry : null,
    review,
    qa_slice: verified || report?.status === "slicer_unavailable" || report?.status === "fail"
      ? report ?? null : null,
    staged_print: matchesTicket ? ticket : null,
    feedback_pins: (state.feedback_pins ?? []).filter((pin) =>
      selection && pin.view_id === view_id && pin.view_revision === view_revision),
  };
  return { payload, selection };
}
